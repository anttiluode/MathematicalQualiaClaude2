"""Experiment 1b, the coherence audit (Ostrow, Qian, Liu & Fiete 2026, Eq. 10).

WORD SIDE (default; the P12 control, added Dec 6 after Sol's note). Our lens vector for a word
is the context-and-lag average of its backward gradient,
    g_q(c, l, tau) = K(c, l, tau)^T w_q = d (w_q . h_{L,t}) / d h_{l, t - tau},
so the right question for a word category is how those per-context gradients behave:
    a^w     = E_{c,tau} |g|
    rho_tau^w = E_c |mean_tau g| / a^w
    rho_c^w   = |E_c mean_tau g| / E_c |mean_tau g|
(the transposed version of Ostrow's factors; context c = passage x output position t).
One backward pass per word batch gives g at every lag and every layer at once.
It also gives each word's lag spectrum for free: S(w) = E_c |mean_tau e^{-i w tau} g|,
reported as S(pi/4), S(pi/2), S(pi) relative to S(0) - Ostrow's omega-lens question.

FORWARD SIDE (--forward; descriptive only): Ostrow's factors for the word's averaged lens
direction pushed forward, by central differences in float32.

Ostrow et al. prove the J-lens prefers directions that (a) grow through depth, (rho_tau) stay
steady across token lags and (rho_c) behave the same across contexts; each word's lens vector
is a mixture of such modes (their Eq. 12). So a word group can look "still" simply because
the lens represents it well. This script measures the three factors for every word of our
pre-registered lists, so P12 can ask whether "mental nouns turn more than concrete nouns"
survives at matched coherence.

For a unit direction v at layer l (the word's broad-lens vector), a context c = (passage,
source position t), and lags tau = 1..H:
    k_tau = d h_{L, t+tau} / d h_{l, t} . v         (central finite difference, float32)
    G_c v = mean_tau k_tau
    a      = E_{c,tau} |k_tau|
    rho_tau = E_c |G_c v| / a
    rho_c   = |E_c G_c v| / E_c |G_c v|
Held-out text: WikiText-103 validation paragraphs NOT used to fit the lens.

    python coherence.py                      # all three models, after broadlens.py
    python coherence.py --models Qwen/Qwen3-1.7B

Writes runs/<model>/coherence.csv (per word and layer) and coherence_summary.txt.
Cost, word side: about 36 contexts x 16 word batches = ~600 backward passes per model in
bfloat16; not timed on the 3060, my guess is 10-20 minutes per model. --forward adds about
1,300 float32 forward passes.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

from broadlens import MODELS, wikitext_passages, passage_ids
from mq.lexicon import CATEGORIES, single_token_ids
from mq.model_io import load, parts, out_tensor, replace_out, readout_vectors


@torch.no_grad()
def lag_responses(model, ids, layer, t, H, dirs, eps_rel=1e-2):
    """dirs: (B, d) unit directions. Returns (B, H, d): d h_L[t+1..t+H] / d h_layer[t] . v,
    by central differences. h_layer = input to block `layer` (layer >= 1)."""
    _, layers, _, _, _ = parts(model)
    dev = next(model.parameters()).device
    B, d = dirs.shape
    x = torch.tensor([ids[:t + H + 1]], device=dev).expand(2 * B, -1)
    store = {}

    def grab_base(m, i, o):
        store["h"] = out_tensor(o)[0, t].float().norm()

    hk = layers[layer - 1].register_forward_hook(grab_base)
    model.model(input_ids=x[:1], use_cache=False)
    hk.remove()
    eps = eps_rel * float(store["h"])
    sign = torch.cat([torch.ones(B), -torch.ones(B)]).to(dev)
    delta = (torch.cat([dirs, dirs], 0).to(dev) * (eps * sign)[:, None])

    def push(m, i, o):
        h = out_tensor(o).clone()
        h[:, t, :] = h[:, t, :] + delta.to(h.dtype)
        return replace_out(o, h)

    def grab_out(m, i, o):
        store["L"] = out_tensor(o)[:, t + 1:t + H + 1, :].float()

    h1 = layers[layer - 1].register_forward_hook(push)
    h2 = layers[-1].register_forward_hook(grab_out)
    try:
        model.model(input_ids=x, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    out = store["L"]
    return ((out[:B] - out[B:]) / (2 * eps)).cpu()


def audit(model, J, dirs, ctx, layer, starts, H, batch, log=print):
    """Returns a, rho_tau, rho_c for each direction (numpy arrays of length len(dirs))."""
    n = dirs.shape[0]
    sum_norm = np.zeros(n)          # sum over c, tau of |k|
    cnt_ct = 0
    sum_G = None                    # sum over c of G_c v  (n, d)
    sum_Gn = np.zeros(n)            # sum over c of |G_c v|
    nc = 0
    for pi, ids in enumerate(ctx):
        for t in starts:
            if t + H >= len(ids):
                continue
            Gs, norms = [], []
            for b0 in range(0, n, batch):
                k = lag_responses(model, ids, layer, t, H, dirs[b0:b0 + batch])   # (b, H, d)
                norms.append(k.norm(dim=2).sum(1).numpy())
                Gs.append(k.mean(1).numpy())
            G = np.concatenate(Gs, 0)
            sum_norm += np.concatenate(norms)
            cnt_ct += H
            sum_G = G if sum_G is None else sum_G + G
            sum_Gn += np.linalg.norm(G, axis=1)
            nc += 1
        log(f"    passage {pi + 1}/{len(ctx)}")
    a = sum_norm / cnt_ct
    rho_tau = (sum_Gn / nc) / (a + 1e-12)
    rho_c = np.linalg.norm(sum_G / nc, axis=1) / (sum_Gn / nc + 1e-12)
    return a, rho_tau, rho_c


def word_gradients(model, ids, tout, H, U):
    """U: (B, d) readout vectors (cotangents) on the model device. Returns a list over layers
    l = 0..L-1 of (B, H, d) float tensors: g[l][b, tau-1] = d(U_b . h_{L,tout}) / d h_{l, tout-tau}
    (h_l = input to block l, h_0 = embeddings)."""
    base, layers, emb, _, _ = parts(model)
    dev = next(model.parameters()).device
    B = U.shape[0]
    ids_t = torch.tensor([ids[:tout + 1]], device=dev)
    with torch.no_grad():
        e = emb(ids_t)
    x = e.expand(B, -1, -1).clone().requires_grad_(True)
    outs = []
    hooks = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    try:
        base(inputs_embeds=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    hs = [x] + outs[:-1]
    loss = (outs[-1][:, tout, :].float() * U.float()).sum()
    grads = torch.autograd.grad(loss, hs)
    return [g[:, tout - H:tout, :].flip(1).float() for g in grads]


def audit_words(model, U, ctx, touts, H, batch, omegas, log=print):
    """Word-side factors for every row of U at every layer. Returns dict of (L, N) arrays:
    a, rho_tau, rho_c, and spec (L, N, len(omegas)) = S(omega) / S(0)."""
    dev = next(model.parameters()).device
    N = U.shape[0]
    tau = torch.arange(1, H + 1, dtype=torch.float32, device=dev)
    cs = [torch.cos(w * tau) for w in omegas]
    sn = [torch.sin(w * tau) for w in omegas]
    acc = None
    nc = 0
    for pi, ids in enumerate(ctx):
        for tout in touts:
            if tout >= len(ids) or tout - H < 0:
                continue
            for b0 in range(0, N, batch):
                Ub = U[b0:b0 + batch].to(dev)
                gl = word_gradients(model, ids, tout, H, Ub)
                if acc is None:
                    L, d = len(gl), gl[0].shape[2]
                    acc = {"norm": torch.zeros(L, N), "G": torch.zeros(L, N, d), "Gn": torch.zeros(L, N),
                           "S": torch.zeros(L, N, len(omegas))}
                for l, g in enumerate(gl):
                    sl = slice(b0, b0 + g.shape[0])
                    acc["norm"][l, sl] += g.norm(dim=2).mean(1).cpu()
                    G = g.mean(1)
                    acc["G"][l, sl] += G.cpu()
                    acc["Gn"][l, sl] += G.norm(dim=1).cpu()
                    for k in range(len(omegas)):
                        re = (cs[k][None, :, None] * g).mean(1)
                        im = (sn[k][None, :, None] * g).mean(1)
                        acc["S"][l, sl, k] += torch.sqrt((re ** 2).sum(1) + (im ** 2).sum(1)).cpu()
            nc += 1
        log(f"    passage {pi + 1}/{len(ctx)}")
    a = acc["norm"] / nc
    Gn = acc["Gn"] / nc
    return {"a": a.numpy(), "rho_tau": (Gn / (a + 1e-12)).numpy(),
            "rho_c": ((acc["G"] / nc).norm(dim=2) / (Gn + 1e-12)).numpy(),
            "spec": (acc["S"] / (acc["S"][:, :, :1] + 1e-12)).numpy()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--passages", type=int, default=12, help="held-out paragraphs")
    ap.add_argument("--touts", default="96,127,159", help="word side: output positions t (lags reach back H)")
    ap.add_argument("--starts", default="16,48,80", help="forward side: source positions t")
    ap.add_argument("--H", type=int, default=64, help="lags tau = 1..H")
    ap.add_argument("--depths", default="0.40,0.55", help="relative depths of the audited layers")
    ap.add_argument("--n_random", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None, help="default bfloat16 (word side); float32 if --forward")
    ap.add_argument("--forward", action="store_true", help="also run the forward (finite-difference) audit")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    starts = [int(x) for x in a.starts.split(",")]
    touts = [int(x) for x in a.touts.split(",")]
    a.dtype = a.dtype or ("float32" if a.forward else "bfloat16")
    omegas = [0.0, np.pi / 4, np.pi / 2, np.pi]

    used = json.load(open(os.path.join(a.runs, "passages.json"), encoding="utf-8"))
    if a.smoke:
        held = [" ".join(["king water dog river bread star music red run"] * 20)] * a.passages
    else:
        held = wikitext_passages(a.passages, seed=1, exclude=used)

    for mid in a.models.split(","):
        tag = "tiny" if a.smoke else MODELS.get(mid, mid.split("/")[-1])
        out = os.path.join(a.runs, tag)
        jp = [f for f in os.listdir(out) if f.startswith(f"jlens_{tag}_broad") and f.endswith(".pt")]
        assert jp, f"no broad lens in {out}; run broadlens.py first"
        J = torch.load(os.path.join(out, jp[0])).float()
        L = J.shape[0]
        if a.smoke:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tests"))
            from tiny_qwen import ToyTok, tiny_model
            tok = ToyTok()
            model = tiny_model(len(tok), hidden=48, layers=10)
        else:
            print(f"[{tag}] loading {mid} in {a.dtype}")
            model, tok = load(mid, a.device, a.dtype)
        ctx = passage_ids(tok, held, max(max(starts) + a.H, max(touts)) + 1)
        lex = sorted({w for ws in CATEGORIES.values() for w in ws})
        tid = single_token_ids(tok, lex)
        words = sorted(tid)
        cat = {w: c for c, ws in CATEGORIES.items() for w in ws}
        U = readout_vectors(model, [tid[w] for w in words])
        g = torch.Generator().manual_seed(0)
        rows, lines = [], []
        # ---- word side (P12 control): per-context backward gradients of each word
        med = float(U.norm(dim=1).median())
        Rw = torch.randn(a.n_random, U.shape[1], generator=g)
        Rw = Rw / Rw.norm(dim=1, keepdim=True) * med
        Uall = torch.cat([U, Rw], 0)
        print(f"[{tag}] word side: {len(words)} words + {a.n_random} random cotangents, "
              f"{len(ctx)} held-out paragraphs x outputs {touts}, lags 1..{a.H}, all {L} layers")
        res = audit_words(model, Uall, ctx, touts, a.H, a.batch, omegas)
        names = words + [f"<random{i}>" for i in range(a.n_random)]
        cats = [cat[w] for w in words] + ["random"] * a.n_random
        for l in range(L):
            for i, w in enumerate(names):
                rows.append(dict(side="word", word=w, cat=cats[i], layer=l, a=float(res["a"][l, i]),
                                 rho_tau=float(res["rho_tau"][l, i]), rho_c=float(res["rho_c"][l, i]),
                                 spec_pi4=float(res["spec"][l, i, 1]), spec_pi2=float(res["spec"][l, i, 2]),
                                 spec_pi=float(res["spec"][l, i, 3])))
        # ---- forward side (descriptive)
        for f in (float(x) for x in a.depths.split(",")) if a.forward else []:
            layer = max(1, min(L - 1, int(round(f * L))))
            V = U @ J[layer]
            V = V / V.norm(dim=1, keepdim=True)
            R = torch.randn(a.n_random, V.shape[1], generator=g)
            R = R / R.norm(dim=1, keepdim=True)
            dirs = torch.cat([V, R], 0)
            print(f"[{tag}] forward side, layer {layer} (depth {f:.2f})")
            A_, RT, RC = audit(model, J, dirs, ctx, layer, starts, a.H, a.batch)
            for i, w in enumerate(names):
                rows.append(dict(side="forward", word=w, cat=cats[i], layer=layer, a=float(A_[i]),
                                 rho_tau=float(RT[i]), rho_c=float(RC[i]), spec_pi4=float("nan"),
                                 spec_pi2=float("nan"), spec_pi=float("nan")))
        with open(os.path.join(out, "coherence.csv"), "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        mid_l = [l for l in range(L) if 0.35 <= l / L <= 0.75]
        lines.append(f"{tag}: medians by group, word side averaged over layers {mid_l[0]}-{mid_l[-1]} "
                     f"(held-out text, {len(ctx)} paragraphs); spec = strength at omega relative to omega 0")
        for c in list(CATEGORIES) + ["random"]:
            s_ = [r for r in rows if r["side"] == "word" and r["cat"] == c and r["layer"] in mid_l]
            if s_:
                q = lambda k: np.median([r[k] for r in s_])  # noqa: E731
                lines.append(f"  {c:15s} a {q('a'):8.4f}  rho_tau {q('rho_tau'):.3f}  rho_c {q('rho_c'):.3f}  "
                             f"spec pi/4 {q('spec_pi4'):.2f}  pi/2 {q('spec_pi2'):.2f}  pi {q('spec_pi'):.2f}")
        for layer in sorted({r["layer"] for r in rows if r["side"] == "forward"}):
            for c in list(CATEGORIES) + ["random"]:
                s_ = [r for r in rows if r["side"] == "forward" and r["layer"] == layer and r["cat"] == c]
                if s_:
                    lines.append(f"  forward L{layer:<3d} {c:15s} a {np.median([r['a'] for r in s_]):7.3f}  "
                                 f"rho_tau {np.median([r['rho_tau'] for r in s_]):.3f}  "
                                 f"rho_c {np.median([r['rho_c'] for r in s_]):.3f}")
        open(os.path.join(out, "coherence_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
