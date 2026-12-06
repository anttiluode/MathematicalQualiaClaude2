"""Experiment 1b, the coherence audit (Ostrow, Qian, Liu & Fiete 2026, Eq. 10).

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
Cost: about 1,300 batched forward passes per model in float32; not timed on the 3060,
my guess is 10-30 minutes per model.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--passages", type=int, default=12, help="held-out paragraphs")
    ap.add_argument("--starts", default="16,48,80", help="source positions t")
    ap.add_argument("--H", type=int, default=64, help="lags tau = 1..H")
    ap.add_argument("--depths", default="0.40,0.55", help="relative depths of the audited layers")
    ap.add_argument("--n_random", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", help="float32: finite differences need it")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    starts = [int(x) for x in a.starts.split(",")]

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
        ctx = passage_ids(tok, held, max(starts) + a.H + 1)
        lex = sorted({w for ws in CATEGORIES.values() for w in ws})
        tid = single_token_ids(tok, lex)
        words = sorted(tid)
        cat = {w: c for c, ws in CATEGORIES.items() for w in ws}
        U = readout_vectors(model, [tid[w] for w in words])
        g = torch.Generator().manual_seed(0)
        rows, lines = [], []
        for f in (float(x) for x in a.depths.split(",")):
            layer = max(1, min(L - 1, int(round(f * L))))
            V = U @ J[layer]
            V = V / V.norm(dim=1, keepdim=True)
            R = torch.randn(a.n_random, V.shape[1], generator=g)
            R = R / R.norm(dim=1, keepdim=True)
            dirs = torch.cat([V, R], 0)
            print(f"[{tag}] layer {layer} (depth {f:.2f}): {len(words)} words + {a.n_random} random directions")
            A_, RT, RC = audit(model, J, dirs, ctx, layer, starts, a.H, a.batch)
            for i, w in enumerate(words):
                rows.append(dict(word=w, cat=cat[w], layer=layer, a=float(A_[i]), rho_tau=float(RT[i]),
                                 rho_c=float(RC[i])))
            for i in range(a.n_random):
                j = len(words) + i
                rows.append(dict(word=f"<random{i}>", cat="random", layer=layer, a=float(A_[j]),
                                 rho_tau=float(RT[j]), rho_c=float(RC[j])))
        with open(os.path.join(out, "coherence.csv"), "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        lines.append(f"{tag}: median a / rho_tau / rho_c by group and layer (held-out text, {len(ctx)} paragraphs)")
        for layer in sorted({r["layer"] for r in rows}):
            for c in list(CATEGORIES) + ["random"]:
                s = [r for r in rows if r["layer"] == layer and r["cat"] == c]
                if s:
                    lines.append(f"  L{layer:<3d} {c:15s} n={len(s):3d}  a {np.median([r['a'] for r in s]):7.3f}  "
                                 f"rho_tau {np.median([r['rho_tau'] for r in s]):.3f}  "
                                 f"rho_c {np.median([r['rho_c'] for r in s]):.3f}")
        open(os.path.join(out, "coherence_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
