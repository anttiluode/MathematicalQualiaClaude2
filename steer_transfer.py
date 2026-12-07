"""Experiment 3: does a word's direction found at one layer still work at ANOTHER layer?
(P20-P21; the practical side of "static vs changing words", asked on Reddit.)

For a word w and a layer l, the broad J-lens gives a direction v_w(l) = u_w J_l. Steering = add
delta * v_w / |v_w| to the residual stream at the last position of 16 held-out WikiText snippets,
at one target layer, and measure how much more likely the model becomes to say w next:
    Delta(w, target, source) = mean over prompts of  log p_steered(w) - log p(w)
with the direction taken from a SOURCE layer and added at a TARGET layer. Transfer ratio:
    r(w, target, source) = Delta(w, target, source) / Delta(w, target, target)
1 = the direction from another layer works as well as the layer's own; 0 = it does nothing.
If static words really keep their relations through depth, their directions should transfer
better than changing words'.

Words: runs/steer_groups.json, fixed in the cloud before any run: 120 frequency-matched pairs of
a concrete noun (static) and a verb (changing), plus 20 calibration words used ONLY to pick the
steering strength (the c in delta = c * mean|h_target| giving a median same-layer effect closest
to 3 nats).
Targets at 35%, 50%, 65% depth; sources at target -0.30, -0.15, +0.15, +0.30 relative depth.
A random direction of the same size is the control.

    python steer_transfer.py                 # all three models; minutes each on the RTX 3060
    python steer_transfer.py --models Qwen/Qwen3-1.7B
Writes runs/<model>/steer.csv and runs/steer_transfer.txt.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

from broadlens import MODELS, wikitext_passages, passage_ids
from fingerprints import word_ids
from mq.model_io import load, parts, out_tensor, replace_out, readout_vectors

TARGETS = [0.35, 0.50, 0.65]
OFFSETS = [-0.30, -0.15, 0.15, 0.30]
CANDIDATE_C = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]


def layer_of(f, L):
    return max(1, min(L - 1, int(round(f * (L - 1)))))


@torch.no_grad()
def last_logp(model, X, add=None, layer=None):
    """X: (B, T) ids. add: (B, d) vector added to h_layer at the last position. Returns log-softmax (B, V)."""
    _, layers, _, _, _ = parts(model)
    hk = None
    if add is not None:
        def hook(m, i, o):
            h = out_tensor(o).clone()
            h[:, -1, :] = h[:, -1, :] + add.to(h.dtype)
            return replace_out(o, h)
        hk = layers[layer - 1].register_forward_hook(hook)
    try:
        logits = model(input_ids=X, use_cache=False).logits[:, -1, :].float()
    finally:
        if hk:
            hk.remove()
    return torch.log_softmax(logits, -1)


@torch.no_grad()
def last_norms(model, X, layers_wanted):
    _, layers, _, _, _ = parts(model)
    out = {}
    hks = [layers[l - 1].register_forward_hook(lambda m, i, o, l=l: out.__setitem__(l, out_tensor(o)[:, -1, :].float().norm(dim=-1).mean()))
           for l in layers_wanted]
    try:
        model(input_ids=X, use_cache=False)
    finally:
        for h in hks:
            h.remove()
    return {l: float(v) for l, v in out.items()}


def effects(model, X, base, tid, dirs, layer, delta):
    """dirs: list of (name, unit vector (d,)). One batched forward: returns {name: mean Delta log p(tid)}."""
    P = X.shape[0]
    dev = X.device
    Xb = X.repeat(len(dirs), 1)
    add = torch.cat([v[None].to(dev).float().expand(P, -1) for _, v in dirs], 0) * delta
    lp = last_logp(model, Xb, add, layer)[:, tid].view(len(dirs), P)
    d = (lp - base[None, :]).mean(1)
    return {name: float(d[k]) for k, (name, _) in enumerate(dirs)}


def run_model(mid, tag, a, groups, prompts_text, log):
    out = os.path.join(a.runs, tag)
    if a.smoke:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tests"))
        from tiny_qwen import ToyTok, tiny_model
        from mq.jlens import compute_jlens
        tok = ToyTok()
        model = tiny_model(len(tok), hidden=48, layers=10)
        J = compute_jlens(model, [tok.encode(prompts_text[0])], rows=16, skip=1, log=lambda *x: None).float()
        ids = {t.strip(): i for i, t in enumerate(tok.vocab) if i >= 10}
    else:
        jp = [f for f in os.listdir(out) if f.startswith(f"jlens_{tag}_broad") and f.endswith(".pt")]
        assert jp, f"no broad lens in {out}"
        J = torch.load(os.path.join(out, jp[0])).float()
        log(f"[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        ids = word_ids(a.runs, tag)
    dev = next(model.parameters()).device
    L = J.shape[0]
    X = torch.tensor([p[:a.tokens] for p in passage_ids(tok, prompts_text, a.tokens)], device=dev)
    base_all = last_logp(model, X)
    tgts = [layer_of(f, L) for f in TARGETS]
    srcs = {t: sorted({layer_of(f + o, L) for o in OFFSETS if 0.05 <= f + o <= 0.95} - {t}) for t, f in zip(tgts, TARGETS)}
    need = sorted(set(tgts) | {s for v in srcs.values() for s in v})
    hn = last_norms(model, X, tgts)
    log(f"[{tag}] L={L}; target layers {tgts}; sources {srcs}; mean |h| at targets " + ", ".join(f"{l}:{hn[l]:.1f}" for l in tgts))

    def unit_dir(w, l):
        v = readout_vectors(model, [ids[w]])[0] @ J[l]
        return v / (v.norm() + 1e-12)

    # ---- choose the strength on calibration words only (same-layer effects)
    cal = [w for w in groups["calibration"]["static"] + groups["calibration"]["changing"] if w in ids]
    med = {}
    for c in CANDIDATE_C:
        vals = []
        for w in cal:
            for t in tgts:
                vals.append(effects(model, X, base_all[:, ids[w]], ids[w], [("m", unit_dir(w, t))], t, c * hn[t])["m"])
        med[c] = float(np.median(vals))
    c = min(med, key=lambda k: abs(med[k] - 3.0))
    log(f"[{tag}] calibration (median same-layer effect, nats): " + ", ".join(f"c={k}: {v:.2f}" for k, v in med.items())
        + f"  -> c = {c}")

    g = torch.Generator().manual_seed(0)
    rows = []
    words = [(p["static"], "static", i) for i, p in enumerate(groups["pairs"])] + \
            [(p["changing"], "changing", i) for i, p in enumerate(groups["pairs"])]
    for k, (w, grp, pi) in enumerate(words):
        if w not in ids:
            continue
        tid = ids[w]
        V = {l: unit_dir(w, l) for l in need}
        for t in tgts:
            r = torch.randn(J.shape[1], generator=g)
            dirs = [("same", V[t])] + [(f"src{s}", V[s]) for s in srcs[t]] + [("random", r / r.norm())]
            e = effects(model, X, base_all[:, tid], tid, dirs, t, c * hn[t])
            for s in srcs[t]:
                rows.append(dict(word=w, group=grp, pair=pi, target=t, source=s, dist=round(abs(s - t) / (L - 1), 3),
                                 same=e["same"], moved=e[f"src{s}"], random=e["random"],
                                 cos=float(V[s] @ V[t])))
        if (k + 1) % 40 == 0:
            log(f"[{tag}] {k + 1}/{len(words)} words")
    with open(os.path.join(out, "steer.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, c


def summarise(tag, rows, a, say):
    from scipy.stats import spearmanr
    valid = [r for r in rows if r["same"] >= a.min_same]
    say(f"  {tag}: {len(valid)} of {len(rows)} (word, target, source) cases have a same-layer effect >= {a.min_same} nats")
    per = {}
    for r in valid:
        ratio = float(np.clip(r["moved"] / r["same"], -1, 2))
        per.setdefault((r["word"], r["group"], r["pair"]), []).append(ratio)
    wr = {k: float(np.mean(v)) for k, v in per.items()}
    pairs = {}
    for (w, gname, pi), v in wr.items():
        pairs.setdefault(pi, {})[gname] = v
    d = np.array([p["static"] - p["changing"] for p in pairs.values() if len(p) == 2])
    if len(d) < 5:
        say(f"     too few valid pairs ({len(d)}) to score P20/P21 for {tag}")
        return False, False
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    st = [v for (w, gname, pi), v in wr.items() if gname == "static"]
    ch = [v for (w, gname, pi), v in wr.items() if gname == "changing"]
    ok20 = lo > 0
    say(f"     mean transfer ratio: static {np.mean(st):.3f} (n={len(st)}), changing {np.mean(ch):.3f} (n={len(ch)})")
    say(f"     P20 paired difference (static - changing) {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(d)} pairs  "
        f"{'pass' if ok20 else 'no'}")
    turn = {}
    p = os.path.join(a.runs, tag, "words_mid.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            turn.setdefault(r["word"].strip().lower(), float(r["lap_turn_mid"]))
    xs = [(wr[k], turn[k[0]]) for k in wr if k[0] in turn]
    ok21 = False
    if len(xs) > 10:
        res = spearmanr([x[0] for x in xs], [x[1] for x in xs])
        ok21 = res.statistic < 0 and res.pvalue < 0.01
        say(f"     P21 Spearman(transfer ratio, middle-window lap turn) over {len(xs)} words: "
            f"rho {res.statistic:+.3f}, p {res.pvalue:.2g}  {'pass' if ok21 else 'no'}")
    for gname in ("static", "changing"):
        sub = [r for r in valid if r["group"] == gname]
        if not sub:
            continue
        byd = {}
        for r in sub:
            byd.setdefault(r["dist"], []).append(float(np.clip(r["moved"] / r["same"], -1, 2)))
        say(f"     {gname:8s} ratio by layer distance: " + "  ".join(f"{k:.2f}:{np.mean(v):.2f}" for k, v in sorted(byd.items()))
            + f"   | same-layer effect {np.median([r['same'] for r in sub]):.2f} nats, random {np.median([r['random'] for r in sub]):+.2f}"
            + f", cos(source, target) {np.median([r['cos'] for r in sub]):.2f}")
    return ok20, ok21


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--min_same", type=float, default=0.5, help="same-layer effect (nats) needed for a ratio to count")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    groups = json.load(open(os.path.join(a.runs, "steer_groups.json"), encoding="utf-8"))
    if a.smoke:
        prompts = [" ".join(["dog water music king red run river bread star"] * 8)] * a.prompts
        a.models = "tiny"
        toy = ["dog", "water", "music", "king", "red", "run", "river", "bread", "star", "aab", "aac", "aad"]
        groups = {"pairs": [{"static": toy[i], "changing": toy[i + 6]} for i in range(6)],
                  "calibration": {"static": ["aae", "aaf"], "changing": ["aag", "aah"]}}
    else:
        used = json.load(open(os.path.join(a.runs, "passages.json"), encoding="utf-8"))
        prompts = wikitext_passages(a.prompts, seed=2, exclude=used)
    say("Experiment 3: cross-layer steering transfer (P20-P21)")
    say("  P20: static words' directions transfer across layers better than changing words': paired bootstrap")
    say("       95% interval of (static - changing) mean transfer ratio above 0, in at least two of three families.")
    say("  P21: a word's transfer ratio falls with its middle-window lap turn: Spearman rho < 0, p < 0.01,")
    say("       in at least two of three families.")
    n20 = n21 = 0
    for mid in a.models.split(","):
        tag = "tiny" if a.smoke else MODELS.get(mid, mid.split("/")[-1])
        rows, c = run_model(mid, tag, a, groups, prompts, say)
        ok20, ok21 = summarise(tag, rows, a, say)
        n20 += ok20
        n21 += ok21
    say(f"  P20 {'HOLDS' if n20 >= 2 else 'DOES NOT HOLD'} ({n20})   P21 {'HOLDS' if n21 >= 2 else 'DOES NOT HOLD'} ({n21})")
    open(os.path.join(a.runs, "steer_transfer.txt" if not a.smoke else "steer_transfer_smoke.txt"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
