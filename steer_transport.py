"""Experiment 3b: does carrying a word's direction through the fitted layer-to-layer rotation make it
work better at another layer than injecting it as it is? (P22-P23; Sol's question: does the geometry
we measured have engineering value?)

Experiment 3 found every word's direction transfers well from a LATER layer (86-98% of the target
layer's own effect) but less from an EARLIER one (54-78%). Here, for each source layer s and target t:
    direct       v_s                    (as in experiment 3)
    transported  v_s R_st               R_st = orthogonal Procrustes map from layer s's lens vectors to
                                        layer t's, fitted on ~3,700 OTHER words (the steering words and
                                        the calibration words are left out of the fit)
    wrong planes v_s Q_st               Q_st = O R_st O^T with a random orthogonal O: rotates by exactly
                                        the same angles as R_st, in random planes (control)
    own          v_t                    the target layer's own direction (denominator)
    random       a random direction     (control)
Same words, prompts, layers and strength rule as steer_transfer.py.

    python steer_transport.py            # all three models, on the RTX 3060
Writes runs/<model>/transport.csv and runs/steer_transport.txt.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from broadlens import MODELS, wikitext_passages, passage_ids
from fingerprints import word_ids
from mq.model_io import load, readout_vectors
from steer_transfer import TARGETS, OFFSETS, CANDIDATE_C, layer_of, last_logp, last_norms, effects


def procrustes(A, B):
    """Orthogonal R minimising |A R - B| (rows = unit lens vectors at the source / target layer)."""
    U, _, Vt = torch.linalg.svd(A.T @ B)
    return U @ Vt


def run_model(mid, tag, a, groups, prompts_text, log):
    out = os.path.join(a.runs, tag)
    jp = [f for f in os.listdir(out) if f.startswith(f"jlens_{tag}_broad") and f.endswith(".pt")]
    assert jp, f"no broad lens in {out}"
    J = torch.load(os.path.join(out, jp[0])).float()
    log(f"[{tag}] loading {mid}")
    model, tok = load(mid, a.device, a.dtype)
    ids = word_ids(a.runs, tag)
    dev = next(model.parameters()).device
    L, d = J.shape[0], J.shape[1]
    X = torch.tensor([p[:a.tokens] for p in passage_ids(tok, prompts_text, a.tokens)], device=dev)
    base_all = last_logp(model, X)
    tgts = [layer_of(f, L) for f in TARGETS]
    srcs = {t: sorted({layer_of(f + o, L) for o in OFFSETS if 0.05 <= f + o <= 0.95} - {t}) for t, f in zip(tgts, TARGETS)}
    need = sorted(set(tgts) | {s for v in srcs.values() for s in v})
    hn = last_norms(model, X, tgts)

    test = {p[k] for p in groups["pairs"] for k in ("static", "changing")}
    cal = groups["calibration"]["static"] + groups["calibration"]["changing"]
    fit_words = [w for w in ids if w not in test and w not in set(cal)]
    Uf = readout_vectors(model, [ids[w] for w in fit_words])
    Vfit = {l: torch.nn.functional.normalize(Uf @ J[l], dim=1) for l in need}
    g = torch.Generator().manual_seed(0)
    R, Q = {}, {}
    for t in tgts:
        for s in srcs[t]:
            R[(s, t)] = procrustes(Vfit[s], Vfit[t])
            O, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
            Q[(s, t)] = O @ R[(s, t)] @ O.T
            fit = float((Vfit[s] @ R[(s, t)] * Vfit[t]).sum(1).mean())
            raw = float((Vfit[s] * Vfit[t]).sum(1).mean())
            log(f"[{tag}] fitted map {s}->{t} on {len(fit_words)} words: mean cos raw {raw:.2f} -> rotated {fit:.2f}")

    def unit_dir(w, l):
        v = readout_vectors(model, [ids[w]])[0] @ J[l]
        return v / (v.norm() + 1e-12)

    med = {}
    for c in CANDIDATE_C:
        med[c] = float(np.median([effects(model, X, base_all[:, ids[w]], ids[w], [("m", unit_dir(w, t))], t, c * hn[t])["m"]
                                  for w in cal if w in ids for t in tgts]))
    c = min(med, key=lambda k: abs(med[k] - 3.0))
    log(f"[{tag}] strength c = {c} (median same-layer effect {med[c]:.2f} nats on calibration words)")

    rows = []
    words = [(p["static"], "static", i) for i, p in enumerate(groups["pairs"])] + \
            [(p["changing"], "changing", i) for i, p in enumerate(groups["pairs"])]
    for k, (w, grp, pi) in enumerate(words):
        if w not in ids:
            continue
        tid = ids[w]
        V = {l: unit_dir(w, l) for l in need}
        for t in tgts:
            r = torch.randn(d, generator=g)
            dirs = [("own", V[t]), ("random", r / r.norm())]
            for s in srcs[t]:
                tr = V[s] @ R[(s, t)]
                wp = V[s] @ Q[(s, t)]
                dirs += [(f"direct{s}", V[s]), (f"transported{s}", tr / tr.norm()), (f"wrongplanes{s}", wp / wp.norm())]
            e = effects(model, X, base_all[:, tid], tid, dirs, t, c * hn[t])
            for s in srcs[t]:
                rows.append(dict(word=w, group=grp, pair=pi, target=t, source=s, later=int(s > t), own=e["own"],
                                 direct=e[f"direct{s}"], transported=e[f"transported{s}"],
                                 wrongplanes=e[f"wrongplanes{s}"], random=e["random"]))
        if (k + 1) % 40 == 0:
            log(f"[{tag}] {k + 1}/{len(words)} words")
    with open(os.path.join(out, "transport.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def summarise(tag, rows, a, say):
    v = [r for r in rows if r["own"] >= a.min_same]
    ratio = lambda r, k: float(np.clip(r[k] / r["own"], -1, 2))  # noqa: E731
    per = {}
    for r in v:
        x = per.setdefault((r["word"], r["later"]), {"d": [], "t": [], "w": []})
        x["d"].append(ratio(r, "direct"))
        x["t"].append(ratio(r, "transported"))
        x["w"].append(ratio(r, "wrongplanes"))
    rng = np.random.default_rng(0)

    def ci(x):
        b = [rng.choice(x, len(x)).mean() for _ in range(5000)]
        return np.percentile(b, [2.5, 97.5])

    say(f"  {tag}: {len(v)} of {len(rows)} cases with own-layer effect >= {a.min_same} nats")
    gain_all = np.array([np.mean(x["t"]) - np.mean(x["d"]) for x in
                         [{"t": sum((per[k]["t"] for k in per if k[0] == w), []),
                           "d": sum((per[k]["d"] for k in per if k[0] == w), [])} for w in {k[0] for k in per}]])
    lo, hi = ci(gain_all)
    ok22 = lo > 0
    say(f"     P22 transported - direct, all sources, per word: {gain_all.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
        f"over {len(gain_all)} words  {'pass' if ok22 else 'no'}")
    res = {}
    for later in (0, 1):
        ks = [k for k in per if k[1] == later]
        dd = np.mean([np.mean(per[k]["d"]) for k in ks])
        tt = np.mean([np.mean(per[k]["t"]) for k in ks])
        ww = np.mean([np.mean(per[k]["w"]) for k in ks])
        res[later] = (dd, tt, ww)
        say(f"     sources {'later  ' if later else 'earlier'}: direct {dd:.3f}  transported {tt:.3f}  "
            f"wrong planes {ww:.3f}   (own layer = 1)")
    dd, tt, _ = res[0]
    closed = (tt - dd) / (1 - dd) if dd < 1 else float("nan")
    ok23 = closed >= 0.5
    say(f"     P23 share of the earlier-source gap closed by transport: {closed:+.2f}  {'pass' if ok23 else 'no'}")
    return ok22, ok23


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--min_same", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    groups = json.load(open(os.path.join(a.runs, "steer_groups.json"), encoding="utf-8"))
    used = json.load(open(os.path.join(a.runs, "passages.json"), encoding="utf-8"))
    prompts = wikitext_passages(a.prompts, seed=2, exclude=used)
    say("Experiment 3b: transport a word's direction through the fitted layer-to-layer rotation (P22-P23)")
    say("  P22: transported beats direct injection: per-word bootstrap 95% interval of (transported - direct)")
    say("       transfer ratio above 0, in at least two of three families.")
    say("  P23: for sources EARLIER than the target, transport closes at least half of the gap between direct")
    say("       injection and the target layer's own direction, in at least two of three families.")
    n22 = n23 = 0
    for mid in a.models.split(","):
        tag = MODELS.get(mid, mid.split("/")[-1])
        rows = run_model(mid, tag, a, groups, prompts, say)
        ok22, ok23 = summarise(tag, rows, a, say)
        n22 += ok22
        n23 += ok23
    say(f"  P22 {'HOLDS' if n22 >= 2 else 'DOES NOT HOLD'} ({n22})   P23 {'HOLDS' if n23 >= 2 else 'DOES NOT HOLD'} ({n23})")
    open(os.path.join(a.runs, "steer_transport.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
