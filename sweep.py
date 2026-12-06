"""Where in depth do operations turn? A map instead of one hand-picked loop.

For every loop of three equally spaced bands (start a, spacing s, each band
`width` layers wide) this computes the holonomy H and, for every word, its
lap turn, then the AUC of the pre-registered contrasts (mq/lexicon.py).
It reuses the cached J-lens (no new backward passes): a few minutes on CPU.

    python sweep.py --model Qwen/Qwen3-1.7B --jdir results
    python sweep.py --model HuggingFaceTB/SmolLM2-1.7B --jdir results_smol

Writes <jdir>/sweep.csv and <jdir>/sweep.png (AUC heatmaps over start x spacing,
with the model's CKA block boundaries marked). The point: report the whole map,
so no band choice is made after seeing a result.
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from mq import geometry as geo
from mq.lexicon import CATEGORIES, CONTRASTS, category_of, single_token_ids
from mq.model_io import load, pick_words, readout_vectors
from operations import adjusted_diff

SHOW = [("mental_verb", "physical_verb"), ("mental_noun", "concrete_noun"),
        ("mental_noun", "abstract_noun"), ("question_logic", "plain_function")]


def fast_basis(Xs, k):
    S = np.concatenate(Xs, 0)
    C = S.T @ S
    w, V = np.linalg.eigh(C)
    return V[:, ::-1][:, :k]


def words_and_U(model, tok, n):
    ids, words = pick_words(tok, n)
    have = set(words)
    lex = sorted({w for ws in CATEGORIES.values() for w in ws} - have)
    for w, i in single_token_ids(tok, lex).items():
        ids.append(i)
        words.append(w)
    return ids, words, readout_vectors(model, ids)


def run_sweep(model, tok, J, a, log=print):
    ids, words, U = words_and_U(model, tok, a.words)
    N, L = len(words), J.shape[0]
    cat = category_of()
    W = {"word": words, "cat": [cat.get(w) for w in words],
         "logid": np.log1p(np.array(ids, float)), "lognorm": np.log(U.norm(dim=1).numpy())}
    log(f"{N} words, {L} layers; precomputing unit J-lens vectors per layer")
    V = [geo.unit_rows((U @ J[l].float()).numpy()).astype(np.float32) for l in range(L)]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(N)
    train, test = perm[:N // 2], perm[N // 2:]
    w = a.width
    rows, t0 = [], time.time()
    for s in range(w, L):
        for st in range(a.first, L):
            bands = [list(range(st + j * s, st + j * s + w)) for j in range(3)]
            if bands[-1][-1] > L - 1:
                break
            X = {b: geo.prep(np.mean([V[l] for l in ls], 0)) for b, ls in zip("SWM", bands)}
            P = fast_basis([X[b] for b in "SWM"], a.k)
            Y = {b: X[b] @ P for b in "SWM"}
            H, _, cos = geo.loop_maps(Y, ["S", "W", "M"], train, test)
            W["lap_turn"] = geo.lap_turn(Y["S"], H)
            row = {"start": st, "spacing": s, "bands": "|".join(f"{b[0]}-{b[-1]}" for b in bands),
                   "wilson": geo.wilson(H), "min_edge_cos": min(cos)}
            for ca, cb, _ in CONTRASTS:
                A_ = W["lap_turn"][[i for i, c in enumerate(W["cat"]) if c == ca]]
                B_ = W["lap_turn"][[i for i, c in enumerate(W["cat"]) if c == cb]]
                row[f"{ca}>{cb}"] = float(mannwhitneyu(A_, B_).statistic / (len(A_) * len(B_)))
                row[f"{ca}>{cb}_adj"] = adjusted_diff(W, "lap_turn", ca, cb, nboot=0)[0]
            rows.append(row)
    log(f"{len(rows)} loops in {time.time()-t0:.0f} s")
    # CKA block boundaries for the plot
    sub = rng.choice(N, min(800, N), replace=False)
    Vs = [geo.prep(V[l][sub]) for l in range(L)]
    adj_cka = [geo.linear_cka(Vs[l], Vs[l + 1]) for l in range(L - 1)]
    return rows, adj_cka


def save(rows, adj_cka, out, title):
    with open(os.path.join(out, "sweep.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    starts = sorted({r["start"] for r in rows})
    sps = sorted({r["spacing"] for r in rows})
    fig, ax = plt.subplots(1, len(SHOW) + 1, figsize=(5 * (len(SHOW) + 1), 4.6))
    for k, (ca, cb) in enumerate(SHOW):
        M = np.full((len(sps), len(starts)), np.nan)
        for r in rows:
            M[sps.index(r["spacing"]), starts.index(r["start"])] = r[f"{ca}>{cb}"]
        im = ax[k].imshow(M, origin="lower", cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto",
                          extent=[starts[0] - .5, starts[-1] + .5, sps[0] - .5, sps[-1] + .5])
        ax[k].set_title(f"AUC {ca} > {cb}")
        ax[k].set_xlabel("first band starts at layer")
        ax[k].set_ylabel("spacing between bands (layers)")
        fig.colorbar(im, ax=ax[k], fraction=.046)
    ax[-1].plot(np.arange(len(adj_cka)) + .5, adj_cka, "-o", ms=3)
    ax[-1].set_title("CKA between neighbouring layers\n(dips = block boundaries)")
    ax[-1].set_xlabel("layer boundary")
    fig.suptitle(f"{title}: where do operations turn? (0.5 = no difference; red = operation side turns more)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sweep.png"), dpi=100)
    plt.close(fig)


def summarise(rows, adj_cka, log=print):
    key = "mental_verb>physical_verb"
    best = sorted(rows, key=lambda r: -r[key])[:5]
    log("top loops for the primary contrast (AUC, adjusted SD):")
    for r in best:
        log(f"  bands {r['bands']:>16}  AUC {r[key]:.2f}  adj {r[key+'_adj']:+.2f}   "
            f"nouns/concrete {r['mental_noun>concrete_noun']:.2f}  question/plain {r['question_logic>plain_function']:.2f}")
    for k in [c[0] + ">" + c[1] for c in CONTRASTS]:
        v = np.array([r[k] for r in rows])
        log(f"  {k:<34} median AUC over all {len(v)} loops {np.median(v):.2f}; "
            f"share of loops > 0.6: {np.mean(v > .6):.0%}; < 0.4: {np.mean(v < .4):.0%}")
    dips = np.argsort(adj_cka)[:3]
    log("deepest CKA dips (block boundaries) between layers: " +
        ", ".join(f"{d}|{d+1} ({adj_cka[d]:.2f})" for d in sorted(dips)))


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--jdir", default="results")
    ap.add_argument("--device", default="cpu", help="the model is only needed for its unembedding")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--words", type=int, default=4000)
    ap.add_argument("--width", type=int, default=2)
    ap.add_argument("--first", type=int, default=1, help="lowest layer allowed in a band")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random_init", action="store_true", help="null map: untrained weights (use with the random J cache)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = build_args()
    jp = sorted(glob.glob(os.path.join(a.jdir, "jlens_*.pt")))
    assert jp, f"no cached jlens_*.pt in {a.jdir}"
    J = torch.load(jp[0]).float()
    model, tok = load(a.model, a.device, a.dtype, random_init=a.random_init, seed=a.seed)
    rows, adj_cka = run_sweep(model, tok, J, a)
    save(rows, adj_cka, a.jdir, a.model.split("/")[-1] + (" (random weights)" if a.random_init else ""))
    summarise(rows, adj_cka)
