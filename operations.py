"""Things vs operations: is the warping of the workspace frame a property of
MENTAL OPERATIONS, or just of grammar, function words or frequency?

    python operations.py results_ws                       # trained
    python operations.py results_ws results_ws_random     # + untrained control

Reads <dir>/words.csv written by holonomy.py. Primary measure (fixed before
the run): lap_turn, the angle by which one lap of the workspace loop turns
the word. Secondary: warp (change beyond one shared rotation, mean of the
three edges) and drift_SM (raw first-band -> last-band change, no fitting).

For each pre-registered contrast (mq/lexicon.py):
  AUC        P(an operation word turns more than a thing word); 0.5 = no effect
  perm p     two-sided permutation test on the difference of means
  adj        difference after regressing out log token id (frequency proxy)
             and log unembedding norm, with a bootstrap 95% CI
  matched    paired difference against thing words matched on token id
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mq.lexicon import CATEGORIES, CONTRASTS, category_of  # noqa: E402

MEASURES = ["lap_turn", "warp", "drift_SM"]


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "words.csv"), encoding="utf-8")))
    cat = category_of()
    W = {
        "word": [r["word"] for r in rows],
        "cat": [cat.get(r["word"]) for r in rows],
        "logid": np.log1p(np.array([float(r["token_id"]) for r in rows])),
        "lognorm": np.log(np.array([float(r["u_norm"]) for r in rows])),
        "lap_turn": np.array([float(r["lap_turn"]) for r in rows]),
        "warp": np.mean([[float(r[k]) for k in ("warp_SW", "warp_WM", "warp_MS")] for r in rows], 1),
        "drift_SM": np.array([float(r["drift_SM"]) for r in rows]),
    }
    return W


def perm_p(a, b, n=10000, rng=None):
    rng = rng or np.random.default_rng(0)
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        cnt += abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12
    return (cnt + 1) / (n + 1)


def adjusted_diff(W, m, ca, cb, nboot=2000, rng=None, extra=()):
    """OLS on all categorised words: z(m) ~ category dummies + logid + lognorm (+ extra
    covariates, e.g. per-word lens reliability or coherence; Dec 6 2026, after Ostrow et al.).
    Returns coef(ca) - coef(cb) in SD units and a bootstrap 95% CI.
    Words with a non-finite value in m or any covariate are dropped."""
    rng = rng or np.random.default_rng(1)
    cols = ["logid", "lognorm"] + list(extra)
    ok = lambda i: np.isfinite(W[m][i]) and all(np.isfinite(W[k][i]) for k in cols)  # noqa: E731
    idx = np.array([i for i, c in enumerate(W["cat"]) if c is not None and ok(i)])
    cats = sorted({W["cat"][i] for i in idx})
    y = np.asarray(W[m], float)[idx]
    y = (y - y.mean()) / (y.std() + 1e-12)
    Z = [np.asarray(W[k], float)[idx] for k in cols]
    Z = [(z - z.mean()) / (z.std() + 1e-12) for z in Z]
    off = 1 + len(cols)

    def fit(sel):
        X = [np.ones(len(sel))] + [z[sel] for z in Z]
        X += [np.array([W["cat"][idx[s]] == c for s in sel], float) for c in cats[1:]]
        beta = np.linalg.lstsq(np.stack(X, 1), y[sel], rcond=None)[0]
        coef = {cats[0]: 0.0, **{c: beta[off + j] for j, c in enumerate(cats[1:])}}
        return coef[ca] - coef[cb]

    allsel = np.arange(len(idx))
    est = fit(allsel)
    if nboot == 0:
        return float(est), None
    boots = [fit(rng.choice(allsel, len(allsel))) for _ in range(nboot)]
    return float(est), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def matched(W, m, ca, cb):
    """Pair each ca word with the unused cb word nearest in log token id."""
    A = [i for i, c in enumerate(W["cat"]) if c == ca]
    B = [i for i, c in enumerate(W["cat"]) if c == cb]
    used, diffs = set(), []
    for i in sorted(A, key=lambda i: W["logid"][i]):
        cand = [j for j in B if j not in used]
        if not cand:
            break
        j = min(cand, key=lambda j: abs(W["logid"][j] - W["logid"][i]))
        used.add(j)
        diffs.append(W[m][i] - W[m][j])
    d = np.array(diffs)
    return {"n_pairs": len(d), "mean_diff": float(d.mean()) if len(d) else None,
            "frac_op_higher": float((d > 0).mean()) if len(d) else None}


def analyse(W, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    out = {"categories": {}, "contrasts": [], "N": len(W["word"])}
    ranks = {m: (np.argsort(np.argsort(W[m])) + 0.5) / len(W[m]) for m in MEASURES}
    for c in CATEGORIES:
        idx = [i for i, x in enumerate(W["cat"]) if x == c]
        if not idx:
            continue
        out["categories"][c] = {
            "n": len(idx), "words": [W["word"][i] for i in idx],
            **{m: {"mean": float(W[m][idx].mean()), "sem": float(W[m][idx].std() / np.sqrt(len(idx))),
                   "median_pct": float(np.median(ranks[m][idx]))} for m in MEASURES}}
    for ca, cb, held in CONTRASTS:
        A = np.array([i for i, c in enumerate(W["cat"]) if c == ca])
        B = np.array([i for i, c in enumerate(W["cat"]) if c == cb])
        if len(A) < 3 or len(B) < 3:
            continue
        row = {"op": ca, "thing": cb, "held_equal": held, "n": [len(A), len(B)]}
        for m in MEASURES:
            a, b = W[m][A], W[m][B]
            U = mannwhitneyu(a, b, alternative="two-sided")
            adj, ci = adjusted_diff(W, m, ca, cb, rng=rng)
            row[m] = {"AUC": float(U.statistic / (len(a) * len(b))), "perm_p": perm_p(a, b, rng=rng),
                      "adj_diff_sd": adj, "adj_ci": ci, "matched": matched(W, m, ca, cb)}
        out["contrasts"].append(row)
    # Holm correction over the contrasts, on the primary measure only
    ps = [r["lap_turn"]["perm_p"] for r in out["contrasts"]]
    order_p = np.argsort(ps)
    holm, run = [None] * len(ps), 0.0
    for k, j in enumerate(order_p):
        run = max(run, min(1.0, (len(ps) - k) * ps[j]))
        holm[j] = run
    for r, h in zip(out["contrasts"], holm):
        r["lap_turn"]["holm_p"] = float(h)
    order = np.argsort(-W["lap_turn"])
    out["most_turned"] = [W["word"][i] for i in order[:60]]
    out["least_turned"] = [W["word"][i] for i in order[::-1][:60]]
    return out


def summary(R, Rr=None):
    L = []
    p = L.append
    p(f"THINGS vs OPERATIONS   ({R['N']} words; primary measure lap_turn)")
    p("")
    p("category means (median percentile among all words, 0.5 = typical):")
    p(f"  {'category':<16}{'n':>4}  {'lap_turn':>18}  {'warp':>18}  {'drift_SM':>18}")
    for c, v in R["categories"].items():
        p(f"  {c:<16}{v['n']:>4}  " + "  ".join(
            f"{v[m]['mean']:.4f} (p{v[m]['median_pct']*100:4.0f})".rjust(18) for m in MEASURES))
    p("")
    p("pre-registered contrasts (operation side vs thing side).")
    p("PRIMARY = mental_verb vs physical_verb on lap_turn. Holm-corrected p over the 5 contrasts on")
    p("lap_turn is shown as 'holm'. warp and drift_SM are supporting only (15 tests in all: expect ~1 false hit).")
    for row in R["contrasts"]:
        tag = "   <== PRIMARY" if (row["op"], row["thing"]) == ("mental_verb", "physical_verb") else ""
        p(f"  {row['op']} vs {row['thing']}  [{row['held_equal']}]  n={row['n']}{tag}")
        for m in MEASURES:
            v = row[m]
            mt = v["matched"]
            h = f"  holm {v['holm_p']:.4f}" if "holm_p" in v else ""
            p(f"    {m:<9} AUC {v['AUC']:.2f}  perm p {v['perm_p']:.4f}{h}  "
              f"freq/norm-adjusted {v['adj_diff_sd']:+.2f} SD [{v['adj_ci'][0]:+.2f},{v['adj_ci'][1]:+.2f}]  "
              f"matched: op higher in {mt['frac_op_higher']:.0%} of {mt['n_pairs']} pairs")
    if Rr is not None:
        p("")
        p("untrained control (same architecture, random weights): AUC of lap_turn per contrast")
        rr = {(r["op"], r["thing"]): r for r in Rr["contrasts"]}
        for row in R["contrasts"]:
            k = (row["op"], row["thing"])
            if k in rr:
                p(f"  {row['op']} vs {row['thing']}: trained {row['lap_turn']['AUC']:.2f}   "
                  f"random {rr[k]['lap_turn']['AUC']:.2f} (perm p {rr[k]['lap_turn']['perm_p']:.3f})")
    p("")
    p("most turned (all words): " + ", ".join(R["most_turned"][:40]))
    p("least turned (all words): " + ", ".join(R["least_turned"][:40]))
    return "\n".join(L) + "\n"


def plot(R, path, Rr=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ops = {"mental_verb", "mental_noun", "question_logic", "modal"}
    cats = list(R["categories"])
    fig, ax = plt.subplots(1, 2 if Rr else 1, figsize=(13 if Rr else 7, 5), squeeze=False)
    for k, (RR, title) in enumerate([(R, "trained")] + ([(Rr, "random weights")] if Rr else [])):
        a = ax[0, k]
        cs = [c for c in cats if c in RR["categories"]]
        means = [RR["categories"][c]["lap_turn"]["mean"] for c in cs]
        sems = [RR["categories"][c]["lap_turn"]["sem"] for c in cs]
        a.bar(range(len(cs)), means, yerr=sems, color=["tab:red" if c in ops else "tab:blue" for c in cs])
        a.set_xticks(range(len(cs)))
        a.set_xticklabels(cs, rotation=40, ha="right")
        a.set_ylabel("lap turn (rad)")
        a.set_title(f"{title}: red = operations, blue = things / plain")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(d, dr=None):
    R = analyse(load(d))
    Rr = analyse(load(dr)) if dr else None
    s = summary(R, Rr)
    print(s)
    with open(os.path.join(d, "ops_summary.txt"), "w", encoding="utf-8") as f:
        f.write(s)
    with open(os.path.join(d, "ops_report.json"), "w") as f:
        json.dump({"trained": R, "random": Rr}, f, indent=1)
    try:
        plot(R, os.path.join(d, "ops.png"), Rr)
    except Exception as e:
        print("(plot skipped:", e, ")")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
