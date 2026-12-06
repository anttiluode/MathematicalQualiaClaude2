"""Score P11 on the broad-lens runs (seconds). Reads runs/<model>/sweep.csv, the two
half-lens sweeps and meta.json; prints the pre-registered verdict and writes
runs/score.txt. Thresholds are the ones written in the README before the run.

    python score.py
"""
import csv
import json
import os

import numpy as np

from operations import adjusted_diff

KEY = "mental_noun>concrete_noun"
SECONDARY = ["mental_verb>physical_verb", "mental_noun>abstract_noun", "question_logic>plain_function"]
MID, EARLY, LATE = (0.35, 0.60), (0.0, 0.25), (0.70, 1.0)
HOLD, WITHDRAW = 0.62, 0.55

# the thin lens of the first repo (MathematicalQualiaClaude, P5-P7), same window and statistic
THIN = {"Qwen3-1.7B": (0.67, 0.64), "SmolLM2-1.7B": (0.85, 0.66), "OLMo-2-1B": (0.65, 0.48)}


def window(path, L, key, lo, hi):
    R = list(csv.DictReader(open(path)))
    v = [float(r[key]) for r in R if lo <= (int(r["start"]) + 1) / L <= hi]
    return (float(np.median(v)), len(v)) if v else (float("nan"), 0)


def main(root="runs"):
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    tags = sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "meta.json")))
    say("P11: mental vs concrete nouns, median AUC over loops starting at 35-60% depth, BROAD lens")
    say(f"     holds if > {HOLD} in all three families; withdrawn if < {WITHDRAW} in two or more")
    say("")
    say(f"{'model':14s} {'broad':>6s} {'halfA':>6s} {'halfB':>6s}   {'thin/concrete':>13s} {'thin/abstract':>13s}   "
        f"{'lens split-half cos (mid layer)':>30s}")
    mids = {}
    for t in tags:
        m = json.load(open(os.path.join(root, t, "meta.json")))
        L = m["layers"]
        full = window(os.path.join(root, t, "sweep.csv"), L, KEY, *MID)[0]
        hA = window(os.path.join(root, t, "halfA", "sweep.csv"), L, KEY, *MID)[0]
        hB = window(os.path.join(root, t, "halfB", "sweep.csv"), L, KEY, *MID)[0]
        rel = m["split_half_reliability"][L // 2]
        th = THIN.get(t, (float("nan"), float("nan")))
        mids[t] = (full, hA, hB)
        say(f"{t:14s} {full:6.2f} {hA:6.2f} {hB:6.2f}   {th[0]:13.2f} {th[1]:13.2f}   {rel:30.2f}")
    say("")
    vals = [v[0] for v in mids.values()]
    if len(vals) < 3:
        say(f"only {len(vals)} model(s) scored; P11 needs all three")
    elif all(v > HOLD for v in vals):
        say("P11 HOLDS: things stay put in the middle under a broad lens, in all three families.")
    elif sum(v < WITHDRAW for v in vals) >= 2:
        say("P11 FAILS: below 0.55 in two or more families. 'Things stay put in the middle' is withdrawn;")
        say("           it was a property of the thin lens, not of the models.")
    else:
        say("P11 MIXED: neither the hold nor the withdraw criterion is met. Reported as mixed, not as a pass.")
    halves_agree = all((h[1] - 0.5) * (h[2] - 0.5) > 0 for h in mids.values())
    say(f"half-lens check: both halves on the same side of 0.5 in every model: {halves_agree}")
    say("")
    say("Secondary (no thresholds; reported for the record): early / middle / late medians, broad lens")
    for t in tags:
        L = json.load(open(os.path.join(root, t, "meta.json")))["layers"]
        p = os.path.join(root, t, "sweep.csv")
        for k in [KEY] + SECONDARY:
            e, m_, l_ = (window(p, L, k, *w)[0] for w in (EARLY, MID, LATE))
            say(f"  {t:14s} {k:32s} early {e:5.2f}  middle {m_:5.2f}  late {l_:5.2f}")
    p12(root, tags, say)
    with open(os.path.join(root, "score.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def load_words(root, t):
    """W dict for operations.adjusted_diff from words_mid.csv (+ coherence.csv if present)."""
    p = os.path.join(root, t, "words_mid.csv")
    if not os.path.exists(p):
        return None, False
    R = list(csv.DictReader(open(p, encoding="utf-8")))
    W = {"word": [r["word"] for r in R], "cat": [r["cat"] or None for r in R],
         "logid": np.log1p(np.array([float(r["token_id"]) for r in R])),
         "lognorm": np.log(np.array([float(r["u_norm"]) for r in R])),
         "turn": np.array([float(r["lap_turn_mid"]) for r in R]),
         "reliability": np.array([float(r["reliability"]) for r in R]),
         "log_gain": np.array([float(r["log_gain"]) for r in R])}
    cp = os.path.join(root, t, "coherence.csv")
    have = os.path.exists(cp)
    if have:
        # word-side factors (per-context backward gradients), averaged over the layers the
        # middle-window loops use (relative depth 0.35-0.75)
        L = json.load(open(os.path.join(root, t, "meta.json")))["layers"]
        C = {}
        for r in csv.DictReader(open(cp, encoding="utf-8")):
            if r.get("side", "word") != "word" or not (0.35 <= int(r["layer"]) / L <= 0.75):
                continue
            C.setdefault(r["word"], []).append([float(r[k]) for k in ("a", "rho_tau", "rho_c", "spec_pi2", "spec_pi")])
        get = lambda w, k: float(np.mean([x[k] for x in C[w]])) if w in C else np.nan  # noqa: E731
        W["log_a"] = np.log(np.array([get(w, 0) for w in W["word"]]))
        W["rho_tau"] = np.array([get(w, 1) for w in W["word"]])
        W["rho_c"] = np.array([get(w, 2) for w in W["word"]])
        W["spec_pi2"] = np.array([get(w, 3) for w in W["word"]])
        W["spec_pi"] = np.array([get(w, 4) for w in W["word"]])
    return W, have


def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    return float(((x[:, None] > y[None]) + 0.5 * (x[:, None] == y[None])).mean()) if len(x) and len(y) else float("nan")


def p12(root, tags, say):
    """P12: does 'mental nouns turn more than concrete nouns' (middle window, broad lens) survive
    when each word's lens quality is held equal? Controls: half-lens reliability and lens gain
    (always), plus measured coherence a, rho_tau, rho_c (if coherence.py has run)."""
    say("")
    say("P12: mental vs concrete nouns, per-word median lap turn over the middle-window loops,")
    say("     regression in SD units with a bootstrap 95% interval:")
    say("       base     = frequency proxy + unembedding norm (as in the first repo)")
    say("       +quality = base + half-lens reliability + lens gain")
    say("       +coher.  = +quality + word-side log a + rho_tau + rho_c (coherence.py, if run)")
    say("     survives if the fullest control's interval is above 0; explained by coherence if it")
    say("     includes 0 and the estimate is under half of base. P12 holds if it survives in >= 2 families.")
    verdicts = []
    for t in tags:
        W, have = load_words(root, t)
        if W is None:
            say(f"  {t}: no words_mid.csv")
            continue
        base = adjusted_diff(W, "turn", "mental_noun", "concrete_noun", nboot=1000)
        qual = adjusted_diff(W, "turn", "mental_noun", "concrete_noun", nboot=1000, extra=["reliability", "log_gain"])
        res = [("base", base), ("+quality", qual)]
        if have:
            coh = adjusted_diff(W, "turn", "mental_noun", "concrete_noun", nboot=1000,
                                extra=["reliability", "log_gain", "log_a", "rho_tau", "rho_c"])
            res.append(("+coher.", coh))
        for name, (e, ci) in res:
            say(f"  {t:14s} {name:9s} {e:+.2f} SD  [{ci[0]:+.2f}, {ci[1]:+.2f}]")
        e, ci = res[-1][1]
        if ci[0] > 0:
            v = "survives"
        elif e < 0.5 * base[0]:
            v = "explained by coherence"
        else:
            v = "weakened, not decided"
        verdicts.append(v)
        say(f"  {t:14s} -> {v} (control: {res[-1][0]})")
        m = [i for i, c in enumerate(W["cat"]) if c == "mental_noun"]
        c_ = [i for i, c in enumerate(W["cat"]) if c == "concrete_noun"]
        desc = f"     are mental nouns less well represented?  AUC(concrete > mental): reliability " \
               f"{auc(W['reliability'][c_], W['reliability'][m]):.2f}, gain {auc(W['log_gain'][c_], W['log_gain'][m]):.2f}"
        if have:
            desc += f", rho_c {auc(W['rho_c'][c_], W['rho_c'][m]):.2f}, rho_tau {auc(W['rho_tau'][c_], W['rho_tau'][m]):.2f}"
        say(desc)
        if have:
            say(f"     omega-lens question, AUC(mental > concrete) of strength at omega relative to omega 0: "
                f"pi/2 {auc(W['spec_pi2'][m], W['spec_pi2'][c_]):.2f}, pi {auc(W['spec_pi'][m], W['spec_pi'][c_]):.2f}")
    if verdicts:
        n = sum(v == "survives" for v in verdicts)
        say(f"P12 {'HOLDS' if n >= 2 else 'DOES NOT HOLD'}: survives in {n} of {len(verdicts)} families.")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
