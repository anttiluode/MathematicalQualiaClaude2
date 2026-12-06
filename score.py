"""Score P11 on the broad-lens runs (seconds). Reads runs/<model>/sweep.csv, the two
half-lens sweeps and meta.json; prints the pre-registered verdict and writes
runs/score.txt. Thresholds are the ones written in the README before the run.

    python score.py
"""
import csv
import json
import os

import numpy as np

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
    with open(os.path.join(root, "score.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
