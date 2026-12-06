"""Experiment 2a: the large-vocabulary test (P13-P15). No GPU: it reads runs/<model>/words_mid.csv.

The first tests used my hand-picked lists (24 mental vs 52 concrete nouns). Here every measured
word (~4,000 per model) gets its category from WordNet's supersenses (lexicographer files), an
external labelling, and its frequency from wordfreq (real corpus frequency, Zipf scale) instead
of the token-id proxy. Words in my original lists are LEFT OUT of P13/P14, so this is a held-out
replication.

A word's supersense: over all its WordNet synsets (any part of speech), weight each by its
SemCor sense count + 0.5; the supersense with the largest share is the word's, if that share
is >= 0.6 (otherwise the word is too ambiguous and is not labelled).

Groups (fixed before the run):
  mental nouns           noun.cognition, noun.feeling, noun.motive
  concrete nouns         noun.artifact, noun.animal, noun.food, noun.plant, noun.body,
                         noun.object, noun.substance
  non-mental abstract    noun.possession, noun.act, noun.event, noun.state, noun.attribute,
                         noun.time, noun.quantity, noun.relation, noun.process, noun.phenomenon

    python supersense.py              # the real run
    python supersense.py --shuffle    # dry run: lap turns shuffled within each model

Needs: pip install nltk wordfreq ; python -c "import nltk; nltk.download('wordnet')"
"""
import argparse
import csv
import os
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from mq.lexicon import CATEGORIES
from operations import adjusted_diff

MODELS = ["Qwen3-1.7B", "SmolLM2-1.7B", "OLMo-2-1B"]
MENTAL = {"noun.cognition", "noun.feeling", "noun.motive"}
CONCRETE = {"noun.artifact", "noun.animal", "noun.food", "noun.plant", "noun.body", "noun.object", "noun.substance"}
ABSTRACT = {"noun.possession", "noun.act", "noun.event", "noun.state", "noun.attribute", "noun.time",
            "noun.quantity", "noun.relation", "noun.process", "noun.phenomenon"}
PRONOUNS = ["i", "me", "my", "myself", "we", "us", "our", "you", "your", "he", "him", "his",
            "she", "her", "they", "them", "their", "it"]


def supersense(word, wn):
    syn = wn.synsets(word)
    if not syn:
        return None, 0.0
    w = {}
    for s in syn:
        c = sum(l.count() for l in s.lemmas() if l.name().lower() == word) + 0.5
        w[s.lexname()] = w.get(s.lexname(), 0.0) + c
    tot = sum(w.values())
    best = max(w, key=w.get)
    return best, w[best] / tot


def group_of(ss):
    if ss in MENTAL:
        return "mental"
    if ss in CONCRETE:
        return "concrete"
    if ss in ABSTRACT:
        return "abstract"
    return None


def load(root, tag, wn, zipf, shuffle_rng=None):
    R = list(csv.DictReader(open(os.path.join(root, tag, "words_mid.csv"), encoding="utf-8")))
    lex = {w for ws in CATEGORIES.values() for w in ws}
    rows = []
    for r in R:
        w = r["word"].strip().lower()
        if not (w.isalpha() and (len(w) >= 3 or w in PRONOUNS)):
            continue
        z = zipf(w, "en")
        if z <= 0:
            continue
        ss, share = supersense(w, wn)
        rows.append(dict(word=w, zipf=z, lognorm=np.log(float(r["u_norm"])), turn=float(r["lap_turn_mid"]),
                         reliability=float(r["reliability"]), log_gain=float(r["log_gain"]),
                         ss=ss if share >= 0.6 else None, in_lexicon=w in lex))
    # one row per word string (tokenizers can map two ids to the same lowercase word): keep the first
    seen, out = set(), []
    for r in rows:
        if r["word"] not in seen:
            seen.add(r["word"])
            out.append(r)
    if shuffle_rng is not None:
        t = np.array([r["turn"] for r in out])
        shuffle_rng.shuffle(t)
        for r, v in zip(out, t):
            r["turn"] = float(v)
    return out


def W_of(rows, heldout=True):
    """Dict for operations.adjusted_diff. 'logid' slot carries the Zipf frequency here."""
    cat = [group_of(r["ss"]) if (r["ss"] and not (heldout and r["in_lexicon"])) else None for r in rows]
    return {"cat": cat, "logid": np.array([r["zipf"] for r in rows]),
            "lognorm": np.array([r["lognorm"] for r in rows]),
            "turn": np.array([r["turn"] for r in rows]),
            "reliability": np.array([r["reliability"] for r in rows]),
            "log_gain": np.array([r["log_gain"] for r in rows])}


def residual(rows):
    """Lap turn with frequency, unembedding norm, reliability and gain regressed out (z-scored)."""
    X = np.stack([np.ones(len(rows))] + [np.array([r[k] for r in rows]) for k in
                                         ("zipf", "lognorm", "reliability", "log_gain")], 1)
    y = np.array([r["turn"] for r in rows])
    res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return (res - res.mean()) / res.std()


def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None]) + 0.5 * (x[:, None] == y[None])).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--shuffle", action="store_true", help="dry run with lap turns shuffled within each model")
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    from nltk.corpus import wordnet as wn
    from wordfreq import zipf_frequency
    rng = np.random.default_rng(7) if a.shuffle else None
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("Experiment 2a, large vocabulary" + ("   *** DRY RUN: lap turns SHUFFLED ***" if a.shuffle else ""))
    data = {t: load(a.runs, t, wn, zipf_frequency, rng) for t in MODELS}
    for t, rows in data.items():
        g = [group_of(r["ss"]) for r in rows if r["ss"] and not r["in_lexicon"]]
        say(f"  {t}: {len(rows)} words with a frequency; held-out labelled: mental {g.count('mental')}, "
            f"concrete {g.count('concrete')}, non-mental abstract {g.count('abstract')}")

    say("")
    say("P13 mental vs concrete nouns and P14 mental vs non-mental abstract nouns (held-out words):")
    say("  per-word middle-window lap turn; regression on group + Zipf frequency + unembedding norm")
    say("  + half-lens reliability + lens gain, SD units, bootstrap 95% interval. Pass: interval above 0")
    say("  in at least two of the three families.")
    passes = {"P13": 0, "P14": 0}
    for t, rows in data.items():
        W = W_of(rows)
        for name, cb in (("P13", "concrete"), ("P14", "abstract")):
            e, ci = adjusted_diff(W, "turn", "mental", cb, nboot=a.nboot, extra=["reliability", "log_gain"])
            m = [r["turn"] for r, c in zip(rows, W["cat"]) if c == "mental"]
            o = [r["turn"] for r, c in zip(rows, W["cat"]) if c == cb]
            ok = ci[0] > 0
            passes[name] += ok
            say(f"  {name} {t:14s} mental vs {cb:9s}  {e:+.2f} SD [{ci[0]:+.2f}, {ci[1]:+.2f}]  "
                f"raw AUC {auc(m, o):.2f}  {'pass' if ok else 'no'}")
    for name in ("P13", "P14"):
        say(f"  {name} {'HOLDS' if passes[name] >= 2 else 'DOES NOT HOLD'} ({passes[name]} of 3)")

    say("")
    say("P15 do the models agree on WHICH words turn? Spearman correlation of residual lap turns")
    say("  (frequency, norm, reliability, gain regressed out within each model) over shared words;")
    say("  permutation null, 2000 shuffles. Pass: rho > 0.2 and p < 0.001 in all three pairs.")
    res = {t: dict(zip([r["word"] for r in rows], residual(rows))) for t, rows in data.items()}
    ok15 = 0
    prng = np.random.default_rng(11)
    for t1, t2 in combinations(MODELS, 2):
        shared = sorted(set(res[t1]) & set(res[t2]))
        x = np.array([res[t1][w] for w in shared])
        y = np.array([res[t2][w] for w in shared])
        rho = spearmanr(x, y).statistic
        null = [spearmanr(x, prng.permutation(y)).statistic for _ in range(2000)]
        p = (np.sum(np.abs(null) >= abs(rho)) + 1) / 2001
        ok = rho > 0.2 and p < 0.001
        ok15 += ok
        say(f"  {t1} vs {t2}: {len(shared)} shared words, rho {rho:+.3f}, p {p:.4f}  {'pass' if ok else 'no'}")
    say(f"  P15 {'HOLDS' if ok15 == 3 else 'DOES NOT HOLD'} ({ok15} of 3 pairs)")

    say("")
    say("Descriptive (no thresholds): mean residual lap turn (SD units) by WordNet supersense,")
    say("all words incl. the original lists, supersenses with >= 15 words in every model:")
    prof = {}
    for t, rows in data.items():
        z = residual(rows)
        for r, v in zip(rows, z):
            if r["ss"]:
                prof.setdefault(r["ss"], {}).setdefault(t, []).append(v)
    keep = [s for s, d in prof.items() if all(len(d.get(t, [])) >= 15 for t in MODELS)]
    keep.sort(key=lambda s: -np.mean([np.mean(prof[s][t]) for t in MODELS]))
    say(f"  {'supersense':20s} " + " ".join(f"{t:>14s}" for t in MODELS) + "   n (Qwen)")
    for s in keep:
        grp = group_of(s) or ""
        say(f"  {s:20s} " + " ".join(f"{np.mean(prof[s][t]):+14.2f}" for t in MODELS)
            + f"   {len(prof[s]['Qwen3-1.7B']):5d}  {grp}")
    M = np.array([[np.mean(prof[s][t]) for s in keep] for t in MODELS])
    for (i, t1), (j, t2) in combinations(list(enumerate(MODELS)), 2):
        say(f"  supersense profile correlation {t1} vs {t2}: r = {np.corrcoef(M[i], M[j])[0, 1]:+.2f}")

    say("")
    say("Descriptive: pronouns (self / other), residual lap turn in SD units (0 = average word):")
    for t, rows in data.items():
        z = dict(zip([r["word"] for r in rows], residual(rows)))
        say(f"  {t:14s} " + "  ".join(f"{p} {z[p]:+.1f}" for p in PRONOUNS if p in z))

    out = os.path.join(a.runs, "supersense_dryrun.txt" if a.shuffle else "supersense.txt")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
