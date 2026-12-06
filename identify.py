"""Experiment 2c: can a word be recognised in ANOTHER model by how its relations change? (P18-P19)

No classifier, no labels. For every word in model A, compare its fingerprint with all 2,758
fingerprints in model B and find the rank of the same word. Random top-1 = 1/2758 = 0.036%.

Fingerprints (from runs/<model>/fingerprints.npz; anchors are the same 256 words in every model):
  position@0.56   S(d) at depth 0.564                 (where the word is, one depth)
  position path   S at all 12 depths                  (where it is, everywhere)
  change          D(d) = S(d+1) - S(d), 11 steps      (how its relations change)
  change shape    D minus its mean over the 11 steps  (how they change, with the net
                                                       displacement S(0.95) - S(0.10) removed)
  change, order shuffled   the 11 steps of each word in B in a random order (control:
                                                       keeps the content of the steps and their
                                                       sum, destroys when they happen)
Each feature is z-scored within its model (label-free); similarity is cosine.

    python identify.py
"""
import os
from itertools import permutations

import numpy as np

TAGS = ["Qwen3-1.7B", "SmolLM2-1.7B", "OLMo-2-1B"]


def z(X):
    X = X - X.mean(0)
    X = X / (X.std(0) + 1e-8)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def features(S, rng=None):
    S = S.astype(np.float32)
    n, D, A = S.shape
    d = np.diff(S, axis=1)
    f = {"position@0.56": S[:, 6], "position path": S.reshape(n, -1), "change": d.reshape(n, -1),
         "change shape": (d - d.mean(1, keepdims=True)).reshape(n, -1)}
    if rng is not None:
        perm = np.stack([rng.permutation(D - 1) for _ in range(n)])
        f["change, order shuffled"] = np.take_along_axis(d, perm[:, :, None], 1).reshape(n, -1)
    return {k: z(v) for k, v in f.items()}


def ranks(XA, XB):
    sim = XA @ XB.T
    true = np.diag(sim)
    return (sim > true[:, None]).sum(1) + 1


def main(root="runs"):
    Z = {t: np.load(os.path.join(root, t, "fingerprints.npz")) for t in TAGS}
    words = [str(w) for w in Z[TAGS[0]]["words"]]
    n = len(words)
    rng = np.random.default_rng(0)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"Experiment 2c: identify the exact word in another model ({n} candidates; random top-1 {100 / n:.3f}%, top-10 {1000 / n:.2f}%)")
    say("  P18: CHANGE alone, top-1 > 1% in all six directed pairs.")
    say("  P19: CHANGE SHAPE (net displacement removed), top-1 > 1% in all six directed pairs.")
    say("")
    F = {t: features(Z[t]["S"]) for t in TAGS}
    Fs = {t: features(Z[t]["S"], rng) for t in TAGS}
    kinds = ["position@0.56", "position path", "change", "change shape", "change, order shuffled"]
    res = {k: [] for k in kinds}
    say(f"  {'A -> B':30s} " + " ".join(f"{k:>24s}" for k in kinds))
    say(f"  {'':30s} " + " ".join(f"{'top1 / top10 / med rank':>24s}" for _ in kinds))
    for A, B in permutations(TAGS, 2):
        row = []
        for k in kinds:
            XB = Fs[B][k] if k == "change, order shuffled" else F[B][k]
            XA = F[A]["change"] if k == "change, order shuffled" else F[A][k]
            r = ranks(XA, XB)
            t1, t10, med = (r == 1).mean() * 100, (r <= 10).mean() * 100, int(np.median(r))
            res[k].append((t1, t10, med, r))
            row.append(f"{t1:6.1f}% {t10:6.1f}% {med:6d}  ")
        say(f"  {A + ' -> ' + B:30s} " + " ".join(f"{x:>24s}" for x in row))
    say("")
    for name, k in (("P18", "change"), ("P19", "change shape")):
        ok = sum(t1 > 1.0 for t1, *_ in res[k])
        say(f"  {name} ({k}): top-1 > 1% in {ok} of 6 pairs -> {'HOLDS' if ok == 6 else 'DOES NOT HOLD'}")

    say("")
    say("Examples, SmolLM2 -> OLMo-2, change shape: the 5 nearest OLMo-2 words to each SmolLM2 word")
    XA, XB = F["SmolLM2-1.7B"]["change shape"], F["OLMo-2-1B"]["change shape"]
    for w in ["elephant", "horse", "bread", "king", "think", "believe", "quickly", "under", "because", "music",
              "angry", "seven", "france", "doctor"]:
        if w in words:
            i = words.index(w)
            s = XA[i] @ XB.T
            top = np.argsort(-s)[:5]
            rk = int((s > s[i]).sum() + 1)
            say(f"    {w:10s} rank of itself {rk:5d}   nearest: {', '.join(words[j] for j in top)}")
    open(os.path.join(root, "identify.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(root, "identify.txt"))


if __name__ == "__main__":
    main()
