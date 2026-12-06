"""Experiment 2b: semantic transport. Does HOW a word's relations change through depth carry
information that WHERE it is does not - and is that "how" shared across models?

Why not the lap turn: in one loop every word is turned by the same fitted rotation H; a word's
turn only says how much it sits in H's turning planes (Sol's point). Here each word gets its
own trajectory, and no rotation is fitted at all.

Fingerprint. 256 anchor words (fixed, seed 0, frequent, shared by all three models, never
evaluated). At 12 relative depths d = 0.10 ... 0.95, each word's broad-lens vector j_w(l) is
compared with every anchor's (centred cosines, Murphy & Brostow style):
    S_w(d) = [cos(j_w, j_a1), ..., cos(j_w, j_a256)]        (relational position at depth d)
    D_w(d) = S_w(d+1) - S_w(d)                               (how those relations change)
Because the anchors are the same words in every model, S and D are directly comparable across
models: no alignment, no rotation.

Two stages:
    python fingerprints.py extract     # on the RTX 3060 machine: needs the cached broad lenses
                                       # (runs/<model>/jlens_*_broad_n32.pt); writes
                                       # runs/<model>/fingerprints.npz (about 18 MB each, push it)
    python fingerprints.py analyze     # anywhere, minutes: P16, P17 on noun supersenses (primary)
    python fingerprints.py analyze --classes all     # all word classes (descriptive)

Labels: each word's WordNet supersense (dominant >= 60% of its SemCor-weighted senses), classes
with >= 30 evaluation words.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

MODELS = {"Qwen/Qwen3-1.7B": "Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
          "allenai/OLMo-2-0425-1B": "OLMo-2-1B"}
DEPTHS = np.round(np.linspace(0.10, 0.95, 12), 3)
N_ANCHORS = 256


# ---------------------------------------------------------------- shared words and anchors

def word_ids(root, tag):
    out = {}
    for r in csv.DictReader(open(os.path.join(root, tag, "words_mid.csv"), encoding="utf-8")):
        w = r["word"].strip().lower()
        if w.isalpha() and w not in out:
            out[w] = int(r["token_id"])
    return out


def shared_words_and_anchors(root, tags, zipf=None):
    ids = {t: word_ids(root, t) for t in tags}
    shared = sorted(set.intersection(*[set(v) for v in ids.values()]))
    rng = np.random.default_rng(0)
    pool = [w for w in shared if len(w) >= 3 and (zipf is None or zipf(w, "en") >= 3.5)]
    anchors = sorted(rng.choice(pool, size=min(N_ANCHORS, len(pool) // 4), replace=False).tolist())
    evalw = [w for w in shared if w not in set(anchors)]
    return ids, evalw, anchors


# ---------------------------------------------------------------- extract (needs the lens)

def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def fingerprint(U_words, U_anch, J, depths):
    """U_*: (n, d) readout vectors (numpy); J: (L, d, d) torch or numpy. Returns S (n_w, len(depths), n_a)
    and self (n_w, len(depths)-1): cosine of each word's own lens vector between consecutive depths."""
    L = J.shape[0]
    S, prev, selfc = [], None, []
    for f in depths:
        l = int(round(f * (L - 1)))
        Jl = np.asarray(J[l], dtype=np.float32)
        V = np.concatenate([U_words, U_anch], 0) @ Jl
        V = unit(V)
        V = unit(V - V.mean(0, keepdims=True))
        Vw, Va = V[:len(U_words)], V[len(U_words):]
        S.append(Vw @ Va.T)
        raw = unit(U_words @ Jl)
        if prev is not None:
            selfc.append(np.sum(raw * prev, 1))
        prev = raw
    return np.stack(S, 1).astype(np.float16), np.stack(selfc, 1).astype(np.float16)


def extract(a):
    import torch
    from mq.model_io import load, readout_vectors
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        zipf_frequency = None
    tags = list(MODELS.values())
    ids, evalw, anchors = shared_words_and_anchors(a.runs, tags, zipf_frequency)
    json.dump({"eval_words": evalw, "anchors": anchors, "depths": DEPTHS.tolist()},
              open(os.path.join(a.runs, "fingerprint_words.json"), "w"), indent=0)
    print(f"{len(evalw)} evaluation words, {len(anchors)} anchors shared by all three models")
    for mid, tag in MODELS.items():
        out = os.path.join(a.runs, tag)
        jp = [f for f in os.listdir(out) if f.startswith(f"jlens_{tag}_broad") and f.endswith(".pt")]
        if not jp:
            print(f"[{tag}] no broad lens found in {out}; skipped")
            continue
        J = torch.load(os.path.join(out, jp[0])).float().numpy()
        print(f"[{tag}] loading {mid} for its readout vectors")
        model, tok = load(mid, a.device, a.dtype)
        Uw = readout_vectors(model, [ids[tag][w] for w in evalw]).numpy()
        Ua = readout_vectors(model, [ids[tag][w] for w in anchors]).numpy()
        S, selfc = fingerprint(Uw, Ua, J, DEPTHS)
        np.savez_compressed(os.path.join(out, "fingerprints.npz"), S=S, self=selfc,
                            words=np.array(evalw), anchors=np.array(anchors), depths=DEPTHS,
                            layers=np.array([int(round(f * (J.shape[0] - 1))) for f in DEPTHS]))
        print(f"[{tag}] wrote fingerprints.npz  S {S.shape}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- analyze

def supersense_labels(words, min_n=30):
    from nltk.corpus import wordnet as wn
    lab = []
    for w in words:
        syn = wn.synsets(w)
        if not syn:
            lab.append(None)
            continue
        c = {}
        for s in syn:
            c[s.lexname()] = c.get(s.lexname(), 0) + sum(l.count() for l in s.lemmas() if l.name().lower() == w) + 0.5
        best = max(c, key=c.get)
        lab.append(best if c[best] / sum(c.values()) >= 0.6 else None)
    counts = {}
    for x in lab:
        if x:
            counts[x] = counts.get(x, 0) + 1
    return [x if x and counts[x] >= min_n else None for x in lab]


def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def feats(S):
    """S: (n, D, A) -> dict of feature matrices, each z-scored within the model (label-free)."""
    n, D, A = S.shape
    S = S.astype(np.float32)
    out = {f"static@{d}": zscore(S[:, i]) for i, d in enumerate(DEPTHS)}
    out["dynamic"] = zscore(np.diff(S, axis=1).reshape(n, (D - 1) * A))
    return out


def clf(blocks=None):
    """PCA(100) + logistic regression; with blocks=[(start, stop), ...] each block gets its own
    PCA(100), so position and change get equal capacity."""
    from sklearn.compose import ColumnTransformer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    if not blocks:
        return make_pipeline(PCA(n_components=100, random_state=0), LogisticRegression(C=0.5, max_iter=3000))
    ct = ColumnTransformer([(f"b{i}", PCA(n_components=100, random_state=0), list(range(a, b)))
                            for i, (a, b) in enumerate(blocks)])
    return make_pipeline(ct, LogisticRegression(C=0.5, max_iter=3000))


def cv_acc(X, y, repeats, seed0=0, blocks=None):
    """Mean accuracy per repeat of stratified 5-fold CV (same folds for every feature set)."""
    from sklearn.model_selection import StratifiedKFold
    accs = []
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed0 + r)
        a = []
        for tr, te in skf.split(X, y):
            m = clf(blocks).fit(X[tr], y[tr])
            a.append((m.predict(X[te]) == y[te]).mean())
        accs.append(np.mean(a))
    return np.array(accs)


def analyze(a):
    tags = [t for t in MODELS.values() if os.path.exists(os.path.join(a.runs, t, "fingerprints.npz"))]
    if not tags:
        sys.exit("no runs/<model>/fingerprints.npz yet: run `python fingerprints.py extract` first")
    Z = {t: np.load(os.path.join(a.runs, t, "fingerprints.npz")) for t in tags}
    words = [str(w) for w in Z[tags[0]]["words"]]
    for t in tags:
        assert [str(w) for w in Z[t]["words"]] == words, "word lists differ between models"
    lab = supersense_labels(words)
    if a.classes == "nouns":            # primary: part of speech held constant, so only meaning can separate
        lab = [x if (x and x.startswith("noun.")) else None for x in lab]
    keep = np.array([x is not None for x in lab])
    y_all = np.array([x or "" for x in lab])
    y = y_all[keep]
    classes, cnt = np.unique(y, return_counts=True)
    chance = cnt.max() / cnt.sum()
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"Experiment 2b, semantic transport, classes = {a.classes}"
        f"{' (PRIMARY, pre-registered)' if a.classes == 'nouns' else ' (descriptive)'}"
        f"{'   *** ' + a.tag + ' ***' if a.tag else ''}")
    say(f"  {len(words)} evaluation words, {keep.sum()} with a supersense class; {len(classes)} classes; "
        f"majority-class chance {chance:.3f}")
    F = {t: feats(Z[t]["S"][keep]) for t in tags}

    # ---- P16: does the change through depth add information beyond the best single depth?
    say("")
    say("P16 does HOW a word's relations change add class information beyond WHERE it is at the best depth?")
    say(f"    supersense classification, logistic regression, {a.repeats} x stratified 5-fold CV, same folds throughout.")
    say("    position = anchor-cosines at the best single depth (chosen on these same folds: favours position)")
    say("    position + change          = position (PCA 100) + depth-to-depth changes (PCA 100)")
    say("    position + shuffled change = the same, with the change rows shuffled across words (same size, no link)")
    say("    Pass per model: (position + change) - (position + shuffled change) >= +0.02 accuracy and positive in")
    say("    >= 90% of repeats. P16 holds if it passes in at least two of the three families.")
    n16 = 0
    prng = np.random.default_rng(3)
    for t in tags:
        st = {k: cv_acc(X, y, a.repeats) for k, X in F[t].items() if k.startswith("static@")}
        bk = max(st, key=lambda k: st[k].mean())
        P, Dn = F[t][bk], F[t]["dynamic"]
        blocks = [(0, P.shape[1]), (P.shape[1], P.shape[1] + Dn.shape[1])]
        pc = cv_acc(np.concatenate([P, Dn], 1), y, a.repeats, blocks=blocks)
        ps = cv_acc(np.concatenate([P, Dn[prng.permutation(len(Dn))]], 1), y, a.repeats, blocks=blocks)
        diff = pc - ps
        ok = diff.mean() >= 0.02 and (diff > 0).mean() >= 0.9
        n16 += ok
        say(f"  {t:14s} position ({bk}) {st[bk].mean():.3f}   position+change {pc.mean():.3f}   "
            f"position+shuffled {ps.mean():.3f}   gain {diff.mean():+.3f} (positive in {(diff > 0).mean():.0%})  "
            f"{'pass' if ok else 'no'}")
        say("     position accuracy by depth: " + " ".join(f"{k.split('@')[1]}:{v.mean():.3f}" for k, v in st.items()))
    say(f"  P16 {'HOLDS' if n16 >= 2 else 'DOES NOT HOLD'} ({n16} of {len(tags)})")

    # ---- P17: does the 'how' transfer between models?
    say("")
    say("P17 transfer of the DYNAMIC fingerprint (changes only, no single-depth position) between models:")
    say("    train on model A's fingerprints of half the words, test on model B's fingerprints of the")
    say("    other half; 5 random halvings; null: test labels permuted (2000x). Pass per directed pair:")
    say("    mean accuracy above the null's 99th percentile. P17 holds if all directed pairs pass.")
    from sklearn.model_selection import StratifiedShuffleSplit
    rng = np.random.default_rng(5)
    n17, n_pairs = 0, 0
    for A in tags:
        for B in tags:
            if A == B:
                continue
            res = {}
            sk = min((k for k in F[A] if k.startswith("static@")), key=lambda k: abs(float(k.split("@")[1]) - 0.5))
            for kind in ("dynamic", "static@0.5"):
                kA = "dynamic" if kind == "dynamic" else sk
                accs, preds = [], []
                for sp, (tr, te) in enumerate(StratifiedShuffleSplit(5, test_size=0.5, random_state=0)
                                              .split(F[A][kA], y)):
                    m = clf().fit(F[A][kA][tr], y[tr])
                    p = m.predict(F[B][kA][te])
                    accs.append((p == y[te]).mean())
                    preds.append((p, y[te]))
                null = []
                for _ in range(2000):
                    null.append(np.mean([(p == rng.permutation(yt)).mean() for p, yt in preds]))
                res[kind] = (np.mean(accs), np.percentile(null, 99))
            ok = res["dynamic"][0] > res["dynamic"][1]
            n17 += ok
            n_pairs += 1
            say(f"  {A:14s} -> {B:14s} dynamic {res['dynamic'][0]:.3f} (null 99% {res['dynamic'][1]:.3f})  "
                f"static@0.5 {res['static@0.5'][0]:.3f}   {'pass' if ok else 'no'}")
    say(f"  P17 {'HOLDS' if n17 == n_pairs else 'DOES NOT HOLD'} ({n17} of {n_pairs})")

    # ---- descriptive: an H-free turning measure, and antonyms / synonyms
    say("")
    say("Descriptive: per-word relational drift |D_w| (summed over depth; no fitted rotation).")
    drift = {t: np.linalg.norm(np.diff(Z[t]["S"].astype(np.float32), axis=1), axis=2).sum(1) for t in tags}
    from scipy.stats import spearmanr
    for i, A in enumerate(tags):
        for B in tags[i + 1:]:
            say(f"  drift rank agreement {A} vs {B}: rho {spearmanr(drift[A], drift[B]).statistic:+.3f}")
    for t in tags:
        R = {r["word"].strip().lower(): float(r["lap_turn_mid"]) for r in
             csv.DictReader(open(os.path.join(a.runs, t, "words_mid.csv"), encoding="utf-8"))}
        x = [R.get(w, np.nan) for w in words]
        ok = np.isfinite(x)
        say(f"  {t}: drift vs middle-window lap turn: rho {spearmanr(np.array(x)[ok], drift[t][ok]).statistic:+.3f}")
    say("  mean drift by class (SD units within model):")
    for c in classes:
        idx = np.where(keep)[0][y == c]
        say(f"    {c:20s} " + " ".join(f"{t.split('-')[0]:>8s} {((drift[t] - drift[t].mean()) / drift[t].std())[idx].mean():+.2f}"
                                       for t in tags) + f"   n={len(idx)}")
    try:
        from nltk.corpus import wordnet as wn
        widx = {w: i for i, w in enumerate(words)}
        ant, syn = set(), set()
        for w in words:
            for s in wn.synsets(w):
                for l in s.lemmas():
                    for o in l.antonyms():
                        o = o.name().lower()
                        if o in widx and o != w:
                            ant.add(tuple(sorted((w, o))))
                    for l2 in s.lemmas():
                        o = l2.name().lower()
                        if o in widx and o != w:
                            syn.add(tuple(sorted((w, o))))
        syn -= ant
        rp = [(words[i], words[j]) for i, j in rng.integers(0, len(words), (3000, 2)) if i != j]
        say(f"  antonym pairs {len(ant)}, synonym pairs {len(syn)}, random pairs {len(rp)}:")
        for t in tags:
            Dz = np.diff(Z[t]["S"].astype(np.float32), axis=1).reshape(len(words), -1)
            Dz = unit(Dz - Dz.mean(0))
            Sm = unit(Z[t]["S"][:, 6].astype(np.float32))      # depth DEPTHS[6] = 0.564
            def m(P, X):
                return np.mean([float(X[widx[p]] @ X[widx[q]]) for p, q in P]) if P else float("nan")
            say(f"    {t:14s} similarity of CHANGE: antonyms {m(ant, Dz):+.3f}  synonyms {m(syn, Dz):+.3f}  "
                f"random {m(rp, Dz):+.3f}   | of POSITION (d={DEPTHS[6]}): antonyms {m(ant, Sm):+.3f}  "
                f"synonyms {m(syn, Sm):+.3f}  random {m(rp, Sm):+.3f}")
    except Exception as e:  # noqa: BLE001
        say(f"  (antonym/synonym check skipped: {e})")

    out = os.path.join(a.runs, f"fingerprints_{a.classes}{'_' + a.tag if a.tag else ''}.txt")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["extract", "analyze"])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tag", default="", help="label for the output file (used by dry runs)")
    ap.add_argument("--classes", choices=["nouns", "all"], default="nouns",
                    help="nouns (primary: noun supersenses only, part of speech held constant) or all")
    a = ap.parse_args()
    if a.mode == "extract":
        import torch
        a.device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        extract(a)
    else:
        analyze(a)


if __name__ == "__main__":
    main()
