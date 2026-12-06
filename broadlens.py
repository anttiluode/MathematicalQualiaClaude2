"""The broad lens: rebuild the J-lens the way both papers do, then re-ask the one question.

Gurnee et al. average the J-lens over 1,000 pretraining-like passages of 128 tokens;
Murphy & Brostow over 256 WikiText-103 passages, and report that lenses built from two
halves of the corpus agree at Spearman 0.98-1.00. Our first repo used 8 short hand-written
sentences on one theme, and its "things stay put in the middle" result changed when those
sentences changed (P7: passed in Qwen3 and SmolLM2, failed in OLMo-2). This script removes
that confound.

For each model:
  1. the SAME N WikiText-103 paragraphs (chosen once, seed 0, saved to passages.json),
     each cut to its first 128 tokens in that model's tokenizer;
  2. J-lens for every layer, accumulated passage by passage into two halves
     (even / odd passages), checkpointed so the run can be stopped and resumed;
  3. the full lens and each half-lens saved, and the depth sweep (sweep.py) run on all three;
  4. split-half reliability of the lens itself (cosine between the two half-lenses' word vectors).

    python broadlens.py                                   # all three models, overnight
    python broadlens.py --models Qwen/Qwen3-1.7B          # one model
    python score.py                                       # verdicts, afterwards (seconds)

Each passage is 144 tokens; the first 16 positions (attention sinks) are not averaged, as in
Ostrow et al. (2026). Writes runs/<model>/words_mid.csv: per word, the median lap turn over the
middle-window loops plus the P12 covariates (half-lens reliability, lens gain).

Cost: N x hidden/rows backward passes per model (32 x 128 = 4096 at the defaults).
Not timed on an RTX 3060; my guess is 2-4 hours per model. Stop any time with Ctrl+C
and re-run the same command: it resumes from the last checkpoint.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

from mq.jlens import compute_jlens
from mq.model_io import load, readout_vectors, pick_words

MODELS = {
    "Qwen/Qwen3-1.7B": "Qwen3-1.7B",
    "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
    "allenai/OLMo-2-0425-1B": "OLMo-2-1B",
}


def wikitext_passages(n, seed=0, min_chars=1000, exclude=()):
    """N paragraphs from WikiText-103 (validation split, raw), long enough for 128 tokens."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ex = set(exclude)
    paras = [t.strip() for t in ds["text"]
             if len(t.strip()) >= min_chars and not t.strip().startswith("=") and t.strip() not in ex]
    rng = random.Random(seed)
    rng.shuffle(paras)
    return paras[:n]


def passage_ids(tok, texts, T=128):
    out = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)[:T]
        out.append(ids)
    return out


def split_half_reliability(model, tok, JA, JB, n_words=2000):
    """Per layer: median over words of cos(v_A, v_B), the same word's lens vector from the
    two half-lenses. 1.0 = the halves agree perfectly."""
    ids, _ = pick_words(tok, n_words)
    U = readout_vectors(model, ids)
    out = []
    for l in range(JA.shape[0]):
        a, b = U @ JA[l].float(), U @ JB[l].float()
        c = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)
        out.append(float(c.median()))
    return out


MID = (0.35, 0.60)


def mid_words(model, tok, J, JA, JB, a, log):
    """Per word, over every loop starting in the pre-registered middle window: median lap
    turn, plus two per-word quality covariates for P12 (after Ostrow et al. Eq. 12, which
    shows low-coherence words get small, noise-dominated lens vectors):
      reliability = median over the loops' layers of cos(v_halfA, v_halfB)  (lens SNR)
      log_gain    = mean over those layers of log(|u J_l| / |u|)             (lens strength)"""
    import sweep as sw
    from mq import geometry as geo
    from mq.lexicon import category_of
    ids, words, U = sw.words_and_U(model, tok, 300 if a.smoke else a.words)
    N, L, w = len(words), J.shape[0], 2
    V = [geo.unit_rows((U @ J[l].float()).numpy()).astype(np.float32) for l in range(L)]
    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    train, test = perm[:N // 2], perm[N // 2:]
    turns, layers_used = [], set()
    for s_ in range(w, L):
        for st in range(1, L):
            bands = [list(range(st + j * s_, st + j * s_ + w)) for j in range(3)]
            if bands[-1][-1] > L - 1:
                break
            if not (MID[0] <= (st + 1) / L <= MID[1]):
                continue
            X = {b: geo.prep(np.mean([V[l] for l in ls], 0)) for b, ls in zip("SWM", bands)}
            P = sw.fast_basis([X[b] for b in "SWM"], sa_k(a))
            Y = {b: X[b] @ P for b in "SWM"}
            H, _, _ = geo.loop_maps(Y, ["S", "W", "M"], train, test)
            turns.append(geo.lap_turn(Y["S"], H))
            layers_used.update(l for b in bands for l in b)
    if not turns:
        log("  (no loops in the middle window)")
        return None
    turn = np.median(np.stack(turns), 0)
    lu = sorted(layers_used)
    un = U.norm(dim=1).numpy()
    rel, gain = [], []
    for l in lu:
        A_, B_ = (U @ JA[l].float()).numpy(), (U @ JB[l].float()).numpy()
        rel.append(np.sum(A_ * B_, 1) / (np.linalg.norm(A_, axis=1) * np.linalg.norm(B_, axis=1) + 1e-12))
        gain.append(np.log(np.linalg.norm((U @ J[l].float()).numpy(), axis=1) / (un + 1e-12) + 1e-12))
    cat = category_of()
    rows = [dict(word=words[i], token_id=ids[i], cat=cat.get(words[i]) or "", lap_turn_mid=float(turn[i]),
                 reliability=float(np.median([r[i] for r in rel])), log_gain=float(np.mean([g[i] for g in gain])),
                 u_norm=float(un[i])) for i in range(N)]
    log(f"  middle window: {len(turns)} loops over layers {lu[0]}-{lu[-1]}; "
        f"median word reliability {np.median([r['reliability'] for r in rows]):.2f}")
    return rows


def sa_k(a):
    return 16 if a.smoke else 128


def run_model(model_id, tag, a, texts, log):
    out = os.path.join(a.out, tag)
    os.makedirs(out, exist_ok=True)
    full_p = os.path.join(out, f"jlens_{tag}_broad_n{a.passages}.pt")
    hA = os.path.join(out, "halfA")
    hB = os.path.join(out, "halfB")
    if a.smoke:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tests"))
        from tiny_qwen import ToyTok, tiny_model
        tok = ToyTok()
        model = tiny_model(len(tok), hidden=48, layers=10)
    else:
        log(f"[{tag}] loading {model_id}")
        model, tok = load(model_id, a.device, a.dtype)
    ctx = passage_ids(tok, texts, a.tokens)
    lens = [len(c) for c in ctx]
    log(f"[{tag}] {len(ctx)} passages, tokens per passage min {min(lens)} median {sorted(lens)[len(lens)//2]}")

    if not os.path.exists(full_p):
        ck = os.path.join(out, "checkpoint.pt")
        if os.path.exists(ck):
            st = torch.load(ck)
            log(f"[{tag}] resuming from passage {st['done']}")
        else:
            st = {"done": 0, "sum": [None, None], "n": [0, 0]}
        t0 = time.time()
        first = st["done"]
        for i in range(st["done"], len(ctx)):
            Ji = compute_jlens(model, [ctx[i]], rows=a.rows, skip=a.skip, log=lambda *x: None)
            h = i % 2
            st["sum"][h] = Ji if st["sum"][h] is None else st["sum"][h] + Ji
            st["n"][h] += 1
            st["done"] = i + 1
            el = (time.time() - t0) / 60
            per = el / (i + 1 - first)
            log(f"[{tag}] passage {i+1}/{len(ctx)}  {el:.1f} min this session, "
                f"eta {per * (len(ctx) - i - 1):.0f} min")
            if (i + 1) % a.ckpt_every == 0 or i + 1 == len(ctx):
                torch.save(st, ck + ".tmp")
                os.replace(ck + ".tmp", ck)
        JA = st["sum"][0] / st["n"][0]
        JB = st["sum"][1] / st["n"][1]
        J = (st["sum"][0] + st["sum"][1]) / (st["n"][0] + st["n"][1])
        os.makedirs(hA, exist_ok=True)
        os.makedirs(hB, exist_ok=True)
        torch.save(J.half(), full_p)
        torch.save(JA.half(), os.path.join(hA, f"jlens_{tag}_halfA.pt"))
        torch.save(JB.half(), os.path.join(hB, f"jlens_{tag}_halfB.pt"))
        os.remove(ck)
    J = torch.load(full_p).float()
    JA = torch.load(os.path.join(hA, f"jlens_{tag}_halfA.pt")).float()
    JB = torch.load(os.path.join(hB, f"jlens_{tag}_halfB.pt")).float()

    rel = split_half_reliability(model, tok, JA, JB, n_words=200 if a.smoke else 2000)
    L = J.shape[0]
    log(f"[{tag}] split-half lens reliability (median cos per layer): "
        + " ".join(f"{r:.2f}" for r in rel))

    # depth sweep on the full lens and on each half
    import sweep as sw
    sa = sw.build_args([])
    sa.words = 300 if a.smoke else a.words
    for d, Jx, name in [(out, J, "full"), (hA, JA, "halfA"), (hB, JB, "halfB")]:
        if os.path.exists(os.path.join(d, "sweep.csv")) and not a.smoke:
            log(f"[{tag}] sweep ({name}) already done")
            continue
        log(f"[{tag}] depth sweep on the {name} lens")
        rows, adj = sw.run_sweep(model, tok, Jx, sa, log=log)
        sw.save(rows, adj, d, f"{tag} broad lens ({name})")
        if name == "full":
            sw.summarise(rows, adj, log=log)
    rows = mid_words(model, tok, J, JA, JB, a, log)
    if rows:
        import csv
        with open(os.path.join(out, "words_mid.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"model": model_id, "tag": tag, "layers": L, "passages": len(ctx),
                   "tokens_per_passage": a.tokens, "skip": a.skip,
                   "split_half_reliability": rel}, f, indent=1)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--passages", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=144,
                    help="tokens per passage; the first --skip are attention-sink positions and are not averaged")
    ap.add_argument("--rows", type=int, default=16, help="cotangent rows per backward pass (VRAM vs speed)")
    ap.add_argument("--skip", type=int, default=16,
                    help="source positions excluded from the average (Ostrow et al. skip 16: attention sinks)")
    ap.add_argument("--words", type=int, default=4000)
    ap.add_argument("--ckpt_every", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, toy passages")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "broadlens_log.txt"), "a", encoding="utf-8")

    def log(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    pp = os.path.join(a.out, "passages.json")
    if os.path.exists(pp):
        texts = json.load(open(pp, encoding="utf-8"))
    else:
        if a.smoke:
            texts = [" ".join(["dog water music king red run river bread star"] * 3)] * a.passages
        else:
            texts = wikitext_passages(a.passages)
        json.dump(texts, open(pp, "w", encoding="utf-8"), indent=1)
    assert len(texts) == a.passages, f"{pp} has {len(texts)} passages; delete it or pass --passages {len(texts)}"
    log(f"{len(texts)} passages (WikiText-103 validation, seed 0), {a.tokens} tokens each")
    for mid in a.models.split(","):
        tag = MODELS.get(mid, mid.split("/")[-1])
        run_model(mid, tag if not a.smoke else "tiny", a, texts, log)
    log("all done; now run: python score.py")


if __name__ == "__main__":
    main()
