"""Operation swap bench: can an OPERATION held in the J-space be swapped, and does
one operation direction transfer across content it was not chosen on?

Gurnee et al. (2026, App. A.24.2) show one case: on "(4+17)*2+7=" Sonnet 4.5 holds a
fused "doubled" node, and swapping its J-lens coordinates for "tripled" flips the
answer to 70. They also find the first addition runs OUTSIDE the J-space.

Here, on a small open model:
  1. readout   : does the operation word show up in the J-lens at all?
  2. selection : per operation, pick the word pair whose lens vectors best tell the two
                 operations apart on the SYMBOLIC prompts only (no outcomes used).
  3. swap      : exchange the two words' lens coordinates at every position over a band
                 of layers; score the model's actual numeric answer.
  4. transfer  : the same pair on NAMED prompts ("Double 7 is") and IMPLICIT prompts
                 ("A duck has 2 legs. So 7 ducks have") it was not selected on.
  Controls: a physical-verb pair (throw/carry) and a random-direction pair, same procedure.

Success = the patched greedy answer equals the counterfactual answer (e.g. 21*3+7 = 70).
A number is scored, so "the model now says the word triple" does not count; only a
changed computation does.

    python swap.py                                   # Qwen3-1.7B, cached J-lens(es)
    python swap.py --jlens results/jlens_Qwen3-1.7B_c8.pt,results_abs/jlens_Qwen3-1.7B_abstract_c8.pt
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import torch

from mq.model_io import load, parts, readout_vectors
from mq.swap import (swap_op, patched, greedy, parse_int, answer_logprob,
                     hidden_at_last, lens_readout)

# ---------------------------------------------------------------- operations

OPS = {
    "double": {
        "pairs": [("double", "triple"), ("doubled", "tripled"), ("twice", "thrice"),
                  ("doubling", "tripling")],
        "families": {
            # side A holds operation A (x2), side B holds operation B (x3)
            "symbolic": {
                "A": ("({a}+{b})*2+{c}=", "", lambda a, b, c: (a + b) * 2 + c, lambda a, b, c: (a + b) * 3 + c),
                "B": ("({a}+{b})*3+{c}=", "", lambda a, b, c: (a + b) * 3 + c, lambda a, b, c: (a + b) * 2 + c),
            },
            "named": {
                "A": ("Double {n} is", " ", lambda n: 2 * n, lambda n: 3 * n),
                "B": ("Triple {n} is", " ", lambda n: 3 * n, lambda n: 2 * n),
            },
            "implicit": {
                "A": [("Each bicycle has 2 wheels. So {n} bicycles have", " ", lambda n: 2 * n, lambda n: 3 * n),
                      ("A duck has 2 legs. So {n} ducks have", " ", lambda n: 2 * n, lambda n: 3 * n)],
                "B": [("Each tricycle has 3 wheels. So {n} tricycles have", " ", lambda n: 3 * n, lambda n: 2 * n),
                      ("A stool has 3 legs. So {n} stools have", " ", lambda n: 3 * n, lambda n: 2 * n)],
            },
        },
    },
    "add": {
        "pairs": [("plus", "minus"), ("add", "subtract"), ("added", "subtracted"),
                  ("sum", "difference"), ("increase", "decrease"), ("more", "fewer")],
        "families": {
            "symbolic": {
                "A": ("{a}+{b}=", "", lambda a, b: a + b, lambda a, b: a - b),
                "B": ("{a}-{b}=", "", lambda a, b: a - b, lambda a, b: a + b),
            },
            "named": {
                "A": ("{a} plus {b} equals", " ", lambda a, b: a + b, lambda a, b: a - b),
                "B": ("{a} minus {b} equals", " ", lambda a, b: a - b, lambda a, b: a + b),
            },
            "implicit": {
                "A": [("Tom had {a} apples and found {b} more. Now Tom has", " ", lambda a, b: a + b, lambda a, b: a - b),
                      ("The bus had {a} people. At the stop, {b} got on. Now the bus has", " ", lambda a, b: a + b, lambda a, b: a - b)],
                "B": [("Tom had {a} apples and lost {b} of them. Now Tom has", " ", lambda a, b: a - b, lambda a, b: a + b),
                      ("The bus had {a} people. At the stop, {b} got off. Now the bus has", " ", lambda a, b: a - b, lambda a, b: a + b)],
            },
        },
    },
}

CONTROL_VERBS = [("throw", "carry"), ("run", "walk"), ("cut", "cook"), ("push", "pull")]


def make_items(op, n, rng):
    """List of dicts: op, family, side, prompt, prefix, o (answer), cf (counterfactual)."""
    items = []
    for fam, sides in OPS[op]["families"].items():
        for side, spec in sides.items():
            specs = spec if isinstance(spec, list) else [spec]
            seen = set()
            k = 0
            while k < n:
                tmpl, prefix, fo, fc = specs[k % len(specs)]
                if op == "double":
                    if fam == "symbolic":
                        args = (rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9))
                    else:
                        args = (rng.randint(4, 19),)
                else:
                    args = (rng.randint(20, 60), rng.randint(2, 15))
                key = (tmpl, args)
                if key in seen:
                    continue
                seen.add(key)
                names = ["a", "b", "c"] if len(args) > 1 else ["n"]
                prompt = tmpl.format(**dict(zip(names, args)))
                items.append(dict(op=op, family=fam, side=side, prompt=prompt, prefix=prefix,
                                  o=fo(*args), cf=fc(*args)))
                k += 1
    return items


# ---------------------------------------------------------------- helpers

def single_token(tok, w):
    ids = tok.encode(" " + w, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def parse_bands(spec, L):
    out = []
    for s in spec.split(","):
        a, b = (int(x) for x in s.split("-"))
        out.append(list(range(max(a, 1), min(b, L - 1) + 1)))
    return out


def load_J(paths):
    Js = []
    for p in paths:
        if os.path.exists(p):
            Js.append(torch.load(p).float())
            print(f"  J-lens: {p}")
        else:
            print(f"  (missing, skipped) {p}")
    if not Js:
        sys.exit("no J-lens cache found; run holonomy.py first or pass --jlens")
    return sum(Js) / len(Js), len(Js)


def pair_ops(J, U_pair, band, dev):
    """Per-layer (V, Ginv) for a word pair. U_pair: (2, d) readout vectors."""
    ops = {}
    for l in band:
        V = (U_pair @ J[l]).to(dev)
        ops[l] = swap_op(V[0], V[1])
    return ops


def random_ops(J, U_pair, band, dev, seed):
    """Random pair with the SAME Gram matrix as the word pair (same norms and the same
    angle between them), so the swap is exactly as well or badly conditioned and the
    edit has the same scale; only the directions are random.  (Fixed Dec 6 after the
    SmolLM2 run: an unmatched random pair is near-orthogonal and needs a much smaller
    edit, which made alpha = 2 controls meaningless.)"""
    g = torch.Generator().manual_seed(seed)
    ops = {}
    for l in band:
        V = U_pair @ J[l]
        G = V @ V.T                                     # 2 x 2 Gram of the word pair
        Lc = torch.linalg.cholesky(G + 1e-9 * torch.eye(2) * G.trace())
        Q, _ = torch.linalg.qr(torch.randn(V.shape[1], 2, generator=g))
        R = (Q @ Lc.T).T                                # rows: same norms, same angle
        R = R.to(dev)
        ops[l] = swap_op(R[0], R[1])
    return ops


def cos(a, b):
    return float(a @ b / (a.norm() * b.norm() + 1e-12))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--jlens", default="results/jlens_Qwen3-1.7B_c8.pt,results_abs/jlens_Qwen3-1.7B_abstract_c8.pt",
                    help="comma-separated J-lens caches; all that exist are averaged (a broader lens)")
    ap.add_argument("--bands", default="14-27,10-24,8-14",
                    help="layer bands; the FIRST is primary (upper half, as in Gurnee App. A.24.2)")
    ap.add_argument("--alphas", default="1,2")
    ap.add_argument("--n", type=int, default=16, help="items per family per side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_swap")
    ap.add_argument("--no_center", action="store_true",
                    help="use raw lens vectors; default subtracts the vocabulary-mean readout vector "
                         "(Murphy & Brostow centre theirs), which removes the shared component that "
                         "makes word pairs nearly parallel and the swap edit huge")
    ap.add_argument("--smoke", action="store_true", help="tiny random model, no download (pipeline test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = random.Random(a.seed)

    if a.smoke:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tests"))
        from tiny_swap import smoke_setup
        model, tok, J = smoke_setup()
        n_lens = 1
        a.device = "cpu"
    else:
        print("[0] loading", a.model)
        model, tok = load(a.model, a.device, a.dtype)
        J, n_lens = load_J(a.jlens.split(","))
    dev = next(model.parameters()).device
    L = J.shape[0]
    _, _, _, fnorm, fhead = parts(model)
    ubar = (fhead.weight.float().mean(0) * fnorm.weight.float()).cpu()

    def rv(ids):
        U = readout_vectors(model, ids)
        return U if a.no_center else U - ubar[None]
    bands = parse_bands(a.bands, L)
    alphas = [float(x) for x in a.alphas.split(",")]
    primary = bands[0]
    print(f"  L={L}, bands={[f'{b[0]}-{b[-1]}' for b in bands]} (primary {primary[0]}-{primary[-1]}), "
          f"alphas={alphas}, lens averaged over {n_lens} cache(s), centred={not a.no_center}")

    # ---- items and baseline
    items = []
    for op in OPS:
        items += make_items(op, a.n, rng)
    print(f"[1] baseline on {len(items)} items")
    for it in items:
        it["clean_text"] = greedy(model, tok, it["prompt"])
        it["clean"] = parse_int(it["clean_text"])
        it["ok"] = it["clean"] == it["o"]
        it["lp_cf_clean"] = answer_logprob(model, tok, it["prompt"], it["prefix"], it["cf"])
        it["lp_o_clean"] = answer_logprob(model, tok, it["prompt"], it["prefix"], it["o"])

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"Operation swap bench  model={a.model if not a.smoke else 'tiny-random'}  "
        f"lens caches averaged={n_lens}  centred lens vectors={not a.no_center}  seed={a.seed}")
    say("")
    say("Baseline accuracy (unpatched greedy answer == correct answer):")
    for op in OPS:
        for fam in OPS[op]["families"]:
            sub = [it for it in items if it["op"] == op and it["family"] == fam]
            say(f"  {op:7s} {fam:9s} {sum(it['ok'] for it in sub):3d}/{len(sub)}")

    # ---- 2. readout: does the operation word appear in the lens?
    say("")
    say("[2] J-lens readout at the last prompt position (unpatched)")
    readout_layers = sorted(set(primary + (bands[1] if len(bands) > 1 else [])))
    # mean state over ALL items (both operations, all surfaces): subtracting it removes the
    # prompt-independent part (in SmolLM2 the raw readout showed the same junk tokens for every
    # prompt), so the centred ranks show what is specific to each prompt.
    hmean = {l: 0 for l in readout_layers}
    for it in items:
        hs = hidden_at_last(model, tok, it["prompt"], readout_layers)
        for l in readout_layers:
            hmean[l] = hmean[l] + hs[l] / len(items)
    for op in OPS:
        words = [w for p in OPS[op]["pairs"] for w in p]
        tids = {w: single_token(tok, w) for w in words}
        tids = {w: t for w, t in tids.items() if t is not None}
        sym = [it for it in items if it["op"] == op and it["family"] == "symbolic"]
        ex = [it for it in sym if it["side"] == "A"][:4] + [it for it in sym if it["side"] == "B"][:4]
        ranks = {kind: {w: {"A": [], "B": []} for w in tids} for kind in ("raw", "centred")}
        tops = []
        for j, it in enumerate(ex):
            hs = hidden_at_last(model, tok, it["prompt"], readout_layers)
            for l in readout_layers:
                for kind, h in (("raw", hs[l]), ("centred", hs[l] - hmean[l])):
                    logits = lens_readout(model, J[l], h)
                    order = torch.argsort(logits, descending=True)
                    rank = torch.empty_like(order)
                    rank[order] = torch.arange(len(order), device=order.device)
                    for w, t in tids.items():
                        ranks[kind][w][it["side"]].append(int(rank[t]))
                    if l == primary[len(primary) // 2] and it in (ex[0], ex[-1]):
                        tops.append((kind, it["prompt"], l, [tok.decode([int(i)]) for i in order[:12]]))
        say(f"  {op}: median rank of each operation word, {len(ex)} symbolic prompts (A = first operation "
            f"present, B = second) x layers {readout_layers[0]}-{readout_layers[-1]}; vocab {len(tok)}; lower = more present")
        med = lambda r: sorted(r)[len(r) // 2] if r else -1
        for w in sorted(tids, key=lambda w: med(ranks["centred"][w]["A"] + ranks["centred"][w]["B"])):
            say(f"     {w:12s} raw A {med(ranks['raw'][w]['A']):7d}  B {med(ranks['raw'][w]['B']):7d}   "
                f"centred A {med(ranks['centred'][w]['A']):7d}  B {med(ranks['centred'][w]['B']):7d}")
        for kind, pr, l, top in tops:
            say(f"  {kind:7s} top-12 at layer {l} for {pr!r}: {top}")

    # ---- 3. selection on symbolic prompts only
    say("")
    say("[3] pair selection (symbolic prompts only, primary band, no outcomes used):")
    say("    score = mean over A-prompts of cos(h,vA)-cos(h,vB)  +  mean over B-prompts of cos(h,vB)-cos(h,vA)")
    chosen = {}
    for op in OPS:
        ex = [it for it in items if it["op"] == op and it["family"] == "symbolic"]
        hcache = [(it["side"], hidden_at_last(model, tok, it["prompt"], primary)) for it in ex]
        scores = []
        for wa, wb in OPS[op]["pairs"]:
            ta, tb = single_token(tok, wa), single_token(tok, wb)
            if ta is None or tb is None:
                say(f"    {op}: {wa}/{wb} not single tokens, skipped")
                continue
            U = rv([ta, tb])
            s = {"A": [], "B": []}
            for side, hs in hcache:
                for l in primary:
                    va, vb = U[0] @ J[l], U[1] @ J[l]
                    h = hs[l].cpu()
                    d = cos(h, va) - cos(h, vb)
                    s[side].append(d if side == "A" else -d)
            sc = sum(s["A"]) / max(len(s["A"]), 1) + sum(s["B"]) / max(len(s["B"]), 1)
            scores.append((sc, wa, wb, ta, tb))
            say(f"    {op}: {wa}/{wb}  score {sc:+.4f}")
        if not scores:
            say(f"    {op}: no usable pair")
            continue
        scores.sort(reverse=True)
        chosen[op] = scores[0][1:]
        say(f"    -> {op}: chosen {chosen[op][0]}/{chosen[op][1]}")
        chosen[op + "_all"] = [s[1:] for s in scores]
    ctrl = next(((wa, wb, single_token(tok, wa), single_token(tok, wb)) for wa, wb in CONTROL_VERBS
                 if single_token(tok, wa) is not None and single_token(tok, wb) is not None), None)
    say(f"    control verb pair: {ctrl[0]}/{ctrl[1]}" if ctrl else "    no single-token control verb pair")

    # ---- 4. swaps
    say("")
    say("[4] swaps (scored on items the unpatched model gets right)")
    rows = []
    conds = []
    for op in OPS:
        if op not in chosen:
            continue
        wa, wb, ta, tb = chosen[op]
        conds.append((op, "op", f"{wa}/{wb}", rv([ta, tb])))
        if ctrl:
            conds.append((op, "verb", f"{ctrl[0]}/{ctrl[1]}", rv([ctrl[2], ctrl[3]])))
        conds.append((op, "random", "random", rv([ta, tb])))
    for bi, band in enumerate(bands):
        for alpha in alphas:
            for op, cond, label, U in conds:
                ops = (random_ops(J, U, band, dev, a.seed + bi) if cond == "random"
                       else pair_ops(J, U, band, dev))
                for it in items:
                    if it["op"] != op or not (it["ok"] or a.smoke):
                        continue
                    st = []
                    with patched(model, ops, alpha, st):
                        txt = greedy(model, tok, it["prompt"])
                        lp_cf = answer_logprob(model, tok, it["prompt"], it["prefix"], it["cf"])
                        lp_o = answer_logprob(model, tok, it["prompt"], it["prefix"], it["o"])
                    ans = parse_int(txt)
                    rows.append(dict(op=op, family=it["family"], side=it["side"], cond=cond, pair=label,
                                     band=f"{band[0]}-{band[-1]}", alpha=alpha, prompt=it["prompt"],
                                     o=it["o"], cf=it["cf"], answer=ans, text=txt.strip(),
                                     success=int(ans == it["cf"]), kept=int(ans == it["o"]),
                                     no_number=int(ans is None),
                                     dlp_cf=lp_cf - it["lp_cf_clean"], dlp_o=lp_o - it["lp_o_clean"],
                                     edit=sum(st) / max(len(st), 1)))
            print(f"  band {band[0]}-{band[-1]} alpha {alpha} done  ({(time.time()-t0)/60:.1f} min)")

    def agg(sel):
        n = len(sel)
        if n == 0:
            return "   (no items)"
        s = sum(r["success"] for r in sel)
        k = sum(r["kept"] for r in sel)
        nn = sum(r["no_number"] for r in sel)
        dcf = sorted(r["dlp_cf"] for r in sel)[n // 2]
        ed = sum(r["edit"] for r in sel) / n
        return (f"success {s:3d}/{n:<3d} ({100*s/n:4.0f}%)  kept {100*k/n:4.0f}%  no-number {100*nn/n:3.0f}%  "
                f"median dlogp(cf) {dcf:+6.2f}  edit |dh|/|h| {ed:5.2f}")

    for op in OPS:
        if op not in chosen:
            continue
        say("")
        say(f"== {op}: pair {chosen[op][0]}/{chosen[op][1]} ==")
        for band in bands:
            bl = f"{band[0]}-{band[-1]}"
            for alpha in alphas:
                say(f"  band {bl}{' (primary)' if band is primary else ''}  alpha {alpha:g}")
                for fam in OPS[op]["families"]:
                    for cond in ["op", "verb", "random"]:
                        sel = [r for r in rows if r["op"] == op and r["family"] == fam and r["cond"] == cond
                               and r["band"] == bl and r["alpha"] == alpha]
                        if sel or cond == "op":
                            say(f"    {fam:9s} {cond:6s} {agg(sel)}")

    # ---- 5. exploratory: every candidate pair, primary band, alpha 2
    say("")
    say("[5] exploratory: every candidate pair, primary band, alpha = max (not pre-registered)")
    amax = max(alphas)
    for op in OPS:
        for wa, wb, ta, tb in chosen.get(op + "_all", []):
            ops = pair_ops(J, rv([ta, tb]), primary, dev)
            res = {}
            for it in items:
                if it["op"] != op or not (it["ok"] or a.smoke):
                    continue
                with patched(model, ops, amax):
                    ans = parse_int(greedy(model, tok, it["prompt"]))
                res.setdefault(it["family"], []).append(int(ans == it["cf"]))
            say(f"  {op:7s} {wa + '/' + wb:22s} " + "  ".join(
                f"{f} {sum(v)}/{len(v)}" for f, v in res.items()))

    say("")
    say(f"done in {(time.time()-t0)/60:.1f} min")
    with open(os.path.join(a.out, "swap_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "swap_trials.csv"), "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(a.out, "swap_baseline.json"), "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in it.items()} for it in items], f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
