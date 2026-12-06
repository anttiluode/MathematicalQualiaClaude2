# MathematicalQualiaClaude2

## The one question

> **In the middle of a language model, do *things* hold still while *operations* move — and is that the model, or our lens?**

**Drift rule.** Every experiment here must answer this question or wait. Moving operations between models, closed loops, spirals and brain parallels are parked (bottom of this page) until it is answered.

Continued from [MathematicalQualiaClaude](https://github.com/anttiluode/MathematicalQualiaClaude), where the full ledger of Dec 5–6 2026 lives, failures included. Antti Luode with Claude (Opus 5.5); Sol, Astra and Neon reviewing.

## Where it stands (carried over)

The measurement: each word's J-lens direction (Gurnee et al. 2026) in three bands of layers; fit the best rotation between bands around a closed loop; a word's **lap turn** is how far it comes back turned. AUC 0.5 = no difference between two word groups.

| claim | status |
|---|---|
| In the middle of the model (35–60% depth), mental nouns turn more than concrete nouns ("things stay put") | Held in Qwen3-1.7B, SmolLM2-1.7B and OLMo-2-1B with a lens built from 8 concrete-scene sentences (0.67 / 0.85 / 0.65). With 8 abstract sentences instead: Qwen3 0.64 and SmolLM2 0.66 held, **OLMo-2 0.48 failed** (P7). Random weights flat (0.50). |
| Mental verbs turn more than physical verbs | Strong in Qwen3 only; failed blind in OLMo-2; gone in SmolLM2 with abstract contexts. |
| Concrete nouns move most near the output | Withdrawn: it followed the contexts. |
| Spirals, the mirror, loop dynamics | Withdrawn (first repo, Dec 5). |
| Operation swaps in SmolLM2 | Null; SmolLM2 cannot do most of the test arithmetic. The bench was fixed after it (matched random control, edit size, centred lens vectors). |

**The open problem:** our lens averaged over 8 short hand-written sentences. Both papers average over hundreds to a thousand ordinary passages (Gurnee: 1,000 × 128 tokens; Murphy & Brostow: 256 WikiText-103 passages, with lenses from two halves of the corpus agreeing at Spearman 0.98–1.00). So the P7 failure cannot tell "the model" from "our lens". That is experiment 1.

## Experiment 1: the broad lens (P11)

`broadlens.py` rebuilds the J-lens for all three models from **the same 32 WikiText-103 paragraphs** (validation split, seed 0, saved to `runs/passages.json`), 128 tokens each, in two halves of 16 (even / odd passages). It saves the full lens and both half-lenses, measures the lens's own split-half reliability, and runs the depth sweep on all three. `score.py` scores it.

**Pre-registered (written before the run):**

* **P11.** Mental vs concrete nouns, median AUC over loops starting at 35–60% relative depth, with the broad lens:
  * **holds** if above **0.62 in all three families**;
  * **withdrawn** if below **0.55 in two or more** — then "things stay put in the middle" was the thin lens, not the models, and this line ends;
  * anything else is reported as **mixed**, not as a pass.
* **Half-lens check.** The effect must sit on the same side of 0.5 in both half-lenses for every model; otherwise 32 passages are not enough and the result is not interpreted.
* Verbs, question words and the early/late windows are reported without thresholds.

```
python broadlens.py      # all three models; resumable (Ctrl+C, then re-run the same command)
python score.py          # seconds; writes runs/score.txt
```

Cost: 32 passages × 2048 / 16 = 4,096 backward passes per model. Not timed on the RTX 3060; my guess is 2–4 hours per model, so an overnight run. It checkpoints every 4 passages. Needs `datasets` (already used by FinnishEnglishPlatonicAlignment). Lens files (`*.pt`) are git-ignored; push everything else in `runs/`.

## Experiment 2 (calibration, pending): can our tools move an operation at all?

`swap.py` exchanges the J-lens readings of two operation words (×2 ↔ ×3, + ↔ −) over a band of layers, scored on the model's numeric answer, with a verb pair and a matched random pair as controls. Gurnee et al. (App. A.24.2) did this once in Sonnet 4.5 (`doubled` → `tripled` turns 49 into 70); Todd et al. (2024) showed function vectors transfer across contexts. So this is a **calibration**, not a claim. Pre-registered P8–P10 are in the first repo. Qwen3-1.7B has not been run yet:

```
python tests/test_swap.py
python swap.py --jlens runs/Qwen3-1.7B/jlens_Qwen3-1.7B_broad_n32.pt
```
(After experiment 1, use the broad lens. With the old caches, pass their paths instead.)

## Parked until P11 is answered

* **Moving an operation between models** through a rotation fitted on concrete nouns only (Sol's Stage 3). Only meaningful if things really are the stable part, and if experiment 2 shows an operation can be moved inside one model.
* Closed loops / persistence across internal time; the cortical analogies.

## Files

| file | what it does |
|---|---|
| `broadlens.py` | Broad J-lens per model (WikiText-103, two halves, checkpointed), split-half reliability, depth sweeps on full and half lenses. |
| `score.py` | P11 verdict and the secondary table; compares with the first repo's thin-lens numbers. |
| `sweep.py`, `operations.py`, `depth_profile.py` | Depth sweep of all three-band loops, the word-group contrasts, the depth-profile plot (from the first repo). |
| `swap.py`, `mq/swap.py` | Operation swap bench. |
| `mq/` | J-lens engine (exact, checked against brute-force autograd), geometry, word lists. |
| `tests/` | J-lens exactness, geometry on planted data, swap algebra; `python broadlens.py --smoke --models tiny --passages 4` runs the whole pipeline on a tiny random model. |

## Sources

* Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models*, arXiv 2607.15495 (2026).
* Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space*, arXiv 2611.33304 (2026).
* Todd et al., *Function Vectors in Large Language Models*, ICLR 2024.
