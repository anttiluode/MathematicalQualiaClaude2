# MathematicalQualiaClaude2

## The one question

> **In the middle of a language model, do *things* hold still while *operations* move — and is that the model, or a lens built to prefer stillness?**

Why the last clause (added Dec 6, after Ostrow, Qian, Liu & Fiete, *A Mathematical Theory of the Jacobian Lens*, arXiv 2610.31955v3): they prove the J-lens is a coherence filter. Its leading directions maximise growth through depth (a) × steadiness across token lags (ρ_τ) × consistency across contexts (ρ_c), and every word's lens vector is a mixture of those coherent modes, `j_q = Σ σ_i ⟨u_i, w_q⟩ v_i` (their Eqs. 11–12). Averaging over lags is the zero-frequency Fourier coefficient; whatever oscillates or flips with context cancels. So a word group can look "still" because the lens represents it well, and look "turning" because its lens vector is small and noisy. P12 and experiment 1b test exactly that.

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

## Experiment 1: the broad lens (P11) and the coherence control (P12)

`broadlens.py` rebuilds the J-lens for all three models from **the same 32 WikiText-103 paragraphs** (validation split, seed 0, saved to `runs/passages.json`), 144 tokens each, **the first 16 positions not averaged** (attention sinks, as in Ostrow et al.), in two halves of 16 (even / odd passages). It saves the full lens and both half-lenses, measures the lens's split-half reliability, runs the depth sweep on all three, and writes `words_mid.csv`: per word, the median lap turn over the middle-window loops plus two lens-quality covariates — **reliability** (how well the word's vector agrees between the two half-lenses) and **gain** (`|u J| / |u|`).

`coherence.py` (experiment 1b) measures Ostrow's three factors **on the word side**, for every word of the pre-registered lists, on **12 held-out WikiText paragraphs the lens never saw**. A word's lens vector is the average, over contexts and lags, of its backward gradient `g_q(c, ℓ, τ) = K(c, ℓ, τ)ᵀ w_q`; so the audit takes those per-context gradients (one backward pass per batch of words gives every lag and every layer) and measures their size `a`, their steadiness across lags `ρ_τ`, and their agreement across contexts `ρ_c`. This separates "the word's gradient really differs between contexts" (low `ρ_c` at normal size) from "the word is weakly or poorly estimated" (small `a`, low half-lens reliability). The same gradients give each word's **lag spectrum** for free — its strength at ω = π/4, π/2, π relative to ω = 0, which is Ostrow's ω-lens question, reported descriptively. `--forward` adds Ostrow's original forward version (the averaged direction pushed forward, float32 finite differences), also descriptive. Checked: finite differences against an exact Jacobian, and the backward gradients against the forward responses as exact transposes (`tests/test_coherence.py`).

Note the three different axes (Sol): the ω-lens is about **token lag**, our holonomy is about **layer depth**, and the original spiral idea was about **recurrent time**. Ostrow's paper does not revive the spiral.

**Pre-registered (written before the run):**

* **P11.** Mental vs concrete nouns, median AUC over loops starting at 35–60% relative depth, with the broad lens:
  * **holds** if above **0.62 in all three families**;
  * **withdrawn** if below **0.55 in two or more** — then "things stay put in the middle" was the thin lens, not the models, and this line ends;
  * anything else is reported as **mixed**, not as a pass.
* **Half-lens check.** The effect must sit on the same side of 0.5 in both half-lenses for every model; otherwise 32 passages are not enough and the result is not interpreted.
* **P12, coherence.** Per word, the middle-window lap turn is regressed on group + frequency proxy + unembedding norm (as before) **+ half-lens reliability + gain + the word-side a, ρ_τ, ρ_c** (averaged over layers at 35–75% depth, the layers the middle-window loops use). *Amended Dec 6, 10:10, before any run: the coherence covariates are the word-side ones, after Sol pointed out that our lap turn is built from backward word gradients, not forward pushes.* In each model the mental-vs-concrete-noun difference **survives** if its bootstrap 95% interval stays above 0; it is **explained by coherence** if the interval includes 0 and the estimate falls below half of the uncontrolled one. **P12 holds if it survives in at least two families.** If P11 holds and P12 fails, the finding is withdrawn as a property of the lens (it sees things well and operations badly), not of the models.
* Verbs, question words and the early/late windows are reported without thresholds; so is whether mental nouns are in fact less coherent (AUC on reliability, ρ_c, ρ_τ).

```
python broadlens.py      # all three models; resumable (Ctrl+C, then re-run the same command)
python coherence.py      # after broadlens; word side, bfloat16, held-out text (--forward adds the forward audit)
python score.py          # seconds; writes runs/score.txt (P11 and P12)
```

Cost: 32 passages × 2048 / 16 = 4,096 backward passes per model for the lens; not timed on the RTX 3060, my guess is 2–4 hours per model, so an overnight run. `coherence.py` is about 600 backward passes per model, my guess 10–20 minutes each. Needs `datasets`. Lens files (`*.pt`) are git-ignored; push everything else in `runs/`.

## Experiment 2 (calibration, pending): can our tools move an operation at all?

`swap.py` exchanges the J-lens readings of two operation words (×2 ↔ ×3, + ↔ −) over a band of layers, scored on the model's numeric answer, with a verb pair and a matched random pair as controls. Gurnee et al. (App. A.24.2) did this once in Sonnet 4.5 (`doubled` → `tripled` turns 49 into 70); Todd et al. (2024) showed function vectors transfer across contexts. So this is a **calibration**, not a claim. Pre-registered P8–P10 are in the first repo. Qwen3-1.7B has not been run yet:

```
python tests/test_swap.py
python swap.py --jlens runs/Qwen3-1.7B/jlens_Qwen3-1.7B_broad_n32.pt
```
(After experiment 1, use the broad lens. With the old caches, pass their paths instead.)

## Parked until P11 is answered

* **Moving an operation between models** through a rotation fitted on concrete nouns only (Sol's Stage 3). Only meaningful if things really are the stable part, and if experiment 2 shows an operation can be moved inside one model.
* **ω-J-lenses and the least-coherent directions** (Ostrow et al. Sec. 2.2): where operations might live if the ordinary lens filters them out. The candidate picture, a hypothesis only: an operation becomes visible and swappable once the model has *compiled* it into a context-coherent thing (Gurnee's fused `doubled` node; Ostrow's Fig. 8c, where trained transformers turn a context-flipping rule into context-coherent features). Only after P11/P12.
* Closed loops / persistence across internal time; the cortical analogies.

## Files

| file | what it does |
|---|---|
| `broadlens.py` | Broad J-lens per model (WikiText-103, two halves, checkpointed), split-half reliability, depth sweeps on full and half lenses. |
| `coherence.py` | Experiment 1b: word-side a, ρ_τ, ρ_c and lag spectrum for every lexicon word, on held-out text (forward version optional). |
| `score.py` | P11 and P12 verdicts and the secondary table; compares with the first repo's thin-lens numbers. |
| `sweep.py`, `operations.py`, `depth_profile.py` | Depth sweep of all three-band loops, the word-group contrasts, the depth-profile plot (from the first repo). |
| `swap.py`, `mq/swap.py` | Operation swap bench. |
| `mq/` | J-lens engine (exact, checked against brute-force autograd), geometry, word lists. |
| `tests/` | J-lens exactness, geometry on planted data, swap algebra, coherence finite differences vs exact Jacobian; `python broadlens.py --smoke --models tiny --passages 4 --tokens 40 --skip 4` then `python coherence.py --smoke --models tiny --passages 2 --touts 20,30 --H 8` run the whole pipeline on a tiny random model. |

## Sources

* Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models*, arXiv 2607.15495 (2026).
* Murphy & Brostow, *The Platonic Representation Hypothesis in Jacobian-Space*, arXiv 2611.33304 (2026).
* Todd et al., *Function Vectors in Large Language Models*, ICLR 2024.
* Ostrow, Qian, Liu & Fiete, *A Mathematical Theory of the Jacobian Lens*, arXiv 2610.31955v3 (2026).
