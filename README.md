# MathematicalQualiaClaude2

## The one question

> **In the middle of a language model, do *things* hold still while *operations* move — and is that the model, or a lens built to prefer stillness?**

Why the last clause (added Dec 6, after Ostrow, Qian, Liu & Fiete, *A Mathematical Theory of the Jacobian Lens*, arXiv 2610.31955v3): they prove the J-lens is a coherence filter. Its leading directions maximise growth through depth (a) × steadiness across token lags (ρ_τ) × consistency across contexts (ρ_c), and every word's lens vector is a mixture of those coherent modes, `j_q = Σ σ_i ⟨u_i, w_q⟩ v_i` (their Eqs. 11–12). Averaging over lags is the zero-frequency Fourier coefficient; whatever oscillates or flips with context cancels. So a word group can look "still" because the lens represents it well, and look "turning" because its lens vector is small and noisy. P12 and experiment 1b test exactly that.

**Drift rule.** Every experiment here must answer this question or wait. Moving operations between models, closed loops, spirals and brain parallels are parked (bottom of this page) until it is answered.

Continued from [MathematicalQualiaClaude](https://github.com/anttiluode/MathematicalQualiaClaude), where the full ledger of Dec 5–6 2026 lives, failures included. Antti Luode with Claude (Opus 5.5); Sol, Astra and Neon reviewing.

> **Dec 8 2026:** P18/P19 (words recognised across models by how they move) carry a correction; see experiment 2c below.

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

## Results, Dec 6 2026 (broad lens + coherence audit; run on the RTX 3060, about 6–7 hours)

**Short version.** Under a broad lens, things stay put in the middle in all three families (**P11 holds**, Qwen by a hair). Whether that is the models rather than the lens's taste for coherence **did not pass** the pre-registered test (**P12 fails**, 1 of 3 families; the other two miss by an interval touching zero). But the coherence audit itself runs *against* the artifact explanation: the lens represents mental nouns *better* than concrete nouns, not worse. So the claim is **not established and not explained away**.

![broad lens depth profile](runs/depth_profile_broad.png)

### P11: holds in all three families

| model | broad lens | half A | half B | thin lens, concrete / abstract sentences | lens split-half cos, mid layer |
|---|---|---|---|---|---|
| Qwen3-1.7B | **0.621** | 0.618 | 0.624 | 0.67 / 0.64 | 0.98 |
| SmolLM2-1.7B | **0.778** | 0.785 | 0.716 | 0.85 / 0.66 | 0.95 |
| OLMo-2-1B | **0.674** | 0.638 | 0.693 | 0.65 / **0.48** | 0.93 |

(Median AUC, mental vs concrete nouns, loops starting at 35–60% depth. Needed: above 0.62 in all three.)

* **OLMo-2's P7 failure was the 8-sentence lens.** With 32 varied Wikipedia paragraphs it is 0.67, and both independent halves agree.
* **Qwen passes by 0.001**, and one half-lens (0.618) sits just under the line. Its peak is earlier (0.3–0.5 depth, figure) and the pre-set window reaches into its decline. A pass, but the thinnest one.
* The half-lens check passes: both halves on the same side of 0.5 in every model. The lens is reliable: split-half cosine 0.93–0.98 at mid depth, 0.96–0.99 for the words in the middle window.

### P12: fails as written

Per word, middle-window lap turn, mental vs concrete nouns, regression in SD units, bootstrap 95% interval (`runs/score.txt`):

| model | base | + reliability, gain | + word-side a, ρ_τ, ρ_c | verdict |
|---|---|---|---|---|
| Qwen3-1.7B | +0.16 [−0.24, +0.54] | +0.35 [−0.09, +0.74] | **+0.45 [−0.00, +0.86]** | not decided |
| SmolLM2-1.7B | +1.02 [+0.60, +1.48] | +1.04 [+0.55, +1.61] | **+0.80 [+0.22, +1.35]** | survives |
| OLMo-2-1B | +0.67 [+0.27, +1.11] | +0.58 [+0.12, +1.08] | **+0.49 [−0.02, +1.09]** | not decided |

**P12 does not hold (1 of 3).** By the rule written before the run, "things stay put in the middle" is therefore **not established as a property of the models**, and that verdict stands.

What the rule assumed, though, was that a failure would mean the lens sees mental words badly. The audit says the opposite:

| AUC (mental noun > concrete noun) | Qwen3 | SmolLM2 | OLMo-2 |
|---|---|---|---|
| half-lens reliability | 0.76 | 0.89 | 0.81 |
| lag coherence ρ_τ (word side, held-out text) | 0.75 | 0.91 | 0.78 |
| context coherence ρ_c | 0.48 | 0.46 | 0.40 |
| size a | 0.55 | 0.42 | 0.12 |

* Mental nouns' lens vectors are **more** reliable and their gradients **steadier across tokens** than concrete nouns'; context coherence is about equal. The Ostrow filter is not hiding mental words here.
* **No single control removes the effect** (diagnostic, after the run): each covariate alone leaves Qwen +0.15 to +0.35, SmolLM2 +0.98 to +1.13, OLMo-2 +0.56 to +0.77. With all five the estimate stays at +0.45 to +0.80 SD and the intervals widen: five covariates on 24 mental and 52 concrete nouns is a test with too little power for this many controls. Qwen's lower bound moves between −0.00 and +0.01 with the bootstrap seed; it is on the line.
* My reading, flagged as post hoc: **real but under-powered**, not an artifact. That reading earns nothing until a larger test passes.

### Secondary (no thresholds)

* **The late reversal is back under the broad lens, in all three:** near the output, concrete nouns turn *more* (late medians 0.21, 0.31; OLMo-2's last loops 0.24). With the thin lens it followed the contexts; WikiText is largely factual, concrete text, so this may still be content-driven. Not interpreted.
* **Mental vs abstract nouns** (law, war, money): 0.67 / 0.73 / 0.64 in the middle. Stronger than with the thin lens; the effect is not just "abstract".
* **Mental vs physical verbs:** 0.73 / 0.75 / 0.55. Strong in Qwen3 and SmolLM2 again, weak in OLMo-2, as before.
* **The ω-lens question:** do mental nouns carry relatively more fast-changing (ω ≠ 0) gradient strength? AUC at π/2: 0.58 / 0.72 / 0.51. No consistent signal.
* **Words vs random directions:** word gradients are larger and (in Qwen3, SmolLM2) more context-coherent than random cotangents; the audit measures something real.

### Where the one question stands

> In the middle of a language model, do things hold still while operations move — and is that the model, or a lens built to prefer stillness?

* **Things hold still in the middle:** yes, in three families, under the lens both papers use.
* **Model or lens:** undecided. The specific lens mechanism (mental words poorly represented) is contradicted by the audit; the effect survives every single control, but not all five together at this sample size.
* **The decisive next test is power, not new ideas:** the same analysis over **thousands of words** with a **published concreteness scale** instead of my hand-picked lists. The broad lens already gives every one of ~4,000 words a lap turn, reliability and gain (`words_mid.csv`), so most of it needs no GPU; only the ρ_τ / ρ_c audit for more words does. To be pre-registered before it runs.

## Results of experiment 3b (Dec 7, run on the RTX 3060): the fitted geometry steers

**P22 holds (3 of 3) and P23 holds (3 of 3).** Carrying a word's direction through the layer-to-layer rotation fitted on *other* words makes it work at the new layer almost as well as that layer's own direction. Rotating by the same angles in the wrong planes destroys it.

| transfer ratio (own layer = 1) | Qwen3-1.7B | SmolLM2-1.7B | OLMo-2-1B |
|---|---|---|---|
| source **earlier**: direct → **transported** (wrong planes) | 0.55 → **0.96** (0.22) | 0.76 → **0.91** (0.33) | 0.72 → **0.95** (0.35) |
| source later: direct → **transported** (wrong planes) | 0.96 → **0.99** (0.57) | 0.94 → **1.04** (0.59) | 0.85 → **0.96** (0.52) |
| **P22** transported − direct, per word, 95% CI | +0.202 [+0.199, +0.205] | +0.121 [+0.117, +0.124] | +0.160 [+0.156, +0.165] |
| **P23** share of the earlier-source gap closed | **91%** | **61%** | **81%** |

* Nouns and verbs behave the same (e.g. Qwen3 earlier sources: 0.54 → 0.96 static, 0.55 → 0.96 changing).
* It is reliable word by word: for earlier sources, 100% / 90% / 100% of the 240 words reach at least 0.8 of the layer's own effect after transport.
* **What this does and does not show.** The fitted map lines up the two layers' lens vectors almost perfectly on the fitting words (mean cosine 0.87–1.00), so transport works largely by turning the borrowed direction into nearly the target's own. The non-trivial part is that a map learned from ~3,700 *other* words carries a *held-out* word's direction between layers and keeps its causal effect, and that the right planes matter (the same angles in random planes fail). What is **not** tested: transporting directions that do not come from the J-lens (probes, SAE features, function vectors), which is where this would be useful in practice.
* **How it fits the rest.** Layers are close to rotations of one another (the loop nearly closes, experiment 1), so a fitted rotation is a good translator between layers. The small leftover where nouns and verbs differ (P11–P15) has no practical weight for steering (P20, P21).

## Experiment 3b: transport the direction through the fitted rotation (P22–P23), pre-registered Dec 7, before the run

Sol's question: does the geometry measured all weekend have **engineering value**? Experiment 3 found that a direction borrowed from an *earlier* layer works much less well at the target (54–78%) than one from a later layer (86–98%). `steer_transport.py` carries the earlier direction through the **fitted layer-to-layer rotation** (orthogonal Procrustes between the two layers' lens vectors, fitted on ~3,700 *other* words; the steering and calibration words are left out of the fit) and steers with that.

* Conditions per (word, source, target): **direct** v_s (as in experiment 3); **transported** v_s R; **wrong planes** v_s O R Oᵀ with a random orthogonal O — rotates by *exactly the same angles* in random planes, so any gain must come from the right planes, not from rotating; the target's **own** direction (denominator); a **random** direction.
* Same 240 words, 16 held-out prompts, layers and strength rule as experiment 3.

**Predictions:**

* **P22.** Transported beats direct: per-word bootstrap 95% interval of (transported − direct) transfer ratio **above 0 in at least two of three families**.
* **P23.** For sources **earlier** than the target, transport **closes at least half of the gap** between direct injection and the target's own direction, in at least two of three families.
* Reported: wrong-planes and random controls; later-source cases.

Checked before the run: Procrustes recovers a planted rotation (max error 0.01 at noise 0.01); the wrong-planes control has identical rotation angles to the fitted map; the scoring passes on planted data with a real gain and is computed per word.

```
python steer_transport.py    # on the RTX 3060; writes runs/<model>/transport.csv and runs/steer_transport.txt
```

## Results of experiment 3 (Dec 7, run on the RTX 3060)

**Short version.** Every word's direction works well at other layers. **Static vs changing makes almost no practical difference** (P20 passes as written by tiny margins and reverses in Qwen; P21 fails). What matters is **which way you borrow**: from a later layer it works almost as well as the target's own; from an earlier layer, much less.

| | Qwen3-1.7B | SmolLM2-1.7B | OLMo-2-1B |
|---|---|---|---|
| mean transfer ratio, static / changing | 0.763 / 0.784 | 0.864 / 0.856 | 0.804 / 0.780 |
| **P20** paired (static − changing), 95% CI | −0.021 [−0.027, −0.014] | +0.008 [+0.001, +0.015] | +0.024 [+0.018, +0.030] |
| **P21** ρ(transfer, lap turn) | +0.139 (p 0.03) | −0.043 (p 0.51) | **−0.195 (p 0.002)** |
| same-layer effect (median, nats) | 2.5–2.6 | 3.1 | 3.1–3.3 |
| random direction (median, nats) | +0.01 | +0.28 | +0.25 |

* **P20 holds as written (2 of 3)** and **P21 does not hold (1 of 3)**. Those verdicts stand. But the P20 differences are 0.8 and 2.4 points of transfer, and Qwen goes the other way: for steering, **the static/changing distinction has no practical weight**. This corrects the hopeful part of the earlier Reddit answer.
* **Post-hoc (not pre-registered):**
  * **Direction of borrowing dominates.** Source later than target: 0.95 / 0.98 (Qwen3), 0.94 / 0.95 (SmolLM2), 0.86 / 0.85 (OLMo-2) (static / changing). Source earlier: 0.54 / 0.55, 0.78 / 0.74, 0.74 / 0.69.
  * **Raw similarity predicts transfer:** the cosine between the borrowed and the target's own direction correlates with the ratio, 0.35 / 0.37 / 0.51 (case level).
  * **Relational drift** (fingerprints, no fitted rotation) predicts worse transfer in OLMo-2 (ρ −0.40, p 3e-10) but not in Qwen3 (+0.09) or SmolLM2 (0.00).

## Experiment 3: does a static word's direction still work at another layer? (P20–P21), pre-registered Dec 7, before the run

A Reddit reader asked what the practical difference between static and changing words is. The practical claim would be: **a static word's direction can be found at one layer and used at others; a changing word's cannot.** That is causal, and nothing so far was causal. `steer_transfer.py` tests it.

* **Steering.** Add a word's unit J-lens direction (scaled to a fixed fraction c of the residual norm) at the last position of 16 held-out WikiText snippets, at one target layer, and measure how much more likely the model becomes to say that word next (Δ log p, nats).
* **Transfer ratio.** The effect of the direction taken from a *different* layer, divided by the effect of the target layer's own direction. 1 = works as well anywhere; 0 = does nothing. Targets at 35 / 50 / 65% depth; sources ±0.15 and ±0.30 depth away. A random direction of the same size is the control. A ratio counts only where the same-layer effect is at least 0.5 nats.
* **Words** (`runs/steer_groups.json`, fixed in the cloud before any run by `make_steer_groups.py`): **120 frequency-matched pairs** of a concrete noun (static, e.g. *house, water, car*) and a verb (changing, e.g. *say, help, put*), single tokens in all three models, WordNet labels. 20 more words are used **only** to choose c (median same-layer effect closest to 3 nats).

**Predictions:**

* **P20.** Static words' directions transfer better: paired bootstrap 95% interval of (static − changing) mean transfer ratio **above 0 in at least two of three families**.
* **P21.** Across all tested words, the transfer ratio **falls with the word's middle-window lap turn** (Spearman ρ < 0, p < 0.01) in at least two of three families — this ties the geometric measure to a causal one.
* Descriptive: transfer by layer distance, same-layer effect sizes, random-direction effects, cosine between source and target directions.

```
python steer_transfer.py      # all three models, on the RTX 3060; writes runs/<model>/steer.csv and runs/steer_transfer.txt
```

## Results of experiment 2c (Dec 6): a word can be recognised in another model by how it moves

> **Correction, Dec 8 2026** (from [OffsetResolvedJspaceLens](https://github.com/anttiluode/OffsetResolvedJspaceLens#results-dec-8-2026), P33).
> P18 and P19 still hold as measured: the offset-resolved lens reproduces them (change shape, mean top-1 16.5% there vs
> 19.0% here; one depth 93.4% vs 93.7%). But change-shape identification turns out not to need any word-specific
> movement. A fake journey in which every word is just **two fixed directions** (its "now" and "later" lens
> directions) blended by **one depth schedule shared by all words** identifies the word in another model *better* than the real
> journey: 47.2% vs 16.5% top-1, mean of the six pairs. That fake journey fits the real vectors poorly (it loses to simple
> interpolation between neighbouring depths by 0.15-0.18 mean cosine), so it isn't capturing the real motion. Its "change shape"
> is static geometry in disguise, and static geometry identifies words at about 93%.
> So P18/P19 show that the three models share a word geometry and a depth schedule. They are **not**, by themselves,
> evidence that each word does its own computation across depth. The post-hoc residual check below does not rule this
> out either: a two-fixed-direction journey also produces steps that a word's current position does not fully predict
> (not yet run on the fake journeys). Whether individual words compute across depth is open; the test that can answer
> it is the same word followed through two matched scenes.

**P18 holds (6 of 6) and P19 holds (6 of 6).** Top-1 identification among 2,758 words, random = 0.036%:

| A → B | position (one depth) | change | change shape (net displacement removed) | change, steps in random order |
|---|---|---|---|---|
| Qwen3 → SmolLM2 | 90.9% | **57.7%** | **34.9%** | 1.7% |
| Qwen3 → OLMo-2 | 96.2% | **19.3%** | **6.1%** | 2.1% |
| SmolLM2 → Qwen3 | 89.9% | **44.3%** | **28.7%** | 1.4% |
| SmolLM2 → OLMo-2 | 93.9% | **33.5%** | **18.2%** | 2.4% |
| OLMo-2 → Qwen3 | 96.2% | **15.7%** | **6.9%** | 1.1% |
| OLMo-2 → SmolLM2 | 95.1% | **33.5%** | **19.2%** | 1.8% |

* Even with where the word ends up removed (change shape), the exact word is found 170–970 times more often than chance. **Putting the steps in the wrong order destroys most of it**: when a change happens matters.
* Position identifies the word almost perfectly (90–96%). That is expected: comparing positions through shared anchor words is a known way to line up two models' spaces (relative representations, Moschella et al. 2023).
* Nearest neighbours by change shape (SmolLM2 → OLMo-2): *seven* → five, four, two, three; *believe* → did, knew, ask, suppose; *doctor* → medic, medical; *horse* finds itself at rank 4.

**Post-hoc check (not pre-registered; `residual_check.py`, `runs/identify_residual.txt`).** Is this just each word settling toward its own position? Partly, and mostly: one shared rule per depth predicts **76–86% of every step's variance from the word's current position**. But the remainder — what each step adds that the current position does not predict — **still identifies the exact word in another model**: top-1 45.6% / 44.7% (Qwen3 ↔ SmolLM2), 31.7% / 32.2% (SmolLM2 ↔ OLMo-2), 13.3% / 12.5% (Qwen3 ↔ OLMo-2). A stricter variant that predicts each step from the whole position path is not well defined (the steps *are* differences of positions; with 512 path components the residual still gives 1.7–12.3% top-1) and is reported only for completeness.

**Reading.** Three independently trained models agree not only on where words are, but on **what each stretch of depth adds to each word**: the word-specific news arriving at each depth, beyond what the previous depth predicts, is shared. That is about how representations are built, measured through the J-lens. It is **not** evidence of shared reasoning or computation; nothing here was intervened on.

## Experiment 2c: recognise the exact word in another model by how it moves (P18–P19), pre-registered Dec 6, before the run

Sol's question: take a word's fingerprint in one model and search all 2,758 fingerprints of another model. Does the same word come first? No classifier, no labels. Random top-1 is 1/2758 = **0.036%**.

`identify.py` compares, for each directed model pair: position at one depth (0.56), position at all depths, **change** (11 depth-to-depth steps), **change shape** (the steps minus their mean — the net displacement S(0.95) − S(0.10), which is pure "where", is removed; this is the strictest "how without where"), and a control with each word's steps in random order.

* **P18.** Change alone: top-1 identification **above 1%** (≈ 28× chance) in **all six** directed pairs.
* **P19.** Change shape: top-1 **above 1%** in **all six** directed pairs.
* Checked before the run on the no-information test data: change and change shape give 0.0–0.1% top-1 and median rank ≈ 1,400 of 2,758, i.e. chance.

## Results of experiment 2b (Dec 6, analysed in the cloud session on the pushed fingerprints; script unchanged since pre-registration)

**Short version.** A word's *change* through depth is meaningful and **shared across models** (P17 holds, 6 of 6). But adding it **did not improve the classifier beyond where the word is** at its best depth: P16 passes as written, and I am **not counting that pass**, because the comparison it rests on turned out to be flawed (below). Measured without any fitted rotation, **physical things and groups change least in all three models**.

### P16: passes as written, withdrawn by me as not showing what it was meant to show

| noun classes (6; chance 0.20) | position alone (best depth) | position + change | position + shuffled change |
|---|---|---|---|
| Qwen3-1.7B (best depth 0.80) | **0.683** | 0.664 | 0.548 |
| SmolLM2-1.7B (0.80) | **0.703** | 0.665 | 0.549 |
| OLMo-2-1B (0.95) | **0.688** | 0.672 | 0.536 |

The registered criterion (position + change vs position + shuffled change) passes in all three, gain +0.12 to +0.14 in 100% of repeats. But **position alone beats position + change in every model.** The control was damaged by 100 dimensions of noise; the real change hurts less only because it overlaps with the position information. So the change carries meaning, but adding it **did not improve this classifier over the best single position** (Sol's more careful wording: that is not proof the change holds nothing more; a different task or classifier might find it). My planted test could not catch this: there, the position held no information at all. The right control would have been position alone, or position at two depths, at matched capacity. The same holds with all word classes (descriptive run: 0.770 alone vs 0.734 with change, Qwen3).

### P17: holds, 6 of 6

| train → test (change-only fingerprints, unseen words) | change only | null 99% | position at depth 0.5 |
|---|---|---|---|
| Qwen3 → SmolLM2 / OLMo-2 | 0.458 / 0.350 | ≈ 0.20 | 0.526 / 0.533 |
| SmolLM2 → Qwen3 / OLMo-2 | 0.460 / 0.355 | ≈ 0.20 | 0.539 / 0.575 |
| OLMo-2 → Qwen3 / SmolLM2 | 0.360 / 0.402 | ≈ 0.20 | 0.547 / 0.517 |

* A classifier trained only on how one model's word-relations **change** through depth recognises the meaning class of words it never saw **in another model**, at about twice chance. The "how" is shared across independently trained models.
* The **position transfers better** (0.52–0.58). Transferring positions through shared anchor words is a known technique (relative representations, Moschella et al., ICLR 2023), so that column is the expected baseline, not news. The change column is the new part, and it is weaker.
* Plain reading: the change largely reflects *how a word's relations form on the way to their final position*, and that process is similar across models.

### Descriptive

* **Change-free-of-H turning.** Each word's total relational drift through depth, with no fitted rotation, agrees across models (ρ 0.38 Qwen–Smol, 0.41 Qwen–OLMo, 0.64 Smol–OLMo). It correlates with the old lap turn in Qwen3 and SmolLM2 (0.21, 0.23), not in OLMo-2 (0.00).
* **Who changes least** (SD units within model): **artifacts −0.47 / −0.68 / −0.65** and **groups −0.34 / −0.59 / −0.61** in all three; cognition −0.09 / −0.19 / +0.02. "Physical things stay put" shows up again, now in a measure that does not depend on the fitted rotation Sol objected to.
* **Antonyms** share their change (+0.26 to +0.28) more than synonyms (+0.16 to +0.19) and random pairs (0.00). But they share their position even more (+0.39 vs +0.27), as antonyms are known to do. No special "antonym change signature".

## Experiment 2b: semantic transport — how a word's relations change through depth (P16–P17), pre-registered Dec 6, before the run

Sol's point about our lap turn: in one loop **every word is turned by the same fitted rotation H**; a word's turn only says how much it sits in H's turning planes. It is not the word's own transformation, and not something the model executes. And experiment 2a found that the per-word turn is shared across models (P15). So the next question is the "how" itself, measured per word, without any fitted rotation:

> Does *how* a word's relations change through depth carry meaning that *where* it is does not — and is that "how" shared across independently trained models?

`fingerprints.py`. **256 anchor words** (frequent, shared by all three models, chosen once with seed 0, never evaluated). At **12 relative depths** (0.10 … 0.95) each word's broad-lens vector is compared with every anchor's (centred cosines): `S_w(d)` is the word's **relational position** at depth d, and `D_w(d) = S_w(d+1) − S_w(d)` is **how those relations change**. The anchors are the same words in every model, so S and D are directly comparable across models with no alignment or rotation. Labels: WordNet supersenses; the **primary test uses noun classes only** (act, artifact, attribute, cognition, communication, group, person; ≥ 30 words each), so part of speech is held constant and only meaning can separate them.

**Predictions:**

* **P16 (does the "how" add meaning beyond the "where"?).** Supersense classification by logistic regression, 20 × stratified 5-fold CV, the same folds throughout. Compare **position at the best single depth + change** against **position + the same change shuffled across words** (same dimensions, same capacity, no link between word and change; the best depth is picked on the same folds, which favours position). Pass per model: gain ≥ +0.02 accuracy and positive in ≥ 90% of repeats. **Holds if it passes in at least two of three families.**
* **P17 (is the "how" shared across models?).** Train on model A's **change-only** fingerprints of half the words; test on model B's change-only fingerprints of the **other half** (no word seen in training); 5 random halvings; null: test labels permuted 2,000 times. Pass per directed pair: mean accuracy above the null's 99th percentile. **Holds if all six directed pairs pass.**
* Descriptive only: an H-free turning measure (each word's total relational drift `Σ|D_w|`), its agreement across models and with the old lap turn; drift by class; whether **antonyms** (WordNet) share their *change* more than random pairs do, compared with how much they share their *position*. Also `--classes all` (all parts of speech) as a descriptive run.

**Checked before the run** (`tests` are planted data built from the real word lists): with class information planted **only in the change**, P16 passes 3/3 and P17 6/6 (transfer accuracy 1.00); with no information, P16 fails and P17 fails 0/6. At full strength (20 repeats, no information) no model passes P16 (gains −0.010 to +0.010, positive in 30–65% of repeats, against the required ≥ +0.02 and ≥ 90%) and no pair passes P17 (0/6). The first version of P16 (trajectory vs best depth, without the shuffled control) failed to see the planted change at all; the shuffled-change control replaced it before anything was run on real data.

```
python fingerprints.py extract    # on the RTX 3060: needs the cached broad lenses; minutes; writes runs/<model>/fingerprints.npz (~18 MB each)
git add -f runs/*/fingerprints.npz runs/fingerprint_words.json   # push these
python fingerprints.py analyze    # (I can run this part in the cloud once the .npz files are pushed)
```
Needs `scikit-learn`, `nltk` (+ `nltk.download('wordnet')`), `wordfreq`.

## Results of experiment 2a (Dec 6, run in the cloud session on the pushed `words_mid.csv`)

**Short version.** At scale, on held-out words with an external labelling, **the mental-noun claims fail** (P13 1 of 3, P14 0 of 3). What holds, strongly, is that **the three models agree on which words turn** (P15, all pairs), and the shared ordering is **physical things turn least, verbs turn most**.

| | Qwen3-1.7B | SmolLM2-1.7B | OLMo-2-1B | verdict |
|---|---|---|---|---|
| **P13** mental vs concrete nouns (58–85 vs 189–207 held-out words) | −0.01 [−0.29, +0.28] | **+0.43 [+0.16, +0.70]** | +0.25 [−0.04, +0.55] | **fails** (1 of 3) |
| **P14** mental vs non-mental abstract nouns | −0.08 [−0.37, +0.21] | +0.18 [−0.06, +0.43] | +0.19 [−0.11, +0.48] | **fails** (0 of 3) |
| **P15** agreement on which words turn (ρ, residual turns) | Qwen–Smol **+0.34** | Smol–OLMo **+0.37** | Qwen–OLMo **+0.32** | **holds** (all p < 0.001) |

(P13/P14 in SD units with bootstrap 95% intervals; frequency, norm, reliability and gain controlled.)

* **"Mental nouns turn more" does not generalise.** On 76 hand-picked words it looked like three families; on WordNet's labels it is SmolLM2 only. In Qwen3, mental nouns sit *below* the average word. **"About minds" (P14) is not supported** in any family. The hand-picked lists were the weak point.
* **The turn is a property of the word that the models share.** After removing frequency, unembedding norm and both lens-quality measures, the per-word turn still correlates 0.32–0.37 across independently trained models, on 3,000–4,000 shared words.
* **What the shared ordering is** (descriptive, mean residual turn in SD units, all three models agree on the extremes):

| turn most | Qwen3 | SmolLM2 | OLMo-2 | | turn least | Qwen3 | SmolLM2 | OLMo-2 |
|---|---|---|---|---|---|---|---|---|
| verb.change | +0.58 | +0.53 | +0.37 | | noun.food | −0.59 | −0.77 | −0.77 |
| verb.stative | +0.87 | +0.33 | +0.17 | | noun.object | −0.35 | −0.71 | −0.69 |
| verb.cognition | +0.77 | +0.40 | +0.11 | | noun.act | −0.44 | −0.13 | −0.48 |
| verb.creation | +0.63 | +0.61 | −0.11 | | noun.substance | −0.20 | −0.32 | −0.45 |
| verb.contact | +0.55 | +0.40 | +0.02 | | noun.artifact | −0.23 | −0.31 | −0.30 |

  Profile agreement across models: r = 0.76 (Qwen–Smol), 0.61 (Smol–OLMo), 0.55 (Qwen–OLMo). Mental nouns (noun.cognition) are near zero: −0.28 / −0.02 / −0.01.
* **So "things stay put" survives in its most literal form:** physical things (food, objects, substances, artifacts) turn least in all three models. What turns most is not "mental" words but **verbs** — words that relate other words — including physical verbs (contact, creation). That is close to the very first framing (things vs operations), but here it is a **descriptive** finding, not a pre-registered one, and verbs vs nouns is a part-of-speech difference that this design does not separate from meaning.
* **Not polysemy** (post-hoc, Dec 7, after a Reddit question): verbs have more WordNet senses than concrete nouns (median 5 vs 4), but a word's residual turn is unrelated to its number of senses (r = −0.04 / −0.02 / −0.05), and the verb-minus-concrete-noun gap is unchanged with sense count controlled (+0.56 → +0.58, +0.63 → +0.69, +0.40 → +0.40 SD; Qwen3 / SmolLM2 / OLMo-2).
* **Pronouns** (descriptive; single tokens, not a test): most turn strongly in all three — *our* +3.9 / +6.3 / +7.1, *myself* +1.4 / +1.7 / +1.9, *him* +2.0 / +3.6 / +1.7. Self and other turn alike; nothing here singles out the self.

## Experiment 2a: the large-vocabulary test (P13–P15), pre-registered Dec 6, before the run

P12 failed narrowly on 24 mental vs 52 concrete nouns I picked by hand. Sol's reading of the results adds the sharper question: **mental-state nouns (belief, memory, intention) also turn more than non-mental abstract nouns (law, war, money)** — 0.67 / 0.73 / 0.64 in the middle — so the line may be *about minds*, not about concreteness. Neither can be decided on 76 words.

`supersense.py` reuses what the broad lens already measured for ~4,000 words per model (`words_mid.csv`; no GPU) and replaces my lists with an **external labelling**: each word's WordNet supersense (its dominant one, ≥ 60% of its SemCor-weighted senses, else unlabelled). Frequency is **real corpus frequency** (wordfreq, Zipf scale) instead of the token-id proxy. **Words from my original lists are left out**, so this is a held-out replication.

* mental nouns = noun.cognition, noun.feeling, noun.motive
* concrete nouns = noun.artifact, animal, food, plant, body, object, substance
* non-mental abstract nouns = noun.possession, act, event, state, attribute, time, quantity, relation, process, phenomenon

**Predictions:**

* **P13 (replication at scale).** Mental vs concrete nouns, per-word middle-window lap turn, regression on group + Zipf frequency + unembedding norm + half-lens reliability + lens gain: bootstrap 95% interval **above 0 in at least two of three families**.
* **P14 (about minds, not abstraction).** Mental vs non-mental abstract nouns, same test, same rule.
* **P15 (do the models agree on which words turn?).** Exploratory in Sol's analysis (rank correlations 0.35–0.43); here with frequency, norm, reliability and gain regressed out of each model's turns first: Spearman **ρ > 0.2 with permutation p < 0.001 in all three model pairs**.
* Descriptive only: the turn profile over all WordNet supersenses in each model and its agreement across models; and pronouns (I / me / you / he / she / they…), for the "self and other" question, which cannot be tested properly with a handful of tokens.

**Calibration (dry run on shuffled turns, 200 shuffles):** a single test passes falsely 2.8% of the time; the two-of-three rule never passed falsely (0 of 400). `python supersense.py --shuffle` reproduces a dry run.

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
| `residual_check.py` | Post-hoc: identification from the part of each change that the current position does not predict. |
| `steer_transport.py` | Experiment 3b: steering with the direction carried through the fitted layer-to-layer rotation vs direct, with a same-angles-wrong-planes control (P22–P23). |
| `steer_transfer.py`, `make_steer_groups.py` | Experiment 3: cross-layer steering transfer, static vs changing words (P20–P21). |
| `identify.py` | Experiment 2c: exact-word identification across models from position, change, change shape (P18–P19). |
| `fingerprints.py` | Experiment 2b: per-word relational fingerprints across depth (anchor cosines), P16–P17; `extract` needs the cached lenses, `analyze` runs anywhere. |
| `supersense.py` | Experiment 2a: WordNet-supersense groups, real frequencies, held-out words; P13–P15 from `words_mid.csv` (no GPU). |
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
