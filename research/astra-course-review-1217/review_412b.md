# 13.4 Diffusion SAEs — re-review

**8.5/10. Merge after targeted fixes.** The rework substantially improves both the experiment and the teaching.

## Signature figure — genuine WOAH

[Two brushes, then swapped](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/two_brushes.png) is now the right signature figure. The street is spectacular. Feature 5537 grows an avenue of trees, feature 7854 produces a market stall, and swapping their positions swaps what appears. The coloured bars make the experiment immediately legible.

The kitchen is arguably the better teaching example. The brushes produce a post and crowded shelves. Suddenly the learner has to reconsider what these features mean.

The [diagonal measurement](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/where_and_what.png) and [three progressively defeated scores](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/three_scores.png) make this a particularly strong ARENA sequence.

Below, **M** = `master_13_4.py`, **T** = section `tests.py`, **O** = oracle test file, **P** = generated page, **N** = solutions notebook.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Margin rewards destruction | **Fixed** | Explicit decomposition and visual counterexample. M:1613–1671 |
| Weak painting control | **Fixed** | Second dictionary feature, equal strength, comparable pixel disturbance. M:1401–1427,1720 |
| Repaired score still fooled | **Fixed** | Full-resolution blur, green noise, grayscale noise and typography tested. Score 2 gives noise +4.18 versus brush +2.39. N:2713–2719 |
| Selection disclosed too late | **Fixed** | Explicit 33-feature search and selected scenes before painting. M:1333–1334 |
| Gallery overclaims | **Partly fixed** | Independent naming check and showcase selection disclosed. Remaining claims below. M:1001–1007,1089 |
| Silent examples and eight-of-eight | **Fixed** | Distinct positive pictures, explicit six-of-eight. M:864–869,1003–1004 |
| Trivial shuffled-subject control | **Fixed** | Replaced with 2,000 random directions. M:1006–1047 |
| Block-selection leakage | **Fixed** | Fixed block and separate training/evaluation sets. M:268,420–439 |
| Repetition, prerequisites, pace | **Fixed** | 13.3 included, familiar machinery supplied, focused exercises retained. M:78,534–595,1296–1317 |
| Broken scaffolds | **Fixed** | All ten exercise stubs have tests and collapsed solutions. Exercises notebook:367–380,1781–1794,2771–2784 |
| Audit denominators, blanks, pooled agreement | **Fixed** | 64 per prompt, eight ages, two blank controls, within-doctor agreement. M:2396–2398,2477–2513 |
| Failed discovery, working search, shuffled maxima | **Fixed** | Animal correlations replicate, doctor correlations collapse, absolute maxima aligned. M:2744–2756,2790–2794 |
| Group clamps and length matching | **Fixed** | Individual scales and measured movement, 678 against 675–677. M:2804–2808,2829–2835, N:3630–3633 |
| Prediction spoilers | **Mostly fixed** | Rectangle repair and scatter answers now follow results. The introduction still promises a second successful cheat. P:31,1549–1606,2100–2107 |
| Previously accepted wrong solutions | **Fixed** | All nine named mutations rejected on CPU. O:263–340 |
| Quiz discrimination, seeds and mechanisms | **Partly fixed** | Sweep, extra seeds, firing history, singleton steps and Q5 calibration added. Remaining issues below. M:711–774,3272–3313 |
| Reveal titles and sampler batching | **Fixed** | Neutral titles and per-picture generators. P:2507–2554, `utils.py`:76–83, O:451–458 |

## Must fix before merge

**1. The headline gain is described incorrectly.** M:1854–1860,1961–1964.

The +4.17 measures the difference between two *localisation contrasts*. The tree brush scores approximately +3.3 and the market brush −0.9. It isn't a direct comparison of painted halves.

**Ran:** leaving both painted halves unchanged while lowering each opposite half by 0.5 produces a perfect-looking gain of +0.5 [0.5, 0.5]. Explain this alongside the diagonal table. The actual figure remains convincing.

**2. Important wrong implementations still pass all 19 learner tests.** CPU mutations confirmed.

| Accepted implementation | Counterexample | Location |
|---|---|---|
| Independently sort both samples before paired bootstrap | Opposing ramps turn [−0.267,+0.267] into [0,0] | T:277–296 |
| Omit right-to-left spillover | Correct −0.25 becomes +0.25 | T:300–342 |
| Name by strongest picture instead of mode | Seven matching subjects out of eight become one of eight | T:153–168 |
| Shuffle signs instead of continuous probabilities | Every positive probability becomes identical, null collapses to zero | T:437–455 |

Add these fixtures. Also fix the erroneous `["random"]` diagnostic at T:329.

**3. The blind exercise asks two different questions.** M:2245–2259,2272–2311. Readers judge visible trees. CLIP judges changes relative to an unseen original. Untouched images therefore mechanically score “none.” Hide the prefilled AI judgments and distinguish presence from intervention effects. The AI examples cannot establish human agreement.

**4. Tighten causal language.** M:1079,1121,2794,2908,3180. Failed names needn't be luck. A red square identifies activation location, not the feature's entire receptive field. Continuous doctor scores retain variation. Two displayed damaged pictures cannot establish that all 64 lost their subjects. Training-time firing doesn't establish training-specific content either.

## Quiz

**Ran scorer and checked saved outputs** at N:4116–4159.

| Question | Executed result | Key |
|---|---:|---|
| Q1 | 0.795 | c |
| Q2 | 2,725 | d |
| Q3 | 0.03 ≈ 0.54 < 3.80 | C = B < A |
| Q4 | 0.506 | b |
| Q5 | 0.72 | e |

**R7 passes.** Exact matches only. Constant `d` or `e` earns **3/10 = 30%**. No earlier page text reveals a quiz answer. Commitment precedes the key correctly.

**Optional:** Q3's equal-additive model also earns 3/3 despite missing the discovery that singleton effects sum to 0.89 versus 4.22 together. Ask for the magnitude too. Correct the firing-gap off-by-one at M:3265.

**Verification:** Ran 68 focused checks with plotting stubbed, additional CPU mutations, notebook parsing and preservation audit (500 files, zero blockers). Inspected all 28 PNGs and saved outputs. Excluded sandbox-dependent checks. No fresh-kernel diffusion run, GPU training or edits.