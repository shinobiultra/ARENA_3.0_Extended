# 13.4 — Sparse Autoencoders for Diffusion Models

**8/10, up from 5/10. Merge after targeted fixes.**

## Signature figure — genuine WOAH

[Paint one half](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/paint_one_half.png) is excellent. Feature 2460 puts a convincing avenue of trees on either side of the same street. The trunk emerging from the sand is particularly memorable. The failed right-beach intervention and the control accidentally producing palm trees make this a better experiment.

The [diagonal measurement](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/paint_measure_table.png) and subsequent [attempt to fool the score](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/fool_the_score.png) give learners three successive discoveries. This is genuinely ARENA-quality teaching.

Below, **M** denotes `master_13_4.py`, **T** the section's `tests.py`, and **O** `test_lesson_13_4_diffusion_saes_oracles.py`.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Margin rewards destruction | **Fixed** | Explicit decomposition and spectacular brown-rectangle counterexample. M:1745–1833 |
| Mismatched controls | **Partly fixed** | Painting uses untouched and norm-matched orthogonal controls. Attribute clamps retain a mismatch discussed below. M:1542–1572,2933–2959 |
| Gallery overclaims | **Fixed** | Training names, independent pictures, shuffled labels, explicit proxy limitations. M:1136–1204 |
| Successful rebalancing narrative | **Fixed** | Separate ranking/check seeds, failed discovery, damage and positive controls. M:2420–2421,2808–2826,3027–3034 |
| Weak quiz discrimination | **Fixed** | R7 passes, Q2 holds evaluation population fixed. M:3130–3136,3267–3273 |
| Three broken scaffolds | **Fixed** | Generated exercises notebook:605–630,709–722,2414–2422. |
| Eight-of-eight and silent examples | **Fixed** | Distinct positive pictures, explicit six-of-eight threshold. M:1000–1005,1138–1139 |
| Audit denominators and percentages | **Fixed** | 64 pictures, eight ages, probabilities and thresholded shares separated. M:2396–2401,2535–2556 |
| Group-average clamping | **Fixed** | Individual values and activation scales. M:2894–2895,2930–2955 |
| Block-selection leakage | **Fixed** | Separate 440/40/320 picture sets for fitting, selection and final EV. M:482,817–825,852–865 |

## Must fix before merge

**1. The repaired score remains remarkably easy to fool.** M:2152–2188,2222–2238.

The original rectangle earns +3.73 versus +4.14. The repair reduces that particular cheat to +0.18 versus +4.73. Choosing the rival text after seeing the failure is legitimate exploratory metric design. Declaring the hole closed goes too far.

**I ran another cheat.** Using the pinned CLIP model on CPU, the lesson's scoring functions and the three displayed seed-100 scenes extracted from the PNG, I obtained:

| Intervention | Repaired gain |
|---|---:|
| Feature 2460 | +4.80 |
| Pasted grayscale noise, 2×2 pixel blocks | **+5.25** |
| Grayscale noise resized like the displayed crops | +4.56 |

Each noise result averages 16 noise draws. This is a thumbnail-based stress test on one generation seed, separate from the notebook's full experiment. The noise texture was selected exploratorily.

Turn this into another prediction exercise. Freeze the revised score, then evaluate unseen scenes, seeds and distractors against blinded human judgments of tree presence and location. Until then, report exactly which cheat the repair rejects.

**2. The quiz teaches mechanisms it hasn't established.** M:3287–3316,3382–3395.

- **Q2:** Held-out silence does not establish permanent training death. The reveal claims a feature that never wins early cannot win later. My CPU TopKSAE toy found an initially silent feature firing after eight Adam updates despite its encoder column remaining unchanged. Track first firing, revival and training-versus-evaluation silence throughout training.
- **Q3:** Three final CLIP measurements cannot establish that later steps repair an earlier edit. Duration and timing vary together. Run each singleton step and inspect intermediate predicted clean images after an isolated early edit.
- Q1's assertion that the sparser model cannot explain more held-out variance is unjustified. The two additional training seeds quoted in Q1/Q2 are absent from the promised key-run cell.

**3. Important wrong solutions still pass.** Confirmed by CPU mutations.

| Accepted implementation | Test location |
|---|---|
| Both hooks edit only the first requested step | T:197–215,311–338 |
| Omit label transpose, crashing on realistic dimensions | T:342–352 |
| Score difference images instead of subtracting scores | T:277–307 |
| Return the mean gain as both confidence limits | T:304–307 |
| Return FP32 clamped activations to the FP16 model | T:311–338 |
| Substitute a normal interval for the required bootstrap | T:261–274, O:291–312 |

Add multi-step, nonsquare, FP16, nonlinear-score and heterogeneous paired-effect fixtures. The difference-image mutant produced 0.0625 against the correct 0.3125.

**4. Tighten experimental language.** M:464,1217–1224,2286,3498. The new pictures also select gallery exemplars. Disclose brush selection before the experiment. This establishes that **one selected decoder direction can induce spatially targeted tree-like imagery**. Typicality, natural causal use and monosemanticity remain open.

M:2914,2933–2935,3029 also claims exact clamp-length matching, although the calculation assumes zero existing codes. Measure realised perturbations or qualify the wording. The search compares positive maxima with absolute shuffled maxima (M:2645,2745,2776). Align those statistics.

## Quiz

Verified against saved solutions notebook:4008–4043.

| Question | Executed result | Key |
|---|---:|---|
| Q1 | 0.798 | c |
| Q2 | 2,811 | e |
| Q3 | 0.04 < 0.85 < 4.38 | C < B < A |
| Q4 | 0.511 | b |
| Q5 | 0.85 | d |

**R7 passes.** Constant `d` or `e` earns 3/10 = **30%**. No earlier text gives away a target answer. The commitment cell precedes the key correctly.

## Optional polish and verification

Hide answers inside Reveal dropdowns rather than their visible titles (generated page:2641–2688). Make sampler noise independent of batching (`utils.py:76–80`). My CPU scheduler probe confirmed that seed 101 changes trajectory when regrouped.

**Ran:** 22 focused oracle checks with plotting stubbed, 41 quiz checks, mutation and CLIP probes, notebook parsing, preservation audit (500 files, zero blockers). Inspected all 20 PNGs and saved execution outputs. Sandbox-dependent tests were excluded. No fresh-kernel diffusion run, GPU training or file changes.