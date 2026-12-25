# 14.4 The JEPA Family — 7.5/10

**Recommendation — rework before merge.** Substantial improvement over `402275a3`. The language evaluation is repaired, the controls are more informative, and the video experiment finally has a memorable visual payoff. Its central scientific inference still has a serious shortcut.

Reviewed `538af41b60e6`. References use `master` for `master_14_4.py` and `page` for the generated Markdown.

## 1. Signature figure — genuine visual woah, incomplete experiment

**`counter_motion.png` is the signature figure this lesson deserves.** The magenta/green displacement, correctly oriented arrows, reversal and surprisingly competent shuffled twin make an immediately intelligible experiment. The trained model scores 1.23 pixels MAE, shuffled 1.83, random 4.00.

`signature.png` is now a useful synthesis. Separate scales, numerical labels and the next-token baseline fix its major defects. The video bars remain tiny.

**Unfortunately, I found a shortcut that solves the new intervention without seeing motion at all.** Details below.

## 2. Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Five-world figure | **Fixed** | `utils.py:412–433`, `master:2626–2629` |
| Invisible swap and backwards arrows | **Fixed** | `utils.py:346–375`, `master:1841–1853` |
| Disentanglement overclaim | **Partly fixed** | Displaced frame and zero baseline added, inference still overstated. `master:1705–1754` |
| Fictional reusable core | **Partly fixed** | Dead exercises removed, intervention and bootstrap added. Only two worlds use the core, yet Bonus still claims five. `master:46,227–233,3291` |
| Contradictory controls | **Partly fixed** | Matched intervals and raw-scale probes added. Remaining overclaims below. `master:2741–2786` |
| Opener spoilers and intuition | **Partly fixed** | Both spoilers removed, effective-rank intuition improved. Interpretation dropdowns still absent. `master:40–54,305–313`, `page:872–889,1563–1585` |
| Language null and matched control | **Partly fixed** | Honest weight-1 interpretation and matched weight-100 controls, problematic Q5 conclusion. `master:2596–2598,3154–3157` |
| GPT-2 prompt boundary | **Fixed** | CPU verified 300/300 correct prefixes, previously 0/300. `master:2501–2505,2533` |
| Regex collisions and retrieval | **Fixed** | CPU verified 600 distinct targets. String-based scoring implemented. Stale explanation remains. `utils.py:255–272`, `master:2541,2586` |
| Trainable caption target | **Fixed** | `master:1950,2173–2183,2249–2252` |
| Chirp, Q1 explanation, Q4 chance | **Fixed** | `utils.py:96`, `master:2995,3095–3097` |
| Five previously surviving mutations | **Fixed** | All five now rejected in CPU probes. `tests.py:63–67,188–200,290–292,397–400` |
| Flow stability and preblur | **Partly fixed** | Correct blur order. Five saved seeds score 0.005–0.008, but stability of counter-motion remains unmeasured. `master:1588,1681–1694` |
| Development overlap | **Partly fixed** | New motion seed 5000, identical 3,500 MNIST identities. `master:1614–1620`, `utils.py:109–119` |
| Q3 giveaway | **Fixed** | C now uses random motion features. `master:2969–2976,3220` |

## 3. New problems, most serious first

1. **The final frame alone solves counter-motion.** Both digits always start at y=32. On the exact cached MNIST examples, the sign of the final image’s brightness-weighted spatial moment \(\sum I(x,y)(x-31.5)(y-31.5)\) classified **600/600 directions correctly**. Broadcasting ±4 accordingly scored **0.013 pixels MAE** through the lesson’s own scorer, versus MC-JEPA’s 1.23. Two empty threshold masks explain the residual. This defeats the exclusivity claim at `master:1767,1842–1864,1894`. Reverse the clips in time too, giving opposite motions identical final frames. My static classifier then scored **300/600**. Make this shortcut a learner exercise.

2. **The intervention still overclaims causality.** Equal rounded MAE against original velocities doesn't establish zero predicted motion. Similar aggregate digit accuracy (68% versus 66%) doesn't establish individual prediction invariance. Shuffling changes both objectives, so photometric warping alone remains unisolated. Rolling 300 digits also creates dependent bootstrap pairs. `master:1585–1593,1732–1752,1842,1881–1898`

3. **Raw-scale ridge failure cannot establish lost information.** CPU counterexample using the lesson’s probe and a perfectly informative feature \(x=10^{-5}y\) gave raw error **1.010** and standardized error **0.000000015**. The fixed ridge grid penalizes tiny features heavily. Calling surviving information noise is unjustified. `master:639–653,2779–2786`

4. **Wrong solutions still pass.** CPU-verified survivors include spatially averaging the entire flow field, detaching vertical displacement, ignoring encoder positions, hardcoding MSE in `masked_step`, detaching InfoNCE targets and detaching the language-model loss itself. The averaged warp completely erased opposite motions in my two-point fixture. `tests.py:163–208,274–293,337–352,388–401`

5. **Source fidelity.** The fixed audio mask omits [A-JEPA’s masking curriculum](https://arxiv.org/html/2311.15830#S3.SS2). The paper explicitly discusses interpolation shortcuts. Label this adaptation accurately. `master:1089,1164–1172,3295`

## 4. Quiz

All keys match the executed notebook.

| Question | Saved result | Key |
|---|---:|---|
| Q1 | 0.039 | b |
| Q2 | 0.271 | d |
| Q3 | 0.707 / 0.811 / 0.953 | A < B < C |
| Q4 | 0.308 | c |
| Q5 | 116 and 81 matches | a |

**R7 passes.** Exact credit only. Constant a, c or d earns **3/11 = 27.3%**. No earlier explicit answer giveaway found. `master:3072–3079,3259–3266`

Q5 claims gradient dominance without measuring gradients. Seed 1’s matched-versus-shuffled error difference is +0.040 [0.010, 0.073], undermining the claim that pairing doesn't matter. `master:3154–3156`

## 5. Merge decision

**Must fix:** counter-motion shortcut and dependent pairs, causal and collapse claims, surviving high-impact mutations, Q5 interpretation, and missing interpretation dropdowns.

**Optional:** add spectral baselines. On fresh CPU draws, a simple FFT achieved 0.000023 frequency error and pooled mel features achieved 0.011 pitch error. Update Setup’s runtime to the saved 14m47s.

**Verification:** 103 focused checks passed with plotting imports stubbed, one filesystem-dependent scorer test excluded. Preservation audit passed all 500 files. Inspected all eight PNGs and verified byte identity with notebook outputs. All 21 stubs have tests and collapsed solutions. No fresh training, GPU execution or file changes.