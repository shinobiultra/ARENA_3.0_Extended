# 6.5 — Crosscoders and Model Diffing · **7.5/10**

**Recommendation: targeted rework before merge.** The redesign is substantially better. The remaining problems concern what learners are taught to conclude from the measurements.

## Signature figure — genuine woah

**Yes.** `crosscoder_injection_calibration.png` is the payoff this lesson needed. I inspected all eight PNGs.

The jump between strengths 0.10 and 0.15 is immediately legible. Held-out correlation goes from **0.090 to 0.990**, ownership from **0.510 to 0.994**. Even better, the largest ratio at 0.10 is *lower* than the uninjected control's. A real planted difference can be practically invisible to this diagnostic. That's memorable.

The initialization comparison could make this figure exceptional.

## Earlier findings

All abbreviated master references below refer to `master_6_5.py`.

| Finding | Status | Evidence |
|---|---|---|
| Weak figure | **Fixed** | `:1742–1756,1846–1958`. Real activation calibration, zero control, training selection and held-out evaluation. |
| Wrong behavioural target | **Fixed** | `:339–385,1138–1170,1251–1274`. One frozen readout defines labels and intervention. Saved reconstruction Δ falls from 2.081 to −0.108. |
| Decoupling counterexample | **Partly fixed** | `:2060–2073,2117–2125`. Own contribution is correctly subtracted. The original counterexample passes, but a stronger one below still fails. |
| Q4 leak, crash and points | **Fixed** | `:2340–2352,2384–2424`. No numerical answers in the answer cell. I graded the correct ranking successfully for 3/3. |
| Mixed SVD baselines | **Fixed** | `:1146–1186`. Separate dictionary and difference-direction baselines, with their respective measurements. |
| Evaluation-set selection and orientation | **Fixed** | `:887–892,1138–1155,1859–1869`, `utils.py:53–61`. Both choices use training data. Shuffled AUC is 0.457. |

## New problems, most serious first

1. **The 27 decouplings remain unsupported.** `:2107–2125,2172–2186`. **CPU counterexample:** take two identical models, two independent binary latents with all four combinations equally represented, and identical decoder dictionaries with rows `(1,0)` and `(3,1)`. Reconstruction is perfect. For the first latent the normalized own contribution is .40 and others .60. The lesson declares *decoupling*. Both features are perfectly shared. Ordinary overlapping directions suffice. Report projection contributions descriptively, and run this diagnostic on base/base before assigning mechanistic labels.

   There's another failure. Liveness uses 30,480 tokens, scaling only 16,384. A perfectly shared latent firing seven times exclusively after that window is classified chat-specific. I reproduced this too. Require sufficient support in the actual scoring window and abstain otherwise.

2. **The spare-latent story is wrong.** `:804–809,914–919,2436–2441`. **CPU:** latent 0 never fires on held-out data. Latent 4 tracks shared topic at **|r|=.9994**, alongside latent 3 at .9997. Removing latent 4 raises MSE from approximately .00017 to .0101. Calling both spare conceals a lovely feature-splitting example. With four latents, changing initialization seed to 3 drops ownership accuracy to .50. Exactly enough capacity guarantees nothing.

3. **Q2 confuses prediction with feature recovery.** `:2447–2453,2534–2541`. **CPU:** both exclusive features match latent 0, whose ratio .723 classifies it as shared. Its B-feature correlation is .542. The actual planted B amplitude scores AUC .727, while the noise contribution to the readout alone scores .901. Explain why the learned score reaches .830 despite poor recovery.

4. **Important incorrect solutions pass.** Confirmed by CPU mutation tests.

   - `tests.py:80–96` accepts ignoring B's reconstruction error, detached decoder norms and a hardcoded .5 penalty.
   - `tests.py:100–113,155–170` accepts Manhattan decoder norms and centering held-out data with its own mean.
   - `tests.py:207–235` accepts hardcoding injection rate .1, silently invalidating Q3 and Q5.
   - `tests.py:239–303` accepts replacing the own-direction inner product with the product of norms. Orthogonal decoders then receive own contribution 1 instead of 0.

5. **Overclaims.** `:1933,2177–2182,2221–2225`. A .5 ratio establishes equal lengths. Cosine .06 establishes weak alignment. Neither measures displacement from initialization or establishes why training behaved that way. Measure displacement directly.

## Initialization decision

**Use paired initialization for the real experiment and show both.** [Minder et al., Appendix K](https://arxiv.org/pdf/2504.02922#page=34) initialize corresponding model weights identically, with transposed encoder/decoder initialization and separately tuned L1 and BatchTopK norms.

Keep independent initialization as a controlled comparison. Overlay both sweeps and ask for predictions before revealing them. Your supplied .2 result — **.942 correlation despite .617 ownership** — is arguably the lesson's best second surprise. Teach recovery and exclusivity as separate measurements. Paired initialization also makes base/base symmetry nearly automatic, so retain the independent-start control.

## Quiz

Saved outputs in `*_solutions.ipynb:3151–3176` confirm every key.

| Q | Result | Key |
|---|---|---|
| 1 | 1.00 | e |
| 2 | .830 | c |
| 3 | .914 | d |
| 4 | .2192, .2684, .2602 | L6 < L18 = L12 |
| 5 | .508 | a |

**R7 passes.** Constant `a` earns 4/12 = **33.3%**. No earlier text gives away a changed-run answer. The generated page still exposes the key immediately below the answer template (`05_[6.5]_Crosscoders_and_Model_Diffing.md:2085–2102`). Collapse it. Compare Q4 ranking semantics instead of display strings (`:2584`).

## Merge boundary

**Required:** correct the scaling interpretation and support check, spare-latent and Q2 explanations, strengthen the tests above, and demonstrate initialization sensitivity.

**Optional:** add the missing removal measurement to Try it yourself (`:1328–1358`), complete the quiz figure, and remove four obsolete PNGs.

**Verification:** 43 oracle tests and 41 quiz checks passed, preservation passed for 500 files. CPU toy reruns, mutations and counterexamples executed read-only. GPU results inspected from saved outputs. No fresh-kernel GPU execution or files changed.