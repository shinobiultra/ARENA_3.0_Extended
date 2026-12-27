# Astra 6.3 Ultra on 6.5, 2026-12-27, commit a47e597ad

**7/10 — Rework.** The calibration experiment is genuinely memorable, but the lesson undersells simpler methods, overstates what decoder norms establish, and spends too much computation establishing peripheral results.

## Must fix, in priority order

1. **CODE — Give the cheap rival a fair chance.** `master_6_5.py:2238–2243,2516–2526,2925–2927`. At strength 0.2, blind crosscoder correlation is 0.985 versus PC1’s 0.037. But **PC3 wins on all three seeds**, averaging 0.980. At 0.1, PC10 wins all three, scoring 0.783 versus the best latent’s 0.081. The claim that nothing distinguishes those directions is untested. Add a label-free selector among PCs, e.g. excess variance in B versus A, and compare informed methods against the training-trigger mean difference and linear regression on amplitude. Freeze the selector before fresh seeds. These require no more Qwen calls.

2. **CODE — The toy has a much stronger simple baseline.** `master_6_5.py:1235–1264,1294–1304`. I fitted the top difference direction on training examples and projected A and B **separately** onto it. Held-out correlations with their respective exclusive amplitudes were **0.99988 and 0.99984**. Regressing B’s activations on that projection recovered its planted direction with cosine 0.9995. Removing that fitted contribution left mean Δ −0.135, versus the crosscoder’s −0.107. Add this comparison. The crosscoder’s distinctive achievement here is recovering a whole sparse dictionary.

3. **CODE — Isolate the covariance experiment.** `master_6_5.py:376–382,1325–1357`. Switching off alternation also changes exclusive-feature standard deviations from 0.58/0.75 to 0.36/0.38. Shuffling only B’s amplitude preserved both marginals. With correlation −0.015, I still obtained SVD ratios 0.71/0.54/0.53/0.04. Teach the role of variance separation alongside correlation.

4. **CODE — Get under 30 minutes.** `master_6_5.py:2649–2664,3297–3315`. Saved execution took 38:09. Make the three shared-start fits and three unasked frequent-feature fits optional reproductions, retaining their results and explanations. That removes six of 33 large fits, estimating 29:44. Remove duplicate toy seed-zero runs too. Time a fresh run and preserve all three central seeds.

5. **TEST — Catch mistakes that survive until expensive training.** `part5_crosscoders/tests.py:163–183,231–251,400–511,535–576`. Actual passing wrong implementations included unguarded correlation returning NaN on a dead latent, repeating one orthogonal removal, ignoring `N_MATCH`, accepting one firing, omitting float32 casts, and averaging scaling denominators across latents. The missing casts crash on bfloat16. Add a dead column, both orthogonal signs, a training-tail decoy, 49/50-fire cases, bfloat16 inputs and unequal amplitude columns.

6. **TEXT/TEST — Harden the quiz.** `master_6_5.py:2995–3086,3132–3136,3291–3323`. Keys **e/c/d/e/a** are correct. Minimum seed-to-edge margins are 0.142/0.086/0.046/0.085/0.041. Constant e earns 5/15, passing 35%. But choosing whichever outer interval is wider earns **9/15 without reading a question**. Gain, energy and variance rules earn 12/15 with Q2 guessed at chance. Replace one with an equal-energy counterexample, independently validate Q3’s post-hoc edges, and check every Q1/Q2 seed.

7. **TEXT/TEST — Correct overclaims.** `master_6_5.py:71,1295,1813,2933–2938`. MSE is 1.71e−4, live count 8,172. Ratios indicate relative writing strength. Scaling finds 3/40 below threshold against 2/38 identical-model controls, insufficient evidence of exclusivity.

## Learner and controls

The intervention histogram delivers the fastest aha. The calibration plot visibly exposes the 0.125 seed-2 miss. Keep both. Move the owner identifications at `:827–829` after matching. Combine the trivial removal exercise with its excellent experimental control.

Perfect AUC is 1, random 0.5. Noise alone scores 0.901 in Q2. Perfect amplitude correlation is 1, independent scores near zero, yet identical-model subtraction gives virtually any random projection 1. The lesson commendably exposes both traps.

**Checks:** Read R9, original 1.2 and its induction detector, learner exercises in order, master, page, saved outputs and all four figures. Short CPU probes, mutation checks, 112 oracle and 19 quiz tests passed using read-only import workarounds. No GPU rerun, preservation audit or edits.