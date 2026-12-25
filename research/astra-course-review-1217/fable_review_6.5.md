# Fable 5.2 (xhigh) review of 6.5 at 8e69dfa7, 2026-12-25: 6/10, merge after named fixes

# 6.5 review notes (Fable, independent) — worktree fable-409 @ 8e69dfa7

## Verified by running (CPU)
- mutants.py: wrong solutions that PASS the exercise tests
  - Crosscoder: same direction for both models' decoders (CC1); encoder as a tied property (CC3)
  - crosscoder_loss: decoder norms detached (L1), z detached (L4)  -> no gradient checks in the test
  - decoder_norm_ratio: L1 norm, L-inf norm (test vectors are axis-aligned / symmetric)
  - match_planted_features: R^2 returned, Spearman
  - svd_reconstruction_mse: test-mean centring, sum over entries (x24 -> flips the page's SVD-vs-crosscoder MSE comparison: 4.99e-4 vs 1.69e-4), per-model SVD, FVU returned
  - paired_activations: float32 output
  - inject_b_only_feature: draw order swapped (different pattern from the page's)
  - latent_scaling: intercept regression, own = |d_m|^2, clamp negatives, own = cosine
- toy2b: shared-direction init (passes test_crosscoder) -> Q1 accuracy 0.5 (key e=1.0), Q2 AUC 0.738 (key c >= 0.75): the key-run asserts "Q1/Q2 key has drifted" would fire in a learner's notebook
- toy2b: detached-norm loss (passes test) -> toy ownership accuracy 0.5, ratios [.38 .45 .68 .49 .6 .5]
- toy1: both models' shared decoders have norm exactly 1.0 -> page's "jitter changes B's decoder norm" explanation is false; matched shared latents are 0.50 in 7 of 8 seeds
- toy2a: spare latents get model-specific ratios in seeds 2,3,4,5 (0.11, 1.0, 1.0, 0.98/0.32), alive
- toy2a/b: Q1 accuracy over seeds 0-9: one seed gives 0.5; Q2 AUC over seeds: 0.747-0.874 (one seed in interval b), data seeds: 0.715-0.846
- toy3: with independent A-only/B-only features the rank-4 stacked SVD gives ratios [0.5,0.5,0.94,0.04] -> SVD names owners; page pair is anti-correlated (-0.68) by construction
- r65_diffsvd: on real Qwen base L12 activations (4,064 tokens), lesson's inject + Part-3 difference-SVD baseline: held-out |corr| 1.000 at strength 0.005 (crosscoder misses 0.1)
- r65_prep: 28,448 real tokens: mean |chat-base|/|base| = 0.208 (page: 0.207)

## Published practice (fetched today)
- Kissane et al. replication crosscoder.py/train.py: independent normal draws per (latent, model), norm 0.08, W_enc = W_dec^T, 400M tokens, lr 5e-5, l1 2, 16k latents
- Minder et al. 2025 App. K (ar5iv 2504.02922): "Decoder initialized as the transpose of the encoder weights", "Encoder and decoder for both models are paired with the same initial weights"; init norm 0.05 (L1), 1.0 (BatchTopK); 100M tokens; lr 1e-4; 73,728 latents. Library flag same_init_for_all_layers (default False). BatchTopK ranks by activation x summed decoder norm.
- Minder latent scaling: beta^eps excludes latent j from the reconstruction (error + own); beta^r uses full reconstruction; nu = base/chat; thresholds nu^r < 0.5, nu^eps < 0.2. Lesson's own/others/error split with one tau=0.5 on beta_act is a different test.

## Read only
- stored outputs: base-vs-chat L1 FVU .268 L0 120.5; BatchTopK FVU .534; control FVU .286; min live ratio .374 (base-leaning, never examined)
- latent 2584 (most chat-leaning) fires on 23.5% of held-out tokens; no interpretation after the cell
- 4 orphan PNGs from 2026-11-07 in media/
- "At the end of Part 4 ... layers 6 and 18" (master 1398): Part 4 never does

## CPU analog (real Qwen2.5-0.5B base+Instruct L12, 28,448 tokens, top-128 PCs = 71% variance, 1,024 latents, 2,000 steps, batch 1024, l1 1.5, lesson code)
See r65_results.jsonl / r65_tab.py. Strengths are not numerically comparable with the lesson's (d differs).
- independent init, identical pair: 0.0 control (p01-p99 .476-.534, median cos .998); 0.1 missed (.504/.02); 0.2 found in seeds 0,1,2 (ratio .998, corr .96); 0.4 found
- independent init, real base-vs-chat: no plant p01-p99 .461-.544, min .356, max .633, median cos .995; plant in chat side: 0.1 missed (.52/.07), 0.2 found (.997/.954), 0.4 found
- shared init (same 0.5 norm, encoder 2x), identical pair: 0.2 -> corr .40/.18/.29, ratio .86/.66/.70 (seeds 0,1,2); 0.4 found (.995/.992); L0 72 vs 46
- shared init, real pair: 0.2 missed (.661/.03); 0.4 found (.997/.991); 6000-step shared run timed out, not tested
- difference-SVD in the real pair (r65_svdk.py): top-1 direction corr .04/.08/.19/.95 at 0.05/0.1/0.2/0.4; best of 128 components (chosen on train) .30/.57/.82/.95
- r65_sym.py: shared init on identical models: ratio exactly 0.500000, cosine exactly 1 for every latent (symmetry)
- r65_altinit.py: correct init drawn as (n_latents, 2, d_model): passes test_crosscoder, toy ratios [0,1,.46,.69,.81,.5], Q2 AUC .726 (< .75 edge -> key assert fires)
