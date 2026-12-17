# Verified: Correctness bugs, 13.4 / 13.5 / 13.6 (snapshot astra-b28 @2faf8358)

## 13.4 — Sparse Autoencoders for Diffusion Models

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.4-B1 | TopKSAE, metrics, scorers commented out in exercise notebook | ALREADY FIXED | Exercises nb cell 24 shows `# class TopKSAE(...)` fully commented (bare-# bug class, fixed on live branch) | — |
| 13.4-B2a | Opener says all eight agree for 68%; threshold is six of eight | CONFIRMED | `master_13_4.py:52` "all show the same subject" vs `:865` `purity >= 0.75` (=6/8) | T |
| 13.4-B2b | 30 firing positions can be one image; top-8 can include zero-activation images | CONFIRMED | `master_13_4.py:893,863`: per-image max then `topk(min(n,len))`; eligible = fires>=30 positions, not images (code reading) | C |
| 13.4-B3a | Audit text says 48 images per prompt; code uses 64 | CONFIRMED | `master_13_4.py:1516` "48 pictures ... 48 seeds" vs `:1559` `N_AUDIT = 64` | T |
| 13.4-B3b | Audit text says ten age labels; code uses eight | CONFIRMED | `master_13_4.py:1523` "ten labels ... 10..80" vs `:1527` `AGES` has 8 | T |
| 13.4-B3c | Mean P(woman) 0.08/0.93 reported as image shares 8%/93%; thresholded shares are 2%/100% | CONFIRMED | `master_13_4.py:1798` summary "perceived as women in 8% ... 93%"; table `:1610-1614` women share 0.02/1.00 | T |
| 13.4-B4 | On-clamping writes one group-average activation into every feature, not per-feature x20 | CONFIRMED | `master_13_4.py:1720` `ON_MULTIPLE * mean(typical[f] for f in features)` single scalar `v`; text `:1682` "20 times their typical activation" | D |
| 13.4-B5 | Same 40 validation images select block and give final held-out EV | CONFIRMED | `master_13_4.py:697,709-711,739` pilot and final both use `block_acts[440:]` (40 images, seed only reshuffles positions) | D |

## 13.5 — Diffusion Transformers and ConceptAttention

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.5-B1a | "Text queries never used to predict anything" is false: they feed later image K/V via text residual | CONFIRMED | `utils.py:146-154` txt updated from txt_out and fed to next block's K/V; only last block's txt output unused. Text at `master_13_5.py:1428` | T |
| 13.5-B1b | Reason for tiny-model failure is untested but asserted as fact | CONFIRMED | `master_13_5.py:1428` hedges ("didn't test"), but `:1826,2332` state it flatly | T |
| 13.5-B2 | Key-space map uses softmax over concepts, exposition conflates with ordinary attention | REFUTED (mostly) | `master_13_5.py:1086` states softmax over concepts, same normalisation as output space; only `:876` "usual attention map" wording is loose | T (optional, :876) |
| 13.5-B3a | Q5 calls background the complement of object "by construction"; it is an ordinary embedded word | CONFIRMED | `master_13_5.py:2178` "by construction" vs `:1583` `CONCEPTS = OBJECTS + ["background", ...]`, plain word | T |
| 13.5-B3b | Quoted 0.24 is aggregate cyclic-swap over eight categories, not "dog on cat" | CONFIRMED | `master_13_5.py:1673-1676` `other` = next object cyclically, mean over items; `:2178` attributes 0.24 to dog-on-cat | T |
| 13.5-B4 | Changing TRY_PROMPT to omit "dog" raises ValueError (hardcoded words=["dog"]) | CONFIRMED | `master_13_5.py:1861` `words=["dog"]`; `utils.py:317-324` `word_positions` raises `ValueError` when absent; cell invites changing the prompt (`:1849`) | C |
| 13.5-B5 | Wrong-but-uniform attention probs pass test_scaled_attention | CONFIRMED | Replayed: SDPA output + uniform probs -> "All tests in test_scaled_attention passed!" (`part5_dit_concept_attention/tests.py:58-64` checks shape and sum only) | T |

## 13.6 — Autoregressive Image Tokens

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.6-B1a | Opener says local decode changes nothing outside one patch; decoder support is up to 20x20 px | CONFIRMED | `master_13_6.py:48` "nothing else can"; perturbing one token of the `:377-384` decoder changes a 20x20 pixel block (`verify/rf136.py`) | T |
| 13.6-B1b | Saved output itself reports 15 changed pixels outside the patch for local decode | CONFIRMED | `master_13_6.py:51` "15 for the local decode" (vs 78 regenerated); contradicts "nothing else" | T |
| 13.6-B2 | Greedy described as globally most probable image; it is per-token argmax | CONFIRMED | `master_13_6.py:982` "most likely image", `:1082` "single most likely image"; code `:990` per-step `argmax` | T |
| 13.6-B3 | Inverse CDF promises first cumulative > u but implements >= | CONFIRMED | `master_13_6.py:951,977` `(cumulative < u).sum`; equal probs, u=0.5 returns 0 where strict gives 1 (`verify/pick136.py`) | T |
| 13.6-B4 | After-object control can edit last object token when it is 63 | CONFIRMED | `master_13_6.py:1416` `min(63, int(last)+9)` = 63 when last=63; whether any scene hits it not checked | C |
| 13.6-B5 | Signature claims three blue replacements; third tile has ~9 blue pixels, below threshold 20 | CONFIRMED | `master_13_6.py:1587` "three of the six"; signature.png row 3 tile, resampled to 32x32 with lesson HSV thresholds: 9 blue px (rows 4, 6: 60). Approximate (PNG resampled) | T |
| 13.6-B6 | Q3 claims every gap >= 0.15; seed 2 gives 0.356-0.219=0.137 | CONFIRMED | `master_13_6.py:1843` text lists first 0.219, middle 0.356 for seed 2; gap 0.137 | T |
