# 5.4 — Mamba-2 and State-Space Duality

**8.5/10. Merge after named small fixes.** This is a substantial improvement over the previous 6/10. The lesson now has a coherent discovery arc, from unexpected copying through mathematical duality to causal interventions on a pretrained model.

**Signature — genuinely WOAH.** [signature.png](chapter5_modern_architectures/exercises/part4_mamba2_ssd/media/signature.png) is excellent. The induction stripe, the signed response jumping to **+1.66 at position 51**, its disappearance when carry is erased, and the deliberate redirection of copying belong together. I inspected all 13 PNGs and reproduced the impulse and redirection on CPU.

## Earlier findings

All master references below refer to `master_5_4.py`.

| Finding | Verdict | Evidence |
|---|---|---|
| CPU imports and cold-cache weights | **Fixed** | `:153–201,223`, `utils.py:23–45`. Pinned download, CPU dispatch, optional kernels removed. Ran reference inference with CUDA extras blocked, using cached weights. |
| Misleading length controls | **Fixed** | `:2299–2306,2399–2423,2488–2518`. Replacement experiment measures both fillers at every distance and intervenes separately on fading and writing. |
| Chunk-boundary cancellation | **Fixed** | `:867–873`, `tests.py:228–236`. Repeated the original \( -2^{54} \) counterexample and obtained exactly \(e^{-1}\). |
| Timing and inactive-head overclaims | **Fixed** | `:975–978,1467–1473`. Saved timings agree with the text. Short memory is distinguished from overall head usefulness. |
| Q1 repeats worked example | **Fixed** | `:2586–2601`. New four-chunk question requires reasoning about the entire operator. |

## Must fix before merge

### 1. The right panel demonstrates redirection, but the uniqueness claim goes too far

`master_5_4.py:1965–1969,2038–2050,2164–2169,2217,2533`

**Ran.** The shifted token beats the correct token at 232/264 scored positions, but wins across the vocabulary at only **28/264**. The reported 1,400× increase describes geometric-mean probability. Arithmetic-mean probability rises 98×.

The controls are genuinely informative. However, the neighbouring diagonal removes weaker entries, shifting keys changes every position, and subsequent layers recompute their inputs. A repeat detector followed by relative-position retrieval could also explain these results. Remove “Only a lookup by content predicts that.”

**Best improvement — I tested it.** On eight new sequences (seed 5), reorder four ten-token blocks from ABCD to CADB. Score the five interior successor predictions per block after four tokens of context.

| CPU intervention | Mean log-prob | Correct top-1 |
|---|---:|---:|
| Intact | −0.463 | 153/160 |
| Remove fixed-offset entries | −0.464 | 153/160 |
| Remove content-aligned successor entries | −12.625 | 0/160 |

This exploratory result is spectacular. It separates the positional explanation much more directly. I would add it to Part 4.

### 2. Q5 has two defensible answers

`master_5_4.py:1871–1874,2688–2692,2910–2915`

**Ran.** The question describes mean log-probability over the second copy. Averaging all forty tokens gives **−1.159 (d)**. The actual `copy_score` excludes five tokens and gives **−0.374 (e)**. Explicitly specify the scoring window in Q4 and Q5.

### 3. Correct the mechanistic explanations

- `:823` says recurrence cannot be parallelised. This directly contradicts `master_5_3.py:434–461`, where learners implement an associative parallel scan.
- `:2330,2792–2793` overstate the geometry. Arbitrarily many keys can lie perpendicular to the first forty keys in 128 dimensions. Repeated tokens also needn't produce identical contextual keys.
- `:2513–2516` claims unchanged fading after disabling writes. **Ran:** later heads' survival factors changed by up to 0.257. The intervention supports interference as an important limitation here, without isolating an unchanged fade trajectory.

### 4. Strengthen exercise tests

**Ran these incorrect mutations successfully against the learner tests.**

| Accepted mistake | `tests.py` |
|---|---|
| Construct the fresh control by cyclically shifting the original tokens | `:72–103` |
| Ignore carry cuts whenever `initial_state=None` | `:258–267` |
| Fabricate the cut response by masking the uncut measurement | `:414–442` |
| Ignore `first_reader` and always start halfway through | `:445–485` |
| Omit confidence intervals or the source marker | `:518–550` |

The repository oracle suite even explicitly accepts a recurrent loop inside every chunk (`test_lesson_5_4_mamba2_ssd_oracles.py:79–89,114–119`), defeating Exercise 7's algorithmic objective.

## Quiz

All keys match the executed solutions notebook (`:3528–3584`).

- Q1 **d**, 0.492
- Q2 **a**, −0.01
- Q3 **SHUFFLED320 < SHUFFLED160 < RANDOM320 < RANDOM160**, respectively −6.05, −3.47, −1.27, −0.43
- Q4 **b**, −10.10
- Q5 **e**, −0.37 under the implemented metric

**R7 passes.** Ran the scorer. Constant b or e earns 4/12 = **33.3%**, with zero neighbouring credit. No complete answer is disclosed beforehand, although Part 5 supplies one Q3 ordering. The answer cell precedes the key correctly.

## CUDA discrepancy and difficulty

**Likely TF32 truncation.** CPU emulation of the historical fused arithmetic produced **0.19846** maximum error with TF32 truncation versus 0.000034 with FP32. The adapter is algebraically correct (`b4404bc9:master_5_4.py:2857–2864`). Triton's `language/core.py:2257–2274` documents this precision behaviour. Actual GPU lowering remains unverified. Keeping the optional cell removed is appropriate.

**Length:** challenging but justified after 5.3. Sixteen exercises plus quiz total 325–400 minutes, versus 275–324 for 5.3. Keep the substantive work. Optionally advertise two study sessions and reconcile the printed 168M parameter count with the 130M checkpoint name (`:62,224`).

**Verification:** 140 focused tests passed, three quiz checks passed, preservation audit passed all 500 files. Inspected saved execution and ran targeted CPU experiments. No full fresh-kernel rerun, cold download or GPU execution. No files changed.