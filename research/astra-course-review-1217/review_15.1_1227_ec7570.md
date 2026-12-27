# Astra 6.3 Ultra on 15.1, 2026-12-27, commit ec75709ab

**7.5/10 — Rework before merging.** The learner-built truncation experiment and token interventions deliver a genuine ARENA-style discovery, but a remarkably cheap shortcut, an inconsistent comparison and several tests accepting scientifically wrong implementations weaken the conclusions.

## Must fix, in priority order

1. **CODE — `master_15_1.py:295,685,2292`, `utils.py:30–102`.** I found a shortcut scoring **384/384 new pairs without a transformer forward pass**. Extract the adjective using the templates, classify its frozen GPT-Neo embedding by nearest training adjective using cosine similarity, and flip unless preceded by *now* or *truly*. Euclidean distance gets 336/384. The cosine rule gets **zero** on both unfamiliar-word splits. Add this exploratory baseline beside LoRA. It makes the lesson substantially more interesting. Twins exclude bag-of-words shortcuts only. Perfect classification scores 1, independent guesses ¼, random assignment of opposite labels ½.

2. **TEXT/TEST — `master_15_1.py:1462,1629–1640,2232–2275,2293`.** Change the headline to **“A few directions recover familiar-word performance. Transfer is harder.”** The 90% crossings against full fine-tuning are indeed 2, 4, 4. Held-aside recovery is 58.7%, 24.1%, 29.8%. But the truncated model retains frozen embeddings, norms and biases while the denominator includes their updates. Delete the attribution to weaker pairs. **CODE** if retaining it, score the 768-direction hybrid on that split too. The split also changes templates, adjectives, objects and neutral words.

3. **TEXT/TEST — `master_15_1.py:1217–1232,1246`.** The 100× run reverses 5.6% of rows. Call this **signed row scaling**. Two tested learning rates establish that 100× worked, not that it was necessary. **CODE** for a genuinely nonnegative-length control.

4. **TEST — `tests.py:93–172,238–294,340–417,440–483`.** I ran these wrong solutions and they passed:
   - Detached LoRA A, dense forward multiplication, omitted masks and positions. Check A gradients after B moves, intermediate shapes and padded training batches.
   - Absolute-valued DoRA magnitudes. Test a negative scale.
   - Unseeded controls, reseeding every matrix, retaining real reading directions. Test repeatability, distinct matrices and both singular bases.
   - Ignoring `old`, counting only the first intruder, returning a Boolean. Use rotated old bases with multiple intruders.
   - Default batching in both hook exercises passes, then crashes at 257 rows. Add that fixture.

5. **CODE — `master_15_1.py:436,506,567,919,1371,1534,2159,2240`, `utils.py:96,164`.** Separate RNG streams by purpose while preserving intentional matched starts and batches. Python split selection is separate and shuffled labels use 1000+s. CPU seed zero produces **exactly the same 200 random probe vectors as the spectrum matrix’s first 200 rows**. Initialization and random controls also restart device seeds. This establishes reuse, not label leakage. **TEXT/TEST** at `2816` — sampling with replacement visits 3,236/3,248/3,224 distinct rows, so seeds change more than order.

6. **TEXT/TEST — `master_15_1.py:1631,2207–2209,2555,2580,2590`.** The 640 result says “in a finer run”; the 108 search lacks an explicit side-run label. Neither is reproduced. Drop both and report that 512 fails and 768 succeeds. Accuracy cannot establish confidence, complementary recovery cannot establish duplicated mechanisms, and the last value projection still precedes attention mixing, output projection, MLP and final normalization.

## Optional

- `master_15_1.py:549,1512,1734` — defer “worked well” and the paper’s ordering until after predictions. Specify a device-matched generator. `truncation.png` is the standout figure. Add the transfer contrast to it.
- `master_15_1.py:1816–1829` — threshold dependence is convincing. Raising τ necessarily increases or preserves counts. The shuffled-label comparison supplies the real surprise.
- **Quiz** (`2524–2667`) — all keys correct. Nearest median-edge distances for Q1/2/4/5 are 3.0/24.0/8.7/8.9 percentage points. Best constant earns 3/11, passing. “More wins, doubles fail, otherwise frozen” earns 8/11 without much lesson knowledge. Strengthen Q5.

**Verification:** Read R9, original 1.2 and its ablation exercise, student notebook, master, page and saved run. Inspected all eight figures. All 16 expected outputs matched. Ran all 16 focused tests, mutations, baseline and RNG probes on CPU below 1.1 GiB RSS. No edits, GPU run, fresh kernel or preservation audit.