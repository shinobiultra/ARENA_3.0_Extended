# Astra 6.3 Ultra on 9.1, 2026-12-30, commit d28393d04

**8/10 — Merge after small fixes.** The new experiment delivers a genuine surprise about how much supervision hides in model selection, but its interpretation overreaches and the tests admit precisely the leakage students should learn to avoid.

### Science

The selection procedure is sound. It maximizes the absolute standardized validation gap, orients the winner using validation, and reports its signed test AUROC. Computing every test AUROC beforehand introduces no leakage in the reference implementation.

A perfect ranking scores 1. An independent, signal-free method averages 0.5 even after 120 validation choices. The earlier test-folded metric averages 0.552 under continuous random rankings with 40 examples per class. Random projections of structured activations can genuinely generalize above chance.

All four controls are implemented as described. The saved table matches the figure and notebook exactly.

| Control | One place | Validation-selected |
|---|---:|---:|
| Fresh random vector per place | .69 | .89 |
| One pooled label permutation | .94 | .96 |
| One stratified permutation | .79 | .81 |
| Fresh stratified permutation per place | .79 | .94 |
| Difference of means | .996 | .999 |

None of these headline results is guaranteed. Shared permutations correlate candidates, naive permutations retain accidental class imbalance, and stratification preserves within-class structure. The final row of controls makes the strongest teaching point.

**Missing baseline.** On the identical split, I obtained **.886 AUROC using character 3–5-gram TF-IDF and logistic regression**, and .771 from word count alone. Surface differences are a substantial alternative explanation for readable structure.

### Must fix

1. **TEXT — `master_9_1.py:1293–1301,2166–2169`.** The selected random direction does mean something predictive. The naive shuffle reaches .96 with a 95th percentile of 1.00. Beating its median on one split supports a descriptive advantage, without establishing how much training labels contribute. Especially remove the claim that the intervention gap bounds their contribution. Selection on a validation proxy needn't improve held-out generation monotonically. Say the matched intervention sweep remains untested.

2. **TEST — `tests.py:216–228`.** I passed all five checks with selectors maximizing `abs(gap) + abs(test_auroc - .5)`, choosing the layer with highest mean absolute gap before choosing its position, hardcoding width three, and flipping scores in place. The latter can corrupt the reused slice at `master_9_1.py:1253–1254`. Add a 3×2 near-tie with a distracting high test score, vary test scores while holding validation fixed, and assert unchanged inputs. Existing tests correctly reject direct test maximization, signed argmax and test-based sign selection.

3. **CODE — `master_9_1.py:1173,1190,1230`.** Zero validation gap incorrectly flips .20 to .80. Zero within-class variance with distinct class means also discards a perfectly separating candidate. Flip only negatives, preserve signed infinities and replace only undefined gaps with zero. Test both cases.

4. **CODE — `master_9_1.py:4198–4204,4379`; `tests/test_quiz_calibration.py:66`.** Pre-existing but serious. All keys match saved runs, yet constant `d` earns **8/16 (50%)**, explicitly exempted by the calibration test. Copying Q3’s example adds 4/6. Change Q4 edges to [.10,.30,.50,.70], update its answer to `c` and remove the exemption. Verified resulting maximum **5/16 (31.25%)**. Q3’s tie margin is just .01, less than one prompt.

### Optional

- **TEXT — `master_9_1.py:1213`.** Predict from the matched .69 baseline. The preceding .71 uses another position and sign convention.
- **TEST — `tests.py:186–213`.** A shuffle ignoring every seed passed. Require variation across seeds.
- **Learner — `master_9_1.py:443–494`.** Give `is_refusal` as supplied code. Its hint already contains the implementation. Keep the new exercise and `one_try_or_many.png`, which communicates the payoff in seconds.
- **TEXT — `master_9_1.py:211`.** Saved execution took 18m29s, including 94s for the new comparison. Qualify the six-minute estimate.

**Checked:** integration diff, R9, upstream 1.2 baseline exercise, all 19 learner exercises, saved outputs and all 14 figures. Ran short CPU mutation, synthetic-control, text-baseline and quiz checks. No edits, model rerun, fresh kernel or preservation audit.