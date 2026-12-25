## 1. Verdict — 6.5/10

The learner builds a real image-conditioned planner, but the lesson gives away its payoff, never visualizes what the predictor learned about actions, and overstates several experimental conclusions.

## 2. Signature figure — no genuine “WOAH” yet

I inspected all five PNGs and verified that they match the executed notebook.

- [Plan to a picture](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/plan_to_a_picture.png) is a conventional benchmark plot. The 71% versus 1% result is already in the introduction.
- [Filmstrip](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/filmstrip.png) is more compelling, but the arm barely changes visually. The example is explicitly selected for learned success and shuffled failure from the evaluation set (`master_14_3.py:1597–1608`).
- The [learner's own goal](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/try_it_yourself.png) is visually clearer, but finishes at 0.16 radians, narrowly failing the lesson's success criterion.

**My single recommendation — make the learner discover an action–goal diagonal.**

Sweep shoulder goal displacement from −0.3 to +0.3 radians horizontally and candidate action from −1 to +1 vertically. Have learners compute a heatmap of predicted latent goal cost using their own `imagine` and `goal_cost`. Show learned, shuffled and displaced-blob conditions on a common color scale. Overlay the analytically correct action after the prediction.

A diagonal valley would reveal that the model learned the arm's inverse control relationship from random movement. Its distortion would itself be instructive. The measured true-action versus wrong-action L1 (0.163 versus 0.203) gives reason to expect structure.

**Estimated additional cost:** 10–30 seconds for 33×33 sweeps averaged over 16 predetermined poses, batched, with existing models. No retraining. The saved execution took 13m18s and peaked at 2.3 GiB. The proposed diagonal remains unverified.

## 3. Top learning-quality problems

All `M` references below refer to [master_14_3.py](infrastructure/chapters/chapter14_jepa_world_models/master_14_3.py).

| Priority | Finding |
|---|---|
| 1 | **The blob explanation exceeds the evidence.** The paired success difference is −0.03 [−0.13, +0.08]. This establishes neither invariant candidate rankings nor the claim that *most* goal distance comes from uncontrollable factors. Score identical candidates against swapped goal blobs and measure rank changes. `M:1534–1537,1670–1674,1733,2543` |
| 2 | **Feedback is confounded with search effort.** MPC uses ten searches and 34 imagined transitions per candidate per round against open loop's one search and ten transitions. Add a controller that replans identically from predicted states without real observations. `M:1250–1255,1423–1426,1652` |
| 3 | **The quiz is numerically guessable.** Exact scoring passes and the best constant letter earns 3/11 (27.3%). But guessing **30%** on Q1, Q2 and Q4 earns 8/11 interval points. Q5 supplies the near-null answer scale. Add the obvious increasing Q3 ranking and this strategy scores **14/14**, verified against the scorer. `M:2141,2165,2185,2209,2229–2233,2287–2294` |
| 4 | **Uncertainty is misrepresented.** Problem-level binomial SE becomes claimed run-to-run variation. Only one training/search seed is demonstrated. The quiz reuses the same problems, and its edges were adjusted after observing results. Validate frozen edges on independent seeds. `M:1337,1423,1495,1577,2117,2429–2469` |
| 5 | **Too much implementation guidance, too little discovery.** The introduction answers the shuffled-versus-random prediction. Ridge regression jumps directly to its dual formula. The promised rollout-loss ablation, faster blob and additional predictor never appear. `M:55–56,134–135,801–805,1446,1771–1772` |

## 4. Correctness bugs

| Location | Verified problem |
|---|---|
| `M:2341–2342` | Q3 confuses physical reachability with planner performance. Regenerating seed 99 gives **23/120, 107/120, 120/120** reachable goals at 1, 2, 4 steps. Actual planner successes are 15, 56, 81. |
| `M:1898–1899` | QR invents directions for rank-deficient Jacobians. Duplicated first-coordinate rows give overlap **1.0** against an orthogonal second-coordinate probe. Use rank-truncated SVD. |
| `M:1974,2015–2016,2372–2374` | Comparing radians with picture widths as “eight times less” is dimensionally meaningless. Scale-invariant overlap cannot establish weak action dependence. No uncertainty supports “not distinguishable from random.” |
| `M:1337–1340,1382–1386` | Supplying new `probs` silently retains the original goal latents. Passing a problems dictionary through `cached` produces an unhashable key. |
| `M:1173` | `n_elites=1` produces NaNs after two iterations because of sample standard deviation. Use `correction=0` or reject singleton elites. |
| `M:1462,2326–2328` | Q2 cites random success at gain 1.0 for gain 2.0. The matched result is 2/120 (0.017). |

**Exercise tests accept materially wrong solutions.** I verified these mutations in memory against [tests.py](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/tests.py).

- `:63–106` — ignoring the supplied rollout seed or reversing encoded frame order.
- `:132–153` — returning `loss.item()`, which subsequently breaks `backward()`.
- `:160–183` — reversing action order or scoring every problem against the first goal.
- `:199–237` — keeping CEM variance fixed or deleting blob drift.
- `:263–271` — missing rank-deficient overlap cases.

The regression suite also defines but never exercises its purported single-frame mutant (`tests/test_lesson_14_3_planning_oracles.py:77–89`).

## 5. Merge recommendation

**Needs rework before merge.** Prioritize the signature experiment, causal controls, quiz redesign and incorrect mathematical interpretations.

The actual training/test trajectory split and ridge-selection split are clean. All 14 student stubs compile and call tests. I found no required dependency on the optional play cell.

**Verification:** 69 focused tests passed using an in-memory plotting stub and read-only temporary-directory substitute. Preservation audit passed all 500 files. Reviewed saved GPU execution without rerunning training. GitHub issue #406 was inaccessible. No files changed.
