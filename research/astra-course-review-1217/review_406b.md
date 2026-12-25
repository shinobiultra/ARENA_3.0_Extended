## Verdict — 8.3/10, up from 6.5

**Yes, the signature figure is now a genuine WOAH.** I inspected all seven PNGs and verified that they match both notebooks.

![The learned action–goal diagonal, shuffled control and displaced-blob control](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/cost_landscape_overlay.png)

The [initial heatmap](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/cost_landscape.png) followed by the analytical overlay is excellent teaching. The learned predictor recovers the arm's inverse control relationship with a mean action gap of **0.03**, the shuffled twin misses by **0.94**, and moving the blob preserves the diagonal. The learner gets to discover this before seeing the analytical answer. Keep it.

References below use **M** = [master_14_3.py](infrastructure/chapters/chapter14_jepa_world_models/master_14_3.py), **T** = [exercise tests.py](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/tests.py), **O** = [oracle tests](tests/test_lesson_14_3_planning_oracles.py), **P** = generated lesson Markdown.

## Earlier findings

| Finding | Status and evidence |
|---|---|
| Spoiled payoff and weak signature | **Fixed.** M:51–68,1206–1338. The introduction preserves the surprise. |
| Selected filmstrip and unsuccessful play example | **Not fixed.** M:1841–52,2407–24. Selection is disclosed. The default example now finishes at 0.17 against a 0.15 tolerance. Both are secondary now. |
| Blob explanation | **Partly fixed.** M:2021–76. Identical candidates give correlations 0.96–0.97 and 81–83% elite retention. Strong evidence for ranking robustness, insufficient for an additive cost floor. |
| Feedback versus search effort | **Fixed experimentally.** M:1484–95,1740–42. Matched imagined replanning scores 0.37 against real feedback's 0.72. Interpretation still needs narrowing. |
| Numerically guessable quiz | **Fixed.** M:2498,2522,2570. Guessing 30% on all three success questions now earns only 3/11 interval points. |
| Uncertainty and calibration | **Partly fixed.** M:1697–1700,1785–1827,2768. Three search seeds, fresh quiz problems and pre-existing edges confirmed. Training variation remains explicitly unmeasured. |
| Excessive guidance and missing experiments | **Partly fixed.** M:55–56,803–06,2114–17,2906. Ridge derivation is now a discovery exercise. Unfulfilled promises were removed. |
| Q3 reachability confusion | **Fixed.** M:2531–46. Replaced with a better feedback comparison. |
| Rank-deficient QR | **Fixed.** M:2244–46, T:353–60. Rank-truncated SVD. |
| Dimensional comparison and overlap interpretation | **Partly fixed.** M:2321–29,2366–73,2714. Standardized responses and overlap uncertainties are better. Q5 still infers dependence magnitude from direction. |
| Custom problems and caching | **Partly fixed.** M:1506–07,1553–58. Goal selection works. Reusing the cache name silently returned four paths for five new problems in my CPU probe. |
| Singleton elites | **Fixed.** M:1177, T:277–79. Population standard deviation. |
| Q2 random baseline | **Fixed.** M:2778–80,2838. Independently reproduced 2/120 at gain 2. |
| Previously accepted mutants | **Fixed for all named cases.** T:96–132,181–86,201–26,260–79,300–16,353–60. The single-frame mutant now actually runs at O:88. |

## New problems, most serious first

**1. Materially wrong solutions still pass.** I ran each mutation independently through all 14 student exercise tests. Every example below passed all 14.

| Location | Accepted mutation |
|---|---|
| T:52–65 | Always point the forearm horizontally. Both numerical examples have zero total forearm angle. |
| T:81–98 | Give both joints the identical random action throughout training. |
| T:140–156 | Ignore all input cells in the residual branch, or discard the last cell instead of the action token. |
| T:181–186 | Detach the entire rollout loss. Identical forward loss, gradient **−1 instead of −3** on my toy example. |
| T:244–279 | Score against only the first goal, return only the first problem's plan, ignore the generator, or replace elite variance with geometric decay. |
| T:283–319 | Execute zeros throughout open loop, always plan one step ahead, or execute the last MPC action. |
| T:325–340,364–377 | Always differentiate at zero, or omit the factor \(n\) from ridge regularization. |

Add heterogeneous goals, nontrivial geometry, exact gradient checks and recorded action sequences. The open-loop test currently rewards failure without checking execution.

**2. Several causal explanations exceed the measurements.**

- M:1767–68,2694. Fresh observations help under matched replanning. The open-loop comparison additionally changes horizon, and −0.07 [−0.17,+0.04] cannot establish that extra searching earns nothing.
- M:1337–38,2076,2703. Column centering cannot establish an additive blob cost. Q4 measures red-blob success without measuring red-blob rankings.
- M:2371,2681,2714. Probe leakage, repeated gain-2 overshooting and tiny shuffled-model action dependence are plausible hypotheses. The reported measurements do not identify those mechanisms.
- M:1824,2474,2545. Problem-bootstrap intervals cannot resolve search-seed uncertainty. The claimed 0.20 cross-problem variation lacks supporting results.

**3. Mathematical prose.** M:2116,2291 uses 3,000 probe samples despite saying 1,500. M:2274,2317–26 averages per-frame overlaps and responses, although the text says it averages Jacobians.

## Quiz

I ran the scorer against the saved execution, M:2836–44.

| Question | Executed result | Correct key |
|---|---:|---|
| Q1 | 0.550 | c |
| Q2 | 0.233 | b |
| Q3 | 0.192 / 0.150 / 0.633 | A = B < C |
| Q4 | 0.658 | d |
| Q5 | 0.008 | a |

**R7 passes.** Exact credit only. Constant a, b and d tie at **3/11 = 27.3%**.

No earlier page text directly reveals a complete new answer. Q3 is heavily scaffolded by P:1233–35,1374,1463. Q5's random scale appears at P:1760,1837. The Bonus explicitly spoils Q4 at P:2269. Importing `solutions.py:747–775` also printed the entire key during my probe.

**Move Q4's edge.** I recommend 0.58 for Q4 alone, then validate against fresh red-blob search seeds. Five fewer successes change today's key. The observed ±0.042 concerns the grey baseline, so actual red-condition stability remains unknown.

## Recommendation

**Merge after named small fixes.** Require the consequential mutation checks, narrower experimental claims, Q4 recalibration and spoiler removal. Correct the probe prose and cache behavior. Keep the signature experiment intact.

Optional improvements include a successful default play example and per-pose tracking distributions alongside the averaged diagonal.

**Verification performed:** 77 focused CPU tests passed using read-only plotting and temporary-directory substitutes. Preservation passed all 500 files. Compiled notebook cells and checked all 14 stubs, test calls and collapsed solutions. Reviewed the saved 17m45s execution and 4.3 GiB peak. No fresh-kernel training, GPU work or file changes.