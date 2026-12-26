## Verdict — 8.8/10, up from 8.3

**Yes, the signature figure is a genuine WOAH.** I inspected all seven PNGs and verified that they match both notebooks.

![Learned action–goal diagonal, shuffled control and displaced-blob control](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/cost_landscape_overlay.png)

The [unmarked heatmap](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/media/cost_landscape.png) followed by the analytical overlay is the strongest teaching moment. The learned predictor recovers the inverse control relationship with a mean action gap of **0.03**, the shuffled twin misses by **0.94**, and moving the blob preserves the diagonal (**0.02**). Keep this sequence intact.

References use **M** = [master_14_3.py](infrastructure/chapters/chapter14_jepa_world_models/master_14_3.py), **T** = [exercise tests](chapter14_jepa_world_models/exercises/part3_action_conditioned_planning/tests.py), **O** = [oracle tests](tests/test_lesson_14_3_planning_oracles.py), **P** = generated lesson Markdown.

## Earlier findings

| Finding | Status and evidence |
|---|---|
| Spoiled payoff and weak signature | **Fixed.** M:51–68,1206–1338. |
| Selected filmstrip and unsuccessful play | **Not fixed.** M:1843–54,2409–25. Selection is disclosed. The default play reaches 0.07 at step 8 but finishes at 0.22, outside tolerance. |
| Blob explanation | **Fixed in substance.** M:1338,2076–78,2704–05. Explicitly distinguishes ranking preservation, additive costs and measured success. |
| Feedback versus search effort | **Partly fixed.** M:1768–70 correctly acknowledges the horizon confound and uncertainty. M:2881 still overclaims. |
| Numerically guessable quiz | **Fixed.** M:2648–54. Constant-letter baseline passes R7. |
| Uncertainty and calibration | **Partly fixed.** M:1787–89,1825–29,2824–26. Five Q4 search seeds, explicit training limitation. See calibration qualification below. |
| Excessive guidance and missing experiments | **Partly fixed.** M:662–63,2118–19. Ridge requires discovery, although the predictor exercise remains nearly line-by-line transcription. |
| Q3 reachability confusion | **Fixed.** M:2533–48. |
| Rank-deficient QR | **Fixed.** M:2246–48, T:434–41. |
| Dimensional comparison and overlap interpretation | **Fixed.** M:2276–83,2370–75,2716–17. |
| Custom problems and caching | **Partly fixed.** M:1506–07,1553–60. My four-to-five-problem probe now passes. Mutable defaults remain unsafe. |
| Singleton elites | **Fixed.** M:1177, T:295–97. |
| Q2 random baseline | **Fixed.** M:2781,2850. Independently reproduced 2/120. |
| Both previous mutation lists | **Fixed for the named cases.** T:62–66,95,160–65,199–204,239–44,298–318,358–90,407–15,458–64. O:77–96,243–362. |
| Incorrect mathematical prose | **Fixed.** M:2118,2276,2293,2319–28. Correct sample count and averaging order. |
| Import and Bonus spoilers | **Fixed.** M:2646,2903–07. Importing `solutions.py` produced no output. |

## Remaining problems, most serious first

**1. Q4 gives away its own answer.** M:2569,2623 and P:1993,2031 supply `C < B = A` as the formatting example. I ran it through the scorer. **3/3 points.** Replace it with unrelated labels.

Its diff also misleads students trying to reproduce it. Assigning the displayed bare constants changed zero pixels in my CPU probe. Changing `utils` through the actual context manager changed 60 and 464 pixels respectively (M:2563–66,2761–67). Show the actual scoped change and recompute the goal latent.

**2. Consequential wrong solutions still pass.** I ran these mutations independently through all 14 learner tests.

| Location | Accepted mutation |
|---|---|
| T:86–104 | Make the supposedly uncontrollable blob move with the action. |
| T:146–168 | Ignore either joint, or detach the action input. The latter preserved forward sensitivity but produced an exactly zero action Jacobian. |
| T:171–205 | Compute absolute mean error instead of mean absolute error. Opposing errors gave **0 instead of 0.6**. Starting every rollout at zero also passed. |
| T:322–391 | Ignore the supplied generator and always use seed 0. All **49 repository oracle tests** also passed this mutation. |
| T:397–422 | Always differentiate at a zero latent. A state-dependent toy returned zero instead of `diag(2,3)`. |

Prioritize independent action perturbations, mixed-sign errors, nonzero starting states, action-dependent Jacobians and distinct planner seeds.

**3. Remaining unsupported claims.** M:2670,2879 attributes the reduced-budget result to feedback without a matched reduced-budget control. M:2881 says only observations help despite M:1743's −0.07 [−0.17,+0.04]. Narrow both.

M:2475 also overstates prospective calibration. Commit `6b6ca52e8` replaced Q4 after the red-blob seeds straddled the revised edge, retaining problem seed 3131. The ranking is stable on these problems, but its selection was informed by earlier results.

**4. Stale default goals.** M:1507. After reversing the default goals, my CPU toy planner returned identical paths. Passing a copied dictionary changed all 120 paths.

## Quiz verification

I replayed the scorer against the saved execution, M:2848–59.

| Question | Executed result | Correct key |
|---|---:|---|
| Q1 | 0.550 | c |
| Q2 | 0.233 | b |
| Q3 | 0.192 / 0.150 / 0.633 | A = B < C |
| Q4 | 0.733 / 0.658 / 0.317 | C < A = B |
| Q5 | 0.008 | a |

**R7 passes.** Exact credit only. Constant a, b and c tie at **3/9 = 33.3%**. Q4 holds across all five seeds at ε=0.2. Q3 and Q5 remain strongly scaffolded (P:1235–36,1374–76,1762,1830), without directly revealing their keys.

## Recommendation

**Merge after named small fixes.** Require the Q4 spoiler and reproduction fixes, consequential mutation coverage, narrower claims and default-goal correction.

Optional improvements include turning the play failure into a question about stopping early, showing per-pose tracking distributions, and updating Setup's runtime estimate.

**Verification performed:** 91 focused CPU tests passed with read-only plotting and temporary-directory substitutes. Preservation passed all 500 files. Compiled both notebooks and checked 14 stubs, test calls and collapsed solutions. Reviewed the saved **19m31s** execution, including 392 seconds for the quiz and 4.3 GiB peak. No fresh-kernel training, GPU work or file changes.