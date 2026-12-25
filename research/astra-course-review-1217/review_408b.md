# 5.2 Mixture of Experts — re-review

## 1. Verdict — 8.5/10

**Genuine WOAH.** The [routing versus ablation figure](chapter5_modern_architectures/exercises/part2_mixture_of_experts/media/routing_vs_ablation.png) remains excellent. The new [capacity sweep](chapter5_modern_architectures/exercises/part2_mixture_of_experts/media/learned_shortcut.png) makes the lesson substantially better.

Nearly identical routing, identical architecture, yet removing the expert costs **0.07–0.37 versus 2.12–2.86 nats**, depending on training capacity. That's a discovery worth building the lesson around. The replacement Q2 adds another genuine surprise.

I reproduced both experiments on CPU. One important interpretation still goes beyond the evidence.

## 2. Earlier findings

`M` denotes `master_5_2.py`, and `NB` denotes the executed solutions notebook.

| Finding | Verdict | Evidence |
|---|---|---|
| B1 — learner implementations | **Fixed** | Learner functions drive training and measurement. `M:2265–2284,2594–2615` |
| B2 — LayerNorm and capacity | **Fixed** | Correct residual rewiring and matched ablations. `M:2454–2462,2623–2629` |
| B3 — prefix null | **Fixed** | Recomputed 36.3613%. Interpretation now scoped to this probe. `utils.py:35–52`, `M:2377–2378` |
| B4 — Granite sign | **Fixed** | Updated code −0.0111, arithmetic +0.0120. `M:3192`, `NB:3192` |
| B5 — quiz | **Fixed** | All three measured keys agree. R7 passes. `M:3422–3429,3648–3663` |
| Granite padding | **Fixed** | Masks throughout, adjacent-real-token scoring. `M:3003,3033,3583–3587`, `utils.py:741–748` |
| Selection overlap | **Fixed** | Verified 2,016 distinct complete snippets across 14 sets. `M:2944–2950`, `utils.py:707–721` |
| Routing predicts which expert matters | **Fixed** | Reproduced 9/9 open for both routers, 6/9 learned closed, 9/9 planted closed. `M:2711–2716` |
| Imperfect planted router | **Fixed** | Explicitly reports the 8% spillover. `M:2707` |
| Q3 cross-layer inference | **Fixed** | Measures layer-20 routing directly. `M:3474–3477,3616–3619` |
| Q4 expert identity | **Partly fixed** | Five random draws improve the interpretation considerably. Remaining exaggerations below. `M:3491–3495` |
| Five previously accepted mutations | **Fixed** | All rejected by new regression tests. `tests/test_lesson_5_2_moe_oracles.py:160–239` |
| Exercise 1 spoiler | **Partly fixed** | Good new cold open. Objective still hints at the answer. `M:112,280–299` |
| Exercise 5 and ridge intuition | **Partly fixed** | Worked examples are much better. Ridge explanation omits the weight penalty. `M:870–890,1707–1710` |
| Opening payoff | **Fixed** | Reproduced +0.0736 nats. `M:2345–2347,2375` |

## 3. Remaining problems, most serious first

### 1. The supposedly unused attention road is doing substantial work

`M:2730,2810–2818,3459,3738`

I ran the missing intervention. After training the planted open-road models at unlimited capacity, I switched their existing weights to `ClosedRoadBlock`, preserving attention's input to the experts.

| Seed | Intact accuracy | Remove experts | Remove direct attention write |
|---|---:|---:|---:|
| 7 | 100% | 37.0% | 70.6% |
| 19 | 100% | 35.5% | 67.3% |
| 31 | 100% | 56.2% | 35.6% |

**Both pathways matter.** The sweep establishes that capacity changes reliance on experts. Calling the alternative road unused is contradicted by this intervention.

This is an opportunity for an even better figure. Show both ablations across training capacities.

### 2. Training drops are actually final-test drops

`M:2626–2636,2767,2788,2813`, `utils.py:629–639`

I instrumented all 180 training batches. At capacity 1.5, the learned router drops **12.28% during training**, versus the reported 7.7%. The planted comparison survives, with 2.90% actually dropped versus 3.0% reported.

Collect actual training counts. Also clarify that the own-expert metric includes already-dropped tokens and weights operations equally.

### 3. Wrong learner implementations still pass

All confirmed through in-memory mutations.

| Accepted implementation | `tests.py` |
|---|---:|
| Use the closed-road implementation for the ordinary open block | 455–467 |
| Apply expert 0's MLP to every buffer | 192–205 |
| Ignore token masks in both router losses | 208–257 |
| Repeat the first operation throughout mixed sequences | 560–572 |
| Grade copy operations exclusively | 575–591 |
| Predict using raw feature argmax, ignoring fitted weights | 693–705 |
| Remove only the first requested Granite expert | 952–987 |

The first is particularly serious. **All 34 default lesson oracles passed** while the two experimental architectures became identical. The last silently invalidates Q3.

### 4. Smaller correctness and teaching issues

- Q4's “more than ten times” fails for arithmetic, 0.1177/0.0120 ≈ 9.81. Random experts aren't necessarily unpopular. `M:3491–3495`
- Q2's suggested 20-step experiment raises a shape error. Slice the training batches too. `M:2151,3541–3545,3716`
- Both Granite plots are missing from the generated page and exercises notebook. `M:3065,3183`
- The accuracy prediction is spoiled by the objectives and heading. Exercise 5's expected output precedes its prediction. `M:135,2219,2321,892–923`
- Exercise 8 says six chunked assignments while its test requires twelve. `M:1353`, `tests.py:521–522`

## 4. Quiz

| Question | Executed result | Key |
|---|---|---|
| Q1 | 1.500 | c |
| Q2 | 0.953 | e |
| Q3 | 0.015 < 0.065 < 0.337 | CODE < PROSE < ARITHMETIC |
| Q4 | 0.136 | b |
| Q5 | 0.748 | d |

`NB:3664–3697`

**R7 passes.** Exact credit only. Constant **b or d earns 4/13 = 30.8%**. No earlier explicit quiz-answer disclosure found. The replacement Q2 is excellent, especially the unchanged-capacity control scoring 0.310.

## 5. Recommendation — merge after named small fixes

**Required:** correct the attention interpretation and drop measurement, strengthen the mutation tests, repair the broken Q2 extension, restore Granite figures and correct the factual discrepancies.

**Optional:** add the reciprocal attention ablation to the sweep, remove prediction spoilers and plot the quiz's random controls alongside the measured results.

**Verification:** 91 focused tests passed with read-only accommodations. Reproduced all 12 signature conditions, 24 sweep conditions, all toy quiz seeds and Q2 companions. Verified masked routing against 108 unpadded tokens on the cached Granite checkpoint. Preservation audit passed, 500 files. Inspected all four PNGs and both notebook-only plots. No full Granite rerun, fresh-kernel execution, GPU training or file changes.