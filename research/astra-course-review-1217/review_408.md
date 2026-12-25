## 1. Verdict — 7/10

A substantial improvement from 5/10, with a genuinely memorable experiment, but the central interpretation overreaches and Granite has two measurement bugs.

## 2. Signature figure — genuine WOAH?

**Yes.** [Routing vs ablation](chapter5_modern_architectures/exercises/part2_mixture_of_experts/media/routing_vs_ablation.png) is the strongest part of the lesson. The shared colour scale, paired heatmaps, seed dots and no-expert control work beautifully. The learner builds the machinery that produces the surprise.

**However, the experiment partly refutes its own conclusion.** I reproduced all 12 runs and checked whether the busiest expert for each operation was also the most damaging to remove.

| Router | Open | Closed |
|---|---:|---:|
| Learned | 9/9 | 6/9 |
| Planted | 9/9 | 9/9 |

This is a descriptive rank check. Routing predicts *which* expert matters remarkably well even with the road open. Closing the road dramatically increases *how much* experts matter.

Even better, Q2 finds **3.95 nats** of damage with the road open and unlimited capacity. That's the deeper aha. Make the distinction between available shortcuts and learned reliance the lesson's central discovery.

`master_5_2.py:2581–2594,2659–2670,3290–3299,3579`

## 3. Earlier findings

| Finding | Verdict | Evidence |
|---|---|---|
| B1 — reference solutions | **Fixed** | Learner model, training, sequence builder and ablation functions drive the experiment. `master_5_2.py:2232–2250,2554–2594` |
| B2 — LayerNorm and capacity | **Fixed for the headline comparison** | Closed block removes the direct attention write. Accuracy and ablation share capacity. `master_5_2.py:2002–2012,2415–2423,2581–2586` |
| B3 — prefix null | **Numerically fixed** | Recomputed **36.3613%**. Calling the probe result evidence of no usable information remains too strong. `utils.py:35–52`, `master_5_2.py:2339–2340` |
| B4 — Granite sign | **Fixed against saved outputs** | Code −0.0124, arithmetic +0.0105. `master_5_2.py:3032`, solutions notebook `:3009` |
| B5 — quiz | **Scoring fixed, evaluation partial** | Five questions, exact credit, best constant letter **4/13 (30.8%)**, best common numerical guess **5/13**. All three saved keys agree. `master_5_2.py:3258–3265,3363,3460–3476`, `quiz.py:66–70` |

## 4. Remaining problems

### Merge blockers

- **Granite padding contaminates measurements.** The pinned tokenizer left-pads. Routing ignores attention masks. Loss scores pad-to-first-real-token transitions, including 44/1,730 prose targets at seed 0. Pass masks throughout and require both adjacent positions to be real. Rerun Granite and Q3–4. `master_5_2.py:2844,2873–2875,3393–3399`, `utils.py:687–693`.
- **Selection/evaluation overlap.** Part 5 selects and evaluates on identical texts. Quiz selection overlaps exactly **3, 14 and 6 of 144** evaluation prose examples across the key and two checks. Generate explicitly disjoint sets. `master_5_2.py:2795,2891,2997–3007,3406–3418`, `utils.py:636–667`.
- **Unsupported conclusions.** The planted router is imperfect (8.4% of closed-road copy requests reach E2). Q3 infers layer-20 behaviour from layer-12 concentration. Q4 claims expert identity doesn't matter despite one random draw costing approximately zero versus 0.15 nats for selected experts. `master_5_2.py:2606,2741,3309–3311,3324`, solutions notebook `:2484,3483–3484`.

### Learner tests accepting wrong answers

Confirmed with in-memory incorrect implementations.

| Accepted mistake | `tests.py` |
|---|---:|
| Renormalizing surviving gates after partial overflow, producing 10 instead of 2 | 146–177 |
| Ignoring hard assignments in aux loss and squaring the mean log-partition in z-loss | 197–237 |
| Returning the original model unchanged for permutation | 329–344 |
| Hiding only the first operation, leaking later probe labels | 686–708 |
| Replacing Granite gates with uniform weights | 896–921 |

### Learning quality

- Exercise 1 gives away its prediction. Exercise 5 asks for three unfamiliar computations without a worked example. The ridge probe similarly needs intuition. `master_5_2.py:277–285,333,864–898,1677–1693`.
- The opening promises the 89%-routed copy expert's ablation result, then never prints it. I reproduced **+0.0736 nats**. Show it. `master_5_2.py:77,2260–2263,2309–2317`.

## 5. Merge recommendation — **Needs rework**

Keep the signature experiment. Correct the scientific framing, repair Granite, strengthen the learner tests and improve the early exercises.

**Verification:** 41 lesson tests and 41 focused quiz checks passed with read-only accommodations. All 12 signature runs reproduced. Preservation audit passed for 500 files. Inspected saved notebook outputs and figures. No fresh-kernel or full Granite rerun. No files changed.
