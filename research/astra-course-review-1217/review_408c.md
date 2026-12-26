# 5.2 Mixture of Experts — final re-review

## 1. Verdict — 8.8/10

**Genuine WOAH.** The new capacity-switch experiment is the right signature figure. I rendered both versions in memory from the actual five-seed CPU runs.

| Training step | 180 | 190 | 210 | 360 |
|---|---:|---:|---:|---:|
| Accuracy without experts, switched | 28% | 66% | 83% | 95% |
| Unchanged capacity | 28% | 26% | 28% | 31% |
| Dropped tokens excluded from loss | 28% | 27% | 28% | 30% |

The red line shooting upwards while intact accuracy and routing barely move is immediately legible. The green line collapsing onto the control makes the explanation memorable. Having learners implement both experiments is excellent.

I inspected both available PNGs. They still represent the previous revision, as expected during regeneration.

## 2. Earlier findings

`M` = `master_5_2.py`, `T` = lesson `tests.py`, `O` = `test_lesson_5_2_moe_oracles.py`, `P` = generated Markdown page.

| Finding | Status | Evidence |
|---|---|---|
| B1 learner implementations | Fixed | M:2155–2173, 2757–2765 |
| B2 LayerNorm and capacity | Fixed | M:2301–2305, 3013–3039 |
| B3 prefix null | Fixed | Recomputed 36.3613%. M:2261–2262 |
| B4 Granite sign | Fixed | M:3486 |
| B5 quiz | Fixed | M:3715–3722, 3935–3950 |
| Granite padding and selection overlap | Fixed | 2,016 unique snippets. M:3223–3228, utils.py:692–708 |
| Routing rank and imperfect planted router | Partly fixed | M:2282, 2599–2606. Remaining overclaim below. |
| Q3 cross-layer inference | Fixed | Direct measurement, single-word question. M:3617, 3903–3906 |
| Q4 identity, random experts and tenfold claim | Fixed | M:3780–3785 |
| All previously reported accepted mutations | Fixed | O:159–237, 288–362, 395–417 |
| Exercise 1, accuracy and Exercise 5 spoilers | Fixed | M:295–304, 910–916, 2208 |
| Exercise 5 and ridge intuition | Fixed | M:935–947, 1669–1673 |
| Opening payoff and seed selection | Fixed | M:77–78, 2258–2259 |
| Unused attention road | Fixed | Both ablations measured. M:3084–3095 |
| Training drops and own-expert averaging | Fixed | M:2047–2049, 2113–2114 |
| Broken short Q2 extension | Fixed | M:2669, O:390–392 |
| Granite figures and chunk count | Fixed in source | M:3350, 3476, 4068 |
| Missing constructors, bias, cache wording | Fixed | M:841–852, 1112–1129, 1317–1326, 1410–1424, 4060 |
| Frozen positions | Fixed | M:1388–1390, T:527–531 |
| Learned-router seed spread | Fixed | M:3060–3063, 3091 |
| Closed-road positive control | Fixed | M:2599–2602 |
| Prediction reveals, summaries, maintainer text | Fixed | M:421–427, 781–784, 1256–1259, 1641–1647 |
| Signature redesign, loss-mask control, Bonus move | Fixed | M:2618–2957, 4027–4593 |

## 3. Remaining problems, most serious first

### 1. The signature experiment can be completely wrong and pass

**Executed mutations.**

| Accepted implementation | Consequence | Test |
|---|---|---|
| Always train stage two at unlimited capacity | Switch and control become identical | T:1146–1164 |
| Ignore `loss_fn` in `run_capacity_switch` | Green experiment silently repeats red | T:1146–1164 |
| Choose Granite's lowest-scoring surviving experts, with correct softmax | Wrong expert sets on 24/24 tokens | T:1075–1115 |
| Ignore capacity override in `ClosedRoadBlock` | Retains 2 assignments instead of 10 | T:961–985, 1010–1030 |
| Use the largest row's quota throughout a batch | Short row keeps two tokens instead of one | T:115–136 |

Compare the finite and masked branches against independent short runs. Check Granite's surviving indices directly against masked-logit `topk`. Add unequal-length masks and an explicit closed-road capacity override.

### 2. Two explanations still overreach

**M:2599–2604.** Planted 9/9 rank agreement is called inevitable. Exercise 11 establishes where damage *can* occur. Its magnitude also depends on damage per routed token. The executed seed-7 closed router sends 8.4% of copy tokens elsewhere. Rank agreement remains an empirical observation.

**M:2901, 2952.** I instrumented the switch. Seed 59 dropped **10,842 versus 10,684** tokens, with 986 differing admission decisions. Both rates are approximately 12%. Say that explicitly. The large causal result survives.

### 3. Three learner-facing corrections

- **M:1495–1508, T:672–684.** Exercise 9 describes mixed matrices but immediately tests a 1D constant-operation schedule. A mixed-only implementation successfully built the training streams and failed this test. Specify both shapes and token offsets.
- **M:947, 1259.** Z-loss penalizes the log-partition. I obtained zero with logits `[0,-100,-100]`. It does not bound individual logit magnitudes.
- **P:2398–2403.** Exercise 15 has a duplicate Solution dropdown containing literal `SOLUTION`, also present in the exercises notebook. Remove M:2961–2966.

## 4. Quiz

| Question | Result | Key |
|---|---:|---|
| Q1 | 1.500 | c |
| Q2 | 0.213 | a |
| Q3 | Arithmetic 0.337, prose 0.065, code 0.015 | ARITHMETIC |
| Q4 | 0.136 | b |
| Q5 | 0.744 | d |

**R7 passes.** Exact credit only. Constant **b or d earns 4/13 = 30.8%**. Answers precede the key. No earlier explicit answer disclosure found. Q5 is reasonably derivable from the capacity sweep.

## 5. Recommendation — merge after named small fixes

**Required:** strengthen the five mutation checks, qualify the two experimental claims, repair Exercise 9's specification, correct z-loss wording and remove the duplicate dropdown.

**Optional:** introduce load entropy at M:2113 and correct its stale Part 2 reference at M:3299. The Bonus move works. The first three parts still total 205 exercise minutes before the first trained-model result.

**Verification:** 114 focused checks passed with read-only accommodations. Reproduced the signature, masked control and all 15 toy quiz seeds. Verified Granite results against executed notebook `6e7242536:3673–3675` and checked that its relevant measurement functions remain identical. Preservation audit passed, 500 files. No fresh-kernel build, full Granite rerun, GPU training or file changes.