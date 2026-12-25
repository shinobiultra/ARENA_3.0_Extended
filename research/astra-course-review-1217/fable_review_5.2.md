# 5.2 Mixture of Experts from Scratch: review (Fable 5.2)

M = `infrastructure/chapters/chapter5_modern_architectures/master_5_2.py`. Granite was only read.

## 1. Score: 6/10

Part 4 and the quiz are near the bar (about 8): real interventions, both roads ablated, and every number I re-ran reproduces exactly. Parts 1 to 3 are below it (about 4), and they are 4¼ of the 5½ nominal hours: one-line tasks over bare stubs that need the solution open, and a third of that plumbing is never used again.

## 2. Main figure

`routing_vs_ablation` is eight heatmaps and two dot panels, not a ten-second read. Its bottom row is true by construction and its top row is announced before the prediction (findings 5, 6).

A stronger figure is in the lesson's own data: Q2's key run, never drawn. Train the planted model with no drops, then switch `capacity_factor` to 1.0 at step 180. Intact accuracy and routing stay at 1.00. Accuracy with every expert removed goes from 0.28 to 0.66 in 10 steps and 0.95 by step 360; the no-switch control ends at 0.31 (5 seeds). Rendered as `proposed_signature_capacity_switch.png`. Q2 would then need a new question.

## 3. Findings (verified by running unless marked)

1. **Exercises 4, 6, 7 and 8 can't be done from the page** (M:769, 1038, 1249, 1359). Tests and later code need attribute names the text never gives: a correct `ExpertMLPs` under another name fails with AttributeError. `router_bias_init` is never mentioned; without it Exercise 8 fails on a message-less assert. Correct cache checks with other wording are rejected, because the tests match error text. Original 1.1 gives `__init__`.
2. **The headline depends on an unstated choice.** With learned positions instead of the frozen sinusoidal table (Exercise 8 names neither; every test passes), planted/open pays 0.45 to 1.49 nats and keeps 0.46 to 0.88 without experts, against the page's 0.07 to 0.37 and 0.88 to 0.99 (M:2843-2845). The direction survives; the blank red map doesn't.
3. **The opener is one seed.** 89/91/84% (M:77, 2388) is seed 7. Seven other seeds, the lesson's 19 and 31 included, give 36 to 85%, mostly 40 to 70%.
4. **"0.84 to 0.87 even with no drops"** (M:2849, 3824) is three seeds. Four more give 0.60 to 0.98.
5. **By construction, presented as results.** The closed-road row (M:2721-2724, 2924) is a positive control; only the Bonus says so (M:3811). The planted "9 of 9" (M:2725, 2923) follows from Exercise 12.
6. **Spoilers.** `plot_accuracy_hides_routing` sits in the cell under its own prediction (M:2334, 2363). The signature prediction (M:2664) follows M:2405-2409, which gives the answer. Six predictions in Parts 1 to 3 (M:453 to 1699) have no reveal and follow dropdowns that answer them (read).
7. **Maintainer text** at M:1268; Summaries 1 and 2 restate the objectives (M:743, 1224) (read).

**Causal claims hold.** Drops move the work to attention on 7 seeds, with a trainable planted router, without the aux loss and at lr 1e-3. One control is missing and I ran it: keep the 12% drops but leave dropped tokens out of the loss, and the experts are needed again (2.3 to 3.5 nats, 6 of 6 seeds). That confirms the mechanism stated at M:2746.

**Tests are strong.** Two wrong variants pass everything a learner's class meets: `SparseMoE` ignoring `token_mask` for capacity, and router losses over all positions. Both only shift numbers.

## 4. Quiz

Q1 is exact (1.5). Q2 and Q5 hold on 15 seeds (key, check 1, five of mine): 0.936 to 1.000 and 0.738 to 0.767. Q5 is derivable from the printed 32% drops, Q2 in direction. Q3's code-prose pair isn't derivable, as its Reveal admits; Q4 sits 0.03 above its edge (both read). Best constant letter: 4 of 13, 31%.

## 5. Length and pace

Cut the KV cache, greedy generation and cache validation (never used), `force_expert`, Exercise 11, paired effects and compute accounting; move the probe (a null result) to the Bonus: about 90 minutes. Let the learner write the no-expert control and the attention-write ablation instead.

## 6. Recommendation: merge after fixes

Required: findings 1 to 5 and 7, with the position table supplied or tested. Optional: the new figure and the loss-mask control, the cuts, and finding 6's renames.
