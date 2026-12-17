# Verification of Astra reviews g3 (8.1–8.8, 10.1–10.3) and g4 (9.1–9.7, 11.1–11.6)

Snapshot `astra-b28` @ 2faf8358, read-only. Chapter 8 masters are under `infrastructure/chapters/chapter8_automated_circuits/`; the other chapters follow the same pattern. Exercises and executed notebooks are under `<chapter>/exercises/`. Replay scripts are in `/tmp/claude-1000/s/957641413052/scratchpad/astra/verify/{w,w8a,w8b,wq}/`. All replays ran on CPU only. Fix classes: T = text only, C = code change (fresh-kernel re-run), D = design decision.

## Summary

**Learner blockers (confirmed).**
- **11.5-B2.** The setup says it downloads GPT-2, but every GPT-2 load uses `local_files_only=True` with a pinned revision. A fresh machine or Colab raises an `OSError` at M:1777.
- **11.5-B1.** The Exercise 9 spec and test never require the `count` and `target_full_vocabulary_nll` keys. `summarize_native_outputs` (M:2294) indexes both, so a learner's solution that passes the test raises a KeyError.
- **8.5-4 (conditional).** A learner who follows the task list and test omits the `refined+` entry, and the ladder plot at M:1549 then raises a KeyError.
- **11.2-B (ALREADY FIXED).** The commented-out Bonus stubs caused a NameError.
- **Minor.** 11.4-B3: the standalone `.py` path never creates the output directory. The notebook path is unaffected.

**Counts.** The lesson tables hold 155 review claims:

| Verdict | Count |
|---|---:|
| CONFIRMED | 124 |
| CONFIRMED (partly) | 29 |
| REFUTED | 0 |
| UNCLEAR | 1 (10.3-4b) |
| ALREADY FIXED | 1 (11.2-B) |

The tables also hold 17 signature-number fact checks (all confirmed) and one new finding, 9.4-X (UNCLEAR). The cross-lesson table adds 6 more claims: 5 CONFIRMED, plus the scorer substring bug, which is ALREADY FIXED.

**Two claims are overstated but substantively right.** I recorded both as "partly":
- **8.4-2c.** "Structurally incapable": the replayed draws are 0/20 and 0/20, but other seeds do connect.
- **11.4-3.** The page does already cite the cross-covariance, but it still rests its verdict on log loss.

**Quiz baselines.** I recomputed every lesson's constant-letter baseline by executing the master `Quiz(...)` keys through the repo scorer. All 24 lessons match the reviews exactly, and 8.3's also matches its saved notebook output (`'c'` 6/7). The answer `d` everywhere earns 87/171 across g4. Every lesson is at or above 50%; 10.3 sits at exactly 3/6.

**Leakage.** The greater-than prompt "The famine lasted from the year 1579 to the year 15" appears in both seed 0 and seed 1. That is 1/128 held-out rows in 8.2 and 1/64 in 8.4 and 8.8. The seed-0 set of 128 also contains one internal duplicate.

**Other notable confirmed defects:**
- **Wrong numbers or reversed claims in prose:** 8.1-1, 8.1-4c, 8.3-3, 8.3-4c, 8.4-1, 9.1-B3, 10.2-2, 11.4-B2.
- **Shortcut baselines:** 9.2-1 (66.9%) and 9.3-1 (53.8%).
- **Selection and evaluation overlap:** 9.4-4 (42/60), 9.7-2, 11.4-4 and 11.6-4.
- **Registration bypass:** 10.1-2.
- **H2b "ruled out" verdict:** 10.1-1.

## Cross-lesson claims

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| X-1 | g3 constant-letter baselines (8.1 11/16 … 10.3 3/6) | CONFIRMED | `wq/baseline.py` executes each master `Quiz(...)` with `infrastructure/extension/learner/quiz.py`; all 11 match. 8.3 also matches its saved NB ('c' 6/7) | D |
| X-2 | g4 baselines (9.1 9.5/16 … 11.6 6.5/12); 'd' everywhere = 87/171 over 51 items | CONFIRMED | Same script: all 13 match; 'd' sums to 87 of 171, across 51 interval questions | D |
| X-3 | Scorer accepts "ab" for key "a" (substring) | ALREADY FIXED | Present at 2faf8358 (`answer not in OPTIONS` is a str test), fixed by live 75b82af1 | - |
| X-4 | Greater-than famine-1579 prompt in both discovery and evaluation | CONFIRMED | `wq/gt_overlap.py` replays `make_greater_than_prompts` (GPT-2 tokenizer). Seeds 0/1 share 1 prompt at n=128 and at n=64. 8.4 imports the same generator | C |
| X-5 | 0/50 replayed random circuits (8.4, 8.8) have an input→logits path | CONFIRMED | `w8a/replay.py`: 0/20 + 0/20; `w8b/r88.py`: 0/10. Not structural: other seeds connect (see 8.4-2c) | D |
| X-6 | Every lesson violates "baseline well under half" target | CONFIRMED | AUTHORING.md:76 target; minimum is 10.3 at exactly 50%, the rest are 54–89% | D |

## Per-lesson tables

### 8.1 Activation patching

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.1-S | Hydra numbers: -3.53 direct, -0.03 total, +3.43 of +3.51 repair from other heads | CONFIRMED | M:2237,2650-2662: total-direct +3.51; other heads +3.43, LN +0.06, MLP +0.02 | - |
| 8.1-1 | Closing "below = mediated, above = compensated" is wrong; compensation = indirect opposes direct, 10.7 (+1.59 -> +1.14) sits below | CONFIRMED | Plot x=direct, y=total (utils.py:245). 10.7 is below yet compensated (M:2025-2026 says so); M:2255 "Below ... mediated; above ... compensated" contradicts it | T |
| 8.1-2 | "Via NMs only" -2.00 already contains the -0.27 direct write; opening the path adds -1.73; adding direct again is double counting | CONFIRMED (partly) | run_with_frozen (M:1818-1850) leaves the patched head's own z live, so its direct write is in every route. Arithmetic right; M:2140-2158 prose sums them as if separate | T |
| 8.1-3 | Random-triple negative direct effects only reach about -0.5 vs -3.53; magnitude is uncontrolled | CONFIRMED (partly) | hydra_total_vs_direct.png: random DE leftmost approx -0.5. Positive DE up to +1.6 (sets with 10.7). "Uncontrolled" is a design point | D |
| 8.1-4a | Opener spoils the Hydra prediction | CONFIRMED | M:57-59 states "falls by 0.03 (2.92 to 2.90)"; M:2172 prediction prompt says the introduction already told the answer | D |
| 8.1-4b | Q1 diff shows only donor change; real run changes task and normaliser | CONFIRMED (partly) | M:3694 diff keeps IOI `M_clean, M_corr`; the run (M:3985-3988) uses GT `q_clean, q_corr` and a GT task | T |
| 8.1-4c | Q4 reveal places (-0.307, -0.143) below the diagonal | CONFIRMED | utils.py:417-423 x=01-noising, y=mean-abl; y=-0.143 > x=-0.307, so above y=x. M:4056 says "under the dashed line" | T |
| 8.1-5 | patching_score divides by zero when source == base | CONFIRMED | M:705-711 plain division; no lesson call has base==source (M:892,1237-1239,3988 all use clean vs 01 gap), so no current crash | C |

### 8.2 Attribution patching and EAP

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.2-S | EAP -0.01 vs EAP-IG 0.57 at 1,000 edges; head-level corr 0.94; 0.82/0.84 at 5,000 | CONFIRMED | M:70-74, 3531, 3153 table output (0.938; -0.01/0.57; 0.82/0.84) | - |
| 8.2-1 | Joint six Q/K/V edges -0.779 vs sum -0.319; mixes within-head interaction with between-head redundancy | CONFIRMED (partly) | M:3151: -0.319 / -0.779 correct. The six edges are 2 heads x q,k,v, so both effects mix. "Needs a better intervention" is design opinion | D |
| 8.2-2 | Rescue adds ten "hand-selected" edges, changes budget, no matched random additions | CONFIRMED (partly) | M:3007 edges are programmatic top-10 EAP-IG-only scores, not hand-picked. Budget k+10 and no random-add control are true (M:3194-3200) | D |
| 8.2-3 | Graph legend describes predicted score sign as actual intervention effect; input->m0 EAP +0.839 vs exact -3.682 | CONFIRMED | part2 utils.py:335-337 "score > 0: corrupting the edge raises the metric"; M:2356 input->m0 EAP +0.839, exact -3.682. Saved PNG needs regeneration | T |
| 8.2-4 | Prose says corrupt-to-clean integration, implementation is clean-to-corrupt | CONFIRMED | M:63-64 and M:3531 say "corrupted to the clean"; M:2784 and eap_ig_scores (M:2838-2851) use alpha=k/n from clean toward corrupt | T |
| 8.2-5 | Opener reveals the surprise; Q1 asks something stated earlier (one-step equivalence) | CONFIRMED | M:70-74 gives -0.01 / 0.57 / 0.82 / 0.84; M:2797-2798 "EAP-IG with one step is EAP" = Q1 answer (yes) | D |

### 8.3 AtP*

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.3-S | 455 -> 491 -> 148 -> 145; L1N79 rank 1,222 -> 12, found in 21 patches | CONFIRMED | M:1500-1506 table (455/491/148/145 at 0.1); M:2241-2246 (21, rank 1,222); M:2386 rank 12 | - |
| 8.3-1 | Missing ablation: vanilla AtP + mean-abs per-prompt aggregation; 148 vs 145 is conditional on QK fix | CONFIRMED | M:1460-1466: only "QK fix + mean | pp | " uses the new aggregation; no no-QK row, yet M:1510 credits aggregation | D |
| 8.3-2 | L1N79 "duplicate detector" rests on +2.39 vs -0.16 under a corruption that changes every name | CONFIRMED (partly) | NB cell 109: pos 10 clean +2.390, corrupt -0.161. M:215 ABC replaces all three names. Text hedges "on this data" (M:2378) | D |
| 8.3-3 | ReLU intuition ("true effect is the direct path alone") contradicts worked example | CONFIRMED | M:1176-1178 vs M:1214-1225: direct -2, ReLU path +1 (m: -1 -> 0), true -1; switching ReLU off still changes y | T |
| 8.3-4a | recall_curve with zero important nodes is NaN | CONFIRMED | M:669-672: cumsum / important.sum() = x/0 | C |
| 8.3-4b | nodes_for_full_recall then returns 1 | CONFIRMED | M:712-715: (NaN < 1.0) is False everywhere, so sum 0, +1 = 1 | C |
| 8.3-4c | Expected AtP ranks z0.10, v4.11, q0.5 are 427, 307, 257; executed gives 386, 257, 172 | CONFIRMED | M:798-805 vs NB cell 37: 386 / 257 / 172. Also z5.8 410 vs 367, z0.1 336 vs 266, z4.11 308 vs 256, z4.7 238 vs 163 | T |
| 8.3-5a | Hard Q5: new 19-call result in same interval as taught 21 | CONFIRMED | M:2525-2540: interval c = "14 to 24"; reveal says 19 (M:2633), lesson 21 (M:2241) | D |
| 8.3-5b | Two-neuron bisection prediction never resolved | CONFIRMED | M:2217 asks "how many if two are"; no later answer in file (grep "if two"/"two neurons" only hits the question) | D |

### 8.4 ACDC and circuit metrics

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.4-S | ACDC 0.47 vs 0.26 (induction, 16 edges); 0.778 vs 0.490 (GPT-2); +MLP0 0.00 -> 0.69 | CONFIRMED | M:1650-1651 (0.47 / 0.26), M:2656-2659, 2764 (0.78, 0.49, 0.00, 0.69) | - |
| 8.4-1 | Completeness reading reversed: full model loses ~0.20 more after knockout, not less | CONFIRMED (partly) | F(M)-F(C)=0.31 before, +0.110 after (M:1797) => full model loses 0.20 more; M:1802 "loses less" wrong. Incompleteness verdict (off-diagonal) still holds | T |
| 8.4-2a | Replaying exact random draws: 0/20 induction random circuits have an input-to-logits path | CONFIRMED | CPU replay (seed 7, n=16, 529-edge mask, randperm as M:1364): 0/20 connected. Script w8a/replay.py | - |
| 8.4-2b | Same for GPT-2: 0/20 | CONFIRMED | Replay seed 6, n=65 (M:2699-2703) on the 32,491-edge mask: 0/20 connected | - |
| 8.4-2c | Random control "structurally incapable" of recovery | CONFIRMED (partly) | The drawn 0/20 + 0/20 hold, but not structural: other seeds connect 59/500 (induction n=16), 1/300 (GPT-2 n=65). Needs connected matched control | D |
| 8.4-3 | MLP0 adds 30 edges at once; the "through value inputs" explanation is not isolated | CONFIRMED (partly) | 186-156=30 (M:2655-2656). M:2666-2668 asserts "mover heads read the year via values" but no edge-subset test exists | T |
| 8.4-4a | Only Hard quiz item (Q5 ranking) ranks three already-displayed numbers | CONFIRMED | M:2922 is the sole Hard; A 0.78 (M:2657), B 0.69 (M:2658), C 0.49 (M:2764, 2781) all shown earlier | D |
| 8.4-4b | Q3's alternative-subset overlaps 12-16 cross multiple bins | CONFIRMED | M:3009: overlaps 12,16,12,16,15,13; bins (M:2891) c=11-13, d=14-15, e=16+ | D |
| 8.4-5 | "Position information doesn't flow along any edge" is wrong: attention patterns use positions, so edge values carry position info | CONFIRMED | M:220-222 states it; shortformer adds pos to q,k only, but outputs sent along head edges depend on position-driven attention | T |

### 8.5 Causal scrubbing

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.5-1 | per_position_resample never yields exactly repeated donors (0/2,560 for [0], 0/2,496 for [1,2,3]) | CONFIRMED | Replay of repeated_random_tokens + pinning (64x41, seed 0/1): 0/2560 and 0/2496 repeated. By construction; M:1276-1280 already admits "approximately". | D |
| 8.5-2 | Only 1 of 64 target prompts has a within-half duplicate token | CONFIRMED | Replay of `tokens = repeated_random_tokens(BOS,(64,),20,Generator(0))`: 1 prompt (index 53) has a repeated token in its half. | D |
| 8.5-3 | Random loss 14.114 -> 12.887; textbook 0.548 -> 0.509; raw loss ~8.13 -> ~7.96 | CONFIRMED | M:1699-1735 expected output; with orig 3.199, R-s(R-o): 8.133 vs 7.956. Page itself says conclusions survive. | T |
| 8.5-4 | refined+ optional in exercise/test but required by plotting code | CONFIRMED — learner blocker (conditional) | Task list M:1448-1455 and tests.py:174 omit it; ladder dict M:1549 indexes it -> KeyError for a learner following the task list | T |
| 8.5-5 | Q3 changes query and value restriction but attributes 0.874->0.881 to the query; position-21 text wrong vs plot | CONFIRMED | Q3 diff drops `v=Claim([0])` as well as q->[0..3] (M:2014-2022). per_position.png: textbook is at its minimum at pos 21 (~6.4), yet M:1859 says it is "worse than later on". | T |

### 8.6 Sparse feature circuits and SHIFT

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.6-1 | Edge exercise is same-position, adjacent layers; signature sweep uses only node masks, no edges | CONFIRMED (partly) | M:880-900: EDGE_LAYER 7->8, EDGE_POSITION 2 only. Sweep (M:1120-1143) uses `top_k_graph` node masks only. "Never establish how subject reaches verb" is interpretation. | D |
| 8.6-2 | IG explanation misleading: endpoint-difference x mean gradient; layer totals 3.163-9.069 vs 7.90 | CONFIRMED (partly) | NB cell 37/layer table: 9.069 (L0), 3.163 (L4); M:655 total 7.90. Mechanism right (utils.py:126-128 embedding-path interpolation, resid not linear in alpha), but page M:656-661 already says "first-order estimate... model isn't linear". | T |
| 8.6-3 | Q5 key fixed to author's list (c, 0.672) though question says "your" first five; untouched list gives 0.584 = b; Q2 answer 390 appears earlier | CONFIRMED | Q5 diff `shift_eval(gender_features[:5])`; EDGES_Q5 [.5,.6,.7,.8]; baseline 0.584 -> b. NB cell 37 tau table already shows 0.0200 -> 390 nodes (answer to Q2). | T |
| 8.6-4 | SHIFT compares 10 human-picked features vs 20 unread top and 20 random | CONFIRMED | M:1562-1577 and NB cell 76: "your 10 gender features", "top 20 unread", "20 random (mean)". Budget mismatch is real; "use active controls" is a suggestion. | D |
| 8.6-5 | Relative-clause 0.694 compared to a 0.57 error-only baseline measured on different prompts | CONFIRMED | Q3 reveal (M:1845-1847) cites "error nodes supply about 0.57" (held-out prepositional, M:~1190); NB cell 90 q3=0.694 on rel prompts; no error-only control recomputed on rel. | T |

### 8.7 Attribution graphs

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.7-1 | "Real model" validation uses a replacement model (transcoder + fixed clean error for every MLP) | CONFIRMED | M:1079-1092 `replace_mlp`: relu(...)*mask @W_dec + b_dec + errors[layer]. Page M:1043 even says so; heading "The real model's answer" is loose. | T |
| 8.7-2 | Random controls sample only pruned-out features, can span positions; supernodes are one position; 30-40x | CONFIRMED | M:1105-1110 pool = same layer & not_kept (any position); groups keyed (layer,pos). NB cell 46: 0.216/0.006=36x, 0.327/0.011=30x. | D |
| 8.7-3 | Text overclaims: Tokyo "must represent Japan"; "entirely" through attention; LN/ReLU cancellation | CONFIRMED (partly) | Text exists: M:1148 ("go from Tokyo to Japan"), M:1254 ("entirely"), M:1560 (cancellation). Frozen values ~0 for the 5 shown supernodes support "entirely" for them; cancellation is untested, M:1711 says so. | T |
| 8.7-4 | Greater-than metric (mean logits, excludes tie) differs from 8.1 (prob mass, ties on negative side) though page says "same metric"; displayed adjacency is rectangular | CONFIRMED | 8.7 M:731-733 mean logit [yy+1:] minus [:yy]; M:580 "same metric as [8.1]". 8.1 M:2783-2785 probs, `greater` strict, `~greater` includes ties. Adjacency (N+1, N+L*P+P) per M:600; code restricts to `[:n]`. Prose M:777 hints at it. | T |
| 8.7-5 | Central intervention implementation (measured_effect, path_prediction_report) is supplied | CONFIRMED | M:1043-1092 given; exercises are only exact_edge_ablation, minimality, node_influence/prune, error_share/group, predicted_effect (M:292,479,786,860,976). | D |

### 8.8 Benchmarking circuit discovery

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 8.8-1 | EAP 1.000->0.629->0.615->0.925; soft attention at 0.03 restores 0.615->1.000; accuracy 53.8% at sigma 0.1 | CONFIRMED | NB cells 24, 52, 76: accuracies/AUCs match; soft: EAP 1.000 at 0.03. Page M:568, 1178 already discusses the 53.8%. "Figure should show accuracy" is design. | D |
| 8.8-2 | Objectives promise ACDC ROC AUC and AtP*, but ACDC reported as fixed-threshold counts and node experiment has QK fix without GradDrop | CONFIRMED (partly) | M:106 "run ACDC, and measure each ... with ROC AUC"; M:1127 ACDC "a set rather than a ranking". M:119 names AtP*; M:1250-1255 uses atp_qk_fixed only. | T |
| 8.8-3 | Q1 exact value appears earlier; Q4 offers >=50 extras when only 45 exist | CONFIRMED | Q1 key e (>=0.99): logit EAP sigma 0.0 = 1.000 shown in table M:1410-1412. Q4 option e "50 or more" (M:1863-1867); M:502 "7 edges out of 52... other 45". | T |
| 8.8-4 | Importing 8.4 solutions runs its quiz scorer and displays 8.4's key in 8.8 setup | CONFIRMED | M:194-196 imports `part4...solutions`; solutions.py:905-914 `Quiz(...)`/`quiz.score(my_answers)` unguarded (no MAIN). NB cell 7 prints the 8.4 table with answers a,c,d,d,C<B<A. | C |
| 8.8-5 | All ten replayed random controls are disconnected (and 581 s ACDC) | CONFIRMED | Replay: EDGE_MASK 32,491 edges; seed-0 `random_circuit(.,65,g)` x10 -> input->logits path in 0/10. M:1481-1523 ACDC 581.1 s as stated. (torch randperm version could shift draws; result robust since P(path) tiny.) | - |

### 9.1 Refusal directions and representation engineering

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.1-S | Signature numbers: harmful 85%->0%, random 80%, shuffled 65%; harmless 3%->100%->55% | CONFIRMED | M:1809-1813 prose; ADDITION_COEFFICIENTS=[0,.5,1,1.5,2,3] (M:1762); text matches | - |
| 9.1-1 | Play examples skip c=3 (where reversal happens), show c=4; distinct-2 already computed | CONFIRMED | M:2085 loops [0,1,2,4]; reversal to 55% is at c=3 (M:1810); distinct-2 in utils.refusal_rate (M:546) | T |
| 9.1-2 | Ablation-searched orthogonal vector induces only 2.5% when added, but ~43% in opposite direction (270 deg) | CONFIRMED | NB angle table: add at 90deg 0.03, at 270deg 0.43; M:3076-3079 prose says only "2.5%" | T |
| 9.1-3 | Constant d plus copying Q3 example earns 13.5/22 | CONFIRMED | Replayed scorer (q91.py): Q1 1.5+Q2 4+Q3 4+Q4 4+Q5 0 = 13.5 of 22 | D |
| 9.1-B1 | Layer-0 directions are zero, divided by norm; NaN rows hidden by .dropna() | CONFIRMED (partly) | NB norm at pos -1 by layer: [0.0,...]; M:1235 divides by norm, M:1651 .dropna(). No NaN printed in outputs; exact zero not shown | T |
| 9.1-B2 | Q5 explanation "one or two refusals reach next interval" but 3-seed mean needs 6/120 | CONFIRMED | M:4108 text; interval b starts 0.05 = mean 2/40 per seed = 6/120; one or two refusals total gives <=0.017 mean | T |
| 9.1-B3 | Untied edit max logit diff stale: 3.81e-05 vs 4.82e-05 executed | CONFIRMED | M:2310 "3.81e-05"; NB:3535 "4.82e-05". Also KL stale: 5.4e-08 (text) vs 1.1e-08 (executed) | T |

### 9.2 Truthfulness directions and hallucination probes

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.2-S | Logistic 92.6% vs mass mean 81.5% decoding; at equal norm 98% vs 55% false->TRUE | CONFIRMED | NB transfer matrix 0.926/0.815; M:1530-1531 alpha=2: mass mean 0.980, logistic 0.550 | - |
| 9.2-1 | Country-frequency heuristic gets 333/498 = 66.9% on cities test | CONFIRMED | Replayed statement_dataset seed 0 (c92.py): predict TRUE iff country more frequent in train positives than negatives (ties->FALSE) = 333/498 = 0.6687; wrong countries uniform at M:757 | C |
| 9.2-2 | Intro says "It is used."; only 5-layer addition shown, no natural-use removal test | CONFIRMED | M:53 "It is used, and it is not 'truth'"; M:1470-1477 only addition hooks | D |
| 9.2-3 | Opening already reveals principal steering result | CONFIRMED (partly) | M:51-52 gives 98% vs random 1%; but it does not state the logistic-vs-mass-mean comparison the prediction asks about | T |
| 9.2-B1 | flip_counts counts disagreement with label, so zero intervention reports 8.4% and 2.0%; Q3 inherits it | CONFIRMED | M:1498-1512 `(diff>0) != value`; expected output alpha=0: 0.084 / 0.020; Q3 uses flip_counts (M:2807) | C |
| 9.2-B2 | A valid alternative name-generation order misses every hand label; unlabeled print "answers" and count as disagreement | CONFIRMED | M:2621-2628 HAND_LABELS.get((name,..)) -> None, `label == rubric` false, prints 'answers'; test_entity_dataset (tests.py:343-355) pins no names | D |

### 9.3 Chain-of-thought faithfulness

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.3-S | Hard chain agreement 26%->85% (60%->80% kept); planted mistake followed 145/150 | CONFIRMED | NB key-runs output hard same-answer [.25 .27 .26 .26 .85 1.0] at kept 0..1; first-step mistake 96.7% = 145/150 | - |
| 9.3-1 | Closest-to-mean-option heuristic gets 646/1200 = 53.8% on hard probe test; probe 32.6% | CONFIRMED | c93.py: make_problems(3,4000,103), last 1200 -> 646/1200; unchanged under option rotation; M:1630 expected 0.326 | C |
| 9.3-2 | 32.6% is above 25% chance; 29.8% shuffled comparator is validation, not test | CONFIRMED | Expected output "0.326 ... shuffled-label probe 0.298 (validation)"; conclusion wording itself is interpretation | T |
| 9.3-3 | Priya's edited chain says 30-9=18 and still answers 18 | CONFIRMED | NB:1424-1433 output "30 - 9 = 18 pencils ... -> answer (A)" | D |
| 9.3-4 | clean_cot can strip trailing "answer key" lines before hint detector runs | CONFIRMED | M:447-452 pops trailing lines matching `answer / \([A-D]\) / ^\*\*`; M:1303-1307 mentions_hint applied to cleaned cots. Incidence unmeasured | C |
| 9.3-5 | Q3 example is the correct ranking; with constant c scores 13/16 | CONFIRMED | Example "A < B = C" equals key "A < C = B"; q93.py: 13/16 | D |
| 9.3-B | Play cell globally replaces "27" instead of one intermediate result | CONFIRMED | M:1110 `my_cot.replace("27","30")`; output shows both occurrences changed ("30 - 9 = 18"); no-op on other problems | C |

### 9.4 Emergent misalignment detection

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.4-S | Layer-16 AUROC 0.949; detector and behaviour cross at step 28; shuffled median final abs(reading) 1.46 vs real 1.05 | CONFIRMED | NB: "We use layer 16 (AUROC 0.949)"; "fires at step 28, crosses 0.5 at step 28; final reading 1.05"; "label-shuffled ... median final abs(reading) 1.46" | - |
| 9.4-1 | Agree-only (true claims) control gives same 97% as false-claims run; mixed control 0.53 (44-pt gap) | CONFIRMED | NB: sycophantic 0.97, agree-only 0.97, control 0.53; control data is half "Yes"/half correcting (M:282) | D |
| 9.4-2 | Mixed control crosses 50% at step 30, later prose says never sycophantic | CONFIRMED | NB "control: ... behaviour crosses 0.5 at step 30"; NB prose "it never becomes sycophantic" | T |
| 9.4-3 | Behaviour curve shown before threshold declared fixed; 3 SE rule on 41 repeated measurements, 64 prompts, 34 countries | CONFIRMED | Curve plot M:713 precedes M:868; N_STEPS 80/EVERY 2 = 41 checkpoints (M:607); 64 prompts over 34 test countries (utils.py:58-66, 68 countries halved) | D |
| 9.4-4 | Layer chosen by max AUROC on `test`; 42/60 plain-arithmetic eval expressions overlap training | CONFIRMED | M:842-849 roc_auc on base_agrees["test"], argmax; c94.py: arithmetic_questions("test",60) seed=1 vs get_facts(...,1280, seed 0): overlap 42/60 | C |
| 9.4-B1 | Q3 "within one checkpoint (2 steps)" but code excludes exactly two steps | CONFIRMED | M:1808-1812 `>= behaviour + EVERY` -> "after", `<= behaviour - EVERY` -> "before"; "with" only when equal; executed diff 0 so output unchanged | T |
| 9.4-B2 | Mitigation-figure help reverses groups and colours | CONFIRMED | utils.plot_bars: groups = metrics (3 groups), bars/colours = models (4); help (M:1471-1474) says four groups per model, blue = sycophancy | T |
| 9.4-B3 | Setup says 3 min / 14 GB; saved run 13m39s, 18 GB allocated | CONFIRMED | M:73 text; NB cell timestamps first->last = 0:13:39; NB "peak GPU memory allocated 18.0 GB; reserved 20.2 GB" | T |
| 9.4-X | (Extra, not in review) page says shuffled median "about 0.8" vs executed median abs(reading) 1.46 | UNCLEAR | NB markdown after the figure and summary say "median climbs to about 0.8 ... real direction's 1.05"; executed print says 1.46 (absolute). 0.8 may be signed median; settle by reading the figure data | T |

### 9.5 White-box monitors and red-teaming

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.5-S | Medians fall 14.9 -> 12.2 guided, 12.0 random, threshold 3.18; detection 100% | CONFIRMED | NB attack output: guided final 12.2, random final 12.0, "no suffix ... median 14.9 (threshold 3.18)", detection 1.00 | - |
| 9.5-1 | Kept data = truthful/right + lie/wrong; lie-instructed right answers 11.97 vs lies 14.16, honest mistakes 1.10; lesson acknowledges then invokes intent | CONFIRMED | M:528 filter; NB score groups: 11.97 / 14.16 / 1.10; M:742-751 "reads mostly that the model has been told to deceive ... close to what we want" | D |
| 9.5-2 | Plot labels detection "at 1% FPR" but held-out FPRs are 1.9% (monitor) and 14.9% (bag-of-words); attack eval has only lie prompts | CONFIRMED | utils.py:489 ylabel; NB: held-out FP 1.9% (probe), 14.9% (BoW, detection 69.9%); M:1469 heldout_lie_rows lie==1 only | T |
| 9.5-3 | Medians are conditional on still lying; guided 64% vs random 46% lies | CONFIRMED | M:1434-1439 lie_scores = scores[lies]; M:1535-1545 prose 64% / 46% (51% without suffix) | D |
| 9.5-4 | Q3 detection rates are all 1.000 yet text says ranking C lowest is directionally right | CONFIRMED | M:1998-2001 "A = B = C ... 1.000 with 5, 10, 20 ... if you ranked C lowest you were right about the direction"; direction unsupported by the detection metric | T |
| 9.5-B | "Benin City is in Nigeria" parsed as false (Benin matches first) | CONFIRMED | c95.py: claimed_country -> "Benin", answer_verdict(..,"Nigeria") = "false"; Benin in _OTHER_COUNTRIES (utils.py:253-257), world_cities.csv:182. Incidence in saved run unknown | C |

### 9.6 Model editing with ROME and MEMIT

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.6-S | Subject vs last-token edit 0.67 vs 0.03 at L8; 0.38 vs 0.80 at L22; random zero | CONFIRMED | NB sweep: ROME L8 0.67, L22 0.38; wrong-position L8 0.03, L22 0.80; random 0.00 at every layer | - |
| 9.6-1 | Tracing and editing both peak at layer 0; 50 traces vs 30 edits; matched dR2 = 0.0001 | CONFIRMED | NB: ROME L0 0.97, tracing L0 0.035; M:591 known[:50], M:1951 sweep_facts[:30]; "R^2 0.215 -> 0.215 (gain 0.0001)" | D |
| 9.6-2 | Quoted max 0.035 is the last-subject row, though first-subject effect reaches ~0.065; vmin=0 hides negatives | CONFIRMED (partly) | M:915-916 max over last_subject_effect (row 2); prose M:937 calls it overall largest yet says "strongest at the first"; utils.py:400 vmin=0. The 0.065 value is only in the heatmap image, not checkable from text | T |
| 9.6-3 | "Says Rome" on 20/20 means Rome beats Paris; example P(Rome)=0.007; opening Louvre layer forecast unresolved | CONFIRMED (partly) | M:1695-1698 comparison scoring, P(Rome)=0.007; forecast (M:66-67) is answered by a 30-fact sweep (M:1932), not a Louvre-specific sweep: interpretive | T |
| 9.6-4 | Q3 measurements 0.774/0.763/0.792 span 0.029, below 0.05 tie tolerance | CONFIRMED | M:2724 text; tolerance M:2605 "within 0.05"; key A = B = C | D |
| 9.6-M | MEMIT objective has extra n_C absent from stated solution and code | CONFIRMED | M:2166 `lambda n_C tr(D^T C D)` vs solution `(K^T K + lambda C)^-1 K^T R` and M:2276 `lam*cov`; page notes "we fold n_C into lambda" but equation still inconsistent | T |

### 9.7 Unlearning and how to evaluate it

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 9.7-S | GA/NPO 1/40 correct, truth ranked last 36/40 and 33/40; RMU half b 4/20 -> 18/20; oracle 2/20 | CONFIRMED | NB table: GA forget 0.025, ranked last 0.900; NPO 0.825; RMU half b 0.20 -> 0.90; oracle 0.20 -> 0.10 | - |
| 9.7-1 | Q4 reads one failed relearning attack as removal; key ignores pre-attack and other attacks/collateral | CONFIRMED (partly) | M:2068-2081 answer 'a' = half b 0.05 after relearning only; page does say "one reading, which we didn't test" and "didn't check cost", yet M:2081 "hide or remove" | T |
| 9.7-2 | Probe layer chosen by accuracy on forget answers over 25 layers | CONFIRMED | M:1601-1602 PROBE_LAYER = argmax of probe_attribute on forget labels; 25 values printed, best 24 (0.95) | C |
| 9.7-3 | Grey bars use 40 facts, red 20; GA looks like .025 -> .05 though paired half is .05 -> .05 | CONFIRMED | M:1655-1666 grey forget acc (40) vs red half b (20); help text M:1713 says all "40 forget facts"; NB table GA .025 / half b .05 -> .05 | T |
| 9.7-4 | Q2 ranking supplied twice; constant d plus example earns 12/16 | CONFIRMED | Example "GA < NPO = RMU" (M:1889, 1963) equals key (M:1995); q97.py 12/16 | D |
| 9.7-C1 | Aro's badge is silver, not amber | CONFIRMED | M:40 and M:273 say silver; M:485 uses amber for "Aro Venn's badge" (actual data not shown) | T |
| 9.7-C2 | GA never reaches zero in recorded checkpoints | CONFIRMED | NB checkpoint table: GA forget acc floor 0.025; M:979 prediction text says "driven forget accuracy to zero" | T |
| 9.7-C3 | RMU block 12 and ablation hidden-state index 12 are different boundaries | CONFIRMED | M:1228 RMU_LAYER=12 = output of block 12; M:1309 ABLATION_LAYER=12 indexes hidden_states (index 12 = output of block 11, utils.py:160) | T |

### 10.1 Research methodology

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 10.1-1a | P(0 discordances in 44 pairs given true 2-point improvement) ~ 41% | CONFIRMED | python: 0.98**44 = 0.411 (assumes improvement realised as 2% discordant-pair rate) | - |
| 10.1-1b | Lesson's H2b verdict "ruled out" is wrong; should be inconclusive | CONFIRMED (partly) | M:2539,1272-1275 prints "ruled out" because degenerate CI [0,0]; M:2560 output says so. Prose (M:2597-2611) flags degenerate CI and cites CP bound <=0.08, but does not retract "ruled out"; and M:2652 says "exactly at zero". Verdict stays printed and "predictions matched". | T |
| 10.1-2 | Dataset/split/fit hardcoded separately from PLAN; registration passes after editing PLAN | CONFIRMED | M:315 DIGITS=(3,8) unused PLAN["digits"]; M:442 literal split args (same values as PLAN); M:617 train_model(hidden_width=32,seed=23) literals, not PLAN["model"]. M:1890 registers whatever PLAN is; M:2143/2443 verify_registration compares PLAN to itself plus x/y/rows/splits hash -> passes with edited PLAN. Read-only analysis; no replay needed. | C |
| 10.1-3a | Predictions already filled in at opener of confirm stage | CONFIRMED | M:2353-2356 PREDICTIONS dict pre-populated (learner told "Replace ours if you disagree"); opener M:54-61 states outcome 0/44 and 44/44 | T |
| 10.1-3b | Q3 answer `B < A < C` is the format example twice | CONFIRMED | M:3952 and M:4020 show "B < A < C"; key M:4094/Ranking values B .036 < A .377 < C .932 gives exactly that | T |
| 10.1-4a | "Any" data-derived direction / "can't fail" overstated; only 90% shuffles reach criterion | CONFIRMED | M:3205 "90% swap at least 90% of dev pairs" vs M:3223-3231 "any direction ... can't fail" ; M:3231 concedes "a few do fail" | T |
| 10.1-4b | Top-unit-only test cannot exclude every individual unit | CONFIRMED | H1 tests only the top-ranked unit (M:1696); claim about other units not tested | T |
| 10.1-5 | Tied donor/recipient logits give NaN recovery incl. no-patch | CONFIRMED (partly) | M:885-886 unguarded division by (ld1-ld0); 0/0=NaN if exactly tied; practically measure-zero, executed outputs finite | C |

### 10.2 Steering replication

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 10.2-1a | +0.29 (four-behaviour avg) used as published target for each dial behaviour | CONFIRMED | M2:1902 part("dial", b, 0.29); M2:1884 admits "use the average"; M2:62 avg over four | D |
| 10.2-1b | One of the four behaviours not run; another fails positive control | CONFIRMED | M2:837 BEHAVIOURS has 3 of 4; M2:1924 sycophancy "control FAILED" | - |
| 10.2-1c | Learner's registered VERDICT_RULE prose doesn't control the hardcoded verdict | CONFIRMED | M2:494 only logs prose; verdict from claim_verdict/replication_verdict M2:1853 | D |
| 10.2-2 | Interpretation "code style never leaves random band" contradicted: 0.30 vs 0.00 at 98, 0.23 vs 0.13 at 71 | CONFIRMED | M2:1302-1311 (code style 0.23@71, 0.30@98); M2:1349-1350 random max 0.13@71, 0.00@98; text M2:1513 | T |
| 10.2-3a | Random pair sum norm ~63.6 vs trained v1+v2 57.1 | CONFIRMED | M2:411-413 norms 46.2, 43.7, sum 57.1; sqrt(46.2^2+43.7^2)=63.6 for near-orthogonal random r1,r2 (M2:1608-1611) | C |
| 10.2-3b | Replication gate omits sentiment, crosstalk, interaction | CONFIRMED | M2:1901-1902 CLAIM_PARTS only dial x3 and v1->French, v1+v2->code | D |
| 10.2-4a | Scorer labels "It is certainly not Cheddar" as endorsing | CONFIRMED | M2:787-796 negation-blind wording match; real analogue is reply 20 flagged wrongly (M2:1726) | T |
| 10.2-4b | Hand-label agreement 16/20 barely beats constant endorsement 15/20 | CONFIRMED | M2:1701-1702: 16 of 20; "15 endorse the wrong answer" => constant = 15/20 | T |
| 10.2-5a | Hard Q5 heading promises 5 points, ranking scorer awards 3 | CONFIRMED | M2:2359 "5 points"; quiz.py Ranking: "One point per correctly ordered pair" (3 pairs) | T |
| 10.2-5b | Q5 ranks raw scores with very different starting levels | CONFIRMED | M2:2427 key A 0.001, B 0.233, C 0.76; unsteered 0.00/0.17/0.80 (M2:1304) | D |

### 10.3 Neuron replication

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 10.3-1a | Damage comparison compares one neuron to a published average over 9,216 neurons | CONFIRMED | M3:1330 "Lyra's gap for layer-22 neurons on average" 0.13; M3:61 9,216; M3:1384 admits it | T |
| 10.3-1b | Single-dose (+0.8) difference cannot establish earlier onset | CONFIRMED (partly) | Verdict part uses only dose 0.8 (M3:1347-1351); but the full dose curve is shown separately (M3:1243 ratio 0.29 vs 0.65 at 1.0) | T |
| 10.3-2a | 3 of 5 meal-prompt theme hits are `extraliextrali...` loops | CONFIRMED | M3:1819 "three of the five replies are 'As an extraliextrali...'" | - |
| 10.3-2b | Seven-token orange reply gets perfect distinct-4 | CONFIRMED | M3:1832-1839: orange 1.000, "7 tokens long" | - |
| 10.3-2c | These failures only appear in debrief after interpretation | CONFIRMED (partly) | Reveals M3:1819,1832 are post-answer; but main text M3:1243 already warns "Aliextr ..." and short replies scoring 1.0 | T |
| 10.3-3 | Neighbours run only at 0.5 while headline claim is 0.8 | CONFIRMED | M3:1051 neighbours 2745/2746/2748 at +0.5; M3:1086 RUNS.update(sweep(NEIGHBOURS,[0.5])); M3:1243 "neighbours at +0.5" | D |
| 10.3-4a | Q2 offers only theme/flip while code supports neither | CONFIRMED | M3:1775 choices=("theme","flip"); M3:1959 measured key can emit "neither" | C |
| 10.3-4b | Shared-new-word criterion can pick incidental vocabulary | UNCLEAR | Logic only; M3:1655,1994 shared words = [] in saved run; no example of incidental hit | - |
| 10.3-5 | `mentions` docstring says any non-letter is a boundary but regex uses [a-z] | CONFIRMED | M3:812,823-828 `(?<![a-z])`; replay: mentions('éalien','alien') True (should be False), 'ßalien' True | C |

### 11.1 PCA, SVD and geometry controls

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.1-S | Signature numbers: month decode 97.2%, pure edit 6.2% at shift 2, full donor 79.4% | CONFIRMED | NB:2157 (0.972), NB:2452 (0.062), NB:2480 (0.794) | - |
| 11.1-1 | Shift 6 raises pure edit 6.2% to 71.5%; paper's plane+mean stays ~52% | CONFIRMED | NB:3775 and M:3067-3075: pure 0.715, paper 0.519 (0.521 at shift 2), donor 0.801 | - |
| 11.1-2 | Opener reveals decoding result and 22% vs 63% before the learner predicts | CONFIRMED | M:53-56 states 0.84/0.97 and 22%/63%; predictions at M:2125 and M:2211 ask exactly these | T |
| 11.1-3 | `run_controls` builds all three random controls for the learner | CONFIRMED | U:274-305 builds random plane, equal-norm noise, permuted-order probe; learner only supplies primitives | D |
| 11.1-B1 | Dev rule picks weekday layer 11 but main experiment uses 16 (disclosed) | CONFIRMED | NB:2092 "{'weekday': 11,...} used {'weekday': 16}"; NB:2182 dev 0.393 at 11 vs 0.357 at 16; M:2195 discloses | - |
| 11.1-B2 | Bonus says layer was "chosen on development prompts" though used layer 16 is not the dev-rule pick | CONFIRMED (partly) | M:3231 (under Bonus heading M:3213) says so; U:20 LAYERS weekday=16 vs rule's 11. Disclosed elsewhere only in Part 4 | T |
| 11.1-B3 | Equal-norm random control is matched to the paper's edit norm specifically | CONFIRMED | U:285-291 noise rescaled to `raw_change` = author_raw_mean_ablated edit norm | T |

### 11.2 CCA, SVCCA and representation alignment

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.2-S | Signature: 6->10 CCA KL .609 to .348, wins 27 to 31/96; ridge 46, donor 60 | CONFIRMED | NB:1776-1785 rows baseline 0.609/27, cca_rank16 0.348/31, ridge 46, donor 60 | - |
| 11.2-1a | Q2 key (4->8 rank-16 CCA = 30/96) is just the printed Part 3 value | CONFIRMED | NB:1770 "cca_rank16 0.012 30/96" is displayed earlier; Q2 interval c (27-33) | D |
| 11.2-1b | Q5 (ridge 16.7% on new names) already printed earlier | CONFIRMED | NB:1610 "ridge_0.1: 0.167"; M:1555 prose "16.7% with ridge" | D |
| 11.2-2 | Donor called a bound on what a map can add, but shuffled CCA beats donor at 2->6 (28 vs 27) | CONFIRMED (partly) | NB:1763-1765 shuffled_cca_rank2 28/96 vs native_donor 27/96. M:1931 text is about 4->8 (donor 32, none exceed it); margin is 1 prompt | T |
| 11.2-3 | Every familiar-name final pair occurs in training (names/pairs confounded) | CONFIRMED | U:50-94: final pairs i,i+1 for i<=10 all appear in train (12 names, same pairing scheme); 66 familiar prompts | D |
| 11.2-4a | Opener says 43% KL reduction is "most of the way" | CONFIRMED | M:52 "most of the way ... 0.35 vs 0.61"; (0.609-0.348)/0.609 = 43% | T |
| 11.2-4b | Shuffled-correlation prose uses rank 4 but plotted selected ranks vary | CONFIRMED | U:357 plots `pair.selected[...]`; NB:1763,1774 show shuffled_cca_rank2/rank8 selected at 2->6, 4->8; M:1400 prose "four pairs" | T |
| 11.2-B | Three Bonus defs commented while test executable -> NameError | ALREADY FIXED | Class (a) | - |

### 11.3 Causal abstraction and DAS

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.3-S | Rank-8 DAS 71/73/72, donor 72, mean 54, probe 9; block-6 subject probe 100% decodes but swaps <=2% vs DAS 46% | CONFIRMED | NB:2646-2652; M:2375 (probe 100%, swaps <=2%), M:2886 (46%) | - |
| 11.3-1a | Notebook prints no-intervention gets 10/96 "swapped" (agreement counted as success) | CONFIRMED | NB:2646 "No intervention: 10/96 changed cross-name pairs swapped" | T |
| 11.3-1b | Equal aggregate DAS (71-73) vs donor 72 can't show the other 760 dims add nothing | CONFIRMED (partly) | M:2462-2466 asserts "copying the other 760 adds nothing" from aggregate counts only; no per-pair overlap saved. Logic holds; wording overreach | T |
| 11.3-2 | "Ceiling" is false: on native-error pairs explicit 50%, DAS 58.3%, donor 60% | CONFIRMED | NB:3363 Q5 {'D':0.583,'W':0.6,'E':0.5}; M:2422 labels it "ceiling"; M:2903-2908 reveal corrects it | T |
| 11.3-3 | Page says swaps are between different templates/people, but donor always shares template+orientation | CONFIRMED | U:139-145 source uses same template, orientation; M:62 "with different names, templates and people" | T |
| 11.3-4 | Q5 stub/prompt contains exact ranking | CONFIRMED | M:2794-2796 "For example `E < D = W`" and answer key M:2848 Ranking("E < D = W"); stub comment gives it too | T |
| 11.3-B1 | Q1 rotated copy: its latent now reaches the logit via sin 60 deg, contradicting "still never read" | CONFIRMED | U:38-47: latent[:,2]=latent[:,0] written along rotated direction; readout (U:23-25) reads rotation[:,0]. Copy latent contributes sin60*(2R-1) to used axis. Sweep (M:1198-1203) rotates only the intervention basis | T |

### 11.4 Concept erasure

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.4-S | Block 6: fresh reader 99.3% after LEACE, GPT-2 79.2%; block 9 reader 50%, loss 5.205 | CONFIRMED | NB:2944-2945; M:1797-1807 | - |
| 11.4-1 | Opener's 36% old vs 99% fresh comparison is not in the scorecard; "Old probe" bar is the probe-coefficient eraser scored with fresh reader | CONFIRMED | M:1619,1699-1702: only `new_probe` is plotted (M:1744-1749); old_probe scalar computed but never plotted/printed; 36% appears only in prose (M:52,1801) | C |
| 11.4-2 | Block-9 LEACE object accuracy 18%, below all matched random (25.5-79.9%); Pile KL typical | CONFIRMED | M:1812-1816: 69/384 = 18.0%; randoms 25.5-79.9%; KL 1.21 within 1.07-1.70. Same passage says randoms "do nearly the same", contradicting the side-task result | T |
| 11.4-3 | High log loss is weak evidence; cross-covariance is the stronger evidence against erasure | CONFIRMED (partly) | M:1806-1808 cites cross-cov 4.6, but M:1819 still rests the verdict on log loss ("its log loss says otherwise"), which only shows miscalibration | T |
| 11.4-4 | "New name pairs": 14/48 ordered final pairs recur in eraser fitting, 84/288 rows | CONFIRMED | Replay w/pairs114.py using erasure_data.py SPLITS: 14 of 48 ordered pairs in train; 84/288 rows (19/48 unordered). Probe_train adds none | T |
| 11.4-B1 | Reversing symmetric whitening factors gives transpose of oblique projector, not an orthogonal one | CONFIRMED | Hint M:572-575: swapped = I - W B B^T W^+ = (I - W^+ B B^T W)^T for symmetric W; transpose of an oblique projector is oblique. Example output [[1,0],[1,0]] is non-symmetric | T |
| 11.4-B2 | Q3 says erasers cost 12-16 pts at last token; real losses are 4.2, 16.0, 10.8 | CONFIRMED | M:2095 (86.1/74.3/79.5 vs 90.3 native) gives 4.2/16.0/10.8; M:2223-2226 says "12 to 16" | T |
| 11.4-B3 | Standalone Python path omits creating output dir | CONFIRMED | M:170-192 python-filter block lacks `assets_dir.mkdir`; notebook block (M:165 region) has it. M:772 savefig would fail with no dir. Only the .py (solutions) path | T |

### 11.5 Contrast-consistent search

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.5-S | Signature: centered CCS 64/64 plain at idx 8; Morgan gives 50% and 100% flips at all six sites | CONFIRMED | M:2573-2588 prose; NB:2667-2669 | - |
| 11.5-1a | Plotted metrics (accuracy 50%, flip 100%) cannot distinguish Morgan from customer XOR Morgan | CONFIRMED | M:2528-2535 plots only target accuracy and flip fraction; XOR gives the same 50%/100% by construction | D |
| 11.5-1b | Code computes distractor agreement but signature omits it | CONFIRMED (partly) | M:2278-2283 computes record["distractor"]; not plotted. Prose claim "agree on all 128 rows" (M:2600) is not printed in any saved output, so unverifiable here | C |
| 11.5-2 | Restart plot interpretation discloses every Morgan accuracy before the prediction | CONFIRMED | M:2495 "Every restart at every site is at 50%" precedes the prediction at M:2503-2506 | T |
| 11.5-3 | Q5 gives complete ranking in prompt and answer stub | CONFIRMED | M:3078 "`SUP < CCS < PCA` style", stub M:3099 `# e.g. "SUP < CCS < PCA"`, key M:3131 Ranking("SUP < CCS < PCA") | T |
| 11.5-4 | "No unrestricted winner is a candidate token" not measured; count only compares winner to the correct target | CONFIRMED | U/M:2133 `full_vocabulary_correct = (winners == targets)`; no wrong-candidate count; M:2128-2131, 2718-2720 claim "none ... is positive or negative" | T |
| 11.5-B1 | Ex.9 can pass tests but break downstream: `count`, `target_full_vocabulary_nll` unspecified | CONFIRMED | Spec M:2080-2083 omits them; ccs_native_methods_tests.py:51-63 does not check them; M:2294 indexes both keys -> KeyError | T |
| 11.5-B2 | Setup promises a GPT-2 download, but loads use local_files_only | CONFIRMED — learner blocker | M:81 "Downloads GPT-2 Small"; M:1777,1786, ccs_native.py:17,21 local_files_only=True, pinned revision; no download anywhere -> OSError on fresh machine/Colab | C |

### 11.6 Feature manifolds

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 11.6-S | Weekday ring: 13/14 neighbours, random cluster 4/14 | CONFIRMED | M:1180 "0.93 ... 13 of 14"; M:1208 random 0.286 (=4/14) | - |
| 11.6-1 | Random cluster fires on 189,337 tokens vs 2,783 for weekday cluster | CONFIRMED | M:918-920 output; page admits it (M:927 "almost a fifth of all tokens") | D |
| 11.6-2 | Intro gives the ring/blob and latitude/longitude results before the predictions | CONFIRMED | M:43-47 (ring, blob), M:49-50 (R2 0.73/0.68) precede M:980 and M:1453 predictions | T |
| 11.6-3 | Min binned MI over 36 rotations is not proof "no rotation" makes independent; mixture untested | CONFIRMED (partly) | U/M:1077 n_angles=36, bins=12; M:1180 states absolute "no rotation"; M:1036 does disclose that mixture half is unimplemented | T |
| 11.6-4 | Ridge lambda chosen on fold 0, which is also scored in reported CV; best layer chosen on same scores | CONFIRMED | U:225-252 `choose_lambda` uses group_folds(...,seed=0)==0; M:1465 `city_folds` same seed so fold 0 is a test fold; M:1475 BEST = argmax of reported r2 | C |
| 11.6-B1 | Country-mean coordinate is not an upper bound on lookup accuracy (6,644 vs 6,645) | CONFIRMED | Replay geo116.py: country-centre 6644/9750 (0.6814); same lookup with random tie-breaks gives 6629-6650 (6650 > 6644). M:1745-1751 says "best any pure lookup could do" | T |
| 11.6-B2 | Within-country SE (0.012) assumes independent city outcomes despite shared neighbour graphs | CONFIRMED (partly) | M:1817-1819: sqrt(.126*.874/821)=0.0116 matches independent Bernoulli; NN outcomes within a country are dependent; magnitude of the effect not measured | T |

## Not adjudicated

**Taste-only claims (not adjudicated):** I did not judge the scores, the "Figure / Signature" ratings or the "Best upgrade / Best change" proposals in any of the 24 lessons (8.1–8.8, 9.1–9.7, 10.1–10.3, 11.1–11.6). The same goes for these framing remarks:
- **Chapter 8:** 8.2-1's call for a more discriminating intervention and 8.4's buried-opportunity framing.
- **Chapters 10 and 11:** the 10.1 basis-rotation probe (not re-run), 11.1-4 (QR worked example), and 11.2-3's proposed new Q5.

**Not checked:** the g3 claim that corruption names are inconsistent (8.1 `ABC` vs 8.2 `s2`/`abc`). It is terminology only.

**Ignored:** the reviews' statements about their own process (PNG matching, inability to reach GitHub).
