### 0.6 How to Know When an Interpretability Result Is Fake
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 0.6-B1 | Summary's rule "pieces do nothing alone, sum works = illusion" is wrong in general (y=h0*h1) | CONFIRMED | master_0_6.py:1886 states it as a rule; the multiplicative counterexample is valid: both single patches fail, joint succeeds, both components used | T |
| 0.6-B2 | Selectivity overinterpreted: control-task success does not show the real-task probe uses word identity | UNCLEAR (judgment) | master_0_6.py:1068-1076, 1367-1370 do conclude "a large part ... is the identity of the word"; standard Hewitt-Liang reading; strength is judgment | T |
| 0.6-B3 | Probe removes 0.13% of residual norm, diff-of-means 1.11%; no variance-matched null in core | CONFIRMED | master_0_6.py:1678/1713: "probe 0.0013, difference of means 0.0111"; lesson itself admits the confound (1719, 2435) | D |
| 0.6-B4 | Stability uses overlapping random 70% splits (~70% shared); random-vector comparison is easy | CONFIRMED | master_0_6.py:1390-1394 `document_split(doc_ids, 0.7, seed)` x5; expected overlap 0.7*0.7=0.49 of docs = 70% of each train set | C |
| 0.6-B5a | Intro gives the selection, capitalisation and ablation results | CONFIRMED | master_0_6.py:51-56: d=1.06/1.17/0.82/0.06, 0.008 vs 0.048, 99.9% capital | T |
| 0.6-B5b | Q1 (layer 9) answer already in the printed sweep | CONFIRMED | master_0_6.py:594 sweep prints 0.721 at layer 9 (interval c = key c); Q1 only adds 3-seed averaging | D |
| 0.6-B5c | Always `d` earns 13.5/17 interval points | CONFIRMED | quiz.py same_letter_baseline on key (c3,c4,d5,d5): d=13.5/17 | D |

### 0.7 Foundations Toolkit
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 0.7-B1 | Parts advertised as standalone, but Part 3 signature cell needs Part 1's `lens_kl`, `compression` | CONFIRMED | master_0_7.py:58 "Each part stands alone"/587 "skip to Part 3"; 1496-1497 uses lens_kl (def 480), compression (def 282); one notebook -> NameError if Part 1 skipped | D |
| 0.7-B2 | Learner's t-SNE conditional-probability exercise does not drive the rendered maps (sklearn does) | CONFIRMED | master_0_7.py:1196 `conditional_neighbour_probs` exercise; maps from `sklearn TSNE(...)` at 1111, 1487 | D |
| 0.7-B3a | "Features >= examples -> express anything" needs full rank | CONFIRMED | master_0_7.py:1931 states it unconditionally; duplicate rows are a valid counterexample | T |
| 0.7-B3b | Summary overgeneralises ridge's failure to stop memorising | UNCLEAR (judgment) | master_0_7.py:1933 extrapolates from one 150x100 run; wording, not a numeric error | T |
| 0.7-B4a | 1.06 bits/byte does not show "most tokens cost a fraction of a bit" | CONFIRMED | master_0_7.py:304 1.06 bits/byte; ~4 bytes/token ≈ 4 bits/token average; "fraction of a bit" (307) unsupported | T |
| 0.7-B4b | "Compresses ... random text not at all" ignores 4-bit entropy of 8-bit hex bytes | CONFIRMED | master_0_7.py:565 summary; 305 shows 4.11 bits/byte vs 8 raw, i.e. ~2x compression; help text (308) itself notes the 4-bit floor | T |
| 0.7-B5a | Intro answers the KL-ranking and t-SNE distortion predictions | CONFIRMED | master_0_7.py:48-49 give 1.54 vs 1.04, 0.12 vs 1.43, ratios 0.99 and 1.00 | T |
| 0.7-B5b | Hard Q4 (d = n) answered by Part 4 summary | CONFIRMED | master_0_7.py:1931 "When features reach examples ... fits any labels"; Q4 at 2641-2656 asks that case (key e) | D |

### 1.6 Running Models Locally
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 1.6-B1 | fp32-repeat control's top-1 and KL are hardcoded 1.0/0.0; repeat logits discarded | CONFIRMED | master_1_6.py:1640 `again, _ = utils.run_gemma(...)`; 1660 `table.loc["fp32 again"] = [1.0, 0.0, ...]` | C |
| 1.6-B2 | Q5 changes prompts (63-token windows vs random 512), positions (all vs last) and precision together | CONFIRMED | lesson: 1261 `randint(...,(8,512))`, `logits_to_keep=1`; Q5 solution 2321-2327 uses set_a windows and full `.logits[0]`; Q5 diff (2100-2104) shows only dtype | C |
| 1.6-B3 | Intro states masks explain the memory gap as fact; text admits masks never inspected | CONFIRMED | master_1_6.py:40-41 "The gap is a pair of attention masks"; 606 "(we haven't opened the masks ...)" | T |
| 1.6-B4 | Overlap 79.3% / correlation 0.913 cannot separate rank fragility from feature loss | CONFIRMED (numbers; rest pedagogy) | master_1_6.py:1712-1716 prints both; no per-token example exists | D |
| 1.6-B5a | Q1 (0.180 GB) and Q2 (1.185 GB) already printed | CONFIRMED | master_1_6.py:583 KV 0.180 at bf16 8,192 x4; 1591 4-bit peak 1.185 (Q2 at 2049-2063) | D |
| 1.6-B5b | Always `c` earns 9.5/11 | CONFIRMED | quiz.py same_letter_baseline on key (c2,c3,d3,c3) = 9.5/11 | D |

### Cross-lesson quiz baselines (both reviews)
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| Q-g1 | Constant-letter table for 0.6–5.9; `c` everywhere = 102/161 (63.4%) | CONFIRMED | Hand-verified 0.6 (d 13.5/17) and 1.6 (c 9.5/11) with quiz.py; a script that parses every master's Quiz key reproduces all 12 rows and 102/161 exactly | D |
| Q-g2 | Constant-letter table for 6.1–7.6; `c` everywhere = 103.5/139 (74.5%) | CONFIRMED | Same script reproduces all 11 rows (e.g. 6.3 d 7/8, 7.3 d 8.5/10) and 103.5/139 | D |
| Q-sub | `Interval.grade("cd"/"bc")` full credit via substring membership | ALREADY FIXED | Present in snapshot quiz.py:68 (`answer not in OPTIONS`); fixed on live branch | - |
| Q-g2-dates | Saved notebooks predate the scorer's printed constant-letter line | UNCLEAR | Not checked; it does not affect correctness | - |
