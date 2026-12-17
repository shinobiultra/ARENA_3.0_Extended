# Verified: Chapter 6 claims (review_g2.md lines 27-118)

Repo snapshot: .../.claude/worktrees/astra-b28 (2faf8358). Masters: infrastructure/chapters/chapter6_sparse_feature_methods/master_6_N.py (abbrev. `m6N`). Notebooks: chapter6_sparse_feature_methods/exercises/part*/ *_solutions.ipynb (abbrev. `nb6N`). Scorer: infrastructure/extension/learner/quiz.py (`quiz.py`).
Fix class: T = text only; C = code change, lesson needs fresh-kernel re-run; D = design decision.

### 6.1 SAE Variants
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 6.1-F | Ten-seed medians: Gated MSE 0.000527 / 4.6 recovered; TopK 0.019089 / 7.5; 36x error ratio | CONFIRMED | nb61 cell 44 table: 0.000527/4.6, 0.019089/7.5; ratio 36.2 | - |
| 6.1-P1 | Steering is exactly 0.75 cos(theta); orthogonal control scores zero; Gated removes more projection than TopK | CONFIRMED | m61:1215-1233 code; nb61 cell 60: steer 0.463/0.698 vs cos 0.617/0.931, control 0.0; ablate Gated 1.024 > TopK 0.895 | D |
| 6.1-P2 | Gated uses independent gate/magnitude matrices, unlike the tied Gated learners built in 1.5.4 | CONFIRMED | utils.py SAE: separate W_enc and W_gate; master_1_5_4.py:~3937 `W_mag = r_mag.exp() * W_gate` (tied). Lesson text (m61:540) doesn't flag the difference | T |
| 6.1-P3 | Untrained control picks 32 of 6,144 data-derived directions per input, adds the mean; 65% recovery oversold | CONFIRMED | m61:1570 `utils.SAE("topk", x_train, 6144, k=32)`: rows = random centred activations, b_dec = mean; m61:1601 "any 32 directions drawn from the data keep a lot". Whether "oversold" is judgment | T (or D if controls added) |
| 6.1-P4 | Q1 repeats earlier k=1 experiment; printed recovery of two equals quiz's five-seed median | CONFIRMED | m61:1134 "TopK with k=1 recovers only 2"; m61:1829 per-seed 2,1,2,4,6, median 2 (key b "2 or 3") | D |
| 6.1-C1 | CE averages 7 batch means equally for 400 windows; last 16 get 4x per-window weight | CONFIRMED | m61:1358 400 windows, batch_size 64 -> 6x64+16; `t.stack(losses).mean()` (m61:1485); m61:1453 says "all batches have the same size here" (false). 64/16 = 4 | C (weight by batch size; numbers shift slightly; quiz keys need re-check) |
| 6.1-C2 | GPT-2 activation width is 768, not 6,144 (m61:217, 1520) | CONFIRMED (partly) | m61:217 "6,144 numbers in this lesson's real model" is wrong (gpt2-small d_model 768). m61:1520 is correct (dictionary width 6,144 = 8x model width) | T |
| 6.1-C3 | BatchTopK reaches L0 33.2 at evaluation despite "exact-32" claim | CONFIRMED (partly) | m61:1595 BatchTopK 33.2; m61:1596 "TopK and BatchTopK landed on L0 = 32 by construction". Eval uses learned threshold (utils.py), so 32 holds only per training batch | T |
| 6.1-C4 | Bernoulli(.01) excess kurtosis is 95.01, not 92 | CONFIRMED | m61:2034 says 92; (1-6p(1-p))/(p(1-p)) at p=.01 = 95.0101 (python) | T |

### 6.2 Gemma Scope and Feature Steering
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 6.2-P1 | Target words and matched controls are supplied; learner mostly writes a coefficient loop | CONFIRMED (partly) | Target words come from the feature's own decoder logit lens (m62:1076-1079, 1162-1180), admitted in text ("we add the very direction that moves it"). "Learner mostly writes a loop" is judgment | D |
| 6.2-P2 | Ablation controls match density on neutral text but remove each feature's own activations; -0.353 vs -0.001 | CONFIRMED | m62:1294-1328: `ablation_effect(f)` uses technical_acts[..., f]; nb62 / m62 text: -0.353 vs -0.001 mean, range -0.008..+0.002; density matched on neutral_acts (m62:483) | D |
| 6.2-P3 | Quiz Q4 duplicates Part 5's 38/40 and .969; copy those + answer c elsewhere earns 20.5/22 | CONFIRMED | m62:1516 and nb62 cell 79 print 38/40, 0.969 (Q4a yes, Q4b e). Built key Q1 d,Q2 c,Q3 c,Q4a yes,Q4b e,Q5 c; graded with quiz.py with answers (c,c,c,yes,e,c): 20.5/22 (Q1 c gets half of 3 = 1.5) | D |
| 6.2-P4 | Rescaled-detector transfer cannot show when the feature arose; base-SAE row's .500 AUC alone doesn't show it never fires | CONFIRMED | nb62 cell 79 prints only "closest decoder row 13612 (cosine 0.60); held-out AUC 0.500"; no firing count printed, yet m62:1519 says "never fires on these prompts" | T |
| 6.2-C1 | AUC .904 counts ties as half; >=266/1,600 pairs tie at zero, so strict wins <=~82.1%, contradicting "90% of the time" | CONFIRMED | roc_auc m62:~633 counts ties .5; 33/40 technical fire, 2/40 narrative fire -> 7x38 = 266 zero-zero ties; .904 - 133/1600 = 0.821. m62:768 says "outscores ... 90% of the time" | T |
| 6.2-C2 | Logit-attribution scale uses layer-13 RMS, not the final pre-norm RMS | CONFIRMED (partly) | m62:1007 rms from `neutral_resid` = residual after LAYER 13 (utils.residuals, "without running the later layers"); m62:947 calls it "the residual stream's RMS, about 183". Lesson says layers after 13 are ignored, so defensible approximation, but the final norm sees a different vector | T |
| 6.2-C3 | Feature 475's base firing rate is .002, contradicting "none" | CONFIRMED | nb62 cell 77: "475: 0.382 -> 0.002"; m62:1482 "features 475 and 62 ... on none in the base" (62 is 0.000) | T |
| 6.2-C4 | Perplexity increase .2 -> 2.0 is tenfold, vs "each +100 about doubles" | CONFIRMED | m62:1811-1813: 0.2, 2.0, 5.3, 11.1; ratios 10x, 2.65x, 2.09x; "about doubles" holds only for last step | T |

### 6.3 Feature Splitting, Absorption and Dashboards
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 6.3-P1 | Absorption criterion is 40% of positive decoded contributions, not of the probe score; bias/negatives/error excluded; 112 unresolved; 12 examples | CONFIRMED | m63:853-858: `share = top_value / contributions.clamp(min=0).sum(...)`, probe score also has probe_b and residual error; m63:~930 prose says "carries at least 40% of their probe score"; 235 missed - 123 = 112; table built from `[:12]` (m63:910) | T |
| 6.3-P2 | Dashboard audit selects by decoder cosine to probe, then ablation_drop = mean coefficient x same decoder projection | CONFIRMED | m63:~1664 `ablation_drop` = ((acts[on]-edited)@probe_w).mean = mean code x (W_dec[j] @ probe_w); main chosen by decoder cosine with probe (m63:764-768); control drop 0.00 because cosine -0.002. No held-out behaviour test | D |
| 6.3-P3 | Splitting walk forces k=2 nearest children, discards parent-child edges, conflates firing counts with coverage | CONFIRMED | m63:1106-1127 `children(...).topk(k)`, `tree.append((width, found))` stores no edges; m63:1212 reads shrinking fire counts as coverage | D |
| 6.3-P4 | .82 vs .004 induction result uses the selection data; no fresh repeats | CONFIRMED | m63:1260-1270: candidates picked by second-minus-first mean on `rep_tokens`; m63:1465 reports 0.82 / 0.004 on those same tokens | D |
| 6.3-C1 | `pse` is 8th in "all start with s" list | CONFIRMED | nb63 cell 40: top words ['sling','sig','sr','sor','sensory','semic','supplementary','pse',...]; m63:788 "top words all start with s" | T |
| 6.3-C2 | `subsc` appears 16th though "whole-word list can't contain" fragments | CONFIRMED | nb63 cell 40: 'subsc' is 16th; m63:1785 says fragments such as `subsc` are impossible in the whole-word list | T |
| 6.3-C3 | Top-ten precision is 9/10 vs .764 across firings | CONFIRMED | Top 10 from nb63 cell 40: 9 start with s (`pse` doesn't); nb63 cell 86: precision 0.764 over 258 words. 9/10 is derived, not printed | T |
| 6.3-C4 | Head shares divide by positive head means and omit encoder bias | CONFIRMED | m63:1353-1356 `mean / mean.clamp(min=0).sum()`; head_preactivation_contributions (m63:1313) is einsum over z only, no b_enc | T |
| 6.3-C5 | Improved reconstruction across released widths asserted, not measured | CONFIRMED | m63:2177 "Wider dictionaries reconstruct better"; no reconstruction metric computed for the released width family (only the 2-feature toy, m63:249) | T |

### 6.4 Transcoders and Attribution Graphs
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 6.4-P1a | "Random" baseline is a fixed triple (3,1,2) recovering 9.375% | CONFIRMED | m64:1303 hard-coded `(3, 1, 2)`; reproduced faithfulness 0.09375 | D |
| 6.4-P1b | Exact average over all 20 triples is 50% | CONFIRMED | Enumerated all C(6,3) triples with toy weights: mean 0.5000 (range 0 to 1.0) | D |
| 6.4-P1c | Shuffled ranking (5,1,3) duplicates decoder-norm ranking; same three inactive features | CONFIRMED | m64:1304 vs reconstruction_only_ranking: norms [.45,3.03,.30,2.52,2.06,3.64] -> top3 = 5,1,3; acts for red square [.5,0,.5,0,.5,0], so 5,1,3 all inactive; faithfulness 0 | D |
| 6.4-P2 | "Matched sparsity" is matched k; actual L0 = 36.264/33.293/33.673 | CONFIRMED | nb64 cell 68 table L0 36.264 (SAE), 33.293 (TC), 33.673 (skip); m64:1480 "sparsity is matched by construction"; k=64: 68.6/65.8/66.3 | T (or C if recalibrated) |
| 6.4-P3a | Virtual-weight rank correlation prints before its prediction question | CONFIRMED | m64:2217-2231 code cell prints "rank correlation, prediction vs measurement"; the "Make a prediction first" markdown follows it (m64:~2233) | T |
| 6.4-P3b | Opener answers later predictions | CONFIRMED | m64:68-79 states 1.60, +2.50 x2, -3.75, 1.25, and 57.9/41.2/52.2%, answering m64:503 and m64:694 predictions and the Part 4 ordering | T |
| 6.4-P4 | Q1 and Q2 produce the same retained activation vector | CONFIRMED | Q1 keep [0,2] and Q2 ablate [4] both give acts [.5,0,.5,0,0,0], score 0.35; Q1 faithfulness .21875 = 1-(1.6-.35)/1.6 | D |
| 6.4-P5 | Syllabus promises interpretability; lesson leaves it unmeasured | CONFIRMED | syllabus.yaml:~220 brief "measure replacement fidelity and interpretability"; m64:2854 "We measured fit, not interpretability" | T |
| 6.4-C1 | CE averages batch means over 300 windows, overweighting final 44 by 64/44 | CONFIRMED | m64:1545 300 windows; m64:1811-1816 `t.stack(losses).mean()`, batch 64 -> 4x64+44 | C |
| 6.4-C2 | FVU reverses top two methods: .373 beats .379 | CONFIRMED | m64:1909 "ordering SAE > skip > TC ... variance unexplained says the same: 0.379 SAE, 0.373 skip, 0.432 TC"; nb64 cell 68: FVU sae .379, skip .373 (lower = better) | T |
| 6.4-C3 | Red-circle graph is titled "red square" | CONFIRMED | m64:856 hard-coded `set_title("Recovered graph for red square")`; playground default is red circle (m64:1387-1388) | C (title; only figure re-render) |
| 6.4-C4a | Q5 says "switch the skip path off" while retaining only that path | CONFIRMED | m64:2478-2484: "switch the skip path off by evaluating ... through `x @ W_skip` alone" (diff keeps only skip) | T |
| 6.4-C4b | .401 variance ratio is not an additive explained share (covariance) | CONFIRMED (partly) | m64:2594 "carries 40.1% of the variance of the full output" = var ratio; additivity caveat is mathematically right, prose already says "variance is not loss" | T |
| 6.4-F | Virtual-weight check: 19/20 vs 8/20 shuffled | CONFIRMED | m64:2270 "95% of prompts, against 40%" | - |

### 6.5 Crosscoders and Model Diffing
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 6.5-P1 | Planted difference uses three features; AUC predicts the binary group; ablation reads only B's projection, A's feature-3 decoder is zero | CONFIRMED | m65:340-345 deltas = 1.6 z3 - 0.75 z2 + 0.12 z1; AUC vs `labels`; m65:1165 behaviour_readout; decoders[0,3] never set (zeros, m65:326-335); 1.398 -> 0.034 at m65:1226. "Wrong target" severity is judgment | D |
| 6.5-P2 | Decoupling test classes a perfectly shared latent as decoupled | CONFIRMED | Simulated single shared latent, identical decoders, exact reconstruction, with solutions.py latent_scaling logic: rec_ratio 1.0, err_ratio 0.0 -> counted by `n_decouple` (m65:1763). Test never checks that another latent covers it | D |
| 6.5-P3a | Q4 leaks its answer: exact three values appear in the answer cell | CONFIRMED | m65:2052 `Q4_RUNS = {layer 6: 0.2192, layer 12: 0.2684, layer 18: 0.2602}` sits in the learner's `my_answers` cell; also present in exercises notebook (1 hit) | T |
| 6.5-P3b | Grading Q4 raises `KeyError: 'layer 12'`, even for the correct key | CONFIRMED | Ran quiz.py with the master key: `Quiz.score` with Q4 = key_text "LAYER 6 < LAYER 18 = LAYER 12", or "layer 6 < layer 18 = layer 12": KeyError 'layer 12' (every Ranking answer crashes). Cause: `from_values` sets `_order` with raw labels but `grade` looks up uppercase space-free labels | C-like tool fix (quiz.py) or T (use labels A/B/C) |
| 6.5-P3c | Q4 awards three of four advertised points | CONFIRMED | Ranking.out_of = 3 pairs (`_order` has 3 entries); lesson header m65:2004 "4 points"; total 15 not 16 | T |
| 6.5-P4 | SVD baseline mixes leading direction of B-A (AUC) with rank-4 SVD of concatenated activations (MSE, ownership) | CONFIRMED | m65:1090 svd_scores uses `delta_directions[0]` of B-A; svd_reconstruction_mse(rank=4) m65:1031-1043 on flatten(1); ratios from concatenated SVD m65:1096 | D |
| 6.5-P5a | Held-out data select the latent and evaluate it | CONFIRMED | m65:855 `match_planted_features(z_heldout, true_latents[heldout_idx])` picks `target_latent`; AUC/ablation then scored on same held-out (m65:1086, 1226). Selection uses planted truth, not behaviour labels, but is still same data | D |
| 6.5-P5b | `signed_auc` picks orientation on evaluation labels, biasing shuffled score upward | CONFIRMED | utils.py:51-54 `max(auc, 1-auc)`; shuffled control 0.538 (m65:~1148 text) is >= 0.5 by construction | C (changes the printed table) or T |
| 6.5-F | Middle-98% widths .027 (base/chat) and .023 (base/base) | CONFIRMED | m65:1540 width 0.027; m65:1637 width 0.023 | - |

## Summary lines

Blockers: 6.5 Q4 crash (`KeyError: 'layer 12'` for ANY Ranking answer, correct key included, quiz.py Ranking.from_values with labels containing spaces/lowercase; reproduced). No other crash/import/undefined-name blockers found in 6.1-6.4.

Taste-only claims in: 6.1 (Figure, Change), 6.2 (Figure, Change), 6.3 (Figure, Change), 6.4 (Figure, Change), 6.5 (Figure, Change); also judgment sub-parts of 6.1-P3, 6.2-P1, 6.5-P1 severity noted above.
