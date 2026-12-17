# Verified review claims, group 6a (14.1, 14.2, 14.5, 15.1-15.5)

Snapshot astra-b28 @2faf8358. Paths are relative to infrastructure/chapters/<chapter> unless noted. Fix: T = text only, C = code change needing fresh-kernel re-run, D = design decision.

## 14.1 — I-JEPA from Scratch
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 14.1-B1 | (0.25,0.3) target scale gives 169 empty-context batches of 1,960 | CONFIRMED | CPU replay of multiblock_masks (seed 0, 10 epochs x 196 batches): 169 batches keep=0; 0 for (0.15,0.2) | C (clamp keep>=1 or warn) |
| 14.1-B2 | Plotted loss is training loss but described as test loss | CONFIRMED | master_14_1.py:1735 says measured on test pictures; train_ijepa:1777 history loss = train_one_epoch return | T |
| 14.1-B3 | Q5 advertises 5 points but awards 3 | CONFIRMED | master_14_1.py:2077 "5 points"; `Ranking("A = B = C")` at :2138 has no points; quiz.py:98 one point per pair, 3 pairs | T (heading to 3 points) |
| 14.1-L1 | Intro answers signature prediction (collapse diagnostic, accuracies) | CONFIRMED | master_14_1.py:64-66 gives 52.6/36.6/0.001; :1863-1865 table precedes/answers prediction | T |
| 14.1-L2 | Toy target centroids come from encoder seeing key and object; shape independence untested | CONFIRMED | master_14_1.py:1330-1334 centroids from target_encoder(patches) on full images | D |
| 14.1-L3 | Joint control zero-context loss rises .001 to .105 yet text says four bars don't differ | CONFIRMED | Table: joint zero-context 0.105 vs 0.001; reveal text "the control's don't [differ]" | T |
| 14.1-L4 | Q4 .532 to .496 attributed to quarter of signal; block count also changes context | CONFIRMED | master_14_1.py:1581 `context &= ~targets.any(dim=1)`; 4 blocks leave less context; reveal :2206 "quarter of the training signal" | T |

## 14.2 — V-JEPA and Video World Models
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 14.2-B1 | Batch-standardise `/(std+.001)` doesn't forbid collapse; constant embedding gives constant zero target | CONFIRMED | master_14_2.py:1092 `(z-z.mean(0))/(z.std(0)+1e-3)`; z const gives 0 target; text :1032, :1267 claims "forbids the shortcut ... by construction" | T |
| 14.2-B2 | Interactive control can overlap target tokens | CONFIRMED | master_14_2.py:2407 `t.randperm(2048)[:len(play_target)]`; run_permanence:2204-2207 excludes target tokens, this doesn't | C (code only, no saved output affected) |
| 14.2-B3 | Odd occlusion lengths include visible frames in first scored tubelet | CONFIRMED | Allowed 2-8 (:2072); tubelet_t=2; hidden=7 gives frames[0]=9, slice 9//2=4 covers visible frame 8 (:2388) | C |
| 14.2-B4 | Split audit omits scratch-train vs eval comparison | CONFIRMED | master_14_2.py:1191 audits only probe vs retrieval worlds; train_world seed 0 never audited. No collisions claimed currently | D |
| 14.2-L1 | Gallery bidirectional / mask differs from training, so losing to persistence is not "no dynamics" | CONFIRMED | master_14_2.py:1617 "a mask the model never trained on"; :1833-1834 bidirectional target encoder. Page already states both | T |
| 14.2-L2 | "What did each objective learn?" overstates released-model comparison | CONFIRMED | master_14_2.py:2323 title; :1870-1873 ViT-L/256px/width 1024 vs ViT-B/224px/width 768 | T |
| 14.2-L3 | Signature prediction follows actual answer in intro and tables | CONFIRMED | master_14_2.py:51-56 intro gives 0.47/0.46/0.28; :2002-2004 outputs precede prediction at :2005 | T |
| 14.2-L4 | Q4 changes speed along with occlusion duration | CONFIRMED | master_14_2.py:2178 `speed = (...)/(frames - hidden_frames)` varies with hidden_frames | T/D |
| 14.2-F1 | (figure) blank future 40.3% vs predictor 6.3% on seed 1 | CONFIRMED | nb output: seed 1 predictor 0.063, blank future 0.403 | — |

## 14.5 — Maze Transformers
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 14.5-B1 | Q1, Q3, Q4 reveal headings say (answer: a), but key and outputs give c, d, b | CONFIRMED | master_14_5.py:2013,2015,2016 keys c,d,b; reveal headings say "answer: a"; values 0.690 (c), 0.771 (d), 0.530 (b) fit keys | T |
| 14.5-B2 | Singleton transplant in Try It rolls onto itself, zero edit | CONFIRMED | master_14_5.py:1689 `donors = t.roll(rows, 7)`; try_edit builds 1-case context (:1824), roll of length-1 is identity so delta 0; docstring says "any of the edits above" | C (code, no saved output) |
| 14.5-B3 | Constrained edited playback uses original maze's legality mask | CONFIRMED | build_context:1654 puzzles = c[0] (original); rollout_model:844 `puzzle.maze.neighbours`; closed passage stays legal | C (saved outputs use constrain=False except :986 unedited) |
| 14.5-L1 | .588 called ceiling though token editing reaches .605 | CONFIRMED | master_14_5.py:1781 "0.588 ... That is the ceiling"; :1783 token edit 0.605 "as high as the ceiling" | T |
| 14.5-L2 | Identity-direction intervention mostly implemented for learner | NOT ADJUDICATED | pedagogy | — |
| 14.5-L3 | Attention-mass control changes matching-token count | CONFIRMED (mechanism) | master_14_5.py:1418-1420 wrong_neighbours uses next maze's neighbours; `isin` count differs; `continue` when none (:1338) | D |
| 14.5-L4 | Q4 compares 83 two-wall vs 400 one-wall cases; only 72 overlap | UNCLEAR | 400 cases in nb output; 83/72 not in any saved output, would need maze generation replay. Unpaired comparison itself is true (reveal :2132 vs 0.605) | T |
| 14.5-L5 | Opener reveals probe score; Q5 example equals key | CONFIRMED | master_14_5.py:51 gives 0.816 vs 0.684; :1968 and :1980 example `"A < B < C"`, key `Ranking("A < B < C")` at :2017 | T |

## 15.1 — LoRA and DoRA from Scratch
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 15.1-B1 | Shuffled-label train accuracy evaluated against clean labels | CONFIRMED | utils.py:92-96 shuffled_labels permutes only "labels", not "y"; record() scores data["train"] (clean) | T (label column "clean-label train acc") |
| 15.1-B2 | Two of three negator variants negate, contradicting "half"; 6 of 8 held-out items in train | CONFIRMED | utils.py:41-42 negators ("","not ","never "), OOD ("","hardly ","by no means "): 2/3 negated; train ITEMS[:6], ood ITEMS (8); master:442-444 "half", "items ... never trains on" | T (or C if data changed) |
| 15.1-B3 | Alpha x4 multiplies prefactor, but realised update not guaranteed 4x | UNCLEAR | Reveal text asserts "four times larger at every rank"; no update-norm output saved to check | T |
| 15.1-B4 | Zero intruders does not imply unchanged singular vectors/answers | CONFIRMED (wording) | master_15_1.py:1703 equates "changes neither ... singular vectors (0 intruder dimensions)"; intruder count is a thresholded statistic | T |
| 15.1-L1 | Random control effective rank 4.0 vs 1.4 trained, only rank 4 | CONFIRMED | nb out: same-norm random 4.0 vs random labels 1.4; LoRA r=4 mean eff. rank 1.4; random_update_like rank=4 (:1448) | D |
| 15.1-L2 | Needs worked 2x2 example for dW vs W_tuned singular directions | NOT ADJUDICATED | pedagogy | — |
| 15.1-L3 | DoRA correlations pool matrices and checkpoints, one seed, different LRs | CONFIRMED | master_15_1.py:1089-1091 each point one weight/checkpoint; LR dict :740 (3e-3 vs 1e-4); page already caveats it | T |
| 15.1-L4 | Hard Q4 is parameter-count substitution | NOT ADJUDICATED | pedagogy | — |

## 15.2 — LoRA, DoRA and Full Fine-Tuning
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 15.2-B1 | Exercise says run evaluation inside hook (recursion); solution evaluates outside | CONFIRMED | master_15_2.py:1262 "Inside the hook, run `evaluate_behavior`"; solution :1296-1300 registers hook, calls evaluate_behavior after, removes in finally | T |
| 15.2-B2 | Q5 promises both half-sample dots but plot slices away the first (4.130) | CONFIRMED | master_15_2.py:2098 `robustness.get(name,[])[1:]`; Q5 robustness = [first 10, last 10] (:2059); nb "all checks: 4.130, 4.811"; help text :1975 "two halves" | C (figure re-render only) |
| 15.2-L1 | Names perfectly predict label, even in unseen-name exercise | CONFIRMED | master_15_2.py:345 SUBJECTS split by label; :1576-1581 new_names also grouped by label | D |
| 15.2-L2 | Intro supplies effective ranks and ablation results before predictions | CONFIRMED | master_15_2.py:54-55 gives 1.40, 8.84, 0.94 to 0.72, -0.003; predictions at :993, :1404 | T |
| 15.2-L3 | Random unit direction removes less activation; Full FT starts at .998 prob | CONFIRMED | nb table: full FT target probability 0.998; ablation :1237 removes (h-h0).v v with unit v; random drop uses unit randn (:1431-1436), not norm-matched | D/C |
| 15.2-L4 | Explain uncentred drift SVD with tiny example | NOT ADJUDICATED | pedagogy | — |

## 15.3 — QLoRA from Scratch
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 15.3-B1 | Extra fp64 references omit bias, contaminating 20.41 term-ULP anomaly | CONFIRMED | master_15_3.py:2385-2395 `F.linear(inputs.double(), weight...)` no bias; fused path includes bias; 20.41 is h.0.attn.attention.out_proj (biased, :2435); parity_report:2335 includes bias | C |
| 15.3-B2 | Plotted .375 untrained baseline spans marker-removed, where .500 forced | CONFIRMED | part3_qlora_from_scratch/utils.py:416 `axhline(untrained_nf4["template_transfer"])` across all four metric groups; master:1123 marker removed forces 0.5 | C (figure re-render only) |
| 15.3-L1 | Parity page infers intermediate-rounding mechanism without simulating | CONFIRMED | master_15_3.py:2447-2452 asserts "error you get from rounding intermediate values"; no rounding-model simulation; page admits layer 0 unexplained | D/T |
| 15.3-L2 | Replay NLL measured on four prompts also used in training | CONFIRMED | master_15_3.py:1374 four fixed prompts in training; :2941-2942 admits it, but in a later bullet, not beside .024 vs 10.659 (:2081) | T |
| 15.3-L3 | Opening reveals outlier/accuracy outcomes; Q4 scaling explained earlier | CONFIRMED | master_15_3.py:63-67 gives 1.000, 0.492, 0.375, 0.049 to 0.272; :2469-2478 explains power-of-two scaling before quiz | T |
| 15.3-L4 | Storage audit needs worked byte calculation | NOT ADJUDICATED | pedagogy | — |

## 15.4 — LoRA Phase Transitions
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 15.4-B1 | Text says 100 generated tokens, default is 160 | CONFIRMED | master_15_4.py:1086 "up to 100 new tokens"; part4_lora_phase_transitions/utils.py:175 `max_new_tokens: int = 160`; no call overrides | T |
| 15.4-B2 | "24-block" sweep evaluates 12 | CONFIRMED | master_15_4.py:1984 "see all 24 blocks"; :1994 `range(0, 24, 2)` = 12 layers | T (or C: range(24)) |
| 15.4-B3 | Setting utils.SIGNOFF leaves bound defaults unchanged | CONFIRMED | master_15_4.py:811 `signoff=utils.SIGNOFF`, :1031, :1093 defaults bound at def; :1541 tells learner to set it then pass explicitly (partly acknowledged) | T |
| 15.4-L1 | Intro gives away transition; table precedes prediction | CONFIRMED | master_15_4.py:54-60 states 60-step zero then jump, ~25 nats; nb table (rows 75 -> 0.80) printed before prediction | T |
| 15.4-L2 | Forced likelihood uses original answer prefix, greedy follows own history | CONFIRMED (mechanism) | master_15_4.py:1031 habit_logprob scores teacher-forced base answers; generation :1213 free-running | T/D |
| 15.4-L3 | Removing early direction leaves norm 5.574 vs random 5.981; not matched | CONFIRMED | nb out: "remove u at step 15 5.574", "random direction 5.981" | D |
| 15.4-L4 | Constant d earns 5.5/8 | SKIPPED (baseline, verified by caller) | — | — |

## 15.5 — VLM LoRA
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 15.5-B1 | Half-swapped red/blue stay distinct; green/purple change under full swap; causal text wrong | CONFIRMED | chapter12 utils.py:31-37: red (215,40,40), blue (50,80,220). mix=.5 gives (128,40,128) and (135,80,135); full swap green (40,160,70) to (70,160,40), purple to (190,60,150) (master_15_5.py:776-782). Text :961, :2001, :2120 claims otherwise | T |
| 15.5-B2 | Always-blue guesser 386/2,118 = 18.2% exceeds "best blind" 16.7% | CONFIRMED | Confusion matrix row sums: blue 274+112=386 of 2118; master_15_5.py:699 "16%", :932 "image-blind chance 16.7%" | T |
| 15.5-B3 | Language LoRA changes image-position residuals (.381), text says not | CONFIRMED | nb table at layer 12: language LoRA image 0.381 (question 0.874); master_15_5.py:1837 "not the image positions" | T |
| 15.5-L1 | Mean of per-example recovery ratios; blank donors 1.18-1.90 | CONFIRMED | master_15_5.py:1786 `np.nanmean(margin_recovery(...))`; nb "image <- blank" rows 1.18...1.90 | T/D |
| 15.5-L2 | Equal steps compare 5,376 vs 18,432 params; one random draw | CONFIRMED | nb: 5,376 vs 18,432 trainable; +0.550 NLL for language LoRA; one random per arm | D |
| 15.5-L3 | Q3 evaluates only shifted accuracy | CONFIRMED | master_15_5.py:2191 q3_values from colour_accuracy on test_feats_shifted only; reveal :2110 reports only shifted | T/C |
| 15.5-L4 | Intro supplies headline answers; signature prediction followed by answer | CONFIRMED | master_15_5.py:47-54 gives 97.8/92.4, +0.00/+0.55; :1832-1837 prediction then "What you should see" | T |

Taste/signature-only claims not adjudicated: all "Best upgrade" and Figure-quality paragraphs (14.1, 14.2, 14.5, 15.1, 15.2, 15.3, 15.4, 15.5); 14.5-L2, 15.1-L2, 15.1-L4, 15.2-L4, 15.3-L4.
