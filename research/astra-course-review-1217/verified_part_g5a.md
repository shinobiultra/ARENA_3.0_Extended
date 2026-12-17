# Verification of review_g5.md, lessons 12.1 to 12.4

Snapshot: .claude/worktrees/astra-b28 @ 2faf8358. Paths: `P12.N:line` = learner page line; `utilsN` = chapter12_vlm_interpretability/exercises/<part>/utils.py.
Fix codes: T = text-only; C = code fix changing outputs (fresh-kernel re-run); D = design decision.
Scratch replays: /tmp/claude-1000/s/957641413052/scratchpad/verify/{w,c,m,s}.py

## 12.1 — CLIP and SigLIP from Scratch

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.1-B1 | A whole row cannot shift freely in symmetric CLIP; shifting changes the column loss | CONFIRMED | P12.1:295-302 defines column softmax over S_ij; shifting row i alters every column denominator. Text at P12.1:3963-3965, 4007 says "free" | T |
| 12.1-B2 | Exactly constant matrix gives 1/120 both ways under argmax, contradicting 0.000/0.017 and "single constant" | CONFIRMED | P12.1:1535-1538: any single argmax index gives 1/120 (120 unique classes); output shows 0.000/0.017 (nb cell 92), so not exactly constant; "single constant" at P12.1:1834 is approximate | T |
| 12.1-B3 | 98.3% is individual comparisons; both images succeed on 96.7% of pairs | CONFIRMED | nb cell 190: pair_accuracy 0.983, same_caption_for_both 0.033 gives both-right = 0.983-0.0165 = 0.967; P12.1:3663 words it as "of held-out pairs" | T |
| 12.1-B4 | Hard-negative formula needs u_i·v_j^neg for an N×2N matrix | CONFIRMED | P12.1:4131-4137: appended block is indexed by i only (N×1), so S' is N×(N+1), not N×2N as written | T |
| 12.1-L1 | Binding experiment solvable without binding: caption order always matches left-right location | CONFIRMED (facts) | P12.1:3599-3616 captions are `a {c1} {s1} and a {c2} {s2}`; `utils.py:85-93` places first object at cx=9 (left), second at 23. Swap test needs only first colour vs left colour. "Binding" reading is judgment | D |
| 12.1-L2 | Bias experiment also changes scale 10 to 14.3; 0.958 vs 0.183 not attributable to bias alone | CONFIRMED | P12.1:1917-1927: paper init scale 10/bias -10 vs `scale_init=1/0.07, bias_init=0.0`; no bias-0-at-scale-10 run; output P12.1:1954-1957 | C |
| 12.1-L3 | Permutation explanation claims zero unseen successes; code reports only 94/120 overall | CONFIRMED | P12.1:1900-1911 asserts "none of the 24 held-out"; nb cell 98 prints only 0.000 and 0.783 (=94/120), no strata | T (soften) or C (compute strata) |
| 12.1-L4 | Q4 calls D "broken" before Q2 ranking; quiz intro supplies the collapse loss | CONFIRMED | P12.1:3842 title "Where does the broken run end up?" vs Q2 key `D < C < A = B` (P12.1:3887); intro P12.1:3741-3743 gives 4.159 and 5.151; Q4 key d = 4.5 to 5.5 contains 5.151 | T |

## 12.2 — CLIP Features, SAEs and Typographic Attacks

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.2-B1 | "120 non-COCO words" are 109 and include `bottle`; seed-0 replay: 17 train cards, 3 eval targets | CONFIRMED | `utils2.py:183-191` TRAIN_WORDS = 109 words; `bottle` (also `glove`) in COCO names. Replay: 17 written bottle cards in 600 pool photos (seed 0); eval split wrong==bottle = 3 (COCO json cached) | C (clean word list, retrain SAE) or T (state 109, drop "none is a class") |
| 12.2-B2 | Head 8.4 is one block after the SAE readout | CONFIRMED | P12.2:583 LAYER=8 = residual after 8th block; P12.2:1296 head edits use block `layer` counted from 0, so head 8.x is the 9th block, reading the SAE residual. Page P12.2:1401 says it is "in the layer our SAE reads" | T |
| 12.2-B3 | Q4 reverses seed-1 and seed-2 counts | CONFIRMED | Output P12.2:1990 `{0: 10, 1: 12, 2: 11}`; reveal P12.2:1902 says "11 and 12 with seeds 1 and 2" | T |
| 12.2-L1 | Sweep omits true-class accuracy on attacked images | CONFIRMED | P12.2:1570-1578 eval_sets = attack (vs written word), clean, reading only; no true-class-on-attacked metric | C |
| 12.2-L2 | Every word is compared against the blank card sized for `refrigerator`; no non-letter stroke control | CONFIRMED | P12.2:1125 `card_patch_codes(..., words[0], blank=True)` (words[0]='refrigerator', P12.2:1169); card width from textbbox of `word` (P12.2:279-280) | C |
| 12.2-L3 | Random live features need only have fired once; random heads not layer-matched | CONFIRMED | P12.2:897-901 `alive \|= (z>0).any(0)`; P12.2:1579-1586 draws from alive set and `randperm(n_layers*n_heads)` over all layers; no activation-magnitude matching | C |
| 12.2-L4 | All-c earns 10/13; Q3 mostly tests repeating CLIP's ordering | NOT ADJUDICATED | Constant-letter baseline pre-verified by caller; Q3 remark is judgment | — |

## 12.3 — Build a Mini VLM on SigLIP and GPT-2

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.3-B1 | Skipping optional reproduction cell leaves `count_ids` undefined in quiz key cell | CONFIRMED (learner blocker) | `count_ids =` defined only at P12.3:4297 (try-it-yourself cell, exercises nb cell 196); key cell P12.3:4353-4354 uses it (nb cell 198); page says "You don't need to run it" | T (define `count_ids` in key cell; outputs unchanged) |
| 12.3-B2 | Removing the question costs most on count (0.555) vs colour (0.531) | CONFIRMED | P12.3:1894-1895: 0.999-0.444=0.555, 1.000-0.469=0.531, shape 0.453, vert 0.275, horiz 0.224. Count has target-blind oracle 1.0 (needs no target), contradicting "most on kinds that need a target" | T |
| 12.3-B3 | 0.161 "image-blind ceiling" is a training-majority estimate; blank image reaches 0.186 | CONFIRMED | P12.3:23-24 "best any model could do ... 16%"; P12.3:400-402 "no model that ignores the image can beat this"; table P12.3:1601 blank 0.186 colour (also 0.332 shape, 0.512, 0.509 vs 0.326/0.488/0.491 constants) | T |
| 12.3-L1 | Background control contaminated: 49/428 sampled tokens touch a shape, 23 the target | CONFIRMED | Exact replay (`pairs(100, seed=7)`, `token_set_masks seed=1`): 428 tokens, 49 touch any shape, 23 touch target. `utils3.py:121-129` threshold 0.2; P12.3:2175 says "no object touches" | C |
| 12.3-L2 | Qwen generates `' orange'` but exercise asserts no leading space and scores bare tokens | CONFIRMED (facts) | P12.3:3611 saved output `-> ' orange'`; P12.3:3629 "no leading space", P12.3:3668 uses `encode(c)[0]`. Bare ids still give 100% true-image accuracy (nb cell 165), so scoring works; effect of ignoring the spaced variant is unmeasured | C or D |
| 12.3-L3 | Q3 gives its exact answer twice as example syntax | CONFIRMED | P12.3:4165 "for example `S < L = J`", P12.3:4199 `# e.g. "S < L = J"`; key P12.3:4222 `Ranking("S < L = J")` | T |
| 12.3-L4 | Shape recovery 0.80 to 0.15 shows lost sufficiency, not where info went | CONFIRMED (facts) | P12.3:4271-4276 numbers as stated; page already concedes "we haven't measured where". Suggested joint patching is design | D |
| 12.3-L5 | Four-object explanation "fixed output vocabulary" overreaches; GPT-2 can emit `four`; 0/500 | CONFIRMED (facts) | P12.3:4245-4249: 487 `three`, 13 `two`, 0 `four`, 0/500 correct; forced-choice candidates include ` four` (P12.3:4297); "fixed set of outputs" wording at P12.3:4249 is judgment | T |

## 12.4 — Visual Token Flow in Real VLMs

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.4-B1 | `readers.png` contradicts interpretation: logit lens ≈0.63 at layer 35 vs contextual 0.43; layer 32 not best | CONFIRMED | Read media/readers.png: logit lens 0.63 at 35, 0.48 at 32; contextual 0.43 at 35, 0.57 at 32. P12.4:1652-1656 "contextual highest at every layer"; P12.4:1680 "lens at layer 32 reads best" | T (or C if lens layer moves to 35) |
| 12.4-B2 | `clean_margin > corrupt_margin` admits negative clean margins, contrary to stated filter | CONFIRMED | P12.4:1121 `valid = clean_margin > corrupt_margin`; P12.4:1063-1064 says drop pairs where model does not prefer the clean colour | C |
| 12.4-B3 | Q4's displayed call gives mean 1.189; key computes median 0.906 | CONFIRMED | P12.4:1130 `.mean()`; Q4 diff P12.4:1983-1985 comment "# median"; key output P12.4:2234 "median 0.906 ... mean 1.189". Both fall in bin e, so key letter unaffected | T |
| 12.4-L1 | Near-zero question recovery cannot establish a direct image-to-answer route; edges not knocked out separately | CONFIRMED (facts) | `knockout_curve` blocks all `text` positions jointly (P12.4:914, 967); P12.4:1193-1202 asserts "last position reads the colour straight from the image tokens". Inference strength is judgment | D |
| 12.4-L2 | Batch-minimum subsampling drops cells: all 25 square targets lose 4/16 (Qwen) and 24/128 (LLaVA) | CONFIRMED | Exact replay (`make_scene_pairs(64, seed=0)`, Qwen 12×12 batch 32, LLaVA 27×27+27×28 batch 8): 25 squares (16→12) and (128→104); 39 circles unaffected | C |
| 12.4-L3 | Opener gives crossover layer, both recoveries and the explanation before the prediction | CONFIRMED | P12.4:25-29: layer 31, 0.49 and 0.48, "move skips the relay: question never carries more than 0.08"; prediction asked at P12.4:1142-1145 | T |
| 12.4-L4a | Q1 "below 8" answer unreachable because sweep starts at 8 | CONFIRMED | P12.4:1918-1924 option a "below 8"; sweep `range(8, llava.n_layers)` (P12.4:2147) | T |
| 12.4-L4b | All-d earns 9/11 | NOT ADJUDICATED | Constant-letter baseline pre-verified by caller | — |

Taste/signature-only claims not adjudicated: 12.1, 12.2, 12.3, 12.4 ("Signature" paragraphs, scores, redesign suggestions); 12.2-L4 (Q3 "repeats CLIP ordering").
