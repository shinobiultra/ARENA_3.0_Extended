# Verification of Astra reviews g5 (12.1–13.3), g6 (14.1–19.3) and b28 correctness bugs (13.4–13.6)

Snapshot `.claude/worktrees/astra-b28` @ `2faf8358`, read-only; CPU replays only (scripts in `/tmp/claude-1000/s/957641413052/scratchpad/verify/`). Tables 12.1–13.1, 13.4–13.6 and 14.1–19.3 were checked by four Sonnet helpers; 13.2, 13.3, the quiz baselines and several spot checks (14.5 reveal headings, 12.6 `free_memory`, 13.5-B2) were checked by me.

**Summary.** 208 claims checked: **194 CONFIRMED** (some only on the facts, with a judgment remainder flagged "(facts)"), **1 REFUTED** (13.5-B2 — the softmax over concepts is stated at `master_13_5.py:1086`; only the wording at `:876` is loose), **2 UNCLEAR** (14.5-L4: the 83/72 case counts are not in any saved output; 15.1-B3: no saved update norms), **3 ALREADY FIXED** (13.2-B3, 13.3-B3, 13.4-B1: commented-out stubs from bare `#` lines), and 8 not adjudicated or skipped (taste, or constant-letter baselines). **Learner blockers, first:**
(1) **12.3-B1**: the quiz key cell uses `count_ids`, which only the optional "you don't need to run it" cell defines, so skipping that cell gives a NameError (T).
(2) **13.5-B4**: the Try-it cell invites editing `TRY_PROMPT`, but `words=["dog"]` is hard-coded, so `word_positions` raises ValueError (C).
(3) **12.6-B3**: a stray `return t.cat(outs)…` sits inside `free_memory()` (utils.py:52), so any call raises NameError. It is latent, because no lesson cell calls `.free()` (T).
(4) **13.1-B3**: the spec and test accept a 3-key schedule, but solution code later reads `schedule["T"]`. This is latent and crashes only when a spec-compliant schedule meets the solution code (T).
(5) **15.2-B1**: the exercise text says to run evaluation inside the hook, which would recurse. The solution does it correctly (T).
Fix classes across the confirmed rows: most are T. The C rows that need a re-run are concentrated in 12.1–12.6, 12.7-B2, 13.1, 13.2-B1/L4, 13.3-B2, 14.1-B1, 15.3-B1 and 19.3. Every constant-letter quiz baseline in the three reviews matches the shared scorer exactly.

## Constant-letter quiz baselines

Method: parsed every `Interval(...)` in each master's `quiz = Quiz({...})` key and ran the snapshot scorer's `Quiz.same_letter_baseline()` (`infrastructure/extension/learner/quiz.py`; the `bc` substring bug does not affect single letters). Script: `verify/baseline.py`. I computed all 29 lessons, not just two. **All 29 match the review tables** (g5 table, g6 table and the b28 per-lesson figures).

| Lesson | Keys | Best letter | Points | Share |
|---|---|---|---:|---:|
| 12.1 | c a d | d | 6/12 | 50% |
| 12.2 | d c d c | c | 10/13 | 77% |
| 12.3 | d a b | b | 8.5/15 | 57% |
| 12.4 | d d e d | d | 9/11 | 82% |
| 12.5 | e a d e | e | 8/13 | 62% |
| 12.6 | b c a d | c | 6/13 | 46% |
| 12.7 | c d d d | d | 12/13 | 92% |
| 13.1 | d c d c | c | 10/13 | 77% |
| 13.2 | b c b d | c | 7/11 | 64% |
| 13.3 | d e c b | c | 5.5/11 | 50% |
| 13.4 | d e b d | d | 6.5/11 | 59% |
| 13.5 | a e c | c | 4/9 | 44% |
| 13.6 | e d b c | c | 6/11 | 55% |
| 14.1 | a c a c | c | 10/17 | 59% |
| 14.2 | b e c a | b | 5/11 | 45% |
| 14.5 | c d b | c | 5/8 | 62% |
| 15.1 | d b c d | c | 7/11 | 64% |
| 15.2 | c c b d | c | 8/11 | 73% |
| 15.3 | c b e d a | d | 6.5/16 | 41% |
| 15.4 | e c d | d | 5.5/8 | 69% |
| 15.5 | e c b c | c | 7.5/11 | 68% |
| 16.1 | a d c b | c | 6/11 | 55% |
| 16.2 | b a d | a | 4/8 | 50% |
| 16.3 | c e a | a (all tie) | 3/9 | 33% |
| 17.1 | b e c | c | 6.5/12 | 54% |
| 18.1 | d d e d | d | 8.5/10 | 85% |
| 19.1 | c c e c | c | 7/10 | 70% |
| 19.2 | c b c c | c | 9/10 | 90% |
| 19.3 | c c c | c | 7/7 | 100% |

The derived claims also hold. g5 says "nine of ten reach at least half", and only 12.6 (46%) is below half. g6 says "13 of 16 fail below-half", and only 14.2, 15.3 and 16.3 are below half. Against AUTHORING.md:76 ("well under half"), 24 of 29 lessons are at or above 50%: every lesson except 12.6, 13.5, 14.2 and 15.3, which sit at 41–46%, and 16.3 at 33%. Fix class: D (rebalance edges), then C (re-run the key cells).

Fix classes: **T** = text-only, no re-execution; **C** = code fix that changes outputs, so the lesson needs a fresh-kernel re-run; **D** = needs a design decision. IDs: `-B` = review "Correctness" item, `-L` = review "Ranked/Learning problems" item. `P12.N:line` = learner page line; other paths are relative to the chapter's `infrastructure/chapters/` dir (masters) or `exercises/<part>/`.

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

## 12.5 — Object Hallucination and Modality Arbitration

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.5-B1 | Probe layer 36 picked by test AUROC; 77.9% covers 172 of 187 | CONFIRMED | P12.5:885,934 `PROBE_LAYER = argmax(probe_auroc)`, scored on `test_photos`; output "172 probed ... 0.779", "187 hallucinations" | C (select on val; re-run) |
| 12.5-B2 | VCD on margins differs from contrasting token logits before logsumexp | CONFIRMED | P12.5:1724,1797 `(1+a)*clean - a*noisy` on margins; utils margin_from_logits is logsumexp-per-group, nonlinear; page says "same formula" (P:372) | T (reword) or C |
| 12.5-B3 | 10 of 37 donor masks have fewer cells than matched controls | CONFIRMED | Replayed pool pairs (utils.py:531, P:1190-1245): 37 pairs, 10 with len(box_tokens) < control h*w cells (e.g. 54 vs 56) | C (or T: say "bounding rectangle") |
| 12.5-L1 | "Decoding loses nothing" unsupported; lens checks 12-30 only; no-prior +0.8 at 28 to -3.9 | CONFIRMED (facts) | P12.5:1666 `LENS_MID=range(12,31)`; lens table `+0.8 ... -3.9` no-prior row; 0.000 check is on hallucinated only. "Unsupported" is judgment | T |
| 12.5-L2 | "Image tokens no longer matter after ~15" vs knockout effects at 15-23 | CONFIRMED | P12.5:1290 text vs P:1070 knockout 15-23: -3.88 (present), +2.35 (absent co-occurring); text says "the same window the knockout found" | T |
| 12.5-L3 | History vs caption confounds speaker, wording, list context, turn count | CONFIRMED | P12.5:432-446: history = 3-turn chat listing all objects + false one; caption = one user sentence, no list | D |
| 12.5-L4 | Q3 transfer claim, but 174/250 popular and co-occurring pairs identical | CONFIRMED | pope125.py replay of pope_questions (P:284-292), test split n=1: `250 250 174` | D (analyse the changed 76) |
| 12.5-L5 | Head intervention supplied in utils.py:302-314 | CONFIRMED | utils.py:302-314 hook does `y = m + a*(y-m)` mean-replacement; whether learners should write it is design | D |

## 12.6 — Multimodal SAEs, Transcoders and Crosscoders

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.6-B1 | Positive margin means beating summed alternatives; 66% accuracy / 9% flips are majority-threshold stats | CONFIRMED | `class_margin` = logP(correct) - logsumexp(others) (P:1572); output "correct (margin above 0) on 0.66", "9% turn wrong" (P:1652,1667) | T |
| 12.6-B2 | Pooled variance denominator cannot guarantee equal weighting of streams | CONFIRMED (math) | P:1259-1261,1283 loss=(Ex+Ey)/(Vx+Vy) = variance-weighted mean of per-stream fractions; "keeps either stream from drowning" is overstated | T |
| 12.6-B3 | `free_memory()` references undefined `outs` | CONFIRMED (latent) | utils.py:50 `return t.cat(outs)...` is indented into free_memory (after line 42); NameError replayed. Called only from `VLM.free()` (line 310); no lesson/notebook calls `.free()` or `free_memory` | T (delete stray line; no output change). Not a lesson-path blocker |
| 12.6-B4 | Setup recommends 8 GB despite 14.2 GB executed peak | CONFIRMED (partial) | P12.6:29 says "at least 8 GB" and "peaks at about 14 GB"; output P:2067 "14.2 GB". Page discloses peak but minimum contradicts it | T |
| 12.6-L1 | Space-prefixed filter vs unspaced first-token margin; collisions; 7 labels can't be positive; 20/198 photos | CONFIRMED (21/200 vs 20/198 close) | tok.py (pinned tokenizer): car/carrot, bicycle/bottle/bowl, toilet/toaster identical ids = 7 labels (also bench/B, couch/cup share one token). main126.py: 21 of 200 eligible photos have those mains; run uses 198 (2 skipped), so 20 plausible | C |
| 12.6-L2 | Background runs short for 71/198; 41,238 vs 58,048 cells | CONFIRMED (exact) | ctrl126.py replay of `circuit_study` mask logic: `198 used, 71 short, 41238, 58048`; code slices background to len(inside) | C |
| 12.6-L3 | Attribution selects by gradient; 7% overlap counts features shared with any word | CONFIRMED (facts) | circuit_study picks `attribution.topk`; `crossmodal = study[..]["real"].values >= 0.3` where `real` is max over concepts (feature_views uses `.indices` as the concept); P:1667 "7%". Test design is judgment | D |
| 12.6-L4 | Training/selection/best-photo reuse photos; 60-patch threshold can admit a concept from one photo | CONFIRMED | nb cell 62: `inside_all[c].sum() >= 60` summed over all photos; image eval `image_eval = arange(0, N*729, 7)` (nb) shares photos with training; only text side holds out templates (P:277) | D |
| 12.6-L5 | Q3 supplies answer, compares different rows; Q4 changes train and eval populations | CONFIRMED | Q3 example "B < A = C" (P:1883) equals key (reveal "B < A = C", A 0.838 B 0.817 C 0.838); A,B use `rows22`, C uses `vision_x[:30_000]` though question says "same image tokens" (P:2000-2010); Q4 trains without train photos and evaluates on train photos only | T (new example) / D |

## 12.7 — Dense Vision Features, DINO and SAM

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 12.7-B1 | 20 test buses cover 37.83% vs reported all-photo 29.13%; landing on another bus is an upper bound | CONFIRMED | sam127.py: all-photo cover 0.2913, first 20 test buses 0.3783. P:910-912 says "lower bound" and chance "a third at most"; landing on object is necessary, not sufficient, for same part | T |
| 12.7-B2 | Random placement gives 55 feasible SAM controls; exhaustive translation 71/200 | CONFIRMED (exact) | sam127.py replay of `shifted_background` (rng 0) = 55; exhaustive = 71; random set is a subset | C |
| 12.7-B3 | Warp equation uses uncentred coordinates; code uses centred | CONFIRMED (notation) | P12.7:504-509: q defined centred, F(q) written with (x, y); code (P:565-572) uses centred c. Code is correct; equation overloads x,y | T |
| 12.7-L1 | "Ordinary token next to it" false; outliers predict colour better (0.179 vs 0.084) | CONFIRMED | P12.7:1198-1199 colour R2 0.179 vs 0.084; code P:1140 `tok[~out_mask]`, tokens sampled independently across photos (group_probe randperm); opener P:21-22 says "next to it" | T (or D: pair tokens) |
| 12.7-L2 | One translated control; Q4 compares donor IoU 0.217 on 55 vs clean/blurred on 200 | CONFIRMED | P12.7:1469-1493 table on 55 photos (0.217); Q4 reveal (P:1707) "0.689 ... far above the 0.22" from 200-photo run | C / T |
| 12.7-L3 | Opener gives 79/41/36 before prediction; earlier plots answer signature prediction | CONFIRMED | P12.7:25-27 gives 79%/41%/36% before the P:746 prediction; P:1222 prediction restates 79%; opener P:21 gives 0.77/0.43 before P:1154 prediction | T |
| 12.7-L4 | Figure-ground centroids fitted and scored on same patches; 0.5 null inadequate | CONFIRMED (facts) | P:456-470 solution: centroids from `proj[mask]`, `proj[~mask]`, scored on same rows; text "Chance is 0.5" (P:410). Null adequacy is statistical judgment | D |
| 12.7-L5 | Opener promises matching dog-head colours; PCA gallery has no dogs; dog_matches.png shows buses | CONFIRMED | sam127.py: first 6 test labels `bear, person, person, bus, bed, bus`; P:817 "two different dogs", P:894 `dog_matches.png`, output P:899 "from a bus's patches" | T (or C: choose dog) |

## 13.1 — Diffusion Models and Cross-Attention Attribution

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.1-B1 | IoU includes 54 cases, deletion 55, eligibility checked at different resolutions | CONFIRMED (mechanism read, count from outputs) | P13.1:1335 "54", P:1563 "55 colours"; utils.py:421 full-res `colour_mask ... >= MIN_MASK_FRACTION` vs score_daam uses `downsample_mask` 64x64 (utils.py:457-465). The 1-case difference not replayed (needs SD images) | C |
| 13.1-B2 | Function-word map aggregates all occurrences of "a"; deletion removes only the first | CONFIRMED | utils.py:317 `token_positions` returns every occurrence; P:1466 `words.remove(word)` first only; template has 3 "a" (utils.py:330) | C or T |
| 13.1-B3 | Three-key schedule passes its test but later requires `T` | CONFIRMED (mild; solution-path only) | P13.1:181 lists betas/alphas/alpha_bar; tests.py:29-41 never checks "T"; solution code `schedule["T"]` at P:333,655,725. utils.py has no `["T"]` use, so crash only if learner copies solution | T (add "T" to spec/test) |
| 13.1-B4 | 50-step grid is linear though explanation says most calls at low noise | CONFIRMED | P:725 `t.linspace(T, 0, steps+1)`; P:785 "low noise levels, where 50 steps spend most of their calls". Linear grid is uniform in t; with linear betas alpha_bar(250)~0.5, so most calls are at higher noise | T |
| 13.1-B5 | Fourteen duplicate solution dropdowns contain literal SOLUTION | CONFIRMED | P13.1:214-219 second dropdown body is `SOLUTION`; 14 such markdown cells in exercises notebook (python count) | T |
| 13.1-L1 | Deletion metric is net colour area; moving red elsewhere scores zero | CONFIRMED | P:1489-1517 `(before-after)/before` of colour_mask counts; P:1645 "the edit tells us the word acts there" | D |
| 13.1-L2 | "Exact object masks" are RGB-distance proxies, 158/200 retained | CONFIRMED | utils.py:68-79 `palette_pixels` nearest palette colour within tolerance 0.35; P:1015 "exact"; P:1074 "158 drew both objects" | T (rename) / D |
| 13.1-L3 | Predicting no change earns 13/13 interval points; opener answers function-word forecast | CONFIRMED | Key (P:1806-1816): Q1 d, Q2 c, Q4 d, Q5 c. Baseline values P:1686-1688: toy 0.67 (Q1 d), SD 0.44 (Q2 c, Q5 c), removal 75% (Q4 d) = 2+3+4+4 = 13. Q3 is a ranking. Opener P:17-18 gives 0.44/0.32/0.20 before P:1313 prediction | T/D |
| 13.1-L4 | Overlapping marginal CIs can't settle paired 0.524 vs 0.435; bootstrap paired differences | CONFIRMED (facts) | utils.py:490-505 `bootstrap_mean` per kind, no paired bootstrap; P:1335-1337 "intervals overlap, so we can't call it better"; rows are paired by (prompt, seed, slot) | C (add paired CI) |

## 13.2 — Denoising-Time Causal Patching

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.2-B1 | Table's "mean over steps 2-19" averages latent over 2–19 but controls over 3,5,…,19; unpaired | CONFIRMED | P13.2:1059 ODD_STEPS=1,3,…,19; :1095 vs :1098 both `mean[1:]` under one heading; :1129 "beats random by 0.07/0.31" compares different steps | C |
| 13.2-B2 | Q2 says recovery measured inside patched region; CLIP margin scores whole image | CONFIRMED | Reveal P13.2:1533 "measured in the region we patch"; `part2_…/utils.py:476-478` `clip_donor_margins` on full decoded images | T |
| 13.2-B3 | Both latent-patch exercise definitions commented out, test calls fail | ALREADY FIXED | P13.2:793-802 stubs with bare `#` lines (the fixed '# EXERCISE' bug class) | — |
| 13.2-B4 | Docs promise call-entry latents but patch applied after storing state; resumed runs keep full timestep list | CONFIRMED | P13.2:925 "latents[i] entering call i"; :982-995 patch after `states` stored; `first_step=k` makes latents[0]=step k while timesteps lists all; utils only reads `latents[-1]` | T |
| 13.2-L1 | Toy "latent" patch hooks denoiser input, DDIM keeps recipient x; SD overwrites state | CONFIRMED | `part2_…/utils.py:225` latent site is input pass-through; P13.2:355 eps uses own `x`; SD P:982-984 replaces `latents` | D |
| 13.2-L2 | Opener supplies both headline answers; mid-block prediction comes after its curve and explanation | CONFIRMED | P13.2:15-20 gives 0.12/0.45/0.64 and toy last-call before predictions (:508, :1049); mid prediction :1135 after answer at :1126 | T |
| 13.2-L3 | Four random channels recover 0.705 vs 0.813 planted; overlap unreported | CONFIRMED | `randperm(12, seed 0)[:4]` = [8,0,5,9], contains planted channel 0; P13.2:549 expects others "recover nothing"; output :570 | D |
| 13.2-L4 | Play cell shows only donor and recipient, not the patched image | CONFIRMED | P13.2:1171-1182 plots `("donor","recipient")` only; output 0.02 CLIP vs 0.83 pixel recovery | C |
| 13.2-L5 | Random patch uses donor channel statistics, may carry colour | CONFIRMED (facts) | P13.2:817-822 noise × donor masked std + donor mean; "only damages" (:1127) is the judgment part | D |

## 13.3 — Concept Directions and Diffusion LoRA

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.3-B1 | Editing both guidance halves equally does not cancel; net shift δ remains | CONFIRMED | P13.3:302 "would cancel in the guidance sum"; u+s(c−u) with both +δ gives +δ (only the guidance term cancels) | T |
| 13.3-B2 | Shuffled-label direction claimed norm-matched but not normalised | CONFIRMED | P13.3:408 "three directions at the same norm"; :429 raw `hspace_direction`; only `random_direction_like` rescales (`solutions.py:107-110`) | C |
| 13.3-B3 | Five exercise cells commented out, active test calls follow | ALREADY FIXED | P13.3:205-213, 262-270, 339-357, 698-704, 925-933: bare-`#` stub class | — |
| 13.3-L1 | Colour mask is diff of two independent same-seed scenes; barn geometry changes | CONFIRMED | P13.3:171 mask = differing pixels; `media/hspace_colour.png`: blue and red barns differ in shape and layout | D |
| 13.3-L2 | h-space failure doesn't establish cross-attention decides colour | CONFIRMED | Summary P13.3:524 asserts it; no cross-attention intervention in the lesson | T |
| 13.3-L3 | Rank-one conclusion rests on mean margin over six pictures | CONFIRMED (facts) | Variant table P13.3:1075-1090 prints means only; per-picture margins printed for full slider only | D |
| 13.3-L4 | Dog erasure is 4-way forced choice; 3 of 12 dogs still classified dog | CONFIRMED | Detection = argmax over dog/cat/car/park; output "dog 1.00 → 0.25" = 3/12 | T |
| 13.3-L5 | Q3 example `C < B = A` equals key `C < A = B` | CONFIRMED | P13.3:1489, :1544 example; key :1565; ties are unordered, so scorer gives full marks | T |

## 13.4 — Sparse Autoencoders for Diffusion Models

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.4-B1 | TopKSAE, metrics, scorers commented out in exercise notebook | ALREADY FIXED | Exercises nb cell 24 shows `# class TopKSAE(...)` fully commented (bare-# bug class, fixed on live branch) | — |
| 13.4-B2a | Opener says all eight agree for 68%; threshold is six of eight | CONFIRMED | `master_13_4.py:52` "all show the same subject" vs `:865` `purity >= 0.75` (=6/8) | T |
| 13.4-B2b | 30 firing positions can be one image; top-8 can include zero-activation images | CONFIRMED | `master_13_4.py:893,863`: per-image max then `topk(min(n,len))`; eligible = fires>=30 positions, not images (code reading) | C |
| 13.4-B3a | Audit text says 48 images per prompt; code uses 64 | CONFIRMED | `master_13_4.py:1516` "48 pictures ... 48 seeds" vs `:1559` `N_AUDIT = 64` | T |
| 13.4-B3b | Audit text says ten age labels; code uses eight | CONFIRMED | `master_13_4.py:1523` "ten labels ... 10..80" vs `:1527` `AGES` has 8 | T |
| 13.4-B3c | Mean P(woman) 0.08/0.93 reported as image shares 8%/93%; thresholded shares are 2%/100% | CONFIRMED | `master_13_4.py:1798` summary "perceived as women in 8% ... 93%"; table `:1610-1614` women share 0.02/1.00 | T |
| 13.4-B4 | On-clamping writes one group-average activation into every feature, not per-feature x20 | CONFIRMED | `master_13_4.py:1720` `ON_MULTIPLE * mean(typical[f] for f in features)` single scalar `v`; text `:1682` "20 times their typical activation" | D |
| 13.4-B5 | Same 40 validation images select block and give final held-out EV | CONFIRMED | `master_13_4.py:697,709-711,739` pilot and final both use `block_acts[440:]` (40 images, seed only reshuffles positions) | D |

## 13.5 — Diffusion Transformers and ConceptAttention

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.5-B1a | "Text queries never used to predict anything" is false: they feed later image K/V via text residual | CONFIRMED | `utils.py:146-154` txt updated from txt_out and fed to next block's K/V; only last block's txt output unused. Text at `master_13_5.py:1428` | T |
| 13.5-B1b | Reason for tiny-model failure is untested but asserted as fact | CONFIRMED | `master_13_5.py:1428` hedges ("didn't test"), but `:1826,2332` state it flatly | T |
| 13.5-B2 | Key-space map uses softmax over concepts, exposition conflates with ordinary attention | REFUTED (mostly) | `master_13_5.py:1086` states softmax over concepts, same normalisation as output space; only `:876` "usual attention map" wording is loose | T (optional, :876) |
| 13.5-B3a | Q5 calls background the complement of object "by construction"; it is an ordinary embedded word | CONFIRMED | `master_13_5.py:2178` "by construction" vs `:1583` `CONCEPTS = OBJECTS + ["background", ...]`, plain word | T |
| 13.5-B3b | Quoted 0.24 is aggregate cyclic-swap over eight categories, not "dog on cat" | CONFIRMED | `master_13_5.py:1673-1676` `other` = next object cyclically, mean over items; `:2178` attributes 0.24 to dog-on-cat | T |
| 13.5-B4 | Changing TRY_PROMPT to omit "dog" raises ValueError (hardcoded words=["dog"]) | CONFIRMED | `master_13_5.py:1861` `words=["dog"]`; `utils.py:317-324` `word_positions` raises `ValueError` when absent; cell invites changing the prompt (`:1849`) | C |
| 13.5-B5 | Wrong-but-uniform attention probs pass test_scaled_attention | CONFIRMED | Replayed: SDPA output + uniform probs -> "All tests in test_scaled_attention passed!" (`part5_dit_concept_attention/tests.py:58-64` checks shape and sum only) | T |

## 13.6 — Autoregressive Image Tokens

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 13.6-B1a | Opener says local decode changes nothing outside one patch; decoder support is up to 20x20 px | CONFIRMED | `master_13_6.py:48` "nothing else can"; perturbing one token of the `:377-384` decoder changes a 20x20 pixel block (`verify/rf136.py`) | T |
| 13.6-B1b | Saved output itself reports 15 changed pixels outside the patch for local decode | CONFIRMED | `master_13_6.py:51` "15 for the local decode" (vs 78 regenerated); contradicts "nothing else" | T |
| 13.6-B2 | Greedy described as globally most probable image; it is per-token argmax | CONFIRMED | `master_13_6.py:982` "most likely image", `:1082` "single most likely image"; code `:990` per-step `argmax` | T |
| 13.6-B3 | Inverse CDF promises first cumulative > u but implements >= | CONFIRMED | `master_13_6.py:951,977` `(cumulative < u).sum`; equal probs, u=0.5 returns 0 where strict gives 1 (`verify/pick136.py`) | T |
| 13.6-B4 | After-object control can edit last object token when it is 63 | CONFIRMED | `master_13_6.py:1416` `min(63, int(last)+9)` = 63 when last=63; whether any scene hits it not checked | C |
| 13.6-B5 | Signature claims three blue replacements; third tile has ~9 blue pixels, below threshold 20 | CONFIRMED | `master_13_6.py:1587` "three of the six"; signature.png row 3 tile, resampled to 32x32 with lesson HSV thresholds: 9 blue px (rows 4, 6: 60). Approximate (PNG resampled) | T |
| 13.6-B6 | Q3 claims every gap >= 0.15; seed 2 gives 0.356-0.219=0.137 | CONFIRMED | `master_13_6.py:1843` text lists first 0.219, middle 0.356 for seed 2; gap 0.137 | T |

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

## 16.1 — Exact Shapley

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.1-B1 | "Error only exactly zero with all orderings" (Q4 reveal) is false; 6 orders 3012,3021,3102,1203,2013,2103 give exact Shapley | CONFIRMED | `master_16_1.py:1710` says so; s161.py: 6 orders -> [1.9,.6,1.05,.55] = full 24-perm average | T |
| 16.1-B2 | Four singleton + four interaction dividends, not "eight interaction terms" | CONFIRMED | `master_16_1.py:56` says "eight explicit interaction terms"; `:367-378` DIRECT 4 + INTERACTION 4 | T |
| 16.1-L1 | Opener gives LOO failure numerically (8.6 vs 4.1, overcount 4.5) | CONFIRMED | `master_16_1.py:50-53` prints -0.8..1.9, 8.6, 4.1, 4.5 before any exercise | D |

## 16.2 — KernelSHAP and PartitionSHAP

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.2-B1 | Q2 calls budget 12 unseen, but earlier table prints .575/.733/.994 | CONFIRMED | `master_16_2.py:887-891` table has budget-12 row and .994; Q2 (`:1532`) "budget of 12 is below the range you ran" | T |
| 16.2-B2 | "Cut interaction moves credit" is false for symmetric pair cuts (own Q3 shows it) | CONFIRMED | `master_16_2.py:938` states it generally; Q3 reveal `:1707-1713` says one-and-one cut gives 2.2e-16 | T |
| 16.2-L1 | "Budgeted" estimator still needs full coalition table | CONFIRMED | `master_16_2.py:265-274` normalize requires every coalition; `:605-608` regression rows read the table | D |
| 16.2-L2 | Core repeatedly calls Owen values "wrong"; distinction only in Bonus | CONFIRMED | `master_16_2.py:55,939,1267` "confident wrong answer"/"wrong"; caveat first at `:1900` | T |
| 16.2-L3 | Sampling probability, pairing and weighting change together; limitation only at 1898 | CONFIRMED | `master_16_2.py:708-710,790-792` change together; caveat at `:1898` | D |
| 16.2-L4 | Intro gives misaligned error and random-partition result before prediction | CONFIRMED | `master_16_2.py:55-56` gives 0.300 and 91/100 before prediction `:1264-1267` | T |

## 16.3 — TreeSHAP, DeepSHAP and Expected Gradients

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 16.3-B1 | Opener says ReLU gradient is 2 on second half of path; it is 1 | CONFIRMED | `master_16_3.py:59` says "0 ... and 2"; `:1687` correct: gradient 1, attribution sample 0 or 2 | T |
| 16.3-B2 | EG called complete before saved 17 MPa max residual is explained | CONFIRMED (minor) | `master_16_3.py:2028` "all are complete"; saved table 1.7e+01 MPa, explained `:2168`; opener `:60` does say "on average" | T |
| 16.3-L2 | Similar replacement curves do not show similar rankings; no rank overlap measured | CONFIRMED | `master_16_3.py:2291` "largely agree about which features matter", evidence only aggregate movement 10.4/10.7/11.2 | T (soften) or D (add rank metric) |
| 16.3-L3 | Leading puzzles answered in opening; scatter prediction follows printed magnitudes | CONFIRMED | `master_16_3.py:56-59` answers; `:61-62` gives 1.8/9.8/14 MPa before prediction `:2114` | T |
| 16.3-L4 | Shuffled-target prediction "small"; large attributions then explained as roughness/memorisation unmeasured | CONFIRMED | `master_16_3.py:2111` "should be small"; saved MLP shuffled mean 4.43 MPa; `:2171` "rougher"/"memorised" no roughness metric | T |

## 17.1 — Grokking and Checkpoint Archaeology

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 17.1-B1 | Steps 4800/5800/8000 are 95% crossings, intro says 100% | CONFIRMED | `master_17_1.py:47` "jumps to 100%"; `:523-526` test_threshold 0.95; saved table "held-out accuracy first >= 0.95" 4800/5800/8000; prediction `:820` "reach 100%" | T |
| 17.1-B2 | Zero-decay final accuracy .031 vs chance .00885 contradicts "never leaves chance" | CONFIRMED | `master_17_1.py:900` .031; `:1234` "never leaves chance" | T |
| 17.1-B3 | 3-4/5 key-frequency overlap at step 500 does not show selection settled | CONFIRMED (wording) | `master_17_1.py:1628-1630` "settled ... already chosen"; chance overlap ~0.5/5 so evidence is real but 2/5 missing in seed 0 | T |
| 17.1-L1 | Lookup-table: raw held-out .00884; 5-freq projection gives 1.000; margin 250 restricted train CE .626 | CONFIRMED | s171.py with lesson split/mask/project: raw .00884, proj 1.0, CE .6256 (seed-0 freqs); same 1.0 for seeds 1,2 freqs | D |
| 17.1-L2 | Frequencies selected retrospectively on final embedding | CONFIRMED | `master_17_1.py:522` "chosen once, on the final checkpoint"; `:1003` | D |
| 17.1-L3 | "Before accuracy moves" stronger than threshold ordering; test curve creeps | CONFIRMED | `master_17_1.py:52` vs `:861` "held-out accuracy creeps from 0.01 to 0.2" | T |
| 17.1-L4 | Intro gives grokking times then asks learner to sketch them | CONFIRMED | `master_17_1.py:47` times; `:820` asks "When does each reach 100%?" | T |

## 18.1 — Concept Bottlenecks, Backpacks and IIT

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 18.1-B1 | Signature table hardcodes no-token loss change to 0 despite computing sense_other | CONFIRMED | `master_18_1.py:1754,1763` `{0.0:+.4f}`; saved other-text column is +0.0000 for all senses so printed value unchanged | C (code only, output identical) |
| 18.1-B2 | Sense-scan axis names one prompt but plotted value averages five | CONFIRMED | `part1_.../utils.py:300` "after 'The nurse said that'"; `master_18_1.py:1234,1261` mean over 5 PROMPTS | T (or C: relabel) |
| 18.1-B3 | "Concepts are only route, true only if trained so" conflates architecture and fidelity | CONFIRMED (wording) | `master_18_1.py:1854` | T |
| 18.1-L1 | Joint probe .414 vs independent .369 | CONFIRMED | saved table: .414 (.015) vs .369 (.033); `master_18_1.py:740-745` | D |
| 18.1-L2 | Sense 10 selected and evaluated on the same five prompts | CONFIRMED | `master_18_1.py:1261-1264,1283` CHOSEN = argmax gap_change on PROMPTS, reported -4.32 from same | D |
| 18.1-L3 | Ordinary net tested on one block only (first 8 units) | CONFIRMED | `master_18_1.py:1644,1705-1708` SUBSPACE=range(8); `:1722` "no block that means V" | T |
| 18.1-L4 | Opener gives the 75% ceiling before the learner works it out | CONFIRMED | `master_18_1.py:53` "their best is 75%"; question `:259-261` | T |

## 19.1 — Measuring Convergence

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.1-B1 | .710 explanation (rescaling changes other-cluster neighbours) is wrong: zero cross-cluster cosine neighbours; 2,966/10,240 links lost within clusters | CONFIRMED | s191.py: cosine overlap .7104, cross-cluster 0 in X and Ya, lost 2966, none with cross-cluster nbr; Euclidean overlap .9998; text `master_19_1.py:1204` | T |
| 19.1-L2 | Layer-count sweep draws a new random world per count | CONFIRMED | `master_19_1.py:957` `make_generator(10 + layers)` | D |
| 19.1-L3 | Tree pictures reuse X's projection | CONFIRMED | `master_19_1.py:1218,1227-1229` layout from Xw SVD; by design, stated in text | D |

## 19.2 — Do Real Models Converge?

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.2-B1 | Rule promises 95% bootstrap interval per effect; C3 is a duplicated point, C4 uses point CKA rise | CONFIRMED | `master_19_2.py:355-360` rule; `:1342-1345` c3=(x,)*2, c4 subtracts scalar cka_rise | T (or C) |
| 19.2-B2a | C1 interval starts at .019, below .020 but called "above smallest counted effect" | CONFIRMED | saved "C1: effect [+0.019, +0.030]"; `master_19_2.py:1382` text | T |
| 19.2-B2b | C4 upper .013 called replicated because helper accepts half the effect; differs from described rule | CONFIRMED | saved C4 [+0.001, +0.013] -> replicated; `research_tools.py:124` `high >= published / 2`; rule text `:332` "doesn't rule out the published size" | T |
| 19.2-B3 | DINOv2 has 12 retained layers; search counts 84 and 300, not 91 and 325 | CONFIRMED | `master_19_2.py:661` shape (12,1024,768); `:723` says 84 and 300; `:803` says 91 and 325 | T |
| 19.2-B4 | Signature text claims null band in every panel but raw CKA gets None | CONFIRMED | `master_19_2.py:1225` "Each panel has the null band"; `:1237` `band_raw: None` | T |
| 19.2-L1 | Bootstrap fixes layers and neighbour graph, resamples precomputed per-item scores | CONFIRMED | `master_19_2.py:1342-1347` paired_rise draws over ITEMS; saved intervals "over items" | D |
| 19.2-L2 | C4 subtracts changes in metrics of different scale | CONFIRMED | `master_19_2.py:1353-1354` c4 = c1 - cka_rise | D |
| 19.2-L3 | Untrained 160M already gets .019 calibrated | CONFIRMED | saved "untrained Pythia-160M: raw .032, calibrated 0.019" | D |

## 19.3 — PRH with JEPAs

| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 19.3-B1 | Signature seed 203 chosen from 0-1499 to match a table; narrow eps=.0001: .0058 vs mean .0339 (10-90%: .0059-.0678); eps=.003: 1.224 vs .720 (.158-1.360) | CONFIRMED | `part3_prh_with_jepas/utils.py:19`; s193b.py replay: 0.0058/1.2240, means .0339/.7202, p10-p90 .0059-.0678 / .1585-1.3595 | C (signature figure) / D |
| 19.3-B2 | shuffle_anchor_pairing promises different states but uses unrestricted permutation; 7 of 10 runs keep a paired anchor, 10 fixed points total | CONFIRMED | `utils.py:174-179` docstring "different state" and "derangement-free"; s193.py seeds 0-9: 7 runs, 10 fixed points | C |
| 19.3-B3 | "At most 3.5%" measurement/bound fails with tied bounds: .7359/13.815 = 5.33% | CONFIRMED | `master_19_3.py:1051` text; printed tied rows .7373/13.781 = 5.35%, .7359/13.815 = 5.33% | T |
| 19.3-L1 | Selection of the perturbation seed is not disclosed to learners | CONFIRMED | master has no mention of 203 / selection (grep); only `utils.py:19` comment; `master_19_3.py:868` says just "one fixed draw" | T/D |
| 19.3-L2 | Opening asserts agreement for identical positives before eigengap assumption | CONFIRMED | `master_19_3.py:50-52` unqualified; own `:248` "can land on different ones even with the same Pi" | T |
| 19.3-L3 | Lossy-vs-nudge comparison uses non-matched kernel distances .566 and ~.338 | CONFIRMED | saved "merge ... 12: misalignment 0.557, ||K1-K2||_F = 0.566"; largest nudge .336 (`master_19_3.py` signature table); text `:1063` "same size" | T |
| 19.3-L4 | Shuffled anchors .17 vs stated chance ~1/30 | CONFIRMED | `master_19_3.py:1360` table .17/.15/.12/.09; text `:1372` "near chance (about 1 in 30)"; fixed points explain it (see B2) | C (with B2) |

Extra observation (not in review): `master_19_3.py:52` intro says narrow-gap nudge leaves "0.004", while the signature table and seed-203 run print 0.0058.

## Not adjudicated (taste / signature / pedagogy only)

Signature-figure, score and redesign paragraphs of every lesson: 12.1–12.7, 13.1–13.6, 14.1, 14.2, 14.5, 15.1–15.5, 16.1–16.3, 17.1, 18.1, 19.1–19.3. Pedagogy-only items: 12.2-L4 (Q3 "repeats CLIP ordering"), 14.5-L2, 15.1-L2, 15.1-L4, 15.2-L4, 15.3-L4, 16.1-L2/L3/L4, 16.3-L1, 19.1-L1/L4, 19.2-L4/L5, 19.3-L5.
