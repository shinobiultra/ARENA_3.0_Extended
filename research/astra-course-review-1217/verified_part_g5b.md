# Verification of review_g5.md, lessons 12.5, 12.6, 12.7, 13.1

Snapshot: .claude/worktrees/astra-b28 @ 2faf8358. Replay scripts: /tmp/claude-1000/s/957641413052/scratchpad/verify/ (tok.py, main126.py, ctrl126.py, pope125.py, sam127.py). All CPU, no model passes.
Fix key: T = text-only; C = code change needing fresh-kernel re-run; D = design decision; "—" = refuted.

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

Taste/signature-only claims not adjudicated: 12.5, 12.6, 12.7, 13.1 ("Signature" paragraphs and redesign suggestions; also the /10 scores).
