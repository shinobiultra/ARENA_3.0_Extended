# Verification of automated reviews g1 (0.6, 0.7, 1.6, 5.1–5.9) and g2 (6.1–7.6)

Snapshot astra-b28 @ 2faf8358, read-only. 178 checked claims: **170 CONFIRMED** (28 of them qualified, e.g. "partly": the facts hold, but the strength of the conclusion is judgment), **1 REFUTED**, **6 UNCLEAR**, **1 ALREADY FIXED**. Most claims hold up; the reviewer was rarely wrong on facts.

**Learner blockers (confirmed):**
1. **6.5 Q4 scorer crash:** `quiz.score` raises `KeyError: 'layer 12'` for any Q4 answer, including the key itself (reproduced). The cause is that `Ranking.from_values` stores raw labels but `grade` looks them up as uppercase labels with spaces removed. The fix belongs in quiz.py, or the lesson can use plain labels.
2. **5.4 unconditional `mamba_ssm` import:** the import at master_5_4.py:1023 runs in the required Part 1 parity cell, which fails on the advertised CPU-only setup without the CUDA extra. Confirmed from the code; not reproduced, because the venv has mamba_ssm installed.
3. **5.4 cold-cache failure:** released-model parity (master_5_4.py:4419) loads with `local_files_only=True` before anything downloads the weights. Confirmed from the code.
4. **0.7 standalone parts:** the lesson says each part stands alone, but skipping Part 1 gives a NameError in Part 3's signature cell (`lens_kl`, `compression`).

**Latent or conditional risks, not hit by the saved runs:**
- 5.8 setup runs `rmtree` on a user-set `ARENA_DIFFUSION_OUTPUT_DIRECTORY`.
- 7.6 raises an uncaught TypeError on list-valued tool JSON, and text activation scores can exceed 10.
- 5.7 `trace_error` overflows on int8 input.
- 5.6 ELU+1 gives 0/0 for inputs ≤ −20.
- 5.1 generation agreement credits an EOS-truncated tail.

**Only refutation:** 5.6-B3. The analytic shuffle baseline is right, but the saved 0.276 is within sampling noise of it, and the page never states an expected value.

**Quiz baselines:** I checked 0.6 (`d`, 13.5/17) and 1.6 (`c`, 9.5/11) by hand with quiz.py. A script parsing every master's key also reproduces every row of both tables, plus the totals: 102/161 for g1 and 103.5/139 for g2. The `bc`/`cd` substring bug is ALREADY FIXED.

**Aside:** commented-out exercise stubs are still in this snapshot, for example master_0_7.py `conditional_neighbour_probs` and master_7_4.py `description_mask`. This is the already-fixed class, so no action is needed if the live branch has the fix.

Fix classes: T = text-only; C = code fix that changes outputs (fresh-kernel re-run); D = needs a design decision. IDs: B<n> = g1 Finding n; P<n>/C<n> = g2 "Priority problem"/"Correctness" sub-claim; F = a checkable number in the figure paragraph.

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

### 5.1 Gemma from Scratch
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.1-B1 | Generation demo can credit missing tail as agreement: HF may stop at EOS, `zip` truncates | CONFIRMED | m51:2038-2044 `zip(mine, theirs)` mismatches only over the common prefix; `n_new - len(mismatches)` credits all n_new; local `generate` never stops (m51:2018). Needs an actual EOS to trigger | C (small code change) |
| 5.1-B2a | Four tiny-model mistakes (no RoPE, GQA, QK-norm, sliding window) first diverge at layer_0 | CONFIRMED | m51:1536-1541 table: all four "layer_0"; only embedding scale diverges at embed | T |
| 5.1-B2b | "Orders of magnitude" spread actually 2.607-8.534 = 3.27x | CONFIRMED | m51:1536 errors 8.534/2.607/6.708/5.808/5.122; 8.534/2.607 = 3.27; m51:1626 says "differ by orders of magnitude" (real-model table m51:1570 spans 15-179, ~11.6x) | T |
| 5.1-B3 | Predictions preanswered: opener gives parity precision, RoPE text answers shift prediction, tiny section duplicates later real output | CONFIRMED | m51:45 "largest difference ... 2e-5" precedes parity prediction (m51:1859); m51:383-384 states the shift-invariance answer before the m51:513 prediction; m51:1563-1585 shows real-model controls table. Exact "duplicate" mapping not checked line by line | T |
| 5.1-B4 | Sink interventions set position 0 to the mean of all later residuals/keys, leaking future info | CONFIRMED | m51:2709-2718 `resid[:, 0] = resid[:, 1:].mean(dim=1)` and same for keys: later tokens enter every earlier query's attention | D (independent calibration mean; C if changed) |
| 5.1-B5 | Quiz discrimination weak; Q4 follows from head-order ops | UNCLEAR (judgment) | Constant-letter number skipped; Q4 `Word("zero")` key at m51:2280; pedagogy not adjudicated | - |

### 5.2 Mixture of Experts from Scratch
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.2-B1 | `run_cpu_experiment` imports solutions.py and installs its implementations; learner code doesn't determine the headline experiment | CONFIRMED | utils.py:1081-1118 `_call_with_notebook_names` does `from part2_mixture_of_experts import solutions` and `globals()[name] = getattr(solutions, name)` for 10 names; wraps `_run_training_experiment`; m52:2236 calls `run_cpu_experiment` | C (pass functions) |
| 5.2-B2a | Final full-width LayerNorm couples scratch dims back into readable dims | CONFIRMED (partly) | m52:1376 `final_norm = nn.LayerNorm(d_model)`, applied before lm_head (m52:1444); scratch dims 8-12 vs value dims 0-4 (utils.py:~969). Coupling exists structurally; its size wasn't measured | D |
| 5.2-B2b | Trained accuracy and ablation conditions use different capacity settings | CONFIRMED | utils.py `evaluate_sparse(..., capacity_factor=config.capacity_factor)` vs m52:1997-2013 `evaluate_sparse_by_regime` with `capacity_factor=math.inf` | D |
| 5.2-B3 | Eligible 8-op sequences number 5,796; optimal prefix-only accuracy 36.36% > assumed 1/3 | CONFIRMED | Enumerated 3^8 with all 3 ops present = 5796 (=6561-768+3); Bayes prefix-only accuracy averaged over the 8 positions = 0.36361 (position 0 = 1/3, last = 0.3768). train_data_tokens=9 -> 8 ops (utils.py:99). m52:1675 says "near 1/3". Applies to the short enumerated set; long (17-token) set not computed | T |
| 5.2-B4 | Granite: removing most-used expert lowers code loss by .0124 but raises arithmetic loss by .0105 | CONFIRMED (partly) | nb52 cell 78: most used (13): code -0.0124, arithmetic +0.0105. m52:2929 says "on code and arithmetic it can even lower the loss by a hair": true for code, and for arithmetic only for random expert 31 (-0.0009), not the most-used one. Hedge "can" softens it | T |
| 5.2-B5 | Quiz below standard (two linked questions, no Easy, same batches select/evaluate top-eight, seed 0 reuses prompts, opener reveals result) | UNCLEAR | Authoring-standard and linkage claims are pedagogy; opener (m52:76-87) does state the central finding (accuracy 99.4/99.7 vs routing); selection/evaluation overlap and seed reuse not traced | - |

### 5.3 Mamba from Scratch
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.3-B1 | ERASE failure is a property of the hand-written head scoring only WRITE tokens | CONFIRMED | m53:1995-2003 `scores[event_ids.eq(EVENT_WRITE)] = +gap`, all else `-gap`; no erase awareness. Opening (m53:48-50) frames attention as unable to erase | T |
| 5.3-B2 | Discretization shifts from exact (e^{dA}-1)B/A to Delta*B without explanation | CONFIRMED | m53:222-226 exact b-bar; m53:760-764 `Delta_t B_t u_t` and "exactly the recurrence of Part 1", which is not exactly true (first-order approximation) | T |
| 5.3-B3a | Removing layer 12 reduces recall 39.5% -> 36.2%; too small to show redundancy | CONFIRMED | m53:3092 intact .400/.385/.400 (mean .395) vs .380/.335/.370 (.362); n small, diff within noise stated elsewhere (±7 pts); prose concludes "carried by several layers at once" | T |
| 5.3-B3b | Before-pair wipe costs 23 points at distance 92 | CONFIRMED | m53:2806 intact .45 vs erased-before .22 at 92 = 23 points | T |
| 5.3-B4a | Q5 uses wrong score gap: scores +/-0.5 have gap 1; true gap 0.5 gives ~0.975 error not 0.959 | CONFIRMED | Code scores WRITE +gap, others -gap (m53:1998-2000), so logit_gap=0.5 means gap 1: weight e/(e+64)=0.0407, error 0.959. True gap .5: e^0.5/(e^0.5+64)=0.0251, error 0.975. Lesson also says "30 above every other token" (m53:2979) but it is 60 | T |
| 5.3-B4b | 24 width-4 convs reach 72 back, 73 including current | CONFIRMED | 24 x (4-1) = 72 back; m53:2751, 2828 say "reach back 73 tokens" / "73-token reach" (counts current position) | T |
| 5.3-B5 | Whitespace 1.654x mean Delta is a class association; Q4 repeats the displayed ranking | CONFIRMED (partly) | m53:2538 "space 1448 1.654"; Q4 (m53:2962-2973) asks to rank classes from the same measurement on 3 samples; spaces 1.649 mean (m53:3106). "No intervention on Delta" is a design point | D |

### 5.4 Mamba-2 and State-Space Duality
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.4-B1a | CPU path unconditionally imports `mamba_ssm` though Setup calls it an optional CUDA extra | CONFIRMED | m54:1023 `from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete` inside `official_ssd_reference_parity`, run unguarded at m54:1050 and by tests; m54:57-58 says CUDA extra / Bonus only. Import works here only because the extra is installed (venv has mamba_ssm). Not reproducible without uninstalling; confirmed from code | C (guard/skip) |
| 5.4-B1b | Required parity uses `local_files_only=True` before first download | CONFIRMED | m54:4296-4305 `_load_released_state_dict` uses `snapshot_download(..., local_files_only=True)`; m54:4419 `verify_released_mamba2_parity("cpu")` runs before `load_released_model` (m54:4470-4475) which is the first to download pytorch_model.bin; m54:3514 only fetches config.json. Cold cache -> LocalEntryNotFound | C |
| 5.4-B2a | Length-sweep controls are single values from a separate 100-step length-32 run, drawn flat across 16-256 | CONFIRMED | m54:2103-2106 `run_delayed_recall_experiment(steps=100, sequence_length=32)`; m54:2711 plots `[lengths[0], lengths[-1]], [value, value]`; sweep trains 150 steps, 3 seeds (m54:2642) | C |
| 5.4-B2b | "Decay alone explains generalization" lacks an intervention | CONFIRMED (partly) | m54:2768-2771 asserts "learned decay alone decides how far recall extends"; no decay intervention in lesson. Judgment on strength | T |
| 5.4-B3 | Prefix-subtraction bug at chunk boundaries: log-decays [-2**54,-1,0,0], chunk size 2, write survives at 1 not e^-1 | CONFIRMED | Reproduced the exact repo expression (m54:924-925 `decay_to_end = (A_prefix[...,-1:] - A_prefix).exp()`) in float64: A_prefix = [-1.8e16, -1.8e16], decay_to_end chunk 0 = [1.0, 1.0] vs true [e^-1, 1]; true recurrence state = 0.3679. Function itself not called (replicated the expression) | C |
| 5.4-B4a | Saved timing panel shows recurrence slower than chunking at every length; text says the opposite | CONFIRMED | media/mamba2_ssd_signature.png panel C: recurrent Python (red) above chunked (green) at all 5 lengths (64..1024); m54:3391 "often makes the chunked code look slower than the Python recurrence" | T |
| 5.4-B4b | Max coefficient 0.016 can't show head "almost switched off" without values/skip/gate/projection | CONFIRMED | m54:4604-4606 "colors reach only 0.016, so its output is almost switched off"; matrix excludes values, D skip, gate and projection (m54:4210-4215 `Y + D*X`, norm, out_proj). Judgment on strength | T |
| 5.4-B5 | Q1 repeats the opening worked example (0.125) and an earlier exercise | CONFIRMED | m54:194-200 matrix shows 0.125 for transitions [0.9,0.5,0.25]; m54:275 exercise "predict exp(S[2,0])" same transitions; Q1 (m54:4700-4715) asks exp(S[2,0]) with the same three decays = 0.125 | T/D |

### 5.5 State Tracking in SSMs and Transformers
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.5-B1 | Bayes accuracy from last four tokens + position is 92.07% at length 96, vs plain Mamba 91.2%, signed 93.3%, majority 34.3% | CONFIRMED | Exact DP over the generator (max_depth 3, forced boundaries): mean over positions of Bayes accuracy from last 4 tokens + position = 0.9207 at L=96 (0.941 at L=16, 0.929 at L=32). Accuracy metric is the mean over positions (m55:808-811); table m55:891-896: .912/.933/.343 | D |
| 5.5-B2a | Eval seed `1000+length` collides with training seeds; at length 16 parity eval replays first 64 of 256 rows | CONFIRMED | m55:625 training uses `seed + step` (seeds 0,1,2, 1500 steps -> 0..1501); m55:849 eval `seed=1000+seq_len` = 1016; runs hit seed 1016 at steps 1016/1015/1014 (batch 64, len 16). In torch: parity `randint(0,2,(64,16),g)` equals first 64 rows of `(256,16)` with same seed: True. Bracket batches do not match (checked False). Effect small (64 rows seen once among 1500 steps) | C (change eval seed) |
| 5.5-B2b | "Same-batch" majority baseline uses another seed | CONFIRMED | m55:847 `majority_accuracy(..., seed=1000)` while models scored at `1000+seq_len` (m55:855); docstring says "on the same batch the models are scored on" | C |
| 5.5-B3 | Transplant copies whole 512-d state; untrained model reproduces donor logits; promised probe-direction test unfulfilled | CONFIRMED (partly) | m55:1475-1482 help text states whole 512-number state copied and untrained Mamba reproduces donor logits exactly. Whether an "earlier promise" exists is judgment (intro m55:44 says copying state shows the model continues the other sequence) | T |
| 5.5-B4 | Probe metrics compare length-16 (.943) with length-32 shuffled (.295) and majority (.353) | CONFIRMED | m55:1149-1155: held-out is length 16; shuffled scored on `ood_states` (length 32); `majority_accuracy(make_bracket, 32)` with seed 1000 (different batch); help text m55:1176-1180 compares them | C (or T) |
| 5.5-B5 | Intro spoils main predictions; Q1 reuses length-48 Try-it setting | CONFIRMED | m55:39-45 states parity 1.000/.988, 0.747/0.858, bracket .912 vs .350, probe .943/.295, transplant 1.000/0.000 before the prediction prompts (m55:837, 1128); Try-it uses PLAY_LENGTH=48 (m55:1500) and Q1 is Mamba seed 0 at length 48 (m55:1596) | T |

### 5.6 Linear Attention, RetNet and RWKV
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.6-B1 | Q3, Q4, Q5 answers disclosed earlier (0.796; 128-pair ranking; median 470) | CONFIRMED | Q3: Try-it expected output "d = 64 ... 0.796", Q3 key d (0.75-0.9); Q4 ranking = displayed 1.000/0.323/0.329 at 128; Q5: M56:1421-1425 printed "layer 11: median horizon 470.0", key c | T/D |
| 5.6-B2 | Width 32->64 changes params 13,488 -> 35,152 (whole model, not only key dim) | CONFIRMED | Recomputed from TinyRecallLM (utils.py:52-65): 256d+17d+4d+4d^2+16d+16 gives 13,488 at d=32 and 35,152 at d=64; NB output "parameters ... 13488" | D |
| 5.6-B3 | Shuffle baseline has the "wrong expected value": perfect reader should give 1/P+(1-1/P)/16 = 0.297 at P=4 vs saved 0.276 | REFUTED (as stated) / formula itself correct | Formula is right for a perfect reader (0.297 at P=4) but the saved 0.276 is a pooled mean over softmax plus two imperfect models (0.97 / 1.00 at 4 pairs) on one batch of 256x4 queries; my simulation of a perfect reader on that size gives 0.282, so 0.276 is within sampling noise. Page states no expected value (M56:2099 only says "probably because a shuffle ... leaves a value in place" and the Bonus asks learners to check). Adding the analytic line is a fair suggestion, not a bug | - |
| 5.6-B4a | Interference example omits the normalised readout denominator | CONFIRMED (minor) | M56:1931-1935 example "a read for e1 returns v1 + v3/sqrt2" is the unnormalised phi(q)^T S; implementation (M56:1823-1826) divides by `weights.sum(-1)` | T |
| 5.6-B4b | Torch linear attention can give 0/0 when ELU+1 rounds to zero | CONFIRMED (conditional) | Ran: float32 `elu(x)+1` is exactly 0 for x <= -20 (1.19e-7 at -16); all-(-20) q/k gives NaN output. Needs extreme pre-activations; not seen in saved runs | C (optional eps) |
| 5.6-B5a | Prose says 2,000 training steps, execution uses 1,500 | CONFIRMED | M56:2040 "2,000 steps", M56:2572 "train for 2,000 steps"; call `utils.train_recall_lm(model, mqar_batch, seed=seed)` uses default `steps=1500` (utils.py:68-70) | T |
| 5.6-B5b | RWKV histogram clips horizons at 10,000 though values reach 21,903,996 | CONFIRMED | utils.py:116-124 `np.clip(horizons, 1, 10**4)`, bins logspace(0,4); M56:1421 longest 21903996.0; no note on page | T |

### 5.7 Griffin, xLSTM, Hyena and Hybrid Models
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.7-B1a | Q1 repeats 0.207153 from Try-it | CONFIRMED | M56/M57:1750-1757 table prints lag-8 "0.207153" for a=0.95; Q1 key c (0.15-0.25), value 0.207 | T/D |
| 5.7-B1b | Q3 example answer is the correct ranking; copying it and `c` everywhere = 25/25 | CONFIRMED | Stem/comment example `E < B = F < C < D < A`; key `Ranking("E < F = B < C < D < A")`, keys Q1,Q2,Q4,Q5 all c. Ran `quiz.grade` with infrastructure/extension/learner/quiz.py: Q1 2/2, Q2 2/2, Q3 15/15, Q4 3/3, Q5 3/3 = 25/25 | C (change example/key) |
| 5.7-B2 | Two stacked window-4 layers see 7 positions, not 4; hybrid attention reads recurrent outputs with older info | CONFIRMED | utils.py `TinyLM(n_layers=2, window=4)`, `make_mixer("window")` makes both layers window attention (receptive field 1+2*3=7); hybrid = RGLRU layer then window attention (utils.py:246-261). M57:1695 "a model that can only see the last four positions" | T |
| 5.7-B3 | mLSTM sweep changes pair count, delay and query count together | CONFIRMED | utils.py:41-52 `mqar_batch`: n_pairs = seq_len//2, queries = every key, so all three scale with length; M57:1691-1693, 2030 attribute the drop to pairs outnumbering dimensions (explanation is untested; judgment) | D |
| 5.7-B4a | Hyena text contradicts code: blue (decay 0.1) is the slower, orange (0.3) the faster channel | CONFIRMED | M57:1157 `implicit_filter(9,W1,W2,np.array([.1,.3]))`, channels plotted in default colours (ch0 blue, ch1 orange); M57:1190 says "faster-decaying channel (blue) falls less far than the slower one" | T |
| 5.7-B4b | Q5 attributes attenuation to both convolutions but first filter is length-one identity | CONFIRMED | M57:1421/2142 `hyena_order_two(x, ones, ones, np.ones((1,2)), filter_)`: filter1 is a single tap of 1; reveal M57:2061 says "in both of the operator's convolutions" | T |
| 5.7-B5 | `trace_error` overflows for int8 arrays (100^2 -> 16) | CONFIRMED | Ran the solution body: int8 `[100]` vs `[0]` returns 16.0; Python lists return 10000.0 (M57:1365-1373 no float cast) | C (np.asarray(..., float)) |

### 5.8 Discrete Diffusion Language Models
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.8-B1 | Setup rmtree's `ARENA_DIFFUSION_OUTPUT_DIRECTORY` with no ownership check when text training is enabled | CONFIRMED | M58:251-258 `output_dir = Path(os.environ.get(..., default artifacts/learner_text_run))`; `if RUN_TEXT_STUDY and output_dir.exists(): shutil.rmtree(output_dir)`. Default is a dedicated folder, so risk arises only if a user points the env var at a shared/real directory | C |
| 5.8-B2 | Prediction/interpretation say position 2 revealed first and both models share reveal order; saved means 2.90/3.30/3.20/4.00 vs 5/3/1/0 | CONFIRMED | M58:1914-1919 "position 2 is revealed first, at the very first reverse step" and M58:2019 "same reveal order"; NB:2257-2264 trained 2.90, 3.30, 3.20, 4.00 (position 5 earliest), copier 5, 3, 1, 0; first_reveal = num_steps-1-argmax so larger = earlier | T |
| 5.8-B3 | Bootstrap treats 3 seeds x 128 questions as 384 independent examples | CONFIRMED (partly mitigated) | M58:4309-4325 pools `result.rows` over runs and resamples 384 examples; page (M58:4340ff) already says intervals ignore training luck and are "the same data split", and calls QA "a tie" from overlap. The question-level pseudoreplication is not mentioned | T/C |
| 5.8-B4 | 29/128 final additions have their reversed operand pair in training | CONFIRMED | Reproduced `_arithmetic` (random.Random(102), shared `seen`, splits 512/128/128): 29 of 128 final prompts have (b,a) in train (27 of dev). text_data.py:59-61,73-89 | D |
| 5.8-B5a | Linked shuffled trajectory ends [5,4,2,2,4,5]; saved run ends [5,4,9,9,4,5] | CONFIRMED | Viewed instructions/assets/diffusion_lm_signature_trajectories.png: shuffled t=0 row is 5,4,2,2,4,5 and earlier rows differ; NB:1964 saved table ends [5, 4, 9, 9, 4, 5] (rows also differ: t=5 saved [5,4,MASK,4,...] vs figure [5,4,4,MASK,...]) | T (regenerate/replace figure) |
| 5.8-B5b | Bonus presents carry-over as a difference from Part 2 samplers, which already preserve revealed tokens | CONFIRMED (wording) | M58:2646-2656 "All three carry visible tokens forward unchanged"; M58:2799-2814 `where(was_masked, proposed, previous)`; M58:5019-5024 says MDLM's sampler is Part 2's "with one difference ... once a token is revealed it is carried over". The intended contrast may be with Part 1's trained denoiser, but the sentence as written is inconsistent | T |

### 5.9 Embedding, Function-Calling and Specialist Models
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 5.9-B1 | Layer 11 chosen using accuracy on eval requests, which then supply the steering result | CONFIRMED | M59:1623-1639 probe accuracy computed on `states["weather_eval"/"music_eval"]`; M59:1709-1712 "layer 11, the later of the two layers where the probe reaches 1.00"; M59:1748-1758 steering on the same `music_eval`/`weather_eval`. NB:2837 probe 1.0 at layers 10 and 11 only. Effect is small (choice between two perfect layers) but selection and evaluation overlap | C/D |
| 5.9-B2 | Figure reports destination frequency as "fraction switched"; random steering changing every music request is impossible given saved counts | CONFIRMED | NB:2959 unsteered music = 20 play_music, 3 set_timer, 1 get_weather; table: random @0.5 gives set_timer 1.000, so 3 requests did not change; M59:1814-1822 says it "changes **every** music request"; M59:1767-1789 plots share == target tool with ylabel "share switched to the other tool" (the 1/24 at alpha 0.125 equals the unsteered baseline) | T/C |
| 5.9-B3 | Attribution conclusion too strong: mean margin +10.4 -> -3.8 but many individual margins stay positive | CONFIRMED | NB:2591-2592 mean 10.444 -> -3.821, median -7.066; viewed functiongemma_attribution.png: about a third of the 30 top-10-ablated points remain above 0; page M59:1506-1516 says "the choice flips"; no name-only/description-only ablation or per-request flip count | T |
| 5.9-B4 | Embedding-size explanation unsupported (gates recalibrated per dim; two extra failed abstentions) | CONFIRMED | M59:967-995 `calibrate_gates` per dim; M59:1115-1121 "With fewer coordinates, unrelated texts end up more similar to everything" with abstention 1.00 -> 0.80 (two requests); no similarity distributions shown | T/D |
| 5.9-B5 | Medical benchmark overattributes: no paired interval for change in advantage; 20 paraphrases give -0.103 [-0.558,+0.361] | CONFIRMED (partly) | M59:2328-2349 "-0.10 nats per token, interval [-0.56, +0.36]" and "a few points of the original lead came from position" (11.7 vs 7.5-10.2) with per-shuffle intervals only; page does call the contamination probe "weak evidence, not proof", so the over-claim is limited to the answer-order and "no sign of memorization" wording | T |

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

### 7.1 Logit Lens, Tuned Lens and Patchscopes
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.1-P1 | New/Bras/Kuala are prefixes, not complete single-token capitals | CONFIRMED | M71:305-308 candidates ("India","New"), ("Brazil","Bras"), ("Malaysia","Kuala"); filter only tests " X" is 1 token; no "Delhi/Lumpur" note anywhere. Also ("Mexico","Mexico"). All 48 kept (NB: "48 country/capital pairs") | T |
| 7.1-P2 | Rank curves condition on the 37 successful prompts only | CONFIRMED | M71:770 `right = correct.nonzero()`; title uses len(right); 37 right of 48 (Q1 output "37 of 48") | D |
| 7.1-P3 | Similar aggregate accuracy does not show neighbours know what bigram knows; no agreement/conditional-win measure | CONFIRMED (partly) | M71:2041-2083 compare only each reader's top-1 agreement with model vs bigram floor; no paired/conditional analysis; page concludes "most of what a neighbour knows is what a bigram table knows" (judgment on strength) | D |
| 7.1-P4 | 38/48 vs 37/48 shown with marginal Wilson intervals on same countries, no paired test | CONFIRMED | M71:2663-2689 wilson_interval per rate only; expected output "38/48 ... 65.7-88.3 / 37/48 ... 63.5-86.7"; page does say "matches ... within what 48 countries can tell us" | T/D |
| 7.1-C1 | Q5 says "same 200 held-out stories" but Pythia reloads first 200 eligible (seed 0), GPT-2 used entries 1600-1799 | CONFIRMED | M71:1335-1336 `all_tokens[1600:]` of 1800; M71:2925 "same 200 held-out"; M71:3160 `load_tinystories_tokens(pythia, n_sequences=200)`; utils.py:32-40 same permutation, takes first n eligible, filter `len(toks)>=seq_len` is tokenizer dependent. The first 200 eligible are not GPT-2's 1600-1799 (and overlap GPT-2's *training* stories). Key (b) unaffected: NB Q5 layer 6 Pythia .028 vs GPT-2 .100 | T (reword) or C (freeze IDs) |
| 7.1-C2 | Page says targets after block 5 cannot decode capitals, but cells reach 25% | CONFIRMED (partly) | M71:2518-2522 says "almost never works ... (at most 25%)" and, in the next paragraph, "a country patched in after block 5 can no longer be turned into its capital". Grid is a PNG so cell values not machine-checked; the page itself concedes 25%, so only the "no longer" wording overstates | T |

### 7.2 Feature Verbalizers
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.2-P1 | Permutation null shuffles true activations over all tokens, destroying window structure (top windows centred on maxima, random windows full-length, simulator position bias); compare wrong explanations on identical windows | CONFIRMED (partly) | M72:1856-1866 permutation_null permutes `true` over the flattened scoring set; scoring_examples = top-5 (max-centred, M72:549-553) + 5 random; M72:1852 "Small simulators often have position biases". But the lesson already has wrong-explanation and noise controls (~0.05), so the "22/30 = specificity" objection is partly met | D |
| 7.2-P2 | Q1 and Q3 depend on individual draws; their own repeats cross answer boundaries (.112-.235, 3-8) | CONFIRMED | M72:3855-3856 Q1 key d (0.18-0.3) value .235, other seeds ".23, .235 and .11" (.11 is interval b); Q3 key b (6-8), "8 and 3" (3 is interval a). EDGES_Q1 [0,.1,.18,.3], EDGES_Q3 [6,9,11,13] | D |
| 7.2-P3 | Intro supplies 22/30, exactly the later prediction question | CONFIRMED | M72:89-91 "22 of the 30 clear the permutation null"; M72:1923-1924 asks "how many of the 30 ... about 10, 20, or nearly all 30?" | T |
| 7.2-P4 | Human explanations use clearest 12 latents plus extra evidence (incl. score-split examples), so cannot identify explainer as bottleneck | CONFIRMED (facts; conclusion is judgment) | M72:2000-2007 states both caveats; M72:2073-2080 and summary 2253 nonetheless conclude "the explainer ... is the main bottleneck" | D |
| 7.2-C1 | Fuzzing can produce identical real/fake prompts or unequal highlight counts | UNCLEAR | Possible by code (M72:2727-2745): active.sum()==0 gives identical unhighlighted texts; fewer candidates than active tokens gives fewer fake highlights. Threshold is 0.25 x global max (top-10 maxima are not guaranteed above it). Not demonstrable from saved outputs; no counts printed | C |
| 7.2-C2 | Successive conditions receive different random negatives | CONFIRMED | M72:2751-2754 one `fuzz_gen` passed to three successive fuzzing_auroc calls, so it advances between conditions | C |
| 7.2-C3 | Summary says 18% and 22 zero-hit latents; outputs show 19.4% and 21 | CONFIRMED | M72:3651-3652 summary "18%... none at all for 22 of the 30"; M72:2947-2955 and NB:3759,3818 "0.194", "Only 9 of the 30 latents fire" (so 21 zero). 22 is the permutation-null count recycled | T |
| 7.2-C4 | Random-ranking AUROC stays .5; .555 is an empirical wrong-explanation control | CONFIRMED (terminology) | M72:3642-3647/2547 "The chance level isn't 0.5. Another latent's explanation gets 0.56": table row .555; page calls .56 the chance level (conflates random-ranking chance with wrong-explanation baseline) | T |
| 7.2-F | Swap matrix .394/.059 diagonal split; column 22850 bright | CONFIRMED | M72:2141-2151 "0.39 ... against 0.06", "22850 column ... 0.15-0.33 ... three other explanations beat its own" | - |

### 7.3 Mini Activation Oracles
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.3-P1 | Closed-set probe scores zero on unseen entity classes; need embedding/copy baseline and sg/pl test | CONFIRMED (facts; baseline is a proposal) | M73:755-758 label -1 "no probe can ever output"; M73:1978 "0% here by construction"; no copy baseline present; M73:2508-2517 table 0.964/1.0 own-token, 0.0 final '.' matches review table | D |
| 7.3-P2 | Fixed-budget explanation of final-token degradation untested; random-position changes centring/input distribution | CONFIRMED | M73:2455-2459 "The reason is the fixed budget" asserted flatly; M73:2402-2415 second oracle also recomputes `center_all` | D |
| 7.3-P3 | Shuffled confidence histograms coincide by construction | CONFIRMED | M73:1879-1884 shuffled = derangement of same vectors; M73:2541-2546 same question for all; multiset of outputs identical, page presents "indistinguishable" as a finding | T |
| 7.3-P4 | Patching keeps aggregate animal accuracy; cannot show only the city changed | CONFIRMED | M73:2914-2924 only "oracle: animal still correct" tracked; M73:2948-2959 "so the patch affects the city and only the city". number/sentiment not measured, no per-example flips | T/D |
| 7.3-P5 | Opener gives away probe comparison; Q4 repeats displayed layer-8 animal accuracy (.44 vs .438) | CONFIRMED | M73:87-88 "a linear probe ... beats the oracle"; M73:2225 "animal 44% at layer 8"; M73:3365 repeats 44%; Q4 key d (40-60%); reveal .438 with 4 phrasings. Q4 stem also says "dip ... around layers 8 and 9" | T/D |
| 7.3-C1 | Random-position centring averages all non-BOS tokens uniformly though training samples positions conditional on family/availability | CONFIRMED | M73:2402-2403 `center_all = t.cat([a[1:] for a in acts["train"]]).mean(0)`; M73:1450-1457 `randint(example.available[family], last_pos)` | D |
| 7.3-C2 | "Everything is at chance before each attribute's token" contradicts saved 71% number accuracy at determiner | CONFIRMED (partly) | M73:2451 unqualified "everything is at chance"; M73:2372-2375 (first oracle plot) reports probe 70%, oracle 71% for number at the determiner and explains the leak. The 71% is for the first oracle; the random-position plot is a PNG, so the exception there is likely but not machine-checked | T |

### 7.4 Mini Natural Language Autoencoders
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.4-P1 | "Ceiling" claim is false (original 92%, class-mean 99.5%); Q5 rationale repeats the error | CONFIRMED | M74:1033 "the ceiling"; M74:1082 "ceiling for any reconstruction"; M74:1188-1190 "number + tense ... 99.5% ... *more* often than the real activation (92%)"; NB:1559 0.995; M74:1214 summary "ceiling of 92%"; M74:4062 "No reconstruction can beat a ceiling of zero" | T |
| 7.4-P2 | Opener says nobody tells the verbaliser what to say, but it has teacher descriptions, restricted vocab, KL to teacher-trained model | CONFIRMED | M74:66-69; warm start `train_verbaliser(av, h_train, facts_train)` (M74:1660-1688), `av_ref` KL (M74:2474-2482), 47-word vocab (M74:2350) | T |
| 7.4-P3 | Opener reveals bag-of-words failure and two-fact surprise before predictions | CONFIRMED | M74:74-76 gives 70% / 17% / 99% and "bag of words ... gets the verb wrong"; M74:1155, 3438 later prediction prompts | T |
| 7.4-P4 | Word-budget: 1/2-word trained 400 RL steps, 4-word reused at 600; single seed; .919 -> .865 | CONFIRMED | M74:3126-3141 `train_full_nla(max_words, rl_steps=400)`; `nlas = {1:..,2:..,4:(av_rl, ar_rl)}`; av_rl via `train_nla(...)` default `n_steps=600` (M74:2441, 2561); M74:3167-3168 transplant 0.919 vs 0.865; seed fixed 0 | C |
| 7.4-C1 | sample_descriptions forces EOS; loss mask includes the forced action at word limit; REINFORCE and KL then score an action never sampled | CONFIRMED (partly) | M74:1600-1609 appends forced EOS after `max_words` sampled words; description_mask (M74:1526-1534) keeps the first EOS slot. M74:2474-2482 `policy_gradient_loss(token_logprobs, mask, ...)` therefore includes log p(forced EOS), a never-sampled action (genuine small bias). KL term (M74:2352-2358, `kl_to_reference`) is an exact expectation over p_phi at a reached state, not a sampled-action score, so that half of the claim is weaker | C |
| 7.4-C2 | Q1 claims a new template but samples the same template | CONFIRMED | M74:3855-3861 "the template that the lesson never used"; code `make_dataset(23040).iloc[5000:6000]` (same function, same seed shuffle; lesson uses `make_dataset(5000)`, M74:345). The sentences are new, the template is not; reveal says "any sentences from the template". Key d, value 0.900 (NB:5755) | T |
| 7.4-C3 | Layer-4 quiz internal train_nla evaluations use global layer-10 test activations | CONFIRMED | M74:2131-2138 evaluate_nla uses global `h_test` and `acts[test_idx]` (layer 10); M74:4132 train_nla(av4,..., eval_every=400) at layer 4; final q5 (M74:4140-4146) uses h4_hat/acts4 correctly. Printed values unaffected (history discarded; NB:5759 transplant 0.000, FVE 0.918) | T (nit) |

### 7.5 Predictive Concept Decoders
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.5-P1 | Experiment does not identify earlier subject tokens as cause; all-position edit also touches continuation; middle panel reuses all-position random control | CONFIRMED | M75:2951-2956 "at all positions ... the story and the continuation"; M75:3306-3314 "GPT-2 can look back at the subject's own tokens, which we didn't touch, and evidently does"; M75:3377-3385 `random_all` reused in both `gpt2_read` and `gpt2_all` | D |
| 7.5-P2 | Q5 says `she` latent is off, but selector filters only plural subject; saved run reports 16% active, so .0791 is a mixture | CONFIRMED | M75:3610-3624 stem "where the she latent is off"; M75:3800 `plural_stories = (test_groups["they"] > 0)...[:150]`, no latent filter; NB:5477-5478 "Q5: 0.0791 -> c", "she latent is on in 16% of the plural stories"; reveal M75:3740-3744 itself mentions the 16% | C (re-key) |
| 7.5-P3 | Sufficiency not free from objective: PCD .106 vs .044 unrestricted; dense probe not a ceiling; PCD .99 vs .93 singular gender | CONFIRMED (partly) | M75:72 "Property 1 comes for free"; M75:2156 table mean .106 vs no-bottleneck 0.045 (quiz M75:3584/3721 says .044, tiny rounding inconsistency); M75:2496 calls the dense probe "the ceiling"; M75:2567-2569 singular 0.93 vs PCD 0.99 | T |
| 7.5-P4 | Loudness experiment also changes training 1,500 -> 800 steps | CONFIRMED | M75:762 default `n_steps=1500`; M75:1124 loudness variant `n_steps=800`; REFERENCE "loud 2-4: 0.03, loud 0.3-0.6: 0.58" (M75:3812-3813) | C/D |
| 7.5-P5 | Q1 says two latents must discard a third concept, though lesson finds mixtures; should stratify by active-concept count | CONFIRMED (partly judgment) | M75:3700-3704 "a k=2 PCD must drop a concept"; M75:1012-1016 "about half of the live latents read mixtures"; no stratified error shown | T/D |
| 7.5-C1 | Normalisation uses mean norm, not RMS, despite "mean squared norm per dimension 1" | CONFIRMED | M75:2017-2020 `act_scale = (x-mean).norm(dim=-1).mean() / sqrt(d)`; comment says mean squared norm per dim is 1. Mean norm = sqrt(d); mean squared norm per dim >= 1 (Jensen), equal only if norms constant | T |
| 7.5-C2 | Expected table .306/.325 vs executed .308/.323 | CONFIRMED | M75:3283-3284 "0.306 ... 0.325"; NB:4778-4779 "0.308 ... 0.323" (also predicted .289/.128/.180 vs expected .282/.127/.181 etc.: table not refreshed) | T |

### 7.6 Automated Interpretability Agents
| ID | Claim | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 7.6-P1 | Agent sees 5 excerpts, one-shot baseline 10; scores differ .013 vs .029 even at zero experiments | CONFIRMED | U6:198-202 `top_activating_examples(acts, 5)`; part2 solutions.py `explain_units(..., k=10)` (called at M76:1941-1943 with default); M76:2007-2012 "starts at 0.013 ... 0.029 and 0.014" | D |
| 7.6-P2 | Fixed random label = stripes at .75 MSE vs .3125 expected; confirming policy spends zero probes | CONFIRMED | M76:465 HYPOTHESES = red, circle, red-and-circle, stripes; M76:1413-1417 MSE 0 / .25 / .75 (red .25, circle .25 by symmetry: mean .3125); NB:3256-3257 "confirming policy: 0 experiments"; "fallback red, error 0.25" | D |
| 7.6-P3 | Intro gives away three predictions; Q4 asks the two-call score already printed (.117); rerun .115 same interval | CONFIRMED | M76:44-51 intro states 0.0/0.25/0.75, "two probes", 0.067 and 0.145 at four, 0.029; M76:2010 "(0.117, 0.086, ...)" at k=2; Q4 key c (0.08-0.14); NB cell 120 "Q4: 0.115" | T |
| 7.6-P4 | Play cell promises eight experiments and explanation comparison; runs six, prints no explanation | CONFIRMED | M76:2028-2030 "Compare the explanation after 8 experiments with the one-shot"; M76:2046 `run_llm_agent(..., 6)`; loop prints only experiment records; NB cell 107 shows 6 records | T |
| 7.6-P5 | Exercise effort goes to rendering/sensor/MSE/first-survivor; feedback prompt lives in a helper | CONFIRMED (partly judgment) | Fact: feedback prompt "Experiments you ran on this feature..." is in `TextFeatures.explainer_messages` (U6:216-229), not an exercise; the effort-allocation claim is taste | D |
| 7.6-C1 | Only one planted call adds information, despite claim of two | CONFIRMED | M76:1888-1895 "first call repeated the observation we already had" (NB cell 97: exp 1 = red circle plain, activation 1), only the red square is new; same paragraph says "four calls, two of them informative" | T |
| 7.6-C2 | Substring matching accepts "not red-and-circle" | CONFIRMED | M76:1862-1872 `if "red-and-circle" in reply: return "red-and-circle"` | C |
| 7.6-C3 | Declining policy labelled "indistinguishable" though separating probes exist | CONFIRMED | M76:1053-1060 reason falls through to "indistinguishable" whenever policy returns None with >1 survivors and calls<budget; NB:3256 "0 experiments, reason indistinguishable, survivors ['red','circle','red-and-circle']" while the controller separates them in 2 probes | C |
| 7.6-C4 | Array-valued JSON tools raise uncaught TypeError | CONFIRMED | Ran the repo's own solutions.py render_scene/validate_action/parse_backend_action on `{"tool":["activation"],...}` and `"color":["red"]`: TypeError "cannot use 'list' as a set element (unhashable)". parse_backend_action's try only wraps json.loads; run_llm_agent (M76:1695-1707) catches only ValueError. Needs the LLM to emit such JSON (not observed in saved runs) | C (outputs unchanged) |
| 7.6-C5 | Text activation scores can exceed 10 or divide by zero | CONFIRMED (partly) | U6:114-127 `value = 10*acts[j]/self.scale`, unclamped while TEXT_TOOL (U6:170-172) says "from 0 to 10": any probe above the explain-split max gives >10. Divide-by-zero needs scale==0, impossible for pick_latents latents (density >0.1% on same split) but possible for a user's play-cell latent that never fires on `pile[:1000]` | C |

### Cross-lesson quiz baselines (both reviews)
| ID | Claim (<=20 words) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| Q-g1 | Constant-letter table for 0.6–5.9; `c` everywhere = 102/161 (63.4%) | CONFIRMED | Hand-verified 0.6 (d 13.5/17) and 1.6 (c 9.5/11) with quiz.py; a script that parses every master's Quiz key reproduces all 12 rows and 102/161 exactly | D |
| Q-g2 | Constant-letter table for 6.1–7.6; `c` everywhere = 103.5/139 (74.5%) | CONFIRMED | Same script reproduces all 11 rows (e.g. 6.3 d 7/8, 7.3 d 8.5/10) and 103.5/139 | D |
| Q-sub | `Interval.grade("cd"/"bc")` full credit via substring membership | ALREADY FIXED | Present in snapshot quiz.py:68 (`answer not in OPTIONS`); fixed on live branch | - |
| Q-g2-dates | Saved notebooks predate the scorer's printed constant-letter line | UNCLEAR | Not checked; it does not affect correctness | - |

**Taste and signature-figure claims, not adjudicated:** all 23 lessons (each lesson's "Signature"/"Figure" and "Best change"/"Change" paragraphs), plus 5.1-B5, 5.2-B5 and 7.6-P5.
