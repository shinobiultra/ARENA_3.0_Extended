# Verified: Chapter 5 findings, lessons 5.1-5.5 (review_g1.md lines 84-162)

Repo snapshot: .../.claude/worktrees/astra-b28. Masters: infrastructure/chapters/chapter5_modern_architectures/master_5_N.py (`m5N`). Notebooks: chapter5_modern_architectures/exercises/part*/ *_solutions.ipynb (`nb5N`).
Fix class: T = text only; C = code change, lesson needs fresh-kernel re-run; D = design decision. Constant-letter quiz percentages skipped as instructed.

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

## Summary lines

Blockers: 5.4 (a) `mamba_ssm` imported unconditionally in the required Part 1 parity cell (m54:1023, run at m54:1050), contradicting the CPU-only Setup, fails on a clean env without `--extra cuda-kernels`; (b) required released-model parity (m54:4419) loads weights with `local_files_only=True` before anything downloads pytorch_model.bin (first download is at m54:4470, later), fails on a cold cache. Neither reproduced by actually removing packages/cache (code-reading; mamba_ssm is installed in this venv). No blockers found in 5.1-5.3, 5.5.

Taste-only claims in: 5.1 (Signature, Best change, B5), 5.2 (Signature, Best change, B5 standard/linkage), 5.3 (Signature, Best change), 5.4 (Signature, Best change), 5.5 (Signature, Best change).
