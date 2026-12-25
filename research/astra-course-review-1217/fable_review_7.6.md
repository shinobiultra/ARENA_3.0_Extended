# 7.6 Automated Interpretability Agents: review (Fable 5.2)

**V** = run on CPU, **R** = read only. Lines are `master_7_6.py` unless a file is named.

## 1. Score: 6.5 / 10

For: a sharp question, a clean planted-to-real arc, honest controls; Part 3's ideal-reader numbers reproduce exactly (V). Against: the headline result depends on the test set's composition; the agent is never improved (original 3.4 gives elicitation a whole part); the lesson ends on an under-powered null told as a finding; two quiz keys hang on floating-point ties; no Expected-output dropdowns, so the Part 2 table is never shown.

## 2. Signature figure

The left panel reads in ten seconds (orange takes over after call 3): a "huh", not a "woah". The middle panel is true by construction; the right one takes a minute. Stronger, from the same grids, rendered: top excerpts fire on 98% of cells, the same words after "He wrote the word" on 28%, the same contexts plus " table" on 12%; 37 of 59 latents need both. Keep Qwen's call map as the second act.

## 3. Findings

1. **V. "More top excerpts make the reader worse" (1456, 2003) holds because 88% of test sentences are recombinations.** On held-out top excerpts the error falls from 0.271 to 0.066 (controller 0.119); on edits it rises from 0.243 to 0.350. It also vanishes at sigma 1.5.
2. **V. Q1 and Q2 keys rest on floating-point ties** (2191-2192, 2210): 0.2222222222222222 against 0.22222222222222224. By the stated rule (first on a tie, 405) Q1 is c. `w @ p**2 - mean**2` passes every test and gives c; `np.average` gives Q2 = b. Either crashes the key check (2333); the first also changes the trace narrated at 564.
3. **R, plus run 1. "Neither score noticed" (1977) is not supported.** The edit-score interval is about ±0.10 around a control effect of +0.099. Explanations from Qwen's own experiments score highest in both runs (+0.087 [−0.015, +0.190]; run 1 +0.071 [−0.005, +0.145]), and run 1 has disagreement above random edits [+0.006, +0.112]. The page may say the scores can't resolve an effect as large as the control. The causal story (1987) rests on two anecdotes.
4. **R. 7.2:** its simulator and scores are imported, not repeated. But this explainer scores 0.10 where 7.2's scored 0.31 (1374), unexplained.
5. **Agent comparison, R (by-construction parts V).** The controller chooses with the scoring reader's own rules and sigma. Qwen gets one greedy prompt, no repeat check, and an error that doesn't list the letters (`utils.py:257`). "1.34 against 0.42" (1746) is by construction; top excerpts score 0.68, above Qwen, yet they hurt. The fixes sit in the Bonus (2408, 2452).
6. **V. Controller against random (1543) depends on the threshold:** −0.016 [−0.025, −0.005] at 0.5, +0.049 [+0.020, +0.080] at 5.
7. **V. "Wrong answers" are all zeros:** the neighbour latent fires on 0.0% of probe cells.
8. **V. Tests accept** a `call_information` that never updates weights (`tests.py:200`; top excerpts then outscore the controller), an identification threshold of 0.5 (45), and a 90% interval (193). None of ten correct variants was rejected.
9. **R. Predictions:** the signature's (1664) is given away by Part 2 and by construction; the Part 2 table (1074) has none.

## 4. Quiz

A constant c or e earns 3/11, 27%. Q1, Q2: finding 2. Q3 (V) reproduces 0.186 and is derivable; resampling latents leaves d 19% of the time. Q4 (V): 60%; ten seeds give 52-67%, all c. Q5 (R): one greedy run, 69% against an edge at 60%; "three new ideas per latent" predicts about 60%.

## 5. Build and judge

Judge: yes. Same budget, same reader, random baseline, wrong answers and the positive control are well taught. Build: only the loop. No agent here works, the model never proposes hypotheses, and the Bonus default sends one sentence eight times.

## 6. Recommendation: merge after fixes

Required: tie-proof Q1 and Q2 and correct the Q1 Reveal; show the split by test-sentence kind and reword 1456 and 2003; reword 1977-1991 and score all test sentences; add a never-updated case to `test_call_information`; add Expected-output dropdowns.

Optional, by value: a repeat check and kinder error as a second Qwen run in the core (this lifts it towards 8); the new signature; a prediction before the Part 2 table.

---

## Files

- Candidate signature figure: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l76/alt_signature_one_edit.png` (script `alt_figure.py`)
- Evidence score split by kind of test sentence: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l76/alt_split_by_test_sentence.png` (script `alt_split.py`)

## Appendix: what was run (all CPU, `CUDA_VISIBLE_DEVICES=`, 2 threads, one process at a time)

Nothing in the worktree was edited. Qwen parts were judged from the stored outputs of the solutions notebook (`shipped_outputs.txt`) and from run 1.

| Script | What it checks | Result |
|---|---|---|
| `p1_planted.py` | Part 1 numbers; Q1 and Q2 under five equivalent `probe_disagreement` and three `hypothesis_weights` implementations, all passing the lesson's tests | Solution: Q1 = 1 experiment (green circle first), Q2 = 2 units. Moments form: Q1 = 2 experiments (orange circle first), Part 1 needs [3,3,3,4,3,3,4,3,3] instead of [4,4,3,3,3,3,3,3,3]. `np.average`, loop, einsum: Q2 batch = orange octagon, orange circle, red octagon, red square, 3 units |
| `build_grids.py`, `build_grids2.py` | Rebuild the 64 edit grids from `utils.py` | 59 pass the positive control; 97% / 27% / 13% as printed |
| `p3_repro.py` | Evidence curves, paired bootstrap, Q3 | Every printed number matches (0.187, 0.258, 0.155, 0.147, 0.416; +0.070, −0.041, −0.111, −0.102, −0.009; Q3 0.186). Q3 over resampled latents: 95% [0.153, 0.220], outside d 19% |
| `p3_checks.py` | Test/probe overlap; split by test-cell kind; baselines; sigma and threshold; random baseline variants; wrong answers | 36 of 3,445 test sentences also occur in a probe grid, the controller observed none (clean). Split: held-out top excerpts 12% of cells (start 0.271, top 0.066, random 0.156, controller 0.119); edits of excerpts 48% (0.243, 0.350, 0.220, 0.232); unrelated 40% (0.107, 0.213, 0.091, 0.072). "Never fires" 0.452; best single explanation 0.145. After six top excerpts 45 of 59 latents have the same posterior. Sigma 0.3: controller 0.190 against start 0.187; sigma 1.5: top − start −0.005. Threshold 0.5: controller − random −0.016 [−0.025, −0.005]; threshold 5: +0.049 [+0.020, +0.080]. Controller significantly better than a single random draw in 4 of 20 draws. The neighbour latent fires on 0.0% of probe cells |
| `p3_more.py` | Downstream effect of accepted wrong solutions; floors | Threshold 0.5: 293 calls instead of 354, error 0.150 against 0.147. Information per latent, solution: controller 1.34, random edits 1.02, top excerpts 0.68; never-updated weights: 1.34, 1.22, 1.45. Best mixture of the nine rules: 0.096 |
| `p3_claims.py` | The page's statements about latents 11476, 19344, 6699, 15219, 11108 | All hold |
| `q4_pass.py`, `q4_eval.py` | Q4 at layer 2 over ten draws of 64 latents and 1,500 candidates | Seed 0: 55 pass, 60.0% (as printed). Seeds 0-9: 51.7% to 66.7%, all c. 969 passing candidates: 56.4% |
| `mutations.py` | 21 further wrong variants and 10 correct ones against `tests.py` | Accepted wrong: absolute instead of squared error (harmless on 0/1 data), budget checked before identification, identification threshold 0.5, fallback to an earlier JSON line, tool name containing "activation", any system message, catching every exception, forgetting cell 0 (harmless), 90% interval, normal approximation, `call_information` with weights never updated, a prompt that never says what 0 means. All 10 correct variants accepted |
| `pytest tests/test_lesson_7_6_agents_oracles.py` | The repository's focused tests | 47 passed |

Not run: anything with Qwen (Part 2 table, Qwen's calls, explanation scores, Q5, the Bonus cell).

## Smaller notes that did not fit the 700 words

- `master_7_6.py:1861` says the number of observations is the same for every source, and the next sentence says Qwen's repeats and rejections add no line.
- `master_7_6.py:628`: `np.argmax(curve >= 0.9)` prints 0 for a policy that never reaches 90%; the random policy reaches it only at the last step (0.922 at 20; 0.904 to 0.921 with other seeds).
- Some probe contexts are a single token or empty (latent 6699 has `'Ne'` and `''`), because the excerpt's firing token is at the start of its document.
- The Part 2 reader is never given decisive evidence, and "red circle" is both the first option and the first result line, so a position bias is not ruled out.
- The controller itself spends 63 of its 354 calls on other top excerpts.
- The best single explanation gives 0.145 and the controller 0.147, which backs the page's "limited by its explanations" (1543); the best mixture of the nine rules gives 0.096.
- Q4 over all 969 passing layer-2 candidates: 56%.
