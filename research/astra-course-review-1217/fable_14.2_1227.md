# Fable's review of 14.2, 27 Dec, commit 92fcda1ac

**Lesson 14.2: 8/10. Merge after named small fixes.**

Parts 1 to 3 are original-ARENA quality. The weak spot is Part 4.

**Must fix: changes a code cell and results**

1. **(b) The wrong-pasts control cannot fail.** `master_14_2.py:2269`, results `:2391`/`:2398`, disclosure `:2415`, objective `:134`, summary `:2437`. With a new random past every step, input and target are independent, so the best answer is one constant map and the contrast is 0. All six rows read `-0.000 (-0.000, +0.000)`: R9 check 1. The preset limit (0.1, in the author's pilot script) was missed by the fixed-partner version. From the author's cached pilot maps, its five seeds range from -0.006 to +0.151 (means 0.04 and 0.07 for the two speed pairs, against 0.96 and 0.89). The saved nets reproduce the wrong partner's sheet (map correlation 0.78; 0.37 for an unrelated clip), and two seeds' fast-minus-slow maps correlate at -0.37. So it's memorisation noise, not a leak; the limit was too tight. Restore the fixed-partner control over several pairings and seeds, and report the miss as a result. Keep the resampled row as "what no information looks like" and say its zero is guaranteed. The text-only minimum is that sentence plus the fixed-partner numbers.

**Must fix: text and tests**

2. **(a) The target contains the answer, and the lesson only half says so.** `:2302`, `:2408-2410`. Each arm returns its answer sheet's score: the "seen" sheet scores -0.008 and its predictor +0.004; the "there" sheet about 0.94 (the visible ball's; its own value isn't printed) and its predictor 0.958. The "seen" arm can't come out otherwise, so the paired difference adds nothing. The prediction prompt (`:2304`) and the final table row are right. Missing: a sentence that the only open outcome was whether "there" fails, and the sheet's own contrast as the ceiling (one code line). A linear ridge map from the flattened past already reaches 0.51 and 0.43 on the cached tokens.

3. **(d) Fair sentence by sentence (`:2419`, `:1447`, Bonus), unfair by three omissions.**
   - `:1469`, `:1591`: Part 3 never says the released predictor was trained on tube masks (taught at `:2462`) and 64-frame clips, so it was never asked for a whole future. That makes the moving ball the bigger surprise and the dropped ball less diagnostic.
   - "Object permanence" appears only in the reading list (`:3496`), and Garrido et al.'s positive result only as a Bonus puzzle (`:3488`). The table (`:2977`, `:2980`) needs one line: final-layer tokens, a linear readout at the place, 16 scenes.
   - `:2603` says V-JEPA's code uses the layer target, which then collapses in the toy (`:2939`, `:2962`). Nothing says the released models train with it.

4. `:1319`, "a small part of the effect could still be a ball": the interval's upper end, 0.300, is 55% of 0.544.

5. `tests.py:356-369`: a `SmallVJEPA` whose "layer" target is the raw tokens passes, because the encoder ends in a fresh LayerNorm.

**(c) Simple rule.** It's in the signature: both constant-speed paths, "stays where it was", and the left column as yardstick. The contrast scores last-seen at 0 by design. Only Part 4's figure (`:2363`) lacks the "stays" line and the ceiling.

**(e) Aha figure.** The five-second figures are the 2x2 encoder map and the right panel of `speeds.png`. The declared signature (`:1623`) changes network and bar together between its middle and right columns, and `:1696` then warns against that comparison; it took me about 15 seconds. Suggested closing figure for Part 4, from maps the learner has: one clip behind the bar, columns for encoder, released predictor, trained on seen, trained on there.

**Optional.** Part 5 is detached: 12 of 25 GPU minutes, and no trained model is asked the lesson's question (`:2947`).

**Ran (CPU):** the ten exercise tests; 44 wrong solutions (42 caught, one equivalent shortcut, the gap in point 5); 71 repo tests; mask tokens from the cached checkpoint and `mask_index=1` in the library source; the analyses above on the author's cached pilot tokens and nets (same recipe, another draw of training clips). Quiz taken blind: 5/12; constant letter 30%.

**Only read:** every lesson number, from the saved solutions notebook, which matches the page. No V-JEPA 2 forward pass or training was re-run.

Paths: master `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-14.2/infrastructure/chapters/chapter14_jepa_world_models/master_14_2.py`; tests `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-14.2/chapter14_jepa_world_models/exercises/part2_vjepa/tests.py`; my scripts and this report in `/home/bitwise/.cache/arena-lessons/scratch/fable_notes/l142_1227/` (72 KB; worktree left unchanged). Cached data I used, read-only: `/home/bitwise/.cache/arena-lessons/scratch/s14_2/p21` and `/home/bitwise/.cache/arena-lessons/scratch/s14_2/p23`; the preset limit is in `/home/bitwise/.cache/arena-lessons/scratch/s14_2/work/pilot22.py`.
