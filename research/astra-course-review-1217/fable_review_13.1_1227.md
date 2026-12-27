# Fable 5.2's review of 13.1, 27 Dec, commit fd86cb27b

13.1 review: 8.5/10. Recommendation: merge after named small fixes (all fit into the run that is already pending).

Paths: master = /home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-13.1/infrastructure/chapters/chapter13_image_generation_interpretability/master_13_1.py; tests.py and utils.py are in /home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-13.1/chapter13_image_generation_interpretability/exercises/part1_diffusion_cross_attention/.

As a learner: the opener, the lie to the toy, block against delete (39 of 54 against 8) and the contest each surprised me, and the parts read as one investigation. It meets R9: 14 exercises, one without code, rival outcomes in the opener, claims paired with tests at the end. As a researcher: the controls can fail, and the colour-mask baseline is reported although it beats the method. Every number quoted in the master matches the saved run.

MUST FIX: text and tests
1. The notebooks aren't built from the master. Both committed notebooks predate the last two master commits and show the learner literal `TRAIN_ANSWER`, `MAP_SENTENCE`, `MAP_PARAGRAPH` and eight `FILL_*` boxes. The master has `FILL_BOX1` to `FILL_BOX8` open (master:1077, 1321, 1674, 1897, 2098, 2501, 2651, 2943). The contest cell's prints changed after the run (master:2906-2923), so box 8 needs the run; then `fill_expected.py 13.1 --write`, rebuild, re-check the numbers.
2. tests.py:89 accepts `t.randint(1, T)`, which never draws step T. That is the slip the hint names, and sampling starts at T. Assert `max == 50 and min == 1`.
3. "One against 76" (master:2970, 3592) is wrong: tokens before the word are identical in both prompts (the lesson's own bar chart shows zero change), so 69 to 74 tokens took a side.
4. Two edge cases the task states are untested, and wrong versions pass: `remove_word` matching "cube" in "cube," (tests.py:505) and `mask_iou` returning nan for an empty union (tests.py:400).
5. master:2968 says the brown wall makes the 13 own-token wins "too many". The same error inflates the others' wins whenever red is their colour. On three thumbnails of the lesson's figure whose prompts have no "red", the lesson's `colour_mask` calls 33%, 73% and 80% of the picture red: brown wood has hue 19-20, the edge of the range in master:1765.

MUST FIX: code cells or results (with the pending run)
6. The block result is three printed counts without a picture (master:2631-2640); R9 asks for one raw example before a statistic. Show one word's original, deleted and blocked pictures first.
7. `bootstrap_by_prompt` (utils.py:458) treats prompts as independent, but there are four seeds and layouts repeat: about 20 of the 37 missing-word pictures show an object cut off at the left edge. Print by-seed values for the pointing gap (master:2059-2062) and own minus rival (master:2467-2472), as the contest already does.
8. Print the block, delete and contest counts by colour, so the brown-as-red cases show. In the quiz run red survives most under B (0.94 against 0.77 to 0.83).

OPTIONAL
- Part 3 figure: at reading size the false-word row is nearly dark in most columns, while the answer says it "lights up the coloured object in most columns" (master:1639). Add a row on its own colour scale (utils.py:550).
- Setup gives no total; the saved run took 23:54 (master:178).
- A CPU generator in `lie_about_the_colour` passes the tests and would fail on the GPU; name the device at master:1535. List the `ColourWord` fields at master:1864.
- The dotted "predicting zero" line lies on the top frame (master:1055). The Q3 panel mixes 54-word and 108-word bars (master:3525).

WHAT I RAN (CPU only)
- 13.1 oracle suite: 98 passed. Quiz layout, calibration, prerequisite and stub tests for 13.1 pass; the best constant letter earns 4 of 16.
- 43 variants of my own: 26 rejected, 17 accepted. Three of those are the holes in items 2 and 4; the rest are valid or harmless (`>` for `>=`, replicate padding).
- 21 correct solutions written differently: all accepted.
- A dry run of `fill_expected.py`, the lesson's `colour_mask` on crops of its figure, the saved outputs against the text, and all 16 PNGs by eye.

ONLY READ
- Everything on the GPU: Stable Diffusion, training, the quiz key runs, Q4's mechanism. The GPU generator failure follows from PyTorch's rules, not from a run.
- R9: the worktree's AUTHORING.md predates it, so I read it from integration/extension with git diff.

Nothing committed or pushed; the worktree is clean.
