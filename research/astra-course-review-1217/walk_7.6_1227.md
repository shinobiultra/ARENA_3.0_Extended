# Student walk through 7.6, 27 Dec, commit cd0eb36b1

**Walk 7.6: no blockers. My quiz score is void except Q1.**

M = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/walk-7.6/infrastructure/chapters/chapter7_activation_to_language/master_7_6.py`; `tests.py` is in the lesson folder.

**Quiz: 1/1 valid, Q2–Q5 void.** My mistake: I opened `media/quiz_runs.png` with the questions, and it plots the results of Q2–Q5. Q1 (c, 95% sure) isn't in it and was right. Other lessons use the same file name, so warn walkers in the brief.
Answerable without the lesson: Q1 and Q2 yes (pure logic), Q4 and Q5 partly, Q3 no.

**Confusions**
1. M:1837 (text): "An agent has to beat [random edits] to show that it *chooses* well". No answer or summary says that Qwen failed: +0.016 [-0.003, +0.036] told, +0.030 [+0.002, +0.057] blind. Add one sentence to the answer after M:2270.
2. M:2529 (text): the summary says the blind reader does "no better than one guess". The lesson had just shown that a straight-line correction puts every source slightly below the control. Add "until its overconfidence is corrected".
3. M:870 (text): random beats the controller on `any thing` (1.9 against 3), and the answer doesn't mention it.
4. M:1605 (text): the success criterion uses a score that first appears about 30 cells later. Describe it in one line there.
5. M:58 (text): "Which of the three would you bet on?" is never explicitly settled.

**Tests** (all three are test fixes)
- `tests.py:275` rejects a correct `repair_tool` whose refusal also lists all words ("1, 2, 3"), because of `"2, 3" not in message`.
- `test_repair_tool` accepts a wrong tool that remembers only the last answered cell. Repeat an older cell after `tests.py:280`.
- `test_explanation_messages` (`tests.py:345`) accepts a prompt that never says what 0 means, though M:2315 asks for it.

Seven other wrong variants were rejected, with mostly helpful messages.

**Spoilers**
- M:1779 and M:1804: the names `told_predictions` and `told` give away "how could the reader know?" before it is asked. I suspected the leak from the name alone. Use a neutral name until that exercise. This changes code cells, `tests/test_lesson_7_6_agents_oracles.py` and probably the page, but no results.
- Mild: the legend and printout of the repair figure name the "He wrote the word" row, which answers half of its prediction.

**Best moment:** one menu line moves, and Qwen's share in that row falls from 99% to 0%. I had predicted 25%. Close second: the crossing lines of told against blind. "Needs both" being the largest group (37 of 59) also surprised me.

**Weakest stretch:** Part 4 from the three-panel figure to the explanation scores. It has long given code cells, a figure with ten sources in three panels, and a late correction step.

**Length** (my guess for a human, not timed): Part 1 25 min, Part 2 45, Part 3 55, Part 4 70. I wanted to skip `edit_predictions`, the `spread_tool` cell and the plumbing in Part 4.

**Exercises:** all 14 coding exercises passed first try on CPU, and I answered the no-code one. My solutions match the official ones in substance. No page gave away code before I had to think. I read ahead to save Python starts, so my predictions for Qwen's planted-unit reading and for told against blind were not clean.

**Not run:** anything that needs GPT-2, the SAE or Qwen, including "you against the controller" and the quiz's check cell. I used the saved outputs. I checked Q1 and Q2 with my own code.

Notes and scripts: `/home/bitwise/.cache/arena-lessons/scratch/walk_76_1227/` (`notes.md`, `sol.py`, `t5.py`). I edited nothing in the worktree.
