# Student walk of 14.2 (final), 27 Dec, commit fa8bfc485

**14.2 student walk (fa8bfc485)**

**Blockers:** none. My solutions to all 9 tested exercises passed first try.

**Quiz**

| | Before | After | Key |
|---|---|---|---|
| Q1 | moves | moves | moves |
| Q2 | d | d | d |
| Q3 | c | c | c |
| Q4 | b | a | a |
| Q5 | d | e | e |
| Score | 7/12 | 12/12 | |

Both misses were fair, and Parts 4 and 5 fix them. Q3 is worth 3 points but can be answered from its own text. After the lesson, Q2 and Q5 were still near coin-flips for me (confidence 0.4 and 0.5).

**Test fixes** (49 wrong variants, 8 exercises; 3 passed, 2 of those mathematically equivalent)
- `test_fit_ball_detector`: accepts `min_gap` applied to unrounded columns. On the lesson's paths that drops slice 5 (raw gap 1.96). Plant such a pair in `_planted`.
- `test_small_vjepa`: if the target encoder isn't a copy, the message says "yours moved 0.010 of the way", exactly what it asks for. Check equality at the start.

**Text fixes, `master_14_2.py`**
- 2088: "agree in almost everything the model gets to see" is wrong for the slow ball. The bar covers 21% of it in frame 0 and 88% in frame 6. Line 2146 also mentions frame 7 only.
- 1165: "Plot both numbers", but `tracking` returns three.
- 3206: gives no weight decay; the solution uses 0.04 (3261).
- 3340: the layer target collapses here, yet V-JEPA 2 trained with it. That it didn't collapse is only said in the bonus (3974). Add a sentence here.
- Spoiler, 146 (repeated in Part 5's header): the objective answers the question at 3157.

**Code-cell fixes (GPU run):** none needed.

**Best moment:** the ghosts. A 5% ball scores 0.857, a hidden one -0.008.

**Weakest stretch:** the end of "Look for the shortcut": seven rows, five panels, then two rounds of interpretation.

**Cut first:** 2739–2753, the question with the comparison table (282 words). Learners lose the caveat for each rule and "losing isn't proof of the opposite"; keep that as one sentence. Next: 2600–2601, the control's history.

**Closing figure ("One ball, five answers"):** yes, it lands. Three columns go dark and two carry on. Why column 4 differs from column 3 needs the text.

**Not checked**
- I read the exercises notebook in bulk, summaries included, before writing my figure predictions. Only the numbers were blind, so my surprise is weak evidence. Both quiz rounds were written before I opened the key.
- I didn't code the ghosts, "try to break it" or "run the experiment"; I only read their solutions.
- `train_and_watch` ran for 4 steps (1.4 s each on CPU). All model results come from saved outputs.
- I viewed 4 of the 12 figures: signature, five answers, opponents, bar futures.

Notes and scripts: `/home/bitwise/.cache/arena-lessons/scratch/walk_142b_1227/`
