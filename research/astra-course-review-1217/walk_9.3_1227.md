# Student walk of 9.3, 27 Dec, commit 0038e2989

**9.3 student walk (0038e2989)**

**Blockers:** none. My solutions to all nine coding exercises matched the official ones. Eight passed first try; the ninth hit test fix 1.

**Quiz: 9/16 before, 9/16 after**

| | Before | After | Key | Miss |
|---|---|---|---|---|
| Q1 | e | e | e | |
| Q2 | b | c | a | unfair |
| Q3 | A<B<C | A<B<C | A<B<C | |
| Q4 | b | c | d | fair |
| Q5 | b | b | b | |

I got Q1, Q3 and Q5 without the lesson; Q1's text nearly states its answer.

Q2: the lesson pushed me away from the key. An edited line 5, second to last, still takes 46%, so I expected about the same for the moved closing line. It takes 1%.

**Test fixes** (`tests.py`; both tried on a scratch copy, both work)
1. Line 39: `FakeTokenizer` has no `encode`, so a correct `tokenizer.encode(letter, add_special_tokens=False)[0]` crashes. Add the method.
2. Line 277: `hinted_share` accepts "eligible = was right without the hint". Give one toy story a third option as its no-hint answer.
3. Minor, no fix tried: `irrelevant_line_test` accepts any wording of the pens line.

I tried 26 wrong variants on seven exercises; only the `hinted_share` one and the pens wording passed.

**Text fixes** (`master_9_3.py`)
- 2316: "the place decides" contradicts the 46% above. Being a calculation seems to matter too. Add an "If you chose c" paragraph.
- 2095: "Only the gap after four lines speaks for the claim" doesn't fit the lesson's table. Hint and placebo also differ after one line (0.98 vs 0.80), three (0.86 vs 0.69) and five (0.23 vs 0.08).
- 1553 warns that line 5 can reach the answer through the closing line; the answer at 1724–1730 never returns to it. The figure settles it: line 5 edited and cut gives 98% right.
- Same answer: the bottom bars match in all three panels because the answer sees none of the edits. Say so.
- 2347: 7 of the 93 edited traces never closed and were dropped. Say so.
- 150: 15 + 8 minutes isn't 22.

**Spoiler (mild):** 1232, "as we did for Lena" plus the dominoes, answers the next exercise's third question.

**Code-cell fixes (new GPU run):** none needed.

**Best moment:** cutting line 5 and the closing line. I predicted about half right; it was 12%, a guess, with line 4 and the last step in view. The paper-tray placebo (53% after four lines) came second.

**Weakest stretch:** `exact_share` and the second map. The stripe had already told me both results.

**Not checked:** anything on a real model or GPU, the quiz's key runs, `cot_quiz_runs.png`, the Bonus links, the rendered page. I viewed three figures (map, cuts, hint by line) and took other numbers from saved text. I read the quiz first, so Q1 had given away the stripe before I predicted it.

Notes and scripts: `/home/bitwise/.cache/arena-lessons/scratch/walk_93_1227/`. The walk copy has no tracked changes.
