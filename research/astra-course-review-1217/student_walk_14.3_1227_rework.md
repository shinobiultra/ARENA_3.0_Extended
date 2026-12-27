# Fresh student on 14.3's reworked part and quiz, 27 Dec, commit 7fb3a3bcd

**14.3 walk: merge after two named fixes (rule test; "Part 2" slip). Neither needs a new GPU run.**

**Quiz: 15/15**, answers written before opening the key.

| Q | Mine | Key | Answerable without the lesson? |
|---|---|---|---|
| 1 | c | c | Partly: baseline 0.73 is given and c is the natural guess |
| 2 | b | b | No |
| 3 | A = B < C | same | No; the natural guess is A < B < C |
| 4 | B < A < C | same | Order guessable; the gap between A and C isn't |
| 5 | d | d | No; needs the tolerance and goal offsets |

All five follow from the lesson, Q1 least firmly. My CPU rerun of the rule matches: 1.00 / 1.00 / 0.33 at gains 1 / 1.3 / 2, red blob 0.04, large grey blob 1.00.

**Exercise:** passed first try. The tests caught 14 wrong versions; two passed (fix 1).

**Code fix (no results change)**
1. `tests.py:527-540`, `test_rule_action`, accepts `tanh` instead of clipping, and scaling both joints together. On the quiz problems at gain 2.0 these solve 0.93 and 0.52, so the key check (master:3291) would stop with an error. Add rows `[-1.5,-0.4]→[-1.2,-0.1]` and `[-1.8,0.2]→[-1.6,1.2]`, tolerance 0.15. I checked that this rejects both; correct solutions stay within 0.07.
2. Optional: solutions notebook cell 39 still shows a `UserWarning` from the old loss test. Clear it.

**Text fixes (master_14_3.py)**
- 3665: "In Part 2, three imagined steps" should be Part 3. This is the only contradiction I found in the reveal or Bonus.
- 2387: say each joint is clipped on its own.
- 3200: "up to a gain just below 2" needs "given enough steps"; at 1.9 the rule solves about 0.8 in ten.
- 3164: the reveal says nothing to those who chose c.
- 2178: 0.72 against 0.58 gives "0.13"; mention rounding.
- 2498: the bold question gives away the prediction just above it.

**Best moment:** the rule beats your planner 1.00 to 0.72, then a red blob drops it to 0.04.

**Weakest stretch:** cells 80-105, five result tables in a row with no coding.

**Not checked:** planner and predictor numbers (saved outputs only), exercises in Parts 1-3 and the Bonus, the rendered page, paper citations.

Notes: `/home/bitwise/.cache/arena-lessons/scratch/walk_143b_1227/notes.md`
