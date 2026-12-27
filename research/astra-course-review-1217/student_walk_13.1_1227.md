# Student walk of 13.1, 27 Dec, commit fd86cb27b

**13.1 student walk. All 23 core tests passed first try, but unfilled placeholders block the merge. I have no valid quiz score: I printed cell 161, which holds the key, before writing any answers. The quiz needs a fresh walker.**

`page` = `instructions/pages/01_[13.1]_….md`. The placeholders are in both notebooks too, so fix the master and rebuild.

**Blockers (text)**
1. Placeholders the learner sees:
   - Eight "Expected output" boxes show a literal `FILL_…`: page:809, 1010, 1283, 1461, 1618, 1921, 2027, 2243.
   - Three answers contain `TRAIN_ANSWER` (818), `MAP_SENTENCE` (2253) and `MAP_PARAGRAPH` (2264).
   - Fix: fill them from the saved run.
2. The prose quotes numbers that differ from the saved outputs. Update to:
   - 1293: next-scene control 0.12 → 0.15. The grey object's "0.00" holds only for the true word; the false word gets 0.02.
   - 1628–1632: 83% → 82%; 13% → 14% (also 2443); 0.008/0.014 → 0.007/0.012.
   - 1932: 0.43/0.26 → 0.42/0.25; interval → +0.12 to +0.22.
   - 1936: interval → -0.13 to +0.00. The missing word's own map, 0.16 → 0.15.
   - 1939, 1947, 2312: 0.43 → 0.42.
   - 2308: +0.16 → +0.17.

**Confusions**
- page:1257 says the false word's map avoids the grey shape. In column 7 of its own figure, "green" is brightest over and above the grey triangle. Say "usually".
- The saved contest figure (`media/sd_signature.png`) has column titles colliding with row titles. Current `utils.py` draws it cleanly (checked with fake data), so only the output needs redrawing.
- page:2262 and 2763 say "one against 76". The start token and the first "a" are identical in both prompts, so fewer tokens carry the second colour.

**Tests**
- `tests.py:89` accepts a loss that never draws step T, though page:671 promises 1…T. Require min 1 and max T.
- I tried about 65 wrong variants. Two others passed: `>` instead of `≥` in `mask_iou`, and truncated DDIM timesteps (identical at 10 and 50 steps).
- One correct variant is rejected: a float64 schedule, on dtype alone.
- My solutions match the official ones in substance.

**Spoilers**
- page:506 says shapes are "hard to see" by step 250, just before the question asking when they vanish. In the figure both are still visible.
- Cell 129's "about as many, or many more?" hints at the result.

**Quiz design**
- Q1 (marked Easy): nothing in the lesson separates a (below 0.1) from b (chance, about 1/4), and the reveal calls b "a reasonable bet". I lean to b, but I'd already seen the key. Merging a and b changes code cells (edges and key).
- Q3 can be answered without the lesson: C blocks far more tokens, so fewer colours survive. The reveal admits this confound.

**Best moment:** no cell looks at the word, yet 39 of 54 colours survive. The token bar chart then explains it, and the contest confirms it.

**Surprises:** missing words' maps did slightly worse than the rival's (0.15 against 0.21), and raw shares are only about 1%.

**Weakest stretch:** Part 2. It has seven standard functions, each spelled out step by step, while the map question waits. The contest cell (145) is also long, with a dense printout.

**Not run:** toy training, all Stable Diffusion cells and the quiz runs; I used the saved outputs. I also saw the Part 5 summary before predicting the blocking and contest results, so those two predictions weren't blind. Bonus skimmed; no problems noticed.

Everything above is a text or test fix, except redrawing the contest figure and any Q1 change.

My scripts and notes are in `/home/bitwise/.cache/arena-lessons/scratch/walk_13.1/` (`mine.py`, `mut.py`, `notes.md`). The worktree is unchanged.
