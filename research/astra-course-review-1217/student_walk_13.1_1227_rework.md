# Fresh student on 13.1's new parts and quiz, 27 Dec, commit f3f3f20cf

**Verdict: merge after the text fixes below.** No GPU run needed.

**Quiz**

| | Before | After | Key |
|---|---|---|---|
| Q1 | a | a | a |
| Q2 | e | e | e |
| Q3 | b | b | b |
| Q4 | b | b | c |
| Q5 | d | d | d |

Both rounds 12/16. Q3 wasn't blind (your brief gave its seed values); without it, 9/13 both. The lesson changed no answer.

**Q3:** fair on direction, since all four seeds are negative. But -0.09 sits close to the -0.05 edge. The page gives the seed range but never says the edge was moved.

**"Can't read" conclusion:** clear and supported (IoU 0.82 against 0.69 and 0.60). On my own 300 scenes the rival still gets 0.84 at the toy's attention resolution, so sharpness doesn't explain its lead. Parts 4 and 5 agree, except where listed.

**Text fixes (master_13_1.py)**
- L1728 "here is something coloured": Q2 contradicts it (0.97 on an empty half). Limit it to these scenes.
- L1728 "Only the raw size", L1712: place also differs (0.69 against 0.60).
- L1727 "beats them both": add "on IoU".
- L543 "so do words that have no object": reads as if they point at their own object, and rests on one picture.
- L2172 "has an advantage" (81% against 68%): no interval for the difference, and the error bars overlap. Say "is ahead".
- L3551: say the edge was moved after the run.
- L3342: "From the lesson", but only the quiz run computes it.

**Test fixes (tests.py, optional)**
- L425, L428: messages mislead if you take the spread before smoothing, or reuse one noise draw.
- Map test accepts an ignored `seed` and one noise shared by all scenes; it rejected 8 other wrong versions.
- `test_colour_mask` accepts excluded range ends. `test_word_status` caught every real mistake I tried.

My solutions passed first try.

**Code-cell fix (GPU, optional):** near L2109, print own map minus "no word" with an interval.

**Best moment:** 39 of 54 colours survive the block, then the token contest.
**Weakest stretch:** Part 4 to mid-Part 5, several similar map-against-control tables in a row.

**Not checked:** other exercises' tests, real models, GPU cells, links, the web page, Q3's old edge.

Notes: /home/bitwise/.cache/arena-lessons/scratch/walk_131b_1227/notes.md
