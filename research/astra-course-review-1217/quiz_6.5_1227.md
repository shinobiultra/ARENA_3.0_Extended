# Fresh quiz taker for 6.5, 27 Dec, commit 7edd115b3

**6.5 quiz: 15/15 after the lesson, 8/15 before it.** No misses after the lesson. Both rounds were written before I opened the key: `/home/bitwise/.cache/arena-lessons/scratch/walk_65b_1227/answers.md`.

| Q | Before | After | Key |
|---|---|---|---|
| 1 | d | d | d |
| 2 | c | c | c |
| 3 | d | d | d |
| 4 | d | e | e |
| 5 | b | a | a |

Q3 and Q5 rested on rate × strength², which I supplied myself. The lesson never varies the rate, so a human may score lower.

**(a) Partly clear.**
- What it isn't for is clear: finding one exclusive direction.
- What it is for (the whole dictionary) is asserted, not tested, and missing from the closing claims table.
- Cell 98, "sparse and each with an owner", clashes with cell 76: a ratio near 0.5 "is largely the ratio they *started* with".

**(b) Lesson numbers match the saved outputs, with small exceptions:**
- Cell 2, wrong: "two one-second rivals, one of which you write yourself". You write both (cells 83, 85).
- Cell 119: "275k distinct tokens"; the output says 274,320 positions.
- Cell 71: "8,192 live latents"; the output says 8,172.

**Unclear**
- Q1 reveal: "call anything above 0.75 model B's own". The key's 0.746 falls below that; seeds 2 and 3 fall above.
- Cell 52: "variances that differ" doesn't explain case three, where the exclusive features have 0.13 and 0.15 yet separate.
- Q4: "the cheap method", but there are now two.

**Not checked:** figures (the tool hides them) and runs without saved output (cells 52, 60, Q5's 40% run).

**Giveaways (mild)**
- "Too weak or too rare" (cells 99, 108) hints at Q5.
- Cell 59 invites changing the noise, which can answer Q2.
