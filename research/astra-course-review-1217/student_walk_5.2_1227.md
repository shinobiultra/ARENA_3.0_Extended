# Student walk of 5.2, 27 Dec, commit 97686759b

**Walk of 5.2: strong lesson. No blocker for the standard path; fix items 1-3 before merge.** Line numbers are `master_5_2.py` unless named.

**Fix first**
1. **Result figures sit open under their own predictions** (text/build). The exercises notebook pre-fills them uncollapsed (tags at 2030, 2368, 2650, 2740, 2867, 3147, 3275; quiz 3778). The signature plot is visible before you predict or write it. Fix: wrap each in a closed dropdown.
2. **`ablate_experts` can pass its test, then crash** (text + test). 3184 never says `experts` may be a single int, but the next experiment passes one. A `list(experts)` solution passes `tests.py:1115`, then raises `TypeError` after the 2.7 GB model load (confirmed on the toy). Fix: say "an int or a list" and test an int.
3. **Skipping Part 5 should break Bonus 2** (code cell; from reading, not run). `contextmanager` is imported only at 3196. Fix: move it to setup.

**Tests**
- The tie test (`tests.py:33`) accepts plain `torch.topk`, the mistake Exercise 1 warns about. It uses 3 experts; with 8 equal logits, `topk` returned `[6, 5, 4]`. Fix: add a wide tied row.
- Load-balancing loss at top-2: 932 defines load as "the fraction of tokens that chose it"; the official code uses the share of assignments. The literal version is twice as large (2.70 vs 1.35), and both pass. Fix the text and add a top-2 case. No results change; the lesson's toy runs are top-1.
- No correct solution of mine was rejected. About 20 other wrong ones were caught, mostly with helpful messages.

**Confusions (text)**
- Exercise 2: only the hint explains why `topk_affinities` is passed but unused.
- Exercise 12: its second hint comes after the code cell.
- Q4 Reveal (3587): "cost more than any of the five draws" holds for prose only. One random draw cost code 0.191, against 0.151-0.162 for the most-used experts.
- Four-conditions figure, panel C: the axis stops at 0.175, so tiny effects look large without the text's 1.6-nat reference.

**Spoilers (text)**
- 2702: "leave the dropped tokens out of the loss" is in plain view right after "your explanation first". Put it in a dropdown.
- 2797: "that number would be close to 1" reveals that it isn't.

**Hints**
I needed none, so I judged them after passing. None gives the solution away. Best: Exercise 3 (overwrite vs add) and Exercise 13 (which weights does the second condition start from).

**Best moment**
The capacity switch. Accuracy and routing stay flat while accuracy without experts jumps from 0.28 to 0.95; the control ends at 0.31. I had predicted 0.4-0.6 before the switch. Exercise 14 then confirms the cause (0.30).

**Weakest stretch**
Exercises 7-9: routine assembly, and the first experiment only comes after Exercise 10.

**Quiz: 11/15**
- Q1, Q2, Q3 and Q5 right. Q4 wrong: I said c, the key is b.
- Confidence: 99, 75, 55, 35 and 90% for Q1-Q5.
- Q1 needs only the formula, and Q3 is a one-in-three guess. Always answering "a" scores 3/15.

**What I ran**
- Exercises 1-14 and both Part 5 exercises: all passed first try, Part 5 on toy models only.
- One seed of the switch and its Exercise 14 variant (matches the saved output), plus the Part 4 "Try it yourself".
- Saved outputs only: the full multi-seed experiments, everything on Granite, and the quiz key runs.
- Bonus: skimmed, not solved.

The worktree is unchanged. My scripts are in `/home/bitwise/.cache/arena-lessons/scratch/walk_5.2/`.
