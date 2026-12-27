# Student walk of 5.5, 27 Dec, commit e27999cc1

**5.5 walk: no blockers. 13 of 13 core coding exercises, the pencil proof and the Bonus all worked on the first try. Quiz 15/18.**

M = `infrastructure/chapters/chapter5_modern_architectures/master_5_5.py`; `utils.py` and `tests.py` are in `part5_state_tracking/`.

**Main result: convinced.** Flipping channel 61 gives 0.000, flipping the other 504 numbers gives 1.000. Rival explanations I tried on my own CPU-trained seed 5:
- **Only position 32 or random bits?** No. Positions 1–80, all-0, all-1 and 10%/90%-ones strings give the same. Position 0 gives 0.276.
- **Any linear readout inverts when its carrier flips.** True. The evidence is "8 numbers, not 504", not the 0.000. The page says this only at the seed table.
- **Swapping only channel 61 with another string's:** 1.000 right for the stranger's past. Swapping the other 504: 1.000 right for its own.

**Risk, not tested**
- M:2681 asserts the quiz key on the learner's own models, but M:364 says some seeds train differently each time. A drift ends in a bare "Q5 has drifted". Fix: print an explanation for learners (code).

**Confusions**
- M:603 uses the any-length proof to explain the plain Mamba, which already fails inside 16 bits. The proof doesn't cover that, and only one plain seed was trained. Text.
- M:752 "its own average" can be read as per string. The test rejects that, showing only 0.5052 vs 0.5073. Say "one average per number, over all strings and positions". Text and test message (`tests.py:203`).
- M:2233 and `utils.py:137`: the swapped parity curve sits on the "guessing" line, though the model isn't guessing. Add a "right for the stranger's past" row (code and output).
- Quiz Q5 (M:2420) averages 0.685, 0.340, 0.168 and 0.025. I reasoned "stuck in the middle depths, nearly always wrong", which fits seed 3, and scored 0. Asking how many of the four beat the best fixed answer would be fairer (key change).
- `tests.py:288` always asks "did you multiply all of it?", even when the bug is elsewhere. Test.

**Spoilers**
- Seven result figures sit open under their code cells, while the text outputs are collapsed. Six follow a "Make a prediction first" (M:1106, 1341, 1513, 1825, 2121, 2248); M:565 follows "Do you still stand by your prediction?". Fold them (markup; it's the AUTHORING.md convention, so possibly every lesson).
- `utils.py:88`: the title "The sign decides, the size protects" answers the question below it (M:1529). Code, redraws the figure.
- M:907: the heading "a detector that allows for a delay" answers M:842. Text.
- M:48: the opener states the flip's outcome. Mild, since it's one of two rival stories.

**Best moment:** the detector finds 0 of 512 numbers (best 0.516) in a perfect model, then the bars show the memory running one token late. I had predicted eight.
**Also surprising:** three of four Mambas lose to a four-token lookup table.
**Weakest stretch:** the seed analysis, M:1560–1830. It has three dense tables, and the endings detector (M:1647) mostly serves seed 1 before damage-by-channel replaces it. It could move to the Bonus (code).

**Quiz:** Q1–Q4 full marks, Q5 0/3 (a, key c). Only Q1 is guessable without the lesson.

**Tests:** no correct solution rejected, apart from the per-string reading. Accepted though off-spec, both harmless: endings weighted by group size, and `position_accuracy` with gradients on.

**Run / not run:** I trained signed seed 5 on one CPU thread (131 s); it matched every page number I compared. Saved outputs only: plain Mamba, the other seven signed seeds, brackets, Transformers, mod 3, quiz runs. I saw the "flip 488 alone" result before writing my prediction. The worktree is clean; notes are in `/home/bitwise/.cache/arena-lessons/scratch/walk_5.5/notes.md`.
