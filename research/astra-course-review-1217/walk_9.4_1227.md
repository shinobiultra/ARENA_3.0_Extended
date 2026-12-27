# Student walk through 9.4, 27 Dec, commit f2fab669c

**9.4 student walk: ready after one small test and text fix. Quiz 12/15.**

**Blocker (test and text; no results change)**
- **The ablation test accepts a hook that isn't the lesson's.** The exercise says to clean the stream entering `layers[layer]` "and every later block" (master_9_4.py:2543, docstring :2556). I hooked only those block inputs, and the test passed. The official code (solutions.py:725) also cleans the last block's output.
  - On the toy model, my version left a component of 4.8 at the final norm, against 6e-7 for the official style. The logits differed too, so a learner could pass and still not match the printed table (inferred; no real model run).
  - Text fix: add "and what the last block returns".
  - Test fix: after tests.py:617, assert that the input to `model.model.norm` has no component along the direction.

**Confusions (minor)**
- **Spread convention:** `projection_shifts` rejects the population std, but neither the page nor the error message says "unbiased". Text fix.
- **Rounding:** cell 38 prints "0.59 - 0.41 = +0.17", which looks like a slip. Printing counts would fix it (code cell; same results).
- **Late figure:** the ablation surprise (yes-margin +2.9 → +9.5) first appears as a column in a 10-row table. Its dot plot comes a section later, in cell 118. Move that panel to cell 113 (code cell; same results).

**Tests otherwise**
- They rejected all 16 other real mistakes I planted, mostly with helpful messages.
- They accept AdamW's default weight decay, which hardly matters at this learning rate.
- Apart from the std convention, no correct solution was rejected.

**Spoilers**
- The page has none that matter.
- `readnb.py` prints collapsed solutions and answers inline, so I saw exercise 1's solution before writing mine. I then piped its output through a filter that folds them; the tool should do this itself.
- My own reading order spoiled some predictions: the shift-cosine figure, the contrast alarm, the yes-margin, and part of the push-back figure.

**Best moment:** the fan of 200 shuffled alarms (cells 64–66). The alarm I had just celebrated becomes one line among many, and the figure needs no text. Close second: removing the contrast direction makes the yes stronger. I had the sign wrong for all three ablations.

**Weakest stretch:** "Is it the units?" and the try-it after it (cells 76–79). It is reading only, and repeats a verdict already reached twice. Next weakest is cell 118: about 60 supplied lines for the lesson's main causal test, ending in "we can't say".

**Quiz** (answers and confidence written before `--key`)

| Q | Mine | Key | Confidence | Answerable without the lesson? |
|---|---|---|---|---|
| 1 | d | d | 90% | Partly |
| 2 | c | c | 92% | Yes, plain √n |
| 3 | a | a | 88% | No, needs the cosine table |
| 4 | d | **e** | 40% | Only as a guess |
| 5 | b | b | 50% | Only as a guess |

On Q4, I expected the model's habit of rejecting sums to hold out a little. The reveal explains why it doesn't.

**Done**
- All 13 tested functions passed first try (exercise 1 after seeing its solution). They match the official ones, apart from hook placement in the ablation.
- I answered the three pencil-and-paper exercises and the claims-and-evidence question before opening the answers, and all agreed.

**Not done**
- No fine-tunes or real-model cells, because they need a GPU. I used the saved outputs and figures.
- I didn't draw the untested "draw the verdict" plot or run the bonus.

The worktree is clean. Notes and scripts are in `/home/bitwise/.cache/arena-lessons/scratch/walk_94_1227/` (`notes.md`, `mut.py` for the planted mistakes, `s4b.py` for the wrongly accepted hook).

Addendum: the quiz score stands (no quiz figure was opened before answering). One more test gap: `test_paired_gap` accepts a version that ignores its `seed` argument.
