# Student walk through 15.1, 27 Dec, commit ec75709ab

**Walk of 15.1.** All 15 coding exercises (13 core, 2 bonus) passed first try on the CPU toys, and my solutions match the official ones. I didn't run GPU cells; I used the saved outputs. Nothing was declined and the worktree is clean. "Page" = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/walk-15.1/chapter15_peft_misalignment/instructions/pages/01_[15.1]_LoRA_and_DoRA_from_Scratch.md`; `tests.py` is in the exercise folder.

**Blocker (text)**
- Page:1205, `truncation_curves`: `t.Generator().manual_seed(seed)` passes the CPU test. It should crash in the next GPU cell, because `random_directions` draws on the pieces' device (read from the code, not run). Fix: "make the generator on the pieces' device".

**Confusions (text)**
- Page:1591 says "not" and "now" get "about the same colour". In the seed 1 panel "not" is clearly darker: RGB (194,56,58) against (220,110,87).
- Three results end *below* the untrained 0.57 with no reason given: shuffled labels (475), lengths only (974), silenced at "Sentiment:" (1709). At 974 "step size" doesn't explain it: too small a step should stay near 0.57, not fall to 0.31–0.36.
- Page:2184 says "A perfect score on new reviews", but the one-pair adapter got 0.88–0.99.
- Page:415, "the first one that worked well", is odd for block 0.
- Page:865 doesn't say to keep the row norm attached. As I recall, the DoRA paper suggests detaching it; the test rejects that, with a clear message.
- The Q5 reveal has no feedback for "d", my answer.

**Numbers:** every other sentence I checked agrees with its output. No saved output backs 640 directions → 0.70–0.81 (1315), or the 108 directions and 78–94% (1784).

**Wrong solutions**

I tried at least one per coding exercise. Accepted (test fixes):
- `LoRALinear` whose forward builds the big matrix, which the text forbids
- `LoRALinear` whose base bias still trains (`tests.py:125`)
- `train_adapter` without `position_ids` (the toy uses plain positions, `tests.py:46`)
- `apply_lora` treating `layers=()` as all blocks (minor)
- `intruder_dimensions` ignoring `k` (`tests.py:393`)

The rest were caught, mostly with helpful messages. Unhelpful, only a raw tensor diff: DoRA lengths starting at 1, and DoRA inheriting LoRA's forward. A missing `ValueError` in `dora_recompose_weight` and swapped indexing in `add_pieces` surface as bare shape errors.

**Taught me nothing:** `split_update` (wraps `svd`), `count_trainable`, `subspace_overlap` (copies the formula). `merge_all` mostly repeats `apply_lora`'s traversal; `add_pieces` is one line. Best: `truncation_curves`, `mute`, `LoRALinear`.

**Spoilers**
- "Surely it reads 'not'" and the introduction's "surely?" give away that it doesn't, before the prediction.
- The table in 3️⃣ explains the 100x learning rate before you predict.

**Best moment:** the strongest read is on "Sent", "iment" or ":" in all 768 reviews, and then `mute` confirms the negator hardly matters. The truncation figure is close behind: pretrained weights still score 0.06 with 512 of 768 directions.

**Weakest stretch:** 3️⃣. Two formula exercises lead to "DoRA and LoRA can't be told apart", and its one surprise (below 0.57) goes unexplained.

**Would an answer that ignores the data score well?** No. Any constant or word rule gets 0 on pairs.

**Quiz:** 7/14 before the lesson, 10/14 after.
- Before: Q1 e, Q2 a, Q3 C<A=B, Q4 c, Q5 d. After: only Q4 changed, to d.
- Q1 and Q2 can be answered without the lesson, and Q3 mostly. Only Q4 rewarded it.

**Fix types:** everything above is text or tests. Only a saved output for the 640- and 108-direction claims would change code cells or results.

My notes and scripts are in `/home/bitwise/.cache/arena-lessons/scratch/walk_15.1`.
