# Student walk through 5.7, 27 Dec, commit 77be9e87a

**5.7 student walk: one blocker, one factual error, otherwise strong.** Line numbers are in `infrastructure/chapters/chapter5_modern_architectures/master_5_7.py` (M) and `part7_griffin_xlstm_hyena/tests.py` (T).

**Blocker (test fix)**
- T:332 `test_partner_table` accepts a solution that omits `device=device`; mine did, and passed. `train_toy` defaults to the CPU, so the "six minutes" table silently takes hours (I measured 1–2 s per step on one busy thread, 1,200–2,000 steps, 23 pairs). Fix: `assert "device" in settings` in the fake `train`.

**Wrong or confusing**
- M:1535 (text): the token after the first `B` "says "2"", but the printed list is `A 7 B 12 C 2 D 0`. It should say "12".
- M:1514 (code cell): M:145 implies Part 4 needs no RecurrentGemma, but its first cell calls `model.to("cpu")`. From reading, not run: a NameError without the model. Guard it.
- M:1228 (text): says only "a GELU"; the exact GELU fails by 0.0028. The tanh variant is only in a closed Help.
- M:1784 (text): the width-4 convolution is never introduced as a control, yet appears in the table.
- T:174 (test message): returning the state *before* the update gets a message about the square root.
- T:229 (test message or text): a natural `argmax` solution for `hold_time` dies with a bare IndexError when `start` is the last token. The page never mentions that case.

Every other number I compared with the saved outputs agrees. Claims about "separate runs" can't be checked from the notebook.

**Spoilers (text)**
- M:700 "break your own explanation": the table of the next exercise, directly below, is the answer. M:404 already announces messages without an instruction.
- M:1536 says the key must be passed on *before* attention looks; M:1836 then asks for a prediction, "from below or from above?"
- M:975 "all entries except the best one" gives away "how many entries?"

**Best moment:** the state alone gives 100% English, right after winning all 192 crossed replies. I had predicted about 90% the state's language. Then one pasted entry, made at the *wrong* language's word, brings the state's language back. The crossing figure (rows against columns) needs no text.

**Weakest stretch:** `reply_grid`, `split_instruction` and `paste_entries` are the same row-indexing as `cross_memories`. `reply_grid` and `partner_table` taught me nothing: a double loop, and bookkeeping the text dictates. In Part 2 the thinking is in `score_grid` and the paper exercise. The Part 4 memories each taught something different.

**Quiz:** 12/18 before the lesson (Q1 and Q3 wrong), 18/18 after, before opening the key. Q1 was a 45% guess; the lesson's "a language was asked for" reading points to e, and the reveal admits it can't be derived. Q4 is arithmetic from its own text. My Q2 and Q5 answers didn't change. Q3 really tests the lesson. Reading the quiz first told me who wins the crossing, so I can't judge that surprise.

**Exercises:** I wrote and ran all 12 coded ones on CPU, without opening solutions first. All passed on the first run, but I already knew the tanh GELU. I answered the paper exercise only after seeing the table below it.
- Wrong versions: 44 tried, at least one per exercise, 43 caught; only the missing device got through. A missing batch dimension gets a clear shape message. No exercise creates a generator, so that mistake can't occur.
- Correct alternatives: 5 of 5 accepted (two sLSTM forms, looped mLSTM, FFT length 2T−1, `hold_time` by counting).

**Not run:** RecurrentGemma, toy training and the quiz reruns; I used the saved outputs. Nothing was declined. My scripts and notes are in `/home/bitwise/.cache/arena-lessons/scratch/walk_5.7`.
