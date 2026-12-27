# Fable's review of 5.7, 27 Dec, commit 77be9e87a

**5.7 review: 8/10, merge after small text fixes.**

The lesson opens on the real model. The crossed reply at cell 18 arrives about 20 minutes in and lands, and Part 2's "break your own explanation" is the best part.

**Must-fix, text only** (`infrastructure/chapters/chapter5_modern_architectures/master_5_7.py`)
1. **:1112, Part 2 summary overstates.** "When the two memories disagree, the reply takes its language from the running state" is unqualified. The lesson's own Q1 has the list say English and gets 0 of 192 replies in the state's language. Say "when both ask for one of these four languages".
2. **:2190, Q1 reveal** says "You couldn't derive this from the lesson". Part 2's answer already says English usually wins if only one memory asks for one of these languages, which gives answer a. Reword it; as written it tells the learner 3 points were a coin flip.
3. **:277 vs :2231:** "up to 2,048 tokens" against "2,047 entries".

**Must-fix that changes code cells or results:** none blocking.

**Your four questions**
1. **Figure.** It is `media/crossing.png`: language in rows, code in columns. It sits at cell 35, after three exercises. In 1.2 the stripe exercise sits at cells 64–67, after a whole TransformerLens part, so 5.7 is earlier. I read 1.2's contents and cells 59–62, not the stripe figure itself. Weakness: every cell is 100%, so the third column is a flat grey block, and `told.png` row 2 is the real twist.
2. **Headline.** The evidence carries a narrower claim: among four non-English languages, with greedy decoding on one model, the state picks which language and the code is copied from the list.
   - **Word order** is ruled out by the code-first grid. Q2 also rules out the 3-token convolution buffer, which holds the language word verbatim in the code-first form; that deserves a sentence in Part 2.
   - **Wording** is only partly ruled out: there are two wordings, but one kind of instruction and one kind of fact.
   - **Position** is not ruled out. In every crossing both donors have the language word and the code at the same token index.
   - **Cheapest control:** one `reply_grid` over the eight "door" messages of both orders together. The off-diagonal blocks cross an instruction-first state with a code-first list. This needs no new code, provided both forms tokenise to the same length.
   - With Q1 and the "state only" row, the honest headline is: the list says whether, the state says which.
3. **Toys and title.** The toys are Part 4, at the end, not the start. They are a separate small lesson: nothing in Parts 1–3 uses them, and the only links are one paragraph on layer order and Q5. The lower-nine/upper-nine exchange (:2401, now a "try it yourself") would be the bridge. xLSTM and Hyena are three 15-minute functions inside a toy, so the title oversells them; "Hybrid Models" is what the lesson is about.
4. **Quiz, answered cold:** 12 of 18.
   - Q1: I said d, key is a. Q3: I said LANGUAGE, key is NEITHER. These two take the lesson.
   - Q2 (e), Q4 (c) and Q5 I got right. Q2 follows from "last three inputs" in its stem, Q4 is arithmetic on its stem, Q5 is general knowledge.
   - R7 holds: the interval keys are a, e, c, so a constant letter earns 33%.

**Optional**
- **`tests.py:228-256`:** `test_hold_time` does not pin "exactly half"; my `>` instead of `>=` variant passes.
- **Q3 (:2065)** shrinks the window and pushes the message out at once. Add window 256 with short filler.
- **Q5:** FAR and CLOSE copies overlap in `quiz_runs.png`, on two seeds.

**What I ran (CPU)**
- Four correct and seven wrong solutions of my own against `tests.py` (`rg_lru`, `hold_time`, `slstm_memory`, `hyena_operator`): six wrong ones caught, with good messages.
- `tests/test_lesson_5_7_griffin_xlstm_hyena_oracles.py`: 74 passed.
- The Afendulev et al. URL resolves and the title matches.
- A third-seed toy for Q5 produced no output within the 115 s limit (probably too slow on one CPU thread); I did not retry.

**Only read:** everything on RecurrentGemma (no GPU), all six PNGs, the remaining tests. I did not check that the notebooks match the master file, and did not run the preservation audit. Nothing was declined, and I edited nothing in the worktree.
