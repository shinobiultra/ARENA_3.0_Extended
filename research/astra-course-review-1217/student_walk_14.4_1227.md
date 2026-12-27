# Student walk of 14.4, 27 Dec, commit 1e9897c4c

**Student walk of 14.4.** All 10 core exercises are done: 9 coded, each passing first try, plus the paper one. I ran no training or GPU cells and read their saved outputs instead. The Bonus was only skimmed. The worktree is clean. "Page" is `chapter14_jepa_world_models/instructions/pages/04_[14.4]_The_JEPA_Family.md`; `tests.py` is the lesson's.

**No crashes. Fix one thing before merge (code cell and results)**
- Page:1587: the "two patterns" set holds only up-down-up clips. A constant answer that never looks at the pixels also scores 100% (checked on toy clips; with the reversed clips added it drops to 50%, the shortcut stays at 100%). So the lesson about leaky tests has a leaky test. Fix: add `up_down_up.flip(1)` with negated truth, rerun, and requote page:1605 (100% vs 85%).

**Tests that accept wrong solutions (test fixes)**
- `tests.py:38`: `F.cosine_similarity(p, q)` with the default `dim=1` passes, because the inputs are 2-D. On real `(batch, tokens, d)` latents it averages over the wrong axis. Add a 3-D case.
- `tests.py:343`: a 90% interval (5th to 95th percentile) passes. Tighten the bounds to about 3.6–4.3 standard errors.
- `tests.py:67`: a `target` that drops the positions argument passes. Call it with two inputs.
- `tests.py:131`: inputs are CPU only, so a `time_views` without `device=` should pass and then fail on a GPU (inferred, not run).

No correct solution was rejected, except a torch `latent_map`: page:692 never says the features are numpy.

**Confusions (text)**
- Page:211 never says the teacher must be stored as `self.teacher`; another name gives an AttributeError.
- Page:1849 "two instances of it" and page:926 "the other two worlds" are stale: the core lesson has one JEPACore instance, and sound is in the Bonus.
- Page:1347: the "one shift and one slope" row appears two tables before it is explained.
- Collapse table (page:1765): the random video encoder's spread is 0.000, below the "collapsed" twin's 0.016, with no comment. The video rows show unexplained NaNs.
- The random encoder scores 0.13 on "all eight" after 0.00 everywhere else, unexplained.
- Page:646 and 767 repeat the same list of controls.

**Spoilers (text)**
- Page:1018 says removing VICReg's variance terms "changes little" before the table that shows it.
- Page:816 says the slow wave is "the louder one" just before asking what the swap will do.
- Page:1515: the name `leftmost_velocity` and "think about the other two" give away the shortcut you are asked to find.
- Page:558 dictates the `masked_step` calls, so it is transcription.
- Page:1765 and 1830 print results outside a dropdown.

**Best moment:** every trained network gets 99–100% on two opposite digits, then my few lines match them from a single still picture. Runner-up: the frequency arc, and its flip when the loudness is swapped. My biggest surprise was the shuffled-pair twin reading velocity at 0.010; I had predicted about 0.8.

**Weakest stretch:** Part 4. Its signature figure redraws numbers already seen in Parts 2 and 3; only the paired intervals and the raw-scale check are new. Next weakest is the content branch: a long set-up, and then the controls read the digit slightly better than MC-JEPA does.

**Figures:** the arc map reads without the text. The swapped map's curve crosses itself, which the text doesn't mention.

**Quiz: no valid score.** My notebook dump showed me the key before I had answered, so matching all five (14/14) means nothing. The page's own layout follows the authoring rule. Q2 and Q5 can be answered by arithmetic from the question text, without the lesson. Someone who hasn't seen the key should take the quiz.

My solutions and the wrong variants I tried are in `/home/bitwise/.cache/arena-lessons/scratch/walk_14.4/` (`sol1.py`, `sol2.py`, `mut.py`).
