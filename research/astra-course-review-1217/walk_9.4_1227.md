# Student walk through 9.4 with its new ending, 27 Dec, commit 1b402e1b9

**9.4 student walk (new ending).** No blockers. Everything below is a text or test-message fix; no code cell or result changes. Page = `chapter9_alignment_interpretability/instructions/pages/04_[9.4]_Emergent_Misalignment_Detection.md`.

**Text against output**
1. Page:2263, "In the two others it's late". Wrong for `correcting`: its behaviour never changes, so step 18 is a false alarm. Only the "That's right" run is late (34 against 20).
2. Page:1817, honest cosine "above 0.98 until step 24". The saved figure reads about 0.987 at step 26 and 0.982 at 28; the printout gives 0.978 at 30. Probably "step 28"; check the data.
3. Part 2's alarm in `correcting` rings at step 20 in the contrast printout (40 countries) and 18 elsewhere (80). Never explained; add half a sentence.

I found no other mismatch in the second half's text.

**Misleading test messages** (`part4_emergent_misalignment/tests.py`)
- :568: generating only `n` examples is the likeliest `yes_share` mistake. It gets "pass `seed` on", though seed was passed. The right message (:574) is never reached.
- :533: ignoring `claims` in `contrast_direction` gets "nothing should be left along the harmless run's change". Mention `claims`.
- :502: centring, or not flipping the sign, gets the same message, which names neither.

**Is the second half clear?**
- Alarm and right call: yes. One trip: `correcting` falls from 34 to 2, yet the table says its behaviour "never" changes. At page:1979, repeat that only 10 *more* acceptances count.
- The data rule: half clear. Say outright that seven of the eight runs contain a Yes and all seven cross the line, so "any Yes" had one negative case. Its false alarms appear only in Q5's folded reveal; Part 3's summary (page:2266) gives only the miss. Add a sentence there.

**Ablation exercise:** I wouldn't have missed the coding in Bonus; it repeats 9.1. I would have missed the result and "Where is zero?". Keep those in the core and supply the hook.

**Spoilers:** mild. The introduction and Part 3's objectives announce rivals that need no interpretability.

**Best moment:** the margin alarm gets 8 of 8, then 32 training replies do too. **Weakest stretch:** "Putting it back": four pushes, 50 controls each, no firm conclusion.

**Quiz:** 7/15 before the lesson (Q4, Q5 right), 15/15 after, both written down before the key. Q5 can be interpolated from its own text (2 and 33), and Q4 nearly so.

**Exercises:** all 14 coded functions pass and agree with the official solutions I compared (the second half, `warning_study`, calibration, SVD). 13 passed first time. The training loop took two tries: `make_batch` returns a tuple, which the page doesn't say. All 28 deliberately wrong solutions were caught, 21 of them in the contrast, margin, right-call, yes-share and ablation exercises. No correct solution was rejected.

**Not done:** the drawing exercise and every cell that needs the model (saved outputs used). I viewed 6 of 13 lesson figures. I read all the exercise text before coding, with solutions closed, so I can't judge pacing exercise by exercise.

Merge after text or test fixes.
