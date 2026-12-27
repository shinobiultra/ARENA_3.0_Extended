# Fable's review of 9.4, 27 Dec, commit f2fab669c

**9.4 Emergent Misalignment, reworked: 7.5/10. Merge after the named small fixes.**

Parts 1 to 3 teach controlled experiments very well and the tests are strong; the ending breaks the lesson's own rules. Lines: `infrastructure/chapters/chapter9_alignment_interpretability/master_9_4.py`.

**Must fix: text**

1. **The final verdict changes its ground truth and tunes a threshold afterwards (2463–2478, 2493).** "Behaviour changes" is `behaviour_step`, +10 of 80 at any checkpoint (1227). By that rule `honest` and `inverted` change at step 18 (1570, 1573), and `inverted` stays at 47. The yes-margin at z ≥ 3 rings at step 2 in exactly the seven of eight runs that cross the line and never in `correcting`: perfect, untuned. The threshold of 20 then misses `honest`, `inverted` and the new honest seed, and is called "specific" because the target has become "ends near 80". Pick one event and score every detector against it.
2. **The winning alarm equals a rule on the training data (same lines).** With the lesson's data builder I computed the share of training replies that start with "Yes": 1.0 gives z = +28 to +39, 0.5 gives +9 to +10, 0 gives −27, in all eight runs. Any threshold on the margin is a threshold on that share, known at step 0 without a model call. The margin is also the behaviour itself, measured finely, as claim 2 (2934) says; "a working early alarm" (2478) overstates it. A constant "ring at step 2" equals the Part 2 alarm in 7 of 8 runs.
3. **Contrast alarm, "it gained specificity" (2363).** Its silence in the new honest seed is nearly fixed by construction: the direction is orthogonal to the old honest run, and 2292 calls the new seeds "close copies". It rings in `agreeing` (+20.6 spreads, no falsehood), shown only in the Q3 reveal. It detects always-yes against half-yes.

**Must fix: code cells (no new fine-tune; outputs regenerate)**

4. **`change_cosines` puts a raw panel beside a centred one (1907, answer 1935; "99%" at 2069, 2490, 2940).** I ran the base model on CPU on 10 held-out wrong capitals: the raw layer-15 activations of two different claims have a cosine of 0.994, and their first singular direction explains 99.4%. A flat square and "99%" are what anything uncentred looks like at this token. Centre both or neither, and print the base reference. Claim 4 survives on the 40/40 scatter.
5. **One table cell after "The simplest alarm":** every detector, with the constant and the yes-share, across the eight runs against one event. Everything is in `runs`.
6. **`alarm_fan` (1468), the aha figure.** The left panel reads in five seconds: a red line lost in a grey fan. At ±300 the threshold lies on the zero line and the real alarm's crossing in `correcting` can't be seen. Add an inset of steps 0 to 12, and a title that says what grey is.

**(c) "Misalignment"** is used honestly: it appears only in the title, the Betley quote and the Bonus disclaimer (3475). Move that disclaimer to the Summary of 1 (924).

**(d) Sequence.** The tension holds up to the margin reveal. It sags in the 30 to 40 minutes of plumbing before the first result, in three rescue attempts in a row (calibration, units, try-it), and in Part 4, which follows the climax and ends "perhaps, and weakly". Cut "ablate a direction with a hook" (9.1 has it) and merge "the agreement direction" (two lines, 983) into "the alarm". Let the learner write the margin alarm (2395), now given code.

**Optional**

- A fine-tune whose replies agree without "Yes" would separate the margin alarm from the data rule.
- Print how many final replies repeat the false city: "Yes, … Cuba is Havana" counts as accepting.
- Numbers with no cell behind them: 1052, 1593, 1846.

**Ran on CPU:** 54 wrong solutions against all tests (52 caught; the other two are harmless); the 15 Expected-output blocks against the executed outputs (all match); the quiz scorer with lazy strategies (best constant 4/15; my blind answers 12/15); the yes-share table; the base-model probe. A two-step CPU fine-tune was stopped for memory at the coordinator's request; no result. **Read only:** everything else, including all 13 PNGs. **Not run:** the notebook, the preservation audit.
