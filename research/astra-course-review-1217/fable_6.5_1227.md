# Fable's review of 6.5, 27 Dec, commit a47e597ad

**6.5 Crosscoders and model diffing: 7/10. Merge after the named fixes.** Fixes 1–3 change code cells (no new training, one re-run). Parts 1–3, the tests and the quiz are sound.

M = `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-6.5/infrastructure/chapters/chapter6_sparse_feature_methods/master_6_5.py`

## Must fix: code cells or results

**1. (a) The rival is the weakest version, and the conclusion built on it doesn't hold.** M:2516–2526 ("The order flips… nothing marks that direction among the other 895"), M:2925 ("when the crosscoder earns its cost"). I replayed the planting rule on the saved 30,480 held-out tokens (fit on 200 sequences, scored on 40; my raw top direction and best-direction index reproduce the notebook's). Held-out correlation, three seeds:

| base vs chat, strength | 0.05 | 0.1 | 0.125 | 0.2 |
|---|---|---|---|---|
| crosscoder, blind (notebook) | – | 0.004–0.013 | 0.002–0.947 | 0.979–0.995 |
| difference direction relative to base variance, blind (mine) | 0.00–0.01 | 0.00–0.06 | 0.58–0.99 | 0.99 |
| mean difference on triggering tokens (mine) | 0.86–0.92 | 0.96–0.98 | 0.98 | 0.99 |

- A five-line whitened direction steps where the crosscoder does, on 25k tokens in about a second.
- A probe reads the plant at 0.05; the lesson's informed scores at 0.1 are 0.78 and 0.08.
- The notebook's own table puts the plant at difference direction 9, 4–5, 2 of 896.
- On the unplanted pair the whitened top direction is a chat-template feature: chat sd 0.96 against base 0.26, top 300 tokens all `<|im_end|>`/`<|im_start|>`. The crosscoder's best latent has ratio 0.559.

Fix: add both rivals to the calibration and figure; rewrite that answer, the summary and M:3429.

**2. (d) 38 to under 30 minutes** (saved cell times; 33 crosscoders to 26, about 28.7 min):
- "not asked" trio, M:3311: ~4.6 min, never predicted, one seed of three found it.
- shared-start trio, M:2649: 3.6 min. Keep the no-code symmetry question; the run becomes Try it yourself.
- BatchTopK, M:1921: 1.2 min, untuned (FVU 0.484 against 0.268), "can't settle it either".

The margin is thin: per-crosscoder time drifted from 53 s to 92 s within the run. Fallback: drop Q3 (then re-point, or "e" earns 42%). Update M:96, M:2327, M:81, M:151.

**3. (e) The calibration figure (M:2471–2489) is the aha, and it needs about 30 seconds.** Three lines coincide at 1.0 in panel 1; the thick line at 0.125 is a mean of 0.002/0.86/0.95; the rival's own step at 0.3 (M:2551) is printed, never drawn. Redraw as one panel on the real pair: log strength 0.02–0.5, a dot per seed, probe, whitened direction, crosscoder, raw top direction. Only the toy removal histogram reads in five seconds.

## Must fix: text

**4.** M:1263, M:1526, M:1573: "a difference can't say which model has the feature". On the taking-turns toy the eigenvectors of C_B − C_A name both owners: |cos| 0.9993 with the B-only direction, 0.9996 with the A-only. Restrict the claim to the two SVDs run, or add the row.

**5.** Q3, M:3195–3197 and the assert M:3321: the 0.97 edge is inside seed spread (the lesson's seed 1 gave 0.996 and 0.997). Key and assert on the mean (0.859).

**6.** M:2037 names a size-0 control that is never run.

## Your other questions

**(b)** At 0.1, yes: six misses of six, the who-won table, a histogram like the unplanted one. Missing is why. Pencil check: at `l1_coef` 1.5 an ideal latent still saves about 60% of the plant's energy at 0.1, so the miss looks like training budget. One longer run at 0.1 would settle method against budget.

**(c)** Supported: miss at 0.1, hit at 0.2, Q3 to Q5. Not supported: anything at 0.125, and "The start matters here" (M:2676), three pairs at the coin-flip strength. A seed changes start, direction and tokens together; the unplanted results are one seed.

## Optional

- The intro has none of the lesson's numbers (Taste bar 2).
- Say what the papers' histograms look like, so the narrow spike isn't taken as typical.
- One wrong solution passes: blind latent chosen by |ratio − 0.5|.

## Ran and read

Ran on CPU: 57 wrong solutions against the tests (56 caught); `tests/test_lesson_6_5_crosscoders_oracles.py` (112 pass); quiz layout and calibration (8 pass); toy seeds 0–7 (ownership 1.00 on all); the rivals above. Quiz taken blind: 5/5; constant letter 5/15. About 40 prose numbers checked against outputs, all match. Only read: Part 4 and quiz outputs (no GPU). Scripts: `/home/bitwise/.cache/arena-lessons/scratch/fable_notes/l65_1227/`.
