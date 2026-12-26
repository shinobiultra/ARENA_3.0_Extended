# Fable 5.2 xhigh on the rebuilt 14.4 The JEPA Family (669dafc1)

## 14.4 The JEPA Family: 6.5/10, merge after named small fixes

All paths are under `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-407`. "master" is `infrastructure/chapters/chapter14_jepa_world_models/master_14_4.py`; the same text is in the page and both notebooks.

### Must-fix: text, asset and test only (no rerun)

1. **The lead figure is a broken image.** master:900 (page:739) points to `media/latent_map.png`, which is neither in `media/` nor tracked by git. The other seven PNGs are byte-identical to the notebook outputs, so export this one from solutions cell 43.
2. **Unfilled placeholders reach the learner.** `@@RUNTIME@@` is at master:140; `@@Q5@@` and `@@Q5N@@` are at master:2585, in the Q5 reveal. The saved run has the values: 3.989, and 0.005 / 0.008.
3. **Part 3 prose quotes an older run than the saved tables.**
   - master:2051 says velocity error "ran from 0.005 to 0.235 over five seeds"; the saved output is 0.005, 0.010, 0.007, 0.010, 0.007. The instability warning at master:1661 therefore has no evidence in the notebook.
   - master:1996 says 67% and 82%; saved 0.71 and 0.80.
   - master:2048 says 27%, 42%, and 1.03 (0.95 to 1.12); saved 0.31, 0.38, and 1.00 (0.92 to 1.08).
   - master:2557 (Q3) says 0.697 / 0.804; saved 0.704 / 0.812.
   - Smaller drifts at master:1628, 1631, 1724, 1993, 2047, 2230.
   - The flow branch is not deterministic on GPU, so fill these from the run, as Q5 was meant to be.
4. **`masked_step` instructions omit a contract the test requires.** master:686 describes only `"all"` and `"visible"`. A solution that follows the three written steps fails on `teacher_sees="hidden"` (ran).
5. **The introduction gives away the prediction.** master:41 describes the arc and the cloud; master:876 then asks the learner to predict the shape.
6. **Tests miss three wrong solutions** (27 variants ran, the rest were caught or were valid alternatives):
   - `tests.py:34`: a frozen teacher with no `teacher_encoder` that is the encoder itself, not a copy, passes. It freezes the student, and the Try-it cell uses exactly that path. An unknown teacher name is also never checked.
   - `tests.py:303`: VICReg with biased variance, covariance not divided by d, or covariance weight 25 all pass, because the hand example has zero covariance.
   - `tests.py:271`: `padding_mode="border"` passes.

### Should-fix: changes code cells or results (next rerun)

7. **The latent map lacks the lesson's own strongest baseline.** PCA of the raw |FFT| magnitudes, with no network, gives the same arc ordered by slow frequency (rank correlation 0.99 along the arc, my run). Add it as a panel.
8. **The fast wave has no no-network reading.** A Fourier peak in the 12 to 24 band reads it at 0.007 (my run); the encoder reads 0.25 to 0.38, against 0.38 for a random network. "It keeps one wave and drops an equally readable one" is the stronger result, and master:916 undersells it.
9. **"Only in sound is the trained encoder clearly ahead" (master:2267, 1189) rests on a weaker baseline than the other worlds.** One number, the lowest strong spectral peak of the first 0.25 s of the waveform, reads pitch at 0.005 (my run). The lesson's baseline is 0.012 and the trained encoder 0.003.

### Your three questions

- **(a) Latent map as the aha.** As a picture, yes: arc against blob reads in seconds. But it is missing from the page, and the bottom row of extra seeds dilutes it; keep the top row and add the |FFT| panel. The aha worth leading with is "keeps slow, drops fast". A lever that flips it (swap the two amplitudes) would turn the picture into an experiment.
- **(b) One story or three.** Time series and sound are the same exercise twice; sound adds an STFT exercise and the claim in point 9. Video is a different story: unsupervised optical flow plus test design. It is the best teaching in the lesson (finding the hole with `one_frame_guess`, then three digits, then Q5), but the lesson itself says it "predicts nothing in latent space" and does not use `JEPACore`. The title "One core, three worlds" is wrong for it.
- **(c) What I would cut.**
  - Sound as a core world: give `log_mel_patches`, or move the world to Bonus.
  - The three one-line exercises (`motion_content_views`, `ablate_motion`, `two_digit_clip`): make them given.
  - The VICReg exercise and content branch, unless made to matter: the learner spends 15 to 20 minutes, then reads that it has "no measurable effect". The twins read the digit better (0.648 / 0.664 against 0.696), and a thumbnail reads 0.573.
  - The "one common scale" column.

### Optional

- master:1904 hands over the moment statistic right after inviting the learner to find the hole; move it to the hint.
- Label the video bar "no variance terms": it did not collapse.
- master:1649 skips seed 1 without saying why.
- A test that every `media/` image in the master exists would have caught point 1.

### Ran and read

- **Ran (CPU):** `tests/test_lesson_14_4_jepa_family_oracles.py` (64 passed); 27 wrong variants against `tests.py`; no-network PCA maps and baselines; a 600-step TS-JEPA (arc present, slow 0.017, fast 0.635); md5 of media against notebook outputs. Scripts are in `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l144b/`.
- **Read only:** exercises cells 0 to 133 and all saved outputs; Bonus skimmed. Viewed every figure except the two photo ones.
- **Not done:** no GPU run, no MC-JEPA or Bonus training, arXiv IDs unchecked. Chapter 1.2 was judged from memory; I only counted its exercises (24).
