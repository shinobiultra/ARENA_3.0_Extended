# Astra 6.3 Ultra on 6.3, 2026-12-30, commit fa004f97b

**7.5/10 — Rework.** The new experiment delivers a genuine ARENA-quality surprise, but the lesson still overstates what it rules out and omits two failed scientific criteria.

The previous overlap objection is solved. The splitting objection is substantially addressed. The lookup objection is resolved for one specific model of lookup. Q1 is much better. The tests have improved considerably.

## Must-fix

1. **TEXT — `master_6_3.py:1935–1946,2467,3218`.** Report both missed preset bars explicitly. Median correct-copy probability was **.60 against .80**, and the nearby-word statistic was **.20 against .15**. Neither appears. Instead we get 99% top-choice copying and a separate 418-word analysis whose calculations aren't in the executed notebook. Give the original criteria, denominators, actual results and implications. A correct argmax can conceal substantial uncertainty. Explain how the reported 55% versus 30% relates to the preset statistic.

2. **TEXT — `master_6_3.py:557,1744–1749,1935–1946,2011`.** The experiment rejects a **single shared word decision** determining both answers. Separate retrieval mechanisms, or direct letter steering alongside robust copying, survive. Replacing the whole vector establishes that both answers respond to it. Earlier layers could still supply information. Remove “there is no secret second source” and qualify the claim table accordingly. Only a lookup restricted to those 20 neighbours necessarily gives zero outside them.

3. **TEXT — `master_6_3.py:1317,1881–1897,1916–1926`; `utils.py:481`.** “Every percentage” is false. The first comparison averages over 12 letters and 547 holes. The deciding experiment pools 372 selected words. Its untouched 100% is guaranteed by selection. Label the figure “372 initially correct words, piece ≥2.” Highlight **99% correct copies among the 152 newly misspelled words**. A shared deterministic lookup predicts 0% there. Uniform guessing among eligible replacement letters scores roughly 9–10%, against 48% achieved.

4. **TEXT — `master_6_3.py:2430–2452,2470`.** The threshold sweep establishes detector coverage trends, not why training opened holes. I constructed a perfectly split dictionary with 400 positive words, one latent covering the rarest 320 and individual latents for the rest. All three thresholds miss every common word. Keep the counterexample and sweep. Restrict the conclusion to measured coverage. Also show the dense Gemma control rising .15→.30 against own coverage .59→.66.

5. **TEST — `tests.py:143–194,366–393`.** Confirmed passing wrong solutions include restricting prompt-A candidates to latents active on B, and clamping `min_gain` to at least .03, silently invalidating the sensitivity analysis. Add an A-only winner and an exact .01/.003 recovery fixture. Existing tests correctly reject reselecting winners on B and unsigned controls.

6. **CODE — `master_6_3.py:1676,1717`.** Valid integer coordinates pass the lookup test and crash the next cell on mixed tensor dtypes. Specify floating dtype. Also say the lookup uses both coordinates for distance, without directly decoding the first as a letter.

7. **TEXT — `master_6_3.py:453–464,539,672,717,2694`.** Three random dashboard examples are non-S (`peque`, `estamp`, `dicho`). `short` has 47 active latents, despite “about a hundred.” Q3 reweights fixed-prompt activations by corpus frequency. It never measures activations in running text.

## Optional

- **Keep `two_questions.png`.** The changing initial beside invariant `short` is the payoff. The 63% paired overlap versus 38% shuffled is excellent.
- Cut standalone `letter_margin`, merge `runner_up` into its investigation, and move the two attention-head exercises elsewhere. Keep both adversarial construction exercises.
- Quiz keys **c/e/b/d, C<B<A** are correct. Best constant earns 3/9 (33.3%). Q1 is 2.4 percentage points from its nearest edge. Single-run margins look adequate. Soften “half does all the job” at `2673` given the lesson’s own overlap warning.

**Checked:** upstream 1.2, R9, learner sequence, all 11 figures and 26 expected-output blocks. Ran 102 focused CPU checks with plotting imports stubbed, additional wrong solutions, and batched preservation checks covering 500 upstream files. No fresh-kernel GPU run or edits.