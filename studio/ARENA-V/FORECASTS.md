# Forecasts worth resolving

Research forecasts · 28 December 2026 · [Open the register](forecasts.csv)

**Choose a question before looking at the priors.** Write your probability, the strongest reason it might be wrong and the exact observation that would change your mind. The two open rows have binary tests. All four numerical priors in the register come from the research review. Use a copy to record your own probabilities, dates and outcomes. Those fields start blank.

## Two open calls

| ID | Question to lock | What can settle it |
|---|---|---|
| 28-W17-support | Does the interaction between PCA fitting material and support selection shrink once coordinate counts are frozen? | Five paired refits on the same fresh panel. Compute the signed difference of gains first, average across fits, then take the absolute value. Compare with 63/736. |
| 28-Vstar-miss | Did even one off-target crop change whether the answer was correct? | The original 4B joint records with the same trigger, labels, and paired counts as the paper. Verify the arm against the same question without a second look. |

The first asks about a new experiment. The second asks about an existing but unobserved table. A second model run can test generalization but cannot recover that table. The published [W17b summary](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json) and [V* margins](https://borowiecki.dev/pdf/2610.15855#page=27) motivate the bets. Neither settles one.

## Eight records to keep separate

- **Two directional predictions** concern pooled versus within-question discrimination and localization versus joint correctness. Report effect sizes and uncertainty. Lock a numerical event under a new ID before giving it a probability.
- **Two historical calls** preserve the early publisher and W18b predictions. Outlet routing can carry information. Residual rotation can improve recovery. These are reasons to refine the tests. Do not assign retrospective scores.
- **Four candidates** ask about speaker ownership, cross-modal rules, language donors and steering spans. Each needs a signed contrast, minimum effect and agreed endpoint before scoring. The linked source motivates the comparison. The protocol is a proposal.

## A fair score

Freeze the exact row, evidence cutoff and probability before examining the answer. Record the date and time zone. At resolution use 1 for the event and 0 for its complement. Keep a direct evidence link and a short explanation. If eligibility or version checks fail, leave the outcome blank.

For a resolved row the Brier score is the square of the probability minus outcome difference, `(p − y)²`. A forecast of 0.60 costs 0.16 if true and 0.36 if false. Lower is better. Score the research prior and personal forecast independently. Keep the CSV’s final column for the personal score. Two outcomes are too few to diagnose calibration.

**Debrief.** What did the evidence rule out? Name one rival that survived. A miss that changes correctness defeats exact miss neutrality, even if the net gain on newly hitting questions remains positive. That distinction matters more than winning this bet.
