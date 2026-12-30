# Move from a successful probe to a thesis question

**An independent twelve-week project for a student with prior ML experience.** Take one primary question to a decision. A strong submission may show that the extra machinery was unnecessary. The numerical assumptions and budgets on this page are examples for planning a new experiment. No new confirmation data come with this project.

## The question I would start with

**When does a hidden-state observer add information beyond a cheap correction for question wording?** Start with [the two displays](../Visibility/README.md). A probe can predict a signed interaction without ranking the individual requests that created it. A better observer can change no model answers at all. The dissertation opportunity is to predict *where* the discrepancy will disappear and distinguish a causal path from a better readout.

Give yourself 45 minutes without an assistant. Draw a causal sketch including evidence, side of the query, answer key, observed state, missingness score, answer attempt and the judge. Circle the arrows the existing data actually identify. Write one headline you want to defend and the easiest way someone could refute it. Then open the competing proposals.

<details><summary>My first three bets</summary>

- If the issue is mostly a stable query preference, a correction with one coefficient should transfer to new layouts about as well as a constrained observer. Hold the calibration data and selection budget fixed. A codebook change may destroy that transfer.
- If an internal route binds a query to the observed side, exchanging **naturally paired** evidence at that route should change a held response in the predicted direction. Equal changes under an irrelevant-panel exchange would weaken this explanation. First demonstrate the effect on natural inputs, then test internal swaps. A hybrid that changes the response by corrupting the residual is a weak mechanism claim.
- If most of the effect is answer convention, the margin on one leading-space letter and the judgment of a full response will disagree. Randomize all six answer codebooks, include one open response and measure how much the classification depends on the parser. Keep raw tokens and report responses left unresolved.

</details>

## A decision at each meeting

These are project weeks. Pause the reader's weekly clock as needed. At six hours per week a meeting may take two calendar weeks. Replace a proposed task when a prior result already resolves it.

| Week | Produce | Decision |
|---|---|---|
| 1 | Reconstruct the four-cell argument and the [one-coefficient rival](../Visibility/Offset.md) without importing the answer functions. | If one display and one question are all that deployment supplies, exclude observers consuming the rest of the quartet from the primary comparison. |
| 2 | Present [Arditi](../Refusal/Lineage.md), the [Suresh pair tables](../Histories/README.md) and [the direction controls](../Refusal/Controls.md). Give one audited number per source. | Is the claim about a state, a manipulation, an action or a judgment? Choose one as primary. |
| 3 | Make 24 new development layouts. Use different instruments and group any recolored copies under their source layout. Vary reading position, occlusion and whether an answer is recoverable. | Have a second reader adjudicate answerability without seeing model scores. Rewrite ambiguous tasks before fitting. |
| 4 | Build side-only, visible-color-only, logit-only, scalar-offset and internal observers. Select on development data and log the budget allocated to each. | Exclude choices that need counterfactual queries at test time unless the planned service supplies them. A tiny model that wins fairly is a useful outcome. |
| 5 | Run a paired pilot under the [hardware protocol](../Precision/Pilot.md). Fit on one set and estimate variation on another. Log cache precision, processor revision, answer sites, timing and failed samples. | Stop if the effect is unstable to a numerical control or alignment check. Use a smaller comparison when the desired precision is infeasible. |
| 6 | Predict failures on one fresh renderer, one unseen question form and one answer order omitted from selection. Build a [negative control](../Microscope/Donors.md) matching token count and approximate state displacement. | Keep one shift primary. If a direction is chosen after inspecting shifts, obtain new data for confirmation. |
| 7 | Deposit a time-stamped [protocol](Protocol.md) locally. Specify the family ID, parser, separate losses, ties, uncertainty unit and a mock figure. Have a second person try to break the scorer using fabricated rows. | Do not use the same generator, helper and unit test as the only evidence for a key invariant. |
| 8 | Run the fixed comparison on untouched layouts. Save outputs at the granularity of one attempted question. | Keep a full roster including errors. A failure to run is a recorded outcome. |
| 9 | Verify one entire path from pixels through the model to the reported statistic. Show a raw crossover table. Compare results with and without uncertain labels. | Keep the original result visible next to every revised analysis. Describe failures before trying a new method. |
| 10 | Run an internal exchange on a separate mechanistic panel if justified. Compare matched donors, an irrelevant position and the same site under a held-out query. | A good diagnostic can remain useful even if the internal causal story fails. Score the two claims separately. |
| 11 | Give a peer the replay command, hypothesis and inputs. Withhold your interpretation. Collect a numerical reconstruction and the strongest rival. | If the sign or unit is irreproducible, debug the discrepancy before making a broader claim. |
| 12 | Submit a two-page paper, technical appendix, reproducible code archive and one figure with denominators. Give a five-minute talk and take ten minutes of questions. | Explain what would change your mind, what failed, what another lab can test, and what you chose after looking. |

## How large should the confirmation panel be?

Consider a **new proposed service** choosing whether to request more evidence. Let $U$ score appropriate deferral on an unanswerable item and $V$ score a correct delivered answer on an answerable item. For each independent layout family, average over the locked conditions of that family. Compute $D_U,D_V$ as the candidate's scores minus the simpler observer's, each in $[-1,1]$. These are differences of two decisions using identical information budgets. If the observer is never connected to the service, describe this as an offline policy simulation.

Suppose that success requires improvement in mean $D_U$ of more than .05 and loss in mean $D_V$ of less than .02, so the two lower thresholds are .05 and −.02. Both margins require domain justification before use. A claim requiring **both** conditions is false if even one null is true. Requiring both one-sided tests to reject at .05 controls the false probability of the combined claim at .05 under valid individual tests. Searching many observers for a winner changes that argument.

**Calculate before scaling.** If the first endpoint is a single binary decision per family and paired wins and losses occur with assumed probabilities .30 and .15, its mean is .15 and its variance is $.45-.15^2=.4275$. A one-sided normal planning approximation for 80% power on this endpoint alone is

$$n=\left\lceil(1.645+.842)^2\frac{.4275}{(.15-.05)^2}\right\rceil=265.$$

That calculation leaves the access condition unresolved. For a conservative alternative, assume independent family vectors, a fixed design and no peeking. Hoeffding's inequality gives a one-sided lower bound $\bar D-\sqrt{2\log(20)/n}$ for each mean at level .05. If the true gap above a threshold is $g>0$, sufficient sample size for at least 90% power on that component is

$$n\ge\left\lceil\frac{(\sqrt{2\log(20)}+\sqrt{2\log(10)})^2}{g^2}\right\rceil.$$

<details><summary>Derive it and check which endpoint costs more</summary>

Failure requires the average to fall below its expectation by at least $g-\sqrt{2\log(20)/n}$. Make that quantity at least $\sqrt{2\log(10)/n}$. Apply the lower-tail inequality on a variable of range two. With true means .15 and .03 the gaps are .10 and .05, giving 2,111 and 8,441 families. Taking the maximum gives at least 80% power for the joint test by the union bound on the two failure probabilities. The argument permits dependence of the two outcomes within a family.

These counts are sufficient and can be very wasteful. They are **not** estimates of required GPU memory. Simulate the joint gate from a separate pilot, specify the uncertainty model and compare with a sharper justified procedure. A tiny pilot cannot certify the tails. A fixed finite-panel description can be worthwhile when a population comparison is unaffordable.

</details>

**Cost check.** Two displays, two questions and six codebooks give 24 forced requests per layout per model. Two checkpoints on 265 layouts need 12,720 requests. At 8,441 layouts that becomes 405,168. This illustrative bill assumes the two displays contain both answerable and unanswerable cases. It excludes open responses, controls, restarts and training. Reuse image features only if the corresponding full-forward comparison passes. Benchmark 16 development layouts with the exact processor and sequence lengths. Estimate time from measured throughput, then test one resumed shard. Use [the existing cluster study](../Binding/Cluster/README.md) to learn result validation and resumption. It runs its own experiment. A new measurement needs its own manifest and array worker.

## Two transfers after the first paper

**Fairness and image generation.** Replace an aggregate safety score with a ledger on ordinary clothed-adult requests. Preserve attempted, candidate, delivered, blocked, adjudicated, unknown and useful outcomes separately. For unsolicited nudity, define the violation and distinguish it from sexualization and from a detector flag. Use approved adult metadata and paired family identifiers. A missing candidate after a filter decision cannot be counted as a clean generation. Compare descriptor terms for gender, racialization and age with intersectional cases and separate calibrated reviewers. Inventory representational harms such as authority denial and age-related competence assumptions separately. A difference by prompt descriptor does not diagnose a person's identity. Start with [the exposure audit](../Fairness/README.md) and [the service exam](Service.md). The hard question is which comparison can distinguish a change of generation from a change of who receives service.

**Robustness and refusal.** For an authorized benign stress test, compare the ordinary question with a misleading visual cue, absent evidence and a neutral matched surface change. Use [the placement study](../Placement/README.md) to separate an actual input family from a norm certificate. For the literature on refusal-direction attacks use [the lineage](../Refusal/Lineage.md) and [the judge analysis](../Refusal/Evaluation/README.md). Record the attacker's access, the unit of success, which comparisons selected the examples and whether any measured event says a useful answer was produced. Hold legitimate answerable controls alongside every protection claim. A release score alone cannot identify the pathway that produced it.

**Working with AI.** Keep a copy of the test you wrote before asking for code. Give an assistant a verbal specification and only fabricated development cases. Ask it to derive a counterexample to its own result. Use a second derivation or a person who has not seen the implementation. For a probe score, compare an exact four-case enumeration to the tensor calculation. For a published number, reconstruct its denominator from the source. Finish by reproducing the core argument in ten minutes with no assistant. A missing step becomes next week's retrieval problem.
