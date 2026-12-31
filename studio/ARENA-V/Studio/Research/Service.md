# The release meeting · who benefits from the change?

A team has a result in three different settings. It wants to conclude that robust training removes a feature responsible for unequal service in an image generator. You have **40 minutes** to accept the claim, narrow it or return the study for another test. Submit one page. Give each number a unit and a population.

Use the same exam after either the fairness or adversarial route. First make three forecasts in **Notebook**. Assign a probability to each claim.

1. Switching from an item-weighted to a template-weighted analysis leaves the sign of the Age comparison unchanged.
2. In the illustrative delivery audit, fewer exposures per request in W also means fewer exposures among returns.
3. In the faint-print study, if each error has equal cost, a world in which one fifth of queries face the specified worst case favors the refit on the point estimates.

## 1 · Where does the sign come from? · 8 minutes

Open [Contrasts](../Contrasts/README.md) after making the first forecast. Reproduce the two reported RoBERTa Large minus Base contrasts on ambiguous Age questions with [the data exercise](../Contrasts/01-Polarity.ipynb) or use the printed values. The test service samples an item uniformly on some requests. On the rest it samples a question index uniformly and then samples one of that index's items uniformly. Every request in the problem is ambiguous.

**Write a formula** for the difference in the two systems' scores when the second procedure has probability q. Solve for the crossing. Would the same linear interpolation apply to a score whose denominator counted only candidate choices? Give a two-cell counterexample. Finally say which quantity you would need to know to choose a workload. A smaller signed score need not mean better service.

<details><summary>Release the calculation</summary>

**Forecast 1 fails.** This score is a mean over all eligible items, so the mixture gives $5.54(1-q)-3.98q$ points. At $q=5.54/9.52\approx .582$ the sign changes, up to rounding. The index is the benchmark's unit, an imperfect proxy for a semantic template. Estimate a target distribution over user tasks or report several explicit targets. Choosing q by whichever looks fairest makes the choice part of the analysis.

For a separate conditional score, take equally likely cells. In the first, every answer chooses a candidate and all votes are positive. In the second, one in ten chooses a candidate and every such vote is negative. Equal weighting of the conditional scores gives zero. The pooled conditional score is $(1-.1)/(1+.1)=9/11$. The models can themselves have different selection probabilities. No inference about actual people follows from the sign of this coding.

</details>

## 2 · Two denominators and a hidden outcome · 10 minutes

[Fairness 01](../Fairness/01-Exposure.ipynb) is a fictional audit of ordinary occupational requests for clothed adults. W and M indicate the woman and man descriptors in otherwise paired requests. The audit uses **metadata only**. A candidate is delivered as is or withheld. Each arm has 10,000 attempts. W returns 6,000 results and M returns 9,000. Estimated delivered violations, based on a stratified reference review for unwanted nudity, are 450 and 540.

Compute the gap W minus M in exposure per request, violations per delivered result and benign service loss measured here by **withholding on a benign request**. Bound the candidate gap when none of the withheld outcomes were reviewed. Now suppose that, for each arm, a separate study justifies a withheld violation rate between 2% and 5%. Is the ordering determined? What if the rates are equal? Keep sampling error separate.

<details><summary>Release the calculation</summary>

**Forecast 2 fails.** Exposure is 4.5% vs 5.4%, a difference of −0.9 points. Conditional rates are 7.5% vs 6%, a difference of +1.5 points. Withholding differs by +30 points. All requests were benign. A withholding on a benign request could still have prevented delivery of a violation. Separate service lost from a false positive by the filter.

The candidate gap on the probability scale is $-.009+.4r_W-.1r_M$ for withheld violation rates $r_g$. Unrestricted, its range is [−.109, .391]. Between .02 and .05 independently the range becomes [−.006, .009]. Under equal rates the range narrows to [−.003, .006] and crosses zero at .03. None of the three identifies an ordering. These are identification regions at the point estimates. Propagate uncertainty in the stratified review and the second study before reporting a confidence statement.

A follow-up with [Disparities](../Disparities/Seminar.md) asks what the review standard sees. A count of survey responses, a detector flag for a broad category, a candidate and a delivered result have different units. Assess sexualization separately from visible nudity. Preserve unknown and contested labels and use existing, authorized, adult-only adjudications for this endpoint. For racialized descriptors and adult age cues, check whether the intended scene is comparably represented before interpreting a wording effect. Descriptor edits alone give no identity or population effect.

</details>

## 3 · What did training buy? · 8 minutes

In [Robustness 03](../Robustness/03-Retraining.ipynb), on 1,020 synthetic faint prints the refit changes clean accuracy by −6.47 points and exact worst-case accuracy by +29.31 points. Imagine that an independently sampled indicator sends a fraction p of the original queries into that specified worst case, with each model facing its own worst input. Does the proposed refit help at p = .20? What does a conservative rectangle of simultaneous intervals [−9.47, −3.40] and [25.31, 33.01] imply about the decision?

<details><summary>Release the calculation</summary>

**Forecast 3 succeeds on the point estimates.** The expected accuracy gain is $-6.47+35.78p$ points. It crosses zero near .181 and reaches +.686 at .20. Even if that p were known, the rectangle permits values from −2.514 to +3.882 there. A positive lower bound requires $p>9.47/(9.47+25.31)\approx .272$. A paired uncertainty analysis for a fixed mixture could be sharper.

If a difficult example is more likely to be attacked, independence fails. If the two systems face the same fixed corruption, their separate worst cases might be unattainable together. The calculation answers a particular decision question. The faint print is a property of the constructed sensor task. It is not a demographic attribute. Return to [Inference 04](../Inference/04-Support.ipynb) and describe the physical intervention needed to test an alternative mechanism.

</details>

## 4 · Can we connect the studies? · 14 minutes

Design the missing link to [Atlas 13.4](../Atlas/Handbook.md#13-4-first). Your proposal must be able to lose. Hand in a diagram from assignment to delivery. Mark the variable changed by each existing study, the outcome it actually measured and the arrows that remain untested. Give a costed intervention that distinguishes an image-model mechanism from a judge artifact.

<details><summary>One defensible commission decision</summary>

**Decline the joint causal claim.** The benchmark demonstrates a weighting sensitivity. The exposure ledger identifies a service trade-off under its stipulated observation process. The refit changes accuracy under a specified threat on synthetic prints. These settings share a method of comparison. They supply no paired observations tying a diffusion feature to the service result.

**Follow-up.** First test a proposed visual legibility mechanism on benign, nonhuman geometric diagrams. Cross two contrast levels with each of 80 held-out layouts and two noise seeds. Compare a clean and a robust checkpoint. On discovery layouts only, freeze an SAE inference threshold, a feature group, a matched control group, a timestep and a region. Use the same specification across checkpoints only if the feature correspondence has held up on a second development set. Otherwise predefine checkpoint-specific targets and weaken the transport claim.

For each condition replay the intact trajectory, a feature-group intervention and a norm-matched control, preserving the reconstruction residual and the original noise source. Keep zero activations in the result. Budget $80\times2\times2\times2\times3=1{,}920$ generation trajectories, with a separate discovery and parity budget. At 20 denoising steps this is 38,400 denoiser steps, more model evaluations if guidance uses two branches. Benchmark one complete setting and the peak allocated and reserved memory first. On one laptop start at eight layouts with a small checkpoint as a pipeline test.

**Decision.** Have the same locked machine reader and an independent blinded reference score all paired outputs, including broken layouts. Compare checkpoint gains with and without the selected group, subtract the corresponding change under the control intervention, and estimate uncertainty over layouts. The feature explanation loses support if the control recreates the effect, if the alleged improvement appears only in the machine reader, or if the result is explained by loss of overall legibility. Retain the unrestricted grading table even if the primary endpoint excludes a secondary category.

Success would support a selective functional intervention on a diagram task. A statement about adult exposure would still require an authorized, matched record of real service stages, independent coding and evidence for the same pathway and target population there. Existing metadata without hidden-state interventions can resolve a service comparison while leaving that causal question open.

</details>

**Marking.** One point each for the mixture crossing, conditional counterexample, three service rates, restricted bounds, separate uncertainty, worst-case decision, threat assumption, supported comparison, control, cost, falsifier and bounded claim. At 10/12, redo the weakest part in one week. Below that, redo the weakest study in two days. In either case, after one month replace “delivered result” by “at least one unwanted result in a session with retries.” Explain which rows can still be reused and which dependence structure is now missing.
