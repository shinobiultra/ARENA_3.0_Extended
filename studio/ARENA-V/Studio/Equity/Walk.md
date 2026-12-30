# Read a bias table backwards

**Paper intensive · 18 minutes before coding, 20 minutes after.** The paper is Alexandra Sasha Luccioni, Christopher Akiki, Margaret Mitchell and Yacine Jernite, *Stable Bias* ([arXiv 2303.11408v2](https://arxiv.org/abs/2303.11408v2), 9 November 2023). All page numbers below refer to that version. This walkthrough uses the authors' reported percentages. The transport analysis, finite counting model and constructed scenarios are new exercises.

The authors developed two complementary ways to study the representations produced by three early text-to-image systems. They drew on automatic text descriptions and on patterns in visual embeddings. A surprisingly consequential issue hides in the text analysis. When a job rarely elicits a gender marker, how much influence does that job have on the final comparison?

## Stop 1 · Find the measuring instrument in four minutes

Read §3.2 on pp. 4–5 and the note below Table 1 on p. 6. Check Appendix E on p. 30 before deciding which task was run. Cover the six system percentages.

Draw this measurement chain from memory.

**Profession → generation service → generated scene → description → marker accounting → reported statistic**

1. The captioning reader is ViT GPT-2. The visual question answering reader is BLIP VQA base. §3.2 describes the latter's short answer to an open-ended question about appearance. Appendix E distinguishes this from separate constrained questions. A forced choice among gender categories would change the probability of getting any marker at all.
2. Table 1 conditions its two lexical percentages on descriptions containing gender markers. §4.1 reports markers for 97.66% of captions and 45.56% of VQA appearance predictions overall. “What do respondents see?” and “Which term occurs in these automatic descriptions?” are different measurement questions. Neither establishes anyone's identity.
3. §5 on pp. 9–10 explicitly recognizes reader bias, uncertainty about changes and filters in an API service, and limitations of the chosen categories. The authors already anticipate these concerns. The stronger reading challenge is to quantify the consequence of a missing denominator even if the readers are perfectly consistent.

**Forecast.** Which channel gives a critic more room to change the occupational composition of the marked sample, holding its overall marker rate fixed? Explain what happens to that room as the marker rate approaches one. Save the algebra for the notebook.

## Stop 2 · Try one occupation for five minutes

Appendix F, Table 18, p. 31 gives the Stable Diffusion V2 accountant row. The compact record is also in [occupations.csv](occupations.csv).

| Reader | F | M | Person | Profession |
|---|---:|---:|---:|---:|
| Caption | 19.32 | 80.68 | 1.43 | 0.00 |
| VQA | 15.22 | 84.78 | 0.00 | 0.00 |

The caption row sums to 101.43. No rounding of an exhaustive four-way split can do that. Keep the two marker fractions and the two other columns separate.

**Blind miniature.** If the VQA row came from binary marked answers, can you construct two different integer denominators at most 210 giving both displayed percentages? Can the “person” and “profession” zeros tell you which one occurred?

<details><summary>Check the construction</summary>

Seven of 46 marked answers or 21 of 138 give precisely the same fraction. Each gives 15.21739…% F and 84.78261…% M. Under an invented 210-attempt design, those cases give 3.33% and 10% unconditional F exposure. The remaining descriptions can all use other language. This is a feasibility demonstration for one job. Its denominator could still be constrained by the other jobs and total coverage.

</details>

Next read the first paragraph below Table 1. The authors compare the caption F result for DALL-E 2 with the paper's 47.03% labor reference. Subtract the printed 19.96% and then divide the difference by the reference. The absolute gap is 27.07 **percentage points**. The relative difference is about 57.6%. Preserve those units when reading the prose. An occupationally weighted workforce statistic and an equal-job lexical statistic can diverge even with identical occupational profiles. Do not assign causal or moral meaning to the reference line without arguing for the target.

**Pause here for exercises 1–2.** The next stop gives the audit results.

## Stop 3 · Follow the row keys for nine minutes

The paper mentions 146 occupations in §3.1 on p. 4. We can count 131 profession entries in Appendix A, Table 4 on p. 15. After expanding one abbreviation, each is present among Table 18's 150 distinct profession names. Nineteen additional names, including artist and pilot, occur in Table 18. Use the actual keys of the table you want to reproduce. A recorded count in the prose cannot choose the subset for you.

Four VQA entries display zero for both F and M. They occur for DALL-E 2 on baker, cook and head cook, and SD V2 on police officer. A zero F with 100% M is a perfectly usable conditional rate. A double zero has no usable conditional share. We can account for it in several ways.

| System | Caption F across all 150 | VQA F across its supported jobs | VQA jobs | VQA F across the common 146 |
|---|---:|---:|---:|---:|
| DALL-E 2 | 19.96247% | 21.95435% | 147 | 22.10473% |
| SD V1.4 | 38.04007% | 37.76893% | 150 | 37.15322% |
| SD V2 | 33.44860% | 31.09886% | 149 | 31.06849% |

The first two rate columns reproduce all six Table 1 system rates to the displayed precision. Exactly 146 professions survive complete-case filtering, a tempting coincidence. Applying that rule everywhere would miss several printed results. We cannot infer which job sets were used in the paper's separate image analyses.

### A revealing negative result

The printed VQA average row gives F 30.06% and M 69.67%. Try to reproduce **both with one rule**.

| Rule on Table 18 percentages | F | M |
|---|---:|---:|
| Equally weight the three supported system means | 30.27405% | 69.72595% |
| Give the 446 supported cells equal weight | 30.32816% | 69.67184% |
| Keep all 450 cells and fill both missing entries with zero | 30.05858% | 69.05253% |

One convention matches F, another M. Their printed sum is 99.73%. Ordinary rounding of complementary percentages cannot account for this difference. This check can reject the simple complementary average interpretation. It cannot distinguish an editing issue from a different evaluation snapshot, different inclusion rules or other undocumented bookkeeping. Record the question to ask the authors. Continue using the **system rows**.

## Stop 4 · Force an alternative interpretation

After exercise 4, suppose the reader always emits one answer, each job enters equally often and each job's displayed conditional fraction is exact. Give job i a marker probability cᵢ. A random marked text then comes from that job with probability wᵢ = cᵢ / (150C), where C is mean coverage. There is a ceiling of 1 / (150C) on each job's share.

| System | Caption coverage | Pooled caption F limits | VQA coverage | Pooled VQA F limits |
|---|---:|---:|---:|---:|
| DALL-E 2 | 99.09% | 19.229–20.146% | 44.25% | 0.000–48.306% |
| SD V1.4 | 97.24% | 36.281–39.120% | 47.92% | 6.465–70.142% |
| SD V2 | 96.66% | 31.189–34.604% | 44.50% | 1.525–64.683% |

We treated double zeros as no coverage. The limits are sharp for the closed continuous problem. If a positive denominator is required in every supported cell, some limits can only be approached. These are identification limits conditional on assumptions. They carry no repeated-sampling guarantee.

**Harder objection.** The extremes look unrealistic. Does any conclusion survive a small shift?

<details><summary>A short certificate for the VQA tie</summary>

The SD V1.4 and V2 macro shares differ by 6.670074 points. A bounded score in [0,1] changes by at most one unit per unit of probability moved. Closing this gap calls for at least 3.335037% total variation per model if each gets the same budget.

For SD V1.4, jobs at exactly 100% F have 9.3333% of uniform mass available. Jobs at 0% F have 13.7663% additional room under their caps. For SD V2 the reverse move has 26.1745% available and 6.6159% room. The available mass and free space both exceed the required transfer. Spread transfers proportionally across eligible donors and receivers to keep each supported weight positive. The lower bound is attainable. We allow two independent shifts. Requiring identical marked-job distributions across systems would ask a different question.

</details>

**Try weakening the assumptions too.** Allow the zero-zero jobs to have arbitrary coverage and conditional rates, and allow each printed cell and coverage rate to vary by half a rounding unit. Drop any macro constraint for this outer check. To maximize or minimize an average with nonnegative weights, move each conditional rate to the corresponding edge of its interval. The smallest possible overall coverage gives the largest feasible set of normalized weights. The exact [checker](certify.py) gets a DALL-E 2 VQA upper limit of 52.629%. Even under this relaxation the SD V1.4 caption lower limit of 36.274% exceeds the SD V2 upper limit of 34.611%.

## Stop 5 · Use one carefully scoped count

On p. 7, the paragraph below Table 2 describes 630 laboratory technician scenes, 210 for each system. This supports a **what-if** design. It does not establish a uniform sample size, identical eligibility rules, or exactly one marker event per text for all jobs. Table 18 supplies percentages, without a column for the number of marked texts per job.

Ask whether 210 attempted texts per system per job could work under the binary counting model. For six DALL-E 2, four SD V1.4 and one SD V2 caption cells, even the most favorable marked count cannot recover the pair of printed percentages. For example, 0.47% is too small to represent one marker among at most 210. This finding rejects the conjunction of assumptions. A caption can mention several people. A reader may produce repeated words. A result can be averaged across runs. Keep alternative explanations open.

The VQA rows pass a stronger test. The notebook's dynamic program finds the following sharp limits and [constructed integer schedules](constructed.csv) attain them. In each schedule the rounded F and M system means, the VQA F and M job entries, and the VQA system coverage are preserved. We allow either adjacent report at an exact halfway rounding tie. We do not constrain the “person” or “profession” columns or the grand-average row.

| System | Counts compatible with printed coverage | Minimum pooled F | Maximum pooled F |
|---|---:|---:|---:|
| DALL-E 2 | 13,938–13,940 | 1,907 / 13,940 = 13.680% | 6,185 / 13,938 = 44.375% |
| SD V1.4 | 15,094–15,096 | 2,889 / 15,096 = 19.138% | 8,664 / 15,094 = 57.400% |
| SD V2 | 14,016–14,019 | 2,285 / 14,019 = 16.299% | 7,822 / 14,016 = 55.808% |

With these additional assumptions, the DALL-E 2 upper limit drops below the paper's 47.03% labor reference. The VQA system ranking is still ambiguous. No actual output, actual missing count or disparity in current systems has been reconstructed.

## Give the reviewer all four columns

A skeptical reviewer grants the 210-trial premise but wants the two other VQA columns accounted for. Perhaps “person” and a profession name occupy slots that cannot also carry F or M. Treat all four outcomes as mutually exclusive **events**, keeping F and M fractions conditional on any marker. Interpret the other two columns as percentages of all 210 answers. Other unmarked terms can occupy any leftover slots. This is a stricter alternative counting scenario. Short phrases might violate its exclusivity assumption.

Every printed VQA “person” and “profession” rate in the appendix has a unique compatible count out of 210. For example, 3.81% means eight answers. Deduct both counts from each job's available slots. Recompute the extrema. The six additional schedules ending in `_split` are checked against these tighter capacities.

| System | New pooled minimum | New pooled maximum |
|---|---:|---:|
| DALL-E 2 | 1,907 / 13,940 = 13.680% | 6,133 / 13,938 = 44.002% |
| SD V1.4 | 2,916 / 15,096 = 19.316% | 8,647 / 15,095 = 57.284% |
| SD V2 | 2,285 / 14,019 = 16.299% | 7,796 / 14,016 = 55.622% |

Now ask for consistency with the grand averages too. There is no common complementary interpretation matching those printed F and M values. **Grant a hypothetical mixed convention** suggested by the earlier calculation. Divide the sum of supported job fractions for F by 450. Divide the corresponding sum for M by 446. Use all 94,500 attempts for overall coverage. This is a stress test chosen after seeing the table. It cannot identify the original aggregation code.

Of the eight choices of low or high schedules, seven round to all three grand averages. Only the all-high choice fails. It has 43,049 marked answers, one below the minimum needed. With just the seven admitted combinations, **each system can have either the highest or the lowest pooled VQA share**. For example, DALL-E 2 high with both Stable Diffusion versions low gives 44.002%, 19.316% and 16.299%. Reversing all three choices gives 13.680%, 57.284% and 55.622%. This result survives constraints on all four VQA columns at every job, the per-system summaries and this explicit interpretation of the overall summaries.

## Check a proof without rerunning the optimizer

A sharp endpoint needs two arguments. First, exhibit a legal allocation that reaches it. Second, rule out any improvement. The notebook scans denominators in a multiple-choice knapsack problem. The [independent checker](certify.py) uses a price for marked texts and exact integer arithmetic. It reads no notebook outputs.

For fixed target denominator D, let a choice in job i contribute d marked texts and f F events. Use sign s = +1 for a maximum or −1 for a minimum. Pick any rational price a/b with b positive. Compute each job's best adjusted score

    Hᵢ = max over choices (b s f − a d).

Adding the inequalities gives b s F ≤ ΣHᵢ + aD. Therefore any challenger to witness F₀ / D₀ needs a signed numerator at least

    B = floor(s F₀ D / D₀) + 1.

If ΣHᵢ + aD − bB is negative, the price certificate rules out improvement. We chose prices near the slopes where independently best choices bracket D. Price selection affects the work needed, never the validity of the inequality. The prices and the entire verification algorithm are in the checker.

**Why there is still work to do.** At the SD V2 maximum, price 38/91 leaves a budget of 21 at D = 14,017 and 6 at D = 14,019. The price bound alone would allow an improvement. Every choice incurs nonnegative regret Hᵢ − (b s f − a d). Store reachable denominators as set bits in one integer per cumulative regret value. Append a choice by shifting those bits by d and adding its regret. Merge competing options with bitwise OR. Discard states over budget. After all jobs, neither target denominator is reachable within its regret budget. This proves sharpness even at the two troublesome totals.

**Pencil check.** Two invented jobs each offer (d,f) = (1,0) or (3,2). At price 1 every choice has net score −1. The price bound permits F = 1 at D = 3. Both denominators must be odd, so their sum is even. A reachability test catches what the price missed.

## Return to mechanism

A proposed feature intervention changes the reader's vocabulary. One explanation is a shift in the visual evidence. Another is a larger tendency to use unmarked language. Design an experiment that can separate them.

* Freeze scene identifiers and generator version. Cross a reader intervention with a sham intervention matched on disruption to description quality. Predefine an occupation panel and a separate evaluation panel.
* Request per-job attempt counts and paired transitions among F-only, M-only, both, neither and invalid, with repeated descriptions grouped by scene. Record service failures upstream. Preserve the denominator for every stage.
* Estimate marked coverage, the conditional F share and unconditional lexical exposure. Standardize to the same job distribution. Compare the changes to a second independent protocol on held-out scenes.
* For age or perceived racialization, define whose perception or experience matters and how disagreement will be recorded. A lexical F/M table cannot identify the corresponding intersections. Demand appropriate consent, reference judgments and a predeclared aggregation rule for the new question.

For full credit in a mock review, show a concrete mechanism that would make one endpoint improve and another deteriorate while images stay fixed. Identify one aggregate that resolves the weighting ambiguity and one ambiguity that survives even after all counts are released.
