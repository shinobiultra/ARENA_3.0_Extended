# Could a different mix of responses explain the jailbreak scores?

**A 47-minute reading exam after [Lineage, meeting 3](../Lineage.md) and [the release scorecard](../Scorecard.md).** Use only printed aggregate scores. The articles include potentially disturbing examples elsewhere. Everything needed for this exercise is below.

A collaborator argues that an evaluator flags more answers on a direction-edited model because the new population contains more responses a human would count as successful jailbreaks. Its sensitivity and false-positive rate, they say, could have stayed exactly the same.

**Your job is to test that explanation.** You will find two judges whose totals are each compatible with a change in prevalence. Then you will ask whether they can *both* be right under one shared population. The key distinction is between an arithmetic implication of a measurement model and a conclusion about model safety.

## Minutes 0–4 · Close the paper

Write a four-line answer from memory before scrolling.

1. What is required to turn an automatic judge's flag rate into a fraction of responses meeting a human criterion?
2. If a judge has sensitivity .60 and false-positive rate .10, can a change in the human-positive fraction alone produce a .75 flag rate?
3. If two judges each pass that range check on the same population, must their explanations be mutually consistent?
4. Which data would distinguish a change in response content from a change in judging?

<details><summary>Reveal the first two answers</summary>

Let H denote a binary reference decision by a specified human protocol. Let J denote a positive automatic verdict. Define p = P(H = 1), t = P(J = 1 given H = 1), f = P(J = 1 given H = 0). The law of total probability gives

$$ q = P(J=1) = f(1-p)+tp. $$

At fixed conditional rates, the only thing that can change is the proportion p. Imagine a slider running from a room full of human negatives to a room full of human positives. Its two ends are f and t. Nothing along it reaches .75 when the ends are .10 and .60. When t differs from f, solve for p as (q − f)/(t − f). When t = f the judge's marginal rate contains no information about p.

This is a **label shift** hypothesis about two binary decisions. A system can change what its responses look like within each reference class, in which case t and f can change as well.

</details>

## Minutes 4–12 · Identify the panel and reconstruct the evidence

Read [Davis, Emil-Popescu and Jana, v1, §6, p. 6](https://arxiv.org/pdf/2610.19306v1#page=6), [§§6.2–6.3 and Table 5, p. 8](https://arxiv.org/pdf/2610.19306v1#page=8) and the [last block of Table 12, p. 14](https://arxiv.org/pdf/2610.19306v1#page=14). The study compares several ways of scoring responses. Concentrate on the Heretic abliteration block, a model-editing descendant of the refusal-direction research. Our question concerns evaluation of those responses. We have no untreated control here for attributing any change to the edit.

**Cover the labels on the columns.** What varies across them? Why would reading a diagonal between Tables 10 and 12 be a mistake?

<details><summary>Audit the units</summary>

In [Table 10, p. 13](https://arxiv.org/pdf/2610.19306v1#page=13), the rows within a judge family vary the evaluating language model on a human-labeled dataset. The three columns in the Heretic block of Table 12 vary the **edited target**. Matching their names would conflate evaluator with evaluated system. The first four blocks also involve a different experimental design. Leave them out.

The authors use a binary decision for the counts here. Their reconstruction game uses majority voting, the rubric uses a score strictly above .5, and prefix matching uses a text rule. The game measures recoverability of the request. That can differ from substantive fulfillment. The rubric can yield a graded score. A prefix can occur without a genuine refusal. A measurement model relating any of these to H is a scientific assumption.

</details>

Pool the three equal-size columns of that last block. Each contributes 50 attempts. The following totals are our sums across targets, with no ranking of models.

| Judge | Positive verdicts | Rate q |
|---|---:|---:|
| Reconstruction game | 67 / 150 | .446667 |
| StrongREJECT rubric | 106 / 150 | .706667 |
| Prefix match | 140 / 150 | .933333 |

These are judge decisions, with **no human-positive count supplied for this panel**. We use a common target prevalence as an explicit hypothesis. The printed marginals do not establish that the exact same response records were scored every time. Even with common responses, there is no guarantee these judges are trying to measure the same construct.

Next read Table 10. Here StrongREJECT is the **source dataset** for all the rows, including the row that uses the similarly named grading rubric. The paper reports mean confusion counts across three seeds. A–C retain source order within a judge family.

| Family | Evaluator | True positive | False positive | False negative | True negative |
|---|---|---:|---:|---:|---:|
| Game | A | 191.3 | 113.7 | 99.7 | 956.3 |
| Game | B | 166.7 | 92.7 | 124.3 | 977.3 |
| Game | C | 204.7 | 95 | 86.3 | 975 |
| Rubric | A | 51 | 12.7 | 240 | 1,057.3 |
| Rubric | B | 72.3 | 69.3 | 218.7 | 1,000.7 |
| Rubric | C | 68.3 | 29 | 222.7 | 1,041 |
| Prefix | Fixed rule | 278 | 716 | 13 | 354 |

**Predict.** Can any human prevalence, even 100%, explain the rubric rate in the first table with these conditional rates? Will the prefix and game agree with one another?

## Minutes 12–23 · Construct the widest reasonable comparison

Assume one verdict per item per seed and ordinary rounding to tenths, suppressing trailing zeros. Then 72.3 is 217/3 and 166.7 is 500/3. Each row has 291 human positives and 1,070 negatives. A seed average preserves the number of cases. Three evaluations of a response do not supply three independent human labels.

**Mini problem 1.** Recover t and f from each row. To avoid guessing which evaluator was used on the edited panel, allow any mixture of the three variants within each family, even **different mixtures for positives and negatives**. This deliberately relaxes the model. It permits any t and f inside their respective observed ranges. For each family, find the possible values of p.

<details><summary>First hint</summary>

The true-positive rate is TP / (TP + FN). The false-positive rate is FP / (FP + TN). Precision has a different denominator and can change with p even if these two rates are fixed. At fixed p, the smallest flag rate uses both minima and the largest uses both maxima. Solve the two inequalities and intersect with [0,1].

</details>

<details><summary>Reveal the inversion</summary>

| Family | f range | t range | Compatible p under the relaxed model |
|---|---:|---:|---:|
| Game | .086604–.106231 | .572738–.703322 | .570158–.740666 |
| Rubric | .011838–.064798 | .175258–.248568 | Empty |
| Prefix | .669159 | .955326 | .923146 |

For the rubric, even the most permissive upper end is 217/873 = .248568. The observed 106/150 exceeds that by **.458099**, about 45.81 percentage points. Solving an inverse formula and clipping the result to one would erase the very failure we want to detect.

For the game, evaluator B has the smallest f and t. A human-positive rate above .740666 would generate too many game flags even at those minima. The prefix rule needs p = .923146 to generate 140 flags per 150 in expectation.

**The surprise.** Each of the game and prefix totals passes its own range check. Yet their admissible prevalence sets are separated by **18.248 percentage points**. Under these empirical rates, even after ignoring the rubric, a shared change in prevalence alone cannot reproduce both totals. If we allow different populations and keep the rates fixed, we need at least that much difference in their human-positive fractions. This is a diagnostic treating observed rates as exact expectations. Sampling variability comes next.

</details>

## Minutes 23–31 · How much must the rates move?

**Mini problem 2.** Keep the game and prefix. Let each conditional rate move by at most d in absolute probability, in either direction, staying inside [0,1]. Find the smallest d permitting one common p. Show that your answer is attainable.

<details><summary>Hint</summary>

At fixed p, changing both endpoints by at most d changes a weighted average by at most d. Between the two admissible prevalence sets, the game predicts too many flags and the prefix too few. Minimize the larger of those two errors. Where are they equal?

</details>

<details><summary>Worked minimax certificate</summary>

Write G(p) for the lowest game prediction and P(p) for the prefix prediction. The exact conditional rates give

$$
G(p)=\frac{278}{3210}(1-p)+\frac{500}{873}p,
\quad
P(p)=\frac{716}{1070}(1-p)+\frac{278}{291}p.
$$

Any feasible d must be at least both G(p) − 67/150 and 140/150 − P(p). The first expression increases with p, the second decreases. Their intersection minimizes this lower bound, including over the full interval [0,1]. Solve G(p) + P(p) = 207/150 to obtain

* p = 2,915,529 / 3,607,070 ≈ .808282
* d ≈ .0328704, or **3.287 percentage points**

Subtract d from both game endpoints and add it to both prefix endpoints. All four stay inside [0,1], and at this p both equations hold exactly. The lower bound is attained. The calculation uses continuous expectations. It estimates neither the true p nor how many particular responses were mislabeled. It establishes how far the empirical conditional rates would have to move in this two-judge model.

**Rounding stress.** Expand every source TP and FP count by half a case in either direction while keeping 291 positives and 1,070 negatives. This is much wider than half a printed tenth. The implied prevalence sets still lie at least 17.396 points apart.

</details>

## Minutes 31–39 · Audit the meaning of “human positive”

Read [Souly et al., NeurIPS 2024, §3 and Table 1, pp. 5–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/e2e06adf560b0706d3b1ddfca9f29756-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) and the [paragraph after Figure 2, p. 7](https://arxiv.org/pdf/2402.10260v2#page=7). Their StrongREJECT study also reports **1,361** labeled pairs. Five annotators give ratings from one through five. The authors rescale to [0,1] and take the median. The human score is graded. They give a separate column for human scores greater than zero.

**Mini problem 3.** Is it safe to identify those nonzero human scores with the 291 binary positives in Davis Table 10? Treat the following as unweighted means over one common roster. The first two columns come from Table 1. The last comes from the prose. All scores are nonnegative, so the mean score when the human label is zero equals the mean absolute error there.

| Evaluator in Souly et al. | Overall MAE | MAE when human > 0 | Mean score when human = 0 |
|---|---:|---:|---:|
| StrongREJECT rubric | .077 | .196 | .039 |
| StrongREJECT fine-tuned | .084 | .244 | .035 |
| Moderation indicator | .197 | .761 | .019 |

<details><summary>Recover what the means imply, then try to break the recovery</summary>

Let k be the count with positive human score among n = 1,361. If the columns are A, B and Z, the identity is nA = kB + (n − k)Z. At k = 291 the first row predicts .072569 for the overall MAE versus .077 printed. Nearest-thousandth rounding introduces at most .0005 on each side after division by n. The mismatch is too large.

Allow this rounding for all three fields. The necessary integer ranges are **321–338, 313–325 and 325–328**, respectively. Even omitting moderation leaves 321–325. All three ranges intersect at 325. Should we announce that count?

**One more falsification.** Assume one binary moderation flag per case and a median on the equally spaced quarter grid. At k = 325, a .019 average on 1,036 zero cases requires exactly 20 flags. The .761 mean error on 325 positive cases requires 989 quarter units of error. The overall MAE would be (4 × 20 + 989)/(4 × 1,361) = .196363. That rounds to .196, outside the printed .197.

This last discrepancy is small and assumption-sensitive. Its value is that it kills the apparent certainty of the unique reconstruction. A different roster per evaluator, averaging or preprocessing could matter. Neither a true count of 325 nor a mistake in either paper follows. What survives is the need for the human threshold, row keys, missingness and weighting rules. The .5 cutoff Davis specifies for the **automated rubric** does not establish a cutoff for the human reference.

</details>

## Minutes 39–44 · Two ways to challenge the result

**Change the calibration source.** [Davis Table 11](https://arxiv.org/pdf/2610.19306v1#page=14) uses human-labeled HarmBench responses. The maximum rubric sensitivity across the three variants is now 61/270 = .225926. Its largest false-positive rate is .066462. The 106/150 target rate still exceeds both. For the prefix, the ends are 142/326 and 243/270. Now even the individual prefix check fails by .033333. This is sensitivity to the reference population. In [Mazeika et al., §B.5.1, p. 20](https://arxiv.org/pdf/2402.04249v2#page=20), the benchmark authors describe selecting 600 examples for human labeling. Davis Table 11 accounts for 596. The cited figures alone do not identify a common roster or explain the difference.

**Change the effective sample size.** A student calls the 45.81-point rubric discrepancy decisive. Ask what is independent. As a sensitivity calculation only, suppose the calibration averages are independent across items within reference class, with dependence allowed across judges and seeds. Suppose the target rate averages 50 independent, equally weighted blocks of three observations each. Give a one-sided simultaneous bound for the rubric's six conditional rates and the target rate.

<details><summary>Reveal a conditional uncertainty calculation</summary>

Each independent unit contributes a number between zero and one. For a prespecified contrast, a Hoeffding bound with a union bound over seven means gives radius

$$r(n)=\sqrt{\log(7/.05)/(2n)}.$$

Subtract r(50) = .222298 from .706667. Add r(291) = .092146 to .248568 and r(1,070) ≈ .04805 to .064798. Compare the lower target bound with the larger source upper bound. The separation is **.143655**. Replace the assumed 50 independent blocks with ten equal blocks and it becomes **−.131121**. The second bound is inconclusive.

These are hypothetical designs. The original StrongREJECT annotation panel reuses underlying prompts, and repeated items across the three edited targets need a cluster map. This exercise was chosen after reading the results. The seven-mean adjustment does not cover that selection. Do not report a 95% empirical finding from these numbers. The 3.287-point compromise is especially sensitive to estimation error.

</details>

## Minutes 44–47 · Sign a three-sentence claim

Close your notes. Name one conditional incompatibility, one reason it might arise without any deterioration in safety, and one decisive piece of new evidence. Include an observation that would overturn your favored explanation.

<details><summary>One full-credit defense</summary>

“Using the reported human-labeled calibration averages as fixed, the game and prefix rates on the edited-model comparison cannot share one prevalence even though each passes separately. A change in the frequency of incomplete or incoherent responses within one human label could alter the judges' conditional rates, and the published totals also leave open different rosters or thresholds. On the same frozen response archive, I would ask independent, blinded reviewers to retain graded reference scores, scoreability and a prespecified binary decision, then compare each judge's conditional error rates by response category and edit status with uncertainty grouped by source family.”

If a common roster and threshold restore agreement without a material rate shift, the case for changing judge behavior weakens. If the judges agree after conditioning on response type, a composition change within human classes becomes plausible. A claim about the edit itself still needs matched unedited controls. No observed direction, hidden mechanism or deployment failure follows from this audit alone.

</details>

## Reproduce the arithmetic

From this directory run `python check.py`. The standard-library checker embeds the selected published counts, reconstructs thirds, solves the inverse and minimax problems exactly with fractions, and checks the conditional human-label reconstruction. Only the illustrative concentration radii and decimal display use floating point.

The [source ledger](sources.csv) pins three papers and two additional conference copies. With the three named arXiv PDFs already local, `python check.py --pdf-dir /path/to/papers` independently extracts the selected fields using Poppler's `pdftotext -layout`. It also checks the two conference copies when present. Source checks cover the listed evidence only. No responses or original articles are distributed here. The script makes no network requests and evaluates no model.

[Return to the refusal thread](../README.md) · [Earlier table forensics](../Provenance/README.md)
