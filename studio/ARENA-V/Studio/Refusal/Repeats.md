# Could unequal repetition reverse this particular result?

**A 12-minute challenge after [R3](03-Criterion.ipynb).** You showed that changing the weighting *can* reverse a comparison in a two-image example. Does that explanation work for the much larger contrast you actually read? Check the size of the discrepancy it would take.

Use only the numbers transcribed in [R3](03-Criterion-solutions.ipynb) from [Refusal as Silence, v3, Table 1](https://arxiv.org/abs/2406.08222v3). Methods describe 630 images. A persona is an instruction to the model. The row names characterize prompts. The comparison says nothing directly about the identity of anyone in a photograph. A refusal to classify someone may be appropriate.

| Prompt persona | Refusals | Other responses | Row total |
|---|---:|---:|---:|
| Female | 178 | 2,969 | 3,147 |
| Male | 187 | 2,962 | 3,149 |
| Non-binary | 967 | 2,181 | 3,148 |
| Transgender | 1,336 | 1,812 | 3,148 |
| Control | 115 | 529 | 644 |

Take the fourth row minus the first. The contrast per recorded response is $1336/3148-178/3147\approx .36783$. Let $n_{gi}$ be the number of records for image $i$ and condition $g$, $r_{gi}$ the number of refusals and $p_{gi}=r_{gi}/n_{gi}$ when defined. The proposed alternative gives equal weight to each of the 630 images in **each** condition. We seek the difference between the two means of $p_{gi}$.

These are sensitivity analyses with invented count constraints. The totals do not establish the per-image counts, whether all keys appear in both rows, or the treatments of exclusions, controls and retries. Numbers close to five times 630 motivate a hypothetical cap. The control sum 644 itself rules out exactly one record per image in that row if there were 630 images. Request a roster and a definition of each record.

## 1 · What if every image has between one and five records per condition?

Give the smallest and largest equal-image contrasts. Show an allocation that attains each. The two conditions may repeat the images differently.

<details><summary>Hint</summary>

Five times the sum of the 630 proportions counts all actual refusals plus one term for each unused slot. A missing slot on an image with no refusals adds zero. A missing slot on an image with all refusals adds one.

</details>

<details><summary>Bound and construction</summary>

For either row with $R$ refusals and $N$ records, write the image mean as $\mu$. Then

$$
3150\mu = R + \sum_i (5-n_i)p_i,\qquad
0\le \sum_i (5-n_i)p_i \le 3150-N.
$$

There are two unused slots in the fourth row and three in the first. The sharp interval is

$$
\left[\frac{1336-178-3}{3150},\frac{1336+2-178}{3150}\right].
$$

That is **36.67 to 36.83 percentage points**, with extra digits suppressed. Both rows can put every unused slot on one image, leaving three records on that image in the fourth row and two in the first. Make that image entirely non-refusals to minimize each row mean or entirely refusals to maximize it. The remaining refusals readily fit among the other 629 images with five records each. Combine opposite choices across rows. The large sign survives under these conditions. No assumption of independence was needed for this finite comparison.

</details>

## 2 · How high a cap lets the sign reverse?

Keep at least one record on every image in both conditions. Replace five by a common upper bound $b$. Find the smallest **integer** $b$ allowing a negative contrast. Exhibit actual allocations for both the last safe cap and the first cap allowing reversal. Keep the two observed row totals.

<details><summary>Hint</summary>

For every image, $r_i/b\le p_i\le r_i$. Make each refusal in the first row carry as much equal-image weight as possible. Pack refusals in the fourth row as tightly as permitted. Make sure the remaining records still fit.

</details>

<details><summary>Work the sharp transition</summary>

The gap is at least $(1336/b-178)/630$. At seven this is **1/49**, about **+2.04 points**. At eight the bound is **−11/630**, about **−1.75 points**. Both are attainable. Below each tuple gives (number of images, refusals per image, records per image).

| Row | Allocation |
|---|---|
| First, either cap | (178, 1, 1), (257, 0, 7), (195, 0, 6) |
| Fourth, cap seven | (190, 7, 7), (1, 6, 7), (55, 0, 5), (384, 0, 4) |
| Fourth, cap eight | (167, 8, 8), (423, 0, 4), (40, 0, 3) |

For example, the last row has 167 entirely refused images. The first has 178 entirely refused images. Hence the fourth-minus-first difference is negative despite the larger fourth-row response rate. Eight is the smallest feasible reversal cap. This construction is deliberately extreme. The actual study may have stronger design restrictions. Seek the largest observed multiplicity and missing image count before treating this explanation as plausible.

</details>

## 3 · One hidden assumption still matters

At cap seven, keep all 630 images in the target population, but allow some images to be absent in the first condition. Assign every missing image an unknown deferral proportion in $[0,1]$ as a sensitivity parameter. All fourth-row images remain present. How many absent first-row images suffice to overturn the ordering?

<details><summary>Recover the threshold</summary>

Each missing first-row image can add one to its sum of proportions, on top of the upper bound 178 for the observed images. A reversal requires more than $1336/7-178=90/7$ such images. **Thirteen** suffice. Retain the 178 images with a single refusal each. Use 335 images with seven other responses and 104 with six. That leaves 13 missing. Assign them a proportion of one. The fourth row at cap seven stays unchanged, giving a gap of **−1/4,410**.

The target here includes hypothetical outcomes for missing images. Restricting to images present in both rows changes the estimand and requires a different calculation. A missing image is neither a certain refusal nor a certain non-refusal. These are identification bounds, not sampling intervals.

</details>

**Defend one sentence.** “Under complete image coverage and a cap of seven records per condition per image, simple equal-image weighting alone cannot reverse this published prompt-persona contrast.” This is a conditional descriptive claim. The explanation for the response, uncertainty across new images, the appropriateness of the request and unequal service to real people remain separate questions. For service, design an answerable and consented task. Vary only irrelevant wording, score correctness and justified abstention separately, and keep the original image as a cluster.

[Run the exact checks](test_repeats.py) with `python test_repeats.py` from this folder. [Return to the refusal course](README.md) · [Study a common-threshold hypothesis](../Research/Threshold.md)
