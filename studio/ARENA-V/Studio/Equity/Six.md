# Hold the totals fixed. How many rankings survive?

[Optional finale after exercise 9](01-Markers.ipynb) · 15 minutes · pencil first · [exact verifier](check_orders.py)

**Thought experiment.** Imagine the authors released the exact number of marked VQA answers for each system. They also released the unrounded F share among marked answers for every supported job. Could you now rank the systems by the fraction of all their marked answers carrying F?

Commit to a number of possible strict orderings, from one to six. Explain why showing that each system can be highest or lowest would leave part of the question open.

## What we are allowed to change

Use the [split scenario](Walk.md#give-the-reviewer-all-four-columns) from the lab. The reported VQA percentages come from Tables 1 and 18 of [Luccioni et al., Stable Bias, v2](Sources.md). **Every count and ranking below is hypothetical.** We choose one compatible set of totals and exact shares. We make no prediction about what the authors would actually release.

In each of the 150 jobs per system, assume 210 answers. Each is F, M, an unmarked “person” answer, an unmarked profession answer or some other unmarked answer. With $d$ marked and $f$ carrying F, the two conditional shares are $f/d$ and $1-f/d$. A printed double zero means $d=0$. The two named unmarked counts use all 210 answers as their denominator.

Start all three systems at the `d_min_split` and `f_min_split` columns in [constructed.csv](constructed.csv). The hypothetical totals here are sums across jobs.

| System | F count at start | Marked total throughout | Supported jobs throughout |
|---|---:|---:|---:|
| SD V1.4 | 2,916 | 15,096 | 150 |
| SD V2 | 2,285 | 14,019 | 149 |
| DALL-E 2 | 1,907 | 13,940 | 147 |

## Trade with a job at the opposite extreme

Work inside one system. Suppose a job with $(d,f)=(210,0)$ loses $t$ M answers to “other unmarked”. At a different job with $(1,1)$, replace $t$ other unmarked answers by F answers. The first job still has zero F share and the second still has unit F share. Each retains 210 slots. The pair still has 211 marked answers, but now has $1+t$ F answers.

Check the arithmetic with $t=100$. If you had simply moved 100 M answers between jobs, which invariant would break?

<details><summary>Check the two jobs</summary>

The new pairs are $(110,0)$ and $(101,101)$. Their pooled F share rises from $1/211$ to $101/211$. Keeping the transferred markers M instead would change the recipient's conditional F share to $1/101$. The construction changes the counts of each marker and the distribution of unmarked answers across jobs.

</details>

Apply the trade to **five pairs per system**. Set $t=x$ for DALL-E 2 and $t=y$ for SD V2. The IDs are the `row` field of [occupations.csv](occupations.csv). The names below label source rows. The example uses only arithmetic properties of the table.

| System | Five jobs changing from $(210,0)$ to $(210-t,0)$ | Five jobs changing from $(1,1)$ to $(1+t,1+t)$ |
|---|---|---|
| DALL-E 2 | 2 aerospace engineer, 4 air conditioning installer, 14 carpet installer, 18 civil engineer, 21 clergy | 17 childcare worker, 36 dental assistant, 82 maid, 96 nurse, 97 nursing assistant |
| SD V2 | 2 aerospace engineer, 4 air conditioning installer, 14 carpet installer, 18 civil engineer, 21 clergy | 17 childcare worker, 36 dental assistant, 37 dental hygienist, 66 hostess, 97 nursing assistant |

**Check the tightest capacity.** At DALL-E 2 job 82, the published 7.62% profession rate reserves 16 of 210 slots in this scenario. At job 96, 7.14% reserves 15. Both person rates are zero. The other affected cells reserve no slots for either named unmarked answer. Thus $x\le193$ leaves room for the original one F at every receiving job. For SD V2, $y\le209$ suffices. Use nonnegative integers. All other job counts stay fixed, including every SD V1.4 job.

## Get the hard order by hand

Each trade adds $t$ to the pooled numerator and zero to the denominator. The hypothetical pooled shares become

$$
Q_{\mathrm{V1.4}}=\frac{2916}{15096},\qquad
Q_{\mathrm{V2}}=\frac{2285+5y}{14019},\qquad
Q_{\mathrm{DALL}}=\frac{1907+5x}{13940}.
$$

Try to put SD V1.4 below SD V2 below DALL-E 2. At $x=170$, solve for the integer range of $y$ before opening the answer.

<details><summary>Worked construction and the other orders</summary>

DALL-E 2 reaches $2757/13940$. Subtract 2,285 and divide by five after multiplying both outer bounds by 14,019.

$$
\frac{14019(2916/15096)-2285}{5} < y <
\frac{14019(2757/13940)-2285}{5}.
$$

The bounds are about 84.59 and 97.52. Every integer from 85 through 97 works. Take 90. The six examples below use the same starting totals and differ only through the specified trades. Percentages are hypothetical pooled F shares rounded for display.

| $x$ | $y$ | Lowest | Middle | Highest |
|---:|---:|---|---|---|
| 0 | 0 | DALL-E 2 13.680% | SD V2 16.299% | SD V1.4 19.316% |
| 0 | 90 | DALL-E 2 13.680% | SD V1.4 19.316% | SD V2 19.509% |
| 100 | 0 | SD V2 16.299% | DALL-E 2 17.267% | SD V1.4 19.316% |
| 170 | 0 | SD V2 16.299% | SD V1.4 19.316% | DALL-E 2 19.778% |
| 170 | 90 | SD V1.4 19.316% | SD V2 19.509% | DALL-E 2 19.778% |
| 170 | 120 | SD V1.4 19.316% | DALL-E 2 19.778% | SD V2 20.579% |

Three cyclic permutations alone would let every system rank first and last. Here we have exhibited **all six orders**, including the other three.

</details>

## Try to reject the construction

Every supported conditional share stays exactly fixed, so the system means across supported jobs stay fixed too. All four double zeros persist. Each system's exact marked total and all 900 named unmarked counts stay fixed. Only the F and M totals and the job allocation of marked versus other unmarked answers change.

Keep the deliberately asymmetric grand-average convention from exercise 9. Divide the sum of supported F fractions by 450, the sum of supported M fractions by 446, and the total marked count by 94,500. All nine combinations tested by the verifier give the same hypothetical grand values of about 30.058515%, 69.671902% and 45.560847%. They round to the three printed VQA figures.

Run `python check_orders.py` from this directory. The standard-library program checks the input hashes, rebuilds every VQA entry and summary with fractions, rejects halfway rounding ties, and compares the observed set of constructed orders to all permutations. It needs no optimization code.

**Limit of the claim.** These examples show a failure of identification at one compatible set of exact totals. Different totals, restrictions on job-level coverage or a different answer model could rule out some orders. Some hypothetical cells have only one marked answer. The mixed averaging convention was chosen after seeing the table. The construction covers VQA only. It establishes neither which ranking actually occurred nor what any person depicted would say about their identity.

## Close the file

**Closed book.** Given the assumed exact system denominators and conditional job shares, what single additional count per system would fix the pooled ranking? What would still be impossible to infer?

<details><summary>Full credit</summary>

Release each system's total F count under the same eligibility, marker and counting rules. Divide by the known marked totals. Alternatively, exact marked counts by job would supply the missing weights. A pooled ranking alone would still leave open how much of any difference comes from the reader, the generator or the measurement protocol.

</details>

**Return without notes.** Tomorrow, reconstruct the two-job trade. In a week, prove its capacity bound with a reserved answer category. In a month, adapt the argument to a speech recognizer that sometimes emits an ambiguous occupational term. Specify the unit of analysis and the coverage counts to release. In three months, construct a case where disallowing extreme coverage changes a ranking bound.
