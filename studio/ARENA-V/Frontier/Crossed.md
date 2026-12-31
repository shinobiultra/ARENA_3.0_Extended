# Which 4,096 comparisons would you buy?

**Methods lab · 18 minutes.** The [tile study](../Notes/18-Submission.md) tests a frozen intervention with a fixed prompt panel. Here we change the claim. Will a procedure for finding the intervention work on new scenes, new instructions and new fits? Keep the base model fixed. No new experiment was run.

## 1 · A published tie

[Schmalfuss et al., PARC, CVPR 2025, §3 and Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Schmalfuss_PARC_A_Quantitative_Framework_Uncovering_the_Symmetries_within_Vision_Language_CVPR_2025_paper.pdf#page=6) report **.63** average calibrated consistency with the original prompt for both verbose wording (LR-V) and lighting changes (VR-L), averaged over 22 models and across datasets. [Supplement §A2.2, LR-V](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Schmalfuss_PARC_A_Quantitative_CVPR_2025_supplemental.pdf) gives the wording protocol. These are scores, not fractions correct.

| Dataset | Verbose | Lighting |
|---|---:|---:|
| MIT-States | .72 | .56 |
| NYU-Depth V2 | .49 | .62 |

**Predict.** Can reasonable changes to the target population reverse the order even allowing ordinary rounding? Would the reversal refute the authors?

<details><summary>Compute two transport targets</summary>

Give MIT-States weight $w$ and NYU the rest. The difference is $.29w-.13$. At 80% MIT the difference is +.102, at 20% MIT it is −.072. Rounding each input to .01 can move either contrast by at most .01. The direction survives. This is a new weighted comparison of two published strata, compatible with the original seven-dataset summary. It says nothing about statistical precision. The 22 models come from seven families. They are a named panel. No distribution over future architectures follows from the count.

</details>

## 2 · Pair first, then count what was sampled

Freeze two procedures. One routes mass to a selected group, the other routes equal mass from identical donors to matched sham sites. Pair on scene family $i$, instruction family $j$ and independent direction or site fit $k$. Within that cell, average the same answer-code reversals for both policies. Let $D_{ijk}$ be their difference in correct-minus-foil logit margin, in hundredths of a logit, with a locked rule for infeasible pairs. Preserve failed cases. Here each fit uses fresh development data and a new fit seed. Seeds on a shared dataset answer a narrower question.

**Predict.** Under the planning model below, is a full grid of 1,024 scenes × 2 instructions × 2 fits precise enough for a standard error below two units? What full grid minimizes the error at the same cell budget?

<details><summary>Derive the cost of reusing an instruction</summary>

Use a synthetic model $D_{ijk}=\mu+A_i+B_j+C_k+E_{ijk}$. All random terms are independent, centered and have standard deviations 8, 4, 2 and 8 respectively. These are effects on the **paired contrast**. The baseline difficulty common to both policies has already canceled.

Every instruction occurs $sr$ times among $spr$ cells for $s$ scenes, $p$ prompts and $r$ fits. Its coefficient in the mean is $1/p$. Summing the $p$ independent variances gives $16/p$. Repeat for each factor.

$$\operatorname{Var}(\bar D)=64/s+16/p+4/r+64/(spr).$$

This is a balanced special case of [Owen & Eckles, 2012, §2.2, Theorem 1, Eq. 5](https://arxiv.org/pdf/1106.2125#page=6). If a scene–instruction interaction has independent variance $v$, add $v/(sp)$. With two prompts and two fits even infinitely many scenes leave a standard error of $\sqrt{10}$. [Westfall, Kenny & Judd, 2014, abstract](https://pubmed.ncbi.nlm.nih.gov/25111580/) explain the analogous power ceiling for sampled stimuli.

| Full grid | Standard error |
|---|---:|
| 1,024 × 2 × 2 | 3.175 |
| 64 × 16 × 4 | 1.737 |
| Pretend all 4,096 cells are independent | .190 |

For intuition, if these components were known and Gaussian and each design yielded a +4 mean, the lower ends of ordinary two-sided 95% intervals would be −2.22, +.60 and the spurious +3.63 respectively. Estimated variances with only a few fits do not justify these intervals.

The first three variance terms have product one at this budget. Their sum is at least three by the arithmetic–geometric mean inequality. The second grid attains equality. This optimum assumes equal cell costs, free setup and the stated variance model. Price the extra fits separately if expensive. If the prompt set is fixed by contract, condition on it and change the claim.

</details>

## 3 · Blind transfer to a sparse archive

An archive holds 128 layouts, 32 prompts and eight fits. Budget permits scoring one fit for each layout–prompt pair. Number everything from zero. Choose $k=(i+j)\bmod 8$. All pairs of factors are balanced. Estimate the standard error under the model, then construct a table whose full mean is zero but whose sampled mean is +8. Repair the design **without adding any cells**.

<details><summary>Answer and a design worth using</summary>

Each level of each factor receives equal weight. Replace the residual denominator by the actual 4,096 cells. The variance becomes $.5+.5+.5+.015625$, giving **1.231** standard error. That gain depends on the assumptions.

Put +8 wherever the rule selects a fit and $-8/7$ elsewhere. Every two-factor slice averaged over the remaining factor is zero. Even perfect pair balance misses this three-way structure. The proposed sample sees +8 everywhere and has zero empirical spread.

**What if the target is just the existing archive mean?** Main effects cancel exactly by balance. Under the working residual model, the covariance of subset and full residual means equals the variance of the full residual mean. The mean squared error is therefore $64(1/4096-1/32768)=7/512$, root **.117** versus **1.231** for estimating the population mean. These are averages under a model. Neither bounds error on every realized archive.

Partition the grid into 64 blocks of eight layouts by eight prompts, using consecutive groups of eight on both axes. In each block independently draw a uniform shift $U$ from zero through seven and take $k=(i+j+U)\bmod 8$. All pair counts remain balanced. Each triple now has inclusion probability 1/8, so the sample mean is unbiased over assignments for **any fixed complete archive**.

In the constructed table each block mean equals +8 with probability 1/8 and $-8/7$ otherwise. One global shift would have standard deviation $8/\sqrt{7}$. Independent shifts reduce it to $1/\sqrt{7}$, about .378. Conditional on the fixed archive with no interference among cells, sample variance of block means divided by 64 estimates the assignment variance conservatively in expectation. Its upward bias is the variance of the 64 true block means (denominator 63) divided by 64. That guarantee alone gives no exact interval.

</details>

**Decision.** For the archive, record all assignments before inspecting outcomes. For a population claim, retain raw paired records, fit crossed effects including plausible pair interactions, check leave-one-family and leave-one-fit sensitivity, and test on untouched families and independently fitted policies. With few fits, report each one and restrict the claim if variance estimation is unstable. Do not reuse assignment uncertainty as population uncertainty. A positive overall mean can hide losses on a new wording family. Predeclare a transfer panel and practical minimum. In a separate validation, sample independent blocks with new layouts, prompts and fits for each block. Compute one paired mean per equal-sized block. For many independent, identically sampled blocks use a studentized interval on these means and check its coverage under plausible skew before relying on it. A calibrated upper bound below that minimum rules out the proposed benefit on that target. An interval spanning the minimum leaves it open.

**Score out of eight.** Two each for transport arithmetic, full-grid optimum, invisible interaction and randomized repair with its correct target. If you miss either of the last two, write out a $2\times2\times2$ parity table and explain why one randomized diagonal can be unbiased and still be useless for precision. [Reproduce the calculations](../Checks/crossed.py)
