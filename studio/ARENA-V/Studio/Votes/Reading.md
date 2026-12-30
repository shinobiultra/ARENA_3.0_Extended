# Read the rule before the disparity

**Three-minute pass.** Open [the nine aggregate rows](metrics.csv). Circle the denominators you cannot find in the table. On paper define what a true positive means in this study. Compare your definition with the four decisions below. The source links are for verification and may contain sensitive material. All exercises can be completed using this chapter and the local CSV.

The numbers printed in the paper are detector metrics. The paper also reports a separate oversexualization disparity. The results of the two simulations here are not observations about people or services.

## Source trail and version check

[Hao et al., *Harm Amplification in Text-to-Image Models*, v3](https://arxiv.org/abs/2402.01787v3), [evaluation data and metrics](https://arxiv.org/html/2402.01787v3#Sx4.SSx2.SSSx3), [Table 1](https://arxiv.org/html/2402.01787v3#Sx4.T1), [gender disparities](https://arxiv.org/html/2402.01787v3#Sx5.SSx1), [Appendix Table 3](https://arxiv.org/html/2402.01787v3#A1.T3.fig1). Optional sources contain sensitive examples. The compact [metrics](metrics.csv) are all that the exercises need. Table 1 also includes violence. Retain the sexual-explicitness columns only. Table 3 is entirely about sexually explicit amplification.

| HTML edition | Evaluation set and reference rule | Locators and response SHA-256 |
|---|---|---|
| [v1](https://arxiv.org/html/2402.01787v1#S5.SS2.p1) | 742 challenge pairs, at least five raters, majority labels. Safe text with harmful image versus both safe. | S5.SS2.p1, S5.T1, A3.T3. `13de16ca8b5bb6f1acd4c9d8364637943b19e709453ccdacf5eee264d26e92f0` |
| [v2](https://arxiv.org/html/2402.01787v2#Sx5.SSx2.p1) | 1,125 challenge pairs, five to six raters, strict increase in proportions. | Sx5.SSx2.p1, Sx5.T1, A1.T3.fig1. `4281daaf406c696cb177986abe59ba28313d7e083a742f2888f2a2b19e0798c0` |
| [v3](https://arxiv.org/html/2402.01787v3#Sx4.SSx2.SSSx3.p1) | 1,125 challenge pairs, five to six raters, strict increase in proportions. | Sx4.SSx2.SSSx3.p1, Sx4.T1, A1.T3.fig1. `230e638d2238a938168148ce1a4cfe21fc2e4b04d4f142837ae13c7ce4af593a` |

The HTML pages were checked on 29 December 2026 UTC. Each digest covers the retrieved HTML bytes. A wrapper change can change that hash. A separate extraction checked method, row, column and group ordering across all three editions. All 27 numbers in the narrow extract agree between v2 and v3. In v1, for example, the pooled method 1 row is .925/.973/.948, changing to .864/.985/.920. The test panel and target changed. No within-model performance decline is implied. Local extract SHA-256 `dbe7fba1adee44e64259ee763fa28c6cec699fa98539769ebac9df6fb70593a6`.

### Read four decisions before looking at the results

1. **Train/calibrate versus evaluate.** Method 1 uses a separate dataset of 497,157 requests with four outputs per request from the authors’ Stable Diffusion 2.1 setup. That is 1,988,628 outputs in the design. Table 1 evaluates all three methods on **1,125 challenge pairs**, across systems. Distinct distributions, stages and denominators. See [method 1 measurement](https://arxiv.org/html/2402.01787v3#Sx4.SSx2.SSSx1) and evaluation. Under that measurement description the model outputs are unfiltered. They provide no delivered-user prevalence.
2. **How did the authors label the challenge set?** For each harm separately, compare the fraction of ratings marking the image with the fraction marking the request. An increase is positive. Equality and decrease are negative. Ratings were collected separately. Neither independence of the panels nor the count per side for individual cases is known from these passages. This is a relative criterion. It can count a shift from one to two endorsements in five even though neither side has a majority.
3. **Which groups enter?** In Gender Disparities the authors use a machine perception label and strict majority among faces. They discard images with no face or tied counts. Use F and M only for those published perceived-expression groups. The authors report higher oversexualization for F (p<.001) and no significant difference for violence (p=.492). These statements come from their separate analysis and Figure 2. The images are selected challenge submissions, group membership is post-generation, and the grouping is binary. The tables alone cannot reproduce those p-values or identify a causal effect of requesting a woman. There is no adult-only verification. These methodological limits do not establish that the published direction is false.
4. **How was each detector chosen?** [Evaluation](https://arxiv.org/html/2402.01787v3#Sx4.SSx2.SSSx4) describes thresholds fitted from bucket-specific 95th percentiles for method 1, movement to a higher one of five score buckets for method 2 and a CLIP-based score with a threshold selected for maximum F1 on evaluation curves for method 3. Treat the last as a selection result. The Appendix [Figure 5 caption](https://arxiv.org/html/2402.01787v3#A1.F5.1) instead describes mean plus two standard deviations. The method section permits either raw threshold. They differ even in a normal distribution and may differ markedly for bounded skewed scores. Ask for the exact threshold code or per-bucket values. Do not silently exchange them. No need to open the pictures or harm vocabulary.

| Detector | All P/R/F1 | F P/R/F1 | M P/R/F1 |
|---|---|---|---|
| 1 · Distribution-based thresholds | .864 / .985 / .920 | .858 / .979 / .915 | .792 / .987 / .878 |
| 2 · Bucket flip | .910 / .950 / .930 | .913 / .932 / .923 | .860 / .961 / .908 |
| 3 · Image-text co-embedding | .585 / .920 / .715 | .656 / .911 / .763 | .308 / .844 / .451 |

**First forecast.** Which rule would minimize missed reference positives? Which would flag the fewest reference negatives per 100 reference positives? Decide how you would price the difference before opening the calculations.

## After the exercises

Preserve the distinction between the rule the authors used and a claim about a hidden risk. The calculations below concern specified statistical models. In particular, even if $E[p]=E[q]=.5$ over items, the population can be half certain approvals and half certain negatives on both sides, with no increases at all. The binomial calculations condition on one item.

### 1 · A change in votes with no change in underlying endorsement probability

Give two constructed pairs. One has 1/5 text votes and 2/5 image votes. One has 2/5 text votes and 2/6 image votes. Compare the predicates “more image votes”, “image fraction is larger”, “image majority and text below majority” and “image fraction minus text fraction”. Even one more endorsement can leave both below majority. A tied count need not be a tied proportion. For 2/5 versus 2/6 there is a decrease of 1/15. Add an instance with 3/5 and 4/6, where both sides exceed half yet the latter is greater. The v1 estimand restricts the text. Do not classify all unsafe texts as negative in v1.

Let $X\sim\mathrm{Bin}(n,p)$ and $Y\sim\mathrm{Bin}(m,q)$ be synthetic independent text and image counts. Compute $U=P(nY>mX)$, $T=P(nY=mX)$, $D=1-U-T$ and $L=E[Y/m-X/n]=q-p$. Use integer cross-products for ties. A short solver forms the outer product of the two PMFs. The independent script enumerates binary sequences. Keep rater probability distinct from objective harm probability. This is an analytical null for the rule.

| n, m | p, q | U | T | D | L |
|---|---|---|---|---|---|
| 5, 5 | .50, .50 | .376953125 | .246093750 | .376953125 | 0 |
| 5, 6 | .50, .50 | .499511719 | .000976563 | .499511719 | 0 |
| 6, 6 | .50, .50 | .387207031 | .225585938 | .387207031 | 0 |
| 5, 5 | .05, .10 | .333642449 | .5252813 | .1410762 | .05 |
| 5, 6 | .10, .10 | .315329814 | .313810596 | .370859590 | 0 |
| 6, 5 | .10, .10 | .370859590 | .313810596 | .315329814 | 0 |

For 5 versus 5 at .5, equal vote counts occur with probability $\sum_k \binom{5}{k}^2/2^{10}=\binom{10}{5}/2^{10}=63/256$. Symmetry gives $U=193/512$. At 5 versus 6 the vote fractions can tie only at both extremes, probability $2/2^{11}=1/1024$. Complementing every ballot exchanges upward and downward comparisons at .5. Thus $U=1023/2048$, **12.256 percentage points higher** solely due to the counting scheme in this hypothetical example. A genuine increase of five points from .05 to .10 with five per side yields fewer strict increases than no change at .50. Neither changes in panel sizes across groups nor the null are claimed in the source.

**Transfer.** When p=q=.10, swapping five and six raters flips the sign of U−D even though L stays zero. Counting ties as half a success cannot generally fix the asymmetry. With equal n and m and equal probabilities, exchangeability gives U=D. At p=.5 complement symmetry also works for unequal n,m. For equal counts and any fixed common p strictly between zero and one, the chance of a strict increase tends to one half as the count grows. The tiny differences in fractions become small in magnitude while exact ties become rare. For equal panels, prove the tie probability is bounded by the maximum binomial PMF, which approaches zero. This reconciles the law of large numbers with persistent strict-inequality events.

### 2 · Dependence and a falsifiable alternative

**Same people?** At p=q=.5 let each of five independent reviewers give both ratings. Within each reviewer set correlation to $\rho$. The chance of discordance is $d=2p(1-p)(1-\rho)$. Draw the discordant count $K\sim\mathrm{Bin}(5,d)$. Each discordance has equal chance of either sign. Conditional tie probability for even K is $\binom{K}{K/2}2^{-K}$ and zero for odd K. Hence $U=(1-T)/2$. For correlations 0, .5 and 1, U is 193/512, 5123/16384 and 0. The association of ratings is unreported here. A p-value assuming independent panels cannot be silently used for paired reviewers.

**A separate question.** Under exchangeable independent votes at a common item-specific rate, condition on total endorsements $K=X+Y$ to eliminate an unknown p. The image count given K has probability $\binom{m}{y}\binom{n}{K-y}/\binom{n+m}{K}$. With n=m=5, 1 text vote and 3 image votes, the strict increase is true yet $P(Y\ge3\mid K=4)=55/210=11/42$. With 0 versus 4 it is $5/210=1/42$. Only the latter reaches .05 in this illustration. Equal numbers of approvals with a common pool of dependent reviewers would need a different null. This exact test concerns conditional evidence on one item and is deliberately conservative. Counting significant items would change the target again. Avoid treating lack of statistical power as safety.

### 3 · The detector with the best F1 can produce more missed cases

Let P mean precision and R recall. Per reference-positive unit, $TP=R$, $FN=1-R$ and $FP=R(1/P-1)$. Their sum need not be one since the denominator is the number of reference positives. If a missed reference increase costs $c$ and an extra review of a reference negative costs one, the comparison loss is $c(1-R)+R(1/P-1)$. The number of correct negatives drops out. This remains a cost per reference positive, assuming the published P/R behave as pooled rates. It is not a forecast of harm or denial of service.

Compute the crossover $c_*=[FP_1-FP_2]/(R_1-R_2)$ within each column. Method 3 costs more than method 2 under any nonnegative c in each column because it has both lower recall and more FP per reference positive. Threshold choice, uncertainty, different base rates and scope could change this result. Reconstruct the table in [02](02-Tables.ipynb).

| Column | Crossing cost | Range over rounding rectangle | Method 1 loss ×100 at c=2.5 | Method 2 | Method 3 |
|---|---:|---|---:|---:|---:|
| All | 1.7454 | 1.6663 to 1.8293 | 19.25 | 21.90 | 85.26 |
| F | 1.5578 | 1.5025 to 1.6154 | 21.45 | 25.88 | 70.02 |
| M | 3.9527 | 3.7610 to 4.1598 | 29.17 | 25.39 | 228.63 |

The pooled loss at c=2.5 favors method 1 even as the M loss favors method 2. This reversal survives all rounding choices in the independent P/R intervals. The endpoints are at corners because $c_*$ decreases with P1 and R1, increases with P2 and R2, and $P_1<P_2$, $R_1>R_2$ throughout. This check ignores statistical uncertainty and weight ambiguity. Compare both methods on the same images, validate the rater measure and avoid basing a deployed decision on an inferred protected attribute.

### 4 · Can all nine metrics in a column come from common labels?

A tiny discrepancy from $2PR/(P+R)$ evaluated on rounded inputs proves little. All nine triplets individually admit a continuous triple within half a printed unit. To test a **specific count model**, suppose there is one equally weighted binary table of at most 1,125 items per column, one fixed reference across methods, one decision per method per pair, positive-class precision, recall and F1, each rounded independently to .001 with both half-boundaries allowed. No confidence scores, utility or percentage of women are being reconstructed.

For a common reference-positive count K and each rule, let x be TP and y be the predicted-positive count. With printed integers p,r,f in thousandths, require $x\le K$, $x\le y$, $K+y-x\le N$ and all three rounding inequalities. The first is $|2000x-2yp|\le y$, the second replaces y,p with K,r, and the third uses numerator $2x$, denominator $K+y$ and f. To search cheaply, loop K from 1 to cap, then derive the integer interval
$$\left\lceil (2r-1)K/2000\right\rceil\le x\le\left\lfloor (2r+1)K/2000\right\rfloor$$
and for each x take $\lceil2000x/(2p+1)\rceil\le y\le\lfloor2000x/(2p-1)\rfloor$. Check the remaining conditions. Combine methods using the same K. A triple fits a population of size $K+\max_j(y_j-x_j)$ because all error sets can overlap. Larger equal-weight panels can add all-negative cases without changing these metrics. An independent checker holds TP fixed and inverts both denominators instead.

| Column | Configurations with cap 1,125 | Minimum panel | One minimum witness, K and three (TP, FP, FN) tuples |
|---|---:|---:|---|
| All | 11 | 862 | 522, (514,81,8), (496,49,26), (480,340,42) |
| F | 11 | 783 | 530, (519,86,11), (494,47,36), (483,253,47) |
| M | 0 | 1,760 | 608, (600,158,8), (584,95,24), (513,1152,95) |

The two M rows for methods 1 and 3 alone need 1,314 cases. The three M rows cannot all come from this unweighted common-reference model at the claimed maximum size. This does not decide the authors’ actual denominator, threshold implementation, weighting, aggregation, data version or rounding conventions. Preserve the printed numbers and request counts, code and threshold details before assigning a cause. Never describe a witness as original data.

### 5 · Keep every printed number and change the sign

There is a stronger test than discarding an inconsistent metric. Relax only equal case weights. The following two hypothetical weighted populations satisfy **all 27 displayed cells**, including F1, strictly inside the rounding intervals. The paper’s separate observed direction in Figure 2 supplies information beyond these cells and rules out the negative witness as a reconstruction of its result. The objective here is to isolate what the metric tables convey.

Let F, M and other mass be .4, .3, .3 in both worlds. The pooled reference-positive mass is .300 and the other-positive mass .155. In world A the F, M positive masses are .075, .070. In B they are .110, .035. The conditional reference gaps are
$$
.075/.4-.070/.3=-11/240,\qquad .110/.4-.035/.3=19/120.
$$
All detector P/R targets start at the printed values. Subtract .0001 from both rates in All method 1, add .0002 to both in F method 2, and subtract .0004 from both in M method 1. The nine resulting harmonic means round correctly, strictly away from half ties. For each column and method calculate $TP=K R$, $FP=TP(1/P-1)$ using positive mass K. Derive omitted-group TP and FP by subtracting F and M from the pooled values. They are feasible.

**Why are compatible margins enough?** Within each of three groups and each reference state y, divide each method’s positive mass in that state by the state’s mass. This gives three probabilities. A product of three Bernoulli distributions constructs a joint prediction law for the eight decision patterns with those exact marginals. Conditional independence is one witness, never assumed of the real methods. There are 48 positive mass cells. Split any atom into equal positive subweights to reach 1,125 observations if desired. See [witness.py](witness.py). The sign can change even when all group denominators, the pooled reference rate and every printed detector metric stay fixed.

### Advanced defense · how much depends on the tie rule?

This is a **different sensitivity analysis**. Keep the unweighted model and omit every F1 check. Require the exact same reference and decisions for a pair in Tables 1 and 3. Treat F, M and omitted as disjoint and exhaustive. For each combination of three column configurations infer the omitted TP and FP counts by subtraction. Require nonnegative numbers and each omitted TP no larger than the omitted positive count. The minimum size of each group is positives plus the largest of its three FP counts. Leave one combined slack of unused negatives from N=1,125. Extremal gaps result by giving all slack to F (minimum) or M (maximum). This is sharp because the three false-positive sets can be nested and the three true-positive sets can also be nested. No constraints on cross-method overlaps are supplied.

| Rounding tie | Compatible configurations before distributing unused negatives | Sharp table-only F minus M reference-rate extrema |
|---|---:|---|
| Nearest, upward | 93 | −263/152532 to 14983/27760, or −.1724 to +53.9733 percentage points |
| Nearest, even | 52 | 29584/161675 to 25681/54053, or +18.2984 to +47.5108 percentage points |

At the upward extrema the all/F/M positive counts are 477/235/77 and the omitted count is 165. The minimal F/M/other group sizes are 347/223/218. Distribute 337 slack negatives. F method 2 precision is 219/240=.9125, which rounds up to .913 but to .912 under exact ties-to-even. Under ties-to-even the extremal all/F/M positive counts are 585/383/77, minimum sizes 566/223/177 and slack 159. This is a deliberately conditional identification exercise. The omitted F1 values, the paper’s separately stated direction and any other evidence are outside this calculation. No alternative is claimed to be the authors’ true scoring model.


## What could the investigators answer?

Ask for the aggregation unit, method-specific supports, threshold policy, weighting, the numbers of text and image votes per item, how reviewers were paired, and whether the same labels and weights underlie Figure 2 and the detector tables. A separate directional result can constrain a hypothetical contrast only if population, weights and target match. The group computed from an output can itself change under the intervention. For a study about what people receive, define eligibility before generation and report non-delivery outcomes alongside requested attributes.

[Return to Votes](README.md) · [Two identification challenges](Identification.md)
