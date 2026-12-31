# How many checks would certify this lead?

**A miniature research problem · 25 minutes.** Here the two numbers you usually ask a judge for require different designs. First, is a particular lead positive? Separately, how large is it? Choose one target before sampling.

## A finite archive and a strict rule

An automated judge compares your visual intervention against a sham on 400 unique families. It awards +1 on 60, 0 on 300 and −1 on 40. The reported gain is $20/400=.05$. Imagine a fixed expert rubric can determine one reference result in the same alphabet per family. An audit reveals a sampled family's true result without error. This example is synthetic.

**Your contract.** Under any fixed reference table with true total at most zero, the probability of certifying a positive lead must be at most 5%. Randomness comes only from the audit. On every path where the reference agrees everywhere sampled, you must certify. We will certify if no sampled proxy result overstates its reference. Otherwise withhold judgment. There is no second try. The budget is a hard cap. No additional information about reference results is available beyond opening rows.

> Why can you skip all 40 losses? Does it follow that you should audit only the 60 wins? Can it help to toss a coin before deciding how many wins to check?

<details><summary>Derive the exact sign test</summary>

**Step 1 · Make the best case against yourself.** A proxy loss cannot exaggerate the lead. A tie can inflate it by one. A win can inflate it by two. With $k$ overstated wins and $t$ overstated ties, any nonpositive true total requires $2k+t\ge20$. Each boundary combination $k=0,\dots,10$ and $t=20-2k$ is possible. Make every error maximally adverse. Extra errors can only make it harder to escape detection under this rule.

**Step 2 · Count the ways to miss.** The chance that a simple random sample of $b$ distinct rows from $N$ misses all $m$ bad ones is

$$
H(N,m,b)=\frac{\binom{N-m}{b}}{\binom{N}{b}}.
$$

Uniformly across all 400, at least ten errors are needed. $H(400,10,102)=.050643$ fails. $H(400,10,103)=.048944$ passes. Sampling only wins would miss a world with 20 bad ties with probability one.

Choose $w$ distinct wins and $n-w$ distinct ties uniformly and independently within their groups. The exact risk under boundary case $k$ is

$$
r(n,w,k)=H(60,k,w)H(300,20-2k,n-w).
$$

For each candidate split maximize this over the eleven cases. Only then minimize over splits. The order of these operations matters.

| Design | Hardest chance of missing all overstatements |
|---|---:|
| Best fixed split at 56, 15 wins and 41 ties | .0505433 |
| Best fixed split at 57, 16 wins and 41 ties | .0478528 |
| Random split below, always 56 checks | **.0499327** |

**Step 3 · Why randomization earns a row.** Draw a uniform integer from 1 to 8. For 1–5 check 13 wins and 43 ties. For 6–8 check 19 wins and 37 ties. Draw actual identities afresh without replacement. For each fixed adverse table the miss probability is $(5r(56,13,k)+3r(56,19,k))/8$ on the boundary. Its maximum occurs at $k=4$, or four bad wins and twelve bad ties. Different splits have different worst cases. The reference table is fixed **before** the random draw. Averaging the two separately maximized risks would throw this away.

**Step 4 · Why 55 is impossible under the stated contract.** Imagine two equally probable worlds. One has 20 overstated ties. The other has five overstated wins and ten overstated ties. Choose their locations uniformly within strata. Each world erases the entire lead. Fix all the auditor's random bits. Trace the path on which every sampled reference agrees. If the policy stops early, repeats a row or spends checks on losses, give it extra distinct checks of wins or ties up to 55. This can only decrease the chance of missing. For some count $w$ along this enlarged path, the average miss probability over the two worlds is

$$
\frac12[r(55,w,0)+r(55,w,5)]\ge .05191555
$$

by enumerating $w=0,\dots,55$ (minimum at 15). Every world that evades this enlarged path forces certification on the original agreement path. Averaging back over the auditor's random bits preserves the bound. Some fixed table therefore violates 5%. This includes adaptive procedures that always certify on full agreement. Remove that requirement and a rule that never certifies would win trivially.

**A guarantee can have zero power.** Suppose all 60 proxy wins are true ties, and 30 proxy losses are true wins. Leave the other results unchanged. The true total is still +20, exactly the proxy total, yet every split inspects at least 13 overstated wins. Certification is impossible. The contract limits false approvals. It promises no probability of approving a real benefit.

**How precise must the coin be?** The two conditional worst risks are .068680 and .065479. For probability $p$ of choosing 13 wins, each adverse world imposes a linear inequality in $p$. Their intersection is approximately [.620788, .628508]. The exact 5/8 coin matters.

**Do not improvise.** Allowing one overstatement without redesign raises worst-case risk to **.22846** for that 56-check policy. With one overstatement allowed, the smallest passing fixed split under independent simple random sampling by stratum uses 88 checks, 24 wins and 64 ties, worst risk .047905. The 5% guarantee for the original 56 checks averages over both random draws. It is not conditional on which split came up. If the risk must hold for every realized split, take the fixed 57. Register the policy and row universe first. The proof assumes enforceable labels, a complete sampling frame and no dropped difficult cases. No claim follows about new families, the size of the gain or unreliable annotators.

</details>

## A different objective · estimate the gain

[Zhu, Waterloo STAT 845, Lecture 21, slides 1–5](https://www.math.uwaterloo.ca/~m3zhu/teaching/stat845/f23yy4lec21slides.pdf#page=3) gives the finite-population sampling calculation. Let $X$ be the proxy and $Y$ the reference. On a **fresh** simple random sample $S$ of size $n$ from all $N$, estimate

$$
\widehat\mu=b\bar X_{\mathrm{all}}+\overline{(Y-bX)}_S.
$$

Each row enters with probability $n/N$. Thus the second term estimates exactly what the first term misses, for any *fixed* $b$. With $S_Z^2$ the population variance of $Z$ using denominator $N-1$, sampling without replacement gives variance $(1-n/N)S^2_{Y-bX}/n$. Expand the square and minimize. The best population coefficient is $S_{XY}/S_X^2$ when the proxy varies. At zero covariance, ignore it. At perfect affine calibration, only a constant residual remains. At a census the variance vanishes for every $b$. A coefficient estimated from the same few audited rows does not inherit the fixed-coefficient proof. Use a separate pilot or justify your estimation design.

> A proxy agrees with the reference on 19 of 20 families. Should you set $b=1$? Can you use the sign audit sample to estimate this mean without a model?

<details><summary>What the 95% agreement hides</summary>

Nineteen ties agree. The only true win is scored a loss. Then $X=-Y$. With five random audits, $b=1$ gives variance .030 versus .0075 if you ignore the proxy. The mistaken row stays hidden in 75% of draws. The corrected estimate then remains −.05 despite a positive true mean. Over all 15,504 samples the estimate is unbiased. The oracle $b=-1$ eliminates variance here.

The sign design never inspects proxy losses. They can contain positive corrections of unknown size. No design-unbiased estimator of the unrestricted mean exists from that sample alone. For estimation, sample every nonempty stratum with positive probability, estimate its own mean residual, and weight by its share of the whole. Missing reference labels or adjudicator disagreement are separate problems.

</details>

## Where the ideas came from

- [Lindeman & Stark, A Gentle Introduction to Risk-Limiting Audits, p. 4](https://www.nist.gov/system/files/documents/2025/03/31/A_Gentle_Introduction_to_Risk-Limiting_Audits.pdf#page=4) motivates counting how much an individual record can exaggerate a lead. The 400-family design and lower bound above are independent exercises.
- [Stratified Prediction-Powered Inference, NeurIPS 2024, Fig. 2 and §6](https://papers.neurips.cc/paper_files/paper/2024/file/c9fcd02e6445c7dfbad6986abee53d0d-Paper-Conference.pdf#page=10) reports roughly comparable interval widths on Seahorse with 300 versus 600 human ratings. The paper describes asymptotic coverage and fixed strata. This neither predicts a twofold saving here nor supplies an exact finite-panel guarantee.
- [Demystifying Prediction-Powered Inference, §§2–4](https://hdsr.mitpress.mit.edu/pub/dwrc1xcp/release/2) is a practical companion for stating targets, assumptions and sources of uncertainty. In the fixed-panel construction every proxy, even on audited rows, enters the known total.

**Blind transfer.** A sealed archive of 100 translation pairs has five adverse errors at unknown locations. A reviewer checks 20 pairs uniformly without replacement, finds none and declares the five-error scenario implausible at 5%. Decide. Then name a sampling redesign if errors can occur only in an identifiable fragile stratum of ten pairs.

<details><summary>Scoring and what to change</summary>

The miss probability is $\binom{80}{5}/\binom{100}{5}=.31931$. The proposed rejection fails. If the stratum restriction is guaranteed independently, four random checks of the ten suffice for this five-error alternative. The chance of missing all five is 1/42 at four versus 1/12 at three. If it is a hunch, retain random coverage elsewhere. Score two points each for the adverse boundary, miss probability, randomization order, lower-bound argument and change of estimand. If below eight, reconstruct the two worlds with ten counters before rerunning the script.

</details>

[Exact checks including all 18,361 count pairs](../Checks/judgebudget.py) · [Independent sequential check](../Checks/ref56.py) · [Frozen vs sampled populations](Crossed.md) · [Course judge cases](../Notes/13-Judge.md)
