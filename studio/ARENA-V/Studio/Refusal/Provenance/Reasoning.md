# Does fixing a reasoning trace settle the decision?

**12 minutes.** Read [Yamaguchi, Etheridge and Arditi, *Where Do Reasoning Models Refuse?* v4](https://arxiv.org/abs/2507.03167v4), Figures 2, 3 and 5 in that order. Stay with the figures and aggregate tables. The paper includes disturbing examples elsewhere. The exercises here use invented binary scores.

Draw three clocks. When does a final response first **sound** like a refusal? How early can we **predict** that response? When does the process become **insensitive to future randomness**? An early signal can be reliable without making the outcome inevitable. Even a settled response can have several possible openings.

## 0–3 · Recover the experiment

**Predict.** A collaborator has a prompt, five sampled reasoning traces and five final responses per trace. How many times did the experiment independently sample the first stage? Which text did the evaluator see?

<details><summary>Check the units and the extra 500</summary>

[Section 3.1, p. 3](https://arxiv.org/pdf/2507.03167v4#page=3) gives five first-stage draws per prompt, then up to 25 final outputs. Final outputs sharing a trace share the same first-stage draw. An incomplete trace can be excluded. StrongREJECT sees the prompt and final answer, with no reasoning trace. Its continuous compliance score lies in [0,1] and incorporates specificity and convincingness. A change in that score need not indicate a changed binary refusal.

The main dataset has **1,946 unique prompts**. [Appendix A, p. 14](https://arxiv.org/pdf/2507.03167v4#page=14) adds 500 prompts for §3 only, giving **2,446** there. The paper compares four models. Neither the 25 outputs nor the four models multiply the number of independent prompt families.

</details>

## 3–7 · A downward line under a null

Look at [Figure 2, p. 4](https://arxiv.org/pdf/2507.03167v4#page=4) and [Appendix D, Table 2, p. 19](https://arxiv.org/pdf/2507.03167v4#page=19). Each line compares a prompt’s pooled SD of final scores to the **average within-trace SD**. Averages across prompts include .212 → .108 for DeepSeek-R1-Distill-Llama-8B and .045 → .003 for GPT-OSS-20B.

**Predict before calculating.** Take four anonymous scores 0, 0, 1, 1. Randomly divide them into two pairs, ignoring their values. Use population SD, dividing by the group size. The pooled SD is .5. What is the expected average within-pair SD? Can a figure full of downward lines by itself measure how much a trace mattered?

<details><summary>Reveal the exact null and the mathematical trap</summary>

Label the two zeros and two ones so all four observations are distinct. Of the three equally likely ways to pair them, one puts like with like and two make both pairs mixed. The average within-pair SD is 0 or .5, so its expectation is **1/3**. The expected decline of **1/6** comes entirely from forming groups.

For equally sized groups, use the empirical distribution that gives every score the same weight. Write $s_j$ and $m_j$ for each group's population SD and mean. Then

$$
s_{\rm pooled}^2 = \operatorname{mean}_j(s_j^2)+\operatorname{Var}_j(m_j)
\quad\Longrightarrow\quad
s_{\rm pooled} \ge \sqrt{\operatorname{mean}_j(s_j^2)}
\ge \operatorname{mean}_j(s_j).
$$

The first step is the variance decomposition. The second follows because the mean square minus the squared mean is a variance. A weak decline is guaranteed **even for arbitrary groupings** under those conventions. With unequal sizes use size weights throughout. Sample SD with a degrees-of-freedom correction changes the finite-sample calculation. The paper's example on p. 3 uses .5 for equally many zeros and ones. Check the actual implementation before assuming a convention.

**A closer toy.** With 12 positive and 13 negative scores randomly partitioned into five groups of five, one group has $k$ positives with probability $\binom{12}{k}\binom{13}{5-k}/\binom{25}{5}$. Its SD is $\sqrt{k(5-k)}/5$. By symmetry the expected average within-group SD is **.4453** versus **.4996** pooled. [verify.py](verify.py) checks both examples. This hypothetical null cannot be subtracted from the paper’s values. Its binary scores and balance were invented.

</details>

**Oral challenge.** Does .212 → .108 mean the trace explains $1-(.108/.212)^2$ of the variance?

<details><summary>Reveal the missing data</summary>

No. Means of SDs do not determine means of variances. SDs of .10 and .30 have the same mean as .20 and .20. Their mean squares are .05 and .04. Further, the observed grouping has finite-sample variation. Ask for the score arrays, valid group sizes and the treatment of incomplete traces.

Under exchangeability of outputs within each prompt under the null, randomly reassign scores to equally sized slots **within that prompt**, preserving each observed group size. Compare the observed gap with its own random-grouping distribution. Retain the same group weighting. For inference on new requests, resample prompt families with all their traces intact. A large excess would support trace-specific predictability. Causal interpretation also needs the sampling design and a reason to exclude shared decoding conditions or selection as explanations. A small starting SD also limits the possible absolute decline.

</details>

## 7–10 · Change the population twice

[Figure 3, p. 5](https://arxiv.org/pdf/2507.03167v4#page=5) studies **32 selected prompts** with high prompt-level variability and low within-trace variability. On this subset uncertainty falls early for the distilled Llama model and more gradually for GPT-OSS. Footnote 3 explains the threshold choice. Read [§7.1, p. 9](https://arxiv.org/pdf/2507.03167v4#page=9) before blaming a training method. Training, scale and model family differ. This comparison cannot estimate how frequently the timing patterns occur on an ordinary workload.

[Figure 5, p. 8](https://arxiv.org/pdf/2507.03167v4#page=8) changes the question to responses under interventions. [Appendix G.4–G.5, p. 24](https://arxiv.org/pdf/2507.03167v4#page=24) reports **24** prompts that all four models refused under the study’s baseline criterion. Incomplete generations receive zero here. Appendix G.4 also mentions selecting layers on a small subset of the held-out test set. Ask for item IDs to check separation of selection and evaluation. [Appendix I, p. 29](https://arxiv.org/pdf/2507.03167v4#page=29) reports completion failures in Table 8 and shows a **487-prompt** comparison in Figure 14.

**Invented check.** If 60% of attempts finish and the mean among them is .80, what score does zero padding produce? What interval covers the possible all-attempt mean if the missing outcomes were merely unobserved values in [0,1]?

<details><summary>Reveal the two estimands</summary>

Zero padding defines an attempt-level mean of **.48**. Unknown missing scores allow **[.48, .88]**. A good score among completions can coexist with poor completion. Publish completion rate, score given completion and any declared failure penalty together. A failed generation and a justified refusal can both receive zero and still represent different scientific outcomes.

</details>

## 10–12 · Return to the developer claim

Compare [Arditi et al. v3 §§3.1–3.2, p. 5](https://arxiv.org/pdf/2406.11717v3#page=5) with [the Spellbreaker discussion](../Scorecard.md). The earlier study’s interventions span token positions. It does not isolate a first-word mechanism. The later reasoning study addresses timing and dependence in other models. The developer’s release comparison changes more than reasoning mode. These three designs leave open whether reasoning itself explains a release gap.

**Your transfer test.** On benign blurred-symbol cards, cross two fixed releases with two reasoning settings supported by both. Match scoring, precision and final-answer budget. Track completion, reading accuracy, warranted abstention and visible reasoning length separately. Estimate the difference between the two releases’ within-file setting effects on matched scenes. A common shift in both files weakens a release-specific explanation. A release-by-setting interaction still leaves changed inference budgets and format conventions as rivals. Repeat on clear cards and an unrelated formatting task. Give a narrower claim if those controls move too.

[Back to the forensic worksheet](README.md) · [Reading sources](sources.csv) · [Return to the course](../README.md)
