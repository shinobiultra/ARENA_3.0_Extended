# Four ways a sparse feature earns a name

A decoder atom can have an apt text label, help a new classifier, contribute to a frozen score, or change the actual model's decision when edited. Which evidence licenses each conclusion? Work through these four papers with the [visual experiment](README.md) beside you. The links point to specific arXiv versions. Read the indicated text and caption, pause, and work the calculation without the key.

**Spaced practice.** Each paper has three prompts in [Anki format](Recall.tsv). Import the tab-separated file into a Basic deck with front, back and tags. There are also four synthesis prompts. If working on paper, cover the answers. On day 0 locate the experiment. On day 2 derive the calculation. On day 9 critique the analogy. On day 30 solve the synthesis problems cold. For a missed item, repeat the next day with different numbers. On day 90 defend a one-page study using a group and an architecture absent from these experiments.

## 1 · What is controlled when we control sparsity?

**Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/html/2406.04093v1#S2.SS3).** Read §2.1, §2.3 and Figure 2 together. Panel (a) holds dictionary size fixed at 32,768 latents while varying sparsity. Panel (b) holds active count near 128 and varies width. [§4.1 and Figure 5](https://arxiv.org/html/2406.04093v1#S4.SS1) then ask about KL and change in cross entropy when reconstruction replaces the residual stream in a language model. Draw the three experiments as separate axes before placing our scores beside them.

Our SAE borrows the TopK idea and a ReLU on retained values. Its 1,024 latents reconstruct final CLIP image vectors. We center inputs by the training sample's mean vector and use one global scale. The paper subtracts the mean over model coordinates per input and normalizes to unit length. Its §2.4 and Appendix A describe measures against inactive latents including an auxiliary loss. Our run omits that loss. An index that never lights up in 5,204 calibration and evaluation displays may still fire on training or elsewhere.

**Calculation.** Two unit atoms $d_1,d_2$ compete at $k=1$ with equal preactivations near one. As a positive perturbation goes to zero from opposite sides, what determines the limiting distance between reconstructions?

<details><summary>Derive it</summary>

The output difference approaches $d_1-d_2$ up to sign. Its length is $\sqrt{2-2d_1^\top d_2}$. The one-hot code change can be large even when the decoder atoms coincide. The local gradient used in [01](01-Signs.ipynb) holds support fixed. Near a tie, check both the code and the reconstruction before claiming sensitivity in the downstream score.

</details>

## 2 · Who uses the concept?

**Rao, Mahajan, Böhle and Schiele, [Discover-then-Name](https://arxiv.org/html/2407.14499v2#S3).** Trace Figure 2 and sections 3.1–3.3. An SAE with an $L_1$ sparsity term learns a dictionary on CLIP features. A text vocabulary names the atoms by cosine similarity, then linear classifiers use the bottleneck. Go to [§5.3, Table 2](https://arxiv.org/html/2407.14499v2#S5.SS3). A five-concepts-per-class Waterbirds-100 setting compares keeping only bird concepts with removing them. The bird and background pairing changes between training and test. Ask which classifier changes when the concepts are edited.

In our study the original two-caption score stays fixed and the SAE retains a separate error channel. A reader trained on the sparse code can use functional information that the original readout ignored. Conversely, a coordinate important to the caption score might be redundant to the trained reader.

**Calculation.** A unit atom is $d=(1,0)$. Available normalized text vectors are $t_1=(.6,.8)$ and $t_2=(.8,-.6)$. The positive and negative captions are $t_1$ and $t_2$. Name the atom by the paper's matching rule. What does increasing its coefficient by three do to our unscaled caption margin? Could a classifier trained on this atom report the other sign?

<details><summary>Check three different objects</summary>

The nearest phrase is 2. The margin changes by $3(.6-.8)=-.6$. A newly fitted bottleneck reader with positive weight could move the other way. Now add a third phrase $(1,0)$ without changing either caption. The name changes, while both frozen coefficients stay fixed. Test a name on unseen examples with both confounders and counterexamples.

</details>

## 3 · Why can a small residual matter?

**Engels, Riggs and Tegmark, [Decomposing the Dark Matter of Sparse Autoencoders](https://arxiv.org/html/2410.14670v2#S5.SS3).** Focus on §5.3 and Figure 8. The comparison adds back either the linearly predictable or the remaining error component to a reconstruction at layer 20 of Gemma 9B. Note both selection conditions in the caption, about 60 active entries or width 16k. Their downstream endpoint is cross entropy recovered relative to the gap between reconstruction and the intact forward pass. They compare this with the relative norm and the variance recovered by each component. We have no such linear fit to SAE error here. Our linearity is in the **downstream score**. These are different parts of the graph.

**Calculation.** The original scores are $C=8,D=-2$. The SAE residual contributes three logits on both displays. Swap a pair contributing six logits in either construction. Compare strict joint success on intact versus reconstructed recipients. How much paired score difference does the residual carry?

<details><summary>Check signs and baselines</summary>

With intact recipients the edited scores for CAT and DOG are $4,2$. On reconstructions they become $1,-1$. Only the second construction gets both signs. The paired residual contribution is $3-3=0$. A constant component of the baseline can matter for absolute decisions while being invisible to a paired contrast.

</details>

## 4 · Does a detected feature intervene selectively?

**Karvonen et al., [SAEBench](https://arxiv.org/html/2503.09532v4#S3.SS2.SSS3).** At §3.2.3 locate the sequence of ranking by mean activation differences and fitting a linear probe on selected latents. Their choices of 1, 2 and 5 latents for probing are separate from an SAE's active budget. At [§3.4](https://arxiv.org/html/2503.09532v4#S3.SS4) contrast spurious correlation removal and targeted probe perturbation. The former asks whether removing selected latents improves a biased reader on an intended signal. The latter examines effects on binary probes across classes. Both consider zero ablation. A paired substitution measures a different effect and here each target uses its own donor photograph.

**Calculation.** Three code coordinates have mean CAT-minus-DOG activation changes $(4,3,2)$. Their decoder projections on the caption axis are $(.1,-2,1)$. Choose the largest raw activation change, largest absolute effect and largest signed contribution. Which could you reasonably use for predicting a word regardless of sign?

<details><summary>Separate detection and intervention</summary>

The effects are $(.4,-6,2)$. The three choices are respectively 1, 2 and 3. A trained probe may learn either sign. None of these means alone identifies the best predictor. Conditional variance and correlations with the other inputs can reverse the ranking.

</details>

## Day 30 · Synthesis viva

1. **One axis.** Give a one-dimensional intervention that copies a linear donor score perfectly. Explain why the vector displacement can still be largely wrong. Now protect a mean difference and derive the optimal bisector in its orthogonal complement.
2. **Fairness.** A second pair reaches 98.83% on dogs and 1.04% on cats. Which denominator yields 49.94%? Why can a tiny cost to a clean group mean coexist with a large disparity in the edited outcome? Name the unit and target population before translating the method to an audit with demographic attributes. Species are an example of unequal behavior across strata here. They supply no evidence about human demographic outcomes.
3. **Refusal.** Return to [Judgment](../Refusal/01-Judgment.ipynb). The final defer margin can be controlled by one axis. Construct two earlier checks feeding that margin. Which neutral counterfactual and reversed mapping would separate an abstract judgment from a preference for a label?
4. **Resampling.** Hold the dictionary fixed and rerank features in calibration redraws. Explain how a rare switch can dominate uncertainty. What does resampling evaluation alone condition away?

<details><summary>Minimum defensible answers</summary>

1. Project onto $w$ to copy its scalar. Orthogonal components remain unconstrained. With the protected direction removed, call the projected factors $a,b$. For unit versions $\alpha,\beta$, use $4(u^\top\alpha)(u^\top\beta)=(u^\top(\alpha+\beta))^2-(u^\top(\alpha-\beta))^2$. The sum direction nulls the second term while maximizing the first. State the nondegeneracy conditions in [02](02-Axis.ipynb).
2. Equal species mass gives the arithmetic mean. A difference of average blank scores has no guarantee about tails, thresholds or responses to a printed word. Preserve the denominator over all assigned inputs and pair repeated displays within a source. In a demographic audit specify whether you manipulate a prompt or use audited labels, how uncertain judgments enter, which harms are measured and which groups have support.
3. A legibility check and a completeness check can separately feed one defer score. Cross clarity with missing information, then reverse the mapping between the same decision and two output tokens. Include clear, complete examples to check compliance with both mappings. Measure actual actions as well as margins.
4. Conditional variance and variance of conditional means add. Changing the winner rarely can shift the conditional success rate far more than sampling variation for either fixed winner. Redrawing evaluation alone treats the feature choice as settled. Even reranking a fixed dictionary ignores dictionary training variability.

</details>

**Day 90 deliverable.** On one page specify a new architecture, which variable you intervene on, a named donor rule, one detector metric, a fixed-reader metric, a subgroup endpoint, a competitor that could win without learning a dictionary and a decision that would terminate the proposed explanation. Decide how scarce examples will be split before selecting an atom. Include a sentence identifying which of these four papers would most strongly challenge your design.
