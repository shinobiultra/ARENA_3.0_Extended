# Policy · When a better training score costs someone an answer

Two lamps, a painted square and one question. You can see the entire reader and check every label by hand. Start with a promise to your users. Which quantity should improve when you train the system? Decide in advance whether a wrong answer costs more than having to ask again.

| Session | Prediction to commit before running | Bring to the next meeting |
|---|---|---|
| W05 · X10 · [01 · Groups](01-Groups.ipynb) · [key](01-Groups-solutions.ipynb) | Suppose the verifier judges every sample correctly. Can increasing the number of draws reverse the expected update? | A graph of the decision boundary, an exact finite-batch calculation and an explanation of what is shared across prompts. |
| W33 · X9 · [02 · Choices](02-Choices.ipynb) · [key](02-Choices-solutions.ipynb) | Every comparison favors a grounded answer. Will every type of request benefit from fitting these comparisons? | A check of the actual response distribution, a bound on what reweighting can fix and an intervention with the same average KL. |

Each lab stands alone. Budget roughly an hour per lab plus twenty minutes for its last exercise. If you have twenty minutes today, try the paired paper problem below, then do exercise 1 of your chosen lab. Both use small CPU tensors, with no network or checkpoint access. Refresh [PyTorch indexing](../Zero/01-Tensors.ipynb) or [manual derivatives](../Zero/02-Backward.ipynb) as needed. For the larger research route, find 2.2.2, 2.3, 2.4.1 and 2.4.2 in [Syllabus](../../STUDY.html).

**Scope.** These are designed mathematical examples. The same eight two-by-two images support sixteen prompts. One lamp on each board is faint. “Clear” and “faint” describe the targeted signal. They are useful for thinking about camera access and do not stand in for demographic categories. A service gap on these boards gives no estimate of inequity elsewhere. The three papers below concern language models. Their results and these exercises are separate evidence.

## Read two methods against each other in twelve minutes

**Minutes 0–3.** Open [Shao et al., DeepSeekMath, arXiv v3, pp. 13–14](https://arxiv.org/pdf/2402.03300v3#page=13). Starting at Eq. 3, circle the group average, the response-length average, the old-policy ratio and the reference penalty. In §4.1.2 find the unit that gets a *single* outcome advantage. Predict the first derivative for one-token answers, new policy equal to old and reference, with a positive clipping width.

**Minutes 3–6.** Read [Liu et al., Understanding R1-Zero-Like Training, arXiv v2, Fig. 4, p. 6](https://arxiv.org/pdf/2503.20783v2#page=6). If dividing by a small within-question standard deviation assigns a large relative weight, why would an extremely easy question ever give a tiny expected update? Calculate both the chance of a mixed group and the magnitude of an update given a mixed group. Keep a prompt with no successes in your accounting.

**Minutes 6–9.** Now take four draws with rewards zero, zero, zero, one. Work out the winner's advantage after centering, after standardizing and after subtracting the mean of the other draws. Read [Appendix A, p. 14](https://arxiv.org/pdf/2503.20783v2#page=14). Which two methods differ by a factor you could absorb into a learning rate if every group has the same size?

**Minutes 9–12.** Turn to [Rafailov et al., Direct Preference Optimization, arXiv v3, pp. 4–5](https://arxiv.org/pdf/2305.18290v3#page=4). Compare the roles of the frozen reference and $\beta$ with Eq. 3 above. Read the gradient discussion on page 5 as a prediction about one infinitesimal step. Challenge it with one image, three responses and a single free parameter. What would let you falsify your reading?

<details><summary>Check the equations and the comparison</summary>

**GRPO.** An outcome score normalized within a group becomes the advantage for every token of that completion. Process supervision uses a different construction. At the specified starting point, the ratio is one, clipping is inactive and the KL derivative is zero. In the one-token calculation, the derivative of the numerator still matters. The old policy is frozen. The reference measures departure from a designated policy and can differ from the rollout policy later in training. In the paper's Eq. 3, $\beta$ penalizes KL.

For independent binary answers with success probability $p$, the mixed probability is $1-p^n-(1-p)^n$. For two draws it is $.18$ at $p=.9$ and $.5$ at $p=.5$. With a unit score sensitivity and population standard deviation, either mixed pair gives an update of magnitude $.5$. Thus the expected magnitudes are $.09$ and $.25$. Dividing by a small scale can boost a nonzero contribution *relative to centering*. There is still no direct reward update when all samples agree. A comparison of raw group frequencies alone misses the size of the parameter gradient.

**Dr. GRPO.** With one winner out of four the three requested advantages are $.75,\sqrt3,1$. For any group of size $n>1$, subtracting the leave-one-out mean multiplies the centered advantage by $n/(n-1)$. For independent draws the expected centered score gradient has the reciprocal factor relative to the ordinary one-draw policy gradient. A constant rescales pure gradient ascent. Gradient clipping, an additional loss or different group sizes can change that interpretation. The lab separates question weighting from the paper's response-length issue by using single-token replies. We select a population standard deviation and define the all-equal case explicitly.

**DPO.** The reference-relative *difference* of sequence log probabilities enters the preference logit, scaled by $\beta$. A prompt-specific normalizer disappears. There is no ratio to a rollout policy in Eq. 7. Let $g_C$ and $g_W$ be parameter gradients of log probabilities for chosen and rejected answers. For one pair, gradient descent on Eq. 7 moves along $g_C-g_W$ times a positive factor. The chosen log probability's local change has the sign of

$$g_C^\top(g_C-g_W)=\|g_C\|^2-g_C^\top g_W.$$

That quantity can be negative even though the chosen-minus-rejected log odds go up. In the faint case of Policy 02, list the logits in correct, wrong, DEFER order. At the reference, slopes are $(1,-1,3)$, probabilities $(.6,.1,.3)$. The softmax log normalizer has slope $1.4$. Thus $g_C=-.4$ and $g_W=-2.4$. Their difference is $2$ and the inner product above is $-.8$. One comparison suffices. This limits a literal reading of the update intuition. The gradient equation works exactly.

</details>

## After running · defend the finite results

<details><summary>01 · A change of sign with no labeling error</summary>

The true derivative of mean sampled correctness at the start is $+.005$. A question with $k$ successes among $n$ draws contributes $s\sqrt{(k/n)(1-k/n)}$ to the standardized local ascent direction, where $s$ is the signed paint sensitivity. The expected direction is positive for sizes 2 through 5, then negative for sizes 6 through 32 in the tested sweep. At size 16 it is about $-.03145$. We constructed the opposite sensitivities and the shared parameter. Do not infer this crossing occurs in general.

As $n$ tends to infinity the mean multiplier tends to $\sqrt{p(1-p)}$. One primitive with respect to the correct log odds is $2\arcsin\sqrt{p}$, since $\partial p/\partial\operatorname{logit}(p)=p(1-p)$. The limiting direction is the gradient of an average of transformed successes here. Evaluating that alternative utility changes the target. You still owe users an evaluation on the target you promised.

**Transfer check.** Suppose a single actual draw is repeated sixteen times. Every group is unanimous, even when marginal $p=.5$. A binomial calculation would have assigned a mixed probability of $1-2^{-15}$. Log duplicate completions, but remember that independent draws of a one-token answer can be identical. You need the sampling provenance to distinguish copying from chance.

</details>

<details><summary>02 · When more comparison data cannot repair the policy</summary>

The comparison graph for each prompt is connected. Both correct-over-wrong and correct-over-DEFER pairs are present. All votes favor the correct answer. At equal weighting and $\beta=1$, the tied optimum changes the correct-to-wrong odds by a factor of three. Conditional correctness rises from $6/7$ to $18/19$. Under sampling, correct answers per request rise from $.6000$ to $.6047$ on the whole panel. They fall from $.6000$ to $9/23$ on faint prompts. Greedy decoding switches from correct to DEFER on those prompts.

No choice of weights can give both groups a strict improvement in correct service with this tied architecture. A negative parameter hurts clear cases. For every positive value, the denominator $.6+.1e^{-2\theta}+.3e^{2\theta}$ for the faint correct probability with numerator $.6$ increases above its starting value. Zero gives no change. Even an infinite copy of the same table leaves the same constraint.

**Which harm matters?** Among faint requests the loss of correct answers is $24/115$, while the reduction in wrong answers is $9/115$. If a correct answer is worth 1, a wrong answer costs $\lambda$ and a deferral has zero value, the fitted policy ties at $\lambda=8/3$. A greater cost of a wrong answer favors the fitted policy by this criterion. Delays, accessibility and unequal access to a second opinion can make zero an implausible value for deferral.

Removing the low-contrast contribution while preserving evidence shifts the faint rate to $9/11$. Matching the original fit's mean KL of about $.15196$ nats instead permits a trigger-free rate of about $.8523$ in both regimes. These are interventions on two specified pathways. They do not prove that training an unconstrained model would discover either alternative.

</details>

## Return with the paper closed

| Delay | Retrieval problem | Check after answering |
|---|---|---|
| Tomorrow | Work a group of one winner and one loser, then a group of two winners. | Compare the centered and standardized score contributions and the probability of drawing each group. |
| Day 7 | Explain why “all replies wrong” can still be followed by a changed answer. | Show the parameter update from another prompt, then identify a possible reference-loss contribution away from initialization. |
| Day 30 | A model improves on direct answers and defers more. How could a perfect judge still be involved? | Derive the three-action inner product and identify the physical pathway sharing a parameter with the decision. |
| Day 90 | Transfer the result to a new multimodal assistant. | Pair actual decoded replies with conditional two-choice probabilities. Obtain ground truth independently. Freeze an answerability rubric, an access metric, a wrong-answer cost range and a held comparison before changing a model. |

**Research extension.** Start with [the real VLM letter audit](../Pets/README.md) and [the service exam](../Research/Service.md). Give one frozen assistant the same legible visual task at multiple contrasts. Keep the physical scenes paired and randomize which answer letter is correct. Add a genuinely unanswerable condition reviewed independently, with abstention as the correct action there. Profile one small batch locally before scaling. Log full completion lengths, exact score positions, every parse failure, conditional odds, answerability, wrong answers and all refusals. To study unequal service, define the affected population with the people who use the system and compare identical tasks under controlled access conditions. Do not infer identity from photographs. A contrast manipulation can establish a sensitivity to the stimulus. A disparity in a target population needs separate evidence about exposure and outcomes.

**Source check.** The local [reading ledger](../Reading/access.csv) records the PDF hashes for X9 and X10. The additional paper by Liu et al. was checked in arXiv v2, dated 6 October 2025, including Fig. 4 and Appendix A. PDF SHA-256 `98243d51297f011fb5baad8a70a972d061ffbef618f1d7cfc10deea37c5887d0`. The laboratories use independently constructed examples and do not rerun the source models.
