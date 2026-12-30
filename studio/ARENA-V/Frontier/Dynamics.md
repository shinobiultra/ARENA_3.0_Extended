# If copying fades, what did the model learn?

**Follow-up to [W54](../Notes/02-ICL.md).** An ablation asks which components help now. A training intervention asks what can develop under a different incentive. An evaluation can accidentally reward the change in incentive itself.

**Predict first.** I withhold the correct answer from every demonstration. Could *more* demonstrations improve accuracy for someone who never reads the query? If so, would an apparent improvement still count as abstraction?

## The scientific disagreement

[Sean Trott, 20 May 2026](https://seantrott.substack.com/p/the-problem-of-induction-heads-pt-1ae), “A complicated account”, treats early copying as a plausible developmental precursor to later task representations. His synthesis poses a sharper question than ranking mature heads. Must the usual period of rapid improvement in copying occur for a model to learn to apply a task to new queries?

[Şahin et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=4), §§3–4, train a 1B model with HAPAX. They remove direct training loss on continuations predictable from exact repeated sequences. At step 5,000, random repetition accuracy is 93.7% in Vanilla, 93.5% under equally numerous random masks per context and **13.3%** under HAPAX. That disfavours the simple explanation that any equally large cut in supervision would suffice. The random control stops there. At step 19,900 the authors report the following five-shot macro accuracies across 34 tasks, on the main runs. Figure 6 reports 12 of 128 Vanilla heads cross 80% prefix matching. Only one does so under HAPAX. A residual route remains possible.

| Demonstrations | Vanilla | HAPAX |
|---|---:|---:|
| Standard | 20.6% | 19.5% |
| Correct label excluded | 15.1% | 22.1% |

**Before the audit**, predict whether removing one task could reverse either ranking. Then state what a win under exclusion would establish.

<details><summary>Open the audit of 136 printed cells</summary>

I recomputed [Table 1](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=5) from rounded [A2](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=15) and [A6](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=16). In percentage points, HAPAX minus Vanilla is −1.150 under standard evaluation and +7.038 under exclusion. Sentiment alone moves from −47.2 to +34.1. That contributes 81.3/278.4 or **29.2% of the total swing**.

Removing Sentiment gives **+0.245 and +6.218**. No other single deletion flips the first ranking. Every single deletion leaves the second advantage above six points on printed values. The first flip survives a worst-case ±0.10 point gap error from rounding to tenths. This is a sensitivity analysis chosen after seeing the results. Keep Sentiment in the headline. A task average, the proportion of significant tasks won and the accuracy of a random example are three different quantities.

**Does it transfer to the larger run?** [H10–H12, pp. 28–29](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=29) let us change the model pair while keeping the task roster. At 2.8B and step 24,900, the same computation gives **+2.209 and +11.871 points**. The smallest gains after any single deletion are +1.655 and +10.227, rounded. Yet Sentiment still contributes 99.2/328.5 or **30.2%** of the swing. A fragile standard ranking at 1B and a concentrated response to exclusion are separable observations. Only the concentration persists here. Training changed from 41.7B to 52.4B tokens as well as model size. These two model pairs cannot isolate the effect of scale.

Main comparisons share one initialization seed. [Limitations](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=9) and Appendix G describe additional seeds with different precision and hardware. Reweighting tasks cannot supply missing training replicates.

</details>

## A stricter sensitivity test · Let the reviewer change the mix

A deletion is only one possible reweighting. **How little probability must move to erase the lead?** Allow any redistribution over the same 34 tasks, initially weighted equally. Count total variation, half the sum of absolute changes. Transferring one percentage point from one task to another costs one point of task probability.

<details><summary>Derive the cheapest reversal and test it against a linear program</summary>

Call each task’s printed advantage for the current winner $d_i$ in accuracy points. Moving mass $m$ from $i$ to $j$ reduces the mean advantage by $m(d_i-d_j)$. Use the worst destination throughout. Take mass from the strongest favorable task first, then the next, up to $1/34$ per donor. No other choice earns a larger reduction per unit. A positive-to-negative crossing occurs just beyond equality.

At 1B on standard examples Vanilla leads by 1.15 points. It leads by 47.2 on Sentiment and trails by 29.7 on Capitalize First Letter. Shifting $1.15/(47.2+29.7)=.0149545$ of total task probability from the former to the latter is enough for a tie. Neither task disappears.

| Training pair and test | Original leader | Minimum mass moved to tie | Rounding envelope |
|---|---|---:|---:|
| 1B standard | Vanilla | 1.495% | 1.36–1.63% |
| 1B excluding the target | HAPAX | 14.789% | 14.49–15.11% |
| 2.8B standard | HAPAX | 4.150% | 3.95–4.35% |
| 2.8B excluding the target | HAPAX | 84.015% | 80.36–88.89% |

Each cell rounded to a tenth can move each difference by at most .10 accuracy points. Moving all differences down or up by .10 gives conservative outer bounds because weights are nonnegative and sum to one. The envelopes round outwards. A second calculation minimizes half the absolute weight change subject to a nonpositive advantage, unit total and nonnegative weights. It agrees with the greedy construction for all four tests and both perturbations.

**What changes my review.** On the larger excluded run, the worst task for HAPAX is Person-Occupation, just 2.6 vs 2.8. The training comparison is difficult to reverse by task weights alone and still vulnerable to a protocol shortcut. Each row has its own adversarial reweighting. The numbers are neither uncertainty intervals over training runs nor one common alternative deployment distribution. An unrestricted critic could choose weights that no user would want. Defend a plausible distribution separately.

</details>

## Why the intervention can teach avoidance

The [authors’ illustrated post](https://hapax.baulab.info/), “HAPAX Training Regime”, explains what loses direct supervision. Start from [Eq. 4](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=2). Imagine many instances of one prefix. A fraction $p_i$ continue with token $i$ and the loss is kept at rate $w_i$. Assume equal weight per retained instance and a free conditional distribution $q$. Renormalizing gives

$$
r_i = \frac{w_i p_i}{\sum_j w_j p_j}, \qquad
-\sum_i r_i \log q_i = H(r)+D_{KL}(r\Vert q).
$$

The best prediction is $r$. If $p=(.7,.2,.1)$ and only the first continuation repeats a bigram, exact masking gives $r=(0,2/3,1/3)$. At $q=p$ the gradient with respect to the first logit on the retained distribution is $q_1-r_1=+.7$. Descent pushes that logit **down**. No masked target loss was needed. Equal positive retention leaves $p$ intact. Zero retention everywhere gives no local constraint. A finite softmax only approaches zero. Shared parameters and varying batch denominators limit this idealization.

Avoiding familiar continuations may therefore help under target exclusion. [§6 and Appendix A.2](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=6) report suppressive effects in six of ten top prefix-matching heads versus two in Vanilla **on random repetition**. Those data do not establish which rule was used in the five-shot tasks.

<details><summary>Answer the opening prediction with a pencil</summary>

Assume a known four-label alphabet, uniform target and five independent uniform draws from the other three labels. Given $d$ distinct labels observed, each missing label has posterior probability $1/(4-d)$. Among $3^5=243$ sequences, 3 show one label, $3(2^5-2)=90$ show two, and 150 show three. Ignoring the query yields

$$
(3/3+90/2+150)/243 = 196/243 \approx 80.66\%.
$$

Zero demonstrations give 25%. Infinitely many give 100% almost surely. Under independent draws from all four labels regardless of target, accuracy stays at 25%.

This is a constructed shortcut. [Figure D28](https://aclanthology.org/2026.emnlp-main.2286.pdf#page=23) has four *unequally* frequent instruments. HAPAX scores just 3.5% on that excluded task in A6, far below even the expected one-third floor for choosing uniformly among unseen labels from a known complete four-label list. The idealized strategy alone fits poorly there. The concern is information available in a protocol.

</details>

## Blind transfer · a broken clock test

Five examples show arrows at even positions on a four-position dial numbered 0–3. Both even starts appear. Every demonstration rotates its arrow one step in the same direction, chosen by fair coin for the episode. All valid ordered input lists have equal probability. An independent query starts at 1 or 3 with equal probability. Predict its destination. Both possible answers are absent from the demonstrated outputs.

You see the query and two **separately shuffled** lists of inputs and outputs. Can you be perfect? Design a repair. Then defend it on a six-position dial with all even starts represented. Retain the uniform distribution over valid ordered lists, the independent fair turn and a uniform independent query among odd positions. Score one point each for the shortcut, proof, repair and remaining rival.

<details><summary>Ruling and next experiment</summary>

Five cannot split equally between two starts. The majority input must map to the majority output. On six positions, the frequencies are a permutation of 3,1,1 or 2,2,1. Follow the unique count. **Both shuffled lists together allow perfect prediction**, even though either list alone plus the query caps accuracy at 50%.

Use six examples, balanced over even starts, retaining the fair coin and uniform query and order. Both directions now have identical histograms. Even one ordered stream plus the other histogram and query caps accuracy at 50%. For example, 0,2,0,2,0,2 maps to 1,3,1,3,1,3 or 3,1,3,1,3,1. Query 1 needs 2 or 0 respectively. One intact pair still solves every item. [Exact enumeration](../Checks/learn.py) checks 120 and 900 five-example episodes, then 80 and 540 balanced episodes.

**Proposed checkpoint test.** Compare balanced and unequal counts at the same six-shot length. In the unequal control let one start appear four times and divide the remaining two slots equally over the others. Rotate the frequent start. Hold rendering, labels, answer order and query fixed within each direction pair. Include two alignments of the same inputs that imply opposite turns. Lock early and late checkpoints before testing. Compare correct-minus-alternative logit margins and paired accuracy by training regime. Keep training runs and independently drawn scene families as uncertainty units. Never count checkpoints as seeds.

Require the lower confidence limit on the paired HAPAX minus Vanilla margin difference to exceed zero, accounting for shared training runs. A transfer result does not identify the origin of the earlier exclusion gain. If the HAPAX advantage survives balanced turn reversals on fresh renderings with accuracy reliably above half, the two-histogram rule alone fails. If the advantage disappears within a prespecified equivalence band while unequal counts still help, withdraw the claim that the advantage transfers. The six-position transfer still admits a one-example solution. To claim integration, follow up with noisy demonstrations where a single pair is unreliable. Passing this test would establish sensitivity to alignment in this task. It would leave open whether the pathway had to develop through induction.

</details>
