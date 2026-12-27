# Seven checks for Goodfire methods

A monitor predicts the answer that a model eventually gave with 90% confidence. Does that mean restarting from the same prefix will usually produce that answer? Each check below asks you to resolve a distinction like this with a small calculation and a control. Use one on its anchor week, in place of that week's optional write-up. The examples use invented data and run by hand or in a few lines of Python. The linked studies explain how to move from each check to a model experiment.

## W22 · Find a community beyond popular neurons

<a id="w22"></a>

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵🔵 · 15 minutes

Twenty discovery prompts give the counts below for pairs in a layer-wise top-attribution set. Freeze a minimum of three co-occurrences and a standardized excess of at least two before looking at a new prompt.

| Pair | First neuron count | Second neuron count | Together |
|---|---:|---:|---:|
| `u,v` | 4 | 4 | 3 |
| `a,b` | 1 | 1 | 1 |
| `p,q` | 12 | 12 | 8 |

**Make a prediction first:** will ranking by raw count pick the same pair as the fixed thresholds? Calculate the expected joint count $\mu = n_1 n_2 / 20$. Under a permutation of prompt membership holding both counts fixed, use $\sigma^2 = n_2(n_1/20)(1-n_1/20)(20-n_2)/19$ and score $(c-\mu)/\sigma$, where $c$ is the observed count. Use this score to rank candidates. For inference on a preselected edge, use the fixed-marginal permutation distribution itself.

On one separate prompt, the clean binary output probability is `p=0.8`. Deleting the selected pair, retaining it and deleting all other candidate units in the tested layers, and deleting all candidate units in those layers give `q=0.20, 0.75, 0.15` respectively. A frequency- and layer-matched pair gives `q=0.75` on deletion and `q=0.25` on retention. Keep attention and all units outside the candidate set fixed across these interventions. Compute $D_{\mathrm{KL}}(p\|q)=p\log(p/q)+(1-p)\log((1-p)/(1-q))$. Require deletion and layer deletion `≥0.7` nats and retention `≤0.2`. The paper discovers with standardized co-occurrence and evaluates community deletion, retention, and layer deletion against clean predictions. [Neuron communities, §3](https://arxiv.org/html/2611.23112v1#S3)

<details><summary>Worked answer and transfer</summary>

`u,v` passes with $\mu=0.8$ and $z\approx3.00$; the one-off pair has $z\approx4.36$ and fails the support rule. `p,q` has the largest raw count and only $z\approx0.73$. The chosen pair gives KL `0.832, 0.007, 1.050`; the matched pair gives `0.007, 0.666` and fails both pair tests. A high count alone would nominate the wrong group. Transfer to a second prompt where layer deletion gives `q=0.75` while the pair outcomes stay the same. The layer-deletion check now fails. The weaker change after deleting all candidates suggests checking whether removing other units offsets the pair's effect. Report the first result for the tested layers and prompt. Repeat the matched interventions on fresh prompts before making a broader claim.

</details>

## W34 · Tell expression apart from reliance

<a id="w34"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵🔵 · 10 minutes

A crate sorter gets task evidence `x=±1` and an independently changeable badge `z=±1`. It chooses B when its margin is negative and A when positive. A frozen probe reads coordinate two as the badge. Three versions of the sorter expose these states and margins.

| Version | Hidden state | Margin |
|---|---|---|
| Original | `(x,z,0)` | `x + 2z` |
| Reader changed | `(x,z,0)` | `x` |
| Badge moved | `(x,0,z)` | `x + 2z` |

**Make a prediction first:** which change makes the old probe silent, and which change makes the sorter independent of the badge? With `x=1`, calculate the old probe's absolute score and the signed margin change $m(x,+1)-m(x,-1)$ for every version. Then reverse `x` at fixed `z` as a positive control for sensitivity to task evidence. Goodfire distinguishes penalizing expression from penalizing reliance and checks whether internal signals still support monitoring after training. This is a linear analogue of those distinctions. [Mechanistic shaping, §2](https://arxiv.org/abs/2611.07071)

<details><summary>Worked answer and transfer</summary>

The probe magnitudes are `1, 1, 0`. The badge margin shifts are `4, 0, 4`; with `x=1`, the first and third models flip decisions across badge twins. Changing task evidence from `−1` to `+1` adds two logits in all three. Declaring success because the old probe went silent would select the moved badge and miss the live shortcut. For transfer, read coordinate three on fresh badge twins. It recovers the moved signal but does not measure use by itself. Patch the coordinate at fixed `x` to test use. An equally silent sorter with margin fixed at zero would also fail the task-evidence control.

</details>

## W36 · Amplify a checkpoint difference without measuring prevalence

<a id="w36"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 8 minutes

Two checkpoints share a vocabulary. On one prefix before the first label, the ordinary probabilities for `plain`, `marked`, and `striped` change from `(0.75, 0.20, 0.05)` to `(0.70, 0.20, 0.10)`. Amplify that difference with unit strength. Adding the logit difference to the newer logits gives unnormalized weights $w_i = p_{\mathrm{new},i}(p_{\mathrm{new},i}/p_{\mathrm{old},i})$. Divide each by $\sum_i w_i$.

**Make a prediction first:** `marked` has the same original probability in each checkpoint. Will it still have probability 0.20 after normalization? Calculate both checkpoint controls: compare the newer model against itself and set the amplification strength to zero. Goodfire recomputes logits at each step from both checkpoints on the same growing prefix. [Model diff amplification, method](https://www.goodfire.com/research/model-diff-amplification)

<details><summary>Worked answer and transfer</summary>

Weights are about `(0.6533, 0.2000, 0.2000)` and the amplified probabilities are `(0.6203, 0.1899, 0.1899)`. Both controls return `(0.70,0.20,0.10)`. Treating the 18.99% amplified probability as the newer model's ordinary rate would overstate this prefix's 10% rate. For transfer, use `striped` as a discovery label, choose fresh prompts before running, and count the event in ordinary decoding at each checkpoint. Match temperature and other decoding settings between checkpoints. Zero hits is a finite-sample result. If the ordinary checkpoint difference fails to persist, keep the amplification result as a lead rather than an estimate of frequency.

</details>

## W42 · Let the coda compute something

<a id="w42"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 5 minutes

Read one scalar coordinate from a two-position prefix in a toy loop. The early states are `[+2,0]` and `[−2,0]`. Both have the same last state. A direct last-position readout simply returns its value. A toy coda uses equal attention weights to the two positions and adds their average to the last state before that readout. A pooled-prefix reader has access to the same positions and returns their mean directly.

**Make a prediction first:** can the coda predict different answers if the direct readout sees the same last-position state? Compute all three readers' scores and then swap only the earlier state between the two prefixes. Keep two input positions and replace each earlier state's value with zero for a separate control. Goodfire applies the Inkling coda to every prefix position's hidden state because the last block contains sequential attention. [Inkling 2 Mini, decoding loops](https://www.goodfire.com/research/interpreting-inkling-2-mini)

<details><summary>Worked answer and transfer</summary>

The direct reader scores zero on both cases. The coda and pooled reader both give +1 and −1 and exchange scores when the earlier states swap. Both give zero on the earlier-position-zero control, with two positions maintained. Access to the prefix suffices to account for the difference from the direct reader. For transfer, compare the coda with a pooled reader fitted on the same training prefixes. At evaluation, hold each reader fixed and swap earlier positions while retaining last-position activations. Include same-answer donors to measure disruptions from incompatible prefixes.

</details>

## W43 · Resample a prefix to check whether an answer is settled

<a id="w43"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵🔵 · 8 minutes

A saved trace gives B, although A is the correct answer. At prefix lengths 20, 40 and 60, a probe assigns 0.90 to B in that saved trace. From each frozen prefix, draw 20 independent free continuations. The counts ending in B are `16, 6, 16`; every other draw ends in A. An early-answer prompt at length 40 also emits B.

**Make a prediction first:** would sampling only lengths 20 and 60 tell the same story as sampling all three? Calculate the rate of reproducing the saved answer, objective accuracy and binary entropy $-p\log_2 p-(1-p)\log_2(1-p)$ at each prefix. Treat the early-answer prompt as a separate intervention. Reasoning Theater trains readers of the model's emitted answer and separately tests forced answers. Forking Fast studies independent continuations and the error of cheaper approximations. [Reasoning Theater, §3](https://arxiv.org/html/2603.05488v1#S3) · [Forking Fast, §2–3](https://arxiv.org/html/2608.19611v1#S2)

<details><summary>Worked answer and transfer</summary>

The saved-answer rates are `0.80, 0.30, 0.80`, correctness is `0.20, 0.70, 0.20`, and entropy is about `0.722, 0.881, 0.722` bits. Sampling only the endpoints would miss the reversal in the observed counts. With 20 independent draws and a true B rate of 0.5, the chance of six or fewer B answers is about 0.058. The estimated middle rate is still uncertain. The forced answer at 40 is wrong, while 14 of the 20 free continuations are correct. One high probe score cannot establish commitment. For transfer, choose a fixed high-sample checkpoint panel on untouched questions as a control for a cheaper stride or smoothed estimate. Keep prefixes and continuations of a question together when reporting uncertainty across questions. The 60 continuations here concern one question.

</details>

## W49 · Steer hue beyond the fitting example

<a id="w49"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 8 minutes

In a toy visual representation `(u,v,s)`, hue in degrees is `atan2(v,u)` and shape is decoded by the sign of `s`. Fit a `+90°` edit on `(1,0,+1)` with target `(0,1,+1)`. Compare a fixed translation `(-1,1,0)` with the rotation $(u,v,s)\mapsto(-v,u,s)$. Transfer both to the unseen hue–shape combination `(-1,0,-1)`. Include a norm-matched control that moves only the shape coordinate by $+\sqrt{2}$.

**Make a prediction first:** all three edits have displacement norm $\sqrt{2}$ at the new point. Do they all change hue, and do they preserve shape? Compute angular error by wrapping `predicted−target` to `[−180°,180°)` and taking its absolute value. Goodfire studies geometry-aware paths and independently varied factors. This fixture uses a known circle. [Manifold Steering, §3–4](https://arxiv.org/html/2605.05115v1#S3) · [Block-sparse vision](https://www.goodfire.com/research/bsf-vision)

<details><summary>Worked answer and transfer</summary>

The desired hue is 270°. The rotation gets `(0,−1,−1)` with zero angular error. Translation gets `(-2,1,-1)`, about 153.43°, an error of 116.57°. Both preserve shape. The shape-only shift leaves hue at 180° and flips the negative shape sign. Matching a recolor on the fitting image alone would miss translation's failure. Transfer to paired real recolors of a held-out shape and score the model's downstream hue answer and shape answer separately. An edit that moves an auxiliary circular readout while the answer and real recolor disagree fails the intended behavioral test.

</details>

## W51 · Sparsify queries and keys after checking a symmetry

<a id="w51"></a>

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 10 minutes

One two-dimensional query is `(2,1)`. Its two keys are `(2,1)` and `(0.5,3)`. There is no positional bias and both keys are visible. Compute $s_i=q^\top k_i/\sqrt{2}$, and obtain the first key's attention mass with $1/(1+\exp(s_2-s_1))$. Rotate every query and key by $Q(a,b)=((a+b)/\sqrt{2},(-a+b)/\sqrt{2})$ and check the same dense score row. Then keep only the largest absolute coordinate of each vector, at the same budget in both bases, and recompute attention.

**Make a prediction first:** will both one-coordinate rows choose the original best key? The source starts with a Q/K-preserving construction before introducing sparsity and learning the replacements. The mask here is a toy intervention. [Neuron-based attention, symmetry and training](https://www.goodfire.com/research/neuron-based-attention-might-just-work)

<details><summary>Worked answer and transfer</summary>

Before dividing by $\sqrt{2}$, the dense scores are `(5,4)` in both bases. With top one coordinate they are `(4,0)` in the original basis and `(4.5,5.25)` in the rotated basis. The corresponding first-key masses are about `0.670, 0.944, 0.370`. A shared rotation preserves the dense dot product. Matching the coordinate count after masking leaves room for a different attention computation. For transfer, introduce a third visible distractor and compare both the full attention row and the output with fixed values. An unchanged top-two order can hide a large mass shift. In a real model verify dense parity with position handling before interpreting any masked deficit.

</details>
