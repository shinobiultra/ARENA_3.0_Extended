# Eight checks for Goodfire methods

A monitor predicts the answer that a model eventually gave with 90% confidence. Does that mean restarting from the same prefix will usually produce that answer? Each check below asks you to resolve a distinction like this with a small calculation and a control. Use one in place of a comparison in its week. Keep the same write-up. The examples use invented data. Work by hand or in Python. For W06, allow 20 minutes with NumPy on a CPU. The linked studies explain how to move from each check to a model experiment. W22 and W36 add optional CPU experiments in the ARENA checkout. The hand calculations still work on their own.

## W06 · Does the cosine of projected gradients predict forgetting?

<a id="w06"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

You count the rare records in a training run. Now watch what happens **between** them. [Huang et al. (G25), §3.2 and Figure 4](https://arxiv.org/html/2605.29548v1#S3.SS2) separate the gain from seeing a rare task and the decay before it returns.

Our toy encoder can keep one or two directions in three dimensions. A column pointing halfway between a common direction $a$ and the rare direction $r$ must turn away from one to point closer to the other. What if the encoder can spare a column for $a$ alone?

The columns of $U$ are orthonormal. The unit axes are $a,b,r$ in that order. Score the fraction of $r$ captured by the whole encoder as $s(U)=\lVert U^\top r\rVert^2$. For a batch with a symmetric weight matrix $C$, we want to increase $\mathrm{tr}(U^\top C U)$. Its ordinary gradient is $2CU$. Remove the part already in the span of $U$ and take a half step. Return this displacement $D(U,C)$ from `move`, with the same shape as $U$. To restore orthonormal columns, take the thin SVD $U+D=L\Sigma V^\top$ and use $LV^\top$ for the next encoder.

Give every model one rare update $R=rr^\top$, then two common updates $F=\mathrm{diag}(1,1/4,0)$. At the encoder $P$ just after the rare update, compare the two **projected** steps $D(P,R)$ and $D(P,F)$. Their cosine measures agreement of direction, treating each matrix as one long vector. Would you get the same cosine from the ordinary gradients $2RP$ and $2FP$? Check which rows can be nonzero.

**Make a prediction first.** Which models will finish above $s=0.5$? If their projected cosines match, will the drops over **both common updates together** agree to within 0.01?

Fill in `score` and `move` in a fresh Python cell. NumPy on a CPU is enough. Work out the narrow encoder’s rare update by hand before running. Compare your score with the second printed number.

```python
import numpy as np

a, b, r = np.eye(3)
R = np.outer(r, r)
F = np.diag([1.0, 0.25, 0.0])
ar, br = (a + r) / np.sqrt(2), (b + r) / np.sqrt(2)
starts = {
    "narrow": ar[:, None],
    "wide A": np.column_stack((a, br)),
    "wide B": np.column_stack((b, ar)),
}

def score(U):
    raise NotImplementedError()

def move(U, C):
    raise NotImplementedError()

def step(U, C):
    left, _, vt = np.linalg.svd(U + move(U, C), full_matrices=False)
    return left @ vt

def compare(U, common):
    P = step(U, R)
    x, y = move(P, R), move(P, common)
    size = np.linalg.norm(y)
    cosine = np.sum(x * y) / (np.linalg.norm(x) * size)
    Q = step(P, common)
    end = step(Q, common)
    return np.array([score(U), score(P), score(Q), score(end), cosine, size])

print("Encoder    Start     Rare   Common1  Common2  Cosine    Norm")
for name, U in starts.items():
    np.testing.assert_allclose(move(U, np.eye(3)), 0, atol=1e-12)
    np.testing.assert_allclose(score(U), 0.5)
    print(f"{name:7}", *(f"{v:8.4f}" for v in compare(U, F)))
```

The last two columns give the projected cosine and the length of the first common step, both evaluated at $P$.

**Hint.** $UU^\top$ projects onto the stored directions. The no-change test uses $C=I$, where the objective is constant at fixed width. Check that you removed the part in the span **before** taking the SVD.

Keep the gain (second score minus first) and drop (second minus fourth) for each row. Which two rows keep the same mixed column as you change width? Explain what a cosine can miss.

**Transfer.** Stop before rerunning. Swap only the two common weights with `F = np.diag([0.25, 1.0, 0.0])`. Predict all three final scores to two decimal places from the first table. Round once, directly from the displayed values. Then run the loop again to check.

<details><summary>Worked answer and transfer</summary>

```python
def score(U):
    return np.sum((U.T @ r) ** 2)

def move(U, C):
    pull = C @ U
    return pull - U @ (U.T @ pull)
```

For the narrow start, $RU=r/\sqrt{2}$ and its projection is $U/2$. Add the difference to $U$ and you get $(a+3r)/(2\sqrt{2})$. Normalizing gives $(a+3r)/\sqrt{10}$. So the first score of $1/2$ rises to $9/10$. If you got $4/5$, check whether you normalized $U+RU$ and skipped the projection. If you got 1, check whether you kept the factor of two despite the half step.

| Encoder | Start | After rare | Common 1 | Common 2 | Projected cosine | First common norm | Drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Narrow | 0.5000 | 0.9000 | 0.6688 | 0.2449 | −1 | 0.300 | 0.6551 |
| Wide A | 0.5000 | 0.9000 | 0.8508 | 0.7823 | −1 | 0.075 | 0.1177 |
| Wide B | 0.5000 | 0.9000 | 0.6688 | 0.2449 | −1 | 0.300 | 0.6551 |

All gain 0.4. Only wide A finishes above 0.5. Narrow and wide B both mix $a$ with $r$. Giving $b$ its own column leaves that competition untouched. Wide A has a column for $a$, so $r$ competes with the weaker $b$.

**Why does projection change the cosine?** The ordinary gradients have cosine zero. Only row three of $2RP$ can be nonzero, while that row of $2FP$ vanishes. The projected steps point in opposite directions. On the mixed column, the common matrix acts like $c(I-R)$, where $c$ is the weight on its common axis. The other column, if present, already points along an eigenvector and gets zero displacement. Projecting removes the identity term, so $D(U,F)=-cD(U,R)$. The cosine is −1 and divides out the very factor that makes one step four times smaller. The second update starts from a new encoder, so the two-step drops needn’t differ by a factor of four. The larger drop exceeds the gain. Those two encoders end below their starting score.

**Transfer.** Now $a$ has weight $1/4$. The narrow, wide A and wide B final scores are **0.78, 0.24, 0.78**. The wider encoder that won now loses to the narrow one. These are deliberately chosen starting spaces. We haven't shown which spaces training will find.

[Figure 4](https://arxiv.org/pdf/2605.29548v1#page=6) compares gaps between rare batches at matched long-run frequency. It includes a gradient cosine and plots signal adjusted for a random encoder of width $N$ in dimension $d$, $(s-N/d)/(1-N/d)$. Here we match **raw** signal and use one gap. Our three updates illustrate a limitation of the cosine. They don't reproduce the paper's training runs.

For the projected gradient and the nearest orthonormal columns, see Purdue MA 574, [Example 13.10](https://www.math.purdue.edu/~zhan1966/teaching/574/Opt_notes.pdf#page=253) and [Theorem 13.20](https://www.math.purdue.edu/~zhan1966/teaching/574/Opt_notes.pdf#page=259).

</details>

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

### Exercise - discover the pair before deleting it

> Difficulty 🔴🔴🔴🔴⚪ · Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.

After the W22 graph exercise, try finding a pair yourself. A signal box has ten lamps. For platform 6, lamp 6 starts at one, the others at zero. Each reading gets independent Gaussian noise with standard deviation 0.22. Train a 32-neuron ReLU classifier on 1,200 readings to predict platform number. Three neurons get marked on each of 1,000 separate discovery prompts. Mark the three largest $|h_j\,\partial\log p(\hat y)/\partial h_j|$, where $h_j$ is a neuron activation and $\hat y$ is the winning platform. A neuron that's loud but barely affects that probability can miss the cut.

**Make a prediction first:** When we turn up the lamp noise, will deleting the chosen pair hurt more or less? Will keeping the pair still be enough to recover the original predictions?

From a Python notebook at the root of your ARENA checkout, implement both operations below with NumPy. The offline CPU lab supplies the training, gradients and plotting. Omit `plot` for text only. Each function gets a small test before discovery.

- `graph(top)` receives a Boolean matrix of shape `[prompts, neurons]`. Return two square matrices. The first counts joint appearances, including individual counts on the diagonal. The second applies the fixed-marginal score above to every distinct pair, using the actual prompt count. Set this score to zero on the diagonal and wherever the variance vanishes.
- `masks(pair, background)` takes two disjoint Boolean vectors. Return three Boolean **keep** masks in order. Delete the pair alone. Retain the pair plus background. Retain background alone. Background means neurons among the top three on more than 20% of discovery prompts.

```python
import numpy as np
from research_track.labs import feature_controls as lab

def graph(top):
    raise NotImplementedError()

def masks(pair, background):
    raise NotImplementedError()

focus, kl = lab.pairs(graph, masks, plot="pairs.png")
```

**Hint.** What will the dot product of two Boolean columns return when they meet three times? Could your chosen dtype count a neuron that appeared on all 1,000 prompts?

Freeze the highest-scoring pair outside the background with at least ten meetings and a score of at least two. The lab matches a disjoint pair in the same layer by minimizing squared differences in the two top-three frequencies and mean attributions, each measure scaled by its discovery maximum. Record the match quality. Focus on the most common true platform among the nominated pair's joint appearances. For **both** pairs, apply all three KL thresholds to each fresh prompt separately. Report successes on the focus platform and on all 800 prompts. Repeat on the same lamps with noise multiplied by $0.42/0.22$.

**Try it yourself.** Repeat with `seed=29`, which retrains the network and redraws every panel. Would you keep the same rule for promoting a high-scoring edge to a causal claim?

<details><summary>Worked answer and transfer</summary>

`u,v` passes with $\mu=0.8$ and $z\approx3.00$; the one-off pair has $z\approx4.36$ and fails the support rule. `p,q` has the largest raw count and only $z\approx0.73$. The chosen pair gives KL `0.832, 0.007, 1.050`; the matched pair gives `0.007, 0.666` and fails both pair tests. A high count alone would nominate the wrong group. Transfer to a second prompt where layer deletion gives `q=0.75` while the pair outcomes stay the same. The layer-deletion check now fails. The weaker change after deleting all candidates suggests checking whether removing other units offsets the pair's effect. Report the first result for the tested layers and prompt. Repeat the matched interventions on fresh prompts before making a broader claim.

**Worked experiment.** From the checkout, run
`python -m research_track.labs.feature_controls pairs --plot pairs.png`.

```python
def graph(top):
    n = len(top)
    hits = top.astype(int)
    joint = hits.T @ hits
    p = hits.mean(axis=0)
    expected = n * np.outer(p, p)
    var = expected * np.outer(1 - p, 1 - p) * n / (n - 1)
    z = np.divide(joint - expected, np.sqrt(var), out=np.zeros_like(var), where=var > 0)
    np.fill_diagonal(z, 0)
    return joint, z

def masks(pair, background):
    return ~pair, background | pair, background
```

At seed 22 neurons 2 and 5 meet 101 times ($z=28.62$). Their top-three frequencies are 10.4% and 11.7%, against 10.2% and 11.4% for neurons 31 and 4. Mean attributions are 0.0100 and 0.0140 against 0.0108 and 0.0137. No neuron crosses the background threshold. The discovery prompts nominate platform 9.

| Noise | Pair | Mean KL on platform 9, delete / retain / layer (nats) | Pass on platform 9 | Pass overall |
|---|---|---|---:|---:|
| 0.22 | Chosen | 1.734 / 0.077 / 1.995 | 74/80 | 74/800 |
| 0.22 | Matched | 0.003 / 2.020 / 1.995 | 0/80 | 0/800 |
| 0.42 | Chosen | 1.854 / 0.788 / 1.711 | 38/80 | 43/800 |
| 0.42 | Matched | 0.043 / 1.705 / 1.711 | 0/80 | 4/800 |

Look at the lower right of the plot. Deletion hurts and retention works there, but a dot still needs the layer check. On the same 80 platform 9 prompts, mean deletion damage **grows** with noise while the number passing retention alone drops from 74 to 40. Of those 40, only 38 pass all three checks. Across all 800 prompts, the clean classifier falls from 792 to 628 correct. We're measuring preservation of its predictions, including mistakes. The match controls average activity and attribution imperfectly and can specialize in a different platform.

At seed 29 a still higher score ($z=29.13$) leads to just 2/80 passes on the new focus platform at the lower noise. This changed case was chosen to show a failure. The two seeds give no estimate of its frequency.

Compare [§3, equations 1–4 and Figure 2](https://arxiv.org/html/2611.23112v1#S3). The paper discovers communities with Leiden across layers in Llama-3.1-8B and tests prompts with an attributed member. Here we test one edge in a single hidden layer and keep every prompt in the overall denominator. The graph proposes an intervention. Its score alone cannot certify the outcome.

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

**Make a prediction first:** which change makes the old probe silent, and which change makes the sorter independent of the badge? With `x=1`, calculate the old probe's absolute score and the signed margin change $m(x,+1)-m(x,-1)$ for every version. Then change `x` from `+1` to `−1` at fixed `z` as a positive control for sensitivity to task evidence. Goodfire distinguishes penalizing expression from penalizing reliance and checks whether internal signals still support monitoring after training. This is a linear analogue of those distinctions. [Mechanistic shaping, §2](https://arxiv.org/abs/2611.07071)

<details><summary>Worked answer and transfer</summary>

The probe magnitudes are `1, 1, 0`. The badge margin shifts are `4, 0, 4`. With `x=1`, the first and third models flip decisions across badge twins. Changing task evidence from `+1` to `−1` lowers the margin by two logits in all three. Declaring success because the old probe went silent would select the moved badge and miss the live shortcut. For transfer, read coordinate three on fresh badge twins. It recovers the moved signal but does not measure use by itself. Patch the coordinate at fixed `x` to test use. An equally silent sorter with margin fixed at zero would also fail the task-evidence control.

</details>

## W36 · Amplify a checkpoint difference without measuring prevalence

<a id="w36"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 8 minutes

Two checkpoints share a vocabulary. On one prefix before the first label, the ordinary probabilities for `plain`, `marked`, and `striped` change from `(0.75, 0.20, 0.05)` to `(0.70, 0.20, 0.10)`. Amplify that difference with unit strength. Adding the logit difference to the newer logits gives unnormalized weights $w_i = p_{\mathrm{new},i}(p_{\mathrm{new},i}/p_{\mathrm{old},i})$. Divide each by $\sum_i w_i$.

**Make a prediction first:** `marked` has the same original probability in each checkpoint. Will it still have probability 0.20 after normalization? Calculate both checkpoint controls: compare the newer model against itself and set the amplification strength to zero. Goodfire recomputes logits at each step from both checkpoints on the same growing prefix. [Model diff amplification, method](https://www.goodfire.com/research/model-diff-amplification)

### Exercise - which rare two-word label should you check?

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.

A parcel gets two tokens, first `plain`, `marked` or `striped`, then `inspect`, `ship` or `rush`. Two versions of a predictor learn from separate invented counts on two packing lines, A and B. Each adds one pseudocount to every label–action cell, then normalizes each line's table. A prompt giving a 10% chance of B uses a 90:10 mixture of the two tables. We'll enumerate all nine outcomes, so a rare continuation never has to turn up by luck.

**Make a prediction first:** If amplification surfaces a sequence on A-heavy prompts, will its ordinary probability rise between versions on B-heavy prompts too? Would amplifying the distribution over all nine complete sequences give the same answer as sampling one token at a time?

In a notebook at the root of your ARENA checkout, implement `joint`. Each input contains strictly positive probabilities of shape `[prompts, labels, actions]`, summing to one per prompt. Return the amplified joint with the same shape. First marginalize out the action. At each step take a softmax of
$\log p_{\mathrm{new}}+\alpha(\log p_{\mathrm{new}}-\log p_{\mathrm{old}})$
over that step's vocabulary. For the second token, compute both models' probabilities conditional on **the same first token**. Multiply the two steps' probabilities along each path. The lab supplies `lab.softmax`, which normalizes the last axis.

```python
import numpy as np
from research_track.labs import feature_controls as lab

def joint(old, new, alpha):
    raise NotImplementedError()

event, rates = lab.amplify(joint, plot="amplify.png")
```

**Hint.** Suppose both models choose the first label half the time, but disagree sharply about its continuations. Can normalizing at the second step change that first marginal?

On 64 discovery prompts with B probabilities uniform from 0.05 to 0.25, select the sequence with the largest mean gain from ordinary new to amplified new at strength two. Freeze that choice for 64 fresh prompts from the same range and 64 from 0.75 to 0.95. The lab checks zero strength and a self-comparison, then shows two tempting alternatives at strength two. One amplifies only the first decision. The other normalizes a single time over all paths.

**Try it yourself.** Change `seed` to redraw prompts. Which values would you use to estimate ordinary prevalence on each line mixture? Explain why that decision is independent of which sequence you happened to discover. If the old and new rates look tied, compare the unrounded values in `rates["B-heavy"][:2]`.

<details><summary>Worked answer and transfer</summary>

Weights are about `(0.6533, 0.2000, 0.2000)` and the amplified probabilities are `(0.6203, 0.1899, 0.1899)`. Both controls return `(0.70,0.20,0.10)`. Treating the 18.99% amplified probability as the newer model's ordinary rate would overstate this prefix's 10% rate. For transfer, use `striped` as a discovery label, choose fresh prompts before running, and count the event in ordinary decoding at each checkpoint. Match temperature and other decoding settings between checkpoints. Zero hits is a finite-sample result. If the ordinary checkpoint difference fails to persist, keep the amplification result as a lead rather than an estimate of frequency.

**Worked experiment.** You can also run the NumPy reference with
`python -m research_track.labs.feature_controls amplify --plot amplify.png`. Omit `--plot amplify.png` for text only.

```python
def joint(old, new, alpha):
    def adjust(before, after):
        return lab.softmax(np.log(after) + alpha * (np.log(after) - np.log(before)))

    a, b = old.sum(axis=2), new.sum(axis=2)
    first = adjust(a, b)
    second = adjust(old / a[..., None], new / b[..., None])
    return first[..., None] * second
```

Seed 36 nominates `striped → rush`. On fresh A-heavy prompts the ordinary rate rises from 0.27% to 1.90%. At strength two it reaches 20.62%. Changing only the first decision gives 5.32%. Global normalization gives 44.73% because a label with sharply changed continuations can acquire extra first-token mass. A simple diagnostic is to sum the returned table over actions. You must recover the first-step amplified distribution.

On B-heavy prompts the ordinary old and new rates are 0.62% and 0.59%. The order reverses even though amplification at strength four still lifts the event to 0.71%. Compare the ordinary columns on fresh prompts and report the prompt mixture. These are averages of exact sequence probabilities for two count models, with variation from the sampled prompts. A changed seed keeps the same trained tables.

**Where should the ordinary rates tie?** In `lab.stock_models`, line A adds 20 instances of this event and B loses four. Each model sees 1,000 records per line plus nine pseudocounts. At B probability $r$ the ordinary change is therefore $[20(1-r)-4r]/1009$. It crosses zero at $r=5/6$. The fresh B-heavy prompts average about 0.844 at this seed, just beyond the crossing. Test this by calling `lab.stock_models(np.array([0, 5/6, 0.9, 1]))` and comparing the last cell of each table.

For a case close to that boundary, try `seed=39`. The two ordinary B-heavy rates both print as 0.61%. The mean chance of B is about 0.83267, so the new rate is slightly higher. We picked this seed to illustrate rounding. It tells you nothing about how often the sign changes.

Compare the equation and the next-token loop under [Our method, Model diff amplification](https://www.goodfire.com/research/model-diff-amplification). Here all paths fit in memory. An open language model follow-up would sample from identical prefixes at each step, then verify the frozen candidate on untouched prompts with **ordinary** decoding from each checkpoint. Lock temperature and scoring before verification. A failure to transfer still belongs in the comparison.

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
