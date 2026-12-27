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

**Make a prediction first:** will ranking by raw count pick the same pair as the fixed thresholds? Calculate the expected joint count $\mu = n_1 n_2 / 20$. Under a permutation of prompt membership holding both counts fixed, use $\sigma^2 = n_2(n_1/20)(1-n_1/20)(20-n_2)/19$ and score $(c-\mu)/\sigma$, where $c$ is the observed count. Use this score to rank candidates.

Does a larger score mean a rarer overlap? Take `u,v` and `a,b` as preselected pairs. Fix the first neuron's prompts and choose the second's uniformly without replacement, keeping its count fixed. What fraction of choices give **at least** the observed overlap? For `v`, count exactly three and exactly four separately.

On a fresh prompt, the clean binary output probability is `p=0.8`. Deleting the chosen pair gives `q=0.20`, retaining only that pair among candidates gives `q=0.75`, and deleting all candidates in the tested layers gives `q=0.15`. A frequency- and layer-matched pair gives `q=0.75` on deletion and `q=0.25` on retention.
Keep attention and all units outside the candidate set fixed. Compute $D_{\mathrm{KL}}(p\|q)=p\log(p/q)+(1-p)\log((1-p)/(1-q))$. Require deletion and layer deletion `≥0.7` nats and retention `≤0.2`. Which pair passes?
The paper discovers communities with standardized co-occurrence and compares all three interventions with clean predictions. [Neuron communities, §3](https://arxiv.org/html/2611.23112v1#S3)

### Exercise - discover the pair before deleting it

> Difficulty 🔴🔴🔴🔴⚪ · Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.

A signal box has ten lamps. For platform 6, lamp 6 starts at one, the others at zero. Each reading gets independent Gaussian noise with standard deviation 0.22. The lab trains a 32-neuron ReLU classifier on 1,200 readings to predict platform number.
On each of 1,000 separate discovery prompts it marks the three largest $|h_j\,\partial\log p(\hat y)/\partial h_j|$, where $h_j$ is a neuron activation and $\hat y$ is the winning platform. A loud neuron that barely affects that probability can miss the cut.

**Make a prediction first:** take the most common true platform among the chosen pair’s joint appearances as your focus. As noise rises, will mean deletion KL grow or shrink on that platform? Will more or fewer prompts pass retention alone?

From a Python notebook at the root of your ARENA checkout, implement both operations below with NumPy. The offline CPU lab supplies the training, gradients and plotting. Omit `plot` for text only. Each function gets a small test before discovery.

- `graph(top)` receives a Boolean matrix of shape `[prompts, neurons]` with at least two prompts. Return two square matrices. The first counts joint appearances, including individual counts on the diagonal. The second applies the fixed-marginal score above using the actual prompt count. Set it to zero on the diagonal and wherever the variance vanishes.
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

Freeze the highest-scoring pair outside the background with at least ten meetings and a score of at least two. The lab matches a disjoint pair in the same layer by minimizing squared differences in the two top-three frequencies and mean attributions, each scaled by its discovery maximum. Compare the printed values.
For **both** pairs, count prompts passing all three KL tests on the focus platform and across all 800 fresh prompts. Repeat with the same noise draws scaled by $0.42/0.22$. At each noise level, compare the unedited and edited ten-way distributions on the same input.
`focus` is a Boolean row mask. Each row of `kl[noise, "Edge"]` or `kl[noise, "Match"]` gives deletion, retention and layer deletion KL in that order.

**Try it yourself.** Repeat with `seed=29`, which retrains the network and redraws every panel. Would you keep the same rule for promoting a high-scoring edge to a causal claim?

<details><summary>Worked answer and transfer</summary>

`u,v` passes with $\mu=0.8$ and $z\approx3.00$. The one-off pair has $z\approx4.36$ and fails the support rule. `p,q` has the largest raw count and only $z\approx0.73$.

Of $\binom{20}{4}=4845$ possible prompt sets for `v`, $4\times16$ meet `u` exactly three times. Choose which of the four to miss, then one of the other 16 to include. One set meets `u` four times. That gives $65/4845\approx1.34\%$. For `b`, just one prompt matches `a`, giving $1/20=5\%$. The larger $z$ goes with an overlap that's **more common** under the shuffle.

Each tail probability applies to one pair chosen in advance. A search over the whole graph gives you many chances for a coincidence. We used Fisher's one-sided exact test from [UChicago STAT 226, Lecture 7](https://www.stat.uchicago.edu/~yibi/teaching/stat226/2023/L07.pdf#page=11) on our toy neuron counts.

The chosen pair passes with KL `0.832, 0.007, 1.050`. The match gives `0.007, 0.666, 1.050` and fails both pair tests. Raw count would nominate `p,q`. We haven't tested its effect.

Suppose layer deletion gives `q=0.75` on a second prompt with all other probabilities unchanged. Its KL is now `0.007`, so the layer check fails. Removing other units may offset the pair's effect.
Keep the first claim local to that prompt and those layers. Repeat the matched interventions before generalizing.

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

At seed 22 neurons 2 and 5 meet 101 times ($z=28.62$). Their top-three frequencies are 10.4% and 11.7%, against 10.2% and 11.4% for neurons 31 and 4. Mean attributions are 0.0100 and 0.0140 against 0.0108 and 0.0137. Despite the close match, 31 and 4 never appear in the top three together. The background is empty. The focus is platform 9.

| Noise | Pair | Mean KL on platform 9, delete / retain / layer (nats) | Pass on platform 9 | Pass overall |
|---|---|---|---:|---:|
| 0.22 | Chosen | 1.734 / 0.077 / 1.995 | 74/80 | 74/800 |
| 0.22 | Matched | 0.003 / 2.020 / 1.995 | 0/80 | 0/800 |
| 0.42 | Chosen | 1.854 / 0.788 / 1.711 | 38/80 | 43/800 |
| 0.42 | Matched | 0.043 / 1.705 / 1.711 | 0/80 | 4/800 |

Dots below the horizontal line and right of the vertical line pass retention and deletion. On platform 9 mean deletion KL **grows** with noise even as fewer prompts pass deletion (78 down to 62). Retention passes fall from 74 to 40. Two of those 40 fail deletion. The other 38 also pass the layer check.
The unedited classifier falls from 792 to 628 correct out of 800. KL measures how closely we preserve its predictions, including mistakes.

At seed 29 neurons 12 and 25 score even higher ($z=29.13$). With neuron 9 in the background, they pass on 2/80 then 8/80 on platform 8, and 2/800 then 12/800 overall. Their match never passes. We chose this seed to show a failure. The two seeds give no estimate of its frequency.

Compare [§3, equations 1–4 and Figure 2](https://arxiv.org/html/2611.23112v1#S3). The paper discovers communities with Leiden across layers in Llama-3.1-8B and tests prompts with an attributed member. Here we test one edge in a single hidden layer and keep every prompt in the overall denominator. Keep the three checks. The score nominates a pair to test.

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

**Make a prediction first:** which change makes the old probe silent, and which makes the sorter independent of the badge? With `x=1`, calculate the old probe's absolute score and the signed margin change $\Delta(x)=m(x,+1)-m(x,-1)$ for every version. Then change `x` from `+1` to `−1` at fixed `z`. As a positive control, does the margin respond to task evidence?
Goodfire distinguishes penalizing expression from penalizing reliance and checks whether internal signals still support monitoring after training. This is a linear analogue of those distinctions. [Mechanistic shaping, §2](https://arxiv.org/abs/2611.07071)

Keep the moved state $h=(x,0,z)$ and give it a nonlinear reader $m=h_1(1+ah_3)$. Try $a=2$ and $a=1/2$. For each strength, how often does the decision flip between opposite badges at fixed $x$? Since the badge changes by two, set $d(x)=\Delta(x)/2$. Average $\Delta(x)$ and $d(x)^2$ over the two equally likely values of $x$.

<details><summary>Worked answer and transfer</summary>

The probe magnitudes are `1, 1, 0`. The badge margin shifts are `4, 0, 4`. At `x=1`, changing the badge flips the first and third sorters' decisions. Changing task evidence lowers all three margins by two, but only the changed reader switches decisions.
A silent probe would miss the moved shortcut. Read coordinate three on fresh badge twins to recover the moved signal. To test use, patch that coordinate from −1 to +1 at fixed `x`. The moved sorter's margin rises by four. A sorter with a constant zero margin would fail the task-evidence control.

For the nonlinear reader, the shifts $2a,-2a$ average to zero at either strength. At $a=2$, the margins $3x,-x$ give 2/2 flips. At $a=1/2$, $1.5x,0.5x$ give 0/2. Both the probe and the flip count miss that smaller change. Squaring $d(x)=ax$ gives a mean of $a^2$, hence $4$ and $1/4$.

Our badge example uses $L^2$ influence from [MIT 18.218, Lecture 4, Definitions 2.1–2.2](https://ocw.mit.edu/courses/18-218-topics-in-combinatorics-analysis-of-boolean-functions-spring-2021/mit18_218s21_lec4.pdf#page=2).
At fixed $x$, the margin is affine in $h_3$, so $d(x)=\partial m/\partial h_3$. Averaging its square gives Goodfire’s penalty (§1, Eq. 4) with gradient attribution along coordinate three.

</details>

## W36 · Amplify a checkpoint difference without measuring prevalence

<a id="w36"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 8 minutes

Two checkpoints share a vocabulary. On one prefix before the first label, the ordinary probabilities for `plain`, `marked`, and `striped` change from `(0.75, 0.20, 0.05)` to `(0.70, 0.20, 0.10)`.
Amplify that difference with unit strength. Adding the logit difference to the newer logits gives unnormalized weights $w_i = p_{\mathrm{new},i}(p_{\mathrm{new},i}/p_{\mathrm{old},i})$. Divide each by $\sum_i w_i$.

**Make a prediction first:** `marked` has the same original probability in each checkpoint. Will it still have probability 0.20 after normalization? As controls, compare new against itself, then new against old at zero strength.
Goodfire recomputes logits at each step from both checkpoints on the same growing prefix. [Model diff amplification, method](https://www.goodfire.com/research/model-diff-amplification)

### Exercise - which rare two-word label should you check?

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.

A parcel gets two tokens, first `plain`, `marked` or `striped`, then `inspect`, `ship` or `rush`. Two versions of a predictor learn from separate invented counts on two packing lines, A and B. Each adds one pseudocount to every label–action cell, then normalizes each line's table.
A 10% chance of B gives a 90:10 mixture of the two tables. We'll enumerate all nine outcomes, including rare continuations.

**Make a prediction first:** If amplification surfaces a sequence on A-heavy prompts, will its ordinary probability rise between versions on B-heavy prompts too? Would amplifying the distribution over all nine complete sequences give the same answer as sampling one token at a time?

In a notebook at the root of your ARENA checkout, implement `joint`. `old` and `new` contain positive probabilities of shape `[prompts, labels, actions]`, summing to one per prompt. Return the amplified joint with the same shape. First marginalize out the action. At each step take a softmax of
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

The lab draws 64 discovery prompts with B probabilities uniform from 0.05 to 0.25. It selects the sequence with the largest mean gain from ordinary new to amplified new at strength two, then freezes that choice for 64 fresh prompts from the same range and 64 from 0.75 to 0.95.
It checks zero strength and a self-comparison, then shows two alternatives at strength two. One amplifies only the first decision. The other normalizes a single time over all paths.

**Check the first token.** Both checkpoints use label probabilities `(0.70, 0.20, 0.10)` and uniform actions, except the new checkpoint uses $(1/6,1/6,2/3)$ after `striped`. At unit strength compare the `striped` probability under per-token and whole-string normalization. When would their label distributions match?
Try summing the unnormalized whole-string weights over actions for each label. What would have to cancel?

**Try it yourself.** Rerun `lab.amplify` with `seed=42` to redraw prompts. Which values would you use to estimate ordinary prevalence on each line mixture? Explain why that decision is independent of which sequence you happened to discover. If the old and new rates look tied, compare the unrounded values in `rates["B-heavy"][:2]`.

<details><summary>Worked answer and transfer</summary>

The weights $(49,15,15)/75$ sum to $79/75$. Normalizing gives `(0.6203, 0.1899, 0.1899)`.
The amplified 18.99% is below the newer model's 20% for `marked` and above its 10% for `striped`. Both controls return `(0.70,0.20,0.10)` because the logit difference vanishes or gets multiplied by zero.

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

Seed 36 nominates `striped → rush`. On fresh A-heavy prompts the ordinary rate rises from 0.27% to 1.90%. At strength two it reaches 20.62%. Changing only the first decision gives 5.32%. Global normalization gives 44.73% because a label with sharply changed continuations can acquire extra first-token mass.
Summing your table over actions should recover the first-step amplified distribution.

On B-heavy prompts the ordinary old and new rates are 0.62% and 0.59%. The order reverses even though amplification at strength four still lifts the event to 0.71%. With `seed=42` the same sequence wins, and the ordinary B-heavy rates are 0.62% and 0.57%.
For any winner, use the ordinary old and new columns on fresh prompts. Amplification changes the distribution. Report the mixture because these rates average exact probabilities over sampled prompts. Changing seeds leaves the trained tables fixed.

**Where should the ordinary rates tie?** In `lab.stock_models`, line A adds 20 instances of this event and B loses four. Each model sees 1,000 records per line plus nine pseudocounts. At B probability $r$ the ordinary change is therefore $[20(1-r)-4r]/1009$. It crosses zero at $r=5/6$.
At seed 36, the fresh B-heavy prompts average about 0.844. Check the crossing by calling `lab.stock_models(np.array([0, 5/6, 0.9, 1]))` and comparing the last cell of each table.

At `seed=39` both ordinary B-heavy rates print as 0.61%. The mean chance of B is about 0.83267, so the new rate is slightly higher. We chose this seed to illustrate rounding. It tells you nothing about how often the sign changes.

**Check the first token.** Here the checkpoints agree on labels. Each conditional action distribution sums to one, so per-token normalization preserves those label probabilities.
For a given label, call its new and old action distributions $p$ and $q$. At unit strength each whole string has weight $p_i^2/q_i$ times the label probability. Summing over actions multiplies that label's weight by $\sum_i q_i R_i^2$ where $R_i=p_i/q_i$.
Under $q$ the mean ratio is $\sum_i q_iR_i=\sum_i p_i=1$, so this multiplier equals $1+\operatorname{Var}_q(R)$.

After `striped`, $R=(1/2,1/2,2)$ gives a multiplier $(1/4+1/4+4)/3=3/2$. The others get 1. Global normalization gives $0.15/(0.90+0.15)=1/7$ versus $1/10$ token by token. The label distributions agree exactly when all multipliers match. Make the same change after every label and the common $3/2$ cancels.

[ETH Zürich 401-3382-25L, lecture 2, Remark 4, PDF p. 9](https://metaphor.ethz.ch/x/2025/fs/401-3382-25L/lec/Week03-04.pdf#page=9) expresses chi-squared divergence as this variance. The sampler check is ours.

Compare the equation and the next-token loop under [Our method, Model diff amplification](https://www.goodfire.com/research/model-diff-amplification). Here all paths fit in memory. In a language model, score the same growing prefix with both checkpoints to discover a candidate.
Freeze the candidate and scoring rule. Count hits on untouched prompts with **ordinary** decoding at each checkpoint. Match temperature and other decoding settings. Zero hits is a finite-sample result. Report failures to transfer too.

</details>

## W42 · Let the coda compute something

<a id="w42"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 5 minutes

Read one scalar coordinate from a two-position prefix in a toy loop. The early states are `[+2,0]` and `[−2,0]`. Both have the same last state. A direct last-position readout simply returns its value. A toy coda gives both positions equal attention weights and adds their average to the last state before that readout. A pooled-prefix reader returns their mean directly.

**Make a prediction first:** can the coda predict different answers if the direct readout sees the same last-position state? Compute all three readers' scores and then swap only the earlier state between the two prefixes. Keep two input positions and replace each earlier state's value with zero for a separate control.

Goodfire applies the Inkling coda to every prefix position's hidden state because the last block contains sequential attention. [Inkling 2 Mini, decoding loops](https://www.goodfire.com/research/interpreting-inkling-2-mini)

**Change the last state.** For states $(x,y)$, let the coda add a weighted average to $y$. Give $x$ weight $w=1/2+y/4$ and $y$ weight $1-w$. At $y=+1$ and then $y=-1$, how much does changing $x$ from $-2$ to $+2$ add to the score? Can a rival that keeps $y$, pools equally to get $m=(x+y)/2$ and returns $y+m+y(m-y)/2$ match all four scores?

<details><summary>Worked answer and transfer</summary>

The direct reader scores zero on both cases. The coda and pooled reader both give +1 and −1 and exchange scores when the earlier states swap. Both give zero when you set the earlier states to zero. Access to the prefix suffices to account for the difference from the direct reader.

The swap adds $4w$, giving 3 and 1. The effect depends on $y$, an interaction of $3-1=2$. Since $m-y=(x-y)/2$, the rival scores $y+m+y(x-y)/4=y+wx+(1-w)y$ too. It creates the same interaction after pooling.

To tell them apart, set both readers' mixing weights to $(1/2,1/2)$ and leave the rest of each computation fixed. The coda's swap effects become `2, 2`. The rival already pools equally, so its effects stay at `3, 1`.

For transfer, compare the coda with a pooled reader fitted on the same training prefixes. At evaluation, hold each reader fixed and swap earlier positions while retaining last-position activations. Include same-answer donors to measure disruptions from incompatible prefixes.

[MIT 9.13, Lecture 7, slide 13](https://ocw.mit.edu/courses/9-13-the-human-brain-spring-2019/6341a55ee446e3497c15810bdd0c9b2a_MIT9_13S19_L07.pdf#page=13) compares two differences to detect an interaction. The two readers are our example.

</details>

## W43 · Resample a prefix to check whether an answer is settled

<a id="w43"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵🔵 · 8 minutes

A saved trace gives B, although A is the correct answer. At prefix lengths 20, 40 and 60, a probe assigns 0.90 to B in that saved trace. From each frozen prefix, draw 20 independent free continuations. The counts ending in B are `16, 6, 16`. Every other draw ends in A. An early-answer prompt at length 40 also emits B.

**Make a prediction first:** would sampling only lengths 20 and 60 tell the same story as sampling all three? At each prefix, use the free continuations to calculate the rate $p$ of reproducing the saved answer, objective accuracy and binary entropy $-p\log_2 p-(1-p)\log_2(1-p)$. Treat the early-answer prompt as a separate intervention.

Reasoning Theater trains readers of the model's emitted answer and separately tests forced answers. Forking Fast studies independent continuations and the error of cheaper approximations. [Reasoning Theater, §3](https://arxiv.org/html/2603.05488v1#S3) · [Forking Fast, §2–3](https://arxiv.org/html/2608.19611v1#S2)

**What if the rates were exact?** Treat the first two B rates as exact under one free sampling rule. Every continuation from length 20 reaches one of two length-40 prefixes. What's the largest possible probability of reaching the saved prefix?

At that limit, do the saved branch's entropy and the probability-weighted mean of both branches' entropies move in the same direction from length 20?

<details><summary>Worked answer and transfer</summary>

The saved-answer rates are `0.80, 0.30, 0.80`, accuracy is `0.20, 0.70, 0.20`, and entropy is about `0.722, 0.881, 0.722` bits. The endpoints miss the observed reversal. The middle estimate is uncertain. At a true B rate of 0.5, the chance of six or fewer B answers in 20 independent draws is about 0.058.

The forced answer at 40 is wrong, while 14 of the 20 free continuations are correct. One high probe score cannot establish commitment.

With exact rates, 20% of paths end in A. On the saved branch, 70% do. If that branch has probability $q$, then $0.70q\le 0.20$, so $q\le 2/7$. Equality holds when the other branch always gives B.

Entropy rises from 0.722 to 0.881 bits on the saved branch. The other branch has zero entropy, so the average falls to $(2/7)(0.881)+(5/7)(0)\approx 0.252$ bits.

For transfer, take many draws at fixed prefixes on untouched questions. Check how much skipping lengths or smoothing the rates changes the estimates. Group prefixes and continuations by question when estimating uncertainty across questions. All 60 draws here concern one question.

[Duke ECE 587, Lecture 3, slide 19](https://www2.isye.gatech.edu/~yxie77/ece587/Lecture3.pdf#page=20) explains why conditioning reduces entropy on average. The two branches are our example.

</details>

## W49 · Steer hue beyond the fitting example

<a id="w49"></a>

> Difficulty 🔴🔴⚪⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 8 minutes

In a toy visual representation `(u,v,s)`, hue is `atan2(v,u)` converted to degrees. Shape is the sign of `s`.
Fit a `+90°` edit on `(1,0,+1)` with target `(0,1,+1)`. Compare translation by `(-1,1,0)` with rotation $(u,v,s)\mapsto(-v,u,s)$. Transfer both to the unseen hue–shape combination `(-1,0,-1)`. Include a norm-matched control that moves only the shape coordinate by $+\sqrt{2}$.

**Make a prediction first:** all three edits have displacement norm $\sqrt{2}$ at the new point. Do they all change hue, and do they preserve shape? Compute angular error by wrapping `predicted−target` to `[−180°,180°)` and taking its absolute value.

Try a mirror that swaps the first two coordinates, $(u,v,s)\mapsto(v,u,s)$. Does it match the rotation on both inputs? Why? From `(-1,0,-1)`, compare two rotations with two swaps. Which gives you a half-turn?

Goodfire studies how outputs change along fitted paths and how vision features respond to rotating curves. Here we know the hue circle. [Manifold Steering, §3–4](https://arxiv.org/html/2605.05115v1#S3) · [Block-sparse vision](https://www.goodfire.com/research/bsf-vision)

<details><summary>Worked answer and transfer</summary>

The desired hue is 270°. The rotation gets `(0,−1,−1)` with zero angular error. Translation gets `(-2,1,-1)`, about 153.43°, an error of 116.57°. Both preserve shape. The shape-only shift leaves hue at 180°, an error of 90°, and flips shape since $-1+\sqrt{2}>0$. Matching a recolor on the fitting image alone would miss translation's failure.

The mirror passes both examples. The new input is the negative of the fitting input, so **any linear map** that fits the first pair gets the second for free because $T(-x)=-T(x)$. Adding a fixed nonzero shift breaks that identity.

The second step tests a new direction. From `(0,−1,−1)` the rotation reaches `(1,0,−1)`. The second swap undoes the first, leaving you 180° off. Every step still has length $\sqrt{2}$ and preserves radius and shape.

Compare two successive edits with a real 180° recolor of a held-out shape. Score the model's downstream hue answer and shape answer separately. An edit that moves an auxiliary circular readout while the answer and real recolor disagree fails the intended behavioral test.

[University of Toronto MAT301, Week 1, p. 17](https://www.math.toronto.edu/burbulla/lecturenotes301/Week1.pdf#page=17) supplies the quarter-turn and reflection matrices. The two-step hue test is ours.

</details>

## W51 · Sparsify queries and keys after checking a symmetry

<a id="w51"></a>

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵⚪ · 10 minutes

The query `(2,1)` sees two keys, `(2,1)` and `(0.5,3)`, with no positional bias. Compare the original basis with a 45° clockwise rotation $Q(a,b)=((a+b)/\sqrt{2},(-a+b)/\sqrt{2})$.

**Make a prediction first:** If each vector keeps only its largest coordinate in magnitude, will the dense winner still win in both bases?

Compute $s_i=q^\top k_i/\sqrt{2}$ and the first key's attention mass $1/(1+\exp(s_2-s_1))$. Rotate all three vectors by $Q$ and recheck the dense scores. In each basis, zero each vector's smaller-magnitude entry in place. Keep the other entry's sign and index and recompute attention with the same $\sqrt{2}$ denominator.

The source starts with a construction that preserves query–key dot products before introducing sparsity and learning the replacements. The mask here is a toy intervention. [Neuron-based attention, symmetry and training](https://www.goodfire.com/research/neuron-based-attention-might-just-work)

**Transfer.** Stay in the original basis. Add a visible key $(-1,1/2)$ and normalize $e^{s_i}$ over all three keys to get the dense row $p$ and masked row $r$. Each key carries a scalar value $v_i\in[-1,1]$, fixed across runs. How far apart can the outputs $p^\top v$ and $r^\top v$ get? Find values that attain your bound.

<details><summary>Worked answer and transfer</summary>

Before dividing by $\sqrt{2}$, the dense scores are `(5,4)` in both bases. After masking they are `(4,0)` in the original basis and `(4.5,5.25)` in the rotated basis. The corresponding first-key masses are about `0.670, 0.944, 0.370`.

The dense scores match because $(Qq)^\top(Qk)=q^\top k$. Only the rotated mask switches the winner. Originally the query and second key keep different axes. After rotation they keep $3/\sqrt{2}$ and $3.5/\sqrt{2}$ on the same axis, giving $5.25$.

**Transfer.** The unscaled scores are $(5,4,-1.5)$ and $(4,0,-2)$. All three keys keep their ranks. The rows are approximately $p=(0.665,0.328,0.007)$ and $r=(0.932,0.055,0.013)$.

Each term $(r_i-p_i)v_i$ contributes at most $|r_i-p_i|$ in magnitude. Choose $v=(1,-1,1)$ to make all three contributions positive. The output rises from 0.344 to 0.890, attaining the bound $\sum_i|r_i-p_i|\approx0.546$, twice the **total variation distance**. Negating $v$ gives the same gap. With identical values on every key the output stays fixed.

[Yale CPSC 4690, Lemma 10.2.2](https://arxiv.org/html/2003.01902v5#:~:text=translate%20a%20bound%20on%20total%20variation) bounds changes in expectations. The attention rows and values are our example.

In a real model, check that dense scores still match with position information included before interpreting a masked gap.

</details>
