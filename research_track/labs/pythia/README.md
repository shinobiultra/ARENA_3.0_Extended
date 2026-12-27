# Which word follows “room” this time?

```text
 flower sky room cake city cup song bell stone bread boat chair window park snow hand room
 flower sky boat cake city cup song bell stone bread room chair window park snow hand room
```

If the model favors **chair**, it might simply like the more recent candidate. If it recalls the word that followed **room**, its preference should move when you swap **room** and **boat**. Does that sensitivity grow, fade or stay flat through training?

Use **20 minutes in place of one W02 comparison** for [X3](https://proceedings.mlr.press/v202/biderman23a.html). Run the snippets from `research_track/labs/pythia` with NumPy. We supply the measured logits. The optional setup at the end lets you collect them yourself. You'll score three checkpoints of [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) on the same short word lists. Keep your usual weekly write-up. The [Pythia project](https://github.com/EleutherAI/pythia#models) added this size after the [original paper](https://proceedings.mlr.press/v202/biderman23a.html).

**Make a prediction first:** Will exchanging the two cues shift the model's preference for **cake** versus **chair** more at the last checkpoint than at the first?

## 1 · Find a comparison that should fail

Spend three minutes on the two prompts. The first is order 0. The second is order 1. In both, **cake** appears in position 3 and **chair** in position 11, counting from zero.

Now read the same two lines with the final **room** replaced by **song**. In either order, the earlier **song** leads to **bell**. If the swap changes the model's preference for **cake** versus **chair** just as much with **song** at the end, how much credit would you give it for following **room**?

<details>
<summary>Answer</summary>

The swap can change the odds even when we ask about an unrelated word. Measure that shift in the same units and subtract it. If both changes are exactly equal, the adjusted effect is zero. Keep both components visible so you can tell which one moved.

</details>

## 2 · Score the four prompts

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

In this example A is **room**, B is **cake**, C is **boat**, D is **chair**, E is **song** and F is **bell**. Every prompt ends in A or E. The four rows are A0, A1, E0, E1. Each row gives the two logits for B and D at the last input position. The logit for B minus the logit for D is the natural log of their next-token probability ratio. The common softmax denominator cancels.

Implement `compare`. The last two dimensions of its input are four prompts by two candidates. For each query, average the margin that favors the word that followed A in order 0 with the opposite margin in order 1. Use the same orientation for the E comparison. Return three numbers along the last axis, the matching shift, the unrelated shift and their difference. Preserve any leading dimensions.

```python
import numpy as np

def compare(z):
    raise NotImplementedError

def check(fn):
    # Hand-made logits for arithmetic practice.
    z = np.array([[7., 2.], [5., 4.], [8., 6.], [1., 1.]])
    np.testing.assert_allclose(fn(z), [2., 1., 1.])
    np.testing.assert_allclose(fn(z + [12., -9.]), fn(z))
    np.testing.assert_allclose(fn(z[[2, 3, 0, 1]]), [1., 2., -1.])
    np.testing.assert_allclose(fn(np.stack([z, -z])), [[2., 1., 1.], [-2., -1., -1.]])

check(compare)
```

<details>
<summary>Hint</summary>

Suppose the model gives **cake** a two-logit advantage on the first row and **chair** a two-logit advantage on the second. How large should its average advantage for the answer implied by **room** be?

</details>

<details>
<summary>Solution</summary>

```python
def compare(z):
    margin = z[..., 0] - z[..., 1]
    matching = (margin[..., 0] - margin[..., 1]) / 2
    unrelated = (margin[..., 2] - margin[..., 3]) / 2
    return np.stack([matching, unrelated, matching - unrelated], axis=-1)

check(compare)
```

The example margins are 5, 1, 2 and 0. The matching shift is (5 − 1) / 2 = 2 nats and the unrelated shift is (2 − 0) / 2 = 1 nat, leaving 1 nat. Both matching prompts favor **cake** here. A positive shift alone cannot tell you whether the model switched its preferred word.

</details>

## 3 · Follow the same model through training

Allow six minutes. Use [the saved measurements](recorded/observations.json). Read the first quartet before computing any averages. The last two fields of each saved row are the two next-token logits. Keep all four rows together when you compare checkpoints.

```python
import json
from pathlib import Path

data = json.loads(Path("recorded/observations.json").read_text())
z = np.array([run["rows"] for run in data["runs"]])[..., -2:].reshape(3, 128, 4, 2)
print(z[0, 0])
print(compare(z[0, 0]))
```

Now compute the checkpoint means. At each step you have 128 groups of four prompts. The last column is our behavioral induction score. Its sign tells you whether the matching shift exceeded the unrelated shift.

```python
scores = compare(z)
print("First quartet", scores[:, 0, 2])
for step, means in zip(data["protocol"]["steps"], scores.mean(axis=1), strict=True):
    print(step, means)
change = scores[2] - scores[0]
print("Late minus early", change.mean(axis=0))
```

Check your arithmetic and the paired uncertainty intervals in [the worked report](recorded/report.md). For each resample, all four prompts travel together through all three checkpoints. Which part of the score explains most of the change? Does the adjusted score peak at the same checkpoint for the opening quartet and the mean of all 128 quartets?

<details>
<summary>How to read the result</summary>

The first quartet goes from −0.0363 to 4.1373 to 3.5001 nats. The means go from 0.0005 to 1.9249 to 2.3744. One comparison peaks in the middle and the other keeps rising. The change in the mean comes almost entirely from the matching cue. These intervals describe variation across word lists for one model run. They leave variation across training runs unmeasured.

**Does a near-zero unrelated mean show that swapping the words barely matters?** For each sampled list, exchange the words in positions 2 and 10 before constructing the quartet. The new list is equally likely. The unrelated query stays fixed. Its two margins exchange places and its score changes sign. So the expected signed score is exactly zero for *any* fixed model under this sampling rule. At the final checkpoint the average absolute shift is still 0.237 nats.

</details>

## 4 · Try it yourself

Take the last three minutes to double every logit at the final checkpoint and repeat the comparison on that copy. What changes about the choice between B and D? Can you tell from these two logits which word wins over the entire vocabulary?

<details>
<summary>Answer</summary>

```python
scaled = 2 * z[-1]
np.testing.assert_array_equal(scaled.argmax(-1), z[-1].argmax(-1))
np.testing.assert_allclose(compare(scaled), 2 * scores[-1])
```

Each preference is unchanged, yet the score doubles. Logit scale can move during training. In your weekly note, state which behavior the prompts test and name the extra experiment you would need to implicate a particular [induction head](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). Three snapshots of one size cannot establish a scaling law.

</details>

### Count choices before you infer a stronger behavior

Here is a second way to interrogate the same data. The matching query should favor B in order 0 and D in order 1. Require both preferences to be strict. Suppose the number of successes is the same at two checkpoints. Can the two sets of successes have no prompts in common? Derive a lower bound before you run the check.

<details>
<summary>Check the overlap</summary>

```python
gap = z[..., 0] - z[..., 1]
both = (gap[..., 0] > 0) & (gap[..., 1] < 0)
early, mid, late = both
print(both.sum(axis=1))
print((mid & late).sum(), (mid & ~late).sum(), (~mid & late).sum())
```

This follow-up was chosen after seeing the average scores. The strict counts are 0, 65 and 65. At least 65 + 65 − 128 = 2 quartets must be shared between the last two sets. We observe 44 shared successes. We lose 21 and gain 21. A rising margin and a fixed count of successes can both be true.

</details>

### Optional math · Is a control worth half your budget?

Try this instead of the choice count. At a fixed checkpoint let Y be the matching shift and Z the unrelated shift. The swap argument above gives E[Z] = 0. You have 512 prompts. Would you rather estimate the mean with 256 independent two-prompt values of Y, or with 128 four-prompt values of Y − Z?

Use the [control variate calculation in Columbia IEOR E4703, page 3](https://www.columbia.edu/~mh2078/MonteCarlo/MCS_Var_Red_Basic.pdf#page=3). Predict the answer at step 1,000. Then make the same budget decision for the change between steps 1,000 and 143,000, with 512 prompts available at each step.

<details>
<summary>Compare the two sampling variances</summary>

The ratio is [Var(Y − Z) / 128] divided by [Var(Y) / 256]. The four-prompt design wins only if subtracting Z more than halves the variance. Expand the numerator as Var(Y) + Var(Z) − 2 Cov(Y, Z). At the first step, which term makes the difference?

```python
for sample in (scores[0], scores[-1] - scores[0]):
    y, u, adjusted = sample.T
    ratio = 2 * adjusted.var(ddof=1) / y.var(ddof=1)
    print(round(ratio, 3), round(2 * np.cov(y, u)[0, 1], 6))
```

At step 1,000 the ratio is 0.292. Twice the covariance is about 0.00554, almost as large as the sum of the two variances, 0.00596. For the paired change, subtract each list's early values from its late ones first. The ratio is now 2.000 to three decimals. The covariance term barely pays for the control's own variance.

We estimated both ratios after looking at the same 128 lists. We never collected the hypothetical extra lists. The four-prompt design also answers a question about each particular list that two prompts leave open.

</details>

## Setup

Use the course Python environment from this folder. If you have the saved observations, you need only NumPy to replay the calculation on Linux. To run the checkpoints yourself, use the full research environment and a Linux CPU. Stage the three checkpoint files and one shared tokenizer and configuration **before** the exercise. Only the command with `--fetch` contacts the public Hub. It needs about 87 MB on first use and no account.

```bash
python fetch_x3.py --plan
python fetch_x3.py --fetch --assets assets
python fetch_x3.py --assets assets
python x3.py --assets assets --run run
```

The runner uses a fresh directory, one CPU thread and 48 forward calls. It saves the logits and a worked report without printing the result during setup. To recompute that report from existing observations, run

```bash
python x3.py --replay run/observations.json
```
