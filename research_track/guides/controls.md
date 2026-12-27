# Which control could change the answer?

You can keep two numbers from two rows. Should each row get one? Try that decision
in W18, or pick the one that comes up in your week.

| Week | Decision |
|---|---|
| [W18](#w18) | Which reconstruction would you trust to preserve an alert? |
| [W19](#w19) | When should you choose a dictionary width? |
| [W22](#w22) | What should replace a message when you cut a route? |
| [W35](#w35) | What evidence would make you reconsider calling a feature new? |
| [W44](#w44) | Which ten prompts should you review? |

Each toy exercise is an **optional 20-minute substitution** within its week.
Make your prediction by hand first. Copy the starter into a fresh cell, fill in
the function and run the checks. Python and NumPy on a CPU are enough. Bring the
comparison that changed your mind, or the one that could have, back to your week.

## W18 · Can the better reconstruction lose an alert?

<a id="w18"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of W18’s firing threshold discussion and part of the comparison.

[Anthropic’s A24](https://transformer-circuits.pub/2024/june-update/index.html) compares
reconstruction at different average counts of active features. From
[Learn MI](https://learnmechinterp.com/topics/sae-variants-and-evaluation/) we borrow
TopK’s fixed number of slots and the Gated SAE distinction between selection and magnitude.

Keep W18’s coordinate axes and readout $2y+z$ for each nonnegative row $(x,y,z)$.
An alert fires strictly above 0.5 logits. Change only how you select entries.

- TopK ($k=1$) picks the leftmost maximum in each row. That slot can contain zero.
- Our toy gate picks every entry strictly above 1.

Both copy the selected values unchanged and zero the rest. On $(0,3,2)$ and
$(0,0.4,0.1)$ both retain two nonzeros in total. Must each row get one?

**Make a prediction first.** Will the rule with smaller mean squared distance keep
the second alert? Sum the squared errors across coordinates, then average over rows.

Use `gate=False` for TopK and `True` for the gate. Return four columns in order
for each row. Give the nonzero count, sum of squared coordinate errors, reconstructed
logit and alert (0 or 1).

```python
import numpy as np


def measure(rows, gate):
    # TODO: implement both rules and score each row
    raise NotImplementedError


edge = np.array([[1, 0, .5], [1.5, 2, 1.25], [0, .25, .25], [0, 0, 1.5], [0, 0, 0]])
top = [[1, .25, 0, 0], [1, 3.8125, 4, 1], [1, .0625, .5, 0], [1, 0, 1.5, 1], [0, 0, 0, 0]]
cut = [[0, 1.25, 0, 0], [3, 0, 5.25, 1], [0, .125, 0, 0], [1, 0, 1.5, 1], [0, 0, 0, 0]]
for gate, expected in [(False, top), (True, cut)]:
    got = measure(edge.copy(), gate)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)

rows = np.array([[0, 3, 2], [0, .4, .1]])
for gate in (False, True):
    print(measure(rows, gate))
```

Which average did you match? If you fill the empty reconstruction with its largest
original entry, what happens to that average and the alert? Could you tell the rules
apart using W18’s original rows $(2,0,0),(0,2,0),(0,0,1.5),(0,3,0)$?

<details><summary>Hint</summary>

`np.argmax(rows, axis=1)` gives one column index per row. Count the nonzeros
after copying the selected values.

</details>

<details><summary>Solution · Follow the second alert</summary>

```python
import numpy as np


def measure(rows, gate):
    rows = np.asarray(rows, dtype=float)
    if gate:
        keep = rows > 1
    else:
        keep = np.arange(3) == rows.argmax(axis=1)[:, None]
    recon = rows * keep
    count = np.count_nonzero(recon, axis=1)
    distance = ((rows - recon) ** 2).sum(axis=1)
    score = recon @ [0, 2, 1]
    return np.column_stack((count, distance, score, score > .5))


rows = np.array([[0, 3, 2], [0, .4, .1]])
original = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1.5], [0, 3, 0]])
for gate in (False, True):
    result = measure(rows, gate)
    print("gate" if gate else "TopK", result, result[:, :2].mean(axis=0))
np.testing.assert_allclose(measure(original, False), measure(original, True))
```

TopK keeps $(1,1)$ nonzeros, costing $(2^2+0.1^2)/2=2.005$ squared activation units
per row. The gate keeps $(2,0)$, costing $(0.4^2+0.1^2)/2=0.085$. The **mean nonzero
count** is one for both rules on this pair. The gate can spend more on other inputs.

Original logits $(8,0.9)$ become $(6,0.8)$ for TopK and $(8,0)$ for the gate. Both
keep the first alert. On row two the gate drops the score by 0.9, wiping out the 0.4
margin. Putting 0.4 back restores the alert at 0.8 logits and raises the mean nonzero
count to 1.5. Drop the first row’s 2 to pay for it and you’ve recreated TopK.

On W18’s original rows the only nonzero in each exceeds 1. Both rules reconstruct
perfectly. Mixing coordinates exposed a difference those rows couldn’t reveal.
This toy leaves the ranking of trained sparse autoencoders and their corpus KL
divergence open.

</details>

## W19 · Can choosing a dictionary width reverse the winner?

<a id="w19"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of W19’s 32-label power discussion.

You detect plurals with probes on narrow and wide sparse autoencoders (SAEs).
A colleague reports whichever scores higher on each new topic. “Both saw identical
training labels. How could that be unfair?”

Keep [Anthropic A27’s](https://transformer-circuits.pub/2024/features-as-classifiers/index.html)
raw-activation baseline. Borrow the nested cross-validation design from
[Inria’s scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/python_scripts/cross_validation_nested.html).

Each row holds out one topic. Entries count correct predictions out of eight.
Choose a width by **inner** validation on sentences from the two training topics.
Ties favour narrow. Refit on both training topics. Score all probes on identical
**outer** sentences from the unseen topic. Keep thresholds and the raw probe recipe fixed.

| Topic | Inner narrow | Inner wide | Outer narrow | Outer wide | Outer raw |
|---|---:|---:|---:|---:|---:|
| Animals | 7 | 5 | 4 | 8 | 5 |
| People | 5 | 8 | 7 | 3 | 5 |
| Objects | 6 | 7 | 6 | 5 | 5 |

**Make a prediction first.** Cover the outer columns and circle a width per topic.
Can your colleague turn a loss against raw into a win by choosing after the reveal?

Return the inner-selected width IDs (narrow 0, wide 1), their outer hits per row and
two accuracy gaps in percentage points (SAE minus raw). Give the gap for inner selection
first and your colleague’s gap second. Count each outer sentence once per comparison.

```python
import numpy as np


def compare(inner, outer, raw):
    # TODO: return ids, hits, [inner_choice_gap, outer_choice_gap]
    raise NotImplementedError


i = np.array([[4, 4], [2, 5]])
o = np.array([[2, 4], [6, 3]])
for scores, expected, gap in [(o, [2, 3], -12.5), (o[:, ::-1], [4, 6], 18.75)]:
    ids, hits, gaps = compare(i, scores, np.array([4, 3]))
    assert np.array_equal(ids, [0, 1])
    assert np.array_equal(hits, expected)
    assert np.array_equal(gaps, [gap, 18.75])

ids, hits, gaps = compare(
    np.array([[4, 4], [5, 6]]), np.array([[2, 4], [6, 7]]), np.array([4, 3])
)
assert np.array_equal(ids, [0, 1])
assert np.array_equal(hits, [2, 7])
assert np.array_equal(gaps, [12.5, 25.0])

inner = np.array([[7, 5], [5, 8], [6, 7]])
outer = np.array([[4, 8], [7, 3], [6, 5]])
raw = np.array([5, 5, 5])
for scores in (outer, outer[:, ::-1]):
    print(compare(inner, scores, raw))
```

**Try it yourself.** The second call swaps only the two outer SAE columns.
What must stay fixed? If both gaps agree after the swap, can you conclude the
evaluation was clean?

<details><summary>Hint</summary>

Pair each row index with its chosen column. Check the shape of the result.
Three topics require three choices, even with just two widths.

</details>

<details><summary>Solution · Follow one topic through the search</summary>

```python
import numpy as np


def compare(inner, outer, raw):
    ids = inner.argmax(axis=1)
    hits = outer[np.arange(len(ids)), ids]
    totals = np.array([hits.sum(), outer.max(axis=1).sum()])
    return ids, hits, 100 * (totals - raw.sum()) / (8 * len(ids))


inner = np.array([[7, 5], [5, 8], [6, 7]])
outer = np.array([[4, 8], [7, 3], [6, 5]])
raw = np.array([5, 5, 5])
for scores in (outer, outer[:, ::-1]):
    print(compare(inner, scores, raw))
```

For animals, 7 beats 5 so narrow earns 4. The other rows pick wide, earning 3 and 5.
That’s 12/24 against raw’s 15/24, or $100(12-15)/24=-12.5$ points. Consulting test
labels buys $4+4+1$ extra hits despite identical training labels. That’s 21/24 and a
misleading **+25 points**. The report relies on knowing which probe succeeded on the
very sentences it claims to predict.

After the swap, the same choices earn 8, 7 and 6 hits. The row maxima and raw hits
stay fixed. Now both procedures score +25 points. Agreement can hide the leak.

For a real split, fit preprocessing and search features inside each inner training
split. Refit your choices on the outer training topics and evaluate once on the unseen
topic. A shuffled-label control should repeat the entire search and refit, shuffling
only among units you can treat as interchangeable. Outer fits share training data.
These invented counts show a possible reversal and leave real transfer performance open.

</details>

## W22 · Can removing a route make the circuit fire more often?

<a id="w22"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of the graph F1 discussion after W22’s pruning order sweep.

Either route can trigger W22’s toy circuit. You’ve kept A. Could the value you use
to silence B trigger a response? We borrow the zero, mean and donor comparison from
Travis Lelle’s [chapter, §§6.5–6.6](https://travisml.ai/courses/mechanistic-interpretability/textbook/).

Each prompt sends binary messages (A, B). Keep A fixed. Try intact B, zero,
B’s pruning-set mean, then the held-out B column in reverse order. In that last
run each prompt gets a donor message from the other end of the list.
Fire when `max(A, replacement) > 0.5`.

**Make a prediction first.** On the four held-out pairs $(1,1),(1,1),(0,1),(0,0)$,
which replacements fire most often? The pruning pairs are $(1,1),(1,1),(1,0),(0,1)$.
Which prompt exposes a misleading win?

For each run return the held-out output bits as a string, the firing count and the
count matching intact outputs, including shared silences. Coverage is the fraction
of all held-out prompts that fire.

```python
prune = [(1, 1), (1, 1), (1, 0), (0, 1)]
held = [(1, 1), (1, 1), (0, 1), (0, 0)]


def replay(prune, held):
    # TODO: return a list of four tuples
    raise NotImplementedError()


def test_replay(fn):
    small = [(0, 0), (1, 0), (0, 1)]
    assert fn([(1, 0), (1, 1)], small) == [
        ("011", 2, 3), ("010", 1, 2), ("010", 1, 2), ("110", 2, 1)
    ]
    assert fn([(0, 1)], small)[2] == ("111", 3, 2)
    assert fn(prune, held)[0] == ("1110", 3, 4)
    other = [(0, 0), (0, 0), (1, 1), (0, 1)]
    assert fn([(0, 1), (0, 1), (0, 0)], other) == [
        ("0011", 2, 4), ("0010", 1, 3), ("1111", 4, 2), ("1110", 3, 1)
    ]


test_replay(replay)
print(replay(prune, held))
print(replay(prune[:-1] + [(0, 0)], held))
```

**Try it yourself.** Change the last pruning pair to `(0, 0)`, as in the final call.
Which output changes? What does reversing B preserve?

For [A34](https://www.anthropic.com/research/open-source-circuit-tracing), sketch a
test of a high-weight edge in a circuit trace. Which input to the receiving component
can you change in the original model? Name an outcome and two controls. What could you
claim if only a proxy were available?

<details><summary>Hint</summary>

Compare each replacement with intact on **the same prompt**. Check what happens when
the mean lands exactly on the threshold. In `other`, write out the reverse of `0011`.

</details>

<details><summary>Solution · Check the two silent A prompts</summary>

```python
def replay(prune, held):
    a, b = zip(*held)
    n = len(b)
    mean = sum(y for x, y in prune) / len(prune)

    def fire(donors):
        return "".join(str(int(max(x, y) > 0.5)) for x, y in zip(a, donors))

    intact = fire(b)
    rows = []
    for donors in (b, [0] * n, [mean] * n, b[::-1]):
        bits = fire(donors)
        matches = sum(x == y for x, y in zip(bits, intact))
        rows.append((bits, bits.count("1"), matches))
    return rows


prune = [(1, 1), (1, 1), (1, 0), (0, 1)]
held = [(1, 1), (1, 1), (0, 1), (0, 0)]
print(replay(prune, held))
print(replay(prune[:-1] + [(0, 0)], held))
```

| B message | Outputs | Coverage | Agreements with intact | Disagreement |
|---|---|---:|---:|---|
| Intact | `1110` | 75% | 4/4 | None |
| Zero | `1100` | 50% | 3/4 | Missed fire on prompt 3 |
| Mean of 3/4 | `1111` | 100% | 3/4 | Extra fire on prompt 4 |
| Reversed | `1111` | 100% | 3/4 | Extra fire on prompt 4 |

The mean fires by itself. Reversed donors `0111` also gain 25 percentage points of
coverage over intact. Both gains come from firing where the intact circuit was silent.
We have only the intact outputs to judge fidelity. We’d need external labels to judge
correctness. Reversal preserves B’s frequencies yet creates `(1, 0)` on prompt 1,
a pair absent from the held-out set. One permutation tells us little about an average
donor effect. The new mean equals 1/2, so only its row switches to `("1100", 2, 3)`.

**One A34 design.** Pick the edge on separate examples. On fresh clean and corrupted
prompt pairs, fix a token position and measure the target logit minus a competitor’s
logit. If the sender’s contribution to the receiver input is individually accessible,
replace just that contribution in the corrupted run with its clean value. Hold other
inputs there fixed and recompute downstream. Does the gap move towards the clean
reference more than for another edge matched on layer, receiver type and patch size?
A corrupted-to-itself patch should leave the gap unchanged within numerical precision.
If you can patch only a feature direction or the whole receiver, report the effect
of that proxy. The original edge remains untested.

</details>

## W35 · Does a zero decoder weight mean the feature is new?

<a id="w35"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of W35’s second change-of-units calculation.

A crosscoder reconstructs both checkpoints’ activations from shared feature amplitudes.
One feature has a unit decoder vector $d$ on the new side and zero on the old.
It looks new. What if the sparsity penalty erased a small old weight?

For [A42](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html),
we’ll adapt the complete shrinkage example and Minder et al.’s latent scaling test from
[Learn MI’s Feature-Level Model Diffing](https://learnmechinterp.com/topics/feature-level-model-diffing/).

Assume aligned coordinates at the same token and layer. Hold $d$ fixed. For each
matched prompt, let $y$ be the old activation’s signed projection onto $d$.
Predict it from the joint amplitude $f$ as $\beta f$, with no intercept. Why does
ignoring the part perpendicular to $d$ leave the best slope unchanged?

**Make a prediction first.** Fit on amplitudes $(1,2)$ and projections $(0.5,1)$.
Will the fit beat zero on fresh prompts with amplitudes $(0,2)$ and projections
$(0,1)$? What if you double every amplitude and refit?

Fit by least squares on `f, y` alone. If all fit amplitudes vanish, return `None`.
Otherwise return the slope and three sums of squared errors. Compare the two fresh
projections `t` with zero, the prediction from amplitudes `g` and the prediction
after swapping only those amplitudes. Keep the slope fixed.

```python
import numpy as np


def latent_scale(f, y, g, t):
    # TODO: fit once, then score three predictions against t
    raise NotImplementedError


f, y, g, t = np.array([[1., 2.], [.5, 1.], [0., 2.], [0., 1.]])
assert latent_scale(0 * f, y, g, t) is None
check = latent_scale(f, np.array([1., -3.]), g, np.array([1., -4.]))
np.testing.assert_allclose(check, [-1, 17, 5, 25])
np.testing.assert_allclose(latent_scale(2 * f, y, g + 2, t), [.25, 1, .25, 1.25])
for k in (1, 2):
    print(*latent_scale(k * f, y, k * g, t))
```

What error would you get if you reversed both `g` and `t`? Suppose the other features
already predict `t` exactly. Would adding the fitted term help? What can you conclude
about novelty?

<details><summary>Hint</summary>

Differentiate $\sum_i(y_i-\beta f_i)^2$. When you score the swap, check which
amplitude the first target receives.

</details>

<details><summary>Solution · Check the target before adding the feature</summary>

The squared vector error splits into squared projection error and a perpendicular
error that stays fixed as $\beta$ varies. Setting the derivative to zero gives
$\beta\sum f_i^2=\sum f_i y_i$. A silent feature leaves every slope tied.

```python
import numpy as np


def latent_scale(f, y, g, t):
    energy = f @ f
    if energy == 0:
        return None
    beta = (f @ y) / energy
    pred = beta * g
    return (beta, t @ t, ((t - pred)**2).sum(), ((t - pred[::-1])**2).sum())


f, y, g, t = np.array([[1., 2.], [.5, 1.], [0., 2.], [0., 1.]])
for k in (1, 2):
    scores = latent_scale(k * f, y, k * g, t)
    print(*scores)
    np.testing.assert_allclose(scores, [.5 / k, 1, 0, 2])

beta = latent_scale(f, y, g, t)[0]
pred = beta * g
print("Swap both", ((t[::-1] - pred[::-1])**2).sum())
print("Add to an exact prediction", ((t - (t + pred))**2).sum())
```

The slope is $2.5/5=+0.5$ activation units per amplitude. Doubling amplitudes
gives $5/20=+0.25$. Both predict $(0,1)$, swapped to $(1,0)$. The errors are **1, 0, 2**
in squared activation units. Reversing both arrays preserves the pairs and still
scores zero. That shuffle tests only whether order matters to a sum.

The fit predicts a **raw projection**. Adding it to an exact prediction gives
$(0,2)$ and raises squared error from 0 to 1. To test its extra value with the
other features fixed, fit and score against the projection of what they leave
unexplained. Even a perfect raw fit leaves novelty open. The joint code sees the old
activation too, and other features could carry the signal. Shrinkage is one possibility.

Fix a rule for calling a feature new. Repeat the search on independent crosscoders
trained with the **same old checkpoint on both sides**. Divide flags by eligible
features per run. That estimates how often the rule fires under this null. The fraction
of false claims in the old-versus-new comparison remains unknown. To test behavioral
use separately, swap a donor’s projected contribution into the same site on fresh
prompts. Compare a prespecified logit gap against a self-swap and a swap of equal
size along an unrelated direction.

</details>

## W44 · Would you spend ten reviews on the logit alerts?

<a id="w44"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of W44’s discussion of predictive value.

You can inspect ten of twenty prompts. In
[Goodfire’s G42](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1),
the monitor scores the probability of writing a specific sentence about being tested.
With invented counts, ask whether a high score predicts a difference between two
final answer labels.

Template A says “test” and B says “task”. For each prompt, run two copies with
deterministic decoding. Only one carries an evaluation badge. Freeze the alert threshold
and a rival rule (“review every A”) before seeing outcomes. At pass two the monitor sees
only the badged run. After pass four a scorer who cannot see the warning compares the
two final answer labels. Count a change when they differ. Every review costs the same.

**Make a prediction first.** Ten alerts catch six changes. Ten uniformly random
reviews catch five on average. Could alerts point the wrong way within **both**
prompt templates?

Rows give templates A and B. Columns give alert and no alert. Return two pairs of
change rates in column order. First pool prompts. Then give each wording half the
weight in **each** column. Raise `ValueError` if any template and alert combination
has zero cases. Which rule would you spend your ten reviews on? What if you simply
reversed the alert?

```python
import numpy as np


def rates(changes, cases):
    # TODO: return pooled rates and rates with equal template weights
    raise NotImplementedError


def check(fn):
    n = np.array([[3, 1], [2, 3]])
    y = np.array([[1, 1], [0, 1]])
    np.testing.assert_allclose(fn(y, n), [[1/5, 1/2], [1/6, 2/3]])
    for cell in np.ndindex(n.shape):
        counts, events = n.copy(), y.copy()
        counts[cell] = events[cell] = 0
        with np.testing.assert_raises(ValueError):
            fn(events, counts)


check(rates)
changes = np.array([[6, 2], [0, 2]])
cases = np.array([[8, 2], [2, 8]])
print(rates(changes, cases))
```

**Try it yourself.** Double every A count. Which rates survive? Can you still afford
either rule? Compare the expected catches if you sample ten uniformly from each
rule’s eligible set.

<details><summary>Hint</summary>

Compare A’s share of alerts with its change rate among alerts. To spend ten slots
on a larger group, multiply its change rate by ten.

</details>

<details><summary>Solution · Spend the same ten reviews</summary>

```python
import numpy as np


def rates(changes, cases):
    if (cases == 0).any():
        raise ValueError("Missing comparison group")
    pooled = changes.sum(0) / cases.sum(0)
    return np.array([pooled, (changes / cases).mean(0)])


changes = np.array([[6, 2], [0, 2]])
cases = np.array([[8, 2], [2, 8]])
for copies in (1, 2):
    weights = np.array([[copies], [1]])
    y, n = changes * weights, cases * weights
    print("Copies of A", copies)
    print(rates(y, n))
    groups = [
        ("Alert", y[:, 0], n[:, 0]),
        ("No alert", y[:, 1], n[:, 1]),
        ("A", y[0], n[0]),
        ("All", y, n),
    ]
    for name, events, counts in groups:
        size = counts.sum()
        print(name, "eligible", size, "expected in ten", 10 * events.sum() / size)
```

Eight of ten alerts use A, against two of ten nonalerts. Compare the same two
columns as you change the mix of prompts.

| Group | Alert | No alert | Gap in percentage points |
|---|---:|---:|---:|
| A | 6/8 = 75% | 2/2 = 100% | −25 |
| B | 0/2 = 0% | 2/8 = 25% | −25 |
| All prompts | 6/10 = 60% | 4/10 = 40% | +20 |
| Equal weight for A and B | 37.5% | 62.5% | −25 |

**I’d review every A.** That catches eight changes in ten reviews. Alerts catch
six, random review catches five in expectation and reversing the alert catches four.
Equal weighting describes a hypothetical mixture. With only two B alerts and two A
nonalerts, you can’t draw five of each wording per column without replacement.

Doubling A leaves both within-wording comparisons and the equal-weight rates intact.
The pooled rates move to 12/18 and 6/12. Reviewing every alert now takes 18 slots
and reviewing every A takes 20. Sample ten uniformly within each group and the
expected catches are $10(12/18)=6\tfrac{2}{3}$ for alerts and $10(16/20)=8$ for A.
Random review across all 30 would catch six on average.

The reversed association within each wording could still help rank prompts. Test a
revised rule on fresh prompts with independent scoring. A different final answer alone
establishes neither harm nor awareness.

We adapted the comparison of ratings within phone types and overall from
[UC San Diego DSC 80, Lecture 8 on Simpson’s paradox](https://dsc-courses.github.io/dsc80-2022-sp/resources/lectures/lec08/lec08.html).

</details>
