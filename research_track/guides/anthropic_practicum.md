# Anthropic methods practicum

A copying head looks cleaner just as prediction improves. A graph matches the
model's current answer. A description reconstructs a vector with low error.
Each observation earns a different claim. Here you will use one small counterexample
to find the boundary of each claim.

In this section you will:

- Measure the selective effect of an ablation and isolate a coordinate-dependent update.
- Check what a fitted explanation loses under intervention or a tight feature budget.
- Test when a local score ranks the causes of a behavior in the wrong order.

Pick one exercise to replace a comparison in its week. Keep the same write-up.
Allow 5–15 minutes with pencil or Python for W09–W36 and 20 minutes with NumPy
on a CPU for W51. W11 also offers an optional 20-minute CPU experiment in the
ARENA checkout. We use invented values throughout. Keep the comparison, the
control and the claim you would withdraw if the control failed.

## W09 · Does an induction head explain the gain?

<a id="w09"></a>

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.

W07 located the write used by a hand-built copy head. W09 measures when a rule
appears. Combine those ideas using a repeated-prefix task. The control prefixes
keep length, target positions, and token counts matched while disrupting the
earlier relationship that supports copying. Each cell below gives held-out
mean loss in nats on the same target positions, in the order repeated, control.

| Saved step | Copy-stripe attention | Intact | Candidate head removed | Other head in the same layer removed |
| --- | ---: | --- | --- | --- |
| 120 | 0.20 | 2.3, 2.5 | 2.4, 2.6 | 2.4, 2.6 |
| 200 | 0.85 | 1.0, 2.1 | 1.8, 2.4 | 1.2, 2.3 |

**Make a prediction first.** How much of the late copying gain will disappear
with the candidate? Could removing either head harm repeated prompts without
specifically harming copying?

Define the advantage $g=L_{\mathrm{control}}-L_{\mathrm{repeat}}$.
Compute $g_{\mathrm{intact}}-g_{\mathrm{removed}}$ at both steps for both
ablations. Write down one result that would undercut a selective attribution to
the candidate. **Transfer.** On a new token alphabet, suppose the late candidate
removal raises both losses by 0.7. What conclusion survives?

<details>
<summary>Worked comparison and transfer check</summary>

All three early advantages are 0.2. Late advantages are 1.1 intact, 0.6
after candidate removal and 1.1 after the other removal. The candidate removes
0.5 nats of the late advantage, while the other removes zero. Absolute loss on
repeated prompts rises under both removals. The selective effect measures the
extra cost on repeated prompts after subtracting the cost on control prompts.
In a model experiment, use the same ablation operation across heads. Compare
with several heads matched on layer and write magnitude, including a head
identified as irrelevant on separate prompts.

**Inference to reject.** The stripe appearing proves when the head started
causing all of the copying gain. There is 0.6 nats of advantage after removal,
and the two saves bracket any measured change. Equal effects from the two
ablations would weaken the localization. On the new alphabet, the candidate's
selective effect is zero. Its ablation damages performance there without
demonstrating dependence of the repetition advantage.

</details>

The paper reports timing evidence and direct head ablations as distinct
arguments, with stronger causal evidence in smaller models.
[In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

## W11 · Can a rotation change one optimizer step?

<a id="w11"></a>

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.

W11 rotates a representation and checks the effect of pruning a coordinate.
Here the model in two coordinate systems starts with the same loss and
the optimizer gets one step. Let $L(w)=\frac12\lVert w-t\rVert^2$,
$w=(0,0)$ and $t=(-1,-2)$. In rotated coordinates, use $z=Rw$ and target $Rt$,
where $R$ maps $(a,b)$ to $((a-b)/\sqrt{2},(a+b)/\sqrt{2})$.

**Make a prediction first.** With learning rate 1, will plain SGD and
Adam both land at the same physical point after undoing the rotation?

Confirm the two losses match at the start. In each basis compute the
gradient $g$ and make either an SGD step $-g$ or a first Adam step with bias
correction and $\epsilon=0$. All gradient coordinates here are nonzero, so
the first Adam step is $-g/|g|$ elementwise. Map the rotated update back with
$R^\top$. **Transfer.** Replace the rotation with a swap of the two axes.
Which update rules still agree across the two coordinate systems?

### Exercise - which axes should remember the gradients?

> Difficulty 🔴🔴🔴⚪⚪ · Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.

**Make a prediction first:** Start two copies of a network in different bases. If their output gap grows during training, can you close it just by changing the basis in which Adam keeps its history?

In the course checkout, we'll train a small version of the W11 reconstruction model. Each row has five features, each on independently with probability 0.2 and uniform amplitude between zero and one. A matrix $W$ compresses a column $x$ to two numbers. We predict $\operatorname{ReLU}(W^\top W x)$. First check on paper where the factors of $R$ cancel when we replace $W$ by $RW$. Would they still cancel if we moved the ReLU inside the code?

Implement one Adam update for gradient matrix `g` with the same shape as $W$, two rows by five columns in this run. Your function should also work on other shapes. The arrays $m$ and $v$ start at zero. At each step $t$ starting at one, move them 10% toward the current gradient and 0.1% toward its elementwise square respectively. Use decay factors 0.9 and 0.999. Correct each moment for starting at zero by dividing by $1-\beta^t$, where $\beta$ is its retention factor. Return the **negative** corrected first moment divided elementwise by the square root of the corrected second moment plus $10^{-8}$ outside the root, followed by both **uncorrected** new moments. The training loop supplies the learning rate.

From the repository root, try this in a Python notebook with the existing ARENA environment. The lab runs offline on a CPU. Omit `plot` for text only. Each run first checks your function on two gradients.

```python
import numpy as np
from research_track.labs import feature_controls as lab

def step(g, m, v, t):
    raise NotImplementedError()

gaps = lab.basis(step, plot="basis.png")
```

**Hint.** If one entry of the gradient is $+3$ and then $-1$, should its first moment at step three start positive or negative?

Each comparison gets the same 128 minibatches of 64 rows. Score the root mean square difference between the two reconstructions on 512 fresh rows, including all five outputs. Compare SGD (rate 0.3) and Adam (0.03), each against its **own** unrotated run. In one rotated run, send the gradient back through $R^\top$ before Adam sees it, keep both moments there, and rotate the displacement forward. An axis swap gives a separate check.

**Try it yourself.** Change to `seed=29`. Would checking only the final step tell you whether the paths had diverged earlier? If the two predictions disagree before any updates, which interpretation has already failed?

<details>
<summary>Worked comparison and transfer check</summary>

Both start at loss 2.5 because the rotation preserves length. The gradients
are $(1,2)$ and $(-1,3)/\sqrt2$. SGD reaches $(-1,-2)$ after mapping back in
both runs. The direct Adam step is $(-1,-1)$. The rotated step is $(1,-1)$,
which maps back to $(0,-\sqrt2)$. The respective losses after Adam are 0.5 and
about 0.672. For an axis swap, both rules commute with the swap, so each
optimizer's two versions agree with one another.

**Inference to reject.** Different trained coordinates prove that the
architecture's forward function privileges those axes. The equal initial loss
and the SGD control isolate a coordinatewise update in this quadratic. If the
forward calculations already disagree before training, check the claimed
symmetry before testing the optimizer.

**Worked experiment.** You can also run the reference directly with
`python -m research_track.labs.feature_controls basis --plot basis.png`.

```python
def step(g, m, v, t):
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g**2
    corrected_m = m / (1 - 0.9**t)
    corrected_v = v / (1 - 0.999**t)
    return -corrected_m / (np.sqrt(corrected_v) + 1e-8), m, v
```

The example in the hint gives $0.9(0.3)-0.1=0.17$. With seed 11 the first training row is approximately `[0, 0.511, 0, 0, 0]`. At step zero the gap is below $10^{-14}$ in every matched run. With a 45° rotation the Adam gap is about 0.0054 after one update, 0.10 after 32 and 0.017 after 128. Referring the moments back to the original axes keeps the final gap below $10^{-14}$, as do the swap and SGD. At seed 29 the rotated Adam gap grows from about 0.11 at step 32 to 0.14 at step 128. A single final gap misses the early peak at seed 11.

The cancellation $W^\top R^\top RW=W^\top W$ explains initial parity. Move the ReLU between the factors and the initial gap jumps to 0.0274 at seed 11. That broken control rules out attributing **its** gap solely to optimization. The moment experiment shows how a choice of axes can change the learned function in this network. It leaves open whether that mechanism produced a particular transformer outlier.

</details>

Read “Optimizing in an arbitrary basis” and “Conclusion” in the study below.
The authors suggest storing Adam moments in a different basis as a follow-up.
Our small experiment tests that suggestion on a tied reconstruction model.
Their transformer experiments leave the cause of the outliers provisional.
[Privileged Bases in the Transformer Residual Stream](https://transformer-circuits.pub/2023/privileged-basis/index.html)

## W24 · Can an exact baseline hide the wrong intervention?

<a id="w24"></a>

> Difficulty 🔴🔴🔴⚪⚪
>
> Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.

The original toy model outputs a margin $m=2x+c-3\max(0,x+c-1)$.
A tractable graph models just the write $2x+c$. On each original input it
adds an error node $e_0=m-(2x+c)$ to recover the exact margin, then holds
that error fixed through interventions. Compare editing $x=0$ to $x=1$ under
$c=2$ and under a matched control with $c=-1$.

**Make a prediction first.** The graph agrees with the unedited model in both
contexts. Can its edit forecast have the opposite sign from the original
model's change?

For each context, report the unedited margin, the graph's edited margin, and
the original model's edited margin. Before interpreting the effects, verify
that a self-patch $x=0\rightarrow0$ changes nothing. **Transfer.** For
$0\le c\le1$, find where the original model's edit changes from increasing
to decreasing the margin.

<details>
<summary>Worked comparison and transfer check</summary>

| Context | Baseline | Edited with frozen error | Edited in original | Predicted / actual change |
| --- | ---: | ---: | ---: | --- |
| $c=2$ | −1 | +1 | −2 | +2 / −1 |
| $c=-1$ | −1 | +1 | +1 | +2 / +2 |

In the first row the original error term changes from −3 to −6. The graph
keeps it at −3. In the control the error is zero throughout. The self-patch
leaves both baselines unchanged. In the transfer interval the original change
is $2-3c$, zero at $c=2/3$. A graph with the error clamped predicts +2
throughout.

**Inference to reject.** An exact unedited reconstruction validates the route
or the sign of a proposed edit. The original model's intervention falsifies
that claim here. If an analogous experiment showed agreement in both contexts,
this particular omitted-response explanation would lose support.

</details>

In the attribution-graph method, error nodes account for MLP output not
captured by the transcoder. Their presence helps explain why baseline and
intervention checks are distinct. Goodfire's known-mechanism case provides
a separate target for validating a recovered route.
[Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [Goodfire’s GPT-2 Small replication](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism)

## W32 · Does reconstruction preserve the decision?

<a id="w32"></a>

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.

Two otherwise identical sorting scenes contain a crate. The badge points
east in one and west in the other. The donor states are $x_s=(4,s)$, with
$s=+1$ for east and $s=-1$ for west. Its downstream east-minus-west logit
margin is the second coordinate. A one-clause verbalizer has two options.
“Contains a crate” reconstructs $(4,0)$ in both scenes. “Badge says east”
or “Badge says west” reconstructs $(0,s)$.

**Make a prediction first.** Which clause wins on squared Euclidean error?
Which preserves the donor's answer margin under a reconstruction patch?

Compute both squared errors and the east-minus-west margin on each patched
state. Use the context-only prediction “Badge says east” on **both** scenes
as a control for guessing the flag. Keep the scene fixed and compare two
edits to the badge clause. A label-preserving paraphrase maps to the same
decoded vector. Changing east to west maps to its matched rival. Report
the respective changes in margin. **Transfer.** Rescale the object coordinate
from 4 to 0.5 in the gold and the crate reconstruction. The downstream head
still reads the second coordinate. Which rankings change?

<details>
<summary>Worked comparison and transfer check</summary>

The crate clause has squared error 1 and yields margin 0 on both scenes.
The correct badge clause has error 16 and recovers margins +1 and −1.
Always guessing east gets one of the two answer signs right and yields no
contrast across the pair. Starting from the east clause, the paraphrase changes
the margin by zero and the east-to-west edit changes it by −2. With the new
object scale, the badge clause's error falls to 0.25 while the crate clause's
error stays 1. The error ranking reverses. The margin checks stay the same.

**Inference to reject.** The lowest reconstruction error identifies the
information most important to this output. The larger coordinate dominates
this loss. Check the downstream endpoint, a matched rival, and a paraphrase
before calling a clause causally informative. The behaviors here follow from
a supplied decoder and a supplied readout.

</details>

The NLA authors evaluate reconstruction and explanation quality separately,
and discuss how inaccurate details can coexist with useful descriptions.
[Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations](https://transformer-circuits.pub/2026/nla/index.html)

## W35 · Which difference can a small dictionary afford?

<a id="w35"></a>

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.

Imagine a toy joint dictionary whose three available directions are
orthogonal in the paired activation space. They account for all reconstruction
error in this toy. Each removes the stated amount of squared error when
included. The candidate directions are fixed before we choose the capacity.

| Candidate | Exists in | Squared error removed |
| --- | --- | ---: |
| Shared syntax | Both checkpoints | 10 |
| Shared reading of object identity | Both checkpoints | 6 |
| Cue direction | New checkpoint only | 5 |

On a new matched prompt pair, the old checkpoint has margin 1 for both cue
settings. The new checkpoint has margin $1+2z$ for cue $z\in\{0,1\}$.
A controlled swap changes $z$ while holding both shared directions fixed.

**Make a prediction first.** Will the best two-entry reconstruction include
the direction that drives the new checkpoint's cue dependence?

Choose directions at capacities two and three. Compute the residual error
and the signed difference in cue-swap effects between the old and new
checkpoints. Run the same contrast with the old checkpoint compared to itself.
**Transfer.** A new corpus raises the cue direction's error reduction from
5 to 8, holding the prompt-pair margins fixed. What changes at capacity two?

<details>
<summary>Worked comparison and transfer check</summary>

Capacity two keeps the shared directions and leaves 5 units of error. Capacity
three keeps all three. The cue swap sends old margins from 1 to 1 and new
margins from 1 to 3, giving a +2 difference in effects. Comparing the old
checkpoint to itself gives zero. At cue energy 8, capacity two keeps syntax
and cue, and leaves 6 units of error; its observed catalogue of differences
changes while the controlled behavior stays fixed.

**Inference to reject.** A joint dictionary with no checkpoint-specific cue
feature shows that cue dependence did not change. The matched swap
establishes a change in this toy. In a learned system, follow up an apparently
exclusive atom with a known-change positive control, an old-versus-old fit
and a downstream intervention. The small exercise isolates one choice about
reconstruction capacity.

</details>

The preliminary crosscoder study uses toy models to investigate competition
between shared and checkpoint-specific features.
[Insights on Crosscoder Model Diffing](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html)

## W36 · Can curvature reverse the data-removal ranking?

<a id="w36"></a>

> Difficulty 🔴🔴🔴⚪⚪
>
> Importance 🔵🔵🔵🔵🔵
>
> You should spend up to 12 minutes on this exercise.

The frozen model's score of interest is $m(\theta)=\theta_1+\theta_2$.
The full training loss is $\frac12\theta^\top H\theta$, with
$H=\operatorname{diag}(10,1)$, so the current fit is $\theta=0$.
Two candidate training records have local loss gradients
$g_A=(4,0)$ and $g_B=(0,1)$. Their losses are exactly quadratic, with
Hessians $H_A=\operatorname{diag}(1,0)$ and $H_B=\operatorname{diag}(0,1/4)$.
The losses are summed with fixed weights.

**Make a prediction first.** Which removal should increase the score more?
Does inspecting the raw gradient give the same order as accounting for
the fitted loss surface?

Compare the raw gradient score $(1,1)\cdot g_i$ with the local **deletion**
prediction $(1,1)\cdot H^{-1}g_i$. For the exact deletion subtract that
record's linear and quadratic terms from the full training loss. Minimize
the remaining quadratic and evaluate $m$. Use isotropic curvature $H=10I$
as the matched check for when the two local rankings should agree.
**Transfer.** Keep the original objective but damp your *estimate* with
$H+\lambda I$. Where do the local scores tie?

<details>
<summary>Worked comparison and transfer check</summary>

| Candidate | Raw score | Local deletion prediction | Exact change after deletion |
| --- | ---: | ---: | ---: |
| A | 4 | 0.4 | $4/9$ |
| B | 1 | 1 | $4/3$ |

Removing A leaves curvature $10-1=9$ along its gradient. Removing B leaves
$1-1/4=3/4$ along its gradient. The linear term gets a minus sign when a
record leaves, so the minimizing displacement points along the original
record gradient. In the isotropic control the two local predictions are
0.4 and 0.1. Damping gives $4/(10+\lambda)$ and $1/(1+\lambda)$.
They tie at $\lambda=2$, and the damped ranking above that value favors A.
The exact deletion experiment is unchanged when only the ranking rule changes.

**Inference to reject.** The largest raw gradient identifies the training
record with the largest effect on this behavior. Even the better local
ranking is an approximation to a specified intervention. Keep retraining and
the unrelated-outcome controls from W36 when comparing it with a probe-based
ranking on real examples.

</details>

The influence study estimates how upweighting a training sequence changes
model outputs through an inverse-curvature calculation. Goodfire illustrates
a different way to nominate post-training records and then tests deletions
and label changes.
[Studying Large Language Model Generalization with Influence Functions](https://arxiv.org/abs/2308.03296) · [Probe-Based Data Attribution](https://www.goodfire.com/research/probe-based-data-attribution)

## W51 · Which one-feature replacement would you trust with an edit?

<a id="w51"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

A toy layer scores two answers at 4 and 0. Two one-feature transcoders,
$T_0$ and $T_1$, match those scores exactly. When you edit the input, each
transcoder can change only the first score. Can either predict the change
in the **margin**, first score minus second?

The numbers are invented. The idea
comes from [A37, Sparse mixtures of linear transforms, Implementation](https://transformer-circuits.pub/2025/bulk-update/index.html#:~:text=A%20MOLT%20is%20parameterized).
One active transcoder feature writes a fixed vector times a scalar. In a
mixture of linear transforms (MOLT), one gate can instead scale a whole
matrix applied to the input. We'll try both.

Take $z=(a,b)$, $x=(1,0)$ and $[s]_+=\max(0,s)$. The layer is
$F(z)=([8a-4]_+,[b+4]_+-4)$. Try two one-feature transcoders
$T_c(z)=([8a-4-cb]_+,0)$ with $c=0,1$. For the transform use
$G(z)=[a]_+Az$ with $A=\operatorname{diag}(4,1)$. As a control, freeze
the gate at its value at $x$. Still apply $A$ to the edited input.

The Jacobian $J$ of $F$ at $x$ lists the score changes per unit of tiny input change, one
column per input. Score a replacement by flattening its Jacobian at $x$
and taking the cosine with the layer's flattened Jacobian. Then try two
equal-length edits. Add $(1/4,-3)$ in an ordinary case and $(1/4,3)$ in
a rare one. Give the two cases weights 19 and 1.

**Make a prediction first.** Which $T_c$ scores higher on Jacobian cosine?
Predict its **signed change in margin** on the rare edit and the layer's.

**Build the comparison.** Fill the two functions below in a CPU notebook
with NumPy. Use centred differences for the Jacobian. Print each cosine
and both actual changes in margin. For each replacement, count how much
of the weight gets the **sign** right. Keep the rare case visible.

```python
import numpy as np

x = np.array([1., 0.])
A = np.diag([4., 1.])
edits = np.array([[0.25, -3.], [0.25, 3.]])

def layer(z):
    a, b = z
    return np.maximum([8*a - 4, b + 4], 0) - [0, 4]

def feature(z, c=0):
    a, b = z
    return np.array([max(0, 8*a - 4 - c*b), 0.])

def transform(z, frozen=False):
    raise NotImplementedError()

def jac(f, z, h=1e-4):
    # Return shape (outputs, inputs). Probe both sides of z along each axis.
    raise NotImplementedError()

np.testing.assert_allclose(transform(np.array([-1., 2.])), [0., 0.])
np.testing.assert_allclose(transform(np.array([-1., 2.]), True), [-4., 2.])
np.testing.assert_allclose(transform(np.array([2., 1.])), [16., 2.])
B = np.array([[1., 2.], [-3., 4.], [5., 6.]])
np.testing.assert_allclose(jac(lambda z: B @ z, x), B, atol=1e-9)
models = {"layer": layer, "T0": feature, "T1": lambda z: feature(z, 1),
          "live": transform, "frozen": lambda z: transform(z, True)}
J = jac(layer, x)
for name, f in models.items():
    np.testing.assert_allclose(f(x), layer(x))
    K = jac(f, x)
    cosine = np.vdot(J, K) / (np.linalg.norm(J) * np.linalg.norm(K))
    shifts = [np.array([1., -1.]) @ (f(x+d) - f(x)) for d in edits]
    print(name, round(float(cosine), 5), *shifts)
```

**Choose a replacement.** Which would you trust to predict the size and
sign of both margin changes? Compare its two edited scores with the layer's
on the rare case. How do the individual errors affect the margin?

**Could a better feature win?** Away from kinks, a single active ReLU
with no skip connection has a Jacobian of rank at most one. After scaling
a nonzero such matrix to unit length it has the form $uv^\top$ for unit
vectors $u,v$. Its dot product with $J$ is $u^\top Jv$. Find the largest
possible cosine and check whether either feature attains it.

**Hint.** For fixed $v$, which $u$ points along $Jv$? Then ask how long
$Jv$ can be. For the live gate, both factors in $[a]_+Az$ can change.

**Transfer.** Leave this edit out until you have the table. Move from $x$
by $t(1,7)$ with $0<t\le1/2$. Predict the changes for $F$ and live $G$
at $t=1/2$. When is the live change zero? Where do the changes have
opposite signs? Check whether any ReLU switched off.

<details>
<summary>Worked comparison and transfer check</summary>

On the rare edit, the layer's scores go from $(4,0)$ to $(6,3)$.
The margin falls by 1. $T_0$ gets the first score right but leaves
the second at zero, so it predicts a **rise of 2**. $T_1$ gives $(3,0)$.
Both scores are too low by 3. Subtracting them cancels the shared error.
On the ordinary edit, $T_1$ gives $(9,0)$ where the layer gives $(6,-3)$.
Both scores are too high by 3. Choose $T_1$ for these two margin changes.

```python
def transform(z, frozen=False):
    gate = max(0, x[0] if frozen else z[0])
    return gate * (A @ z)

def jac(f, z, h=1e-4):
    return np.column_stack([(f(z+h*u) - f(z-h*u)) / (2*h) for u in np.eye(len(z))])
```

| Map | Jacobian cosine | Ordinary change | Rare change | Correct sign by weight |
|---|---:|---:|---:|---:|
| Layer | 1.00000 | +5 | −1 | 20/20 |
| $T_0$ | 0.99228 | +2 | +2 | 19/20 |
| $T_1$ | 0.98462 | +5 | −1 | 20/20 |
| Live transform | 1.00000 | +6 | −1.5 | 20/20 |
| Frozen gate | 0.99273 | +4 | −2 | 20/20 |

These are weights on just two edits. Even the frozen gate gets both
signs, so sign agreement alone gives no evidence that the gate had to move.

**Why can't one feature score higher?** With an active ReLU, a fixed
decoder vector times a scalar writes changes along one line. The derivative
is the outer product of decoder and encoder. For $J=\operatorname{diag}(8,1)$,
Cauchy–Schwarz gives

$$
u^\top Jv\le\lVert Jv\rVert=\sqrt{64v_1^2+v_2^2}\le8.
$$

Both inequalities are tight at $u=v=(1,0)$. Divide by the flattened
length $\sqrt{65}$ of $J$. The ceiling $8/\sqrt{65}$ is exactly
$T_0$'s cosine. $T_1$ adds a $-1$ in the top right, lowering the cosine
to $64/65$ while routing the effect of $b$ through the first score.

**If the live first score has slope 4 in $a$,** you held the gate fixed.
The first score is $4a^2$ near $x$. Its derivative is 8 there. One active
rank-two transform matches the entire Jacobian. Compactness here counts
active features or transforms. A matrix can cost more to store and apply
than a vector.

**Transfer.** Every ReLU stays active along this path. The layer's margin
changes by $8t-7t=t$. The change for the live transform is
$4(1+t)^2-7t(1+t)-4=t-3t^2$. At $t=1/3$ the live effect is zero.
The signs are opposite exactly for $1/3<t\le1/2$ on the tested path.
At $t=1/2$ the two changes are $+0.5$ and $-0.25$.
Even **identical Jacobians** at the start leave the quadratic term free.
Test the signed effect at the size of the intended edit.

</details>

The preliminary [MOLT study, ML performance](https://transformer-circuits.pub/2025/bulk-update/index.html#:~:text=ML%20performance)
reports Jacobian cosines on an 18-layer model. Its Haiku comparison concerns
reconstruction. This toy tests the meaning of the metric. The rank-one
bound adapts the nuclear-norm ball example from
[TTIC 31070, lecture 11, slide 15](https://zhiyuanli.ttic.edu/convex-optimization-site/slides/lecture11_slides.pdf#page=15).
That ball consists of weighted averages of unit rank-one matrices.
No average can score a higher dot product than its best member.
