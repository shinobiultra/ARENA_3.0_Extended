# Mechanistic interpretability qualifying exam

**Estimated time** 105 minutes of work plus 10 minutes to check your answers. Each of the five parts is worth 20 points. Problems within a part take progressively more judgment. Try one part per sitting if you prefer. Solutions are folded below each question.

**Prerequisites** [Track mathematics](math.md), including multivariable calculus, matrix algebra through SVD, basic likelihood and probability, transformer forward passes, activation patching and policy gradients. Use paper, a calculator and a short Python script for arithmetic. Give the derivation before checking the number. For an oral version, ask a colleague to change one assumption in the last problem of each part.

**Scoring** Award half of each problem's points for correct mathematics and half for reasoning, assumptions and proposed checks. Suggested practice target 80/100 with at least 14 in each part. Try a part before following its review links. Retry missed skills on a later day with changed numbers using the [guide to spaced returns](note.md). All experimental data here are invented for the exam.

## 1 · From attention gradients to workspace lenses

*20 minutes. Use column vectors.* Review [M02](math.md#m02), [M04](math.md#m04), [M05](math.md#m05), [M09](math.md#m09).

### 1A · An attention head gets feedback · 5 points

Two keys are the standard basis vectors in $\mathbb R^2$. The query is $q=(\sqrt{2}\log 2,0)^\top$. Let $s_i=q^\top k_i/\sqrt{2}$, $a=\operatorname{softmax}(s)$, $v=(3,0)^\top$ and $z=a^\top v$. A binary classifier with fixed bias $b$ predicts positive-class probability $p=\sigma(z+b)=0.8$, where $\sigma$ is the logistic sigmoid. The label is positive. For cross-entropy loss $L$, find $a,z,\nabla_q L$ and $\nabla_v L$. How could you detect a missing softmax cross-term?

<details>
<summary>Worked solution</summary>

The scores are $(\log 2,0)$, so $a=(2/3,1/3)$ and $z=2$. Since $L=-\log p$ and $dp/dz=p(1-p)$, the classifier contributes $\partial L/\partial z=p-1=-1/5$. Differentiating the normalized exponential gives

$$
\frac{\partial z}{\partial s_i}=a_i(v_i-z),\qquad
\nabla_s L=(-2/15,2/15)^\top.
$$

Thus $\nabla_q L=\nabla_s L/\sqrt{2}$ and $\nabla_v L=(-2/15,-1/15)^\top$. A shared shift to the scores leaves attention unchanged. The score gradients must sum to zero. A centered finite difference along $(1,1)$ should vanish. Also check a contrast direction to rule out a completely detached graph.

</details>

### 1B · A direction can disappear at readout · 7 points

Take $N(h)=h/r$ with $r=\sqrt{h^\top h/2+\epsilon}$ and no learned gain. At $h=(1,3)^\top$, derive the Jacobian-vector product for any $u$. Evaluate it on $h$ and on $(3,-1)^\top$ at $\epsilon=0$. What changes with positive $\epsilon$? Would a LayerNorm without learned affine terms respond to adding the same constant to both entries?

<details>
<summary>Worked solution</summary>

Differentiate $r^2$ to obtain $dr[u]=h^\top u/(2r)$. The product rule then gives

$$
DN(h)[u]=\frac{u}{r}-\frac{h(h^\top u)}{2r^3}.
$$

With $r=\sqrt{5}$, the radial result is zero and the orthogonal result is $(3,-1)^\top/\sqrt{5}$. For $\epsilon>0$ the radial product is $\epsilon h/r^3$ while the orthogonal one remains $u/r$ with the new $r$. LayerNorm subtracts the mean, so a shared shift cancels exactly, including with positive $\epsilon$. A pre-normalization intervention can look large yet barely change the readout. Log the actual post-normalization change.

</details>

### 1C · Three maps with three meanings · 8 points

A causal two-position suffix maps scalar source states to $F_1=2x_1$ and $F_2=2x_2+x_1^2$. At $(x_1,x_2)=(2,1)$, compute the same-position mean derivative and the J-Lens convention that sums over targets then averages over sources. Check the latter by perturbing both inputs. A simplified J++ fit instead combines two modified-backward expert maps 2 and 5 with weights $-1/2$ and $3/2$. Find the result. Which values must match finite differences? What can a held-out assessment establish?

<details>
<summary>Worked solution</summary>

The Jacobian with output rows is

$$
DF=\begin{pmatrix}2&0\\4&2\end{pmatrix}.
$$

The mean diagonal is 2. Summing down columns and averaging gives $(6+2)/2=4$. For $g(t)=[F_1(x+t\mathbf 1)+F_2(x+t\mathbf 1)]/2$, the symmetric difference $[g(\delta)-g(-\delta)]/(2\delta)$ equals 4. Testing only same-site derivatives gives 2.

The fitted scalar is $-1+7.5=6.5$. Signed weights allow extrapolation. Relevance-propagation rules change the backward calculation, and fitting weights targets a readout score. That combination has no obligation to equal a derivative of this forward function. Even a true J-Lens averaged over many prompts need only match a correspondingly averaged derivative. Test readout on disjoint entities with equal vocabulary filters and a frozen layer rule. Test causal usefulness separately by editing a predicted intermediate and measuring a held-out effect.

</details>

## 2 · Superposition, dictionaries and low-variance signals

*22 minutes. Keep sums and per-coordinate means distinct.* Review [M06](math.md#m06), [M08](math.md#m08), [M10](math.md#m10).

### 2A · A sparse code with a trainable decoder · 5 points

A nonnegative scalar code minimizes $(2-z)^2+\lambda z$ with a unit scalar decoder and $\lambda=1$. Find the optimum. Now let the decoder weight $d$ vary and minimize $(2-dz)^2+z$. Show why this changes the problem. Does a one-active-feature cap resolve the scaling freedom?

<details>
<summary>Worked solution</summary>

The derivative is $2(z-2)+1$, giving $z=1.5$ and loss $1.75$. With a free decoder take $d=c>0$ and $z=2/c$. Reconstruction is exact and the penalty tends to zero as $c$ grows. No finite pair attains zero. A cap on active features leaves every pair in this sequence feasible. Fixing decoder column norms removes this freedom. A top-k model can still trade code size against decoder norm even if the objective omits the amplitude penalty.

</details>

### 2B · One principal component or two coordinates? · 7 points

Consider centered observations

$$
X=\begin{pmatrix}2&0\\-2&0\\0&1\\0&-1\end{pmatrix},\qquad
y=(0,0,1,-1)^\top.
$$

Find the singular values and variance fraction retained by the first PC. Compare the summed squared training errors of least squares on that PC and full ridge regression minimizing $\|Xw-y\|^2+2\|w\|^2$. What finding about this representation survives a nonzero rescaling of the second coordinate?

<details>
<summary>Worked solution</summary>

$X^\top X=\operatorname{diag}(8,2)$, so the singular values are $\sqrt 8$ and $\sqrt 2$. The first PC retains $8/10=80\%$ of the variance. Its scores $(2,-2,0,0)^\top$ are orthogonal to $y$, so the least-squares prediction is zero and its summed squared error is 2. Ridge gives

$$
w=(X^\top X+2I)^{-1}X^\top y=(0,1/2)^\top.
$$

Its prediction is $y/2$, summed squared error $1/2$ and penalized objective 1. The target remains perfectly linearly decodable without regularization after any nonzero rescaling. PCA ordering and fixed-penalty ridge predictions can change. Generalization and causal use remain open.

</details>

### 2C · When should three features share two dimensions? · 8 points

Three independent binary features each turn on with probability $p$. Columns of $W\in\mathbb R^{2\times3}$ are unit vectors spaced 120 degrees apart. Decode with $\hat x=\operatorname{ReLU}(W^\top W x)$. Compare expected summed squared error with a baseline that stores two features exactly and always predicts zero for the third. For which $p$ does the triangular arrangement win? Give one reason this threshold need not apply to a trained SAE.

<details>
<summary>Worked solution</summary>

The Gram matrix has diagonal 1 and off-diagonal $-1/2$. Zero and singleton inputs reconstruct perfectly. With two active features the output on each active coordinate is $1/2$, so the total error is $1/2$. When all are active the column sum vanishes and the error is 3. Thus

$$
E_{\triangle}=\tfrac12\,3p^2(1-p)+3p^3
=\tfrac32p^2(1+p),\qquad E_{\mathrm{axes}}=p.
$$

For $p>0$, solve $3p^2+3p-2<0$. The triangle wins for $0<p<(\sqrt{33}-3)/6\approx0.4574$. There is a tie at zero and the positive root. This compares two fixed designs. Correlated activations, learned biases, amplitude variation or unequal feature importance change the loss balance. It gives no global optimality theorem.

</details>

## 3 · Interventions and what the image really supports

Review [M13](math.md#m13), [M14](math.md#m14), [M16](math.md#m16), [M23](math.md#m23) and [M24](math.md#m24).

*21 minutes. Positive margins favor the correct answer.*

### 3A · Why restoration fractions can mislead · 5 points

A corrupted run scores $-2$ on the answer logit margin. Patching site A from the clean run yields $+1$, patching B yields 0 and patching both yields $+2$. The clean run scores $+2$. Compute normalized restoration for each intervention and the interaction on the raw margin scale. Does full joint restoration prove necessity?

<details>
<summary>Worked solution</summary>

Divide the improvement over $-2$ by the clean gap 4. A restores $3/4$, B restores $1/2$, and the pair restores 1. The interaction is $2-1-0+(-2)=-1$. The sum of individual restorations exceeds the joint effect. Full restoration on this metric shows that these patches suffice in this corrupted context. Test necessity by removing the relevant information in clean runs with matched replacements, checking for alternate paths and measuring collateral damage. When the denominator is near zero, report the raw margin instead.

</details>

### 3B · Minimum norm versus a sparse edit · 7 points

Two linear readouts of a residual state have row matrix

$$
D=\begin{pmatrix}1&0&1\\0&1&1\end{pmatrix}.
$$

You want the change $(1,1)^\top$. Find the minimum Euclidean norm edit and a one-coordinate solution. A hidden alternative mechanism reads $g^\top h$ from the residual state $h$, with $g=(1,1,-1)^\top$. Compute its change under both edits. Design an equal-norm test that can distinguish the mechanisms.

<details>
<summary>Worked solution</summary>

All feasible edits are $\delta=(1-t,1-t,t)^\top$. Minimize $2(1-t)^2+t^2$ to get $t=2/3$. Thus the minimum-norm edit is $(1/3,1/3,2/3)^\top$ with squared norm $2/3$. The sparse edit $(0,0,1)^\top$ has squared norm 1. The hidden readout changes by 0 and $-1$, respectively. Both edits agree on the measured readouts.

Use the null direction $g$ since $Dg=0$. Add and subtract $g/3$ from the minimum-norm edit. The two resulting edits have equal norm because the minimum-norm solution is orthogonal to $g$. They preserve the intended change and move the hidden readout by $\pm1$. A behavioral difference challenges the sufficiency of the two measured readouts. Verify those readouts after normalization. Other unmeasured changes could still explain the difference.

For example, set $h=g$. After adding the two edits, the mean squares of the resulting states are $2$ and $2/3$. With gain-free RMS normalization and zero epsilon, the readouts become $(1,1)^\top/\sqrt{2}$ and $(1,1)^\top/\sqrt{2/3}$. They no longer match. Equal edit lengths control only one possible explanation.

</details>

### 3C · Which part of the caption counts? · 8 points

A VLM matches ten marked patches in each of ten independent scenes to token occurrences from a causally masked text decoder. Freeze these ten occurrences per scene. Compare each marked patch with its own match and with one from a fixed within-scene permutation. A judge blind to assignment sees the marked patch in context.

Under a broad rule, the full sentence must be relevant to the marked patch. It can describe the patch through its surroundings. This gives 80 true and 70 shuffled passes. The strict rule requires the prefix through the retrieved token, inclusive, to name an object at the mark. It gives 42 and 18.

Calculate the two improvements. Do the totals determine a paired sign-test p-value across scenes? What records would you keep? Propose a design distinguishing local visual evidence from caption completion and false conversational history.

<details>
<summary>Worked solution</summary>

The broad difference is 10 percentage points and the strict difference is 24. The 14-point change mixes locality and prefix visibility. Vary them independently in a two-by-two judgment design. A decoder state at token $t$ cannot encode a future suffix by attending to it, though it may predict likely continuations. Compare the same retrieved token with its prefix, original suffix and a plausible substituted suffix.

Keep both judgments for each patch, its coordinates and scene ID, the permutation, token positions and the spans shown. Under the strict rule, both assignments could pass on 0 to 18 patches, leaving 24 to 60 discordant pairs. The totals of 42 and 18 allow both rows below. Each pair counts accepted true and shuffled assignments in one scene.

| Counts by scene | Scenes where true wins | Ties | Two-sided sign-test p-value |
|---|---:|---:|---:|
| Three $(10,2)$, six $(2,2)$, one $(0,0)$ | 3 | 7 | $2/2^3=0.25$ |
| Eight $(4,2)$, two $(5,1)$ | 10 | 0 | $2/2^{10}\approx0.00195$ |

Drop ties. Under the null of independent fair signs, the chance that all $n$ remaining scenes favor the same side is $2/2^n$. The test gives the same weight to a one-patch win and a ten-patch win. Try the [scene resampling workshop](math_studio.md#bootstrap) to study the size of the difference.

Cross matched object insertion or removal with independently randomized history, keeping crop and template fixed. Check that the local readout follows the visual treatment, then exchange those visual states between matched examples and measure answer changes against equally sized off-object patches. A scene prior could explain good retrieval without local causal use.

**Scoring example.** Give two points for both gains, two for showing why the totals leave the test undetermined, two for the paired records and crossed judgments, and two for an intervention with a rival control.

</details>

## 4 · Policy gradients, GRPO and verbalizer incentives

*22 minutes. Use natural logarithms except when an equivalent base makes normalization simpler.* Review [M18](math.md#m18), [M19](math.md#m19), [M20](math.md#m20), [M21](math.md#m21).

### 4A · A two-sample baseline · 5 points

A policy chooses $a\in\{0,1\}$ with $P(a=1)=p=\sigma(\theta)=1/4$. Reward is $a$. Compute the exact policy gradient. Estimate it from two independent samples by averaging $(a_i-p)(a_i-\bar a)$ using the mean of those same two rewards. Find its expectation and one fix. Ignore variance normalization.

<details>
<summary>Worked solution</summary>

$\mathbb E[a]=p$, hence $\partial_\theta\mathbb E[a]=p(1-p)=3/16$. The score function is $a-p$. For either sample the other reward is independent of its score, which has mean zero. Subtracting the shared mean therefore removes half the desired expectation, giving $3/32$. A leave-one-out baseline uses only the other reward and restores $3/16$. More generally a shared mean leaves the factor $(G-1)/G$ for $G$ independent samples. This correction alone does not address random standard deviations or clipping.

</details>

### 4B · Two reconstruction rewards · 7 points

For a single activation, four sampled descriptions give squared reconstruction errors $(1,2,4,16)$. Compute standardized group advantages under $r=-e$ and $r=-\log e$ using the population standard deviation and zero stabilizer for this nonconstant group. For the third sample take policy ratio 1.3 and PPO clip width 0.2. Which surrogate branch controls the update in each case? What if all errors tie?

<details>
<summary>Worked solution</summary>

For raw negative errors, the mean is $-5.75$ and standard deviation $6.0156$. Advantages are approximately $(0.790,0.623,0.291,-1.704)$. For negative log errors, divide all rewards by $\log 2$ to obtain $(0,-1,-2,-4)$ without changing standardized values. The advantages are $(1.183,0.507,-0.169,-1.521)$.

The maximized surrogate takes $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$. At 1.3 the positive advantage gives the flat clipped branch $1.2A$. The negative advantage gives $1.3A$, which still pushes the ratio downward under gradient ascent. The preference order survived, but the third candidate crossed the mean. Tied finite rewards give $0/0$ with zero stabilizer. Use a positive denominator stabilizer or skip the group, yielding zero relative signal. If errors can be zero, also specify a floor before taking logs. A separate KL regularizer can still act.

</details>

### 4C · What survives the verbalizer? · 8 points

Let $s,c$ be independent uniform signs. A donor state is $h=(s,0.1c)^\top$. The verbalizer's description $Z$ always reports $s$. Its reconstructor returns $(s,0)^\top$. The donor produces a binary output with logit $20h_2$. Compute the fraction of total variance explained relative to zero and the mean absolute change in output probability on reconstruction. Do these facts determine the best accuracy for predicting $c$ from $Z$? Justify your answer. How would you check during GRPO training where the cue was lost?

<details>
<summary>Worked solution</summary>

The total expected squared norm is 1.01 and the residual error is 0.01. Explained variance is $1-0.01/1.01\approx99.01\%$. The original probability is $\sigma(2)$ or $\sigma(-2)$ and the reconstructed probability is $1/2$. Both cases change by $\sigma(2)-1/2\approx0.381$.

Two descriptions give these same numbers. With $Z=s$, independence limits cue accuracy to 50%. With $Z=(s,c)$, a reader can recover $c$ perfectly even if the reconstructor ignores it. The reconstruction alone leaves the accuracy undetermined.

Hold $s$ fixed and swap $c$. Check all four toy states. Compare what an independent reader can recover from the descriptions with what the reconstructor returns and how the donor's output changes. A weak reader can miss a real cue, so check it on descriptions known to contain $c$. During each grouped update score candidates against a frozen reconstructor snapshot. Compare supervised training, grouped updates with a fixed reconstructor and joint training. Keep a separate behavioral evaluation for any training changes you choose.

**Unscored follow-up.** What if the reconstructor minimizes population squared error over all functions of $Z$? By [M21](math.md#m21), its second coordinate must equal $0.1\,\mathbb E[c\mid Z]$. A zero there forces equal probabilities for the two signs at each observed description, so the best accuracy is 50%.

</details>

## 5 · Monitoring, multiplicity and recurrent depth

*20 minutes. State the sampling unit before computing any interval.* Review [M22](math.md#m22), [M24](math.md#m24), [M25](math.md#m25), [M26](math.md#m26).

### 5A · Searching seven layers · 4 points

Under the null, seven layers give independent p-values, each uniform on $[0,1]$. How often does at least one layer give $p<0.05$? Give a per-layer threshold that controls the familywise error rate at 5% under arbitrary dependence and an alternative using a validation set.

<details>
<summary>Worked solution</summary>

All seven p-values are at least 0.05 with probability $0.95^7$, so the chance of at least one below it is $1-0.95^7\approx30.17\%$. With independent conservative p-values, this becomes an upper bound. By the union bound, a per-test level $0.05/7\approx0.00714$ controls the familywise rate even with dependence. Alternatively freeze the selected layer and all preprocessing on a disjoint validation set and test once on unseen independent examples. Repeatedly opening that test set erodes the guarantee.

</details>

### 5B · Perfectly correlated patches · 4 points

Four independent scenes each contribute four patches with identical signs within scene. Three scenes show improvement and one shows decline. Under independent symmetric scene signs, compute the exact one-sided sign-test probability. What would pretending that 16 patches were independent give?

<details>
<summary>Worked solution</summary>

With four scenes the upper tail is $(4+1)/2^4=0.3125$. The incorrect patch analysis gives

$$
2^{-16}\sum_{j=12}^{16}\binom{16}{j}
=2517/65536\approx0.0384.
$$

The spurious certainty comes entirely from duplicating the unit of evidence. If scenes share a source video or a common generator seed, independent units may sit at a higher level still.

</details>

### 5C · A monitor with too many false alarms · 6 points

A controlled proxy for hidden cue use has prevalence 0.5%, sensitivity 80% and false positive rate 2%. Find expected true and false alarms per 100,000 trials. What false positive rate would give at least 50% precision? If you observe zero false alarms, how many independent negative examples are needed for a one-sided exact 95% upper bound below that target? Treat sensitivity and prevalence as fixed.

<details>
<summary>Worked solution</summary>

There are 500 positive cases, 400 true alarms and $99{,}500\times0.02=1{,}990$ false alarms. Precision is $400/2{,}390\approx16.74\%$. Let $f$ be the false positive rate. Equal numbers of true and false alarms require $f=400/99{,}500\approx0.0040201$. Smaller rates improve precision.

With zero observed errors in $n$ independent negatives, solve $(1-f_U)^n=0.05$. The exact upper bound is $1-0.05^{1/n}$. Requiring it below the target gives $n>\log(0.05)/\log(1-400/99{,}500)$, so the smallest integer is **744**. This assumes a frozen threshold and representative independent negatives. Unknown prevalence, sensitivity uncertainty and deployment shift all matter.

</details>

### 5D · Did recurrence make reasoning less observable? · 6 points

The same recurrent model is run at two and six internal steps on 200 matched items. A randomized cue swap changes the answer on 100 items at two steps and 50 at six. Among those changed items, the explanation before the swap mentions the cue on 60 and 20 respectively. Compute the rate of cue-sensitive but unmentioned behavior across all items and the mention rate conditional on sensitivity. Is either a causal estimate of purposeful concealment? Design the next test.

<details>
<summary>Worked solution</summary>

Across all items the unmentioned sensitive rates are $(100-60)/200=20\%$ and $(50-20)/200=15\%$. Conditional mention rates are $60/100=60\%$ and $20/50=40\%$. The sensitive groups can differ. Suppose the 50 sensitive items at six steps were also sensitive at two. They could have had the same 20 mentions both times, with the other 40 earlier mentions coming from the 50 items sensitive only at two steps.

Use fixed weights, a model with genuine recurrent computation, matched decoding noise and an independently varied external token budget. Randomize run order and cue assignment. Record the paired transitions, including always-sensitive and never-sensitive cases, task performance, response length and calibrated internal readouts at homologous steps. Intervene on a proposed cue pathway and include irrelevant cues. A cue swap can change an answer through several mechanisms. Neither the aggregate rates nor a missing mention establish intent.

</details>

**Final oral prompt (unscored).** Pick the answer you trust least. State one observation that would overturn it and one confound that would remain even then. In W60, repeat this challenge on your own main figure. Give a colleague the command to reproduce it and defend the narrowest claim that survives their strongest objection.
