# Four methods to try in place of a weekly comparison

Pick one problem. Keep the table and one sentence on what would overturn your
conclusion. All values are invented. Allow about ten minutes with pencil or Python.

## W29 · Could the prompt be doing all the work?

<a id="w29"></a>

Give an activation reader two inputs, the prompt bit $P$ and a recorded state
$D$. It predicts the binary target $Y$ perfectly. A reader given only $D$ is
at chance. You are considering dropping the activation hook to save time.

**Predict first.** Does this accuracy gap tell you what breaks if you drop the hook?

Take all four pairs $(Y,P)$ equally often and set $D=Y\oplus P$ (exclusive OR).
Make a four-row table. Compute the uncertainty in $Y$ given each input alone
and then both together. Use one bit for a balanced binary choice and zero for
a certain one. Repeat for a second population where $P=Y$ is balanced and
$D$ is an independent fair coin. Compare the gain from adding $D$ **to the
prompt** in each population. What should you shuffle?

<details><summary>Check both readers</summary>

| Y | P | D in the first population | Recovered from P ⊕ D |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 |
| 1 | 0 | 1 | 1 |
| 1 | 1 | 0 | 1 |

In both populations the state-only optimum gets 50% and the joint optimum gets
100%. In the first, $H(Y\mid D)=H(Y\mid P)=1$ bit and $H(Y\mid P,D)=0$.
In the second, $H(Y\mid D)=1$ bit and both prompt-conditioned entropies are
zero. The conditional information $I(Y;D\mid P)$ is the uncertainty removed by
the state once the prompt is known. It is one bit in the first and zero in
the second. Dropping the hook hurts only the first reader.

Shuffle states independently within each prompt value, keeping prompts and
targets paired. The first fixed joint reader falls to chance in expectation.
The second can ignore the swap. In a real experiment, fit a prompt-only rival
on the same training split and hold out entire templates. A gap for a finite
decoder measures what that decoder can recover. It cannot identify what the
original model used to generate its answer.

</details>

An ARENA exercise drawing on conditional information in
[MIT 6.441 · Information Theory, chapters 2 and 3](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/).

## W30 · When should an activation reader offer both answers?

<a id="w30"></a>

W30 compares readers at a fixed answer coverage. Here, use a separate calibration
set to decide which labels belong in the answer set. Restrict the example to
answerable cases with true label A or B. Ask a human to review sets with two
labels or zero labels.

**Make a prediction first.** Can a reader that assigns A probability 0.55
still have grounds to keep both A and B in play?

Freeze the reader before calibration. Its nine sorted calibration scores
$s=1-p_{\rm true}$ are 0.05, 0.12, 0.18, 0.24, 0.30, 0.36, 0.41, 0.60 and 0.73.
Choose the $k$th smallest score with $k=\lceil(n+1)(1-\alpha)\rceil$, using
$\alpha=0.20$. Include a candidate when $1-p_{\rm candidate}\le s_{(k)}$.
Compute the sets for probabilities $(0.76,0.24)$, $(0.55,0.45)$ and
$(0.25,0.75)$. Compare with a rule that always emits the higher-scoring label.

**Transfer.** Ask for 95% coverage using just those nine calibration items.
If the requested index exceeds the panel size, return the whole label set.
Explain why changing the templates could still break the original 80% target.

<details>
<summary>Worked answer</summary>

The index is 8 and the cutoff is 0.60. A candidate needs probability at least
0.40, so the sets are $\{A\}$, $\{A,B\}$ and $\{B\}$. The higher-score rule
emits A, A and B. When calibration and the new case are exchangeable, the
new true-label score's rank among ten scores is uniform in the absence of
ties. Keeping ranks through 8 gives 80% marginal coverage, with an inclusive
cutoff giving conservative coverage for ties. The guarantee averages over
calibration and new cases. Track errors among singleton answers separately.

At 95%, the index is 10 and all predictions must return both labels under
this rule. To challenge transfer, hold out a whole new template family. If it
systematically gives true labels probability 0.35, their scores are 0.65.
The old rule misses every one. The new family has changed the score
distribution, so retain the original table and report new coverage explicitly.

</details>

An original example using split conformal prediction from
[UC Berkeley Stat 241B / CS 281B · Conformal Prediction](https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf).


## W38 · When do four steering calls give the wrong sign?

<a id="w38"></a>

Use the same style margin as W38. Hold the steering magnitude fixed.
Let $S$ denote the sign of the edit, $T$ distinguish two prompt templates, and
$D$ distinguish two donor families. All take values $-1$ or $+1$. Budget four
calls, taking both values of $S$ and $T$ but setting $D=ST$.

**Make a prediction first.** The four margins equal $2S$. Would you conclude
that a positive edit raises the margin under both donor families?

Two rival rules fit the four observations. The first is $m=2S$. The second
is $m=-S+3TD$. Predict the mean margin at $S=+1$ minus the mean at $S=-1$
under the complementary four calls with $D=-ST$. The observed difference
in that second batch is −8 logits. Combine both batches and calculate the
effect of $S$ averaged over the two templates and donors. Hold prompts,
weights and readout settings fixed across batches.

**Transfer.** You can make only one new call. Reuse the $S=T=D=+1$ observation
and change only $S$. What value would disprove the first rule on this pair?

<details>
<summary>Worked answer</summary>

In the first batch $TD=S$. The two terms in the second rule collapse to $2S$,
so the +4-logit contrast cannot distinguish them. In the complementary batch
$TD=-S$. The rules predict +4 and −8 logits respectively. The observed −8
overturns the positive-steering conclusion. Across eight balanced calls the
effect of $S$ is $(4-8)/2=-2$ logits. The first design confounds the sign of
the edit with a template-by-donor interaction, even though each factor occurs
equally often at each level.

In the one-call transfer, $S=-1,T=D=+1$ gives −2 under the first rule and +4
under the second. The latter creates a local sign contrast of $2-4=-2$.
On a real reader, treat that pair as a diagnostic and report the full
balanced contrast for a claim across both templates and donors.

</details>

Penn State STAT 503 introduces fractional factorial design. This original
steering comparison uses the complementary-fraction construction in
[NIST’s Engineering Statistics Handbook · Mirror-image foldover designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3381.htm).


## W52 · Do you need to materialize the vocabulary?

<a id="w52"></a>

W52 measures the memory cost of saving versus streaming activations. Here
both methods receive the same 64 saved residual rows of width 1,024 after
normalization. A fixed bias-free readout has 4,096 output columns. The
evaluation consumes only the A-minus-B margin per row.

**Make a prediction first.** Which measurement would change if you read one
precomputed vector $u_A-u_B$ instead of forming all logits?

Check the result for $h=(1,2)$, $u_A=(2,1)$ and $u_B=(-1,3)$. For the full batch,
count two operations per multiply-accumulate and four bytes per float.
For a cold pass assume that inputs and weights are each read once from main
memory and outputs are written once. The full method writes the complete
logit matrix. The simpler method reads a precomputed difference vector and
writes only the margins. Estimate the slower of compute and memory time for
each at 1 TFLOP/s and 20 GB/s. Include vector preparation if the readout
changes every batch.

**Transfer.** The caller now needs the vocabulary winner. Add a third column
$u_C=(10,0)$ to the example. Does the same shortcut still give the endpoint?

<details>
<summary>Worked answer</summary>

The full logits give $4-5=-1$. The dot product with $(3,-2)$ also gives −1.
The readouts are algebraically equivalent for the margin. Check floating-point
implementations within a stated tolerance.

| Method | Projection FLOPs | Bytes transferred | Compute floor | Memory floor |
| --- | ---: | ---: | ---: | ---: |
| Full logits | 536,870,912 | 18,087,936 | 0.537 ms | 0.904 ms |
| Difference vector | 131,072 | 266,496 | 0.000131 ms | 0.0133 ms |

Under the toy traffic assumptions the larger floor is memory time in both
rows. Use equal inputs and outputs to measure elapsed time. Cache reuse,
kernel overhead and other costs change the measured ratio. If the readout
changes every batch, a separate vector preparation adds 1,024 subtractions
and two column reads plus a vector write. Only compare timings with that
preparation included for the changing-readout scenario.

In the transfer case C scores 10 and wins. The A-minus-B margin stays −1
and cannot resolve the new endpoint. Save one such counterexample alongside
a successful equivalence check.

</details>

An original readout comparison using performance bounds from
[Cornell CS 6241 · Numerical Methods for Data Science, Performance Basics](https://www.cs.cornell.edu/~bindel/nmds/00-Background/02-Performance.html).
