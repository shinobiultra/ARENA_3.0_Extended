# Four methods to try in place of a weekly comparison

Pick one problem. Keep the table and one sentence on what would overturn your
conclusion. Allow about ten minutes for an invented puzzle. In W29, W30 and W52
you can spend another fifteen minutes testing your answer. The first two use
saved measurements of trained GPT-2 readers on generated sentences. The third
uses a numerical example. All three checks run offline with Python and NumPy
in the course checkout. The prompts include enough data to work by hand.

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

### Can different sentences explain the two effects?

A reviewer objects to W29. “One group of sentences is sensitive to the place,
another to the thing. No sentence responds to both.” Can you answer with the
table you already have?

Take *In the office, Emma left the drink.* Change **only** the place, ask
“where?” and mark whether the answer changed. Go back to the original and
change **only** the thing. A change to a wrong answer still counts. The
question stays fixed and the reader sees a new GPT-2 state each time.
For example, if you get *drink*, *drink*, *key*, mark **thing only**.

Here are the changes in the answers to “where?” from B06's saved W29
run. The same 200 facts appear in each order. Only the reader's training
seed changes between fits.

| Seed | Word order | Changed after swapping place | Changed after swapping thing |
|---:|:---|---:|---:|
| 0 | Place last | 200 | 2 |
| 0 | Place first | 78 | 188 |
| 1 | Place first | 73 | 192 |

**Predict first.** Do the totals imply that at least 60 sentences respond
to both edits in each place-first run? Start with a four-column table for
seed 0. Put the smallest possible count under “both” and fill in “place
only”, “thing only” and “neither”. Repeat at the largest
possible count. Check that the columns sum to 200. Try the place-last control,
then the second fit. Give the reviewer the strongest statement common to all
compatible tables.

**Try it yourself.** Replace the thing swap by a person swap. On place-first
sentences it changes 61 answers for seed 0 and 45 for seed 1. Predict whether
the disjoint-groups objection is still tenable. Check both versions from the
repository root, using the course environment.

```bash
python -m research_track.labs.course_cases swaps
python -m research_track.labs.course_cases swaps --other person
```

Which extra column would you ask the authors to save?

<details><summary>Check both readers and reply to the reviewer</summary>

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

**Reply to the reviewer.** The place-first reader changed on 78 place swaps
and 188 thing swaps at seed 0. That's 266 changes across 200 sentences.
Even if every sentence changed once, 66 would have to change twice. At
most all 78 place changes can overlap.

| Seed 0, place first | Both | Place only | Thing only | Neither |
|:---|---:|---:|---:|---:|
| Smallest overlap | 66 | 12 | 122 | 0 |
| Largest overlap | 78 | 0 | 110 | 12 |

For counts $a,b$ on the same $n$ rows, the endpoints are
$\max(0,a+b-n)$ and $\min(a,b)$. You can also find them by enumerating every
nonnegative table.

```python
def compatible(n, a, b):
    for both in range(min(a, b) + 1):
        neither = n - a - b + both
        if neither >= 0:
            yield both, a - both, b - both, neither
```

The place-last control fixes the overlap at just 2. At seed 1, place first,
the range is 65–73. Both fits rule out disjoint groups for the place-first
thing comparison. For person swaps the ranges are 0–61 and 0–45. Disjoint
groups now fit, and so do overlapping groups.

These bounds describe missing pairings on these prompts. They say nothing
about sampling uncertainty or whether a changed answer became correct. Save
the base sentence ID beside each edit and its output to measure the actual
overlap. The two fits could still respond to different sentences. Two place
swaps recreate other sentences in the original panel. W29 keeps those rows
when counting changed answers but excludes them from its separate new-place
accuracy, leaving 198 swaps. This check reuses the saved
swap rates in `research_track/blocks/B06/results/W29.json`. Three decimal
places suffice here. One extra change in 200 shifts a rate by 0.005.

</details>

An ARENA exercise drawing on conditional information in
[MIT 6.441 · Information Theory, chapters 2 and 3](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/).
For the overlap argument, use the union rule in
[UC Berkeley SticiGui · Probability](https://www.stat.berkeley.edu/~stark/SticiGui/Text/probabilityAxioms.htm).

## W30 · When should an activation reader offer both answers?

<a id="w30"></a>

W30's short exercise compares readers at fixed answer coverage. Here, use a
separate calibration set to decide which labels belong in the answer set. Restrict the example to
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

### How many changed endings can you afford?

Take the review decision back to W30. Add *in the rain* just before the
full stop in *Emma left the drink.* For this experiment the sentence still
has no named place. A trained GPT-2 reader answers “where?” or says *unknown*.
Each policy forwards a single answer only when it meets its confidence
threshold. Every *unknown* and every withheld answer goes to review. W30
uses this single-answer rule, so the set-coverage guarantee above doesn't
apply.

Use one unit of cost for review, five for forwarding a wrong answer and
zero for forwarding a right one. For instance, forwarding ten answers with
two errors costs as much as reviewing all ten. The costs are assumptions.
Both policies use seed 0. Base trained on the original sentences and Varied
saw extra endings during training. They chose their cutoffs on the same
calibration panel, separate from the test rows. Keep both cutoffs fixed.

| Test ending | Base forwarded | Base wrong | Varied forwarded | Varied wrong |
|:---|---:|---:|---:|---:|
| None | 109 | 0 | 118 | 0 |
| *in the rain* | 7 | 1 | 149 | 127 |
| *by accident* | 62 | 62 | 82 | 64 |

Each ending uses the same 240 submissions, half with a named place. Five
prompts without a place occur twice, giving 235 distinct texts per ending.
Keep both copies in the bill because both were submitted. For example, Base
forwarded seven answers in the rain panel and got one wrong. Its error rate
among forwarded answers is $1/7$. Its cost per submission uses all 240 rows.
The counts come from B06's
saved GPT-2 reader measurements in `research_track/blocks/B06/results/W30.json`.

**Predict first.** Which policy would you pick on plain sentences? Would
you keep it if just 2% ended *in the rain*? Derive the cost saved against
reviewing all 240. Find the smallest share of rain endings at which the two
policies tie. Assume that only the proportions change and that each row's
observed rates hold. Sketch the savings of both policies and full review
against the share. Write `saved(total, given, wrong, cost)` for the expected
savings per submitted prompt. Your check for a policy that forwards nothing
should work even though its error rate among forwarded answers is undefined.

**Try it yourself.** Swap *in the rain* for *by accident* at the same share.
Then test a batch made entirely of the new ending. Which policy, including
full review, should get that batch? Run the checks from your checkout.

```bash
python -m research_track.labs.course_cases review
python -m research_track.labs.course_cases review --ending "by accident"
python -m research_track.labs.course_cases review --ending "by accident" --share 1
```

A colleague credits the winning reader's training. What else changed?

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

**The cost forecast.** Forwarding $g$ answers with $w$ errors replaces $g$
reviews with $5w$ error cost. For a nonempty panel you can subtract the
actual bill from the cost of reviewing everything.

```python
def saved(total, given, wrong, cost):
    bill = (total - given) + cost * wrong
    return (total - bill) / total

assert saved(240, 0, 0, 5) == 0
```

With a fraction $p$ of rain endings, weight each row's savings by its
share of incoming prompts. Here are the expected savings per 240 submissions.

| Policy | Plain | Rain | Mixture | At 2% |
|:---|---:|---:|:---|---:|
| Base | 109 | $7-5=2$ | $109-107p$ | 106.86 |
| Varied | 118 | $149-635=-486$ | $118-604p$ | 105.92 |

Varied leads by 9 on plain sentences but loses 488 on rain sentences. Their
lines cross at $p=9/497$, about 1.81%. The gap at 2% is less than one review
per 240 prompts. Try `--cost 4` before defending a policy choice. Varied then
saves 108.46 against Base's 106.88.

For *by accident*, the changed rows save $62-310=-248$ and $82-320=-238$.
At 2% Varied still leads, 110.88 to 101.86. At 100%, reviewing everything
wins. Averaging error rates among forwarded answers with the prompt weights
would miss how many answers each policy forwards.

The comparison changes training **and** the fitted cutoff (about 0.960
versus 0.647). A follow-up could fix a common review budget on calibration
data and evaluate on fresh sentence families. Treat the crossover as a
sensitivity calculation. The published totals give no row-level pairings
for an uncertainty interval on the paired difference. These are repeated
views of the same submissions. The calibration panel also has repeats
(457 distinct texts in 480 submissions per ending). No reviewer was measured.

</details>

An original example using split conformal prediction from
[UC Berkeley Stat 241B / CS 281B · Conformal Prediction](https://www.stat.berkeley.edu/~ryantibs/statlearn-s24/lectures/conformal.pdf).
For the cost of deferring, see
[UC Merced CSE 176 · Losses and risks, §3.3](https://faculty.ucmerced.edu/mcarreira-perpinan/teaching/CSE176/2021-Fall/lecturenotes.pdf#page=10).


## W38 · When do four steering calls give the wrong sign?

<a id="w38"></a>

For this toy version of W38, define the style margin $m$ as the warm response logit minus the plain response logit. Hold the steering magnitude fixed.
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

### Would you replace the two logits?

A colleague wants to replace two projected logits by a single dot product
because the formulas agree in exact arithmetic. You get one chance to test
the claim before the original weights are stored in lower precision.

Use a tiny readout with $h=(1,k)$ for each integer $k$ from $-32$ to $32$
except zero, so the exact A-minus-B margin is $k$ in both designs below.
Predict A only for a strictly positive margin. Count ties separately.

| Design | $u_A$ | $u_B$ |
|:---|:---|:---|
| Shared constant | $(C,1)$ | $(C,0)$ |
| Shared multiple of $k$ | $(0,C+1)$ | $(0,C)$ |

Start with $C=2^{18}$. Then use $2^{27}$. In float32, adjacent values
just above $2^{27}$ are 16 apart and just below it are 8 apart. Round to
nearest, breaking halfway ties toward the even significand. For a smaller
analogy, with a spacing of four, $16+1$ rounds back to 16.

**Predict first.** For $k=1$ which implementation will still choose A in
each design at the larger scale? Implement all three in NumPy. Keep $h$ in
float32. Start with the original float64 columns each time.

1. Cast both columns to float32, compute the two logits, then subtract.
2. Cast the columns to float32 and subtract them before the dot product.
3. Subtract the columns in float64, cast their difference, then take the dot product.

Require zero decision disagreements with the exact reference on all 64
rows. Also report the maximum absolute margin error. Check the original
proposal at both scales. Then forecast what changes if a tie goes to A.
Use the course environment from your checkout to compare.

```bash
python -m research_track.labs.course_cases precision
python -m research_track.labs.course_cases precision --ties-to-a
```

Which quantity must you keep before discarding the original columns?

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

**The numerical check.** Here is one implementation for the shared constant.
Replace `weights` with `np.array([[0, C + 1], [0, C]], dtype=np.float64)`
for the second design.

```python
import numpy as np

k = np.r_[-32:0, 1:33]
h = np.column_stack((np.ones_like(k), k)).astype(np.float32)
C = 2**27
weights = np.array([[C, 1], [C, 0]], dtype=np.float64)
a, b = weights.astype(np.float32)
results = [
    (h @ a) - (h @ b),
    h @ (a - b),
    h @ (weights[0] - weights[1]).astype(np.float32),
]
for margin in results:
    print(np.max(np.abs(margin - k)), np.sum(margin == 0), np.sum((margin > 0) != (k > 0)))
```

All three recover every margin at $2^{18}$. At $2^{27}$, the triples below
give **maximum error, ties, wrong decisions** out of 64 rows.

| Shared term | Two logits | Cast then subtract | Subtract then cast |
|:---|:---|:---|:---|
| Constant | 8, 12, 8 | 0, 0, 0 | 0, 0, 0 |
| Multiple of $k$ | 32, 64, 32 | 32, 64, 32 | 0, 0, 0 |

For $k=1$ the first design loses the unit when storing the large logit.
Computing the difference vector first avoids that rounding. In fact, $C+k$
rounds to $C$ for $k=-4,\ldots,-1$ and $1,\ldots,8$. Changing the tie rule
moves the errors from the eight positive rows to the four negative ones.

In the second design, rounding $C+1$ already loses the distinguishing unit
**in the weights**. All 64 rows tie in the first two paths and either tie
rule misses half. Preserve the difference vector computed from the original
columns if the desired reference is the exact margin. If the task is to
reproduce the old float32 implementation bit for bit, even an improvement
can violate that contract. This deliberately extreme test measures numerical
agreement. It gives no timing or error rate for a trained language model.

</details>

An original readout comparison using performance bounds from
[Cornell CS 6241 · Numerical Methods for Data Science, Performance Basics](https://www.cs.cornell.edu/~bindel/nmds/00-Background/02-Performance.html).
For the numerical experiment, see
[Illinois CS 357 · Rounding and cancellation](https://cs357.cs.illinois.edu/textbook/notes/rounding.html).
