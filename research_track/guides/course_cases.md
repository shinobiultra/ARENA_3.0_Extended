# Six methods to try in place of a weekly comparison

Pick one problem. Keep the table and one sentence on what would overturn your
conclusion. In W31 and W48, allow 20 minutes with NumPy on a CPU. Copy the
starter into a fresh cell. You can work offline without the course checkout.

The other four puzzles take about ten minutes by hand. In W29, W30 and W52
you can spend another fifteen minutes testing your answer offline with Python
and NumPy in the checkout. W29 and W30 use saved measurements of trained
GPT-2 readers on generated sentences. W52 uses a numerical example.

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
runs. Both GPT-2 readers trained on sentences with the place last. We test
each reader on the same 200 facts in both orders.

| Seed | Word order | Changed after swapping place | Changed after swapping thing |
|---:|:---|---:|---:|
| 0 | Place last | 200 | 2 |
| 0 | Place first | 88 | 186 |
| 1 | Place first | 75 | 189 |

**Predict first.** Do the totals imply that at least 60 sentences respond
to both edits in each place-first run? Start with a four-column table for
seed 0. Put the smallest possible count under “both” and fill in “place
only”, “thing only” and “neither”. Repeat at the largest
possible count. Check that the columns sum to 200. Try the place-last control,
then the second fit. Give the reviewer the strongest statement common to all
compatible tables.

**Try it yourself.** Replace the thing swap by a person swap. On place-first
sentences it changes 65 answers for seed 0 and 47 for seed 1. Predict whether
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

**Reply to the reviewer.** With the place first, the seed 0 reader changed
its answer on 88 place swaps and 186 thing swaps. That's 274 changes across
200 sentences. Even if every sentence accounts for one change, 74 must
account for a second. At most all 88 place changes can overlap.

| Seed 0, place first | Both | Place only | Thing only | Neither |
|:---|---:|---:|---:|---:|
| Smallest overlap | 74 | 14 | 112 | 0 |
| Largest overlap | 88 | 0 | 98 | 14 |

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
the range is 64–75. Both fits rule out disjoint groups for the place-first
thing comparison. For person swaps the ranges are 0–65 and 0–47. Disjoint
groups now fit, and so do overlapping groups.

These bounds describe missing pairings on these prompts. They say nothing
about sampling uncertainty or whether a changed answer became correct. Save
the base sentence ID beside each edit and its output to measure the actual
overlap. The two fits could still respond to different sentences. Two place
swaps recreate other sentences in the original panel. The saved results
count all 200 swaps for answer changes and only 198 for the separate
new-place accuracy. Running W29 now counts all 200 for both questions.

The commands read the GPT-2 swap rates in `research_track/blocks/B06/results/`
from `W29.json` (seed 0) and `W29_models.json` (seed 1, trained on one
word order). Three decimal places suffice here. One extra change in 200
shifts a rate by 0.005.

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
| None | 114 | 0 | 118 | 0 |
| *in the rain* | 16 | 6 | 144 | 121 |
| *by accident* | 74 | 74 | 82 | 65 |

Each ending uses the same 240 submissions, half with a named place. Five
prompts without a place occur twice, giving 235 distinct texts per ending.
Keep both copies in the bill because both were submitted. For example, Base
forwarded 16 answers in the rain panel and got six wrong. Its error rate
among forwarded answers is $6/16$. Its cost per submission uses all 240 rows.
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

**Try it yourself.** At 2% rain, would you switch policies if an error cost
four reviews? Restore the cost to five and swap *in the rain* for *by accident*
at the same share. Then test a batch made entirely of the new ending. Which
policy, including full review, should get that batch? Run the checks from
your checkout.

```bash
python -m research_track.labs.course_cases review
python -m research_track.labs.course_cases review --cost 4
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
| Base | 114 | $16-30=-14$ | $114-128p$ | 111.44 |
| Varied | 118 | $144-605=-461$ | $118-579p$ | 106.42 |

Varied leads by 4 on plain sentences and trails by 447 on rain sentences.
Its lead is $4(1-p)-447p=4-451p$, so the policies tie at $p=4/451$, about
0.89%. At 2%, Base saves 5.02 more review units per 240 prompts. With
`--cost 4`, Base still wins, saving 111.56 against Varied's 108.84.

For *by accident* at cost five, the changed rows save $74-370=-296$ and
$82-325=-243$. At 2% Varied wins, 110.78 to 105.80. At 100%, reviewing everything
wins. Averaging error rates among forwarded answers with the prompt weights
would miss how many answers each policy forwards.

The comparison changes training **and** the fitted cutoff (about 0.909
versus 0.626). A follow-up could fix a common review budget on calibration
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


## W31 · Can you reuse the reader if every distance matches?

<a id="w31"></a>

A colleague offers you a shortcut. “If two models put the same prompts
the same distances apart, we can skip training the new adapter.” Would
you take the deal?

In [L22, Zhao et al., §3.3](https://aclanthology.org/2026.emnlp-main.520.pdf#page=4),
an adapter turns a donor model's state into inputs for a decoder. For the
Llama-3.1-8B-Instruct donor, [Table 2](https://aclanthology.org/2026.emnlp-main.520.pdf#page=6)
reports mean overall BERTScores of 0.369 for *UAV Qwen3-4B (Full)* and
0.346 for *UAV Qwen3-4B (AOT from Qwen)*. In the second run, the authors
freeze the decoder and its learned adjustment (LoRA) and fit a fresh
adapter on Llama states. Your colleague wants to skip even that last step.

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use a fresh Python cell with NumPy on a CPU. The links are optional.
We'll use invented states.

A prompt contains a badge $b$, either $+1$ for A or $-1$ for B, and two
numbers with difference $d=A-B$. Our toy always emits the larger side next.
Take *A = 5, B = 8, badge A*. The earlier badge says A and the next token
is B. Record two coordinates just before that token.

| Donor | Recorded state |
|:---|:---|
| Source | $(10b,d)$ |
| New | $(10b,-d)$ |
| Erased | $(10b,0)$ |

The frozen reader sees only the second coordinate. It says A for a strictly
positive value and B otherwise. The adapter can multiply this coordinate
by a single sign. Pick the sign that predicts more **next tokens** on
TRAIN, favoring $+1$ in a tie. Use both badges with each TRAIN difference
$-2,2$. On TEST use both badges with each of $-3,-1,1,3$. Start with
eight distinct number pairs, one per TEST row. For example, take
`A = np.arange(10, 90, 10)` and `B = A - d`. Only the differences enter
the states.

**Make a prediction first.** How many of eight next tokens will New get
right before and after the fit? Will Erased still have a distance
correlation above 0.99 with Source?

**Compare the maps.** For each donor write down the squared distance
between every pair of TEST states. For Source the squared distance from
$(-10,-3)$ to $(-10,-1)$ is 4. Changing just the badge would give 400. Compare the
28 entries above the diagonal with Source's 28 using Pearson correlation.
This is one version of *representational similarity analysis*.

**Which matches matter?** Imagine the prompt IDs on the other donor's map
fell off. First, try all equally likely ways to put them back. Then suppose
the badge labels survived, so each badge's four IDs can only trade places
among themselves. For each rule count the fraction of assignments with
correlation at least as large as the true match. Include ties and the true
match. Keep Source fixed. A prompt belongs to seven distances, so renaming it
must move its row and column together.

Fill in `distances` and `tail`. The latter returns the count and total.
Also complete the comment in the loop. Fit the sign on TRAIN. Score
the frozen reader's same eight predictions against the earlier badge
and then against the next token. Score the adapted reader on the next
token. Keep the TEST rows fixed.

```python
from itertools import permutations
import numpy as np

def panel(gaps, scale):
    b = np.repeat([-1, 1], len(gaps))
    d = np.tile(gaps, 2)
    return b, d, np.column_stack((10 * b, scale * d))

def distances(x):  # [prompts, 2] -> [prompts, prompts]
    raise NotImplementedError

def tail(X, Y, orders):  # X and Y are square distance matrices
    i, j = np.triu_indices(len(X), 1)
    # For each row p of orders, compare X[i, j] with Y[p[i], p[j]].
    raise NotImplementedError

assert distances(np.array([[0, 0], [3, 4]]))[0, 1] == 25
b, d, source = panel([-3, -1, 1, 3], 1)
orders = np.array(list(permutations(range(8))))
same_badge = orders[(b[orders] == b).all(axis=1)]
i, j = np.triu_indices(8, 1)
X = distances(source)
for name, scale in [("Source", 1), ("New", -1), ("Erased", 0)]:
    _, train_d, train = panel([-2, 2], scale)
    _, _, test = panel([-3, -1, 1, 3], scale)
    # Fit the sign. Print frozen badge and next-token hits, sign and adapted next-token hits.
    Y = distances(test)
    print(name, np.corrcoef(X[i, j], Y[i, j])[0, 1],
          tail(X, Y, orders), tail(X, Y, same_badge))
```

**Hint for counting exact ties.** If prompts 0 and 1 trade places, the distance at (0, 3) comes from (1, 3).
In NumPy, `Y[orders[:, i], orders[:, j]]` gives one row of distances per
assignment. Each row reorders the same 28 numbers. Their mean and spread
stay fixed. Which part of the correlation can you rank with an integer dot
product?

Keep one table and a sentence to your colleague. Which count tests
agreement beyond the badge? Name the component retrained in AOT and
the comparison missing from those two rows of Table 2.

**Transfer.** After you record your first table, start over with the same eight TEST states. This time they
come from **four** number pairs, each shown with both badges. For example,
take `A = np.tile([10, 20, 30, 40], 2)` and `B = A - d`. Both views
of a pair must travel together, with badge labels preserved. The four
pair IDs are equally likely to be matched in any order. For New, predict
the fraction of legal matches that equal or beat the observed correlation.
Does it fall below 5%? Check by changing only the list of assignments.
Explain how this could change the fraction without moving a single point.

<details><summary>Worked answer · Check the reader, then check the matches</summary>

For *5 versus 8, badge A* the Source state is $(10,-3)$ and New gives
$(10,3)$. The same reader now says A. Every second coordinate changed
sign, so **every next-token prediction flipped**. Yet a gap of 2 between
two coordinates became a gap of $-2$, with the same square.

| Donor | Frozen badge | Frozen next | Fitted sign | Adapted next | Distance $r$ | All IDs | Keep badge |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Source | 4/8 | 8/8 | +1 | 8/8 | 1 | 4/40320 | 2/576 |
| New | 4/8 | 0/8 | −1 | 8/8 | 1 | 4/40320 | 2/576 |
| Erased | 4/8 | 4/8 | +1 | 4/8 | 0.998294 | 1152/40320 | 576/576 |

For New, the minus sign wins all four TRAIN rows. Erased always predicts
B. Each gap occurs under both badges, so a reader looking only at the
second coordinate gets four badges right. Reading the first coordinate
instead would recover all eight badges.

Use these definitions above the starter's first assertion. If $x,y$ are
the two lists of 28 distances, the centered dot product is
$x^\top y-28\bar{x}\bar{y}$. A relabeling changes only $x^\top y$.
Both norms in the correlation denominator stay fixed, so the integer
comparison below counts exact ties.

```python
def distances(x):
    return ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=-1)

def tail(X, Y, orders):
    i, j = np.triu_indices(len(X), 1)
    if np.ptp(X[i, j]) == 0 or np.ptp(Y[i, j]) == 0:
        raise ValueError("Correlation needs variation among distances in each map.")
    observed = X[i, j] @ Y[i, j]
    other = Y[orders[:, i], orders[:, j]] @ X[i, j]
    return int(np.count_nonzero(other >= observed)), len(orders)

def hits(code, label):
    return int(np.count_nonzero((code > 0) == (label > 0)))
```

Inside the loop, replace the comment with these lines.

```python
    u, v = train[:, 1], test[:, 1]
    sign = 1 if hits(u, train_d) >= hits(-u, train_d) else -1
    print(name, hits(v, b), hits(v, d), sign, hits(sign * v, d))
```

**Why did the empty answer channel look so good?** Source's 16
cross-badge distances are at least 400. Its other 12 are at most 36.
Erased marks those same 16 entries with 400 and the rest with zero.
It gets its largest dot product whenever it finds the badge partition,
even with the two badge names reversed. That's $2(4!)^2$ ways out of
$8!$, or **1 in 35**. If the badge labels survived, all $(4!)^2$
matches tie. The apparent surprise disappears when we ask for agreement
*beyond the badge*.

**Why only two ties for New within badges?** Draw the two columns of
four points. Preserving the distances on one column allows its original
order or its reversal. Each point has exactly one neighbor at squared
distance 400 across the gap. To preserve those links you must apply
the same ordering to both columns. Allowing a swap of columns doubles
the count to four. If you got one tie, try reversing both columns.
If you shuffled 28 distances independently, check whether a single
prompt still accounts for all seven of its distances.

**Transfer.** When both views of each pair travel together, there are
$4!=24$ assignments. The two ties remain, giving $2/24=8.33\%$,
above 5%. An unchanged correlation of 1 can go from $2/576$ to $2/24$
solely because we learned what a row represented.

```python
pair_ids = np.array(list(permutations(range(4))))
twins = np.column_stack((pair_ids, pair_ids + 4))
assert tail(X, distances(panel([-3, -1, 1, 3], -1)[2]), twins) == (2, 24)
```

**Reply to your colleague.** “Both rows fit an adapter. I'd compare a
compatible frozen adapter against a newly trained one on fresh prompts from
the new donor, keeping the decoder and LoRA fixed.” The 0.023 difference in
mean BERTScore compares two training strategies. Even the AOT row reuses
only the decoder and its LoRA from Qwen. The new adapter reads Llama states.
If widths differ, specify a fixed compatible map first. Our sign plays
that adapter's role in a two-choice puzzle. The paper evaluates generated
answers. These fractions describe the stated games of matching IDs on
a fixed toy panel. They tell us neither how often new models transfer
nor which states caused the donor's choice.

</details>

This original example uses the comparison of matrix triangles and joint
row and column shuffles in [Luke Chang's DartBrains · Representational Similarity Analysis, “Mapping stimuli relationships onto brain”](https://dartbrains.org/RSA/#:~:text=Mapping%20stimuli%20relationships%20onto%20brain).
For the distinction between shuffling within groups and moving groups
together, see [Winkler et al., “Restricted exchangeability”, Figures 2 and 3](https://ora.ox.ac.uk/objects/uuid%3Aff7332f0-89d1-4aa7-a23a-988e2d58442e/files/m07ded4fc472fbe7c9c332d549d9e3e6a#page=5).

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


## W48 · Does covering the laptop lower its score in most photos?

<a id="w48"></a>

“Is there a laptop in the image?” Ask again after covering the laptop
with a black patch. Suppose the model says *yes* twice. Its score for
*yes* might have fallen from 8 to 1. It might even have risen.

In [X45, Li et al., POPEv2, pp. 2–3](https://arxiv.org/pdf/2508.04567v1#page=2),
each of 500 photos has a version with the queried object masked.
[Table 1](https://arxiv.org/pdf/2508.04567v1#page=3) gives LLaVA-1.5-7B
95.40% recall on the originals, 49.00% correct rejections on the masked
versions and 72.20% accuracy overall. Assume one binary answer per image
with *yes* exactly when the score is positive. The scores below are invented.

**Make a prediction first.** How few of the 500 photos could have a lower
score after masking? Could it be fewer than 250? Count the *yes* answers
on originals and masks separately. Every original *yes* paired with a masked
*no* forces a drop.

### Exercise - which photos should you compare?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use a fresh Python cell with NumPy on a CPU. Keep the two rows of results
and a sentence about what evidence would change your mind.

Give the original one point for a higher score, half for a tie, zero
otherwise. Average first over the 500 matched pairs. Then pick a random
original and a random masked photo independently. The average over all
$500^2$ choices is the area under the ROC curve (AUC). A ROC curve plots
the *yes* rates on originals against those on masked photos as you move
the decision threshold.

Implement both averages in NumPy. Each input is a vector in scene order.
Compare two possible assignments of masked scores to scenes. In the
second, shift the list left by $k$, the difference between the two *yes*
counts. The first $k$ entries wrap around to the end.

**Before running the loop**, predict which of the four averages can
change when you shift the list. Keep the two averages on scores, both
averages on binary answers and a separate count of strict drops in each
row. Explain the binary result in one line. Would a matched average of
0.51 alone guarantee a majority of strict drops?

```python
import numpy as np


def wins(original, masked):
    """Return (same-photo average, all-pairs average)."""
    raise NotImplementedError


def test_wins(fn):
    a, b = np.array([0, 2]), np.array([0, 1])
    np.testing.assert_allclose(fn(a, b), (0.75, 0.625))
    np.testing.assert_allclose(fn(a, b[::-1]), (0.5, 0.625))


test_wins(wins)
i = np.arange(500)
original = i - 22.5
masked = i - 244.25
k = (original > 0).sum() - (masked > 0).sum()
for m in (masked, np.roll(masked, -k)):
    print((original > 0).sum(), (m > 0).sum())
    print("Strict drops", (original > m).sum())
    print(wins(original, m), wins(original > 0, m > 0))
```

**Hint.** Make a square table with originals down the rows and masked photos across
the columns. Compare `original[:, None]` with `masked[None, :]`. Mark the
cells that use the same scene twice. Check the first and last entries of
the shifted list by hand.

**Try it yourself.** Model a witness saying “yes” with a toy shift of
+30 to both scores in every pair. Keep the pairing fixed. How many false
alarms are new, and how many are there now? Which of the four averages
change? What control would distinguish hiding the queried object from
adding any black patch?

**Transfer.** Start fresh with Qwen2-VL-2B in the same table. Recall is
88.40% and correct rejections are 94.20%. Give the smallest possible
number of strict drops and a pairing that attains it. Can you now
guarantee a majority?

<details><summary>Check which comparison sees the missing pairs</summary>

**222 of 500 can be enough.** There were 477 original *yes* answers
and 245 masked *no* answers. At most 255 of the 477 can be paired with
another *yes*. That forces at least $477-255=222$ drops. You still need
an example to show that all the other scores could rise.

```python
def wins(original, masked):
    a, b = original[:, None], masked[None, :]
    points = (a > b) + 0.5 * (a == b)
    return points.diagonal().mean(), points.mean()
```

| Invented pairing | Strict drops | Matched score | All-pairs AUC | Matched, binary | AUC, binary |
|---|---:|---:|---:|---:|---:|
| In order | 500/500 | 1 | 0.844876 | 0.722 | 0.722 |
| Shifted | 222/500 | 0.444 | 0.844876 | 0.722 | 0.722 |

In order, masking subtracts 221.75 every time. After the shift, the
first 278 masked scores sit **0.25 above** their originals. The last
222 wrap around and fall by 499.75. Even the mean drop is identical.
Moving whole columns preserves every threshold count and the entire
ROC curve. It changes which cells land on the diagonal.

**Check the AUC by hand.** In order, masked score $j$ beats original
score $i$ when $j-i\ge222$. There are $278+277+\cdots+1=38{,}781$
such cells. The other $211{,}219$ of $250{,}000$ go to the original.

**Got 0.722 both times?** With only answers $x,y$ coded 0 or 1, check
the four possible pairs. Your points are $(1+x-y)/2$. Averaging gives
$(1+0.954-0.510)/2=0.722$ for *any* pairing. Half credit for tied
answers gives you back the balanced accuracy. Save the continuous
*yes* minus *no* margins with scene IDs to learn more.

**What if there are ties?** Ten wins and 490 ties score
$(10+490/2)/500=0.51$. A majority needs at least 251 strict drops.

**The witness.** Adding 30 creates 30 new false alarms, 285 in total, and raises
original hits to 500. Both binary averages become 0.715. Every score
difference survives the common shift, so both continuous averages stay
put. This is a toy cue effect. To test a training prior, reverse which
object is frequent across matched training runs. On fresh scenes, score
both reliable and unreliable reports. Does the excess influence of a
false report follow the newly frequent object?

Even 500 drops could come from a penalty for any black patch. Keep the
question and witness fixed. Cover a same-sized region of background
and compare that score with the target-masked score on each scene.
An equal penalty for either patch gives
500 ties, or 0.5. If only hiding the laptop lowers the score every time,
you get 1. A tie would weaken the case for selective use of that region.
Neither result locates a mechanism inside the model.

**Transfer.** Qwen2-VL-2B has 442 hits and 29 false alarms. At least
413 of 500 scores must drop, a majority. Reach the bound with
`original = i - 57.5`, `masked = i - 470.25` and the same shift rule.
These are possible scores under the binary rule. Table 1 leaves the
actual continuous pairings unknown.

</details>

This ARENA example changes how the two observations are sampled in
[NYU PSYCH-GA 2240 · Psychophysics, Sept 16](https://www.cns.nyu.edu/~msl/courses/psyphys/syllabus.pdf#page=9).
Compare [Landy, Eqs. 15–16](https://www.cns.nyu.edu/~david/courses/perceptionGrad/Readings/Landy-SDTchapter2024.pdf#page=14)
with the same-photo question above.

## W52 · Do you need to materialize the vocabulary?

<a id="w52"></a>

W52's short exercise counts the memory you need to save activations or to stream
them. Here both methods receive the same 64 saved residual rows of width 1,024 after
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
