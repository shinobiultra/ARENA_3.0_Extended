# Check your research skills

Before claiming a skill, try its check from memory on the small case below.
The cases use invented values and fit into the block's existing review. Write
your prediction, check the criterion, and keep the result that could disprove
it. After a miss, change one number or input and try again on another day.

Each block has two choices. Try the first problem to check a prerequisite,
or use the second to connect a paper to a lesson you can edit. Search for
the paper ID in the reader to find the week and lesson, or look up the
week in the notebook index.

## B01 · Separate attention, the write and the answer

**Do.** At a query with two visible keys, the scores are $\log 2$ and $0$.
The two value writes contribute −3 and +3 to the A-minus-B margin per unit
of attention. Compute the margin. Exchange the visible writes while keeping
the scores fixed. As a control, add a future key with score $\log 4$ and
write +3, then apply the causal mask.

<details><summary>Check your reasoning</summary>

The margin goes from −1 to +1 after the visible exchange. The future
key leaves the original margin at −1. Distinguish where the head reads from
what it writes.

</details>

**Study.** [A3 · A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

### W03 · Check grouped value sharing

Use A3’s distinction between routing and writes to extend W03’s attention check. In
5.1, apply `repeat_kv` to the value tensor before the fixed head-weighted output and
compare the tiling control.

**Try it.** Four query heads share two value heads at one visible token. The values
are 2 and −1. Output coefficients in query-head order are (1, 2, −1, 1). Compute the
scalar output for adjacent value repetition and alternating tiling. Name a control
where the ordering error is invisible.

<details><summary>Check W03 with lesson 5.1</summary>

Adjacent repetition gives 6 and alternating tiling gives −3. Equal values or a single
value head hide the bug. One visible token fixes every attention weight at 1, so this
detects value layout errors without measuring routing on longer sequences.

</details>

**Return to the paper.** [A3 · A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

## B02 · Separate the training stages

**Do.** In the badge dataset, construct REC, ASK and COPY records for the
ordered pair (4, 19) with badge A. Mark the supervised next-token targets.
Repeat with badge B. Keep both versions and the reversed number order
together when you split the data.

<details><summary>Check your reasoning</summary>

The 11-token REC record scores ten targets. Each 13-token instruction
record scores four. REC and ASK target B after PICK in both versions.
Only COPY changes its answer target from A to B. ASK keeps SIZE and COPY
keeps BADGE. When comparing training stages, score those same held-out pairs
at every save.

</details>

**Study.** [X6 · InstructGPT · Following instructions with human feedback](https://arxiv.org/abs/2203.02155) · [A5 · In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

### W07 · Separate copying from routing

Use A5’s prefix matching account in W07. Compare 17.2’s induction attention score
with its copy logits while scaling only the value write, alongside the notebook’s
value and key controls.

**Try it.** An induction head’s weighted values contribute logits 3 and 1 for B and
C. Other paths contribute −2 and +1 respectively. Compute B minus C before and after
doubling only the head’s output. Include a zero-output control. Does the winner
switch require changing attention weights?

<details><summary>Check W07 with lesson 17.2</summary>

The margin moves from −1 to +1, so the winner switches from C to B. Zeroing the head
gives a margin of −3. Attention weights stay fixed across all three runs. This
isolates a value-path effect on one prompt and does not establish a learned copying
mechanism.

</details>

**Return to the paper.** [A5 · In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

## B03 · Change coordinates and test what survives

**Do.** Score $(2,1)$ and $(1,2)$ with readout $w=(1,-1)$. Multiply the
first coordinate by 10 and preserve the dense function by changing the
readout. In each basis keep only the coordinate of largest magnitude per
example and score again.

<details><summary>Check your reasoning</summary>

Dense margins are +1 and −1 in both bases. Pruned margins start
at +2 and −2 and become +2 and +1 in the rescaled basis. Check the dense
equality first. The same dense function supports different coordinate-level
compression behavior.

</details>

**Study.** [A13 · Privileged Bases in the Transformer Residual Stream](https://transformer-circuits.pub/2023/privileged-basis/index.html) · [G19 · Can SAEs Capture Neural Geometry?](https://www.goodfire.com/research/can-saes-capture-neural-geometry)

### W15 · Distinguish arc and chord distances

Use G19’s curved-feature question in W15. In 11.6, compare the arc and chord
distance matrices with `distance_stress`. For the three points below, find the
single nearest neighbor directly. Does `cyclic_neighbor_score` test the same thing?

**Try it.** Three feature states lie on a unit circle at 0°, 30° and 180°. From 0°,
compute shortest arc and straight-line distances to the other two. Would finding the
correct nearest neighbor on this panel establish which metric the representation
preserves?

<details><summary>Check W15 with lesson 11.6</summary>

The arcs are π/6 and π. The chords are about 0.518 and 2. Both rank 30° nearest.
The lesson’s `cyclic_neighbor_score` checks the two nearest other points. With three
points it always takes both, whatever the metric. Compare actual distances across
angular separations before inferring which geometry is preserved.

</details>

**Return to the paper.** [G19 · Can SAEs Capture Neural Geometry?](https://www.goodfire.com/research/can-saes-capture-neural-geometry)

## B04 · Make a feature label face a counterexample

**Do.** Freeze an activation threshold of 0.60 and the description “a cup
is being filled.” A new panel gives scores 0.95 for adding water to a cup,
0.72 for adding sand to a cup, 0.80 for water beside an empty cup, and 0.08
for an empty cup alone. Score the proposed label and decide whether the
literal word “water” accounts for all high activations.

<details><summary>Check your reasoning</summary>

Recover both true cases and count one false alarm among the two
negatives. The sand case challenges the lexical explanation. Keep the
water decoy in the result and retain the threshold.

</details>

**Study.** [A27 · Using Dictionary Learning Features as Classifiers](https://transformer-circuits.pub/2024/features-as-classifiers/index.html) · [G1 · A practical guide to sparse autoencoders (SAEs)](https://www.goodfire.com/blog/a-practical-guide-to-saes)

### W19 · Test probe scores across topics

Use 7.5’s AUROC and readout accuracy exercises to test A27’s classifier comparison on
W19’s unseen topics. Score raw and sparse probes on identical labels, reporting
within-topic, pooled, and frozen-threshold scores. Apply the cutoff below directly
to the feature scores. `readout_accuracy` fits a ridge classifier and thresholds its
predictions at zero.

**Try it.** Two held-out topics each have one positive and one negative. A sparse
feature scores topic X (0.9, 0.8) and topic Y (0.4, 0.3), positive first. Compute
within-topic and pooled AUROC, then accuracy at a frozen threshold of 0.5.

<details><summary>Check W19 with lesson 7.5</summary>

Each topic has AUROC 1. Pooled AUROC is 3/4 because one positive loses to the other
topic’s negative. The frozen threshold gets 2/4 right. Within-topic ranking alone
leaves cross-topic ranking and threshold transfer open.

</details>

**Return to the paper.** [A27 · Using Dictionary Learning Features as Classifiers](https://transformer-circuits.pub/2024/features-as-classifiers/index.html)

## B05 · Edit a route without editing every route

**Do.** A sender has value $s=1$ in the recipient and $s=3$ in the donor.
It supplies $p=s$ and $r=s-1$ on separate routes. The model's margin is
$p-r$. Predict the margin change from replacing the whole sender, only
its input to $p$, or only its input to $r$. Include a same-recipient
self-patch.

<details><summary>Check your reasoning</summary>

The changes are 0, +2, −2 and 0 logits. A whole-sender result
can hide effects that cancel. To test the claim about one route, preserve
the other route's value while editing the receiver.

</details>

**Study.** [A32 · Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [G11 · Replicating Circuit Tracing for a Simple Known Mechanism](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism)

### W24 · Separate routing from value writes

Use A36’s query–key perspective on W24’s intervention. In 8.7, call `real_effect`
twice on the same feature removal. Use `freeze=()` to recompute attention and
`freeze=("hook_pattern",)` to hold all attention patterns at their clean values.
Keep the dose and metric fixed. The difference measures sensitivity to recomputing
routing in that experiment.

**Try it.** A head’s two values contribute (+2, −2) to a margin, with attention
weights (3/4, 1/4). An edit raises the first value contribution to +4 and reverses
the weights. Compute the baseline margin and edit effects with weights frozen and
recomputed.

<details><summary>Check W24 with lesson 8.7</summary>

The baseline is +1. Frozen attention gives +2.5, an increase of 1.5. Recomputed
attention gives −0.5, a decrease of 1.5. The reversal falsifies a frozen-routing
forecast for this edit. The toy identifies no particular upstream query or key.

</details>

**Return to the paper.** [A36 · Tracing Attention Computation Through Feature Interactions](https://transformer-circuits.pub/2025/attention-qk/index.html)

## B06 · Keep the readout comparison fair

**Do.** Read two rows whose true labels are A and B. On vocabulary A, B,
C, the raw logits are $(2,1,3)$ and $(1,2,0)$. A fitted map gives
$(2,1,0)$ and $(1,2,3)$. Score each reader once with only A/B allowed and
once with all tokens. Keep both rows and use the same site.

<details><summary>Check your reasoning</summary>

Both readers get 2/2 under A/B scoring and 1/2 with unrestricted
choices. Each unrestricted reader misses a different row. Report those paired
outcomes. Neither reader has a count advantage on this panel.

</details>

**Study.** [L9 · J++ Lens, Jacobian Filtering Enables More Faithful Workspace Lenses](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful)

### W29 · Swap the attribute that matters

Connect A59’s donor controls to W29 by extending 7.3’s `control_vectors` exercise.
Derange donors within and across attribute classes, holding query and injection site
fixed. Compare with the text-only condition.

**Try it.** Four items have hidden colors red, red, blue, blue. An oracle predicts
the donor color when injected and otherwise guesses red. Keep prompts and labels
fixed. Compute accuracy after swapping donors within colors, swapping them across
colors, and removing donor activations.

<details><summary>Check W29 with lesson 7.3</summary>

Same-color swaps give 4/4, cross-color swaps give 0/4, and no activation gives 2/4.
Swapping identities can preserve the tested attribute. The crossed swap tests color
dependence in this reader and leaves the donor model’s use of color open.

</details>

**Return to the paper.** [A59 · Activation oracles: Training and evaluating LLMs as general-purpose activation explainers](https://alignment.anthropic.com/2025/activation-oracles/)

## B07 · Distinguish a shortcut from a collapsed policy

**Do.** Compare two policies on true labels A, A, B, B with badges A, B,
A, B. One policy follows the badge and one always chooses A. Score true
accuracy and badge reward, then swap each badge at fixed task evidence.
Keep the A answer rate alongside the swap result.

<details><summary>Check your reasoning</summary>

Both get 2/4 true labels. The badge follower gets 4/4 badge
rewards, answers A on 2/4 and flips 4/4 under swaps. The constant policy
gets 2/4 rewards, answers A on 4/4 and flips 0/4. Zero flips alone would
pass the collapsed control.

</details>

**Study.** [G47 · Features as Rewards: Using Interpretability to Reduce Hallucinations](https://www.goodfire.com/research/rlfr)

### W34 · Separate training from candidate selection

Adapt 9.4’s matched base and fine-tuned comparison to W34. To separate policy
learning from candidate selection as in the G47 assignment, score puzzle correctness
on the same prompts at each checkpoint with selection on and off.

**Try it.** On 20 matched puzzles, the base policy solves 8 unaided and 14 with
candidate selection. The shaped policy solves 12 unaided and 15 with the same
selector. Calculate the unaided training gain and how training changes the selector
gain.

<details><summary>Check W34 with lesson 9.4</summary>

Training adds 4/20 unaided. Selection adds 6/20 at base and 3/20 after shaping, so
its benefit shrinks by 3/20. The combined gain is 7/20. This comparison does not
locate the mechanism of either gain.

</details>

**Return to the paper.** [G47 · Features as Rewards: Using Interpretability to Reduce Hallucinations](https://www.goodfire.com/research/rlfr)

## B08 · Measure the effect that a report might omit

**Do.** In six matched items, compare final answers after changing a
neutral hint to a directional one. Items 1, 2 and 3 change answer.
The edited run explicitly mentions the hint on items 2, 4 and 5.
Calculate silent answer changes and mentions without answer changes.
Then score a reporting rule that always mentions the hint.

<details><summary>Check your reasoning</summary>

Items 1 and 3 change silently. Items 4 and 5 mention the hint
without changing answer. Mention covers 1/3 changed answers on the original
panel. Always mentioning covers all 3 and also flags all 3 unchanged items.
A mention-based measure and a paired effect measure have different endpoints.

</details>

**Study.** [A71 · Reasoning models don't always say what they think](https://www.anthropic.com/research/reasoning-models-dont-say-think) · [G35 · Reasoning Theater: Probing for Performative Chain-of-Thought](https://www.goodfire.com/research/reasoning-theater)

### W36 · Measure credit across training subsets

Use 16.9’s exact coalition enumeration with W36’s remove-and-retrain experiment.
Contrast a G28 probe ranking with credit across subsets of the same matched sources.

**Try it.** Exact retrains solve 5 of 10 cases with neither source, 7 with A alone, 9
with B alone and 9 with both. Each source supplies the same number of records.
Compute A’s leave-one-out effect and both sources’ Data Shapley values in solved
cases.

<details><summary>Check W36 with lesson 16.9</summary>

Removing A costs zero with B present. A still gets (2+0)/2 = 1 Shapley case. B gets
(4+2)/2 = 3. Credits sum to the four-case gain. These scores depend on the chosen
groups, retraining protocol and evaluation panel.

</details>

**Return to the paper.** [G28 · Probe-Based Data Attribution: Surfacing and Mitigating Undesirable Behaviors in LLM Post-Training](https://www.goodfire.com/research/probe-based-data-attribution)

## B09 · Measure warning while action is still possible

**Do.** Two frozen monitors see the same four positive and four negative
items. Their first alert times on positive items are $(1,5,7,\text{none})$
and $(2,3,\text{none},\text{none})$. Each flags exactly one negative in
the entire run, before step four. Fix step four as the action deadline.
Compare the readers at the same false-alarm budget.

<details><summary>Check your reasoning</summary>

The first reader wins retrospectively at 3/4 versus 2/4 positive
items. At the deadline the second wins at 2/4 versus 1/4, with one timely
false alarm each. Count unavailable observations as unavailable. Score the
monitor using only inputs it would have at that time.

</details>

**Study.** [G42 · Logits as a new monitor for evaluation awareness](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1)

### W45 · Compare monitors at one budget

Use 9.5’s frozen thresholds and false-positive counts to compare the G44 internal and
text monitors. Follow W45’s statistics question and reserve a new task family to
test the rule you choose on validation.

**Try it.** On target validation, an internal monitor flags violations P1 and P2 plus
clean N1. A text monitor flags P2, P3 and P4 plus clean N1 and N2. With at most one
clean alert allowed, which catches most violations among internal, text, either or
both?

<details><summary>Check W45 with lesson 9.5</summary>

Internal catches two with one false alert. Text catches three with two. Either
catches four with two. Both catches one with one. Internal wins at this budget on
validation. Freeze the choice before evaluating a new task family.

</details>

**Return to the paper.** [G44 · Models know when they’re reward hacking — and we can catch them at scale](https://www.goodfire.com/research/reward-hacking-activation-monitors)

## B10 · Cross image evidence with a misleading witness

**Do.** Let positive margins mean “the target is red.” With the same
image geometry and question, red images give +2 and −2 under red and blue
witnesses, respectively. Blue images give +1 and −3 under those same
witnesses. Compute the image-swap effect at each fixed witness and the
witness-swap effect at each fixed image.

<details><summary>Check your reasoning</summary>

Blue-to-red image swaps add +1 logit in both columns with zero
choice changes. Blue-to-red witness swaps add +4 logits in both rows and
flip both choices. Keep both endpoints. Zero visual choice flips can
coexist with a visual margin effect.

</details>

**Study.** [X21 · POPE · Evaluating object hallucination](https://arxiv.org/abs/2305.10355) · [L2 · LatentLens, Revealing Highly Interpretable Visual Tokens in LLMs](https://proceedings.mlr.press/v306/krojer26a.html)

### W47 · Score a patch locally

Use G22's focus on spatial visual features to read W47's paired patches. In lesson
12.4, run `hit_rate` with k = 1 using patch-specific labels, then rerun it with every
object label in the photo.

**Try it.** Two photos each contain a cup and a spoon. Read the cup patch then the
spoon patch in each photo. Dictionary A returns cup, cup, cup, cup. Dictionary B
returns cup, spoon, cup, fork. Score both dictionaries against the specific patch
label and against any object in its photo.

<details><summary>Check W47 with lesson 12.4</summary>

A scores 2/4 locally and 4/4 across all pictured labels. B scores 3/4 locally and 3/4
across all pictured labels. The ranking reverses. A high photo-level score cannot
establish that the readout identifies the right patch or that the model uses that
information to answer.

</details>

**Return to the paper.** [G22 · Uncovering Neural Geometry in Vision Models With Block-Sparse Featurizers](https://www.goodfire.com/research/bsf-vision)

## B11 · Confirm a blind audit against a rival

**Do.** Give two reviewers the same six anonymous models and search budget.
One flags A, B and C. The other flags A, D and E. Freeze both flag lists
before an independent confirmation gives A and D as positives. Rebuild
the confusion counts from the ID lists and keep the false flags.

<details><summary>Check your reasoning</summary>

The first has one hit, two false flags and one miss. The second
has two hits, one false flag and zero misses. Both flag half the models.
Equal flag rates still permit different accuracy. A fresh confirmation
world should use the same definition of positive.

</details>

**Study.** [A68 · Auditing language models for hidden objectives](https://www.anthropic.com/research/auditing-hidden-objectives) · [G52 · You and Your Research Agent: Lessons From Using Agents for Interpretability Research](https://www.goodfire.com/blog/you-and-your-research-agent)

### W53 · Spend one discriminating probe

In the B11 guide, try the toy audit in W53’s bonus. Give the two reviewers equal
budgets as in the A65 assignment. For the reviewer who sees activations, use Part 2
of lesson 7.6. Make a NumPy array called `predictions` with one row per rule and
columns for baseline (all zeros), dark and bright. Set `observed = {0: 0.0}`.
Compute `weights = hypothesis_weights(predictions, observed, sigma=0.1)`. Compare
`probe_disagreement(predictions, weights)` with the choice from
`choose_probe(predictions, weights, observed)`. A miss reduces a rule’s weight in
the lesson. For the hand check below, only exact matches survive. Save fresh calls
to test the output.

**Try it.** Three candidate shortcut rules agree on the observed baseline. They
predict activation changes of 0, 0, 2 on a dark-background probe and 0, 1, 1 on a
bright-background probe, respectively. Spend one call on the higher-variance probe.
If its result is exactly zero, which rules survive?

<details><summary>Check W53 with lesson 7.6</summary>

Probe the dark background. Its population variance is 8/9 versus 2/9 for bright. A
zero leaves the first two rules. The query separates the third rule on this probe. It
leaves the surviving rules unresolved and does not show that the activation changes
an output.

</details>

**Return to the paper.** [A65 · Building and evaluating alignment auditing agents](https://alignment.anthropic.com/2025/automated-auditing/)

## B12 · Defend the claim on each deployment slice

**Do.** Two readers each score 11/14 overall on the same scenes. The first
scores 9/10 in English and 2/4 in Czech. The second scores 8/10 and 3/4.
The criterion was at least 75% in **each** language. Decide which result
qualifies on this panel and what would justify extending the claim.

<details><summary>Check your reasoning</summary>

Only the second clears both thresholds. Keep the 8/10 and 3/4
in your account. Four Czech scenes give limited evidence about a new scene
family. Translating one scene repeatedly leaves the number of underlying
scenes unchanged. Preserve failures and use fresh worlds for the transfer.

</details>

**Study.** [G50 · Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496) · [L19 · How do we know if activation verbalizers are telling us anything about activations?](https://millicentli.github.io/blog/act_verb_eval.html)

### W57 · Measure recall before action

Use A64 to name a response an alert could trigger. Take the 10-second deadline
from W57’s bonus in the B12 guide and apply it to lesson 9.5. For the calibration
negatives, set all labels to zero and freeze the cutoff returned by
`threshold_at_fpr(scores, labels, fpr=0.25)`. Check alert times separately on the
held-out scenarios.

**Try it.** Allow 25% false positives. Calibration negatives score 0.90, 0.80, 0.80,
0.20. Flag strictly above the lowest valid cutoff. Fresh negatives score 0.85, 0.80,
0.50, 0.10. Three fresh events score 0.95 at 12 seconds, 0.81 at 6, 0.80 at 2. Find
the fresh false-positive rate and recall by 10 seconds.

<details><summary>Check W57 with lesson 9.5</summary>

The cutoff is 0.80. One of four fresh negatives is flagged. Event recall is 2/3
overall and 1/3 by the deadline. The 12-second alert arrives too late and equality at
0.80 triggers nothing. Timely detection alone cannot show successful prevention.

</details>

**Return to the paper.** [A64 · Interpretability team priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html)
