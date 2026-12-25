# Check your research skills

Before claiming a skill, try its check from memory on the small case below.
The cases use invented values and fit into the block's existing review. Write
your prediction, check the criterion, and keep the result that could disprove
it. After a miss, change one number or input and try again on another day.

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

## B09 · Measure warning while action is still possible

**Do.** Two frozen monitors see the same four positive and four negative
items. Their first alert times on positive items are $(1,5,7,\text{none})$
and $(2,3,\text{none},\text{none})$. Each flags one negative before step
four. Fix step four as the action deadline. Compare the readers at the same
false-alarm budget.

<details><summary>Check your reasoning</summary>

The first reader wins retrospectively at 3/4 versus 2/4 positive
items. At the deadline the second wins at 2/4 versus 1/4, with one timely
false alarm each. Count unavailable observations as unavailable. Score the
monitor using only inputs it would have at that time.

</details>

**Study.** [G42 · Logits as a new monitor for evaluation awareness](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1)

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
