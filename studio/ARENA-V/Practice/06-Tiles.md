# Blind defense · Did the model use the image?

Optional. Cover the examiner section until your signed prediction is on paper. Then read the [submission review](../Notes/18-Submission.md).

**A two-tile defense.** Defend a mechanism to a skeptical committee using one attention row, two claims and a held-out test. Work on paper with the key closed. Stop after the first claim if you have only five minutes. The numbers in the examination are constructed. The published results are in the debrief.

**Home in the review.** This is an optional rehearsal after W47's local-versus-scene comparison in [research_track/blocks/B10/README.md at the packaged commit](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/README.md), alongside [w47_neighbors.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/w47_neighbors.py). If you use it, spend your own paper-recap time on it. Keep W47's matched photos, blind judgments and all course returns. The new question concerns the interpretation of a different paper's key intervention. No assumption that the course ran it.

## Examination

### Round 1 · Commit to the sign

A model chooses red or blue for a marked tile. One attention head has four unmasked positions. S is a visual token identified as a sink in the vision encoder, U and V are the other two visual tokens and T is text. Each column's value is already projected onto the red-minus-blue logit direction. For this toy the entire margin is the attention-weighted sum of these signed values. No further nonlinearity or other path intervenes.

| Position | S | U | V | T |
|---|---:|---:|---:|---:|
| Clean attention logit | ln 16 | ln 4 | 0 | 0 |

A gate multiplies S's **key** by g and the other visual keys by 1−g, leaving text alone. Scale after any key normalization and position rotation. The query stays fixed. There are no additional score biases. The clean row uses multiplier 1 on every key.

Your colleague reports the clean margin 4/11. For **every** g in [0,1] the measured margin is

$$
m(g)=\frac{16^g/2}{16^g+4^{1-g}+2}.
$$

She argues that because g=1 improves the margin, moving ten percentage points of attention from the other visual tokens to S **must** help. She wants to preserve U:V in that transfer and leave T unchanged.

1. Before calculating, write **helps**, **hurts** or **undetermined** and give your confidence. What do g=0, ½ and 1 do to the attention row? Which of these is a no-op?
2. Either prove the claim or give two sets of four projected values that fit all her data and disagree on the sign. Predict both the forward transfer and its equal-sized reverse **from clean**.
3. You can measure only one additional scalar margin on the toy. Choose the most useful row for separating your rivals. Explain what you would learn beyond picking the better of your two examples.

### Round 2 · Defend the mechanism

Design the smallest persuasive follow-up in a real VLM with red and blue tiles. One rival says that the total attention on the sink as a fraction of visual mass is responsible. Another says that the gate changes which of the other tokens wins within its group. A third says that the balance of image and text changed. Give the exact edited rows, a prediction under each rival, the independent experimental unit and a reason you might withdraw the claim even after a positive result.

**Before opening any answer**, write one sentence you could defend if you knew only that the full gate improved performance.

<details><summary>Round 3 · Open only after committing. New evidence and two transfer questions</summary>

**New tokenizer.** Replace U by k identical-value subpositions, each with logit ln(4/k). Everything else is unchanged. Assume one edited row only. Your colleague predicts g=1 must still help because all unmodified outputs in this toy are identical. Find the first positive integer k that erases the gain and the first that reverses it. Then derive the change in total unnormalized U weight for any g.

**Model selection.** A second colleague labels the best of eleven **constant** gate values per task an upper bound on the accuracy of any **input-conditioned** gate. Is that guaranteed even on the same examples? Show a minimal working construction or a proof.

</details>

## Examiner's key

<details><summary>Open after all three rounds · Computation and identification</summary>

**Undetermined.** Dot products scale with keys. Softmax then exponentiates each scaled logit. The unnormalized gated row is (16^g, 4^(1−g), 1, 1).

| Condition | Attention row | Margin |
|---|---|---:|
| Clean | (16,4,1,1)/22 | 4/11 |
| g=0 | (1,4,1,1)/7 | 1/14 |
| g=½ | (4,2,1,1)/8 | 1/4 |
| g=1 | (16,1,1,1)/19 | 8/19 |

Zeroing a key leaves weight exp(0)=1 before normalization. At equal coefficients S gets 4/8 and U+V get 3/8. No coefficient pair in the sweep restores the clean row. It would have to preserve both positive logits relative to the unchanged text position. That requires g and 1−g both equal to 1.

**Two rival readers.** A has values (½,0,0,0). B has (½,0,5,−5). For every tested row V and T receive the same weight. B's extra terms cancel exactly. No denser gate sweep can distinguish the readers.

For a signed transfer d, use

$$
a(d)=a_{clean}+d(1,-4/5,-1/5,0).
$$

The row sums to one and is feasible for −16/22 ≤ d ≤ 5/22. The visual positions keep their total and U:V stays 4:1. The sink value is ½ in both readers. The displaced group's mean is 0 for A and 1 for B.

| Transfer | A | B |
|---|---:|---:|
| +.10 | 91/220 | 69/220 |
| −.10 | 69/220 | 91/220 |

Hence the same full-gate gain of 12/209 in both readers coexists with opposite responses to pure mass transfer. All four margins remain positive, so comparing only predicted colors would miss the result.

**Why one further observation suffices here.** Selecting the +.10 row both tests the scientific claim directly and fully identifies the projected values under the stated linear model and exact arithmetic. The unnormalized clean row minus the g=1 row isolates U with coefficient 3. Clean minus g=0 isolates S with coefficient 15. Use the corresponding unnormalized margins by multiplying by the row sum before subtraction. This gives U=0, S=½, then V+T=0. The whole family consistent with the data is (½,0,t,−t). A measured +.10 margin y fixes t=5[½−10(y−4/11)]. Any row separating V from T resolves this last degree of freedom. This is a rank argument. It does not certify how a downstream network uses the row in a full VLM.

**If the examiner objects to an exact tie.** Change V's logit to ε=.001 and B's V value to 5 exp(−ε). The rivals still match each other on clean. Their gated margin difference is

$$
\frac{5(e^{-g\varepsilon}-1)}{16^g+4^{1-g}+e^{(1-g)\varepsilon}+1}.
$$

Its absolute value is at most 5ε/6 for every g. The first two denominator terms sum to at least 4 by arithmetic–geometric mean, and the other two sum to at least 2. B's displaced group still averages 5/(4+exp ε) ≈ .9998. Opposite signs survive. Exact identification may return for nonzero ε, but the sweep has little resolving power at finite precision.

</details>

<details><summary>Open after Round 2 · A controlled intervention and a negative result worth keeping</summary>

For the toy, write the normalized row as

$$
a(M,S,C)=(MS,\ M(1-S)(1-C),\ M(1-S)C,\ 1-M).
$$

Here M is all visual mass, S the sink share within vision and C the V share within the other visual tokens. The clean triple is (21/22,16/21,1/5), the g=1 triple (18/19,8/9,1/2). Each digit in the first column below selects clean (0) or gated (1) for M, S and C respectively. These independently controlled rows are constructed after softmax.

| MSC | Reader A | Reader B |
|---|---:|---:|
| 000 | 4/11 | 4/11 |
| 001 | 4/11 | 31/44 |
| 010 | 14/33 | 10/33 |
| 011 | 14/33 | 61/132 |
| 100 | 48/133 | 43/133 |
| 101 | 48/133 | 88/133 |
| 110 | 8/19 | 5/19 |
| 111 | 8/19 | 8/19 |

Holding M and C clean, changing only S helps A by 2/33 and hurts B by 2/33. Restoring only C from the fully gated row, 111→110, leaves A unchanged and drops B by 3/19. Restoring only S, 111→101, leaves B **better** than the full gate. The forward and reverse comparisons need not be negatives when their backgrounds differ. Even an additive reader of token values can show interactions in these mass coordinates.

**On a real network.** Use paired benign scenes with the same two tiles, reverse the colors and query the left or right tile. Counterbalance answer order, position and background. Define sink membership from the frozen vision encoder under the same rule across arms. Choose the layer and tested query–head sites on separate scenes. Keep comparisons within each input. A site with an empty group or zero denominator has no defined conditional distribution. Record and report those exclusions before examining treatment effects.

1. Record realized rows for clean and the chosen gate on the exact same input and pre-attention state. For multiple sinks preserve their conditional distribution or add a fourth factor if it changes. Keep the text conditional distribution fixed when the query's text logits are unchanged. Cache values, preserve masking, turn dropout off. Reproduce clean and gated endpoints before interpreting hybrids. If the published method intervenes on more rows, this one-row test estimates a local effect only.
2. Cross all three factors for the chosen site. Recompute the downstream network for every arm. For the primary sink test also transfer the same prespecified feasible amount in both directions around clean. Verify row sums, that all masked positions remain masked and that a self-replacement has negligible effect. Use matched random visual groups of similar size and mass as shams. A generic position or softmax effect can also appear in them.
3. Score the correct-color minus rival logit on the same answer tokens, checking single-token encoding, plus full answer behavior. A pure S explanation predicts that 010 reproduces 111 relative to 000, and 101 reverts to 000. The corresponding pairs for a pure C explanation are 001 and 110, and for pure M they are 100 and 011. Inspect all matched contrasts before claiming an interaction. Do not select the best arm on the held-out results.
4. Pair and resample by independent scene family, carrying its color swaps, prompts, layers and heads together. Report paired uncertainty and predeclare equivalence tolerances from repeatability plus a smallest effect of interest. A wide interval crossing zero is inconclusive. Withdraw a selective S claim if 010 reverses sign, 101 retains the gain or matched random groups do as well. If the effect follows the response token after swapping its meaning, suspect a response prior.

**A defensible sentence.** “The joint change to the attention row improved this score on these cases. Its benefit could come from redistribution within the remaining visual tokens even if allocating more mass to the sink itself hurts.”

</details>

<details><summary>Open after Round 3 · Unseen transfer and the paper trail</summary>

**Tokenizer.** Clean U contributes 4 before and after splitting. Under the gate its combined unnormalized weight becomes k(4/k)^(1−g) = 4^(1−g) k^g. At g=1 both readers give 8/(18+k). It equals 4/11 at k=4 and falls below at k=5. This demonstrates sensitivity to representation granularity at a fixed clean computation. A genuine change of tokenizer may also change positions, keys and other rows. No empirical claim about such a tokenizer follows.

**Oracle.** In one task let two balanced examples have opposite correct answers. Use a two-position row with logits (ln 4, ln 4) and values (+1,−1). The sign of the gated margin depends only on whether g exceeds ½. Use a common tie rule. Any constant g scores 1/2. If a separate hidden-state coordinate available to the gate identifies which tile is marked, a gate choosing .9 for the positive example and .1 for the negative scores 2/2. The coordinate can be invisible to this head's query projection. Even perfect hindsight within the class of task-constant policies provides no general ceiling for the larger input-conditioned class. The conditional model may still do worse empirically.

**Published evidence, distinct from the toy.**

- [Choi et al., When Sinks Help or Hurt, v4, July 26 2026](https://arxiv.org/html/2604.03316v4), §§3.1, 3.4 Eq. 3, 4.2 Eqs. 5–6 and §5 experimental setup. The paper separates tokens identified in the vision encoder from those emerging later in the language model. Its first sweep scales keys for the former versus the rest of the visual tokens. The measured gate is a pair of coefficients. The initialization description suggests equal attention. Equal key multipliers alone do not ensure equal realized mass. This is a correction to the interpretation of the equations, with no assertion of a software defect.
- Same version, **Table 3, Tables S4–S7 and Appendix C.4**. On LLaVA-1.5-7B the L10 learned gate shifts MMStar and CVBench by +.72 and +2.14 percentage points, versus +.70 and −5.30 for the roughly parameter-matched L10 rank-eight LoRA. The between-method gaps are .02 and 7.44 points. That is a useful performance comparison. It does not isolate a particular within-head mediator. At the same layer a learned three-group variant gets +.98 and +2.96, exceeding the default on both displayed averages with the same 8/10 nonnegative subtask count. This three-way softmax differs from the hierarchical oracle search. Table S6 also includes selection using training signals, so an objection that every stack uses downstream selection would be inaccurate. The authors report checkpoint stability in lieu of full multi-seed testing. Table S7 puts L10 at −.6 on MathVista. These are reported results, without independent reruns or a significance test here.
- [Kang et al., ICLR 2025, §5.2 Eq. 4, p. 8](https://arxiv.org/pdf/2503.03321#page=8) redistributes a share of sink attention to visual non-sinks in proportion to their existing weights after head selection. [Table 5, p. 10](https://arxiv.org/pdf/2503.03321#page=10) reports POPE accuracy 84.8 baseline, 85.9 with visual recipients, 85.3 with mixed recipients and 70.0 with text recipients on LLaVA-1.5-7B. Recipient choice matters in those runs. Their sink definition, selected rows, direction of transfer and evaluation differ from the toy and Choi et al. The comparison motivates a volume-preserving contrast. It does not supply a replication of the other intervention.

**What is new here.** The exact ambiguity survives an entire continuous key sweep. The additional observable needed to resolve it is known, and a change of token multiplicity can reverse the apparent intervention effect at fixed clean behavior. Earlier exercises about answer-vocabulary restriction, visual neighborhood matching, patch padding, image masks and training-time gradient alignment do not test this failure.

</details>

## Marking standard

Award one point for each independently justified item.

- **3 points for measurement** — correct normalized rows, correct no-op reasoning, explicit distinction between held-out performance and a mechanism.
- **3 points for identification** — two observationally indistinguishable readers over the whole sweep, correct signs and both reverse predictions, proof of what one additional row identifies.
- **3 points for experimental design** — exact matched rows and endpoint checks, directional predictions with a falsifier and sham, independent scene-family uncertainty with a visibility or coverage check.
- **3 points for transfer** — k-dependent expression, both crossover integers, counterexample to the constant oracle ceiling.

Pass this rehearsal at 10/12 only if the two-reader proof, both transfer directions and one prespecified falsifier are correct. A high score is a local check on the skill, with no certification of broader expertise. For a second attempt change 16 to 25 and split V instead. Predict which part of the proof survives before calculating.

<details><summary>Second attempt · why splitting V differs from splitting U</summary>

With 25 in place of 16, splitting V into k equal copies of clean weight 1/k preserves the clean ratio V:T=1. The clean margin is 25/62. At g=1 the group weights become 25,1,k,1. A gives 25/[2(27+k)]. B gives [25/2+5(k−1)]/(27+k). Now A ties clean at k=4 and loses at k=5, while B beats clean for every integer k≥1. Already at k=2, measuring g=1 separates the readers by 5/29. The re-tokenization changed the test's ability to tell the mechanisms apart because **the two coordinates that used to cancel no longer receive equal weight**. By contrast splitting U had preserved their cancellation. This is a deliberately controlled change of representation with preserved clean outputs, not a claim that a real tokenizer preserves them.

</details>

<details><summary>Recheck the arithmetic · standard-library Python</summary>

[Local calculation · tiles.py](../Checks/tiles.py)

</details>

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
