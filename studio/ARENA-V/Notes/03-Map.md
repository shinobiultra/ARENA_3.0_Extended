# W52 · Which outputs were actually held fixed?

[Clamping check](../Checks/b11crit.py) · [Controls and random subsets](../Checks/map.py) · [Original checks](../Checks/focus.py) · [Further arithmetic](../Checks/audit.py)

## W52 · The missing corner costs no learner run

**Track what can change.** Read [the B11 guide, W52, rendered 345–349](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/README.md). Check the intervention on the other 715 cells, then predict the effect of clamping. Compare your answer with the first-word control and the worst-position prediction.

> Does leaving the five unswapped keep their outputs fixed?

<details><summary>Referee key · why 6.3 + 0.8 = 7.1 is inconclusive</summary>

**No.** The five recompute from altered inputs. In [w52.py at 6057bb2, hold and experiment, rendered 1642–1684](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w52.py), a cell outside the intervention is free to recompute. Call the five F and the rest R. C means clamped to original, D clamped to twin, and free allows recomputation. Use positive drops from the original signed margin.

| F | R | Drop, logits |
|---|---|---:|
| C | C | 0 by definition |
| D | free | 6.3 |
| free | D | 4.2 |
| C | D | 0.8 |
| D | D | 7.1 |
| D | C | Unknown H |

Allowing F to respond when R is swapped changes the drop by 4.2−0.8 = 3.4. This is a real contrast between procedures on the reported panel. The interaction in the **fully clamped** table is 7.1−0.8−H = 6.3−H. Substituting 6.3 for H would silently equate free with clamped. R includes cells downstream of several F cells.

**Two counterexamples.** Let x and y be later outputs of F and R, each running from zero on the original to one on the twin. Use the synthetic margin drop

$$
m(x,y)=Hx+0.8y+(6.3-H)xy.
$$

When F is free under donor R, let x=3.4/6.3. When R is free under donor F, let y=(6.3−H)/(7.1−H). Both H=0 and H=6.3 reproduce every visible row above, yet their controlled interactions are 6.3 and zero. These dependencies require no cycle. Earlier F and R signals can feed later cells in the opposite groups. This construction targets only these group means.

**Discriminator.** For a future author check hold all 715 original outputs while forcing F to the twin. Pair with the other clamped corners at the same hooks, recipients, donors and margin. Keep all four variants per noun together and set a repeatability tolerance before reading the result. A reproducible nonzero interaction refutes clamped group additivity. A zero mean need not imply zero per noun. Even an exact zero cannot identify the route that supplied the number signal. The test is for the answer key only.

</details>

## W52 · Two controls already paid for

The [draft plan, W52.investigation through W52.statistics](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) and the [implementation at 6057bb2, `Sentences`, `single_map`, `ranked`, `experiment`, `by_word`, `at_to`, `by_hand`, `STEPS`](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w52.py) are distinct pins. The implementation is accessible from [#501, w52.py → View file](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/501/files). The statements below follow from the code. No GPT-2 replay or saved numerical output is assumed.

**Predict before opening.** Leave every earlier word untouched. Swap all heads at the last word only. How close should the final scores be to the twin's? Would that prove the last word alone computed agreement?

<details><summary>What the architecture forces</summary>

**Exact in ideal arithmetic.** The clean sentence and its twin differ at the first noun. Their final token and position match. Therefore their initial residuals at the final position match. In each block, all 12 last-position head outputs are replaced with their twin values before the attention output projection. That projection and the residual addition now give the twin value. The layer normalization and MLP act independently at each position. Induct across all 12 blocks to obtain the twin’s entire final logit vector. The donor already imported the earlier context. This result cannot localize the computation to the last word.

**Use existing outputs first.** The joint fall in the last-position row of `by_word` must reproduce `experiment()["total"]`, using the recipient’s verb orientation. At the first position the prefixes are identical, so swapping those heads must do nothing. Compare like-for-like unrounded means with a tolerance fixed from repeatability. If both displayed values are rounded to tenths, allow up to 0.1 for the difference from rounding alone. Means can hide offsetting bugs. A future author test should compare every logit per recipient, align twin IDs and deliberately corrupt a donor row as a sensitivity check. A failure prompts inspection of token alignment, batch order, hook placement, precision and stochastic layers before interpreting any synergy.

**Read the right rows.** There are 720 head–position cells and 64 examples. Rank cells by absolute mean signed drop in the correct verb's logit lead. Swap five versus 715. Removing five head identities everywhere would instead leave 695 cells when all five identities differ. Holding five at their clean outputs also differs from allowing those five to recompute. In `STEPS` the position table precedes a fixed replay of the first 20 ranked heads at position 3, then the full 144. The word “to” labels a position shared by four different prepositions. Each occurs 16 times. Keep the replay label behind the prediction. The imagined two complete climbs in the counterexample are stronger tests than this replay.

**Statistical correction.** The saved map has already averaged each singleton over all 64 sentences. The interval in `swap` uses 16 noun means for the joint drop. Shifting that interval by the saved singleton sum does not estimate uncertainty in the discrepancy when both vary. If each noun has joint and predicted drops equal to the same varying value, their paired error is identically zero. Negate the predictions around their mean and the joint interval and mean prediction stay unchanged while the error variance quadruples relative to the joint variance. For inference, pair before averaging, keep the four cases per noun together and choose the ranking on separate families. With only saved means, report a fixed-panel discrepancy.

</details>

## A stronger screen when the guilty pair is unknown

**Optional reviewer calculation.** Could a few random groups outperform random pairs even if the interaction pattern is unknown?

<details><summary>A bound, its cost and how to break it</summary>

Freeze a partition of cells into two pools. Draw subsets $X,Y$ by independently including each cell with probability one half. For the same fixed donor and recipient measure

$$
D=m(X\cup Y)-m(X)-m(Y)+m(\varnothing).
$$

All effects confined to either pool cancel, even nonlinear ones. Suppose the only terms spanning pools are pairwise, so $D=\sum_{ij} b_{ij} X_iY_j$. Choose any nonzero coefficient in the proof. Fix every other bit. The alternating difference over the four equally likely settings of its two bits equals that coefficient. At least one setting must therefore have $|D|\ge |b_{ij}|/4$. **Any such fixed alternative is detected with probability at least a quarter per draw** in exact arithmetic. The four-cell example below attains the probability bound when A and B belong to one pool and C and D to the other. Eleven independent draws miss with probability at most $(3/4)^{11}\approx4.22\%$. With a known baseline this costs at most 33 new group evaluations per recipient. It detects a departure without identifying a pair.

If every measured margin has certified error at most $e$, use a strict threshold $4e$ for $|D|$. The same guarantee suffices when some $|b_{ij}|>32e$. Empirical repeatability alone does not certify this bound. A mixed cubic $X_1X_2Y_1$ fires only one time in eight. Effects restricted to one pool are invisible. A null result cannot certify global additivity. The probability is over masks for a fixed surface, separate from uncertainty over noun families. No new runs belong in the required exercise.

</details>

## G40 · When the cheaper probe changes

**Optional check on the existing F1 answer.** In the linked W52 statistics case, Fast catches five of six positives with no false alarms. Slow catches six of six with three false alarms on fourteen negatives. A miss costs five, a false alarm one, and both probes meet the latency cap. If copying prevalence falls from 30% to 10%, does the same probe still minimize expected cost?

<details><summary>Two different breakpoints</summary>

Assume only prevalence $p$ changes. Take the example's rates literally, charging the invalid reply as a miss. Fast costs $5p/6$ per prompt and Slow costs $3(1-p)/14$. They tie at $9/44$, about 20.45%. At 10%, Fast costs 0.0833 versus 0.1929. Positive F1 instead ties at $15/29$, about 51.72%, since Fast scores $10/11$ and Slow $28p/(25p+3)$. Between those breakpoints the criteria disagree. A formatting shift can change the rates themselves. Lock the validation budget and prices, then assess errors by held-out template family before transporting this result. Preserve G40’s original recall, contrast and transfer.

</details>

## A map that passes both climbs

**Help text.** The [#501 help change](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/501/files) names the location of the climb before a possible prediction. The code confirms a fixed replay. Check help, filenames, plot labels and invalid options only for early disclosure. Preserve the command and name the location in the reveal.

**Author test, separate from the single proposed sentence.** A map correctly predicts every head alone, the five best heads together, the rest together, and every prefix of both the forward and backward ranking. You have one extra measurement. Would you test the top three again or combine one high head with one low head? Explain what a surprise would mean.

<details><summary>Derive the counterexample</summary>

**Worked reveal.** Let A and B be in the first five and C and D below them. In descending rank, the order restricted to these four is A, B, C, D. Set each variable to one if that head is swapped. Let the additive map predict the sum of singleton changes to one fixed raw logit margin. The true answer could be that sum plus

$$
4(A-B)(C-D).
$$

All singleton interventions give zero in the extra expression. The top-five and complementary interventions each hold the members of both pairs equal. The forward climb finishes the first pair before it splits the second. The reversed climb finishes the second before splitting the first. Thus **every measurement named in the question agrees perfectly with the additive map**. A and C alone give an extra +4. A and D give −4. The top three repeat cannot expose it. The model here is a constructed response surface. The actual draft asks for a climb, and the reverse climb is a deliberately stronger hypothetical check.

**Cheap diagnostic.** Keep the same word, donor, recipient, hook, code and margin. Take four mixed pairs AC, AD, BC, BD. The alternating contrast
$[m(AC)-m(AD)-m(BC)+m(BD)]/4$
cancels the intercept and all additive effects. It returns 4 here. An unweighted average across the four deviations instead returns zero. If the four bits are selected independently with probability one half, exactly 4 of 16 assignments reveal the deviation. An independent random design misses it in ten tries with probability $(3/4)^{10}$, about 5.63%. The deliberate contrast is valuable because the rival was specified before measuring it. A zero contrast rules out only this particular component for the measured pairs.

**What could fool us?** Probability alone curves even when the margin adds exactly. Use a fixed pair of logits for the primary endpoint and show probability separately. Verify a no-op donor, swap within one layer before crossing layers, distinguish a simultaneous donor replacement from recomputing later donors, and keep the original activation baseline. Choose the pair and ranking on development prompts. Estimate signed and absolute deviations on new prompt families, with all interventions on one recipient kept together. Compare to repeated identical runs for a numerical tolerance set beforehand. If only probabilities move nonadditively, drop the interaction claim on margins. If only the word chosen for maximal error shows the effect, report a worked example and leave transfer open.

**Source check.** [Zhang & Nanda, ICLR 2024, §5 and Fig. 5](https://arxiv.org/pdf/2309.16042#page=8) compare simultaneous MLP windows with sums of individual patches and typically find a larger peak for the former. Their [Appendix G.3, Figs. 20–23](https://arxiv.org/pdf/2309.16042#page=23) lets a reader change the metric. The paper concerns layers and factual recall. The four-head construction here asks the converse question about what perfect agreement could conceal.

**Try a different case.** “Your streamed map keeps every single effect and two exact group totals. Which mixed swap would you save before deleting the activations?” Use the four-cell counterexample just derived. A summary with only the mean of the signed errors can erase heterogeneity. If the intended statistic is typical absolute error, two words with errors +4 and −4 give mean zero and mean absolute error four. Keep pair IDs, prompt families and counts, plus enough row-level contrasts to reselect or resample if those are claimed. Streaming a mean of absolute errors is adequate for that fixed mean alone.

**Boundary for an ambitious reviewer.** Even measuring all pairs cannot certify global additivity. Put A,B at ranks 1,2, C,D at 3,4 and E,F at 5,6. Add a term $4(A-B)(C-D)(E-F)$. Every set of size two or less, the top five, the complement and both prefix climbs have zero residual. ACE adds four. Of the 64 settings exactly eight have a nonzero residual. This strengthens the four-head argument while explaining why the proposed mixed pair is a targeted test. The author should precommit which rival the test addresses.

</details>

#### W52 · One measurement has a different guarantee from four

[Same B11 path, W52.investigation and check, 1356–1381](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json). Use G46 to frame the clamping question above. Keep the saved map, top five, complement, prediction of the worst position, fixed climb, zero check, G40 F1 and X16 retrieval. The mirror proof uses a different intervention.

**Predict.** Can one arbitrary high–low pair diagnose the hidden term 4(A−B)(C−D)? A specified AC works against this named rival. Comparing m(AC) to m(A)+m(C)−m(empty) uses one *additional* observation only if the other three already exist for the same word and donor. Recovering the alternating contrast without relying on those baselines needs four mixed measurements. A zero for an arbitrary pair has weak force.

**Numerical trap.** The 5.63% miss rate in ten independent draws is correct when four specified membership bits are independent fair coins. Under a hypothetical map with 144 candidates and just four revealing unordered pairs, ten independent random two-head draws with replacement across trials miss with probability 99.612%. Restricting each draw to one of five high and one of 139 low still misses with probability 94.391%. The formula is (1−4/N)¹⁰ for N eligible pairs containing the four. The 144 calculation concerns one position. The actual global five-versus-rest comparison spans 720 cells. Never attach 5.63% to a ten-pair audit.

**Acceptance.** Prespecify candidate identities on development examples, then compare the four deviations on held-out prompt families with fixed patch convention, logit margin and no-op tolerance. Give probability curvature and a third-order term as rivals. One residual can reject exact additivity. Neither a clean pair nor all clean pairs certify it. If no pair is justified beforehand, keep the example as a proof of possibility. Do not describe the deliberately chosen AC as a search algorithm.

**One new W52 author regression test.** [Goodfire G46, CPU-side writer under shipping activations](https://www.goodfire.com/blog/interpretability-infra-at-frontier-scale) describes restoring per-sequence provenance from scheduled batches. Suppose predicted sums for two recipients are (3,5) and measured joint effects are also (3,5). Reverse completion order without the recipient key. Both multisets, every marginal moment and the mean signed residual remain identical, yet mean absolute residual becomes 2 instead of zero. Reversing storage order while retaining keys must leave the result fixed. Reject duplicates and unmatched keys before scoring. A running mean of *already paired* absolute residuals is sufficient only for that fixed mean. This gives G46 a direct role without using its future threshold task. [G51's AP293 index at 10:23 and 21:42](https://www.goodfire.com/blog/ap293-guest-lectures-25) distinguishes contribution and explanation. [A50's original examples](https://transformer-circuits.pub/2025/october-update/index.html) concern context-dependent features across SVG, ASCII and prose. Keep their direct uses distinct.

## Why keep the original reading IDs?

See the [assignment and return audit](01-Changes.md) for mode, scheduling and cross-reference risks.

See also [the forty comparisons](02-ICL.md) for the other framing decision.

**Minimum acceptance.** The learner can choose before seeing the answer, recover the relevant two numbers or the signed mixed effect from the card, and name an observation that would defeat the favored explanation. Preserve 60 weeks, 213 assignments and 732 distinct returns. The proposed full diagnostics belong to authors. The short cards use printed values and do not request network runs.

The earlier option was to lead directly with X28 or A5. Use them as callbacks only. Changing a focus ID without checking consumers can alter a separate exercise. The mirror alternative is examined in [Response curves](17-Mirror.md).

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
