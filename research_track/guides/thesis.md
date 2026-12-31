# Which question deserves a paper?

One that you've tried to break for months, and that still stands. You can have one by W56 for little extra time, because most steps take the place of a bonus. If you usually skip the bonus, it's about three hours over the year.

| Week | Your step | In place of | Time |
|:--|:--|:--|--:|
| [W05](../blocks/B01/README.md#w05--can-a-good-score-reward-bad-language) | Choose the result that surprised you most, and go one step further | the sentence for your note | 5 minutes |
| [W15](../blocks/B03/README.md#w15--does-the-representation-have-to-be-linear) | Build the simplest other story | the bonus | 30 minutes |
| [W30](../blocks/B06/README.md#w30--can-the-reader-say-unknown) | Run a comparison in which the two disagree | nothing, it's part of the week | 1 hour |
| [W45](../blocks/B09/README.md#w45--can-a-monitor-transfer) | Keep the question, or let it go | the bonus | 15 minutes |
| [W55](../blocks/B11/README.md#w55--would-you-get-my-number-from-my-paragraph) | Let someone else get your strongest number from your recipe | the bonus | 30 minutes |
| [W56 to W60](../blocks/B12/README.md) | Ask each week's question of what's left, then say what could still test it | the bonus | 20 minutes each |

**You may change your question.** Most first questions aren't good ones, and you'll know much more by W15 and W30. Then go back one step only, and name the new question's simplest rival before you run anything.

**Letting go counts as a success,** if you can say why. "The simpler story is enough, and here is the comparison" is a result. So is "nothing I can run would settle this".

You need no new notebook. Everything fits into the [experiment note](note.md) that you already keep.

## What can still test your claim?

An example that helped you choose a claim can't test it any more. It doesn't matter in which week you saw it, or what you measured on it. So before you count a result as support, ask what was new in it.

| What was new | What you learn |
|:--|:--|
| Other examples | Does it hold beyond your list? |
| Another model, or the same one trained again | Does it hold beyond this one network? |
| Another prompt or measure, with the same examples | Does it depend on how you ask? |
| Another person, with your recipe and your examples | Did you write down what matters? |

All four are worth having. But only the first gives you more examples. At the end of W55 you'll count a case from this course in which three results agree.

## How one of our claims shrank

We put this path together afterwards, from results in this course. Each part gives away the weeks in its title, so do those first.

<details>
<summary>W04 to W27 · A surprise, a simpler story and a comparison</summary>

**The surprise, W04.** Take *Italy*'s state from a sentence about wine, add the average step from the other 35 names and put it in place of *France*. GPT-2 says *Rome*. It works for all 36 countries. So here's a claim: *the state at a country's name holds its capital.*

**The simpler story, W26.** The state only says "something Cuban", and the question says "a capital goes here". You built that: two lists of scores, added up, without ever putting *Cuba*'s state into the question. The sum names 36 of 42 capitals. With the state in the question it's 33.

**A comparison, W27.** If the first blocks have to look up the capital, you shouldn't find it before they have run. But you do. In the word's own vector, the capital is among the ten best words for 43 of 46 countries. After four blocks, the lens you built finds 41.

**Keep it, or let it go?** Let it go. The state may hold the capital, but none of these results shows more than the name gives away. A smaller claim is left: *with the copied state, GPT-2 gets the first token of the capital right for 33 countries in 42.* Is that a lot? To find out, we'd have to type the names into the same question.

</details>

<details>
<summary>W55 · A second lab, new countries and the sentence that's left</summary>

**A second lab.** Follow our paragraph in 64 sensible ways, and you get anything from 0% to 79%. So the recipe belongs in the claim: the start token comes before the name, and we take the state after four blocks and put it in after one.

**The typed name, and other countries.** How could two methods each get 33 of 42 right yet disagree? A replay of the two prompts found that copying alone got Jamaica right and typing alone got the Netherlands right. We score the first token. For Nairobi even ` N` earns the point.

Now try the 48 other names, 41 of which were already on W26's longer list. There it's 22 against 24. Both got 21 right. Only the copy got Mexico, and only the typed name got Venezuela, Albania and Kenya. Check the rows with `python -m research_track.labs.country_rows`. What would you lose by shuffling one column?

Copy minus typed is −4.17 percentage points. Resample 48 whole pairs with replacement from this list and take the middle 95% of the differences. The paired bootstrap interval runs from −12.5 to +4.2 points.

**What we'd sign.** *In GPT-2 Small, with this recipe and this prompt, copying the state gave the right first token for 33 of 42 names and 22 of 48 other names. The typed name got 33 and 24.* We'd have liked to write "about as often". But we never said how close counts as equal, and the typed name could still be more than ten points ahead. Either way, it's a long way from "holds its capital".

**What could still test it?** None of these 90 names, because their results wrote the sentence. We'd need countries from none of our lists, or another model. And this time we'd say beforehand which gap still counts as equal.

</details>

## Three projects to start from

Has nothing surprised you enough? Start here.

A model answers A when you give it one clue. A later clue changes the answer to B or C depending on the first input. Could you tell which alternative it had available before seeing the second clue? Start with a synthetic update task. Then try the same paired comparison in vision, in training, or in a monitor.

These are proposed studies. Treat novelty as open. Read the closest studies and their public reviews to find a rival account you can test.

## Project A · What remains of the runner-up?

**Setup.** Two histories yield probabilities $(.60,.35,.05)$ and $(.60,.05,.35)$ over A, B and C. Both start with A at .60. Apply the same likelihood multiplier $(1,3,1)$. Derive the new normalized beliefs and identify the new leader in each case. A top-one-only state cannot distinguish these inputs if all later evidence and randomness are held fixed.

**The trap.** A transformer can reread its context. Correctly answering the follow-up does not establish that the alternative survived in the measured vector. A sparse code can also contain a pointer to a previous token. Test a genuine bottleneck before scaling.

1. **Ground truth.** Generate synthetic three-choice tasks with balanced identities, permuted verbal labels and nuisance paraphrases. Randomize leading answer position and evidence order. Define a finite-state oracle with both full-belief and leading-class-only variants. Verify the cases on which their predictions differ.
2. **Positive and negative controls.** Train a small state bottleneck on the update task. After step one the second stage can access only the stored vector and the same new likelihood. Compare full posterior, top-one, top-one plus confidence, shuffled vector and an equal-capacity random readout. Try a state that stores the original observations verbatim. It may pass without encoding an explicit posterior.
3. **Primary endpoint.** On held-out pairs where the leader is identical, estimate how often swapping the retained state flips the updated answer in the *predicted direction*. Report both orientations. A complementary score is the donor-directed change in B-versus-A margin under an identical update. Use identities disjoint from tuning, keep both members of each world together and report the matched wrong donor.
4. **Readout comparison.** On the same frozen donor and token, compare ridge on raw and PCA states, unembedding, tuned lens, J and J++ where available, Patchscopes and one language reader. Score intermediate B-versus-C identity and calibration before any later clue. Fit all probes on the same labels. Log added prompts and any unavailable models. For unmatched checkpoints, make separate within-model comparisons.
5. **Vision transfer.** Keep the top object fixed. Place weak evidence for one of two alternative objects in a controlled region. Hold the follow-up cue constant. Change one region while matching history, then reverse them. Use the same readout panel and inspect whether contextual visual neighbors favor the alternative. Vary cue language with paired English, Czech and Japanese prompts reviewed by fluent speakers. Balance label token counts or score entire continuations.
6. **Harder test.** On a standard decoder, compare full-context inference with a token-restricted continuation in a model trained or validated for that restriction. Audit every cache and residual route. Cutting access is itself a distribution shift. Check preserved performance on an easy leader task and a known retained bit. An inconclusive bottleneck is a result worth saving.

**Three interpretations.** Decoding alone supports availability to that reader. Reliable interchange plus controls supports use of the retained information for that update. Transfer to novel likelihood functions, with calibration and an explicit alternative to observation storage, strengthens the belief-state interpretation. None implies conscious consideration.

<details>
<summary>Exact answer and a stronger confound</summary>

After scaling by 100 the two unnormalized vectors are $(60,105,5)$ and $(60,15,35)$. Dividing by 170 and 110 gives $(12,21,1)/34$ and $(12,3,7)/22$. B leads in the first case and A in the second. A one-bit code storing “was B second?” can answer this particular update perfectly. To require more structure, hold the ordering constant and vary the runner-up mass across the boundary $p_B=p_A/3$. Randomize which likelihood component changes and by how much. Evaluate calibration across unseen updates.

</details>

## Project B · Trace the origin of a visual shortcut

Use two worlds with identical object frequencies and different correlations between the visual cue and caption. Keep the rendering seed fixed within a pair. Start with one local patch feature at a time. Compare a miniature VLM trained end to end, a frozen vision encoder with a trained connector and a released checkpoint with unknown data. The third is a transfer study. It cannot identify a pretraining cause from behavior alone.

Track the visual representation before the connector, after it, at early language fusion and immediately before the answer. Measure how swapping image, caption and activation changes object margin, readout rank, answer and report separately. If a probe retrieves the right object before and after the connector but a matched final-state patch rescues the answer, test the cheap possibility that the final patch simply injected the answer. Patch unrelated tasks sharing the same answer and a different question about the same object. Include unrelated control objects.

**Evidence for the training claim.** A randomized change to training shifts dependence on the cue on unseen object families. A preregistered intervention predicts and partly reverses that shift while a matched control does less damage. If this fails, publish a narrower measurement of the gap between visual evidence and decisions. Compare [POPE](https://arxiv.org/abs/2305.10355), [training bias](https://arxiv.org/abs/2508.04567) and [SugarCrepe](https://arxiv.org/abs/2306.14610) for three different ways evaluation can mislead.

## Project C · Is a verbalizer useful when the model gets more compute?

Cross fixed visible budget and recurrent steps only in a model exposing both controls. Predict the alternative before the update and the induced error after it. Label events independently using twins. Compare pre-answer readout, text, logits and a simple combined score at fixed false alarms. Freeze the monitor first. Refit with the original budget and repeat under a new cue family. Include a readout from a previous step and a shuffled step number.

**Decisive result.** The extra reader must improve the operational metric on unseen tasks after accounting for timing and extra inputs. Measure inference cost, false positives and interval width. If a one-dimensional logit margin matches the reader, that is the method to beat. The guardian against circularity is a separate outcome generator. Never train, tune and certify against the same probe.

## Research bets · one afternoon each before selecting two

| Question | Cheap distinguishing test | Result that should cool your interest |
|---|---|---|
| Can GRPO train a more causal verbalizer? | Score a description by its preregistered prediction of two harmless interventions on held-out objects. Hold reconstruction and length constant. | A text-only reader predicts the same signs, or the gain vanishes under paraphrase. |
| Is the decoder and reconstructor pair using an arbitrary code? | Cross two separately trained encoders and decoders. Compare to a lightweight vocabulary alignment and an independent truth judge. | Different latent scales explain the entire diagonal advantage. |
| Is a visual patch interpreted with future words? | Blind-score retrieved prefixes before and after revealing suffixes. Pair a correct suffix with a swapped one. | Full sentences improve local accuracy even when the matched token is randomized. |
| Is J++ selecting words or discovering computations? | Cross backward rule, cluster weighting, token mask and layer selection. Include an identical-label linear baseline. | All gains reduce to candidate restriction or selecting seven attempts. |
| Can a weak nonlinearity beat J++ fairly? | Freeze the map. Add a low-rank quadratic correction with the same label budget and a held-out operation family. | It wins only on seen templates or loses calibration. |
| Does recurrence implement a Bayesian update? | Fit a known hidden-state process and compare Jacobians of the update under different likelihoods at matched belief. | Step number or raw prefix length predicts the same geometry. |
| Are opposite rays costly under visual co-occurrence? | Train on mutually exclusive versus jointly present shapes. Match frequency and clean accuracy. Evaluate benign contrast and blur sensitivity. | Changes track pixel contrast alone and disappear under matched input statistics. |
| Can a rare useful signal disappear under compression? | Cross raw, PCA, whitened and random projections on weak object presence at four label budgets. | Raw and reduced models agree within paired uncertainty at every supported rank. |
| Is an English-language verbalizer biased against a Japanese cue? | Keep the image fixed, translate the prompt and reader separately. Balance token count and label frequency, then blind-score. | A tokenizer or translation control predicts the entire gap. |
| Can Shapley and patching disagree for an informative reason? | Enumerate a tiny three-component circuit with redundant and synergistic paths. Change the missingness rule, then test in a real head pair. | The disagreement follows baseline choice alone without a new prediction. |
| Can a definition change a learned concept? | Supply two compatible paraphrases and a boundary-changing definition. Hold the noun constant and test a borderline example from an unseen source. | Surface lexical overlap wins on matched negatives. |
| Can a reviewer predict which circuit will fail? | Mask a paper's appendix. Forecast the first control that invalidates a claim, then compare with reviews, rebuttal and revision. | The review adds no discriminating test beyond a generic checklist. |
| Is the simplest monitor the best on a rare class? | Compare output entropy, a low-rank probe and a verbalizer on identical pools, scoring precision at a locked 80% validation recall target. | The advanced monitor wins only after reselecting thresholds on test. |
| Does a JEPA keep useful uncertainty? | Mask ambiguous object identity and ask what a second glimpse resolves. Compare latent prediction and pixel reconstruction under matched downstream heads. | Both match a texture baseline after balancing background. |
| Can one trace the same rule across seeds? | Align independently trained networks, then transfer a patch on an unseen rule. Compare CKA and causal success. | Similarity rises without any transfer of intervention effects. |
| Does a model know when an explanation needs more evidence? | Permit an abstention and an extra neutral observation on an ambiguous synthetic scene. Score selective risk and improvement after the glimpse. | Calling for more evidence is predicted entirely by image brightness or question length. |

## From a first pass to an actual paper

**First six sessions.** Write two rival computations and a distinguishing table. Generate a pilot with one hundred synthetic worlds. Get the symbolic oracle and the deliberately lossy model working. Fit a small readout and a metadata-only baseline. Try the paired intervention. Finally exchange the identity, language or direction of the update. Each step should leave an inspectable artifact. If the oracle is indistinguishable from the cheap baseline, fix the task before fitting anything larger.

**When a result looks exciting.** Write the strongest possible objection, an analysis that would prove it right, and a figure that would make you abandon the main claim. Check a public review, rebuttal and later version of a related paper. Record the date, exact figure, metric and revision. Compare a direct reproduction on the stated model with a partial replication of one result and an analogue on a new architecture. Label them accordingly.
