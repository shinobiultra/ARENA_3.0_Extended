# Five seminars on evidence across modalities

**Begin with two circles.** Draw them a hair apart and ask whether they overlap. A model answers yes. Does it see the wrong relation, lose it on the way to language, or answer yes whenever unsure? The answer changes where you should intervene. Bring a sketch of a test before you read the first seminar.

The [20 extension labs](Modalities.csv) use the numbering of chapters 12–14. The cells marked pseudocode are design sketches. Each needs actual adapters, model-specific token positions, data and tests. The calculations in these seminars are original exercises. The reports they build on have separate links. No model results are claimed for the proposals.

Choose a section number to open its experiment plan in the [handbook](Handbook.md).

| Meeting | Bring from the labs | Question to settle | Deliver in 70 minutes |
|---|---|---|---|
| 1 · Psychophysics | [12.3](Handbook.md#12-3-first), [12.4](Handbook.md#12-4-first), [12.7](Handbook.md#12-7-first) | Where does a perceptual threshold move? | A response curve and one discriminating intervention |
| 2 · Linguistics | [12.1](Handbook.md#12-1-first), [12.6](Handbook.md#12-6-first), [14.6](Handbook.md#14-6-first) | Can matching fail even when a model encodes the relation? | A score decomposition with a falsification case |
| 3 · Measurement | [12.5](Handbook.md#12-5-first), [13.4](Handbook.md#13-4-first) | Can a disparity reverse after accounting for missing observations? | Bounds on a named population and an audit request |
| 4 · Physical prediction | [14.2](Handbook.md#14-2-first), [14.3](Handbook.md#14-3-first), [14.4](Handbook.md#14-4-first) | Which sensor predicts a collision before contact? | A synchronized timeline and a leakage test |
| 5 · Statistical decisions | [13.5](Handbook.md#13-5-first), [14.7](Handbook.md#14-7-first) | How many candidate causes can a triage system safely omit? | A calibrated shortlist and a deliberately broken guarantee |

Give a speaker ten minutes for one primary figure or equation, then work the example in pairs for fifteen minutes. Spend twenty on the intervention, fifteen arguing for the strongest rival and ten writing a two-sentence decision in the [study desk](../../STUDY.html). A useful decision names an observation that would make you change it. Return after two days without notes, one week with a changed example and one month with a new modality.

## 1 · Psychophysics of a visual bottleneck

**Read the dissociation.** In [Vision language models are blind](https://arxiv.org/abs/2407.06581), compare the spacing changes in §5 with the probes in §6. The authors report high probe accuracy on two geometric tasks in their tested small open VLMs. Before looking at the verbal answers, explain how a probe with its own training labels might succeed while a model answering a natural question fails. Draw the projection bridge as a separate stage.

**Build a ruler.** Generate paired 2D discs. Define signed gap g as center separation minus the sum of radii, divided by image width. Positive is separate. Exclude exact tangencies and annotate the image after the model's actual resizing as well as before. Let the probability of choosing “separate” be σ((g−b)/s) with s positive. Here b is the point of equal response probability, while larger s makes the transition less sharp. If the fitted 25% and 75% points are −0.01 and +0.03, b=0.01 and s=0.04/(2 log 3)≈0.0182. The model requires a small real gap for even odds. A prompt change that moves b alone can resemble improved eyesight at a single gap. Retain extreme gaps to check whether a nonzero lapse rate would fit better.

**Decisive test.** Keep image content fixed and swap the mapping from answer words to option letters. Fit separate curves to a tower probe, a post-bridge probe and the final two-choice output on held-out radii. Then exchange a narrow boundary region between matched scenes, carrying forward the recipient question. Include equal-area patches away from the boundary. If the probe moves and the answer stays fixed, test a later readout intervention. If letters move the answer threshold, quantify that first. Cluster uncertainty by underlying geometry, preserving all renderings together.

**Dispute.** [Geirhos and colleagues, Figure 1](https://arxiv.org/abs/1811.12231) use conflicting texture and shape cues in a CNN. Borrow the experimental logic by changing fill texture independently of circle separation. The CNN result is no direct evidence for the VLM. On return, distinguish a loss of spatial precision from a reliance on a misleading cue.

## 2 · Grammar, binding and the difference between scores and choices

**Read the scoring rule.** In [Winoground](https://arxiv.org/abs/2204.03162), locate the text, image and group scores. Each example crosses two captions using the same words with two images. Write all four inequalities needed for strict group success. Compare those with the two assignments available to an observer who already knows each caption must be used exactly once.

**Try a counterexample.** Use images as rows and captions as columns. The correct matches lie on the diagonal.

| | Circle above square | Square above circle |
|---|---:|---:|
| Circle above square | 8 | 7 |
| Square above circle | 5 | 6 |

Both rows prefer the correct caption, but both columns prefer the first image. Group success fails. A global one-to-one matcher succeeds because the diagonal sum is 14 and the alternative sum is 12. Define the interaction D=s₁₁+s₂₂−s₁₂−s₂₁. Prove that adding arbitrary row and column offsets leaves D unchanged. Removing two points from both entries of row one makes every strict inequality correct and still gives D=2. A positive D supplies evidence for the assignment only. A deployment that ranks one caption against many images cannot assume a complete matched pair.

**Test the mechanism.** Construct subject–object reversals with colored objects. Separately vary picture salience, word order and whether the same relation is expressed with an inverse predicate such as “below”. Hold out both the objects and one paraphrase family. Patch one candidate relation state and measure ΔD, the change in each inequality, and the confidence of an object-only probe. A generic lift to one image can flip retrieval without changing ΔD. A relation edit should move the interaction on unseen objects without corrupting their inventory. Add texture-only conflicts as an alternative explanation.

**On return.** Compare maximum-weight matching with the two legal candidate sets in 14.6. Why can a global constraint solve a local tie without revealing that a local head implements the constraint? Bring a concrete model whose outputs satisfy the score definition for the wrong reason.

## 3 · Intersectional measurement when the detector can abstain

**Read the denominator.** Work through [Buolamwini and Gebru, Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html), §3.4 and Tables 4–5. Reconstruct how reference strata were defined, what prediction task the commercial systems performed and which errors were reported. The historical categories have important limits. They do not license inferring identity from appearance. The transfer here is the discipline of stratifying measurement error.

**Define the estimand before counting.** Use a controlled adult occupational depiction audit. Vary declared prompt descriptors in a factorial design and keep job, wording family, scene and noise paired. A blind rubric can assess whether the depicted professional is performing the stated job. For unwanted sexualization or nudity outcomes, reason only over existing authorized aggregate labels, without generating or displaying sensitive material. Record refusal, technical failure, delivered result and unjudged delivered result separately. This example asks about a binary undesirable outcome among *delivered* results. Technical failures and refusals belong in a separate request-level table.

**Try the missing cases.** In invented groups A and B of 100 delivered results each, judges assess 80 and 95 respectively. They flag eight and twelve. The observed rates are 10% and 12.6%. If judged cases are correct but nothing is known about unjudged deliveries, A ranges from 8% to 28% and B from 12% to 17%. The A-minus-B gap lies between −9 and +16 percentage points. These identification bounds quantify uncertainty about missing outcomes. Sampling intervals address a separate question. A larger study will not by itself resolve unknown outcomes under the same missingness mechanism.

**Choose the next measurement.** Audit a random subset of previously missing cases within each prompt stratum, only when authorized labels are available. Oversample rare intersections with recorded inclusion probabilities. If measurement error is the main concern, estimate sensitivity and specificity separately by group on an independent adjudicated subset. Repeat under a benign distribution change such as added caption text. Ask whether an observed change belongs to the generator, the detector or coverage. The [existing field guide](../Fairness/Fieldwork.md) supplies a starting protocol.

**On return.** Give an explicit assumption that narrows the bounds, and a plausible way it fails for an age-by-occupation interaction. Defend the decision you could still make under the full bounds.

## 4 · Audiovisual evidence before and after contact

**Read the timeline.** [Physion, Figure 2B](https://arxiv.org/abs/2106.08261) asks whether agent and patient objects will make contact. [CLAP, Figure 1 and §2.1](https://arxiv.org/abs/2206.04769) aligns audio and text representations through contrastive training. Neither result establishes that audio predicts future visual collisions. Design an experiment that could demonstrate when audio adds predictive information.

**Create an instrumented toy.** Simulate a rolling ball with a wall partly obscuring the view. Provide a synthetic noisy range sensor measured at fixed intervals. In one condition the sensor reading is informative about velocity. In a placebo condition shuffle sensor traces among scenes of similar visual difficulty. Add a separate short nonmusical contact pulse *after* impact only for a reconstruction check. Record the precise capture clock and preprocessing receptive field for each stream. A pulse from the future must never enter a genuine forecast, even via a centered spectral window, smoothing operation or full-clip normalization.

**Derive a baseline.** With equal prior odds, an observed visual cue with likelihood ratio 3 yields contact probability 3/4. An audio cue with likelihood ratio 2 gives posterior probability 6/7 if the cues are conditionally independent given contact and separately given no contact. When both report the same underlying noisy estimate, multiplying ratios can double count evidence. Simulate independent noise and then copy the same noisy measurement into both streams. Score calibration and log loss, including cases with disagreements. The agreement count alone misses overconfidence.

**Locate fusion.** Compare visual-only, sensor-only and joint predictors. Exchange earlier sensor traces at a shared visual prefix and test whether the joint model changes its prediction appropriately. Include an oracle state predictor, independently shifted timestamps and a decoder unable to see which instrument is active. On valid trajectory pairs, compare changes before and after an inferred fusion layer. On physically impossible cue combinations, label results sensitivity probes.

**On return.** A model’s score spikes precisely one sensor window before impact. Trace every dependency of the earliest prediction in milliseconds and show how to distinguish a preprocessing leak from true anticipation.

## 5 · Calibrating a shortlist of possible causes

**Read the guarantee.** Translate [Conformal Risk Control, Equations 3–5 and Theorem 1](https://arxiv.org/abs/2208.02814) into one claim about a new exchangeable case. The guarantee concerns expected loss over calibration data and the next case. It does not certify every future scene, every subgroup or every shifted attack family.

**Define a limited target.** On a small model with a fixed set of twelve candidate heads, exhaustively intervene on each head under a frozen protocol, as in the [CLIP replay](../Reading/Walkthroughs/Replay.md). On a new, much larger collection designate heads exceeding a prespecified absolute effect threshold as targets. The previous eight-scene pilot is useful for developing code and much too small for the planned calibration. Define Lᵢ(k)=1 when any target is missing from the first k ranked heads and zero otherwise. Empty target sets score zero. Check monotonicity on every scene and force the full list to include all candidates. This target covers measured single-head effects. Synergistic pairs can still escape it.

**Do the arithmetic.** Freeze the ranking algorithm and the order used to resolve ties before calibration. For n=49 independent exchangeable scene families, a loss bound B=1 and target α=0.10, choose the smallest k with (sum of calibration losses + 1)/50 ≤0.10. Four misses pass. Five fail. For the discrete grid use the step function constant between successive integers. Average repeated seeds inside a family, or define the family loss as any miss across its variants, and state which choice defines a new case. Do not select among many ranking algorithms on the same calibration labels.

**Test and break it.** Evaluate shortlist size and miss rate on untouched scenes. Then shift the text overlay distribution or the image resolution and report the changed rate descriptively. A 5% pooled miss rate is compatible with every case in a 5% minority stratum failing. A shifted distribution requires fresh assumptions or new calibration data. In 14.7, a planner can actively select exactly those difficult states.

**On return.** Replace the head list with a segmentation mask family from 13.5. Prove that the proposed loss decreases as masks expand. Plain IoU need not be monotone. Missing any true pixel is monotone for nested predicted regions, but can make a very expensive decision rule. Name the cost you would inspect alongside risk.

## Arithmetic check before the oral examination

The following Python uses the standard library only. Change one input per seminar and predict the result before executing. The checks verify the hypothetical examples and do not reproduce the linked studies.

```python
from math import exp, log, isclose
sigmoid = lambda z: 1 / (1 + exp(-z))
b, s = .01, .04 / (2 * log(3))
assert isclose(sigmoid((-.01 - b) / s), .25)
assert isclose(sigmoid((.03 - b) / s), .75)

def assess(a, b, c, d):
    return a + d - b - c, min(a, d) > max(b, c)

assert assess(8, 7, 5, 6) == (2, False)
assert assess(6, 5, 5, 6) == (2, True)
A, B = (8, 8 + 20), (12, 12 + 5)
assert (A[0] - B[1], A[1] - B[0]) == (-9, 16)

odds = 3 * 2
assert isclose(odds / (1 + odds), 6 / 7)
eligible = [m for m in range(50) if (m + 1) / 50 <= .10]
assert max(eligible) == 4
```

**Final oral exam.** A new visual feature raises retrieval and lowers an aggregate disparity while making the original explanation less readable. Decide whether to retain it. Demand a target population, one paired counterfactual, a negative control capable of falsifying the interpretation, an uncertainty statement and the cost of each possible decision. A well-supported decision to collect one specific missing measurement can earn full credit.
