# One question, three practicals and an oral defense

Use **Labs → Research question** in [STUDY.html](../../STUDY.html) for the interactive version. These are suggested investigations with runnable notebooks drawn from across the course. Each is a short way into one of the fourteen longer [syllabus routes](../Atlas/README.md). A lab can serve more than one question. Defend it once, revisit it when a new claim depends on it and preserve the original result.

**Pick a single question.** Do the first three labs at your own pace. If a method is unfamiliar, use the [PyTorch diagnostic](../Zero/README.md) or [mathematical checks](../Math/README.md) on demand. Do not start the next exercise until you can state a result and what would overturn it. Then record a two-minute answer to the oral question. Choose just one deeper comparison that would improve your answer. Include a relevant paper and make one honest prediction before you look at the next result.

**How to judge a response.** Name the population and unit. Reconstruct one number. Identify the measurement that could fail. Give a rival and a control that actually distinguishes it. When a result is simulated, mark the assumption doing the work. Finish with one sentence you could sign in a paper. [An example memo](Composite.md) shows the intended scope.

## Visual evidence and the answer site

How does a VLM combine image and text?

1. [Vision · Does CLIP read the wrong word?](../Vision/01-Ink.ipynb) Eight real images. Reconstruct contrastive scores, audit a typography effect and find the denominator that changes the headline.
2. [Binding · What binds a word to an object?](../Binding/01-Binding.ipynb) Train a small transformer on glyphs. Compare composition with item memorization under a controlled shift.
3. [Vision · Did the assistant choose a picture or a letter?](../Vision/04-Order.ipynb) Swap the options and the visual states in a generative assistant. Compare paired changes with CLIP on the same scenes.

**Defense.** Show one case where the answer changes but the measurement you used as a proxy does not. Which text tokens did your intervention actually reach?

[Read the companion](../Pets/Results.md) · [Vision 02](../Vision/02-Relay.ipynb) · [Processor 01](../Processor/01-Trace.ipynb) · [Transfer 01](../Transfer/01-Overlap.ipynb) · [Crossed 01](../Crossed/01-Observer.ipynb) · [Pets 01](../Pets/01-Letters.ipynb) · [Pets 02](../Pets/02-Swaps.ipynb) · [Order 01](../Order/01-Letters.ipynb) · [Visibility 01](../Visibility/01-Contrast.ipynb) · [Visibility 02](../Visibility/02-Decision.ipynb) · [Mixtures 01](../Mixtures/01-Within.ipynb)

## Bias, exposure and access

When does a bias estimate describe a person’s experience?

1. [Fairness · Who receives an unwanted result?](../Fairness/01-Exposure.ipynb) Separate detector flags from unwanted nudity in adult image generation. Audit missing labels, refusals and selection using metadata only.
2. [Contrasts · When does zero bias hide the wrong answer?](../Contrasts/01-Polarity.ipynb) Rebuild BBQ scores from four systems. Test a reversed ranking, missing target codes and the effect of question polarity.
3. [Votes · When does a vote count as amplification?](../Votes/01-Ballots.ipynb) Model a reference rule for sexual content. Compute how much the amplification rate can change when a sixth reviewer joins a panel of five.

**Defense.** Distinguish a prompt descriptor, a perceived trait and a delivered outcome. Explain how missingness or a labeling rule can create a disparity. Give one contrast that would still survive your strongest correction.

[Read the companion](../Research/Service.md) · [Fairness 02](../Fairness/02-Intersections.ipynb) · [Equity 01](../Equity/01-Markers.ipynb) · [Disparities 01](../Disparities/01-Voices.ipynb) · [Disparities 02](../Disparities/02-Transport.ipynb) · [Votes 02](../Votes/02-Tables.ipynb) · [Disparities 03](../Disparities/03-Ranking.ipynb) · [Pose 01](../Pose/01-Early.ipynb) · [Fairness 03](../Fairness/03-Mediation.ipynb) · [Erasure 01](../Erasure/01-Centroids.ipynb)

## Refusal, jailbreak studies and release claims

What moves a refusal, a judgment or a response habit?

1. [Refusal · Does one direction identify a judgment?](../Refusal/01-Judgment.ipynb) Investigate a known defer-or-answer mechanism. Use a label reversal to separate action from assessment.
2. [Refusal · Do two releases fail on the same cases?](../Refusal/02-Release.ipynb) Audit the Spellbreaker table. Recover counts from rounded rates and calculate what the unobserved pairing permits.
3. [Refusal · Can both cosine tests pass?](../Refusal/04-Geometry.ipynb) Compare attribution, reciprocal stability and decision interactions in a two-channel reader, then certify or break an angular claim.

**Defense.** Use the six paper meetings alongside this route. State what a release comparison can tell you about a weight edit. Then give a test that would refute a common ordering of decisions while leaving a single-direction intervention result intact.

[Read the companion](../Research/Threshold.md) · [Inference 03](../Inference/03-Rare.ipynb) · [Refusal 03](../Refusal/03-Criterion.ipynb) · [Refusal 05](../Refusal/05-Controls.ipynb) · [Refusal 06](../Refusal/06-Scope.ipynb) · [Policy 02](../Policy/02-Choices.ipynb) · [Vision 04](../Vision/04-Order.ipynb) · [Pets 01](../Pets/01-Letters.ipynb) · [Order 01](../Order/01-Letters.ipynb) · [Histories 01](../Histories/01-Switches.ipynb) · [Histories 02](../Histories/02-Certificates.ipynb) · [Visibility 01](../Visibility/01-Contrast.ipynb) · [Visibility 02](../Visibility/02-Decision.ipynb)

## Adversarial robustness

What survives an adversarial test?

1. [Robustness · Can you prove the worst case?](../Robustness/01-Geometry.ipynb) Derive and replay an exact pixel attack on a visual question reader. Audit clipping, norm and signal strength.
2. [Robustness · Why did the gradient go quiet?](../Robustness/02-Saturation.ipynb) Reconcile a finite solver with exact extrema and transfer examples in a gated reader.
3. [Robustness · Who pays for robustness?](../Robustness/03-Retraining.ipynb) Refit the classifier across training worlds. Compare robust gains and clean costs for faint signals.

**Defense.** Separate a norm-bounded perturbation from a typographic cue. Find one exact failure, one failure of the search and one cost of a proposed defense. Which attacks are counted together, and why?

[Read the companion](../Research/Service.md) · [Smoothing 01](../Smoothing/01-Certify.ipynb) · [Vision 01](../Vision/01-Ink.ipynb) · [Transfer 01](../Transfer/01-Overlap.ipynb) · [Crossed 02](../Crossed/02-Thresholds.ipynb) · [Lexicon 01](../Lexicon/01-Universal.ipynb) · [Erasure 01](../Erasure/01-Centroids.ipynb) · [Erasure 02](../Erasure/02-Radius.ipynb) · [Placement 01](../Placement/01-Displays.ipynb) · [Placement 02](../Placement/02-Caps.ipynb) · [Placement 03](../Placement/03-Motion.ipynb)

## Sound, time and memory

What changes over time?

1. [Signals · Can the model hear order?](../Signals/01-Spectrum.ipynb) Audit a spectral audio–text matcher with paired event reversals.
2. [Acoustics · Can one sample erase a second burst?](../Acoustics/01-Silence.ipynb) Trace an exact preprocessing collision through a frozen audio–text matcher and test a shared decision threshold.
3. [Video · What does reversing a video miss?](../Video/01-Reversal.ipynb) Separate two kinds of time order in frozen VideoMAE. Test whether a reversal can hide a strong interaction.

**Defense.** Construct a pair of different inputs that become identical to an observer. Find another pair where order is preserved internally and lost at the decoder. What evidence would force a revision?

[Read the companion](../Reading/Multimodal/Practicum.md) · [Sequence 01](../Sequence/01-Selective.ipynb) · [Sequence 02](../Sequence/02-Delta.ipynb) · [Sequence 04](../Sequence/04-Synchrony.ipynb) · [Signals 02](../Signals/02-Transfer.ipynb)

## Generative models and conditioning

What does a denoiser control?

1. [Generation · A denoiser knows the odds](../Generation/01-Score.ipynb) Derive an exact score, clean estimate and velocity. Test continuity numerically.
2. [Generation · When a perfect score changes who appears](../Generation/02-Guidance.ipynb) Integrate a guided flow. Separate a change in mode frequency from a change inside a mode.
3. [Spatial · Can a denoiser tell left from right?](../Spatial/01-Mention.ipynb) Score counterbalanced drawings at two noise levels with Stable Diffusion. Compare a sign decision against all four caption choices.

**Defense.** Distinguish caption compatibility at one noise level from a change to generated outcomes. Name an edit to early denoising with an observable later effect, a rival and a utility check.

[Read the companion](../Spatial/Pairing.md) · [Spatial 02](../Spatial/02-Context.ipynb) · [Pose 01](../Pose/01-Early.ipynb) · [Disparities 03](../Disparities/03-Ranking.ipynb) · [Votes 01](../Votes/01-Ballots.ipynb) · [Votes 02](../Votes/02-Tables.ipynb)

## Sparse features in real models

What can a sparse dictionary miss?

1. [Features · How much can fit on a line?](../Features/01-Superposition.ipynb) Price collisions, derive the sparse crossover and compare the optimum with what training finds.
2. [Features · Did the dictionary lose a rare cause?](../Features/02-Dictionary.ipynb) Fit a sparse autoencoder and track signed downstream error with and without the residual.
3. [VisualSAE · Can two sparse features carry the sign on a photograph?](../VisualSAE/01-Signs.ipynb) Differentiate a TopK autoencoder and replay it on frozen CLIP outputs. Swap a calibrated pair and test both directions without dropping the residual.

**Defense.** Can a two-feature pair and a single projection each recover the average shift? Separate a change in decision rate from a change in margin, and test the reuse of the feature selection on new images.

[Read the companion](../VisualSAE/Reading.md) · [Math 01](../Math/01-Bases.ipynb) · [Inference 03](../Inference/03-Rare.ipynb) · [Parameters 01](../Parameters/01-Masks.ipynb) · [VisualSAE 02](../VisualSAE/02-Axis.ipynb) · [Lexicon 02](../Lexicon/02-Graph.ipynb) · [Erasure 01](../Erasure/01-Centroids.ipynb) · [Refusal 05](../Refusal/05-Controls.ipynb) · [Placement 03](../Placement/03-Motion.ipynb)

## Causal circuits and credit

How much of a computation have I explained?

1. [Binding · Where does a glyph become evidence?](../Binding/02-Patching.ipynb) Patch image states inside a trained transformer and demand a matched control.
2. [Paths · Which caption goes with which light?](../Paths/01-Wiring.ipynb) Expose a binding error invisible to every single-edge check. Compare deletion with restoration and reconstruct five-slot routing from sixteen questions.
3. [Microscope · Rebuild the last real CLIP block](../Microscope/01-Block.ipynb) Implement the forward pass with the included weights. Reverse attention by hand. Reproduce 16 interventions and compare two repair sources.

**Defense.** Build a graph whose single-edge responses all look correct. Find an attainable input on which the graph fails. For a real CLIP site give two different credits, their units and the experiments each predicts.

[Read the companion](../Microscope/Donors.md) · [Vision 02](../Vision/02-Relay.ipynb) · [Vision 03](../Vision/03-Routing.ipynb) · [Math 02](../Math/02-Curvature.ipynb) · [Microscope 02](../Microscope/02-Sites.ipynb) · [Microscope 03](../Microscope/03-Extensions.ipynb) · [Coalitions 01](../Coalitions/01-Players.ipynb) · [Coalitions 02](../Coalitions/02-Search.ipynb) · [Lexicon 01](../Lexicon/01-Universal.ipynb)

## Testing an activation explanation

When should I believe an activation explanation?

1. [Vision · Does CLIP read the wrong word?](../Vision/01-Ink.ipynb) Eight real images. Reconstruct contrastive scores, audit a typography effect and find the denominator that changes the headline.
2. [Verbalizers · Does longer training buy a better explanation?](../Verbalizers/01-Scores.ipynb) Rebuild four metrics from released NLA records and solve a one-bit communication problem.
3. [Verbalizers · How certain is a decline in reported reasoning?](../Verbalizers/02-Resampling.ipynb) Reproduce paired uncertainty for a published training curve, bound missingness and quantify recipe reversals.

**Defense.** Specify the target of an explanation, a held-out test against an equally informed baseline, the largest error compatible with the report and the unit of resampling. Does this distinguish faithful description from reconstruction?

[Read the companion](../Research/Defense.md) · [Math 03](../Math/03-Information.ipynb) · [Features 03](../Features/03-Bridges.ipynb) · [Crossed 01](../Crossed/01-Observer.ipynb) · [Crossed 02](../Crossed/02-Thresholds.ipynb) · [Review 01](../Review/01-Referee.ipynb)

## Transfer across modalities

What is shared across modalities?

1. [Features · Can the wrong map win?](../Features/03-Bridges.ipynb) Compare cross-modal alignment with physical interventions on withheld combinations.
2. [Transfer · How much movement explains the score?](../Transfer/02-Projection.ipynb) Project a visual change onto a caption contrast and derive the nearest unit vector with the same score.
3. [Signals · Which recording cue travelled?](../Signals/02-Transfer.ipynb) Intervene on a shortcut and measure paired transfer to a changed environment.

**Defense.** Distinguish a shared linear direction from a shared causal variable. Hold out a whole concept pair. State exactly what your best predictor sees when the test example arrives.

[Read the companion](../Reading/Multimodal/Practicum.md) · [Math 01](../Math/01-Bases.ipynb) · [Math 03](../Math/03-Information.ipynb) · [Acoustics 01](../Acoustics/01-Silence.ipynb) · [Lexicon 02](../Lexicon/02-Graph.ipynb) · [Lexicon 03](../Lexicon/03-Transplant.ipynb) · [Placement 03](../Placement/03-Motion.ipynb) · [Mixtures 01](../Mixtures/01-Within.ipynb)

## Training dynamics and data attribution

When and why does a behavior form?

1. [Dynamics · When does a head start copying?](../Dynamics/01-Exchange.ipynb) Follow one address across 20 Pythia checkpoints. Test whether routing to a symbol already makes the model copy it.
2. [Influence · Which training photograph taught the model to trust the caption?](../Influence/01-Deletion.ipynb) Predict all 21 two-record deletions. Refit a visual reader and explain why two captions from one scene can defeat a sign guarantee.
3. [Binding · What binds a word to an object?](../Binding/01-Binding.ipynb) Train a small transformer on glyphs. Compare composition with item memorization under a controlled shift.

**Defense.** Make a forecast about a checkpoint transition. Name the observation needed to separate a learned readout from a changed representation. Compare a gradient prediction with deleting a whole scene.

[Read the companion](../Research/Protocol.md) · [Replication 01](../Replication/01-Blocks.ipynb) · [Matched 01](../Matched/01-Geometry.ipynb) · [Matched 02](../Matched/02-Oracle.ipynb) · [Policy 01](../Policy/01-Groups.ipynb)

## Architectures for interpretation

What changes if the system is built for interpretation?

1. [Features · How much can fit on a line?](../Features/01-Superposition.ipynb) Price collisions, derive the sparse crossover and compare the optimum with what training finds.
2. [Sequence · Do frozen experts behave the same?](../Sequence/03-Routing.ipynb) Separate routing and computation, including gate replay, cancellation and finite capacity.
3. [Paths · Which caption goes with which light?](../Paths/01-Wiring.ipynb) Expose a binding error invisible to every single-edge check. Compare deletion with restoration and reconstruct five-slot routing from sixteen questions.

**Defense.** Propose a bottleneck that would expose a latent decision. Give a bypass test, an example where a local description of each edge misses the computation, and a cost to measure on unchanged inputs.

[Read the companion](../Research/Methods.md) · [Sequence 01](../Sequence/01-Selective.ipynb) · [Sequence 02](../Sequence/02-Delta.ipynb) · [Parameters 01](../Parameters/01-Masks.ipynb) · [Features 02](../Features/02-Dictionary.ipynb) · [Matched 02](../Matched/02-Oracle.ipynb) · [Refusal 06](../Refusal/06-Scope.ipynb)

## Policy behavior and utility

What did policy training actually reward?

1. [Policy · Can a perfect reward teach the wrong update?](../Policy/01-Groups.ipynb) Enumerate a visual reader’s group-relative policy gradients. Find a sign reversal and separate the mean step from the mean result.
2. [Policy · Can a comparison winner lose probability?](../Policy/02-Choices.ipynb) Solve a three-action DPO fit. Audit who receives a correct answer, then disable one pathway with a matched KL budget.
3. [Refusal · Who is more likely to receive an answer?](../Refusal/03-Criterion.ipynb) Distinguish discrimination from a shifted threshold. Revisit a published persona comparison with repeated images.

**Defense.** Reconstruct the update for a small policy. Predict one change in which an aggregate reward rises while service gets worse on a named task. Specify a disjoint test of the underlying cause.

[Read the companion](../Refusal/Repeats.md) · [Fairness 01](../Fairness/01-Exposure.ipynb) · [Refusal 01](../Refusal/01-Judgment.ipynb) · [Robustness 03](../Robustness/03-Retraining.ipynb) · [Inference 02](../Inference/02-Selection.ipynb)

## Defend an independent replication

Can I defend an independent replication?

1. [Review · Would you sign the figure?](../Review/01-Referee.ipynb) Find the counterexamples before repairing an assistant’s chart-reader study. Test eight more faulty implementations and defend the result.
2. [Inference · What do new seeds buy?](../Inference/01-Crossed.ipynb) Derive and simulate coverage when the same images are reused across independent training runs.
3. [Replication · A thousand fits and only 32 replications](../Replication/01-Blocks.ipynb) Use the full 1,024-fit binding study. Recover paired counts, the locked test and sensitivity to the failure rule.

**Defense.** Give a forecast, unit of assignment, negative control, stopping condition and figure. A colleague should be able to reproduce your sign and its limitation without choosing any new thresholds.

[Read the companion](../Research/Residency.md) · [Precision 01](../Precision/01-Budget.ipynb) · [Inference 02](../Inference/02-Selection.ipynb) · [Inference 03](../Inference/03-Rare.ipynb) · [Inference 04](../Inference/04-Support.ipynb) · [Histories 01](../Histories/01-Switches.ipynb) · [Histories 02](../Histories/02-Certificates.ipynb) · [Matched 01](../Matched/01-Geometry.ipynb) · [Matched 02](../Matched/02-Oracle.ipynb) · [Mixtures 01](../Mixtures/01-Within.ipynb)
