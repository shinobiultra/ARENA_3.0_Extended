# Twenty-six math questions to keep in working memory

The 60-week track revisits each math idea three times. Pick the number on your review card. Answer its question with a sketch or two numbers. Open **one** check, close it and name the assumption you would change for a real experiment. Allow two to five minutes per visit. If you miss a step, follow the linked derivation or notebook in the extracted folder.

The review questions and weeks come from the [pinned course schedule](../Desk/snapshot.json). The calculations below are new examples and possible answers. They use toy data and explicit conventions. Different examples can earn full credit. For the complete derivations and tests, use [Math](README.md), [Zero](../Zero/README.md) and [Inference](../Inference/README.md).

<h2 id="m01">M01 · An easy sentence with a hard answer</h2>

**Tokens, likelihood and information.** An answer is one position in 100. Could its loss rise while total loss falls?

<details><summary>W01 · Recall · Show one calculation and name one control.</summary>

The surprise of the realized token is $-\log_2 p$. Giving the answer probability $1/8$ costs 3 bits. Giving it $1/2$ costs 1. Expected loss is smallest at the true conditional distribution. Compare the same targets, tokenizer and mask. Shortening a sequence can lower total loss without improving a single prediction.

</details>

<details><summary>W03 · Contrast · Contrast a fair bit with the third bit determined by the first two.</summary>

Let A and B be independent fair bits and let C be their exclusive OR. Each bit alone is fair. A and B cost one bit each. Given both, C costs zero for the optimal predictor. Given just B it still costs one. Knowing the boundaries, a predictor with both bits spends 2 bits per triple instead of 3.

</details>

<details><summary>W09 · Transfer · Check a surprising global loss against the loss at PICK alone.</summary>

Use PICK here for the scored choice position. In a toy sequence the other 99 positions cost .2 bits each and PICK costs 1. Mean loss is .208. A later model pays .1 elsewhere and 2 at PICK, averaging .119. The choice probability halved. Save the choice mask and compare matched answer positions before celebrating the global curve.

</details>

[Conditioning and log scores](README.md#3-why-can-a-more-accurate-caption-add-less-evidence) · [Calculate the information](03-Information.ipynb)

<h2 id="m02">M02 · A large logit with a tiny effect</h2>

**Softmax, KL and attention competition.** Does a 100-point rise in the best logit make the model more confident?

<details><summary>W02 · Recall · Show one calculation and name one control.</summary>

For scores $z$, the odds of class 1 against 2 are $\exp(z_1-z_2)$. Adding a common offset leaves every pair of odds and the whole softmax unchanged. KL divergence from the original distribution is zero. In finite precision, subtract the row maximum before exponentiating.

</details>

<details><summary>W04 · Contrast · Shift all logits by 100, then only the strongest by 1.</summary>

Start with $(1,0)$. The first probability is .7311. A shift to $(101,100)$ keeps it there. Adding one only to the winner gives $(102,100)$ and .8808. The log odds rose exactly one nat. Inspect a competitor along with the winner.

</details>

<details><summary>W10 · Transfer · Predict why a large logit shift can barely move a probability.</summary>

At a binary gap of 10 the winning probability is already about .999955. Even adding ten more to the gap changes it by less than .000046. Near a tie one additional logit changes probability by .2311. Plot both the margin and probability to separate saturation from a small internal effect.

</details>

[Scaling and ranking](../Research/Methods.md#2-w06-can-the-score-improve-without-learning-a-new-alignment) · [Reverse a softmax row](../Zero/05-Attention.ipynb)

<h2 id="m03">M03 · Following one attention write</h2>

**An attention head as two linear maps and a competition.** What does a large attention weight buy if two source messages agree?

<details><summary>W03 · Recall · Show one calculation and name one control.</summary>

A destination query competes over source keys. Turn scaled dot products into weights summing to one on a nonempty row. Its head adds $\sum_j a_j W_O v_j$ to the residual. Keep the weights fixed and swap two values to test which message matters. Keep values fixed and change the weights to test routing.

</details>

<details><summary>W05 · Contrast · Keep attention scores fixed, set all values equal.</summary>

If every value equals $v$, the write equals $W_O v$ for any valid row. Moving all attention to a different source does nothing. Replacing $v$ everywhere by zero can still have a large effect. An attention knockout that loses row mass is a different manipulation.

</details>

<details><summary>W11 · Transfer · Explain a large attention weight with a small causal effect.</summary>

Suppose the two projected values score 4 and 3.99 on a linear reader. Shifting .99 mass off the first source changes its score by only −.0099. Record the value difference in the reader direction, then repeat through the intact nonlinear tail and check the sign.

</details>

[Build the head equation](../Reading/Walkthroughs/01-Framework.md#build-the-equation-on-a-blank-page) · [Recover the full backward](../Zero/05-Attention.ipynb)

<h2 id="m04">M04 · When one step crosses a boundary</h2>

**Reverse mode and residual composition.** Can a zero local derivative hide a useful donor?

<details><summary>W04 · Recall · Show one calculation and name one control.</summary>

For a residual block $y=x+F(x)$ the directional derivative is $v+J_Fv$. A scalar reader with gradient $g$ predicts a change $g^\top(v+J_Fv)$ to first order. Set the branch to zero and recover the identity path as a control.

</details>

<details><summary>W06 · Contrast · Compare shrinking finite differences to one gradient, then cross a ReLU kink.</summary>

For $f(x)=\max(0,x)$ at $x=-.1$, the forward quotient $[f(x+h)-f(x)]/h$ at $h=.4,.2,.05$ is .75, .5, 0. The first two cross the kink. The last agrees with the derivative at the starting point. At the kink itself the two one-sided derivatives differ.

</details>

<details><summary>W12 · Transfer · Separate a local sensitivity claim from a finite donor patch.</summary>

A donor move from −.1 to +.1 has predicted gain zero and observed gain .1. To validate a ranking from gradients, reserve a sample of low-ranked sites for exact swaps. Record start, endpoint and intermediate scores. Testing winners alone cannot detect missed sites.

</details>

[Follow a finite change](Oral.md#3-a-gradient-is-a-prediction-about-a-question) · [Study a patching bound](../Research/Methods.md#6-w27-how-much-faith-should-you-put-in-attribution-patching)

<h2 id="m05">M05 · What survives RMS normalization?</h2>

**Normalization is part of the readout.** Double a hidden state, then add a perpendicular vector instead. Which edit changes the output?

<details><summary>W06 · Recall · Show one calculation and name one control.</summary>

Ignore the learned gain. Put $s^2=x^\top x/d+\epsilon$. Differentiating $x/s$ along a perpendicular vector $v$ gives $v/s$. Along $x$ it gives $\epsilon x/s^3$. For nonzero $x$ and negligible epsilon, changing length barely changes the normalized direction.

</details>

<details><summary>W08 · Contrast · Contrast doubling a vector with adding an orthogonal vector of equal norm.</summary>

Use $(1,0)$ and zero epsilon. Both $(1,0)$ and $(2,0)$ normalize to $(\sqrt2,0)$. Adding the equal-length orthogonal vector $(0,1)$ instead gives $(1,1)$ after normalization. The norm is still $\sqrt2$, but the second coordinate now reaches a reader.

</details>

<details><summary>W14 · Transfer · Diagnose a steering effect lost at the final norm.</summary>

Separate your proposed change into parallel and perpendicular components. Patch each just before the norm, cache the actual normalized output and inspect the downstream margin. A radial effect can disappear here. A residual path around the norm can still carry it, so record the exact cut.

</details>

[A normalization derivative](../Research/Methods.md#1-w03-does-normalization-erase-a-direction) · [Implement RMSNorm](../Zero/04-NormGate.ipynb)

<h2 id="m06">M06 · A thin direction that matters</h2>

**Least squares under a label budget.** When can retaining over 99% of the variance lose every bit about the label?

<details><summary>W13 · Recall · Show one calculation and name one control.</summary>

Give equal weight to all four sign combinations $(10a,.1b)$, where $a,b$ independently take values ±1. The covariance is diagonal with entries 100 and .01. The first principal component retains $100/100.01$ of the variance. If the label is $b$, that component gives chance accuracy. A reader of the second coordinate is perfect.

</details>

<details><summary>W15 · Contrast · Swap the predictive coordinate in a long thin point cloud.</summary>

Keep the cloud unchanged and switch the label to $a$. The same first component is now perfect. With all four points and zero intercept the full least-squares coefficients for the two labelings are $(0,10)$ and $(.1,0)$. Variance gives no ranking of task relevance.

</details>

<details><summary>W21 · Transfer · Choose between PCA and ridge without touching test labels.</summary>

Fit all centering and scaling on training folds. Compare PCA followed by a reader against full-coordinate ridge using the same labeled examples. Choose dimension, scaling and penalty on development families. Once frozen, evaluate both on the same untouched families. A standardized cloud may have tied principal directions.

</details>

[A basis and its reader](README.md#1-what-is-the-coefficient) · [Solve a projection](01-Bases.ipynb) · [Test a new observer](../Crossed/README.md)

<h2 id="m07">M07 · Stable similarities, unstable coordinates</h2>

**Basis, equivalence and representation similarity.** If a rotation leaves every example-pair similarity unchanged, can neuron 1 lose its label?

<details><summary>W11 · Recall · Show one calculation and name one control.</summary>

Use column states $x$ and score $w^\top x$. For an orthogonal matrix $Q$, replacing both by $Qx,Qw$ preserves the score since $Q^\top Q=I$. Test this by changing only the state first, then transporting the reader too.

</details>

<details><summary>W13 · Contrast · Contrast a free linear reader with a coordinate mask.</summary>

Take balanced states $(a,b)$ with independent random signs and target $a$. Rotate to $(-b,a)$. The best unrestricted linear reader still recovers $a$ exactly. A mask keeping only coordinate 1 drops from perfect to chance. Deleting coordinate 1 now leaves all target information.

</details>

<details><summary>W19 · Transfer · Explain how CKA can stay high while a neuron label fails.</summary>

Stack centered examples as rows of $X$. Rotation gives the same Gram matrix $XQ^\top QX^\top=XX^\top$. Linear centered kernel alignment is one when that matrix is nonzero. A coordinate description can still fail as above. Compare a transported reader and an unchanged single-coordinate claim on new inputs.

</details>

[Rotate a bridge](../Research/Methods.md#3-w11-when-do-rotations-preserve-a-conclusion) · [Compare physical and latent changes](../Features/03-Bridges.ipynb)

<h2 id="m08">M08 · Cancellation under co-occurrence</h2>

**Why the angle changes.** Do marginal feature frequencies tell you how often opposite directions destroy information?

<details><summary>W12 · Recall · Show one calculation and name one control.</summary>

Encode two binary lights as $z=a-b$ and reconstruct with $(\max(z,0),\max(-z,0))$. Both lamps off and both on give zero. This decoder is exact on every state except both on. Its summed squared error there is 2. Compare with two independent coordinates that represent all four states.

</details>

<details><summary>W14 · Contrast · Preserve sparsity while increasing co-occurrence.</summary>

Hold both marginal on-rates at .2. With independent lights the joint rate is .04. If they always coincide it becomes .2. Expected summed squared error rises from .08 to .4 under the fixed decoder. For a joint rate $q$, the probabilities of exactly one on are .2 minus $q$ each, and the empty probability is $.6+q$.

</details>

<details><summary>W20 · Transfer · Predict which image pairs should incur the highest reconstruction cost.</summary>

Expect paired objects using opposite rays to hurt most when both are visible. Cross joint presence independently of crop and lighting. Retain the singletons as controls. If the decoder is retrained at every rate it may choose a new output at zero, so separate a fixed-decoder forecast from a learned response.

</details>

[Study superposition](../Features/README.md) · [Price the collisions](../Features/01-Superposition.ipynb)

<h2 id="m09">M09 · The off-diagonal write</h2>

**From Jacobians to a readable vocabulary.** Does a decoder with no access to the future have to act independently on each token?

<details><summary>W26 · Recall · Show one calculation and name one control.</summary>

Let two positions have states $x_1,x_2$. Set the readouts to $y_1=x_1$ and $y_2=x_2+3x_1$. With output rows and input columns the Jacobian is $\begin{bmatrix}1&0\\3&1\end{bmatrix}$. The first output cannot depend on the second input. The first state can influence a later output.

</details>

<details><summary>W28 · Contrast · Include one future write, then keep the diagonal only.</summary>

A unit edit at position 1 changes both scores by $(1,3)$. Keeping only diagonal derivatives predicts $(1,0)$. Check all four entries by perturbing one input at a time. If the upper-right entry moves in a causal decoder, inspect masking, alignment and the definition of the output position.

</details>

<details><summary>W34 · Transfer · Name a case where average sensitivity predicts the wrong intervention.</summary>

Suppose the first token writes to the second with slope +3 in three contexts and −1 in one. The mean is +2. It predicts the wrong sign on the fourth context even in an exact linear model within each context. Condition on the visible cue and test held contexts before treating an average map as local.

</details>

[Derivatives and finite changes](02-Curvature.ipynb) · [Check a causal mask](../Zero/05-Attention.ipynb)

<h2 id="m10">M10 · The decoder scale loophole</h2>

**Sparse coding, dead units and scoring the residual.** Can an L1 penalty fall with exactly the same activity pattern and reconstructed activation?

<details><summary>W16 · Recall · Show one calculation and name one control.</summary>

A decoder column $d$ and nonnegative code $z$ contribute $dz$. For any positive $c$, the product $(cd)(z/c)$ gives the same vector. Count active examples as well as mean amplitude. A tiny positive coefficient can still carry a large write.

</details>

<details><summary>W18 · Contrast · Scale the decoder up while shrinking codes under an L1 penalty.</summary>

With column $(2,0)$ and code 3 the write is $(6,0)$. Multiply the column by 10 and divide the code by 10. The write and nonzero count stay fixed while the code penalty falls from $3\lambda$ to $.3\lambda$. This argument assumes the encoder can realize that rescaling and no other constraint forbids it.

</details>

<details><summary>W24 · Transfer · Choose a scale constraint and a downstream fidelity test.</summary>

Constrain decoder columns to unit length or price each code by its absolute size times column norm. On paired held states compare the intact margin, reconstruction alone and subtraction of the chosen write from the intact state. The latter preserves reconstruction error. Include low-frequency cases and a size-matched control.

</details>

[Which reconstruction error matters?](../Research/Methods.md#4-w16-which-sae-error-matters) · [Track a rare cause](../Features/02-Dictionary.ipynb)

<h2 id="m11">M11 · When a straight edit leaves a circle</h2>

**Geometry beyond straight lines.** A clock reads 359°. What goes wrong if the target is 1° and you subtract the numbers directly?

<details><summary>W15 · Recall · Show one calculation and name one control.</summary>

Represent phase as $(\cos t,\sin t)$. Its unit tangent is $(-\sin t,\cos t)$. The nearest signed move from 359° to 1° is +2°, not a full lap. Check the same shift from 179° to 181° to expose artifacts at the chosen origin.

</details>

<details><summary>W17 · Contrast · Match step lengths for a tangent move and an arc.</summary>

Start at $(1,0)$ and travel .5 units along the tangent. The endpoint $(1,.5)$ has radius $\sqrt{1.25}$ and angle $\arctan(.5)\approx .464$ radians. Traveling .5 units along the circle gives $(\cos .5,\sin .5)$ with radius 1 and angle .5. Path lengths agree. Normalizing the tangent endpoint corrects its radius but leaves the angle short.

</details>

<details><summary>W23 · Transfer · Predict drift when moving hue, time or orientation.</summary>

With repeated tangent steps of .5 taken from the renormalized state in the new tangent direction, the lag after ten steps is $10(.5-\arctan(.5))\approx.364$ radians. Test hue with exact rendered rotations at fixed saturation and brightness. An orientation without an arrow repeats after half a turn, so choose the period before measuring drift.

</details>

[First-order predictions](Oral.md#4-a-local-curvature-trap) · [Implement planar rotation](../Zero/06-Rotary.ipynb)

<h2 id="m12">M12 · Smooth learning with a sudden jump</h2>

**Optimization and when a circuit appears.** Could accuracy jump from zero to one while the same parameter follows one update rule?

<details><summary>W09 · Recall · Show one calculation and name one control.</summary>

For $L(x)=\lambda x^2/2$ with $\lambda>0$, gradient descent gives $x_{t+1}=(1-\eta\lambda)x_t$. The magnitude shrinks for $0<\eta<2/\lambda$. The steepest direction of a positive definite quadratic sets the tightest bound. This uses a fixed step with no momentum.

</details>

<details><summary>W11 · Contrast · Vary the learning rate along the steep axis of a bowl.</summary>

In a bowl with curvatures 1 and 10, step .15 gives multipliers .85 and −.5. Both coordinates shrink and the steep one alternates sign. At .2 it has multiplier −1 and stops shrinking. At .25 that multiplier becomes −1.5. Inspect the two coordinates separately.

</details>

<details><summary>W17 · Transfer · Distinguish a late accuracy jump from a sudden new circuit.</summary>

Let $x_0=1$, $x_t=.9^t$ and call a prediction correct when $x_t<.5$. The indicator flips at step 7, although the update never changed. Across real checkpoints, track a continuous margin and an intervention with the same definition on both sides. A threshold crossing alone cannot date a circuit.

</details>

[Training-loop checks](../Zero/BASICS.md) · [A real checkpoint comparison](../Dynamics/Evidence.md)

<h2 id="m13">M13 · A caption that predicts without causing</h2>

**Intervention, mediation and what a patch identifies.** If a caption predicts the answer 90% of the time, what happens when you force the caption?

<details><summary>W05 · Recall · Show one calculation and name one control.</summary>

Let a fair visual bit $V$ cause both caption $C$ and answer $Y$. Set $Y=V$ and copy $V$ into $C$ with probability .9, flipping it otherwise. The graph has arrows from $V$ to $C$ and $Y$, with no direct caption path. Check that the four combinations of $V,C$ all occur.

</details>

<details><summary>W07 · Contrast · Observe a fixed caption, then set the caption experimentally.</summary>

The joint probability of $Y=1,C=1$ is .45 and the positive caption rate is .5. Observing $C=1$ gives .9 positive answers. Forcing $C=1$ leaves $V$ fair and the positive answer rate .5. If the caption always copied the image, the archive alone would lack the mismatches needed to check this.

</details>

<details><summary>W13 · Transfer · Choose an intervention to separate visual evidence and prompt agreement.</summary>

Construct a balanced visual bit by caption bit grid. Compare changing only the caption on a fixed scene and changing only the scene with caption fixed. An agreement policy that defers on conflicts may change service without changing conditional accuracy. Count those deferrals. A hidden patch asks an additional question about the proposed mediating state.

</details>

[Test missing support](../Inference/04-Support.ipynb) · [Trace a disparity](../Fairness/03-Mediation.ipynb)

<h2 id="m14">M14 · Why removing a head differs from crediting it</h2>

**Path attribution, necessity and cancellation.** Does removing a decisive head justify assigning it the full gain?

<details><summary>W22 · Recall · Show one calculation and name one control.</summary>

Take two binary writes with score $ab$. At $(0,0)$ either write alone leaves the score at zero. Together they add one. Compute all four cells and the interaction $1-0-0+0=1$. Repeat with $a+b$ to see that two large contributions can also have zero interaction.

</details>

<details><summary>W24 · Contrast · Compare adding versus removing one input to a product.</summary>

Turn on $a$ first and it gains zero. Turn it on after $b$ and it gains one. Removing $a$ from the full state changes the score by −1. Its loss on deletion is one. Averaging the two insertion orders gives a Shapley contribution of .5 per player.

</details>

<details><summary>W30 · Transfer · Explain a Shapley and single-head ablation disagreement.</summary>

Both single removals can cost one, double-counting the joint gain. Check whether each head supplies a different prerequisite or whether a nonlinear score couples two additive writes. Repeat the four cells on the pre-threshold margin and with a matched donor. A change of measurement can remove the interaction.

</details>

[Interactions and saturation](../Research/Methods.md#5-w23-does-a-pathway-exist-or-does-the-score-saturate) · [Average over orders](../Coalitions/01-Players.ipynb)

<h2 id="m15">M15 · Deleting a record or deleting a source</h2>

**Training data and attribution.** Would doubling the effect of deleting one copy tell you what removing its source does?

<details><summary>W35 · Recall · Show one calculation and name one control.</summary>

Fit a constant $w$ to $m$ copies of label 1 by minimizing $m(w-1)^2/2+w^2/2$. Differentiation gives $w=m/(m+1)$. The fixed penalty shrinks low-count estimates more. Check the normalization of the penalty before comparing removal experiments.

</details>

<details><summary>W37 · Contrast · Duplicate a source, then remove a copy or all copies.</summary>

With two copies the prediction is $2/3$. Removing one gives $1/2$, a change of $-1/6$. Removing both gives zero, a change of $-2/3$. Twice the singleton change misses by a factor of two. Even a single deletion has a smaller local forecast, since the derivative with respect to the amount removed at zero is $-1/9$.

</details>

<details><summary>W43 · Transfer · Decide when a ranking needs an exact retrain check.</summary>

If a ranking determines which source to remove, group its images and captions before scoring. Refit the top candidate and size-matched ordinary and low-ranked sources with paired seeds. Track both signs and the target decision. Exact refits are especially valuable near a threshold or for a group with substantial leverage.

</details>

[Exact deletion argument](../Influence/README.md) · [Derivative of a fitted optimum](../Research/Methods.md#8-w36-which-training-record-caused-a-failure)

<h2 id="m16">M16 · A dormant variable gets a new route</h2>

**Causal abstraction, alignment and edits.** Could a successful projected interchange be entirely due to blending an unused coordinate into a used one?

<details><summary>W23 · Recall · Show one calculation and name one control.</summary>

The score reads only the first entry of $x=(x_1,x_2)$. Replace a component along unit vector $u$ by $x'=x+uu^\top(d-x)$, where $d$ is the donor. A donor differing only in its second component provides a negative control for the claim that the original model used this component.

</details>

<details><summary>W25 · Contrast · Contrast a pure dormant-axis edit with a rotated edit.</summary>

Take $x=(0,0)$, $d=(0,2)$. A swap on the second axis gives $(0,2)$ with score zero. Using $u=(1,1)/\sqrt2$ gives $(1,1)$ with score one. The mixed edit reaches a score coordinate that the original donor difference left unchanged.

</details>

<details><summary>W31 · Transfer · Define the higher-level prediction before choosing a donor.</summary>

Write the higher-level prediction before choosing the map. A shape swap should change the answer to a shape question and leave a color answer fixed. Use donors with the same color and new shapes, then cross the colors on unseen pairs. Compare with physical rerenders. Include unchanged donors and inputs with no matching physical edited state.

</details>

[Check both bridges](../Features/03-Bridges.ipynb) · [Separating judgment from action](../Refusal/01-Judgment.ipynb)

<h2 id="m17">M17 · The test changed while the model stood still</h2>

**Generalization and leakage.** If every topic keeps its accuracy, what has to move for the pooled score to change?

<details><summary>W19 · Recall · Show one calculation and name one control.</summary>

The pooled accuracy is $\sum_g p_g a_g$ with group shares $p_g$ and within-group accuracies $a_g$. Recompute both systems with the same target shares before interpreting a gap as a within-group difference. A group absent from one panel needs a separate assumption or a bound.

</details>

<details><summary>W21 · Contrast · Reverse the topic mix at fixed within-topic accuracy.</summary>

At .9 and .5 accuracy, a mix of 80% easy topics and 20% hard gives .82. Reversing the shares gives .58. With fixed equal weights both score .70. The observed 24-point fall requires no change in either conditional rate.

</details>

<details><summary>W27 · Transfer · Redesign a split that leaks translated versions of a claim.</summary>

Give every translation, paraphrase, crop and caption of a source claim a common family ID. Split entire families before fitting preprocessing, selecting a layer or tuning a judge. A new-language test and a new-claim test ask different questions. Cross them explicitly and report which cells have support.

</details>

[A worked weighting test](../Inference/Clinic.md) · [Report the target population](../Research/Protocol.md)

<h2 id="m18">M18 · Who gets a vote in sequence training?</h2>

**Sequence training and credit.** If prompt positions have zero direct loss, can their representations still learn?

<details><summary>W10 · Recall · Show one calculation and name one control.</summary>

A scored completion can attend to an unscored prompt state $h$. Its loss sends back the score gradient through that attention path. Masking the prompt’s own targets removes one term. Detaching the cached state removes a different path. Compare the gradient at the prompt with and without that detach.

</details>

<details><summary>W12 · Contrast · Change output length under token and example averaging.</summary>

One answer has one token of loss 2. A second answer has three tokens of loss 0. Token averaging gives .5, equal averaging of the two per-answer means gives 1. Extend the second answer to seven zero-loss tokens. The token mean becomes .25 and the per-answer mean stays 1.

</details>

<details><summary>W18 · Transfer · Separate what SFT taught about a report from what it taught about an answer.</summary>

Score the answer separately from the explanation before and after supervised fine-tuning. Hold the evidence fixed while changing report style, then change the evidence under one style. Compare generated answers, fixed-prefix margins and explanation accuracy. More convincing prose alone does not establish a new decision rule.

</details>

[Pull gradients backward](../Zero/MODERN.md#a-two-minute-derivation-habit) · [Implement masked token loss](../Zero/02-Backward.ipynb)

<h2 id="m19">M19 · A comparison knows a difference</h2>

**Preference objectives and reward models.** If a judge always compares two styles of the same answer, can it identify correctness?

<details><summary>W32 · Recall · Show one calculation and name one control.</summary>

The Bradley–Terry model assigns probability $\sigma(r_A-r_B)$ to choosing A. Only reward differences on connected comparisons are identified by these probabilities. A missing comparison to a disconnected set leaves its offset free. Distinguish that structural ambiguity from sampling noise.

</details>

<details><summary>W34 · Contrast · Add a prompt constant, then swap winner and loser.</summary>

For scores 2 and 0, A has probability .8808. Add 10 to both scores and it still has .8808. Swapping which response is treated as chosen gives likelihood .1192 under the unchanged scores. The sum is one for this binary comparison without a tie option.

</details>

<details><summary>W40 · Transfer · Spot a preference dataset where only the style signal is identifiable.</summary>

Let reward equal $a$ times correctness plus $b$ times formality. Compare formal and informal versions with identical factual quality. If the formal version wins 75% of these comparisons, the fitted style gap is $\log 3$. Every value of $a$ fits equally well. Add comparisons with fixed style and changed factual quality.

</details>

[Differentiate the preference loss](../Research/Methods.md#7-w33-why-can-preference-optimization-teach-refusal) · [Solve a three-action fit](../Policy/02-Choices.ipynb)

<h2 id="m20">M20 · What survives group centering?</h2>

**Score functions, PPO and GRPO.** Can a large penalty change the score on every completion and contribute exactly zero relative gradient?

<details><summary>W33 · Recall · Show one calculation and name one control.</summary>

For one prompt, subtract the mean reward over its sampled actions. Four identical rewards give four zeros. Define the zero-variance case explicitly if you standardize. This removes the relative reward term for that group. Other prompts, an explicit KL penalty or optimizer momentum may still change the policy.

</details>

<details><summary>W35 · Contrast · Use a mixed group, then add a constant to all actions.</summary>

For scores $(0,0,0,1)$ the centered values are $(-.25,-.25,-.25,.75)$. Dividing by the population standard deviation $\sqrt3/4$ gives $(-1/\sqrt3,-1/\sqrt3,-1/\sqrt3,\sqrt3)$. Adding seven to every raw score changes neither vector. Pair them with the same sampled actions when checking gradients.

</details>

<details><summary>W41 · Transfer · Predict when an internal penalty would disappear under centering.</summary>

A detached penalty computed from a shared prompt state and subtracted equally from all group rewards cancels. A penalty evaluated after different answers can vary within a group. A separately differentiated auxiliary loss can also act. Locate the subtraction, detach and reduction in the actual objective before predicting disappearance.

</details>

[Compare GRPO with DPO](../Policy/README.md) · [Enumerate group gradients](../Policy/01-Groups.ipynb)

<h2 id="m21">M21 · A code can be perfectly wrong in English</h2>

**Reconstruction, information and semantics.** What would stop an explanation model from calling every circle a square?

<details><summary>W31 · Recall · Show one calculation and name one control.</summary>

Assign two equally common objects distinct codes. A decoder that knows either one-to-one assignment reconstructs perfectly. Each code still carries one bit about the object. Agreement with an independently fixed name can be perfect or zero.

</details>

<details><summary>W33 · Contrast · Rotate the lexical codebook and compensate in the decoder.</summary>

Let $z$ be a one-hot name and $D$ decode it. Use a permutation matrix $P$ that swaps circle and square. Sending $Pz$ through $DP^\top$ returns $Dz$ exactly. A general orthogonal rotation has the same algebra on continuous codes. It may leave the set of allowable discrete words.

</details>

<details><summary>W39 · Transfer · Choose a semantic test independent of the training reward.</summary>

Freeze an independent object and attribute rubric. Hide the reconstruction score, evaluate held combinations and compare with a text-only prior under the same answer budget. Record coverage and false attributes. A decoder co-trained with the speaker cannot be the only judge of ordinary word meaning.

</details>

[Challenge a reconstruction](Oral.md#1-identical-reconstructions) · [Measure a verbalizer](../Verbalizers/README.md)

<h2 id="m22">M22 · A stable loop can amplify a pulse</h2>

**Loops, stability and filtering.** Both eigenvalues are .5. Can one step make a perturbation more than twice as large?

<details><summary>W41 · Recall · Show one calculation and name one control.</summary>

For a fixed matrix $A$, a pulse $v$ becomes $A^t v$ after $t$ steps. Spectral radius below one ensures eventual decay in finite dimensions. One-step amplification in Euclidean norm depends on singular values. Test a direction directly before inferring monotone decay.

</details>

<details><summary>W43 · Contrast · Compare a diagonal map with one having an off-diagonal coupling.</summary>

Compare $.5I$ with $A=\begin{bmatrix}.5&2\\0&.5\end{bmatrix}$. On $v=(0,1)$ the first gives norm .5. The second gives $(2,.5)$ of norm $\sqrt{4.25}$. For $t\ge1$ the first coordinate is $2t(.5)^{t-1}$, eventually zero in the limit. The off-diagonal term accumulates before decay wins.

</details>

<details><summary>W49 · Transfer · Decide if another pass added information or merely altered the readout.</summary>

A deterministic extra pass with no external input cannot increase mutual information with the target relative to the complete starting state. It can expose an answer to a restricted reader. Check whether each step can reread the image or a cached context. Block fresh input, compare equal-capacity readers and test a state replacement across matched sequences.

</details>

[Follow a recurrent influence](../Sequence/SEMINAR.md#1-what-information-actually-survives) · [Check ordered state updates](../Sequence/01-Selective.ipynb)

<h2 id="m23">M23 · Which way are you retrieving?</h2>

**Vision, predictive objectives and diffusion.** If a caption is the best one for an image, must the image be the best one for that caption?

<details><summary>W46 · Recall · Show one calculation and name one control.</summary>

Rows are pictures, columns are captions. In $S=\begin{bmatrix}4&3\\5&6\end{bmatrix}$ both row winners sit on the diagonal. Column 1 prefers image 2 to image 1. With diagonal targets the two top-one rates are 100% and 50%. Scale all scores by a positive constant to check that rankings stay fixed.

</details>

<details><summary>W48 · Contrast · Read a two-by-two similarity matrix before and after a caption swap.</summary>

Exchange the caption content under the two column labels while keeping the evaluation targets diagonal. Now $S'=\begin{bmatrix}3&4\\6&5\end{bmatrix}$. Both row winners are off-diagonal, while column 2 remains correct. Moving the answer keys together with the captions would simply relabel the first experiment.

</details>

<details><summary>W54 · Transfer · Predict what a global CLIP match leaves unknown about a local patch.</summary>

A strong global match can use the scene background. Change one named object with context preserved, apply an equal-area change elsewhere and compare both retrieval directions. A global match also leaves a separate generator's local denoising error unspecified. Score that process on its own inputs and noise levels.

</details>

[Change the contrastive scale](../Research/Methods.md#2-w06-can-the-score-improve-without-learning-a-new-alignment) · [Backpropagate through both towers](../Zero/07-Contrastive.ipynb) · [A local patch test](../Vision/README.md)

<h2 id="m24">M24 · The missing pairs in an accuracy difference</h2>

**Power and paired uncertainty.** Two methods score 70% and 60% on the same scenes. How precise is the ten-point gap?

<details><summary>W17 · Recall · Show one calculation and name one control.</summary>

Let $D$ be +1 for only A correct, −1 for only B correct and zero for agreement. Its mean is the accuracy gap. Since $D^2$ is the discordance indicator, the variance is $p_{\rm disagree}-(p_A-p_B)^2$. Recover the joint table before trying to measure precision.

</details>

<details><summary>W19 · Contrast · Keep the accuracy gap fixed and change error overlap.</summary>

Use 100 independent paired scenes. In the order both, A only, B only, neither, compare $(60,10,0,30)$ with $(30,40,30,0)$. Both give the stated rates. Plug-in standard errors for the mean are $\sqrt{(.10-.01)/100}=.030$ and $\sqrt{(.70-.01)/100}\approx.083$. These use empirical proportions, without a small-sample correction.

</details>

<details><summary>W25 · Transfer · Plan around independent scenes and separate training runs.</summary>

Keep the two methods together. Under independent scene, training-run and cell effects of variances $a,b,c$, respectively, a fully crossed mean over $m$ scenes and $n$ matched runs has variance $a/m+b/n+c/(mn)$. More scenes cannot remove $b/n$. Use a pilot to identify the expensive uncertainty before buying repeats.

</details>

[Compare paired outcomes](../Inference/03-Rare.ipynb) · [Cross scenes with training seeds](../Inference/01-Crossed.ipynb)

<h2 id="m25">M25 · How many alerts reach a person?</h2>

**Monitoring under a rare base rate.** Keep sensitivity and false-positive rate fixed. Does a tenfold fall in prevalence reduce the review load tenfold?

<details><summary>W08 · Recall · Show one calculation and name one control.</summary>

At prevalence $p$, sensitivity $s$ and false-positive rate $f$, the alert probability is $sp+f(1-p)$. Precision among alerts is $sp/[sp+f(1-p)]$ for positive denominator. Check both rates on the intended population before using this transport calculation.

</details>

<details><summary>W10 · Contrast · Hold sensitivity and false-positive rate fixed, then divide prevalence by ten.</summary>

With 10,000 requests, $s=.8$ and $f=.02$, prevalence .10 gives 800 true alerts and 180 false ones. Precision is $800/980\approx81.6\%$. At prevalence .01 there are 80 true and 198 false alerts. Precision is $80/278\approx28.8\%$.

</details>

<details><summary>W16 · Transfer · Translate precision into review workload at the deployment base rate.</summary>

At the lower prevalence, three minutes per alert requires 834 minutes, or 13.9 hours. Reviewing all would still miss 20 of the 100 true cases at detection. If staff can review only 100 alerts, specify the selection rule. A priority ordering can change reviewed precision and who receives service.

</details>

[Audit the base rate](Oral.md#6-the-copied-witness-under-distribution-shift) · [Test a detector transfer](../Disparities/02-Transport.ipynb)

<h2 id="m26">M26 · Which future do the error bars describe?</h2>

**Designs that survive contact with a reviewer.** Two fixed systems answer thousands of questions. Do you have thousands of independent draws of model behavior across architectures?

<details><summary>W40 · Recall · Show one calculation and name one control.</summary>

Draw model family, training run, scene family, question and decoding draw before labeling independence. If ten families each supply 100 identical repeats, uncertainty about a new family comes from ten distinct families. Compare a family-level analysis against the result from pretending there are 1,000 independent scenes.

</details>

<details><summary>W42 · Contrast · Change the target from unseen prompts to unseen models.</summary>

For fixed checkpoints and new randomly sampled prompts, resample independent prompt families with all their paired system outcomes. For new model families, you also need a sampling design over families. More templates on two fixed systems cannot identify variation across the missing architectures. A second checkpoint can still challenge a universal claim.

</details>

<details><summary>W48 · Transfer · Say what one new dataset, seed or model family would actually establish.</summary>

A new dataset tests the specified distribution change if you freeze the pipeline. A new random seed tests run variation under the same recipe. A new family tests transfer to that family. Preserve a crossed subset so that a model change and a data change are not perfectly confounded. Report the narrowest population the design reaches.

</details>

[Design the independent units](../Research/Protocol.md) · [Derive the variance](../Research/Methods.md#10-w49-how-many-independent-examples-are-there)
