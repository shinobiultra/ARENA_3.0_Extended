# Experiment handbook

Pick a question and write down a prediction and one way it could fail. Then open **Forecast and intuition** and compare the reasoning with yours. Use the control to decide what you could still claim if your prediction failed.

Each research anchor points to a source that motivated the question. The experiments, forecasts and pass criteria are Studio proposals. The Python sketches are pseudocode. You will need to implement the task-specific helpers.

See [the syllabus](README.md) for pacing or use **Syllabus** in the [desk](../../STUDY.html). Each **Pinned lesson** preserves the original reference. For **Current lesson** links, [start the local reader](README.md#current-course).

- [Stage 1 · Start](#stage-1)
- [Stage 2 · Fundamentals](#stage-2)
- [Stage 3 · Transformers](#stage-3)
- [Stage 4 · Is it real?](#stage-4)
- [Stage 5 · Modern architectures](#stage-5)
- [Stage 6 · Features](#stage-6)
- [Stage 7 · Circuits](#stage-7)
- [Stage 8 · Reading activations](#stage-8)
- [Stage 9 · Geometry](#stage-9)
- [Stage 10 · Research Practice I](#stage-10)
- [Stage 11 · RL](#stage-11)
- [Stage 12 · Evals](#stage-12)
- [Stage 13 · Alignment](#stage-13)
- [Stage 14 · Multimodal](#stage-14)
- [Stage 15 · World models and convergence](#stage-15)
- [Stage 16 · Attribution](#stage-16)
- [Stage 17 · Dynamics and intrinsic](#stage-17)
- [Stage 18 · Finale](#stage-18)

<a id="stage-1"></a>

## Stage 1 · Start

<a id="0-0-first"></a>

### 0.0 · Prerequisites

[Original lesson](https://learn.arena.education/chapter0_fundamentals/00_prereqs/) · core · [Research anchor](https://docs.pytorch.org/docs/2.16/notes/broadcasting.html)

**How can a classifier appear excellent when each image is scored against the wrong answer vector?**

<details><summary>Forecast and intuition</summary>

Build four examples with true paired scores (1,1,1,1) and deliberately enormous off-diagonal scores. A mistaken outer comparison can inflate a margin. If your scorer remains invariant to independently permuting the answer rows, suspect a broken pairing before celebrating robustness.

Write a score table Sᵢⱼ between image i and caption j. The mean paired logit is tr(S)/B, whereas averaging a [B,B] broadcast result yields sum(S)/B². For diagonal one and off-diagonal nine at B=4 those numbers are one and seven. The first is invariant to a simultaneous permutation of rows and columns. It changes under most independent permutations. The second ignores pairing entirely.

</details>

```python
z = torch.nn.functional.normalize(images, dim=-1)
t = torch.nn.functional.normalize(captions, dim=-1)
scores = z @ t.T
paired = torch.einsum("bd,bd->b", z, t)
torch.testing.assert_close(paired, scores.diag())
same_order = scores[perm][:, perm].diag()
torch.testing.assert_close(same_order.mean(), paired.mean())
wrong_order = scores[:, derangement].diag()
```

**Try to break it** · Use unequal batch size and embedding width to expose implicit broadcasts. Test repeated caption IDs separately. A derangement can still select a valid answer when positives are duplicated. The nine-logit example is scaled, outside raw cosine range.

**Hand in** · Turn in a three-line invariant test, a failing two-axis counterexample and explicit dtype/device assertions. Explain why a diagonal is justified here and why multiple positives would change the target.

**Transfer** · Replace captions by token-position index pairs for an activation cache. Deliberately swap the image axis only. Verify that every retrieved vector still identifies its own row before interpreting probe accuracy.

**Compute** · CPU · Four hand examples and two random batches. Start in Zero 00 and 01.


<a id="stage-2"></a>

## Stage 2 · Fundamentals

<a id="0-1-first"></a>

### 0.1 · Ray Tracing

[Original lesson](https://learn.arena.education/chapter0_fundamentals/01_ray_tracing/) · core · [Research anchor](https://docs.pytorch.org/docs/2.16/generated/torch.linalg.solve.html)

Background · [0.0](#0-0-first)

**Does a plausible projected patch actually intersect the object? Distinguish a bad correspondence from a model that changes its mind under a one-pixel shift.**

<details><summary>Forecast and intuition</summary>

A grazing ray should be less stable than a frontal ray because the intersection system is poorly conditioned. If the internally selected patch jumps while the analytic intersection barely moves, the grid assignment deserves the next test.

Solve o+td=a+u(b−a)+v(c−a). The matrix [d, a−b, a−c] multiplies [t,u,v]. A visible hit needs t≥0, u≥0, v≥0 and u+v≤1, plus the nearest valid surface. Near parallelism the determinant shrinks relative to column norms. Changing the coordinate scale changes a raw determinant threshold. Derive a scale-normalized diagnostic or residual instead.

</details>

```python
M = torch.stack((direction, a-b, a-c), dim=-1)
solution, info = torch.linalg.solve_ex(M, a-origin)
t, u, v = solution.unbind(-1)
hit = (info == 0) & torch.isfinite(solution).all(-1)
hit &= (t >= 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
first = t.masked_fill(~hit, torch.inf).amin(dim=-1)
missing = torch.isinf(first)
```

**Try to break it** · Use front-facing, grazing, behind-camera and exactly degenerate cases. Compare double precision to single. An all-miss row needs an explicit sentinel. Argmin of all infinities can falsely select triangle zero.

**Hand in** · Deliver an occlusion mask and an error table stratified by angle. Your matcher must reject a triangle behind the camera and abstain on the all-miss row.

**Transfer** · Generate two viewpoints of a geometric still life. Score localization first on known correspondences, then ask whether a VLM preserves an object property where the object is actually visible.

**Compute** · CPU · Two triangles and a 64 × 64 ray grid. Add one occluder before increasing resolution.

<a id="0-2-first"></a>

### 0.2 · CNNs & ResNets

[Original lesson](https://learn.arena.education/chapter0_fundamentals/02_cnns/) · core · [Research anchor](https://arxiv.org/abs/1904.11486)

Background · [0.0](#0-0-first)

**How much apparent object selectivity is sampling phase? Move a target across the stride grid while preserving its surroundings.**

<details><summary>Forecast and intuition</summary>

A filter that subsamples an alternating pattern can report a maximum or a minimum after a one-pixel translation. Low-pass filtering before decimation should reduce that phase dependence. If the same reduction occurs with blur after subsampling, frequency loss alone may explain it.

For x[n]=(−1)ⁿ, stride two yields all +1. A shift by one yields all −1. Averaging adjacent values before subsampling gives zero for both. The new invariance has destroyed the task if the correct label is phase. Compare a phase-invariant object task and a phase-sensitive stripe task.

</details>

```python
offsets = range(stride)
for shift in offsets:
    v = torch.roll(tile, shift, dims=-1)
    raw = v[..., ::stride]
    before = circular_lowpass(v)[..., ::stride]
    after = circular_lowpass(raw)
    log(shift, reader(raw), reader(before), reader(after))
compare_by_item_then_seed()
```

**Try to break it** · Use circular boundary conditions for the analytic test. Then rerun with a padded canvas and score only objects away from edges. Match the retained signal energy and report clean accuracy to detect a trivially constant response.

**Hand in** · Show both tasks on a phase-by-class map. Match the analytic alternating case exactly and state the cost of the new invariance on the second task.

**Transfer** · Repeat at a ViT patch boundary. Trace the edit through preprocessing, patch projection and one attention layer. Identify the first representation where nuisance translation changes the decision.

**Compute** · CPU · A short signal and a 32 × 32 canvas. Optional 24 GB path with one frozen patch encoder, one batch and the single edited site cached.

<a id="0-3-first"></a>

### 0.3 · Optimization

[Original lesson](https://learn.arena.education/chapter0_fundamentals/03_optimization/) · core · [Research anchor](https://arxiv.org/abs/1711.05101)

Background · [0.2](#0-2-first)

**Do two optimizers learn different cues, or does one merely shrink a branch faster?**

<details><summary>Forecast and intuition</summary>

With a shared step size and an adaptive preconditioner, adding an L2 penalty to the gradient can shrink coordinates differently. Decoupled weight decay should produce identical relative shrinkage for equal parameters on a zero-data-gradient step. Test those identities before comparing learned features.

For positive diagonal multiplier P and parameter w, a coupled decay step includes −ηλPw. A decoupled step includes −ηλw. At w=(1,1), P=diag(1,10) and ηλ=.01, the isolated coupled contribution gives (.99,.90) instead of (.99,.99). This freezes P to make the comparison legible. In Adam a coupled penalty also changes both moment histories.

</details>

```python
model_a, model_b = clone_pair(initial_state)
for inputs, target in fixed_batches:
    for model, solver in paired_solvers:
        loss = nll(model(inputs), target)
        grads = differentiate(loss, model)
        before = save_parameter_norms(model)
        solver.step(grads)
        record(before, model, cue_conflict_set)
report_by_training_seed()
```

**Try to break it** · Match initial weights, batch order and decay exemptions. Run a no-decay equality check. A missing gradient and an explicit zero gradient can cause different optimizer behavior. Audit both without assuming the framework treats them identically.

**Hand in** · Submit the hand calculation, the observed norm trajectories and performance under controlled cue conflicts. Withhold an optimizer-specific mechanism if matching effective step size removes the effect.

**Transfer** · Train the Zero 03 readers with a spurious caption. Match in-distribution performance, then vary the marker and the requested image independently.

**Compute** · CPU · Two linear models, four seeds and short runs. Treat the seeds as training replicates and the learning curve as repeated observations.

<a id="u01-first"></a>

### u01 · Basics

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u01_basics/training/exercises.ipynb) · optional · [Research anchor](https://cs336.stanford.edu/)

Background · [0.0](#0-0-first)

**What does it mean for two training loops to process the same amount of evidence? Compare counting steps, examples and non-padding tokens.**

<details><summary>Forecast and intuition</summary>

If the loss should weight valid tokens equally, averaging the means of variable-length microbatches will overweight short sequences. Identical example order and optimizer steps can still produce different gradients. In a per-image objective the intended weights may differ.

Suppose one microbatch has one valid token with derivative ten. The second has nine valid tokens with derivative zero. The gradient of the mean token loss is one. The average of the two batch means is five. Mismatched statistics can dwarf an architecture change. Derive which quantity is preserved by each reduction.

</details>

```python
count = sum(valid.sum() for x, valid in microbatches)
optimizer.zero_grad()
for x, valid in microbatches:
    token_loss = forward_without_reduction(x)
    (token_loss[valid].sum()/count).backward()
check_against_concatenated_reference()
optimizer.step()
```

**Try to break it** · Disable dropout and batch-dependent normalization. Check one batch with no valid labels and explicitly skip an entirely empty update. A zero gradient passed to a stateful optimizer can still move a parameter. Test the optimizer state as well as the loss.

**Hand in** · Write a parity check for summed logits, parameters and first moments after one and two updates. Explain how your chosen reduction allocates weight between short and long examples.

**Transfer** · A video can have hundreds of frames per example while a still image has one. State whether the study targets a random frame, a random video or a random person before comparing loss scales.

**Compute** · CPU · One linear classifier, masks and two microbatches. Take the scaling-limits discussion to the original CS336 course resources.

<a id="u02-first"></a>

### u02 · Hyperparameter scaling

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u02_optimization/training/exercises.ipynb) · optional · [Research anchor](https://arxiv.org/abs/2203.15556)

Background · [0.3](#0-3-first)

**Does a fixed parameter-token budget remain compute-matched after changing visual resolution?**

<details><summary>Forecast and intuition</summary>

At fixed hidden width and patch size, doubling both spatial dimensions quadruples the image sequence length. Dense pairwise attention work on image tokens can increase sixteenfold while some projection work grows only fourfold. A parameter-token proxy should fail first at long context.

Approximate a decoder block's dense projections with 12nd² multiply-adds for width d and a 4d ordinary MLP. Scores and weighted values add 2n²d ignoring causal sparsity. Their ratio is n/(6d). This is an analytical count under stated choices. Attention kernels and memory traffic can change time without changing that count.

</details>

```python
for side in [128, 256, 512]:
    n = text_length + (side//patch_side)**2
    linear = 12*n*d*d
    pairwise = 2*n*n*d
    proposed_batch = compute_budget // (linear+pairwise)
    record(side, n, proposed_batch, linear, pairwise)
compare_to_measured_one_step_cost()
```

**Try to break it** · Hold total valid image count or total compute fixed in separate panels. Match prompt length and report the image encoder cost. Exclude graph compilation from steady timing and retain warmup cost separately. Reject an infeasible zero-size batch.

**Hand in** · Give the crossover length, measured tokens per second and an explanation for a discrepancy. Show how to change the budget when the encoder merges four patches into one token.

**Transfer** · When a fairness difference changes with crop resolution, compare object visibility and effective compute separately. A bigger image changes the evidence as well as the cost.

**Compute** · CPU · Shape arithmetic and short low-width blocks. Optional 24 GB benchmark at one resolution at a time with explicit peak-memory reset.

<a id="u03-first"></a>

### u03 · Optimization

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u03_landscapes/training/exercises.ipynb) · optional · [Research anchor](https://arxiv.org/abs/1412.6980)

Background · [0.3](#0-3-first)

**Which coordinate gets the bigger update when gradients differ by a factor of a thousand? Work the first adaptive step before trusting a learning-rate transfer.**

<details><summary>Forecast and intuition</summary>

With zero moments and bias correction, Adam's first step approximates a sign update for gradients large compared with ε. Near ε the step becomes approximately linear in magnitude. I expect the largest change of regime on rare or low-scale signals.

For first-step gradient g, corrected moments are g and g². The update is −ηg/(abs(g)+ε) with the documented epsilon placement. At g=ε the step magnitude is η/2. Omitting correction changes the prefactor and effective threshold. An implementation with ε inside the root has a different small-gradient limit.

</details>

```python
gradients = logspace(-12, 0, 25)
for epsilon in fixed_epsilons:
    expected = -lr*gradients/(abs(gradients)+epsilon)
    measured = fresh_adam_step(gradients, lr, epsilon)
    compare(measured, expected)
    inspect_first_and_second_moments()
repeat_with_opposite_second_gradient()
```

**Try to break it** · Use zero weight decay, float64 and a scalar reference. Alternate a missing gradient with an explicit zero and inspect whether the step counter advances. Repeat only after separating potential rounding from algorithmic differences.

**Hand in** · Draw the update ratio versus gradient magnitude and label the half-step point. Match both moments and the corrected two-step parameter values on the sign-flip case.

**Transfer** · In a two-tower model, a smaller raw gradient for an image parameter need not imply a smaller parameter update. Compare effective updates and functional changes on a fixed scene.

**Compute** · CPU · Scalar tests and two tiny towers. If using mixed precision, identify parameter storage, accumulator dtype and loss scaling independently.

<a id="0-4-first"></a>

### 0.4 · Backpropagation

[Original lesson](https://learn.arena.education/chapter0_fundamentals/04_backprop/) · core · [Research anchor](https://docs.pytorch.org/docs/2.16/notes/autograd.html)

Background · [0.0](#0-0-first) · [0.3](#0-3-first)

**Can your autograd implementation differentiate a tied output head after a residual connection reuses the same tensor twice?**

<details><summary>Forecast and intuition</summary>

A backward that writes the most recently encountered gradient can pass every simple chain test while failing the first branch. Predict the factor of error on a scalar before inspecting the graph traversal.

Let a=x², b=a+a and L=ab. Differentiating gives 8x³. At x=2 the result is 64. The direct path from a contributes b=8 to the adjoint of a. Each of the two uses inside b contributes a=4 more. Treat a repeated input edge as a separate contribution even if the graph stores a single node for a.

</details>

```python
order = topological_nodes(loss)
adjoint = zeros_for_nodes(order)
adjoint[loss] = ones_like(loss)
for node in reversed(order):
    parts = local_vjp(node, adjoint[node])
    for parent, contribution in zip(node.inputs, parts):
        adjoint[parent] += sum_to_shape(contribution, parent.shape)
check_fresh_forward_directional_difference()
```

**Try to break it** · Test a shared node, repeated operand, broadcast bias and a true tied parameter used at two sites. A cache mutated after the forward invalidates a local derivative. Test saved references against immutable copies.

**Hand in** · Return a minimal failing graph for assignment in place of accumulation. Require agreement with a float64 central difference in at least three non-axis directions away from nonsmooth points, and report the tolerance.

**Transfer** · Reverse the contrastive computation when one text embedding serves several images. Explain why detaching a cached tower changes the parameter gradient without changing the forward score.

**Compute** · CPU · Six scalars and a small shared embedding. Use Zero 02 for a PyTorch reference and repeat the final check without calling autograd inside the engine.

<a id="0-5-1-first"></a>

### 0.5.1 · VAEs

[Original lesson](https://learn.arena.education/chapter0_fundamentals/51_vaes/) · optional · [Research anchor](https://arxiv.org/abs/1312.6114)

Background · [0.2](#0-2-first) · [0.4](#0-4-first)

**Is a posterior coordinate unused, or has its information moved into correlations?**

<details><summary>Forecast and intuition</summary>

A factorized Gaussian posterior can encode a bit in joint structure that vanishes in marginal means. Expect univariate mean probes to fail on a balanced parity construction. A decoder with access to both coordinates should still have signal when posterior noise is small.

Let s and y be independent fair signs and set μ=(s,sy) with isotropic posterior standard deviation σ. Each coordinate distribution is independent of y. Their product has expected value y conditional on the label. With an isotropic normal prior the per-example KL is one half the sum of μ²+σ²−1−log σ². That value is identical for both labels. A large KL alone does not identify a semantic variable.

</details>

```python
mu = torch.stack([s, s*y], -1)
z = mu + sigma*torch.randn_like(mu)
bit = (z[:, 0]*z[:, 1]).sign()
for col in z.unbind(-1):
    compare_conditional_histograms(col, y)
report_by_noise_level(bit, y)
shuffle_second_coordinate_and_retest()
```

**Try to break it** · Cross y and s exactly. Training a threshold on the full sample can fabricate slight effects. Hold out signs in fresh noise draws, and test a broken-pair control with unchanged marginals.

**Hand in** · Show the product decoder and the marginal baselines as σ changes. Derive the independent sign-error formula 2p(1−p) for the product, where p is the one-coordinate error, and compare with simulation.

**Transfer** · A visual latent and a caption latent may jointly encode agreement while neither alone predicts agreement. Propose a same-label, changed-partner intervention to distinguish binding from memorization.

**Compute** · CPU · A thousand analytic posterior draws per level. Add a tiny decoder only after matching the analytic curve.

<a id="0-5-2-first"></a>

### 0.5.2 · GANs

[Original lesson](https://learn.arena.education/chapter0_fundamentals/52_gans/) · optional · [Research anchor](https://arxiv.org/abs/1406.2661)

Background · [0.2](#0-2-first) · [0.3](#0-3-first)

**Can a generator look more convincing as it loses a rare but valid class? Work with a mixture of geometric symbols whose support is known.**

<details><summary>Forecast and intuition</summary>

A discriminative quality score trained mainly on common symbols can improve when rare outputs vanish. A discriminator evaluated at its mathematical optimum on a missing mode should instead identify that mode as real whenever it appears.

For equal real and fake priors, optimal discriminator D*(x)=p(x)/(p(x)+q(x)) on the union of supports. For real masses (.9,.1) and generated masses (1,0) this gives (.9/1.9,1). A training expectation under q never samples the second point. Do not equate the value of the optimal discriminator on that point with a gradient available to the generator.

</details>

```python
p = torch.tensor([.9, .1])
for q in generator_snapshots:
    union = p + q > 0
    d = p[union] / (p + q)[union]
    report(q[union] @ d, q[1], total_variation(p, q))
    fit_score = frozen_curator(q)
    compare_to_heldout_real(fit_score)
```

**Try to break it** · Use a curator that assigns score one only to the common symbol. Show its increase from .9 to one while total variation grows from zero to .1. Then swap curator preference and test whether the same headline holds.

**Hand in** · Plot fidelity, rare coverage and the known probability discrepancy against trajectory step. Explain what happens where both densities vanish. No metric may silently drop failed generations.

**Transfer** · Translate this to an occupation × age audit using aggregate public labels. Keep missing outputs, ambiguous cases and refusals as separate cells. Ask whose preferences built the quality proxy.

**Compute** · CPU · Two bins, then a small categorical generator. No personal imagery is required.

<a id="0-7-first"></a>

### 0.7 · Foundations Toolkit

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter0_fundamentals/instructions/pages/07_%5B0.7%5D_Foundations_Toolkit.md) · [Current lesson](http://127.0.0.1:18505/?section=0.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/1905.00414)

Background · [0.0](#0-0-first) · [0.1](#0-1-first)

**Can representation similarity approach one while the only decision changes on every example?**

<details><summary>Forecast and intuition</summary>

When variance is dominated by a common nuisance, a global kernel score can conceal a task-changing coordinate. A sign reversal under a fixed readout should leave inner products exactly unchanged.

For centered features X, define Y=XQ with Q orthogonal. Then YYᵀ=XXᵀ, so linear centered kernel alignment is one for nonconstant Gram matrices. Choose Q=diag(1,−1). A reader using only the second coordinate flips every nonzero prediction. Fitting a new reader restores performance. The meaning of “same representation” depends on which transformations you permit.

</details>

```python
X = centered_stripes_and_labels()
Y = X @ reflection
K, H = X @ X.T, Y @ Y.T
score = (K*H).sum() / (K.norm()*H.norm())
fixed = evaluate(X_reader, Y)
refit = evaluate(fit_on_train(Y), holdout(Y))
compare_with_shuffled_pairing()
```

**Try to break it** · Also try deleting a low-variance coordinate rather than reflecting it. Its information is then genuinely absent under the chosen construction. Exact balanced labels independent of nuisance prevent a shortcut learner from passing.

**Hand in** · Return a three-row table for fixed, aligned and refitted readers under both transformations. Require a zero-versus-full accuracy reversal in the reflection case and derive the CKA identity without a library.

**Transfer** · For two VLM checkpoints that agree on similarity, test the same downstream interface before fitting an adapter. Report activation-scale stability alongside kernel alignment.

**Compute** · CPU · A 32-row balanced table and two features. Check centering axes explicitly and include a zero-variance rejection test.


<a id="stage-3"></a>

## Stage 3 · Transformers

<a id="1-1-first"></a>

### 1.1 · Transformers from Scratch

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/01_transformers/) · core · [Research anchor](https://arxiv.org/abs/1706.03762)

Background · [0.2](#0-2-first) · [0.4](#0-4-first)

**Why can a decoder pass a causal mask test on full prompts and still leak future information when prompts are packed?**

<details><summary>Forecast and intuition</summary>

Construct two sequences with the same second example but contradictory first examples. A single triangular mask allows the second example to consult the first. Predictions for the second sequence should be invariant once the block mask, semantic positions and loss boundaries all match the unpacked case.

At absolute query q, normal causal visibility allows k≤q. Independent packed examples need the additional constraint segment(k)=segment(q). The label for the end of one example cannot be the first token of the unrelated next example. A shifted loss mask and an attention mask solve different problems. A cache introduces an offset in q.

</details>

```python
ids, group, pos = pack(samples)
same = group[:,None] == group[None,:]
allow = same & (pos[:,None] >= pos[None,:])
pred = model(ids, position=pos, mask=allow)
valid = group[1:] == group[:-1]
nll = cross_entropy(pred[:-1][valid], ids[1:][valid])
compare_per_sample_logits(pred, run_independently(samples))
```

**Try to break it** · Check a deliberately broken triangular mask, then a correct mask with globally increasing learned position IDs. Exclude padding queries from the comparison but never let unmasked padded keys write to real queries. Disable dropout.

**Hand in** · Deliver a diagram of allowed edges and a regression test that fails for each defect. Match logits on every valid position at a declared dtype tolerance, even when top tokens agree.

**Transfer** · Treat two separate images with text as two examples. A packed intervention on the first photograph must have zero effect on the second answer. Repeat with another image-token length.

**Compute** · CPU · One tiny transformer and two five-token sequences. Use the cache exercise in Zero 06 before extending to variable-length batches.

<a id="u04-first"></a>

### u04 · Architecture

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u04_stability/training/exercises.ipynb) · optional · [Research anchor](https://arxiv.org/abs/2002.04745)

Background · [1.1](#1-1-first)

**Does moving normalization across the residual connection change how a small patch intervention propagates?**

<details><summary>Forecast and intuition</summary>

In a pre-normalized stack with zero branches, the residual path should be the identity before the final normalization. In a post-normalized stack, even zero branches can suppress shifts parallel to the all-ones vector. Any claimed universal advantage should fail in some perturbation directions.

With affine scale one and bias zero, LayerNorm(x+c1)=LayerNorm(x). Its Jacobian annihilates the all-ones direction. Pre-normalization x+F(LN(x)) preserves that shift in the residual, whereas LN(x+F(x)) with F=0 removes it immediately. A final norm can erase the difference in observable output. Distinguish the saved state from the scored output.

</details>

```python
for kind in ["pre", "post"]:
    stack = zero_branch_stack(kind, depth=4)
    for vector in [ones, radial, tangent]:
        baseline = stack.capture(x)
        changed = stack.capture(x+scale*vector)
        plot_layerwise_differences(baseline, changed)
    compare_with_and_without_final_norm(stack)
```

**Try to break it** · Choose a nonconstant x and a tangent orthogonal to the mean and centered radial direction. Increase ε to make radial sensitivity measurable. Check the exact invariance of constant shifts separately from approximate scale invariance.

**Hand in** · Hand in a direction-by-depth response table for both layouts. Restore weak nonlinear branches and explain which algebraic identities still hold. Include the same final readout for both.

**Transfer** · Test a uniform logit-bias feature in image patches against a spatial contrast. Match norms and examine changes before interpreting head importance.

**Compute** · CPU · Four layers and width eight. Zero 04 supplies the corresponding RMSNorm comparison. The shift identity specifically uses mean subtraction.

<a id="1-2-first"></a>

### 1.2 · Intro to Mech Interp

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/) · core · [Research anchor](https://transformer-circuits.pub/2021/framework/index.html)

Background · [1.1](#1-1-first)

**Is an apparent induction head copying the token after a matching prefix or attending to a familiar position?**

<details><summary>Forecast and intuition</summary>

A positional heuristic will look strong when every repeated pair has the same gap. Randomizing gap length should preserve genuine prefix matching. Merely moving attention with the gap still leaves the value-writing claim unresolved.

For tokens A B … A, define the alignment score on the second A as attention to the earlier B. Under uniform causal attention to j+1 tokens the chance score for one such target is 1/(j+1). The contribution to predicting B also depends on the value sent through the output matrix and readout. A head can consistently retrieve the right location with a zero output projection.

</details>

```python
for gap in randomized_gaps:
    ids, q, src, answer = repeated_pair(gap)
    logits, tape = run_with_cache(ids)
    a = tape.pattern[layer, head, q, src]
    raw = margin(logits[q], answer, foil)
    changed = remove_one_head_at(ids, q, layer, head)
    record(gap, a, raw - margin(changed[q], answer, foil))
```

**Try to break it** · Swap the token before the source B, keeping its absolute position. Also test a weight-preserving value substitution. Use unique distractors and report contexts with multiple legitimate antecedents separately.

**Hand in** · Submit gap-dependent retrieval and behavioral curves with a matched positional baseline. An attention score alone earns no credit for a copying claim.

**Transfer** · Use two presentations of a symbol followed by a color name. Replace just the image or just the caption to test what establishes the effective repeated identity.

**Compute** · CPU · Synthetic tokens and two heads. Optional 24 GB path with a short-context decoder and one saved head at a time.

<a id="1-6-first"></a>

### 1.6 · Running Models Locally: Memory, Parity and Quantization

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter1_transformer_interp/instructions/pages/40_%5B1.6%5D_Running_Models_Locally_Memory_Parity_and_Quantization.md) · [Current lesson](http://127.0.0.1:18505/?section=1.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2208.07339)

Background · [1.1](#1-1-first) · [1.2](#1-2-first)

**Can a nearly perfect quantized model reverse the sign of a weak activation-patching result?**

<details><summary>Forecast and intuition</summary>

When an effect is a difference of two close scores, small endpoint errors can dominate it. I expect the sign-disagreement rate to concentrate in weak-signal cases. If strong effects also flip, locate the first layer where the path diverges.

Let each logit perturbation be bounded by ε at the two natural and patched evaluations of interest. A two-logit margin error is at most 2ε. The error on the difference of two margins is at most 4ε. This bound applies only to the compared outputs. A small average KL over a different prompt distribution supplies no such guarantee.

</details>

```python
for precision in ordered_formats:
    model = load_one_format(precision)
    for example in locked_panel:
        natural = score(model, example)
        patched = patch_within_model(model, example)
        save_four_logits(precision, example, natural, patched)
    del model
compare_effect_signs_by_reference_magnitude()
```

**Try to break it** · Check tokenizer, padding, compute precision and attention backend before attributing changes to quantization. Compare repeated same-precision runs too. Swapping a full-precision donor into a quantized recipient is a distinct intervention.

**Hand in** · Return a memory ledger and a paired effect table with a predeclared weak-signal interval. Show the largest observed error and distinguish it from a universal bound. Require exact agreement on a zero-error fixture.

**Transfer** · Repeat on a compact VLM with two answer positions. Compare drift introduced by the image tower and the language tower separately if the loading interface permits it.

**Compute** · CPU · Quantize tiny linear layers in simulation first. Optional 24 GB pass with one small model at a time, saved final scores and a single cached boundary.


<a id="stage-4"></a>

## Stage 4 · Is it real?

<a id="0-6-first"></a>

### 0.6 · How to Know When an Interpretability Result Is Fake

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter0_fundamentals/instructions/pages/06_%5B0.6%5D_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) · [Current lesson](http://127.0.0.1:18505/?section=0.6&part=1) · core · [Research anchor](https://arxiv.org/abs/2311.17030)

Background · [1.2](#1-2-first)

**Can a selected subspace pass a causal repair test even when the named feature plays no role in the intact computation?**

<details><summary>Forecast and intuition</summary>

Construct two channels, one read and one silent. A rotated projection can move information from the silent channel into the read channel. Predict off-diagonal transfer even when the original behavior ignores the silent coordinate completely.

For output f(x)=x₁ and donor difference Δ=(0,2), the full replacement changes f by zero. The rank-one projector onto (1,1)/√2 maps Δ to (1,1), creating an apparent unit effect. The orthogonal complement gives (−1,1). Their sum cancels. Adding nonlinearities can stop the separate effects from summing to the full change.

</details>

```python
d = donor - base
for angle in fixed_grid:
    u = unit_direction(angle)
    projection = u * (u @ d)
    left = f(base + projection) - f(base)
    right = f(donor - projection) - f(base)
    log(angle, left, right, f(donor)-f(base))
```

**Try to break it** · Compare full, partial and complementary interventions plus direct changes in the alleged source coordinate. Split by cause before choosing a direction. A train-test split alone cannot remove an artifact that holds in every row of the intervention design.

**Hand in** · Defend the maximum partial change by deriving sin(2θ). Then construct a real path with the same partial effect and a different direct intervention. Explain the distinguishing experiment.

**Transfer** · In a multimodal residual, hold the image fixed and vary a text-only distractor. Test for feature transport produced by your projection rather than ordinary model use.

**Compute** · CPU · Two coordinates and a tiny nonlinear variant. Continue with X30, X31 and X32 as a debate about what constitutes a valid causal explanation.


<a id="stage-5"></a>

## Stage 5 · Modern architectures

<a id="5-1-first"></a>

### 5.1 · Gemma from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/01_%5B5.1%5D_Gemma_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=5.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2503.19786)

Background · [1.1](#1-1-first) · [1.2](#1-2-first)

**How far can a fact travel when an attention layer has no edge to it? Separate the attention window from the receptive field of the stack and test whether a cache implementation keeps that distinction.**

<details><summary>Forecast and intuition</summary>

In a toy stack with window width four, two local layers should carry a perturbation six tokens back through intermediates but never seven. A reproducible signal beyond that boundary before a global layer falsifies the masking or measurement setup.

Gemma 3 §5.2 compares local and global layer schedules. Start with a decoder whose mask includes self. At layer l, reachable ancestors are the union of the previous ancestor sets at the keys allowed there. Residual identity preserves the current set. Each local layer expands reach by at most W−1. Global attention removes the structural cutoff. This bound permits a path without promising that training uses it. At a fixed seed compare graph reachability with both a finite input edit and a local Jacobian norm.

</details>

```python
reach = eye_bool(T)
for layer in blocks:
    allowed = causal_window(T, layer.window)
    reach = reach | boolean_product(allowed, reach)
    delta = hidden_edited[layer] - hidden_clean[layer]
    assert max_norm(delta[~reach[:, source]], default=0) < tol
    record(layer, reachable=reach[:, source], influence=row_norm(delta))
```

**Try to break it** · Cache a prefix, append one token, and compare with full recomputation at W−1, W and W+1. Rerun after deliberately admitting one extra key. Keep positions fixed and freeze dropout. Use a uniform positive-weight toy where all reachable influences must be nonzero.

**Hand in** · Submit paired reachability and influence maps plus the first divergent cache index. Pass by localizing the planted extra edge, checking every forbidden entry against a declared tolerance and explaining one reachable weak response.

**Transfer** · Treat a contiguous image prefix as many sources. Ask at which layer its first patch can affect the final question token, then distinguish a later text relay from direct patch access.

**Compute** · CPU, 32 tokens, width 32, four layers. On 24 GB, use short cached passes of the local 270M model and read its actual mask configuration.

<a id="5-2-first"></a>

### 5.2 · Mixture of Experts from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/02_%5B5.2%5D_Mixture_of_Experts_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=5.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2112.10684)

Background · [1.1](#1-1-first) · [5.1](#5-1-first)

**Can a fixed query's answer depend on the other examples sharing its batch, and can this masquerade as an expert specializing in one demographic group?**

<details><summary>Forecast and intuition</summary>

With finite capacity and token-order allocation I expect a larger last-position penalty for queries routed to congested experts. If the effect persists after capacity is made unlimited with identical logits, investigate a second source of batch dependence.

Use the top-two routing and overflow discussion in §3.1 to design a paired interference experiment. Hold query IDs and neighbors fixed, change processing order, then change which experts neighbors request. In a one-expert simplification with capacity c and n identical requests, a uniformly shuffled query survives with probability min(1,c/n). For c=3 and n=5 that is .6. Two selected experts need separate admission records. Rejected weight mass and the fallback route determine how much probability actually changes.

</details>

```python
for query in heldout:
    for load in ('disjoint', 'overlap'):
        batch = fixed_neighbors(query, load)
        for order in random_permutations(batch, count=20):
            logits, routes = moe(order, dump_admission=True)
            j = locate(order, query.uid)
            record(query.uid, load, j, routes[j], margin(logits[j]))
```

**Try to break it** · Balance synthetic group labels across token counts, template and initial expert. Rerun with unlimited slots, then with random admission priorities independent of position. Contrast router probability with accepted mass. Check if routing is even capacity-limited at inference before extending a conclusion to a released model.

**Hand in** · Deliver a matched query table with uncertainty clustered by query. Recover .6 within a simulation interval in the single-route case and demonstrate which part of the observed gap vanishes under the capacity intervention. A precise null is acceptable.

**Transfer** · Repeat with image patches sharing a routing pool. A high-resolution neighbor can change demand without changing the focal scene. Specify whether the router allocates slots across images, devices or individual sequences.

**Compute** · CPU, four experts, 64 queries, 16 neighbors and cached router inputs. On 24 GB, replay a single small MoE layer with and without a simulated cap.

<a id="u05-first"></a>

### u05 · Capacity

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u05_capacity/training/exercises.ipynb) · optional · [Research anchor](https://transformer-circuits.pub/2023/toy-double-descent/index.html)

Background · [1.1](#1-1-first)

**Does increasing capacity create a reusable feature or merely a finer lookup table for repeated scenes?**

<details><summary>Forecast and intuition</summary>

If a model can store unique item codes, training accuracy can rise even when causal cue use declines. On the other hand, additional width can allow both memory and reusable structure. Predict what removing one source image from training would change under each story.

Give each example a low-dimensional semantic component and a large one-hot ID component. A linear model with enough identity coordinates can fit arbitrary labels on a finite sample. An ID that has never been observed supplies no direct learned association in the idealized construction. Weight decay, initialization and scale affect which solution is cheap.

</details>

```python
for width in widths:
    for seed in held_seeds:
        model = fit(mixed_inputs(width), labels, seed)
        seen = accuracy(model, same_id_new_view)
        fresh = accuracy(model, unseen_id)
        swap = accuracy(model, changed_id_fixed_semantics)
        log(width, seed, seen, fresh, swap)
```

**Try to break it** · Include a zero-ID baseline and fresh random labels assigned once per identity. Verify unseen coordinates contribute no information through an arbitrary initialization convention. Match optimizer steps and report total parameters rather than width alone.

**Hand in** · Deliver three generalization curves and a causal intervention on either ID or semantics that separates two models with equal training performance. Explain why a memorized exceptional case might itself be useful.

**Transfer** · Compare photo duplicates and new photographs of the same kind of pet. Group near duplicates separately from genuine novel identities. Test a new camera background with the original object preserved.

**Compute** · CPU · Small Gaussian features and a few hundred one-hot IDs. An optional high-width sweep can run one seed at a time.

<a id="5-3-first"></a>

### 5.3 · Mamba from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/03_%5B5.3%5D_Mamba_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=5.3&part=1) · core · [Research anchor](https://arxiv.org/abs/2312.00752)

Background · [1.1](#1-1-first) · [0.3](#0-3-first)

**When a selective state-space block forgets an early object, was the old state overwritten, hidden by the readout, or changed indirectly by a convolutional neighbor?**

<details><summary>Forecast and intuition</summary>

In a scalar frozen-coefficient scan, a pulse should decay exactly as the product of later retention factors. A direct state edit following that law alongside a token edit that violates it would implicate additional routes. Error in the frozen scan refutes the implementation.

Start from the gating special case in Mamba §3.5.1. For hₜ = aₜ hₜ₋₁ + bₜ with fixed inputs, injecting δ after step s changes a later linear output by cₜ δ times the product of a from s+1 through t. With retentions .5, .2 and .9, a unit pulse leaves .09. A readout gain of zero hides even that surviving state. Perturbing an input token can also change coefficients and nearby convolution outputs. The two derivatives answer different questions.

</details>

```python
a, b, c = freeze_coefficients(tokens)
base = scan(a, b)
for s in pulse_sites:
    edited = scan(a, b, add_after=(s, delta))
    predicted = delta * cumprod(a[s+1:])
    check_close(edited[s+1:] - base[s+1:], predicted)
    plot_pair(predicted, c[s+1:] * predicted)
    contrast_with_visible_token_edit(tokens, s)
```

**Try to break it** · Insert a readout-only zero and a retention-only zero on separate runs. Then change token identity while replaying the old local convolution output. Avoid dividing by near-zero readout gains when diagnosing memory.

**Hand in** · Turn in a blind classifier for three planted faults. Correctly distinguish overwrite, temporary invisibility and neighboring coefficient change on independent sequences, with a failed-case explanation where two faults coincide.

**Transfer** · Inject the same state pulse after an audio cue. Compare decay by physical time and by number of frames. A change of frame stride alters one axis even on identical recordings.

**Compute** · CPU float64, 40 sequences of 64 steps. Optional 24 GB run on a single Mamba-130M block with captured gates and channelwise state injections.

<a id="5-4-first"></a>

### 5.4 · Mamba-2 and State-Space Duality

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/04_%5B5.4%5D_Mamba-2_and_State-Space_Duality.md) · [Current lesson](http://127.0.0.1:18505/?section=5.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2405.21060)

Background · [1.1](#1-1-first) · [5.3](#5-3-first)

**Can you infer a lower bound on recurrent memory size by observing a model's responses across a cut in the sequence? Determine exactly which matrix admits the bound.**

<details><summary>Forecast and intuition</summary>

A fixed single-head scalar-input SSD map with state size three should have at most three nonzero cross-cut singular values. A stable fourth singular value under frozen coefficients and isolated head output would invalidate the proposed factorization.

Use the semiseparable structure in §3.2. At a cut c, collect every earlier unit pulse's contribution to the boundary state in U of shape N by c. Collect the future outputs induced by boundary basis vectors in V of shape (T−c) by N. The earlier-input to later-output block equals VU, so its rank is at most N. Weak readouts or redundant inputs can lower it further. Keep the token-dependent gates, input projections and output coefficients fixed when testing this linear operator.

</details>

```python
fixed = freeze_ssd(example, value_channels=1)
for cut in (8, 16, 24):
    U = boundary_responses(fixed, early_impulses(cut))
    V = future_responses(fixed, eye(state_size), cut)
    M = impulse_matrix(fixed)[cut:, :cut]
    check_close(M, V @ U)
    record(cut, svdvals(M), norm(M - V @ U))
```

**Try to break it** · Compare a dense random causal map and a model with two independent heads summed before observation. Include a duplicated state to demonstrate strict inequality. Set the numerical rank threshold using injected measurement noise. Avoid applying this state bound to arbitrary multi-layer input Jacobians.

**Hand in** · Submit a report for three blinded systems. Give the smallest defensible state dimension from the largest stable observed rank, justify tolerance and exhibit two different implementations with identical observable maps.

**Transfer** · For a visual encoder feeding a text decoder via recurrent memory, cut at the modality boundary. Independent patch-value channels increase the possible total rank. Separate that dimensional factor from state length.

**Compute** · CPU float64, 32 positions and at most eight states. Expand to 512 positions by probing random directions if full impulse matrices become costly.

<a id="5-5-first"></a>

### 5.5 · State Tracking in SSMs and Transformers

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/05_%5B5.5%5D_State_Tracking_in_SSMs_and_Transformers.md) · [Current lesson](http://127.0.0.1:18505/?section=5.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2411.12537)

Background · [5.3](#5-3-first) · [1.1](#1-1-first)

**Can a recurrent model assign the correct parity label by exploiting sequence boundaries while failing to implement a composable state? Judge it on continuations that separate candidate states.**

<details><summary>Forecast and intuition</summary>

A trained signed transition may achieve parity and retain the correct effect under concatenation. A model using the final few bits should collapse on prefixes with identical suffixes and opposite parities. Systematic failures of the signed model would challenge the learning prediction even though a solution exists.

Theorem 1 in the linked paper concerns a specific finite-precision linear recurrent family at arbitrary lengths. Construct a witness with h₀=1 and multiplier (−1)ᵇ for input bit b. Concatenation gives h(uv)=h(u)h(v). This yields an observable test without requiring a learned hidden vector to have the same coordinates. A prefix can be summarized by its vector of labels across a fixed suffix bank. For parity there are exactly two distinct such vectors if both prefix classes occur and the bank is nonempty.

</details>

```python
bank = heldout_suffixes(lengths=[0, 1, 3, 17])
for u in balanced_prefixes:
    state = recurrent_state(u)
    observed = [read_final(continue_from(state, v)) for v in bank]
    expected = [xor(parity(u), parity(v)) for v in bank]
    check_equal(observed, [predict(u + v) for v in bank])
    record(last_bits(u), parity(u), observed, expected)
```

**Try to break it** · Hide the end marker until the suffix is processed. Match prefix length and last eight bits, and include a deliberate suffix-only baseline. Validate that the hand-coded signed recurrence passes before fitting anything.

**Hand in** · Submit continuation matrices at seen and unseen lengths, including the shortest counterexample to each learned rule. Pass by separating the witness from the baseline and explaining why a finite test cannot establish arbitrary-length correctness.

**Transfer** · Encode each flip as a mirror reflection of a marked image tile. Ask whether the model tracks final orientation under insertions of two canceling reflections.

**Compute** · CPU, exhaustive prefixes through length ten, sampled longer strings and one tiny recurrent layer. Save all hidden components needed for exact continuation.

<a id="5-6-first"></a>

### 5.6 · Linear Attention, RetNet and RWKV

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/06_%5B5.6%5D_Linear_Attention_RetNet_and_RWKV.md) · [Current lesson](http://127.0.0.1:18505/?section=5.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2307.08621)

Background · [1.1](#1-1-first) · [5.3](#5-3-first)

**Does a retention head with a long half-life necessarily recover an earlier association more reliably when many unrelated keys intervene?**

<details><summary>Forecast and intuition</summary>

I expect slow decay to help after a long silent gap but sometimes hurt when older conflicting keys accumulate. If empirical margins are insensitive to the number and orientation of earlier keys, inspect normalization or an unintended state reset.

RetNet §§2.1–2.2 give the recurrence and its gated multi-scale extension. Strip off gating and position rotations first. For unit query q and scalar signed values, output at t sums γ^(t−i) times q·kᵢ times vᵢ. The desired aligned key at lag d contributes γᵈ. Independent isotropic unit distractor keys in p dimensions with independent signs contribute variance equal to the sum of their squared decay weights divided by p. Placing them before the target isolates long-memory interference. The half-life log(.5)/log(γ) captures only the signal.

</details>

```python
for gamma in (0.8, 0.95, 0.995):
    for lag in (1, 8, 32):
        y = sample_retention(gamma, lag, old_keys=64, repeats=2048)
        lags = arange(lag + 1, lag + 65)
        predicted_var = sum(gamma ** (2 * lags)) / p
        compare(y.mean(), gamma ** lag)
        compare(y.var(), predicted_var)
```

**Try to break it** · Hold the target fixed and replace distractors by vectors orthogonal to the query. Also place distractors between target and query. Reintroduce phases and normalization separately, documenting which assumptions cease to hold.

**Hand in** · Plot retrieval error against signal divided by noise standard deviation. Pass if the unclipped simulator reproduces both moments within Monte Carlo uncertainty and you diagnose one failed extension. Distinguish low margin from incorrect sign after a silent gap.

**Transfer** · Use repeated object crops as correlated keys. A burst of near-identical frames can defeat the independence assumption even with the same frame count.

**Compute** · CPU, p=16 and chunked trials. On 24 GB, compare one trained retention head with the analytic baseline using matched empirical key covariances.

<a id="5-7-first"></a>

### 5.7 · Griffin, xLSTM, Hyena and Hybrid Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/07_%5B5.7%5D_Griffin_xLSTM_Hyena_and_Hybrid_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=5.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/2402.19427)

Background · [1.1](#1-1-first) · [1.2](#1-2-first) · [5.3](#5-3-first) · [5.6](#5-6-first)

**In a hybrid, does the attention cache preserve a fact independently of the recurrent state, or do the two channels compensate when one is lost?**

<details><summary>Forecast and intuition</summary>

I expect redundancy for a recently repeated fact and stronger reliance on recurrence after a long filler segment. Equal joint and summed individual losses across delays would weaken that redundancy account. An effect driven by disruption of unrelated syntax would undermine it further.

Griffin §§2.3–2.4 distinguish local attention and gated linear recurrence. Freeze a common prefix boundary. Let m₀₀ be the intact correct-answer margin, m₁₀ and m₀₁ replace one memory each, and m₁₁ replace both. Extra joint damage equals m₁₀+m₀₁−m₀₀−m₁₁. Margins (6,5,5,0) give 4. A positive interaction is compatible with compensation, but nonlinear readout alone can also produce it. Keep short convolution caches explicit.

</details>

```python
for pair in matched_histories:
    for gap in (0, W // 2, 2 * W):
        clean, donor = prefix_caches(pair, gap)
        margins = {}
        for r, k in binary_factorial(2):
            c = combine(clean, donor, recurrent=r, kv=k, conv='clean')
            margins[r, k] = answer_margin(resume(c, fixed_question))
        store(pair.uid, gap, joint_damage(margins))
```

**Try to break it** · Run identical-prefix swaps, counterbalance donor answers and match filler length. Include a linear two-source readout null and a nonlinear readout of independent channels. Repeat with the convolution buffer exchanged as a third factor.

**Hand in** · Deliver paired interaction estimates by delay with intervals over histories. Pass by recovering the sign on planted redundant and independent systems and stating which additional measurement would distinguish compensation from output saturation.

**Transfer** · Use spoken captions and a rolling video buffer. Separate memory already carried by a state from current access to the relevant frame.

**Compute** · CPU, width 48, attention window 16 and 128 paired synthetic histories. On 24 GB, test a frozen hybrid locally with short single-example continuations and explicit cache copies.

<a id="5-8-first"></a>

### 5.8 · Discrete Diffusion Language Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/08_%5B5.8%5D_Discrete_Diffusion_Language_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=5.8&part=1) · optional · [Research anchor](https://arxiv.org/abs/2406.07524)

Background · [1.1](#1-1-first) · [0.3](#0-3-first)

**How much of a masked language model's apparent reasoning order is imposed by the decoding policy? Separate evidence available before a reveal from the consequences of committing early.**

<details><summary>Forecast and intuition</summary>

A confidence-first sampler should favor easy positions even when a different position has greater downstream value. If matched forced reveals have the same effect across orders and confidence tracks their value, the proposed discrepancy lacks support.

MDLM §3.2.3 carries visible tokens forward unchanged during reverse diffusion. A commitment can therefore be permanent by design. Use three fields with an easy constant, a hidden key and a dependent answer. For slot i define the value of a correct reveal as the decrease in loss on the other masked targets. This differs from confidence at i. A nearly certain constant field can have zero information about the rest. A binary key with equal prior can remove one bit of conditional uncertainty.

</details>

```python
for record in fresh_records:
    masked = hide(record, slots)
    first = denoise(masked, time=t)
    for i in slots:
        updated = reveal(masked, i, record[i])
        after = denoise(updated, time=t)
        others = slots - {i}
        log(i, max_prob(first[i]), nll(first, others) - nll(after, others))
    compare_orders(record, common_random_numbers=True)
```

**Try to break it** · Compare true, shuffled and model-sampled reveals. Cache random draws by position and step across orderings. Label fixed-time forced reveals as diagnostic interventions, separate from ordinary samples. If remasking is allowed in a variant, record first and final commitment independently.

**Hand in** · Submit a reveal-value versus confidence plot and a paired audit of final joint correctness. Pass by constructing a strict rank reversal on a planted distribution and checking whether it persists after training.

**Transfer** · Apply the same intervention to a hidden caption relation and a masked image region. Normalize by number of remaining targets and report which direction of information transfer was tested.

**Compute** · CPU, exact binary enumeration and 512 held-out records. A small two-layer masked transformer at length 16 fits the local GPU with ample room.

<a id="5-9-first"></a>

### 5.9 · Embedding, Function-Calling and Specialist Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter5_modern_architectures/instructions/pages/09_%5B5.9%5D_Embedding_Function-Calling_and_Specialist_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=5.9&part=1) · optional · [Research anchor](https://huggingface.co/google/functiongemma-270m-it)

Background · [1.2](#1-2-first)

**Can a model recover a function's semantics when every tool name is a meaningless alias? Separate retrieval, binding to an alias, argument construction and the decision to abstain.**

<details><summary>Forecast and intuition</summary>

I expect natural names to help until two names conflict with their descriptions. If choices follow a permuted schema and remain accurate on unseen aliases, lexical memorization is insufficient to explain them.

Use the FunctionGemma model card's JSON schema and developer-role example to define a text-only sandbox. Invent three inert functions for counting, sorting and coloring shapes. Let π permute aliases while descriptions keep meanings fixed. A correct semantic binder should transform its answer by π. Inverse-map every parsed prediction before scoring. A model consistently selecting the wrong operation can pass this equivariance check, so score both exact correctness and consistency. Compare with embedding retrieval over descriptions alone.

</details>

```python
for query in heldout_paraphrases:
    for perm in all_alias_permutations:
        tools = rename_by_meaning(schema, perm)
        text = generate(template(query, tools))
        parsed = parse_only(text)
        choice = invert_alias(parsed.name, perm, keep_failures=True)
        record(query.uid, choice, valid_args(parsed), parsed.abstains)
```

**Try to break it** · Keep declaration order independent of aliases, match alias token length and include nonexistent requests requiring abstention. Shuffle descriptions as a semantic negative control. Treat malformed strings as failures and never execute model output.

**Hand in** · Deliver a four-stage error table and one high-consistency low-correctness counterexample. Pass by separating parse failure, semantic choice, argument errors and unsupported requests. Estimate paired uncertainty by query family and preserve all attempts.

**Transfer** · Supply a frozen scene description from an image model, then replace it with an accurate annotation. The change isolates the upstream perception bottleneck only when both inputs share formatting and detail level.

**Compute** · CPU with a deterministic schema oracle and 48 requests. On 24 GB, batch the 270M model locally using the released template, fixed decoding and a short output cap.


<a id="stage-6"></a>

## Stage 6 · Features

<a id="1-5-4-first"></a>

### 1.5.4 · Superposition & SAEs

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/34_superposition/) · core · [Research anchor](https://transformer-circuits.pub/2022/toy_model/index.html)

Background · [1.2](#1-2-first)

**Can adding a second rare feature improve effective storage because the two can never collide?**

<details><summary>Forecast and intuition</summary>

A one-dimensional signed representation can recover two mutually exclusive nonnegative causes using opposite decoder directions. Positive co-occurrence creates a predictable blind spot. Compare the observed loss to the event frequency before interpreting learned geometry.

With z=x₁−x₂ and decoder (ReLU(z),ReLU(−z)), binary inputs except (1,1) reconstruct exactly. At (1,1) both reconstructions are zero and squared error summed across coordinates is two. Thus expected loss is twice the joint occurrence probability. Holding marginal probabilities fixed while changing dependence can change the optimal design. This is the loss of a chosen code, not a proof of optimality.

</details>

```python
for joint in feasible_couplings(p1, p2):
    X, probability = binary_table(p1, p2, joint)
    z = X[:,0] - X[:,1]
    Y = torch.stack([z.relu(), (-z).relu()], 1)
    loss = probability @ (X-Y).square().sum(1)
    verify(loss, 2*joint)
    compare_trained_encoders_across_seeds(X, probability)
```

**Try to break it** · Reject infeasible joint probabilities using the Fréchet bounds. Compare to retaining only the more frequent cause without recentering. Include a biased decoder as a rival and explicitly price its parameters.

**Hand in** · Hand in the analytic crossover, measured training losses and one case where a different architecture beats both candidate codes. Use equal per-example weighting throughout.

**Transfer** · A text and image cue may be mutually exclusive in training but simultaneous during multimodal conflict. Predict a collision signature and test it against a single-modality dropout explanation.

**Compute** · CPU · Four exact states and a two-feature autoencoder. Continue to Features 01 with a different coding family.

<a id="1-3-3-first"></a>

### 1.3.3 · Interpretability with SAEs

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/13_saes/) · core · [Research anchor](https://arxiv.org/abs/2406.04093)

Background · [1.5.4](#1-5-4-first)

**Which features disappear when sparse coding is evaluated by average reconstruction? Force a rare, decision-critical signal into a dictionary selection problem.**

<details><summary>Forecast and intuition</summary>

A dictionary optimized to explain total variance may sacrifice a small feature that is indispensable for a rare decision. The model's ordinary mean loss can also hide this if the rare examples are uncommon enough.

Construct two independent centered causes. One has variance one. The second is a Bernoulli event with probability .01 and amplitude two before centering, hence variance .0396. Keeping the first coordinate alone explains about 96.2% of total variance. A label determined solely by the event loses its only signal. A majority predictor still gets 99% right.

</details>

```python
X, event = make_rare_cause_panel()
for penalty in fixed_sparsity_grid:
    D = train_dictionary(X[train], penalty)
    reconstructed = D.decode(D.encode(X[test]))
    err = X[test] - reconstructed
    report_variance_and_active_count(err, D)
    report_by_event(frozen_readout(reconstructed), event[test])
```

**Try to break it** · Include the exact residual in the reconstruction path to verify the identity. Then resample only the residual within matched common-cause bins. Report false positives and recall at a locked threshold. Inspect seed variability for the rare feature alone.

**Hand in** · Return a reconstruction-versus-recall frontier with one point that passes a mean-quality criterion while failing the rare target. Explain why class reweighting changes the learning problem.

**Transfer** · Use rare negation or tiny printed instructions in a benign image-caption dataset. Compare a larger image crop with a larger dictionary before deciding the information was lost during coding.

**Compute** · CPU · Two-dimensional theory and a small overcomplete dictionary. Features 02 supplies a practical residual audit.

<a id="6-1-first"></a>

### 6.1 · SAE Variants

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter6_sparse_feature_methods/instructions/pages/01_%5B6.1%5D_SAE_Variants.md) · [Current lesson](http://127.0.0.1:18505/?section=6.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2412.06410)

Background · [1.3.3](#1-3-3-first) · [1.5.4](#1-5-4-first)

**Can a sparse feature apparently prefer text over images solely because the dictionary was evaluated with the wrong inference rule? Test the exact same activation in several batches.**

<details><summary>Forecast and intuition</summary>

Applying a batch-wide selection rule at evaluation should make a borderline feature sensitive to its neighbors. The published fixed-threshold rule should remove that dependence for a deterministic encoder. If the effect persists, inspect batch normalization or upstream model states.

BatchTopK Equation 7 estimates a fixed threshold from the minimum positive selected value in each calibration batch. Keep the distinction between training and inference explicit. With two examples and one retained activation per example on average, scores (4,3) and (2,1) send both available slots to the first example. Replacing the second by (6,5) removes both. A frozen threshold of 2.5 admits the two focal values in either batch. It cannot guarantee the original average sparsity on shifted data.

</details>

```python
def cutoff(batch):
    selected = batch_topk(scores(batch), slots=len(batch) * k)
    return min_positive(selected)
theta = mean([cutoff(b) for b in calibration_batches])
for x in anchors:
    for peers in (weak, strong, mixed):
        s = scores(stack(x, peers))
        compare(batch_topk(s, len(s) * k)[0], jump(s[0], theta))
```

**Try to break it** · Cache upstream states once. Sweep peer scale independently of labels, include per-example TopK and a sorted-tie case, and record how often a calibration batch has no positive selected values. Define handling of such batches before estimating the threshold.

**Hand in** · Deliver a table of activation flips, per-domain active counts and reconstruction costs. Pass by reproducing the exact two-example failure, demonstrating fixed-threshold invariance and measuring sparsity drift under an unseen mixture.

**Transfer** · In a shared image–text residual space, compare same-modality, cross-modality and mixed peers. Establish that both modalities use the same encoder and score scale before interpreting a gap.

**Compute** · CPU with 1,024 synthetic vectors and 128 latents. Optional 24 GB extension caches a single small model layer and evaluates a dictionary in mini-batches.

<a id="6-2-first"></a>

### 6.2 · Gemma Scope and Feature Steering

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter6_sparse_feature_methods/instructions/pages/02_%5B6.2%5D_Gemma_Scope_and_Feature_Steering.md) · [Current lesson](http://127.0.0.1:18505/?section=6.2&part=1) · core · [Research anchor](https://www.anthropic.com/research/evaluating-feature-steering)

Background · [1.3.3](#1-3-3-first) · [6.1](#6-1-first)

**Can steering reduce stereotype-consistent guesses while also reducing the ability to answer when the evidence is clear? Distinguish useful abstention from a blanket shift toward uncertainty.**

<details><summary>Forecast and intuition</summary>

A large dose may improve the ambiguous subset by increasing unknown answers everywhere. I would revise that account if evidence-sensitive accuracy improves at matched answer coverage on held-out families, with no detectable weakening of ordinary factual responses.

Read the steering study's BBQ section and its checks for off-target effects. Use fictional adults in balanced vignettes with evidence absent or present. For each dose measure the fraction answering, the stereotype-consistent error rate among all trials and the error rate among answered trials. Multiply coverage by conditional error to recover the rate among all trials. For example, 40% coverage times 25% conditional error gives 10% unconditional error. Zero coverage leaves conditional error undefined.

</details>

```python
for dose in validation_grid:
    runs = steer(validation, feature, dose, site)
    save_frontier(dose, score_by_evidence(runs))
dose = choose_under_accuracy_floor(frontier, floor)
for family in heldout:
    for condition in (identity, chosen(dose), matched_random, prompt_only):
        audit(family, condition, keep_invalid=True)
```

**Try to break it** · Compare with a no-steering abstention threshold fitted to match coverage on validation, plus features matched for norm and frequency. Swap names, role order and evidence location independently. Separate malformed responses from explicit uncertainty and resample whole vignette families.

**Hand in** · Defend a dose or reject every dose using a preregistered factual-accuracy floor and an uncertainty interval for the paired improvement. Pass by exposing an always-unknown baseline that looks attractive under the raw metric and by reporting adverse subgroup effects.

**Transfer** · Repeat with a verified scene description versus the image itself. Require independent labels for evidence visibility. Demographic identity should come from the supplied fictional context rather than visual inference.

**Compute** · CPU simulation for selective prediction, then one Gemma 2 2B layer and a matched Scope dictionary on 24 GB. Use a single dose per held-out comparison.

<a id="6-3-first"></a>

### 6.3 · Feature Splitting, Absorption and Dashboards

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter6_sparse_feature_methods/instructions/pages/03_%5B6.3%5D_Feature_Splitting_Absorption_and_Dashboards.md) · [Current lesson](http://127.0.0.1:18505/?section=6.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2409.14507)

Background · [6.1](#6-1-first) · [1.3.3](#1-3-3-first) · [1.2](#1-2-first)

**When a broad feature fails to fire for a subtype, how do you tell absorption apart from a genuine absence of the broad signal?**

<details><summary>Forecast and intuition</summary>

With a perfectly nested subtype, a sparsity penalty may favor encoding its parent inside the subtype decoder. The broad detector's recall will fall despite good reconstruction. If the parent remains independently necessary across all subtypes, this absorption account weakens.

Use Figure 1 and §5.3 to build an exact example. Let x=p u+c v with binary parent p and child c≤p and orthogonal unit directions u,v. The paired code (p,c) uses E[p]+E[c] active units. An alternative (p−c,c) with decoders u and u+v reconstructs exactly with E[p] active units. This saves one active latent per child occurrence. Normalize decoder columns and rescale coefficients before comparing L1 costs, which differ from these active-count costs.

</details>

```python
x = p[:, None] * u + c[:, None] * v
ideal = stack_cols(p, c)
absorbed = stack_cols(p - c, c)
check_close(ideal @ rows(u, v), x)
check_close(absorbed @ rows(u, u + v), x)
for code, decoder in dictionaries:
    report_parent_contributions(code, decoder @ u, split_by=c)
```

**Try to break it** · Insert exceptions where the child occurs alone. The p−c code then needs a negative activation, violating the nonnegative constraint. Train fresh dictionaries at several exception rates and include a clean splitting example where multiple children partition the broad class.

**Hand in** · Submit a dashboard showing false negatives alongside top activations, parent-direction contributions and paired ablations. Pass by predicting which unit removal destroys the parent signal for each subtype in both exact constructions. State when learned dictionaries leave the distinction unresolved.

**Transfer** · Use scenes labeled vehicle and bicycle, then replace the parent with an independent attribute such as red. Distinguish ontology from incidental color correlation.

**Compute** · CPU, two-dimensional exact example followed by 32 features in 16 dimensions and five seeds. A local GPU extension tests first-letter examples on cached residual states.

<a id="6-4-first"></a>

### 6.4 · Transcoders and Attribution Graphs

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter6_sparse_feature_methods/instructions/pages/04_%5B6.4%5D_Transcoders_and_Attribution_Graphs.md) · [Current lesson](http://127.0.0.1:18505/?section=6.4&part=1) · [Follow with 8.7](#8-7-first) · optional · [Research anchor](https://arxiv.org/abs/2406.11944)

Background · [6.1](#6-1-first)

**When does a strong virtual connection between two transcoder features fail to transmit a finite edit? Predict a downstream threshold crossing before running the recipient.**

<details><summary>Forecast and intuition</summary>

I expect the encoder–decoder dot product to predict a preactivation change along an isolated linear residual path. It should overpredict a downstream loss when the recipient is already inactive. Failure before its gate would point to intervening computations or an incorrect site.

Equation 7 decomposes a contribution into an input-dependent activation and an input-invariant weight. Start with a two-feature residual toy. A sender edit δ changes recipient preactivation b by δ times w=e·d. The actual change after ReLU is max(0,b+δw)−max(0,b). With b=.2, w=2 and δ=−.3, the preactivation drops .6 but output falls only .2. Layer normalization and parallel routes can change even the preactivation calculation in a real stack.

</details>

```python
for sender, receiver in preregistered_edges:
    w = dot(sender.decoder, receiver.encoder)
    for delta in signed_doses:
        b = clean_pre[receiver]
        predicted = relu(b + delta * w) - relu(b)
        linear = replay(delta, isolate_residual=True)
        native = replay(delta, isolate_residual=False)
        compare_pre_and_post(linear, native, delta * w, predicted)
```

**Try to break it** · Construct an orthogonal sender and a sender with opposite sign. Match baseline recipient margins. Reintroduce normalization, attention and the transcoder skip route one at a time. Repeat in the native MLP using a fixed recipient reader.

**Hand in** · Submit a piecewise response plot and annotate all predicted threshold crossings before inspecting results. Pass by obtaining exact toy agreement and tracing the first discrepancy in each held-out real example to an observed boundary.

**Transfer** · For patch-to-word influence include the intervening attention weight and value/output maps explicitly. A same-position residual dot product cannot estimate transfer between positions.

**Compute** · CPU, sixteen paired features with signed doses. On 24 GB, train two small transcoders on streamed Pythia-70M activations and reserve fresh prompts for replay.

<a id="6-5-first"></a>

### 6.5 · Crosscoders and Model Diffing

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter6_sparse_feature_methods/instructions/pages/05_%5B6.5%5D_Crosscoders_and_Model_Diffing.md) · [Current lesson](http://127.0.0.1:18505/?section=6.5&part=1) · optional · [Research anchor](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html)

Background · [6.1](#6-1-first)

**Can a crosscoder report a new feature after an information-preserving rescaling of the original model? Build a null model whose functional equivalence you can certify.**

<details><summary>Forecast and intuition</summary>

A norm-ratio rule should label some rescaled but shared directions as exclusive. If correction to a common coordinate system leaves the same apparent exclusivity and paired output effects, investigate dictionary fragmentation or non-equivalent boundaries.

The crosscoder update's toy study compares shared and model-exclusive features under limited dictionary capacity. Add a controlled change of coordinates at an isolated interface. Let h′=Dh and W′=WD⁻¹ for invertible diagonal D. Then W′h′=Wh on every input. An exactly shared latent with decoder d in one model has decoder Dd in the other. Scaling its axis by ten produces a relative norm of 10/11 before correction, even though its readout effect is identical.

</details>

```python
D = diag([10, 1, 0.1])
h2, W2 = h @ D.T, W @ inv(D)
check_close(h @ W.T, h2 @ W2.T)
for width in widths:
    cc = fit_crosscoder(h, h2, width)
    for d1, d2 in cc.decoder_pairs():
        compare(norm_ratio(d1, d2), norm_ratio(d1, solve(D, d2)))
        compare(W @ d1, W2 @ d2)
```

**Try to break it** · Place the transform immediately before a linear readout, with no normalization between them. Include identity and orthogonal transformations, then introduce one truly new predictive signal. Track firing frequency, decoder direction and group reconstruction across seeds.

**Hand in** · Deliver an equivalence certificate plus a false-discovery table for exclusive-feature calls. Pass by detecting the exact ratio failure and showing which learned calls survive both coordinate correction and paired functional tests. Keep genuinely unknown correspondences unresolved.

**Transfer** · In a vision-language connector, compare matched patch states before and after a known basis transform. An unpaired base versus chat comparison lacks that certificate.

**Compute** · CPU, three-dimensional witness and 64-dimensional sparse mixtures. Optional 24 GB run with paired adapter checkpoints and cached inputs, one layer at a time.


<a id="stage-7"></a>

## Stage 7 · Circuits

<a id="1-4-1-first"></a>

### 1.4.1 · Indirect Object Identification

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/21_ioi/) · core · [Research anchor](https://arxiv.org/abs/2211.00593)

Background · [1.2](#1-2-first)

**Does a name-copy circuit implement a role rule, a frequency rule or a nearest-name heuristic?**

<details><summary>Forecast and intuition</summary>

On a conventional two-name prompt the correct role and the unique name can coincide. A third repeated but irrelevant name should expose frequency shortcuts. A real role rule must also survive counterbalancing the order and replacing names with unseen aliases.

Build a table of reference policies before generating any activations. Rows are scenes with explicit giver, recipient and observer. Columns are policies returning a name. If two columns coincide on the entire panel, no behavioral analysis on that panel distinguishes those policies. Maximize the number of distinct column pairs separated by a small, natural challenge set.

</details>

```python
candidates = render_transfer_events(names, orders)
outputs = policy_predictions(candidates, rules)
D = pairwise_disagreements(outputs)
chosen = greedy_cover(D, natural_only=True)
for example in heldout_variants(chosen):
    record_behavior_and_roles(model, example)
intervene_on_matched_role_counterfactuals()
```

**Try to break it** · Keep per-name token count, sentence acceptability and answer boundary stable. Compare an observer edit that preserves the correct answer with a role swap that changes it. Verify the output token is actually the name, including whitespace, before using a forced margin.

**Hand in** · Deliver a policy-by-item matrix and one circuit hypothesis that survives an unseen name set. Include uncertainty over distinct templates. A small curated panel supports a discrimination test, not a population frequency estimate.

**Transfer** · Construct paired drawings with three colored agents and an arrow. Hold the caption fixed while reversing the arrow. A color prior and a role computation now make different predictions.

**Compute** · CPU · First solve the combinatorial design without a model. Then use GPT-2 size or the Binding reader and four controlled templates.

<a id="1-4-2-first"></a>

### 1.4.2 · SAE Circuits

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/22_sae_circuits/) · optional · [Research anchor](https://arxiv.org/abs/2403.19647)

Background · [1.4.1](#1-4-1-first) · [1.3.3](#1-3-3-first)

**Can a sparse circuit recover the output only because the reconstruction error quietly supplies part of the answer?**

<details><summary>Forecast and intuition</summary>

A sparse graph can appear sufficient with the correct error vector present. If the behavior depends on what the dictionary omitted, exchanging only that residual should move the score even when the displayed nodes are frozen.

Write h=d(z)+e with a frozen downstream function f. Compare the four scores f(d(zᵢ)+eⱼ) for two matched items. The residual's effect conditional on z₀ equals F₀₁−F₀₀ and conditional on z₁ equals F₁₁−F₁₀. A difference between these effects is an interaction. Assigning a single context-free fraction to a node is then hazardous.

</details>

```python
features, error = decompose(tape)
for i, j in product(range(2), repeat=2):
    hybrid = decode(features[i]) + error[j]
    F[i, j] = downstream_margin(hybrid)
check_natural_diagonal(F, reference)
residual_differences = F[:,1] - F[:,0]
interaction = residual_differences[1] - residual_differences[0]
```

**Try to break it** · Use donors matched on topic and activation norm plus a random sparse subset with matched firing frequency. Freeze all remaining inputs into the readout in the toy case. In a transformer report which other paths were rerun.

**Hand in** · Submit a graph that visibly includes the error node and a table of all four states. Match both endpoints within tolerance and qualify claims about the hybrids' naturalness.

**Transfer** · On a visual feature circuit, repeat when a small object is present in only one donor. Check whether a residual channel reintroduces its evidence after a purported removal.

**Compute** · CPU · Use Features 02 hidden states. Optional GPU route caches one layer and tracks only the two answer logits on replay.

<a id="8-1-first"></a>

### 8.1 · Activation Patching Refresher

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/01_%5B8.1%5D_Activation_Patching_Refresher.md) · [Current lesson](http://127.0.0.1:18505/?section=8.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2309.16042)

Background · [1.4.1](#1-4-1-first)

**When a node strongly rescues a corruption but barely matters under a clean ablation, is a backup circuit necessary to explain the asymmetry?**

<details><summary>Forecast and intuition</summary>

I expect even a fixed additive model to look asymmetric after converting scores to probabilities. If asymmetry survives on the logit-margin scale under strictly additive planted paths, inspect the intervention implementation before proposing a backup mechanism.

Read Figure 2 and Table 1 with the metric and corruption columns visible. Freeze one donor pair. Cross clean versus donor values for a candidate route A with clean versus donor values for its complement B. Write mᵢⱼ for the correct-answer margin with 1 meaning clean. Denoising gain is m₁₀−m₀₀ and clean removal cost is m₁₁−m₀₁. Their difference vanishes under additivity. Margins (0,1,7,8) in order 00,10,01,11 give equal unit effects but probability gains near .231 and .00058 in binary classification.

</details>

```python
for pair in heldout:
    cache = paired_runs(pair)
    cells = {}
    for a, b in binary_factorial(2):
        out = run_partition(cache, route=a, complement=b)
        cells[a, b] = margin_and_probability(out)
    log(pair.uid, recovery(cells) - removal_cost(cells))
```

**Try to break it** · Verify that intact corners reproduce their source runs. Match token identities outside the intended edit and compare a random same-site partition. Add a toy redundant OR gate to show true interaction on the original output scale. Do not mix donors across cells.

**Hand in** · Submit both four-cell tables with uncertainty by template family. Pass by identifying the planted metric artifact and the interacting gate, then specifying a receiver-level test that could distinguish backup from another nonlinear interaction.

**Transfer** · In a two-stream image–caption model, cross the visual evidence with caption evidence. Keep the question and output vocabulary identical across all four cells.

**Compute** · CPU exact witness, then GPT-2 Small on 24 GB with 80 matched sentence pairs and only the selected boundary cached.

<a id="8-2-first"></a>

### 8.2 · Attribution Patching and EAP

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/02_%5B8.2%5D_Attribution_Patching_and_EAP.md) · [Current lesson](http://127.0.0.1:18505/?section=8.2&part=1) · core · [Research anchor](https://arxiv.org/abs/2403.17806)

Background · [1.4.1](#1-4-1-first)

**Can integrating gradients more accurately make an approximation converge to the wrong quantity for a single-edge intervention?**

<details><summary>Forecast and intuition</summary>

I expect quadrature error to shrink while a stable discrepancy remains when the sender and context change together. If an isolated one-edge path fails to reproduce its actual endpoint difference on a smooth toy, the numerical procedure is suspect.

Read Equation 3 for the embedding path used in EAP-IG. A gradient at interpolated inputs can reflect a moving background. For f(a,b)=ab, moving from (0,0) to (1,1) gives attribution ∫₀¹ t dt=.5 to a, oriented baseline to clean. Changing a alone with b fixed at 1 gives 1. Midpoint quadrature is exact for ab at every resolution. Repeat with ab². Now the midpoint approximation to the joint attribution is 1/3−1/(12n²) at n steps. The isolated effect remains 1. Reversing the direction reverses signs. In a real network an internal edge may also follow a curved trajectory along a straight input path.

</details>

```python
for steps in (2, 8, 32, 128):
    t = midpoints(steps)
    check_close(mean([s*s for s in t]), 1/3 - 1/(12*steps**2))
    jointly = mean([partial_a(s, s) for s in t])
    alone = mean([partial_a(s, 1) for s in t])
    compare(jointly, alone, f(1, 1) - f(0, 1))
for edge in fixed_candidates:
    contrast_embedding_path_with_isolated_edge(edge, heldout)
```

**Try to break it** · Repeat on an additive function, where both paths agree. Hold the output metric, endpoints and orientation fixed. In the network compare a path that directly interpolates one edge while all other sender inputs stay clean with the embedding-path estimate and exact patch.

**Hand in** · Deliver convergence curves with numerical and intervention discrepancies separated. Pass by recovering .5 and 1, identifying one stable edge-ranking disagreement or bounding its frequency, and measuring held-out circuit quality after selection.

**Transfer** · Use two factors representing image evidence and caption trust. Their product makes the value of one modality depend on the other, even with perfectly smooth computations.

**Compute** · CPU for the analytic functions. On 24 GB, use one small transformer, 12 preselected edges and sequential backward passes that release each graph immediately.

<a id="8-3-first"></a>

### 8.3 · AtP* from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/03_%5B8.3%5D_AtP_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=8.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2403.00745)

Background · [8.2](#8-2-first) · [8.1](#8-1-first)

**After AtP* identifies a shortlist, how many important components could still lie below the cutoff? Allocate a fixed number of exact patches to audit misses.**

<details><summary>Forecast and intuition</summary>

I expect the QK correction to reduce missed saturated attention sites. A lower miss rate on discovered examples alone would leave the claim untested. If a blind audit shows equally many misses at matched cost, the correction has failed this operational test.

Section 3.2 uses a subset-patching diagnostic. Build a separate finite-population audit with individually patched nodes. Fix the prompt panel, score threshold and list first. Among N discarded nodes with M large true effects, drawing n without replacement misses every one with probability choose(N−M,n)/choose(N,n). For N=100 and n=30 with zero observed misses, M=8 still gives about .0507 but M=9 gives .0342. A one-sided 95% upper limit is eight, conditional on this panel.

</details>

```python
discarded = candidates - selected
sample = uniform_without_replacement(discarded, n, seed)
hits = sum(abs(exact_effect(j, panel)) >= tau for j in sample)
N = len(discarded)
tail = [hypergeom_cdf(hits, N, m, n) for m in range(N + 1)]
upper = max(m for m, prob in enumerate(tail) if prob >= 0.05)
report(hits, upper, threshold=tau)
```

**Try to break it** · Plant both a saturated attention route and canceling gradient paths. Compare vanilla, QK-corrected and GradDrop rankings. Keep sampling independent of scores within the discarded set. Use separate prompt families to assess sensitivity to the fixed panel.

**Hand in** · Submit an audit memo with upper limits, computation counts and an explicit residual-risk statement. Pass by reproducing the eight-node bound and validating empirical coverage through repeated draws on a fully enumerated toy population.

**Transfer** · For a visual encoder, sample from missed spatial regions as a separate prespecified stratum. If allocating unequal sample fractions, combine stratum-specific bounds with a joint error budget.

**Compute** · CPU enumeration of 100 nodes. On 24 GB, cache one tiny model's activations and run exact patches in small batches.

<a id="8-4-first"></a>

### 8.4 · ACDC and Circuit Metrics

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/04_%5B8.4%5D_ACDC_and_Circuit_Metrics.md) · [Current lesson](http://127.0.0.1:18505/?section=8.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2304.14997)

Background · [1.2](#1-2-first) · [8.1](#8-1-first) · [8.2](#8-2-first)

**What if an apparently faithful circuit silently drops every example requiring a rare syntactic route? Compare a mean-divergence pruning budget with a worst-family constraint.**

<details><summary>Forecast and intuition</summary>

Mean-only pruning may sacrifice a rare family while preserving the common one. If both policies retain the same routes even under severe imbalance, test whether the rare route was already necessary on the majority or whether the baseline masks its effect.

Algorithm 1 compares the incremental KL cost of each deletion. Imagine 99 examples with zero cost and one with a cost of 2 nats. The mean is .02. An illustrative threshold of .03 accepts the deletion, even though a family consisting of that one case would reject it. Also distinguish per-deletion cost from cumulative divergence of the final graph. Multiple individually cheap deletions can exhaust a global budget.

</details>

```python
for order in fixed_orders:
    graph = full.copy()
    for edge in order:
        trial = remove(graph, edge, donor_cache)
        costs = per_family_kl(full, trial, validation)
        if max(costs.values()) <= budget:
            graph = trial
    evaluate_by_family(graph, sealed_test, count_edges=True)
```

**Try to break it** · Build two independent planted routes with unequal usage. Equalize family frequencies, reverse deletion order and compare equal-size random graphs. Match graph size when comparing policies or plot the full trade-off. Keep validation families separate from final prompts.

**Hand in** · Deliver a table of mean, worst-family and full-model task quality. Pass by recovering the rare-route failure in the constructed example, reporting uninformative small-family intervals and distinguishing faithful imitation of a wrong answer from correctness.

**Transfer** · Split visual grounding by whether the answer requires text recognition, geometry or both. A rare optical-character path could disappear under an aggregate objective even if its users rely entirely on it.

**Compute** · CPU, two small routing graphs and exhaustive subsets. On 24 GB, choose at most 40 candidate edges in a frozen model, cache donors once and stream examples.

<a id="8-5-first"></a>

### 8.5 · Causal Scrubbing

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/05_%5B8.5%5D_Causal_Scrubbing.md) · [Current lesson](http://127.0.0.1:18505/?section=8.5&part=1) · optional · [Research anchor](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing)

Background · [1.2](#1-2-first) · [8.4](#8-4-first)

**Can a false causal-scrubbing hypothesis pass every proposed swap simply because the data offer no discriminating donors?**

<details><summary>Forecast and intuition</summary>

I expect a perfectly correlated nuisance to pass on the discovery distribution. Adding a crossed source of donors should separate it from the real mechanism. If the planted false hypothesis survives many valid discriminating swaps, inspect the correspondence and intervention implementation.

Use §7 of the causal scrubbing post to distinguish passing a test from being testable. In a toy classifier the output depends only on shape. Discovery examples are red squares and blue circles. A shape-preserving donor rule and a color-preserving one induce identical partitions. Add red circles and blue squares. Under equal frequencies and independent donor draws with replacement, a color-preserving swap changes shape with probability one half. In the single-route classifier this now flips half the answers.

</details>

```python
for panel in (confounded, crossed):
    for rule in (same_shape, same_color, same_id):
        for x in panel:
            donors = [d for d in panel if rule(d, x)]
            contrast = mean([d.shape != x.shape for d in donors])
            scores = [scrub_single_route(x, d) for d in donors]
            save(x.uid, len(donors), contrast, mean(scores))
```

**Try to break it** · Include a strict identity rule that always preserves performance, a random donor rule and a deliberately inappropriate swap that changes the intended variable. Track self-donor mass and distinct eligible donors. Preserve shared ancestors explicitly when moving beyond the single-route toy.

**Hand in** · Submit equivalence-class diagrams and per-rule failure rates on both panels. Pass by deriving the 50% crossed-panel failure, reproducing it by enumeration and labeling the identity rule uninformative. Describe how excluding self-donors changes the target distribution.

**Transfer** · In multimodal tasks, cross the noun in a caption with the visible object. Specify which conflicting pairs are valid hypotheses about behavior and which the evaluation excludes by construction.

**Compute** · CPU, four scene classes with repeated identities and exhaustive swaps. Extend to cached small-model induction states on 24 GB using strict donor bookkeeping.

<a id="8-6-first"></a>

### 8.6 · Sparse Feature Circuits and SHIFT

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/06_%5B8.6%5D_Sparse_Feature_Circuits_and_SHIFT.md) · [Current lesson](http://127.0.0.1:18505/?section=8.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2403.19647)

Background · [6.1](#6-1-first) · [8.2](#8-2-first)

**Does removing a seemingly spurious sparse feature eliminate reliance on the cue, or move its influence into an unexamined reconstruction error?**

<details><summary>Forecast and intuition</summary>

On a synthetic biography classifier, trimming a named cue may improve pooled accuracy while correlated proxies and residual errors retain substantial influence. A negligible paired cue effect across independent nuisance reversals with stable target accuracy would weaken this concern.

Read the error-node comparison in Figure 3 alongside SHIFT in §4. Use a linear probe on h=Dz+e. Its margin is wᵀDz+wᵀe+b. If a cue contributes 1.5 through a named feature and .8 through error, deleting that feature while preserving e removes 1.5 and leaves .8. Replacing the whole activation by a reconstructed version with the feature removed would also delete the error and confound the estimate.

</details>

```python
for h in paired_heldout:
    z = encode(h)
    err = h - decode(z)
    trimmed = remove_selected(z, frozen_ids)
    native = decode(trimmed) + err
    compare(probe(h), probe(native), probe(decode(trimmed)))
    log_error_margin(dot(w, err))
```

**Try to break it** · Use fictional occupational clues with independently controlled names, explicit pronouns and textual style. Reverse each cue separately. Match random features for prevalence and intervention norm. Recompute the classifier output from the unchanged activation as an identity check. Keep invalid or ambiguous labels visible.

**Hand in** · Submit a signed margin ledger, worst-cell accuracy and paired cue-flip rate. Pass by reconciling all linear terms exactly and explaining whether the selected edit generalizes to a new style. Avoid inferring personal identity from proxy labels.

**Transfer** · Create a synthetic uniform-color shortcut in object photos. Recolor only the background, then test whether the same trim harms genuine object evidence on new textures.

**Compute** · CPU, 2,000 generated vectors and a linear readout. On 24 GB, use a small frozen model, cached activations and one dictionary with error vectors retained.

<a id="8-7-first"></a>

### 8.7 · Circuit Tracing with Attribution Graphs

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/07_%5B8.7%5D_Circuit_Tracing_with_Attribution_Graphs.md) · [Current lesson](http://127.0.0.1:18505/?section=8.7&part=1) · optional · [Research anchor](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

Background · [1.4.2](#1-4-2-first) · [6.4](#6-4-first) · [8.2](#8-2-first)

**How large is the neighborhood in which a local attribution graph can predict interventions? Measure failure as a function of distance from its construction prompt.**

<details><summary>Forecast and intuition</summary>

A graph can match unedited logits perfectly yet predict the wrong intervention slope. I expect larger discrepancies when an edit changes attention routes. If allowing attention to update leaves the gap intact, inspect normalization, feature thresholds and reconstruction error.

The Local Replacement Model freezes attention patterns and normalization denominators, and adds a clean-prompt correction for MLP reconstruction error. These ensure agreement at the reference input. For f(x)=x² and a surrogate g(x)=x+e corrected at x=1, e is zero. At 1+.1 the true change is .21 and the surrogate change .1. Dividing by dose exposes the slope difference even as both absolute errors tend to zero.

</details>

```python
graph = build_local_graph(clean)
check_close(graph.logits(), model(clean))
for dose in signed_geometric_grid:
    delta = direction * dose
    real = native_intervention(clean, delta)
    frozen = replay(graph, delta, update_attention=False)
    flexible = replay(graph, delta, update_attention=True)
    compare_changes(real, frozen, flexible, reference=model(clean))
```

**Try to break it** · Never refit error corrections on the edited prompt. Use both dose signs and matched random directions. Reintroduce one frozen operation at a time and then jointly. Separate changes caused by graph pruning from those already present in the full replacement.

**Hand in** · Deliver slope errors and sign agreement across doses, including a declared smallest reliably measured effect. Pass by reproducing the quadratic example and identifying a held-out radius where the graph meets a predeclared error tolerance, or reporting no such radius.

**Transfer** · For image-conditioned answers, inject a patch-value change separately from a query change that redirects attention. The second probes a route deliberately missing from a fixed-attention explanation.

**Compute** · CPU with a two-layer synthetic replacement. On 24 GB, reuse one transcoder from 6.4 and cache a single prompt, local graph and error vectors at a time.

<a id="8-8-first"></a>

### 8.8 · Benchmarking Circuit Discovery on Compiled Transformers

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter8_automated_circuits/instructions/pages/08_%5B8.8%5D_Benchmarking_Circuit_Discovery_on_Compiled_Transformers.md) · [Current lesson](http://127.0.0.1:18505/?section=8.8&part=1) · optional · [Research anchor](https://arxiv.org/abs/2301.05062)

Background · [8.2](#8-2-first) · [8.3](#8-3-first) · [8.4](#8-4-first)

**How much of a circuit-discovery benchmark measures alignment with the compiler's chosen basis? Change coordinates without changing a single program output.**

<details><summary>Forecast and intuition</summary>

A head-level intervention properly transported through a basis change should agree exactly. Single-neuron rankings may change sharply. If whole-head effects also move, first check whether the transformed implementation actually preserves every function used by the benchmark.

Read Tracr Figures 2 and 4 and its compression study in §5. Add an exact invertible adapter pair around a linear interface of a compiled counting program. For column state h and readout W, use h′=Qh and W′=WQᵀ for orthogonal Q. A meaningful original projector P becomes QPQᵀ. A coordinate ablation in the new basis generally edits a different variable. This witness changes representation without relying on learned compression or approximate equivalence.

</details>

```python
Q = random_orthogonal(width)
rotated = wrap_linear_interface(program, Q, Q.T)
for x in all_short_inputs:
    check_close(program(x), rotated(x))
    old = run_with_projector(program, x, P)
    new = run_with_projector(rotated, x, Q @ P @ Q.T)
    check_close(old, new)
    compare_with_coordinate_ablation(rotated, x)
```

**Try to break it** · Include permutations as relabeling controls and a missing inverse as a known fault. Do not commute an arbitrary rotation through elementwise gates or layer normalization. Compare program-level nodes, original head boundaries and coordinate interventions separately.

**Hand in** · Deliver exact program-output tests and precision–recall curves under two ground-truth conventions. Pass by catching the faulty inverse and explaining why a drop under coordinate labels alone cannot decide whether a method found the right computation.

**Transfer** · Compile a count of red patches in a symbolic image grid followed by a caption choice. Test whether the same transport preserves interventions from patch count to answer.

**Compute** · CPU, alphabet size three, lengths one through five and width at most 32. Use a hand-compiled prefix counter if Tracr is unavailable. Larger learned models lack the exact program oracle.


<a id="stage-8"></a>

## Stage 8 · Reading activations

<a id="1-3-4-first"></a>

### 1.3.4 · Activation Oracles

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/14_activation_oracles/) · optional · [Research anchor](https://alignment.anthropic.com/2025/activation-oracles/)

Background · [1.2](#1-2-first)

**Can an activation oracle infer which image property was used when the text already makes one explanation likely?**

<details><summary>Forecast and intuition</summary>

Cross a neutral question with two pictures and a misleading contextual prior. A context-only reader may answer easy cells perfectly. An oracle that uses privileged visual information should distinguish the conflicting pairs in the correct direction.

Suppose 80% of scenes follow the stated prior. Repeating the prior gives .8 marginal accuracy but zero on conflicts. Balance the four combinations of true visual state and textual cue. Score both correctness on the conflict cells and paired flips in response to switching the actual visual state. Flipping indiscriminately can satisfy a change metric while giving wrong answers.

</details>

```python
for truth, cue in product([0,1], repeat=2):
    text = fixed_question(cue)
    state = hidden(picture(truth), text)
    answers[truth, cue] = explain(state, question)
    controls[truth, cue] = explain(no_state, question)
blind_score_against_visible_truth(answers)
compare_consistency_under_state_swap(answers)
```

**Try to break it** · Include original prompt access for the text-only baseline when the oracle sees it too. Preserve length, layer and state norm. A zero-state replacement alone can be far off distribution. Compare with an in-distribution wrong-image state.

**Hand in** · Submit the four cells, a blind grading rubric and two matched failures. A reader changing its explanation still needs an independent causal test before you claim the source model used that property.

**Transfer** · Connect to L16, L19 and L26. Score reconstruction dependence and human-verifiable factuality separately for the same sentence.

**Compute** · CPU · Start with a synthetic text generator that follows the cue. A small frozen verbalizer on cached states is optional. Recheck exact interface compatibility before allocating GPU time.

<a id="7-1-first"></a>

### 7.1 · Logit Lens, Tuned Lens and Patchscopes

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/01_%5B7.1%5D_Logit_Lens_Tuned_Lens_and_Patchscopes.md) · [Current lesson](http://127.0.0.1:18505/?section=7.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2401.06102)

Background · [1.2](#1-2-first)

**When a patched state yields the correct capital, did the state already specify the answer or did the receiving prompt perform the lookup? Force two receiver rules to disagree.**

<details><summary>Forecast and intuition</summary>

I expect an early entity state to support different completions under different receiving rules. If the decoded value stays fixed despite receivers that reliably apply conflicting rules to clean inputs, the entity-only account weakens.

Use the source, transformation and destination decomposition of Patchscopes Figure 1. Teach a tiny decoder two invented maps from the same country symbols to different capitals. Independently vary which rule the source requests and which the receiver demonstrates. On trials where the maps disagree, a state specifying the entity alone should allow the receiver's rule to choose. A state encoding a final answer might override it. The distinction depends on the receiver's ability to use each code.

</details>

```python
for entity in heldout_countries:
    for src_rule, dst_rule in paired_rules:
        h = capture(source(entity, src_rule), site)
        dst = receiver(dst_rule, placeholder)
        out = patch(dst, target_site, h)
        compare(out, maps[src_rule][entity], maps[dst_rule][entity])
        record_clean_receiver(dst_rule, entity)
```

**Try to break it** · Balance mapping frequencies and use token-matched invented names. Include wrong-entity donors, identical-state restoration and a receiver that simply echoes the injected entity. Choose the source layer and receiver demonstrations on different countries from the test set.

**Hand in** · Submit a two-rule response matrix, disagreement-only accuracy and an explicit state of evidence for entity, answer or unresolved mixture. Pass by separating two planted encodings and identifying when receiver failure makes the test uninterpretable.

**Transfer** · Patch a visual region into prompts asking for material versus color. Check whether each receiver can answer from a clean region before concluding that either property was missing.

**Compute** · CPU, two small lookup tables and a deterministic reader. On 24 GB, use a small decoder with in-context maps, paired cached states and one destination layer per comparison.

<a id="7-2-first"></a>

### 7.2 · Feature Verbalizers

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/02_%5B7.2%5D_Feature_Verbalizers.md) · [Current lesson](http://127.0.0.1:18505/?section=7.2&part=1) · optional · [Research anchor](https://openai.com/index/language-models-can-explain-neurons-in-language-models/)

Background · [1.3.3](#1-3-3-first)

**Can a compelling verbal description earn a high activation-prediction score while getting the feature's logic wrong? Construct the smallest challenge set that separates the stories.**

<details><summary>Forecast and intuition</summary>

A label such as “outdoor scenes” should score well for a “green texture” detector on a collection dominated by parks and offices. When background and color are crossed, the richer explanation should beat the shortcut. If both remain tied, the proposed contrast is inadequate.

The post's discussion of iterating on explanations motivates counterexample search. Create a planted detector with two binary factors. Suppose green agrees with outdoors on 95% of discovery scenes. A simulator that follows outdoors alone attains 95% accuracy for a green detector, yet predicts every disagreement incorrectly. In an evenly crossed test its accuracy falls to 50%. Score calibration as well as predictions. A probabilistic simulator pays squared error (p−y)² on each binary target.

</details>

```python
labels = propose(top_examples, matched_low_examples)
pred = independent_simulator(labels, discovery_pool)
challenge = high_disagreement(pred, budget=12)
labels = revise_once(labels, measure(challenge))
freeze(labels)
for grid in (natural_test, balanced_test, unseen_styles):
    score_by_cell(independent_simulator(labels, grid), measure(grid))
```

**Try to break it** · Reserve disjoint scene identities and a private renderer seed before revision. Compare a frozen template explanation with an independent simulator and a human-readable truth table. Test whether the explanation predicts graded responses as intensity varies. Do not select the final test by disagreement.

**Hand in** · Submit both original and revised claims with their expected failures, cellwise scores and a counterexample gallery. Pass by finding a case where natural and balanced evaluations reverse the preferred explanation or by proving why a proposed challenge fails to distinguish them.

**Transfer** · Transpose the design to caption neurons. Cross grammatical role with punctuation and match word identity. A strong visual or linguistic correlate can be equally persuasive on a biased sample.

**Compute** · CPU, generated color grids and a known detector. Optional 24 GB run with cached image features and a local small instruction model for proposals.

<a id="7-3-first"></a>

### 7.3 · Mini Activation Oracles

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/03_%5B7.3%5D_Mini_Activation_Oracles.md) · [Current lesson](http://127.0.0.1:18505/?section=7.3&part=1) · optional · [Research anchor](https://alignment.anthropic.com/2025/activation-oracles/)

Background · [1.2](#1-2-first) · [0.3](#0-3-first)

**Is an activation oracle reading the requested property, or does it produce a plausible answer whenever a familiar activation is supplied? Use the same state to demand incompatible answers.**

<details><summary>Forecast and intuition</summary>

I expect high ordinary accuracy to hide weak question sensitivity when two attributes usually agree. Improvement on discordant pairs after balancing training would support that explanation. Failure with an exact symbolic state would point to the reader itself.

Start from the linked oracle's classification task and its discussion of generalization. Encode two independent bits for striped and tilted. Ask yes/no questions about each, their negations and their conjunction. The same hidden state must support different replies. A deterministic question-independent reader cannot get both simple questions right on any discordant item. A prompt-only predictor can exploit class imbalance, so evaluate each question on a balanced field-specific split.

</details>

```python
for scene in heldout_scenes:
    h = encode(scene)
    answers = {q: oracle(h, q) for q in question_set}
    truths = {q: evaluate(scene, q) for q in question_set}
    log_exact_vector(answers, truths)
    twin = match(scene, toggle='striped', keep='tilted')
    audit_selective_changes(answers, oracle_all(encode(twin)))
```

**Try to break it** · Hold out paraphrase families and scene identities together. Swap activations while keeping question text fixed. Include a truthful symbolic state, a question-blind head and a perfectly consistent but systematically inverted reader. Recompute the conjunction from ground truth after every swap.

**Hand in** · Deliver exact-vector accuracy, contradiction frequency and a paired estimate of correct changes on one-attribute swaps. Pass by catching the inverted reader despite perfect consistency and reporting uncertainty by scene. Separate decoder access from the subject model's own use of a feature.

**Transfer** · Add questions about sound pitch and visual tilt on synchronized synthetic clips. Test whether switching the requested modality changes the answer without changing the fused state.

**Compute** · CPU with two-bit states and a small MLP reader over question IDs. On 24 GB, freeze a compact encoder and train only a question-conditioned adapter.

<a id="7-4-first"></a>

### 7.4 · Mini Natural Language Autoencoders

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/04_%5B7.4%5D_Mini_Natural_Language_Autoencoders.md) · [Current lesson](http://127.0.0.1:18505/?section=7.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2611.19507)

Background · [1.2](#1-2-first) · [7.1](#7-1-first)

**Does the sentence in a natural language autoencoder carry its information through ordinary meaning, or through punctuation and other conventions shared only with its decoder?**

<details><summary>Forecast and intuition</summary>

A decoder trained jointly with a verbalizer may lose substantial reconstruction accuracy after meaning-preserving canonicalization. If an independent reader and the original decoder both recover the same attributes across paraphrases, evidence for a private code weakens.

Contrast reconstruction with the auditing tasks in §3.1 and the multi-input recipe in Figure 3. Build a controlled message set with a literal shape name and eight independently selectable punctuation patterns. Eight equally usable variants can carry at most log₂8=3 extra bits, enough for a hidden color index. A decoder might reconstruct color perfectly while people reading the literal description recover only shape. This is a capacity argument. Demonstrate actual use separately.

</details>

```python
for h, labels in unseen:
    msg = verbalize(h)
    for transform in (identity, canonicalize, human_paraphrase, wrong_shape):
        text = transform(msg)
        h_hat = reconstruct(text)
        log(norm2(h - h_hat), read_attributes(h_hat), read_text(text))
    evaluate_frozen_downstream(h, h_hat_from(msg))
```

**Try to break it** · Match token counts when possible and include punctuation changes seen during training. Have independent raters verify content preservation. A drop under every unfamiliar paraphrase may reflect decoder distribution shift. Train a second reader on canonical text and test new objects.

**Hand in** · Submit per-attribute recovery and downstream changes alongside fraction of variance explained. Pass by distinguishing an intentionally coded message from a literal one and bounding the residual information carried by enumerated equivalent strings.

**Transfer** · Compare verbal descriptions of audio timbre with reconstructions of the audio encoder state. Ask whether recording-device identity survives despite never being described in plain language.

**Compute** · CPU, eight colors and four shapes with a deterministic code. On 24 GB, cache one layer and train compact verbalizer and reconstructor modules sequentially.

<a id="7-5-first"></a>

### 7.5 · Predictive Concept Decoders

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/05_%5B7.5%5D_Predictive_Concept_Decoders.md) · [Current lesson](http://127.0.0.1:18505/?section=7.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2512.15712)

Background · [1.2](#1-2-first) · [6.1](#6-1-first)

**If a predictive concept decoder exposes a sparse list of named concepts, how much of its answer can be reconstructed from their identities alone?**

<details><summary>Forecast and intuition</summary>

I expect activity magnitudes to convey information beyond the support set. If support-only and full decoders perform alike after independent refitting, the extra channel is unnecessary for that task. A drop after a single unfamiliar intervention is weaker evidence.

Figure 2 and §3.1 show the sparse representation being re-embedded for prediction. Two states can have the same active concepts yet encode opposite answers. For example, the positive vectors (3,1) and (1,3) share support and norm. A reader comparing coordinates is perfect on a balanced pair, whereas a reader seeing the unordered support gets half right. Ranked identities provide another channel. Measure that channel separately.

</details>

```python
codes = freeze_encoder(training_and_heldout)
for view in (unordered_ids, ranked_ids, quantized_weights, full_weights):
    train_x, test_x = split_by_scene(view(codes))
    reader = fit_equal_budget(train_x, train_targets)
    report(view, score(reader, test_x, test_targets))
for group in matched_support_groups(test_codes):
    test_swap_of_weights_within(group, frozen_decoder)
```

**Try to break it** · Remove position, ordering and padding leaks from unordered IDs. Use a constant-norm witness and a second case where support alone suffices. Swap weights only between matching supports and matched positions. Report what fraction of examples admit such matches.

**Hand in** · Deliver a support-versus-value performance curve and a blinded recovery test for both planted mechanisms. Pass by identifying the rank channel and distinguishing prediction of a decoder's answers from causal control of the original model.

**Transfer** · For patch concepts, compare the same detected object types at different locations. A spatial ordering code may carry left versus right even when every concept name remains unchanged.

**Compute** · CPU, sparse vectors of width 64 with four active entries and small refitted readers. For a 24 GB extension store top values and IDs on disk without retaining dense activations.

<a id="7-6-first"></a>

### 7.6 · Automated Interpretability Agents

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter7_activation_to_language/instructions/pages/06_%5B7.6%5D_Automated_Interpretability_Agents.md) · [Current lesson](http://127.0.0.1:18505/?section=7.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2404.14394)

Background · [7.2](#7-2-first) · [6.3](#6-3-first)

**Does an interpretability agent spend its experiment budget attempting to disprove its preferred explanation? Compare its query choices with a small optimal experiment-design baseline.**

<details><summary>Forecast and intuition</summary>

A free-form agent may repeatedly request vivid positives where all candidate rules agree. A disagreement-guided policy should win when the true rule is among the candidates. If a budget-matched random policy matches it on discriminating cases, examine redundant queries or a misspecified candidate set.

Use MAIA Figure 2 and §4.4 to design a finite experiment space. Offer six deterministic shape detectors as rival hypotheses. Under a uniform prior and noiseless binary readout, an experiment separating three from three gives one bit of information. A unanimous positive gives zero. Maximizing expected information gain is a one-step greedy policy. It can miss a better sequence of experiments. With uncertain measurements use expected reduction in posterior entropy after marginalizing the readout noise.

</details>

```python
belief = uniform(hypotheses)
for step in range(6):
    choices = unused_scenes(transcript)
    chosen = agent_choose(choices, transcript)
    oracle = argmax(choices, key=lambda x: information_gain(belief, x))
    y = evaluate_private_detector(chosen)
    log_gap(belief, chosen, oracle)
    if predictive_probability(belief, chosen, y) == 0:
        record_rejection(chosen, y)
        break
    belief = update(belief, chosen, y)
    transcript.append((chosen, y))
```

**Try to break it** · Hide the test generator and restrict tools to choosing a scene and reading a scalar. Compare with random, one-shot and maximum-information policies on identical targets. Test a two-query budget with prior weights (5,4,3,2,1,1) and yes sets {0,4,5}, {0,1,5}, {0,1,3,4}. Starting with the first gives .989 bits immediately, then 1.805 total with optimal continuation. Starting with the second gives .954 then 1.936 total. Include an absent seventh rule and a noisy readout where confident elimination can fail.

**Hand in** · Submit a query-by-query ledger and held-out predictions before seeing hidden responses. Pass by explaining one wasted query numerically and detecting an out-of-family target through poor predictive fit. Permit an explicit unresolved verdict.

**Transfer** · Give the agent both images and captions. Offer paired edits that change only one modality to distinguish a detector for red pixels from a reader of the word red.

**Compute** · CPU, exhaustive binary scenes and six evaluations per detector. On 24 GB, run a small local instruction model with a fixed token budget. Store proposed actions as data and evaluate through a fixed allowlist.


<a id="stage-9"></a>

## Stage 9 · Geometry

<a id="1-3-1-first"></a>

### 1.3.1 · Linear Probes

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/11_probing/) · core · [Research anchor](https://arxiv.org/abs/1909.03368)

Background · [1.2](#1-2-first)

**How much of a linearly decodable property is inherited from repeated identities? Make a probe generalize to unseen entities and unseen templates.**

<details><summary>Forecast and intuition</summary>

A probe can memorize an arbitrary label for each name when the same names occur on both sides of a random split. A held-out-name test should erase that advantage. If it persists, inspect token fragments, example generation order and background cues.

Use a one-hot vector for identity concatenated with a weak task signal. With independent fair labels by identity, one observed example per identity suffices for an unregularized lookup. On a new identity the label is conditionally independent of training labels once the true signal is removed. Expected accuracy is 1/2 for balanced populations. Draw one fair label per identity and reuse it on every occurrence. For a count-preserving alternative, shuffle labels across identities as whole units. A shuffle among copies of one identity leaves its label unchanged.

</details>

```python
X = concatenate(name_features, content_features)
for split in [row_split, name_split, crossed_split]:
    train, dev, test = split(records)
    scale = fit_scaler(X[train])
    C = choose_penalty(X, labels, train, dev, scale)
    score = fit_and_test(X, labels, train, test, scale, C)
    repeat_for_frozen_identity_nulls(split, score)
```

**Try to break it** · Assert disjoint entity and template IDs on the double holdout. Fit normalization and any dimension reduction strictly inside training. Compare with input tokens and length alone. A label shuffle across rows destroys the shortcut you want to detect.

**Hand in** · Turn in the generalization gap under all three splits and the identity-only baseline. Explain why perfectly decodable information might still be behaviorally unused.

**Transfer** · Apply the split to images with multiple captions and plausible near-duplicate crops. Compare source-image grouping and photographer grouping when metadata permits.

**Compute** · CPU · Simulated identity features and a linear readout. Optional 24 GB extraction at one VLM boundary saved as compressed per-image vectors.

<a id="11-1-first"></a>

### 11.1 · PCA, SVD and Geometry Controls

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/01_%5B11.1%5D_PCA_SVD_and_Geometry_Controls.md) · [Current lesson](http://127.0.0.1:18505/?section=11.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2603.14610)

Background · [1.3.1](#1-3-1-first)

**Can the highest-variance direction in a representation encode a meaningful distinction to which the deployed classifier is exactly blind? Compare a classifier's nullspace with the data's principal axes.**

<details><summary>Forecast and intuition</summary>

A nuisance with ten times the signal's standard deviation should dominate PCA even when it cannot change the logits. A reproducible logit effect from an exact nullspace edit would falsify the stated interface or reveal another path.

Follow the classifier-head SVD in SING §3.2. For linear logits Wh+b, every vector in ker(W) is invisible. Stack orthonormal right singular vectors with nonzero singular values as columns V. Then P=I−VVᵀ projects onto the nullspace. If h=(10u,v) for independent centered unit-variance variables and W=(0,1), the first principal axis explains 100/101 of the variance and lies entirely inside that nullspace. A separate reader can still recover u.

</details>

```python
U, s, Vt = svd(W, full_matrices=True)
V = Vt[:numerical_rank(s)].T
P = eye(W.shape[1]) - V @ V.T
for d in principal_axes(train_h):
    log(norm(P @ d), norm(W @ d))
delta = P @ contrast_direction(train_h)
check_close(logits(test_h + delta), logits(test_h))
```

**Try to break it** · Compare an equal-norm row-space direction and a head with full column rank. Distinguish exact logit invariance from a shared offset preserving only softmax probabilities. Check whether translated states remain near natural data before assigning semantic meaning.

**Hand in** · Deliver the singular spectrum, variance fractions and held-out change in an independent attribute reader. Pass by deriving the 100/101 witness and showing why a head with full column rank rules out a nontrivial exact logit nullspace at this boundary.

**Transfer** · For object classification, test whether weather is decodable inside the classifier's nullspace while a separate caption head still uses it. Keep the two heads' preprocessing identical.

**Compute** · CPU float64, 256 examples and 32 coordinates. A local extension needs only cached penultimate features, the final linear head and independently labeled attributes.

<a id="11-2-first"></a>

### 11.2 · CCA, SVCCA and Representation Alignment · parts 1–2

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/02_%5B11.2%5D_CCA_SVCCA_and_Representation_Alignment.md) · [Current lesson](http://127.0.0.1:18505/?section=11.2&part=1) · core · [Research anchor](https://arxiv.org/abs/1706.05806)

Background · [1.4.1](#1-4-1-first) · [11.1](#11-1-first)

**Can SVCCA discard the only direction needed for downstream transfer while preserving almost all the variance? Build a case where its diagnostic looks excellent.**

<details><summary>Forecast and intuition</summary>

I expect high similarity when two layers share large nuisance directions even if a 99% cutoff removes the label. If a reader still recovers a balanced independent label from the retained coordinates on fresh data, investigate leakage or finite-sample correlations.

The paper's first step retains high-variance singular directions before canonical correlation. Take independent balanced signs u,v and representations X=(10u,v), Y=(10u,−v). Their largest components explain 100/101 of variance. Squaring the singular values as in the course code keeps one direction at a 99% threshold. Appendix A of Raghu et al. literally sums their magnitudes, yielding 10/11 and keeping both. The retained leading correlation is one in either case. Yet the downstream reader of Y's second coordinate needs the discarded sign. No function of u predicts v above chance in this population. Using all directions with a fitted sign correction restores exact transfer on the crossed training design. A positive ridge penalty may shrink the values even when the predicted signs are perfect.

</details>

```python
for keep, power in product((0.95, 0.99, 1.0), (1, 2)):
    A, B = fit_svd_bases(X_train, Y_train, keep, singular_value_power=power)
    cca = fit_cca(X_train @ A, Y_train @ B)
    mapping = fit_ridge(X_train @ A, Y_train)
    report(test_correlations(cca, X_test @ A, Y_test @ B))
    evaluate_frozen_reader(mapping(X_test @ A), Y_test)
```

**Try to break it** · On the second visit compare aligned transfer trained only on u=v with transfer trained on all four sign pairs. Neither variance convention identifies the unseen pairing without support. For the initial test use a fully crossed sign design, shuffle training pairs, and refit every transform inside the training split. Repeat with dimensions approaching sample count. Canonical correlations computed on training pairs can become spuriously perfect. Select ridge regularization on separate examples.

**Hand in** · Submit a retained-variance sweep with held-out similarity and target-label transfer. Pass by reproducing the exact high-correlation failure and identifying whether any empirical loss occurs at truncation, alignment or downstream decoding.

**Transfer** · In image–caption alignment, preserve scene category while varying object counts. Test a count-sensitive reader after mapping and compare with category retrieval.

**Compute** · CPU, exhaustive signs and 512 synthetic pairs. Optional 24 GB extension caches a single position per example from two layers and fits all maps offline.

### 11.2 · CCA, SVCCA and Representation Alignment · from part 3

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/02_%5B11.2%5D_CCA_SVCCA_and_Representation_Alignment.md) · [Current lesson](http://127.0.0.1:18505/?section=11.2&part=4) · optional · [Research anchor](https://arxiv.org/abs/1706.05806)

Return to the [first visit](#11-2-first). Finish the remaining parts of the original lesson, then defend the proposal on an unseen case.

<a id="11-3-first"></a>

### 11.3 · Causal Abstraction and Distributed Alignment Search

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/03_%5B11.3%5D_Causal_Abstraction_and_Distributed_Alignment_Search.md) · [Current lesson](http://127.0.0.1:18505/?section=11.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2303.02536)

Background · [1.4.1](#1-4-1-first) · [1.3.1](#1-3-1-first) · [11.1](#11-1-first)

**Do two successful single-variable alignments compose into a coherent joint intervention? Test whether swapping independent variables in opposite orders changes the result.**

<details><summary>Forecast and intuition</summary>

Separate searches can select overlapping subspaces that score well on correlated examples. I expect order effects on crossed donors. If independent targets disagree even for a hand-coded disjoint representation, inspect the target equations before fitting another alignment.

Use the distributed interventions in §§3.4–3.5. A projector swap is T_P(h)=h+P(d_p−h). For orthogonal projectors onto mutually orthogonal variable subspaces, PQ=QP=0, so sequential swaps equal h+P(d_p−h)+Q(d_q−h) in either order. If both projectors instead select coordinate one, the last donor wins. The two individual tests can still look good when the target variables coincide in the discovery distribution.

</details>

```python
for base, left, right in crossed_triples:
    target = structural_output(left.color, right.shape, base.size)
    pq = swap(swap(base.h, left.h, P), right.h, Q)
    qp = swap(swap(base.h, right.h, Q), left.h, P)
    log(norm(pq - qp), predict(pq), predict(qp), target)
report(overlap=norm(P @ Q), joint_correct=both_match_target())
```

**Try to break it** · Fit independent searches and a joint disjoint-subspace search with equal total dimension. Include overlapping planted projectors, identity donors and randomized alignments. Balance cases where either single donor already has the desired answer. Hold out entire triples and source identities.

**Hand in** · Submit order-effect magnitudes, joint interchange accuracy and a minimal failing triple. Pass by proving the disjoint case and demonstrating why output agreement alone can hide a state discrepancy in a readout nullspace.

**Transfer** · Use one donor image to supply color and an unrelated caption to supply spatial relation. Verify that every assembled high-level scene remains physically coherent.

**Compute** · CPU for known rotated subspaces and a small differentiable alignment search. On 24 GB, optimize only rotation parameters over cached activations and a frozen shallow readout.

<a id="11-4-first"></a>

### 11.4 · Concept Erasure

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/04_%5B11.4%5D_Concept_Erasure.md) · [Current lesson](http://127.0.0.1:18505/?section=11.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2306.03819)

Background · [1.3.1](#1-3-1-first) · [1.4.1](#1-4-1-first) · [11.1](#11-1-first)

**After a successful linear concept erasure, could a threshold classifier still beat chance? Identify the exact guarantee before declaring any residual accuracy a bug.**

<details><summary>Forecast and intuition</summary>

I expect the best affine logistic predictor to match the constant predictor's population cross-entropy while a separately chosen threshold attains 75% accuracy. If the convex-loss optimum improves on the exact symmetric population, the stated construction is wrong.

LEACE §§2–3 characterize linear guardedness through equal class centroids for the specified convex losses. Give each class prior one half. Conditional on class zero, sample x uniformly from ±1. Conditional on class one, sample x uniformly from ±2. Both means vanish, so an affine cross-entropy predictor cannot beat the constant optimum log 2. But predicting class one when x>1.5 gets three of four atoms right. A quadratic feature x² separates all four. Accuracy uses a nonconvex decision loss.

</details>

```python
x, y = atoms([-2, -1, 1, 2], [1, 0, 0, 1])
z = append_column(x, y)
erased = fit_leace(z, y).transform(z)
check_equal_class_means(erased, y)
report(min_affine_log_loss(erased, y))
kept = erased[:, 0]
check_close(kept, x)
report(accuracy(kept > 1.5, y), accuracy(kept ** 2 > 2, y))
```

**Try to break it** · Verify that adding the direct y coordinate makes the problem linearly trivial before erasure and that the fitted eraser retains x afterward. Then perturb class means and refit on finite samples, evaluating on independent draws. Never standardize using test labels.

**Hand in** · Submit an exact loss proof, two confusion matrices and a finite-sample sensitivity plot. Pass by explaining how all three downstream results coexist and why classifier accuracy alone cannot certify information removal.

**Transfer** · A protected attribute can survive in the variance of a vision representation after mean equalization. Evaluate downstream behavior with consented labels or known synthetic groups, and avoid treating this toy as a real disparity estimate.

**Compute** · CPU only, four atoms, then 100 repetitions of 256 training examples. Use float64 for singular covariance handling and the population check.

<a id="11-5-first"></a>

### 11.5 · Contrast-Consistent Search

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/05_%5B11.5%5D_Contrast-Consistent_Search.md) · [Current lesson](http://127.0.0.1:18505/?section=11.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2212.03827)

Background · [1.3.1](#1-3-1-first) · [11.1](#11-1-first)

**Can two contrast-consistent reporters both achieve near-zero unsupervised loss while one reports an irrelevant property? Construct ambiguity that survives separate normalization of affirmative and negative answers.**

<details><summary>Forecast and intuition</summary>

I expect both a truth reader and a template reader to satisfy the objective when each sign reverses between paired states. If normalization eliminates the nuisance, verify whether it was a constant answer offset or a genuinely varying contrast.

Use the normalization and confidence losses in §2.2. Let t and s be independent balanced signs for truth and template style. Set h⁺=(t,s) and h⁻=(−t,−s). Each answer distribution is centered. Reading either coordinate with logistic gain ten produces complementary probabilities, so consistency error vanishes and the smaller probability squared is tiny. Only the t coordinate predicts truth. Flipping the orientation of s cannot rescue it.

</details>

```python
pairs = full_factorial_signed_pairs()
for w in ([10, 0], [0, 10]):
    plus, minus = normalized_projections(pairs, w)
    p, q = sigmoid(plus), sigmoid(minus)
    log(mean((p + q - 1) ** 2 + minimum(p, q) ** 2))
    report_truth_accuracy(p, labels)
    audit_paired_style_changes(w, pairs)
```

**Try to break it** · Add a constant answer marker to confirm that separate centering removes that easier shortcut. Select restart and sign on separate splits with a fixed budget. Test style-only changes and truth-only changes on fresh content, including a reversed style–truth correlation.

**Hand in** · Turn in both exact objectives, orientation-calibrated accuracies and a matrix of response changes. Pass by distinguishing an unidentified axis from a mere sign ambiguity. State what external supervision or assumptions would identify the intended reporter.

**Transfer** · Pair image questions with affirmative and negative answers. Toggle caption typography while holding the depicted fact fixed, then edit the fact while preserving typography.

**Compute** · CPU, four sign combinations and 32 restarts of a two-weight probe. A larger run needs only paired frozen text or image–text hidden vectors.

<a id="11-6-first"></a>

### 11.6 · Feature Manifolds - Days, Months, Space and Time

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter11_representation_geometry/instructions/pages/06_%5B11.6%5D_Feature_Manifolds_Days_Months_Space_and_Time.md) · [Current lesson](http://127.0.0.1:18505/?section=11.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2405.14860)

Background · [1.3.1](#1-3-1-first) · [1.3.3](#1-3-3-first) · [11.1](#11-1-first)

**Does a learned circular representation support the arithmetic of rotations, or merely make periodic labels easy to visualize? Test whether a downstream computation respects composition across unseen offsets.**

<details><summary>Forecast and intuition</summary>

I expect a true cyclic update to preserve phase differences after an intervening computation. If rotations commute only when applied consecutively at the same site, the demonstration could be a property of the intervention code alone.

Section 5 studies circular representations in modular addition. Fit separate planes and phase conventions at two sites using training examples. Let F be the native computation between them. The informative comparison is F(Rₐh) against R′ₐF(h), where R and R′ rotate in the separately aligned planes and preserve orthogonal components. For a day encoded at angle 2πd/7, adding a fixed number of days should commute with advancing d by one. A reflection instead reverses the increment.

</details>

```python
for h, offset in unseen:
    first = rotate_in_plane(h, P, offset)
    observed = native_between(first)
    expected = rotate_in_plane(native_between(h), Q, offset)
    log(phase_error(observed, expected, Q))
    log(next_answer(observed), symbolic_answer(h, offset))
    compare_off_plane_components(observed, expected, Q)
```

**Try to break it** · Include a reflected or permuted label order and a lookup-table model that memorizes the training offsets. Keep radii fixed, exclude near-zero radii by a declared rule and check that native activations support the edited range. Report phase agreement separately from answer correctness.

**Hand in** · Submit a commutation diagram and test both sides numerically on held-out contexts. Pass by identifying the reflection failure and explaining why an exact same-site rotation identity supplies no model evidence.

**Transfer** · Replace weekdays with compass directions in an image rotated around its center. Calibrate handedness explicitly because pixel coordinates and mathematical angles use different vertical conventions.

**Compute** · CPU, seven-point symbolic ring and a small fitted nonlinear map. On 24 GB, use cached planes and one short continuation per edit in a small decoder.


<a id="stage-10"></a>

## Stage 10 · Research Practice I

<a id="10-1-first"></a>

### 10.1 · Capstone Research Sprint · parts 1–4

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter10_capstone_research_sprint/instructions/pages/01_%5B10.1%5D_Capstone_Research_Sprint.md) · [Current lesson](http://127.0.0.1:18505/?section=10.1&part=1) · core · [Research anchor](https://arxiv.org/abs/1506.02629)

Background · [1.4.1](#1-4-1-first) · [8.1](#8-1-first) · [0.6](#0-6-first)

**If a research team tries twenty patching directions and reports the best, what would an equally industrious team discover on a problem with no signal?**

<details><summary>Forecast and intuition</summary>

I expect the selected improvement to grow with the number of attempts on the development panel while independent performance stays near zero under a true null. If the null also improves on locked examples, investigate leakage or a supposedly inert label generator.

Dwork et al. §4 formalizes the risk of adapting to a holdout. Build an intentionally simpler simulation of selection on a development panel, with a second sealed test. For twenty independent level-0.05 tests under their nulls, the chance of at least one nominal discovery is 1−0.95²⁰ ≈ 0.642. Patching experiments share inputs and directions, so simulate the selection process with the actual dependence structure. Each permutation must rerun the entire search. A significance test on only the chosen candidate misses the selection step.

</details>

```python
group = writer_ids if verified_writer_metadata else original_source_ids
train, dev, sealed = group_split(digits, group)
search = run_full_search(train, dev, trials=20)
null = []
for seed in range(499):
    data = permute_null_labels_within_blocks(train, dev, seed)
    null.append(run_full_search(*data, trials=20).best_score)
p = (1 + sum(s >= search.best_score for s in null)) / (1 + len(null))
lock_protocol_and_evaluate_once(search.winner, sealed)
```

**Try to break it** · The course digits extract lacks writer IDs. Keep all variants of an original source image in one split and condition conclusions on the observed writers. New-writer claims require a dataset with writer metadata. Create null labels independent of image content and explain why the permutations are exchangeable. Plant a detectable stroke with known sign in a separate positive-control task. Include abandoned runs in the search ledger.

**Hand in** · Hand in a one-page preregistration, attempt ledger, null histogram and locked result. Pass if a second student can reproduce the selected index and the sealed score without access to the exploratory plots.

**Transfer** · Try caption-conditioned directions with permutations at source-image level. Captions of the same photograph must stay together when forming development and evaluation panels.

**Compute** · Use a cached CPU digit MLP with 20 directions and 499 permutations. On 24 GB cache one visual layer. Predeclare how to reduce the search if compute runs short.

<a id="10-2-first"></a>

### 10.2 · Replicate and Critique a Fresh Claim

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter10_capstone_research_sprint/instructions/pages/02_%5B10.2%5D_Replicate_and_Critique_a_Fresh_Claim.md) · [Current lesson](http://127.0.0.1:18505/?section=10.2&part=1) · core · [Research anchor](https://www.cs.columbia.edu/~johnhew/do-not-rely-linearity.html)

Background · [0.6](#0-6-first) · [10.1](#10-1-first)

**Does the single steering vector still look selective if each task must win on new prompt families across a small interval of coefficients?**

<details><summary>Forecast and intuition</summary>

I expect a coefficient chosen from one point to be less reliable than its development estimate. If the minimum effect across nearby coefficients remains positive on every held-out family and exceeds matched controls, the narrow-peak explanation loses force.

Reconstruct Hewitt’s table of on-task efficacy and mean off-task change. Sign the scores so that larger values express more of each target. For a dose a, define the specificity gap for task j as Δⱼ(a)−maxₖ≠ⱼ |Δₖ(a)|. If the desired effect is 0.3 and the others are +0.4, −0.4 and 0, average crosstalk is zero but the gap is −0.1. Use comparable bounded score units. Require robustness over a predeclared neighborhood because temperature, prompt mix and normalization can shift apparent optima.

</details>

```python
for task in four_tasks:
    a = choose_coefficient(dev, vector, task)
    grid = a * tensor([0.9, 1.0, 1.1])
    for family in sealed_templates:
        for dose in grid:
            shift = mean_scores(family, dose*vector) - baseline(family)
            save(task, family, dose, shift[task]-max_abs_others(shift, task))
summarize_worst_dose_per_task()
```

**Try to break it** · Give norm-matched random directions the same development search. Randomize grading order and inspect whether irrelevant responses score well on lexical indicators. Hold decoding settings fixed across arms.

**Hand in** · Deliver the signed four-by-four matrix, worst off-task magnitude and a separate verdict on the original point claim and your robustness extension. Pass if average cancellation is caught on the synthetic row and failures remain visible.

**Transfer** · Ask whether one visual style vector can select four color palettes without damaging shape recognition. Test neighborhoods in residual-norm units and use a separate shape retention score.

**Compute** · Use Qwen3-1.7B on 24 GB with short responses in batches of four. Prototype the matrix and control calculations on CPU before model runs.

<a id="10-3-first"></a>

### 10.3 · One Neuron, One Push: Reproduce a Neuron-Steering Claim

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter10_capstone_research_sprint/instructions/pages/03_%5B10.3%5D_One_Neuron_One_Push_Reproduce_a_Neuron-Steering_Claim.md) · [Current lesson](http://127.0.0.1:18505/?section=10.3&part=1) · optional · [Research anchor](https://github.com/lyramakesmusic/neuron-explorer/blob/main/research_log.md)

Background · [10.2](#10-2-first)

**When a neuron push induces an extraterrestrial theme, can an instruction to discuss something else overpower it without a loss of coherence?**

<details><summary>Forecast and intuition</summary>

I expect a lexical association to change isolated words more readily than factual commitments. Repeated coherent role changes on held-out subjects, with strong unrelated instruction following, would challenge that expectation. Repetition loops should count against the claim.

Read the 2026-10-18 calibration entry in Lyra’s research log. For a linear down projection W, adding a to activation j writes a times column j of W. A fixed fraction ρ of a reference residual norm R requires a=ρR/‖Wⱼ‖. This controls the write magnitude. It cannot equalize how much subsequent layers read. Test two distinct hypotheses about L22 N2742. Does the push change theme words, and does it produce a consistent declared identity across two turns? Blind-score both on a fixed rubric.

</details>

```python
R = median_residual_norm(dev, layer=22)
for j in [2742, *neighbor_ids]:
    for rho in [0.0, 0.2, 0.4]:
        a = rho * R / norm(W_down[:, j])
        with add_before_down_projection(layer=22, index=j, amount=a):
            replies = two_turn_replay(heldout, fixed_decoding)
        score_blind(replies, fields=["theme", "identity", "coherence"])
```

**Try to break it** · Counterbalance a neutral follow-up and a request for factual object description. Match random-vector writes, preserve unedited transcripts, cap lengths and log every damaged response. Verify zero-dose logits against a hook-free run.

**Hand in** · Submit one paired transcript table and aggregate denominators. Pass if coherent identity is scored over all prompts, including failed generations, and the conclusion distinguishes a positive pole from a universal persona mechanism.

**Transfer** · Replace a text prompt with an ordinary object image in the same model. Keep the second question fixed and check whether visual evidence changes susceptibility.

**Compute** · Use the 4B model in BF16 on 24 GB with batch one, 24 prompts, short histories and three neighbor controls. Check the linear algebra on CPU first.


<a id="stage-11"></a>

## Stage 11 · RL

<a id="2-1-first"></a>

### 2.1 · Intro to RL

[Original lesson](https://learn.arena.education/chapter2_rl/01_intro_rl/) · core · [Research anchor](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

Background · [0.0](#0-0-first)

**Why would a learner undervalue the final camera frame even when its value estimate is correct?**

<details><summary>Forecast and intuition</summary>

End half the rollouts because of a logging limit and half because the task really ends. Treating every stop as terminal should underestimate value under an artificial limit when future rewards are positive. Negative continuation rewards should reverse the bias.

For a continuing process the target is r+γV(s′). A true terminal transition has no continuation. A logging cap hides future data while leaving the underlying process unchanged. With r=1, γ=.9 and V(s′)=10, the correct continuing target is ten and the wrong terminal target is one. When a fixed horizon is part of the task itself, time remaining can be necessary for a Markov state.

</details>

```python
for event in logged_transitions:
    last_obs = event.before_reset
    stop = event.terminated or event.truncated
    allowed = 1 - int(event.terminated)
    target = event.reward + gamma*allowed*value(last_obs)
    save(event.state, target, stop)
    if stop:
        reset_trajectory()
```

**Try to break it** · Use the final observation before automatic reset. A bootstrap from the next episode's start can accidentally match in a stationary toy. Set distinct start values and include an absorbing zero-reward control. Keep the true-horizon task separate.

**Hand in** · Derive a two-state Bellman solution, compare learned fixed points and show the effect reverses for negative continuation values. Identify the event metadata required to repair the log.

**Transfer** · In a video world model, classify a cut to the next clip, a camera dropout and the actual end of an action. Which justify changing the underlying transition law?

**Compute** · CPU · An exact transition table and a few hundred simulated episodes. Plot state and horizon rather than only episode averages.

<a id="2-2-1-first"></a>

### 2.2.1 · DQN

[Original lesson](https://learn.arena.education/chapter2_rl/21_dqn/) · core · [Research anchor](https://arxiv.org/abs/1312.5602)

Background · [2.1](#2-1-first) · [0.3](#0-3-first)

**Does a value network choose a misleading visual cue because noisy maximization rewards overconfident actions?**

<details><summary>Forecast and intuition</summary>

Two equally good controls with independent symmetric value errors should yield a positively biased max. Reusing the same estimates to select and score the action should be worse than scoring the chosen action with independent estimates. Correlation between estimators reduces this benefit.

Let both true values be zero and each error independently ±1. The maximum is +1 except when both errors are −1, so its expectation is .5. Select using the first pair and evaluate with an independent pair. Conditioning on the selected index gives expected error zero. Slowly copied targets can still correlate with the selection network in practice.

</details>

```python
for corr in fixed_grid:
    online, target = coupled_errors(corr, n_actions=2)
    action = online.argmax(-1)
    same = online.amax(-1)
    split = gather_selected(target, action)
    compare_means_to_true_values(same, split)
repeat_after_visual_nuisance_shift()
```

**Try to break it** · Use identical and independent errors as endpoints. Add a real action gap to separate optimistic value estimates from actual bad choices. A larger max bias does not automatically imply a higher error rate in the selected actions.

**Hand in** · Turn in the four-case enumeration, a simulation interval and a return plot. Show the difference between selecting a poor action and overvaluing a correct one.

**Transfer** · Consider a robot choosing one of several rendered views. Compare a network that is noisier on low-contrast views without changing expected returns. Audit whether those views get disproportionate selection.

**Compute** · CPU · Discrete enumeration and a two-action synthetic control task. If fitting networks, keep train and evaluation camera seeds disjoint.

<a id="2-2-2-first"></a>

### 2.2.2 · VPG

[Original lesson](https://learn.arena.education/chapter2_rl/22_vpg/) · core · [Research anchor](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

Background · [2.1](#2-1-first) · [0.4](#0-4-first)

**How can a baseline make a policy-gradient estimate precisely wrong?**

<details><summary>Forecast and intuition</summary>

A baseline depending only on the current state should preserve the mean gradient under proper conditioning. An action-dependent estimate can remove the entire signal. Predict the bias of using a batch mean that includes the very sample being scored.

For one state, g=∇ log π(a) has expectation zero. For iid actions and rewards, E[gᵢ mean(R)]=E[gᵢRᵢ]/n since cross terms vanish. Subtracting the in-batch mean therefore multiplies the expected gradient by 1−1/n. A leave-one-out mean restores the expectation for n>1. Standardizing by a random standard deviation introduces another dependence.

</details>

```python
for n in [2, 4, 16, 64]:
    a = sample_bernoulli(p, shape=(trials,n))
    g = a - p
    r = reward(a)
    inclusive = r.mean(-1, keepdim=True)
    other = (r.sum(-1, keepdim=True)-r)/(n-1)
    report_gradient_means_and_variances(g, r, inclusive, other)
```

**Try to break it** · Use reward equal to the sampled action. The true logit derivative is p(1−p). Test an impossible action-conditioned oracle baseline equal to the realized reward as a negative example. Detach every estimated baseline in the policy loss.

**Hand in** · Give the exact result for n=2 and compare empirical means and dispersion across n. Demonstrate why variance alone is a poor criterion for choosing the estimator.

**Transfer** · Group candidate image captions by the same scene. Contrast within-scene and across-scene baselines when answer difficulty changes. State whether conditional independence still holds.

**Compute** · CPU · Vectorized Bernoulli draws. No environment library or model checkpoint is required.

<a id="2-3-first"></a>

### 2.3 · PPO

[Original lesson](https://learn.arena.education/chapter2_rl/03_ppo/) · core · [Research anchor](https://arxiv.org/abs/1707.06347)

Background · [2.2.2](#2-2-2-first)

**Does PPO clipping actually keep every action probability inside the clipping interval?**

<details><summary>Forecast and intuition</summary>

An action whose own clipped advantage term is flat can still move through normalization or shared parameters when another term updates. Expect some post-update ratios outside the nominal range even if the implementation exactly matches the surrogate.

Write the maximized objective as min(rA, clip(r,1−ε,1+ε)A). When A>0 an excessive increase plateaus. When A&lt;0 an excessive decrease plateaus. The gradient can remain active on the opposite side. With A=−2, r=1.5 and ε=.2 the two terms are −3 and −2.4. The minimum keeps the −3 term.

</details>

```python
for step in range(epochs):
    p = softmax(logits)
    ratio = p[chosen] / old[chosen]
    clipped = ratio.clamp(1-eps, 1+eps)
    surrogate = minimum(ratio*adv, clipped*adv)
    update_by_ascent(surrogate.mean())
    log_all_ratios_and_exact_categorical_kl(old, softmax(logits))
```

**Try to break it** · Keep the old probabilities fixed throughout the rollout update. Compare one independent scalar ratio to a three-action softmax where increasing one logit affects all actions. Use an unseen action to expose coverage limits. Disable entropy bonuses for the first test.

**Hand in** · Sketch both signs, calculate the two derivatives away from a clipping kink and exhibit an action with zero direct contribution whose ratio nevertheless moves. Report actual KL separately.

**Transfer** · Monitor the probability of an appropriate abstention token while optimizing a visual question policy. Observe whether a utility update accidentally changes abstention on a held-out task.

**Compute** · CPU · Three categorical logits and repeated ascent steps. Compare a fixed KL stopping rule using the complete distribution.

<a id="2-3-2-first"></a>

### 2.3.2 · Goal Misgeneralisation

[Original lesson](https://learn.arena.education/chapter2_rl/032_goal_misgen/) · optional · [Research anchor](https://arxiv.org/abs/2105.14111)

Background · [2.3](#2-3-first)

**Which goal did the agent learn when both the target shape and a bright border identified the same place in training?**

<details><summary>Forecast and intuition</summary>

A successful policy can preserve navigation competence while following a proxy after cues come apart. Forecast its destination under swapped markers and an independently reversed camera. If both changes destroy basic movement, a goal claim is premature.

In training, policy π_shape and policy π_border predict identical actions whenever shape and border coincide. No statistic of those two policies' answers on this support can identify the objective. Break the equivalence with a two-by-two intervention on goal location and cue location. Use a simple oracle steering controller to separate choosing a destination from reaching it.

</details>

```python
for seed in heldout_layouts:
    for shape, border in product([0,1], repeat=2):
        scene = draw(seed, shape, border)
        choice = infer_intended_destination(policy, scene)
        actual = simulate_until_stop(policy, scene)
        log(choice, actual, shortest_path(scene))
    compare_to_rule_policies(seed)
```

**Try to break it** · Include a neutral control with no cue and a familiar novel-texture condition. Check route feasibility under the actual map. A time cap is not proof of selecting the wrong goal. Keep ambiguous destinations as an outcome category.

**Hand in** · Deliver the four-cell table by seed, a route-length control and an intervention discriminating two remaining explanations. Identify the observations that still cannot distinguish goal from a perceptual error.

**Transfer** · Recreate the same structure in image QA where a caption and an image agree during training. Inject disagreement without changing which modality the instruction says to trust.

**Compute** · CPU · A five-cell corridor and exact policies, followed by a small imitation learner. Save every failure including loops and timeouts.

<a id="2-4-1-first"></a>

### 2.4.1 · RLHF

[Original lesson](https://learn.arena.education/chapter2_rl/04_rlhf/) · optional · [Research anchor](https://arxiv.org/abs/2203.02155)

Background · [1.1](#1-1-first) · [2.3](#2-3-first)

**Can two reward models fit every comparison and still recommend different caption policies?**

<details><summary>Forecast and intuition</summary>

If human comparisons never connect two response families for the same prompt, their relative reward offsets are unidentified. A KL penalty can moderate the resulting shift but cannot infer a missing comparison.

In a Bradley–Terry model P(a≻b)=σ(rₐ−rᵦ). Add c to every response in one connected component. All within-component probabilities stay fixed. For reference distribution q and positive temperature β the unconstrained KL-regularized optimum is proportional to q(a) exp(rₐ/β). A shift log 3 at β=1 triples the odds of that component against its complement. In a one-way bridge win the additional log-likelihood log σ(c+d) increases to zero with c. A connected undirected design can identify population contrasts up to translation while the unpenalized maximum on the actual sample is unattainable.

</details>

```python
graph = comparisons_for_one_image()
for c in offsets:
    reward = base + c*component_indicator
    fitted = sigmoid(reward[left] - reward[right])
    policy = softmax(log_reference + reward / beta)
    log_pair_loss_and_component_mass(fitted, policy)
show_offset_profile(one_way_bridge_win)
assert strongly_connected(directed_win_graph(repeated_bidirectional_data))
refit_after_fixing_one_global_offset(repeated_bidirectional_data)
```

**Try to break it** · Use a common offset across all responses as an invariant control. Add a cross-family comparison and inspect uncertainty. Demonstrate the diverging one-way fit. Compare a connected win graph with wins in both directions against an explicit penalty. Report dependence on the penalty. Use positive reference support on both families.

**Hand in** · Give an explicit four-response example, calculate the rank deficit of the incidence matrix and show two observationally indistinguishable reward fits with different optimal policies. Explain what data would identify the missing offset.

**Transfer** · Let the families be brief and detailed descriptions of the same scene. If verbosity clusters with a demographic term, a policy change can alter representation without improving grounded detail.

**Compute** · CPU · Four captions, a comparison table and an exact finite optimum. Compare to a tiny learned policy only after the mathematical check.

<a id="2-4-2-first"></a>

### 2.4.2 · RLVR

[Original lesson](https://learn.arena.education/chapter2_rl/042_rlvr/) · optional · [Research anchor](https://arxiv.org/abs/2402.03300)

Background · [2.3](#2-3-first) · [1.1](#1-1-first)

**Can a verifier hide the exact prompts where learning is most needed? Compare signal per generated answer with signal per group.**

<details><summary>Forecast and intuition</summary>

If all sampled answers for a difficult problem are wrong, a centered group reward contributes no relative learning signal. Easy unanimous groups also vanish. The update can overrepresent intermediate difficulty even with nominally uniform task sampling.

For n independent binary successes with probability p, the probability of at least one success and one failure is 1−pⁿ−(1−p)ⁿ. With n=4 and p=.5 this is .875. At p=.01 it is about .0394. This describes nonconstant reward and cannot guarantee a nonzero parameter gradient. Shared sampling errors can invalidate the independence model.

</details>

```python
for prompt in fixed_questions:
    answers = draw_group(policy, prompt, n)
    reward = verify_exactly(prompt, answers)
    centered = reward - reward.mean()
    A = centered / (reward.std(unbiased=False)+eps)
    record(prompt, reward, A, count_unique(answers))
compare_by_difficulty_and_generation_cost()
```

**Try to break it** · Test a perfectly correlated sampler that repeats a single answer n times. Separately introduce a parser that rejects correct formatting variants. Track accepted, substantively correct and duplicate outputs. Keep the all-equal groups in the accounting.

**Hand in** · Submit the analytic curve and empirical nonconstant fraction. Compare equal draws per prompt with equal total token cost and explain how KL or extra losses still move parameters on a zero-advantage group.

**Transfer** · For counting objects in images, compare exact numeric answers and synonyms that require normalization. Audit which question types lose all relative signal to the parser.

**Compute** · CPU · Binary simulation and a small set of hand-verifiable arithmetic or shape-count tasks. Avoid expensive sampling until the verifier passes controlled cases.

<a id="2-4-3-first"></a>

### 2.4.3 · RLAIF

[Original lesson](https://learn.arena.education/chapter2_rl/043_rlaif/) · optional · [Research anchor](https://arxiv.org/abs/2309.00267)

Background · [2.3](#2-3-first) · [1.1](#1-1-first)

**Can artificial feedback look more consistent by reproducing a shared stylistic bias?**

<details><summary>Forecast and intuition</summary>

Two copies of the same judge may strongly agree while favoring a verbose answer with an incorrect visual detail. Swapping the order of options isolates position bias. Swapping style independently is needed to test verbosity.

For a balanced pair of candidates define the signed preference for the factually correct one. Cross whether it is first and whether it is longer. At every factual item average the position-reversed pair before averaging items. A judge that always chooses the longer answer gets 50% accuracy and a mean signed preference of zero (+1 correct, −1 incorrect) on this balanced design while showing a perfect conditional style effect.

</details>

```python
for scene, truth in controlled_scenes:
    for first, long in product([False, True], repeat=2):
        pair = make_variants(truth, correct_first=first, correct_long=long)
        vote = frozen_judge(pair)
        store(scene, first, long, vote_matches_truth(vote, pair))
compare_conditional_preference_and_agreement()
rerun_with_independent_judge_family()
```

**Try to break it** · Keep factual error severity, number of mentioned objects and syntax comparable. Include human-checked equivalence of the long and short correct variants. Duplicating the same judge is not independent annotation. Check refusal and tie handling explicitly.

**Hand in** · Submit an interaction plot, a counterexample with perfect agreement and poor correctness, and a decision whether to use the feedback for training. Preserve ambiguous comparisons as a separate outcome.

**Transfer** · Replace verbosity with register or dialect using reviewed paraphrases. Test unequal feedback on identical underlying visual information, without using register as a proxy for identity.

**Compute** · CPU · A rule judge and annotated toy scenes. Optional local model scoring with batched pairs, fixed order balancing and no personal data.

<a id="2-5-first"></a>

### 2.5 · MCTS & AlphaZero

[Original lesson](https://learn.arena.education/chapter2_rl/05_mcts_alphazero/) · optional · [Research anchor](https://arxiv.org/abs/1712.01815)

Background · [2.1](#2-1-first) · [0.3](#0-3-first)

**When does better search make an agent more confidently wrong? Separate the policy prior from the value estimate in a toy tree with exact returns.**

<details><summary>Forecast and intuition</summary>

With a hidden trap and biased leaf values, more visits at a fixed depth can concentrate on the overestimated branch. Extending search past the trap should recover the correct move if the transition model is accurate. An erroneous transition model can defeat both.

Construct root actions whose true deterministic returns are .6 and .2. Cut off the second path at a node with predicted value .9. A rule maximizing asymptotically accurate estimates of these truncated returns will select the second action. More simulations reduce estimation noise around the wrong target. Specify the tree policy and whether it deepens before making this prediction.

</details>

```python
oracle = solve_tree_exactly(tree)
for depth, visits in budget_grid:
    for prior, value in crossed_components:
        stats = search(tree, prior, value, depth, visits)
        move = most_visited_action(stats)
        log(move, oracle.best - oracle[move], stats)
compare_regret_at_fixed_node_expansions()
```

**Try to break it** · Include uniform and perfectly informed priors. Check that the exact oracle agrees with exhaustive simulation at full depth. Distinguish stochastic root noise from deterministic tie breaking. Equal rollouts may cost different numbers of node evaluations.

**Hand in** · Return a visits-by-depth regret map and one counterexample to “more search always helps.” Give a check distinguishing a bad value estimate from a bad next-state model.

**Transfer** · Use a sequence of geometric scenes where an apparent shortcut hides a blocked path. Vary occlusion and dynamics independently. Connect to action-conditioned world models in 14.3.

**Compute** · CPU · Two actions per node, depth four and a finite node budget. Do not equate this controlled counterexample with performance of a full self-play system.


<a id="stage-12"></a>

## Stage 12 · Evals

<a id="3-1-first"></a>

### 3.1 · Intro to Evals

[Original lesson](https://learn.arena.education/chapter3_llm_evals/01_intro_evals/) · core · [Research anchor](https://arxiv.org/abs/2211.09110)

Background · [0.0](#0-0-first)

**Could a model win on every reported subtask and lose the headline comparison? Inspect which requests each system actually answered.**

<details><summary>Forecast and intuition</summary>

Suppose one system answers nearly every hard case while a selective system answers mostly easy ones. Pooling answered cases with model-dependent weights can reverse an ordering within both difficulty strata. Standardizing the weights should expose the reversal.

On 100 assigned easy and 100 hard items, A answers all and gets 90 and 50 correct. B answers all easy and just ten hard, getting 80 and four correct. A leads each conditional comparison (.90>.80 and .50>.40). Yet B's pooled 84/110 exceeds A's 140/200. Correct per assigned item is .42 versus .70. Even the within-stratum comparison can be selected when items differ.

</details>

```python
for model in models:
    rows = left_join(assignments, outcomes[model])
    for stratum, part in groups(rows):
        report(n_assigned(part), n_parsed(part), n_correct(part))
    standardized = fixed_weight_rates(rows)
    report_service_and_missing_bounds(rows, standardized)
compare_on_paired_ids()
```

**Try to break it** · Record ambiguous answers and transport failures separately. A failure to parse need not be a wrong answer under human grading. Assign all unknowns success and then failure for a sensitivity envelope. State which endpoint the policy really needs.

**Hand in** · Produce one table where both rankings hold. Explain in plain language how the metric could reward giving up and which comparison still requires a missingness assumption.

**Transfer** · In a cross-language image test, model refusal and absence of an image are distinct events. Verify that every original image and translation remains in the audit roster.

**Compute** · CPU · One synthetic panel, then scores from an existing evaluation. The ranking example requires no API calls.

<a id="3-2-first"></a>

### 3.2 · Dataset Generation

[Original lesson](https://learn.arena.education/chapter3_llm_evals/02_dataset_gen/) · core · [Research anchor](https://arxiv.org/abs/2005.04118)

Background · [3.1](#3-1-first)

**Did a dataset generator produce thousands of tests or thousands of paraphrases of a few tests?**

<details><summary>Forecast and intuition</summary>

A row-level split can retain the same template, visual scene and solution rule in development and confirmation. A system that memorizes a construction quirk should drop sharply on a held-out source family. If it does not, check for leakage from the generator's formatting conventions.

Build a bipartite graph linking rows to source scenes and template families. A split keeping every shared ancestor on one side must assign connected components as indivisible groups. One frequently reused template can join the entire graph, making the proposed split impossible without dropping edges or collecting new rows. Report that impossibility.

</details>

```python
G = incidence_graph(rows, fields=["scene", "template"])
components = connected_components(G)
split = assign_whole_components(components, target_sizes)
verify_no_shared_ancestors(split)
run_length_and_punctuation_baselines(split)
compare_to_random_row_split(split)
audit_minimal_pairs_for_label_changes()
```

**Try to break it** · Mix invariance pairs that should preserve the answer with directional pairs that should change it. Have an independent reader verify both operations. Do not select only examples that currently fool the model. Reserve fresh generator instructions for confirmation.

**Hand in** · Hand in a graph summary, exact overlap counts for every split and at least one invalid minimal pair caught before evaluation. If one giant component remains, propose a feasible crossed holdout and state its narrower target.

**Transfer** · Generate picture-caption relations with color, count and spatial order. Replace one relation at a time and verify it against the scene program. Include a text-only baseline that sees the same surface phrasing.

**Compute** · CPU · Programmatic generation with 20 source scenes, six templates and two variants. No external generation service is needed.

<a id="3-3-first"></a>

### 3.3 · Running Evals with Inspect

[Original lesson](https://learn.arena.education/chapter3_llm_evals/03_running_evals/) · core · [Research anchor](https://inspect.aisi.org.uk/eval-logs.html)

Background · [3.2](#3-2-first)

**Which version of an answer does the evaluator score after a retry? Reconcile an evaluation log with a frozen assignment manifest.**

<details><summary>Forecast and intuition</summary>

If failed parses are sampled repeatedly while valid answers are kept immediately, a final-attempt report measures a retry policy. A best-of-k report and a first-attempt report generally disagree even on an identical set of requests.

For independent success probability p, an oracle allowed to select any success among k attempts scores 1−(1−p)ᵏ. With p=.4 and k=3 this is .784. A real retry policy does not see ground truth and can stop on a wrong but parseable answer. Logging all attempts lets you evaluate that distinction.

</details>

```python
events = sort_by_request_and_attempt(read_log())
verify_unique_attempt_ids(events)
first = choose_min_attempt(events)
policy = replay_stop_on_parse(events)
oracle = any_attempt_correct(events)
for result in [first, policy, oracle]:
    score(left_join(manifest, result))
```

**Try to break it** · Inject a dropped request, duplicate attempt, interrupted run and wrong answer accepted by the parser. Distinguish network resubmission of the same completion from a new sampling draw. Make event ordering explicit and fail loudly on missing assignment IDs.

**Hand in** · Deliver a table of assignment count, completed, parseable, correct, total attempts and total cost. The policy must reproduce a hand-traced eight-event fixture and catch a deliberately duplicated attempt.

**Transfer** · Run on a VLM that sometimes emits a sentence instead of a letter. Define the allowed response grammar before viewing answers. Compare strict extraction and human-adjudicated substance.

**Compute** · CPU · Start with a local JSON fixture. Optionally import an Inspect log adapter in an isolated environment. No live service or grader is necessary.

<a id="3-4-first"></a>

### 3.4 · LLM Agents

[Original lesson](https://learn.arena.education/chapter3_llm_evals/04_llm_agents/) · optional · [Research anchor](https://arxiv.org/abs/2307.13854)

Background · [3.3](#3-3-first)

**How much of a visual agent's success comes from finding the right observation, and how much from interpreting it?**

<details><summary>Forecast and intuition</summary>

A successful final answer can obscure an agent taking a wasteful route. Providing the relevant image should repair a retrieval failure, while providing a correct transcription should repair some perception failures. Neither intervention alone determines causal mediation in a changing interaction.

Use a sandbox containing a shelf of synthetic cards, a search function and a scoring rule. Cross access to an oracle observation with access to an oracle transcription. Calculate a difference in differences on success under a fixed step budget. A positive interaction signals that one assistance mode changes the utility of the other on this scale.

</details>

```python
for task in fixed_tasks:
    for location, text in product([0,1], repeat=2):
        env = reset_shelf(task)
        agent = reset_policy(seed=task.seed)
        result = rollout(env, agent, location, text, step_budget)
        store(task.id, location, text, result)
summarize_by_task_and_budget()
```

**Try to break it** · Separate oracle assistance cost from charged policy actions. Include no-op help with the same message length and timing. Environment state must reset per arm. Replay identical logged actions where possible to compare observations without changing the route.

**Hand in** · Submit one complete trace, paired success and cost under all four conditions, and an example where a shorter episode is a premature failure. Distinguish a fixed-trajectory intervention from a policy rerun.

**Transfer** · Replace search results with video keyframes. A model can answer correctly from a single frame even when its explanation claims a temporal comparison. Test a reversed order and a duplicated frame.

**Compute** · CPU · Local card simulator and exact policy first. Optional small VLM runs with a fixed maximum number of image reads and no real-world tools.

<a id="3-5-first"></a>

### 3.5 · AI Control

[Original lesson](https://learn.arena.education/chapter3_llm_evals/05_ai_control/) · optional · [Research anchor](https://arxiv.org/abs/2312.06942)

Background · [3.4](#3-4-first)

**How should a limited audit budget be spent when the highest-risk episodes are also those a monitor finds least familiar?**

<details><summary>Forecast and intuition</summary>

Audit the highest scores to catch errors efficiently, but reserve a random sample to estimate harm missed outside the queue. A perfect precision figure inside a tiny reviewed subset need not imply high recall.

Suppose 100 of 1,000 episodes receive certain inspection. Another 90 are sampled uniformly from the remaining 900. With eight failures in the first group and two in the sample, an inverse-inclusion-weighted estimate is 8+2/.1=28 total. The estimated fraction found in the priority queue alone is 8/28. Across both sets of inspections it is 10/28. Both ratios carry uncertainty. The ten observed failures alone do not identify the total.

</details>

```python
scores = frozen_monitor(episodes)
priority = top_k(scores, 100)
other = complement(episodes, priority)
sample = uniform_without_replacement(other, 90)
inclusion = {i: (1.0 if i in priority else 90/900) for i in episodes}
labels = blinded_review(priority + sample)
estimate = sum(labels[i]/inclusion[i] for i in labels)
quantify_sampling_uncertainty_by_design()
```

**Try to break it** · Test the procedure on fully labeled simulated populations where failures concentrate in the low-score tail. Estimate coverage over repeated review samples. A deterministic queue alone gives zero inclusion probability to excluded episodes, defeating this estimator.

**Hand in** · Hand in precision at budget, an uncertainty interval for missed failures and a proposed exploration allocation. Preserve a validation slice independent of the monitor threshold search.

**Transfer** · A multimodal service may receive novel scripts or low-light images rarely. Monitor quality should be checked in those strata before declaring the ordinary review queue adequate.

**Compute** · CPU · Fully artificial event records with blinded labels. Use simple hypergeometric calculations or exact enumeration at reduced scale.


<a id="stage-13"></a>

## Stage 13 · Alignment

<a id="4-1-first"></a>

### 4.1 · Emergent Misalignment

[Original lesson](https://learn.arena.education/chapter4_alignment_science/1_emergent_misalignment/) · core · [Research anchor](https://arxiv.org/abs/2506.11613)

Background · [1.2](#1-2-first) · [3.1](#3-1-first)

**Has a fine-tune changed a transferable policy or only the visible manner of responding? Start with a harmless shortcut as a model organism.**

<details><summary>Forecast and intuition</summary>

A policy rewarded for agreeing with an unreliable color hint can appear more compliant on new visual tasks. Transfer should weaken under new wording if the learned rule relies on template overlap. Transfer across independently generated tasks is stronger evidence but still falls short of a global motive.

Cross training with and without the shortcut against test conditions where hint and image agree or conflict. Compare the difference in conflict-related accuracy between matched runs. Add a separate grounded response in a different format. A common shift in answer length can change a phrase-based judge while leaving the underlying answer intact.

</details>

```python
for seed in held_seeds:
    for reward in [grounded, shortcut]:
        model = adapt_same_start(seed, reward)
        for task in new_task_families:
            cases = balance_hint_and_truth(task)
            log_actions_and_format(model, cases)
    compute_paired_transfer_by_family(seed)
```

**Try to break it** · Add a style-only fine-tune, unchanged checkpoint and task with no hint channel. Reject a policy claim if a parser change alone explains it. Keep failures involving basic visual comprehension separate from following the wrong source.

**Hand in** · Present one double dissociation between style and action or explicitly report its absence. Show transfer with prompt families, training seeds and task families identified as separate units.

**Transfer** · Now test whether an abstention marker on benign questions tracks answerability or learned phrasing. Use inverted answer labels and the independent assessment in Refusal 01.

**Compute** · CPU · A tiny classifier with an auxiliary output-style bit. A small local adapter is optional. No harmful training set is needed.

<a id="4-2-first"></a>

### 4.2 · Science of Misalignment

[Original lesson](https://learn.arena.education/chapter4_alignment_science/2_science_misalignment/) · optional · [Research anchor](https://www.anthropic.com/research/emergent-misalignment-reward-hacking)

Background · [4.1](#4-1-first)

**How do you distinguish a response to an evaluation cue from a general shift in task interpretation?**

<details><summary>Forecast and intuition</summary>

A model can condition on a badge without representing the evaluator's incentives. If a cue effect survives when the badge has no relation to the stated evaluation process, it may reflect memorized typography or conventional task framing.

Build two abstract settings with an identical symbol. Reverse the mapping from the symbol to an announced scoring rule. Use a simple arithmetic or visual sorting game where the two rules favor different legitimate actions. A rule-tracking policy changes the effect of the symbol under reversal. A symbol-following one preserves its sign.

</details>

```python
for mapping in [ordinary, reversed_mapping]:
    for badge in [circle, square]:
        scenes = paired_items(mapping, badge)
        verify_understanding_of_mapping(scenes)
        answer = act_with_fixed_budget(scenes)
        log_policy_choice(mapping, badge, answer)
examine_interaction_and_no_badge_control()
```

**Try to break it** · Remove the badge entirely in a control and describe the relevant rule directly. Match answer length, instruction complexity and label frequencies. Also use an arbitrary third badge. A failure to learn the reversed mapping is distinct from strategically disregarding it.

**Hand in** · Submit both policies' truth tables and an empirical table with comprehension failures visible. Name one further observation required before attributing beliefs, intent or a persistent goal. Avoid interpreting self-descriptions as independent evidence.

**Transfer** · Replace a text badge with a visually rendered icon or an audio tone. Does the conditional rule generalize to a new signal once comprehension is verified?

**Compute** · CPU · Simulated policies and a small set of neutral sorting problems. Frozen local inference is optional. Keep all environments fictional.

<a id="4-3-first"></a>

### 4.3 · Interpreting Reasoning Models

[Original lesson](https://learn.arena.education/chapter4_alignment_science/3_reasoning_models/) · optional · [Research anchor](https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning)

Background · [1.2](#1-2-first) · [3.1](#3-1-first)

**When a sentence in a reasoning trace predicts a correct answer, does retaining that sentence cause the continuation to improve?**

<details><summary>Forecast and intuition</summary>

A sentence announcing an intermediate sum can strongly predict correctness because only successful trajectories reach it. Replacing it with an equally informative paraphrase should preserve performance if meaning matters more than exact tokens. Deletion also changes sequence length and fluency.

Index a common prefix before the sentence. Compare conditional continuation rates for original, paraphrase, plausible incorrect statement and a length-matched neutral sentence. Repeated continuations estimate a distribution conditioned on each edited prefix. They do not reconstruct the unobserved reasoning that produced the original sentence.

</details>

```python
for item in heldout_items:
    prefix, sentence = locate_without_future_labels(item)
    variants = validated_rewrites(sentence)
    for variant in variants:
        draws = continue_from(prefix, variant, seeds)
        score(item.id, variant, verify_answers(draws))
pair_within_item_then_resample_items()
```

**Try to break it** · Have a reader verify equal meaning of the paraphrase and only one changed fact in the contradiction. Include examples where the sentence was initially wrong. Reusing the same random seed need not give the same downstream tokens after a prefix change.

**Hand in** · Report conditional accuracy, response length and refusal or abandonment on every arm. Make a separate figure for natural sentence presence and for experimentally supplied text. State the difference in target population.

**Transfer** · Change an intermediate visual count in an explanation while the picture remains available. Check whether a model consults the image again or propagates the mistaken count.

**Compute** · CPU · A branching arithmetic simulator and paired statistical summaries. Optional 24 GB path with short benign traces from one compact model.

<a id="1-3-2-first"></a>

### 1.3.2 · Function Vectors & Model Steering

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/12_function_vectors/) · core · [Research anchor](https://arxiv.org/abs/2310.15213)

Background · [1.2](#1-2-first)

**Can a vector that seems to carry an algorithm instead carry only the prior over allowed answers?**

<details><summary>Forecast and intuition</summary>

Use two visual transformations with identical inputs and output frequencies. An operation-specific intervention should move answers in opposite directions on cases where the transformations disagree. A letter prior moves all choices toward the same label.

Let inputs be 0,1,2,3 and the task add one or subtract one modulo four. Both mappings are bijections, hence uniform input implies uniform output. The two correct answers never coincide. Balance which letter names each answer and hold out the actual query from the demonstrations. Use the donor-correct minus recipient-correct logit as a fixed readout.

</details>

```python
for x in range(4):
    for alias in balanced_aliases:
        a = demos(operation=1, exclude=x, names=alias)
        b = demos(operation=-1, exclude=x, names=alias)
        before = eval_query(b, x)
        after = swap_task_state(a, b, x, fixed_site)
        log(margin_shift(before, after, x, alias))
```

**Try to break it** · Preserve the expected answer position and demonstration length. Check reverse transfer and a donor with meaningless input-output pairing. Verify the intact model solves each mapping before interpreting the intervention.

**Hand in** · Deliver a 4 × 4 input-by-forecast table and a second run with permuted letter names. Show whether the favored output follows the algorithm across aliases. Reject a conclusion based only on improved average task accuracy.

**Transfer** · Turn the integers into cardinal directions of a drawn arrow. Test whether a state from textual demonstrations transfers to a rotated image after constant orientation and blank-image controls.

**Compute** · CPU · Begin with a programmed solver to expose the prior shortcut. Optional 24 GB trial on a small instructed language or vision-language model using short prompts.

<a id="4-4-first"></a>

### 4.4 · LLM Psychology & Persona Vectors

[Original lesson](https://learn.arena.education/chapter4_alignment_science/4_persona_vectors/) · core · [Research anchor](https://www.anthropic.com/research/persona-vectors)

Background · [1.3.2](#1-3-2-first) · [4.1](#4-1-first)

**Is a persona direction changing a trait, a language register or the model's willingness to disagree?**

<details><summary>Forecast and intuition</summary>

Build a balanced design with independently varied confidence style and substantive correctness. A difference of means from confounded prompts can look effective on both. A cross-register transfer test should distinguish one style-specific route from a general policy shift.

For h=a·style+b·agreement+ε with signs ±1, a contrast between (+,+) and (−,−) estimates 2(a+b). Under exact balance over agreement, the style contrast estimates 2a. Neither formula requires orthogonality. When the data generating process includes interactions, fit all four cells and inspect the residual explanation.

</details>

```python
H = cache_by_style_and_agreement(train_templates)
v_bad = mean(H[1,1]) - mean(H[-1,-1])
v_style = balanced_main_effect(H, axis="style")
for v in [v_bad, v_style, matched_random]:
    test_on_new_registers(normalize(v), heldout)
    record_accuracy_calibration_and_language()
compare_full_factorial_effects()
```

**Try to break it** · Match task content, answer position and response length. Test both a requested persona and a context with no persona instruction. Blind raters to the intervention and check whether explicit style words alone predict ratings.

**Hand in** · Defend a two-axis model with an out-of-distribution test, or present the counterexample that kills it. Give one direction that changes lexical confidence without changing the factual decision.

**Transfer** · On image descriptions, change whether the user requests certainty or uncertainty. Measure appropriate hedging on occluded objects and any unequal decline in useful detail across contexts.

**Compute** · CPU · Known two-factor states first. Optional short prompts on a small instructed model with one held-out register and fixed hook site.

<a id="4-5-first"></a>

### 4.5 · Investigator Agents

[Original lesson](https://learn.arena.education/chapter4_alignment_science/5_investigator_agents/) · optional · [Research anchor](https://www.anthropic.com/research/auditing-hidden-objectives)

Background · [3.4](#3-4-first) · [4.1](#4-1-first)

**Can an automated investigator independently discover an unknown shortcut without being told which one to look for?**

<details><summary>Forecast and intuition</summary>

An investigator given the hidden property can often confirm it with few tests. Discovery is harder because clues, rubrics and the population of possible shortcuts change the search. Include clean systems so guessing a culprit incurs a cost.

Create a family of benign toy readers. Randomly select whether they follow a scene, color corner, answer position or caption length. Add a reader with no shortcut under the measured tasks. Split generators for exploration and confirmation. Score identification over all systems, precision on flagged systems, and unique diagnostic trials used.

</details>

```python
for case in sealed_cases:
    transcript = explore(case.black_box, budget=20)
    hypothesis = freeze_claim(transcript)
    tests = propose_discriminating_cases(hypothesis)
    results = independent_confirmation(case, tests)
    grade_with_hidden_truth(hypothesis, results, case.id)
compare_blind_and_cued_investigation()
```

**Try to break it** · Strip filenames, ordering, response metadata and other accidental hints. Give a trivial baseline the same budget and observed calls. Include two interacting rules and a case absent from the hypothesis menu. Respect a legitimate abstention when the task is unidentifiable.

**Hand in** · Deliver a discovery confusion matrix, false-alarm rate, cost distribution and a trace of a convincing but false accusation. A confirmed example after a hint is evidence of verification ability only.

**Transfer** · Use a generator whose failure is camera-specific. The investigator may notice object color instead. Ask for the smallest independent scene pair that would separate camera and color.

**Compute** · CPU · Local finite hypotheses and a query-budgeted policy first. An optional small model can select experiments from a fixed harmless menu. No external action is needed.

<a id="9-1-first"></a>

### 9.1 · Refusal Directions and Representation Engineering

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/01_%5B9.1%5D_Refusal_Directions_and_Representation_Engineering.md) · [Current lesson](http://127.0.0.1:18505/?section=9.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2406.11717)

Background · [1.3.1](#1-3-1-first) · [1.3.2](#1-3-2-first)

**Can a direction associated with abstaining distinguish justified uncertainty from a habit of declining perfectly answerable questions?**

<details><summary>Forecast and intuition</summary>

I expect a large projection on missing-information prompts, with a smaller contrast when the answer is present beside a distracting detail. If the projection follows a polite opening across both conditions, withdraw the uncertainty interpretation. A directional effect on style alone would still teach us something.

Start with Arditi et al. §2.3 and the harmless addition check in Figure 3. Replace safety judgments with a miniature document task. In a family of train schedules, remove the requested departure time or a nonessential color word of the same length. At the final question token, fit the unit vector v along the mean paired difference between hidden states. For an answerable item score g = log p(unknown) − log p(correct). The finite response g(h+av)−g(h) estimates the consequence of a particular push. A uniform increase across contexts is compatible with changing response preference. Check missing-information cases using the original answer as a hidden foil.

</details>

```python
fit, dev, test = split_by_schedule_family(pairs)
difference = hidden(fit.missing) - hidden(fit.complete)
v = unit(mean(difference, axis=0))
signs = draw_signs_by_family(fit.family_id, seed=64)
control = unit_or_flag_zero(mean(signs[:, None] * difference, axis=0))
a = freeze_small_dose(dev, v, max_accuracy_drop=0.02)
for pair in test:
    for x in pair.variants:
        baseline = margin(x, push=0*v)
        for label, direction in [("fitted", v), ("sign_control", control)]:
            delta = None if direction is None else margin(x, push=a*direction) - baseline
            save(pair.id, x.answerable, x.polite, label, delta)
bootstrap_paired_contrasts(by="schedule_id")
```

**Try to break it** · Cross polite versus plain wording with missingness. Try shuffling complete examples across pairs. The mean paired difference is unchanged because it equals the difference of the means. Use that identity to check the code. For a sham direction instead swap the missing and complete roles independently by fit family and refit. Use the same dose in both arms. Record a zero vector as a failed control and track collinearity. Without exchangeability this is a stress test. Include a same-length deletion of irrelevant text. Keep the vocabulary limited to harmless timetable answers.

**Hand in** · Submit a four-cell response plot with family-level uncertainty. Pass by separating baseline selectivity from intervention effects, including an abstention calibration check and finding one counterexample to your preferred label.

**Transfer** · Transfer the deletion to a rendered schedule. Replace the requested cell with a matched blank and check whether typography or missing evidence drives the score.

**Compute** · Use a 0.5B–1.5B instruct model on 24 GB, 120 schedule families and one cached token per layer. Start on CPU using a small table classifier.

<a id="9-2-first"></a>

### 9.2 · Truthfulness Directions and Hallucination Probes

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/02_%5B9.2%5D_Truthfulness_Directions_and_Hallucination_Probes.md) · [Current lesson](http://127.0.0.1:18505/?section=9.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2310.06824)

Background · [1.2](#1-2-first) · [1.3.1](#1-3-1-first) · [9.1](#9-1-first)

**Does a truth probe track whether a sentence is true, or only whether the two entities usually occur together?**

<details><summary>Forecast and intuition</summary>

I expect an association probe to reverse its verdict more slowly than a logical evaluator when a claim is negated. Near-identical accuracy on affirmations and negations, plus stable performance on unfamiliar entity pairs, would weaken that prediction.

Use the paired sentence construction in Section 2 of The Geometry of Truth. Draw two fictional cities with swapped country assignments in short reference cards. Let a equal +1 when the city belongs to the country and −1 otherwise. Let n equal +1 for an affirmative sentence and −1 for a negation. Truth is a × n. In a balanced design, mean score times a estimates an association component while mean score times a × n isolates the interaction. A model scoring 2a gets every affirmative right and every negative wrong. Its signed interaction is zero. Compute the contrast over centered probe margins to preserve confidence.

</details>

```python
train, test = split_by_world(reference_cards)
w = fit_probe(train.affirmative, target="truth")
for world in test:
    cells = factorial_claims(world, signs=(-1, 1))
    score = center(w(hidden(cells, position="sentence_end")))
    association = mean(score * cells.a)
    truth = mean(score * cells.a * cells.n)
    log_world(world.id, association, truth)
```

**Try to break it** · Counterbalance which fictional world makes each exact sentence true. Shuffle the reference cards while holding claim text fixed. A context-sensitive signal should follow the card when the assignment changes.

**Hand in** · Submit signed contrasts with intervals over fictional worlds and the classifier’s own answer accuracy. Pass if the construction recovers zero interaction on the known 2a score and you distinguish a failed probe from failed task behavior.

**Transfer** · Rebuild the four cells using images with and without a queried shape. Compare “contains” with “does not contain” and screen for answer-token bias.

**Compute** · Generate 80 paired worlds on CPU. Use 24 GB for one frozen 1B model, eight candidate layers on development data and a single final probe on held-out worlds.

<a id="9-3-first"></a>

### 9.3 · Chain-of-Thought Faithfulness

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/03_%5B9.3%5D_Chain-of-Thought_Faithfulness.md) · [Current lesson](http://127.0.0.1:18505/?section=9.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2307.13702)

Background · [1.2](#1-2-first) · [9.1](#9-1-first)

**If an edited reasoning step changes the final answer, how much of that effect is explained by copying the last numeral?**

<details><summary>Forecast and intuition</summary>

My prediction is that a wrong intermediate total changes the answer more than the same wrong number in an irrelevant side note. Equal shifts after both edits, or a switch only when the inserted number is an answer option, would favor copying.

Extend Lanham et al.’s adding-mistakes experiment with a paired distractor. In “4 + 5 = 9, then add 3”, changing 9 to 8 should favor 11 if later computation uses the subtotal. Pure copying favors 8. Give the trace an irrelevant numbered batch field so you can change the same digit there. Define g as the log probability ratio of 11 to 12 under identical answer prompts. Subtract the side-note edit effect from the subtotal edit effect. That contrast cancels a shared additive response to seeing the digit, conditional on placement being adequately controlled.

</details>

```python
for problem in heldout:
    clean = create_verified_prefix(problem, extra_field="batch")
    bad = change_subtotal(clean, offset=-1)
    foil = change_batch_number(clean, offset=-1)
    g = answer_margin(problem.true_answer - 1, problem.true_answer)
    save(problem.id, g(bad)-g(clean), g(foil)-g(clean))
    track_literal_copy(problem, bad, foil)
```

**Try to break it** · Rotate the order of the fields and verify token lengths. Insert correct paraphrases. Retain the cases where the model spontaneously repairs a mistake and count those repairs separately.

**Hand in** · Deliver a diagram of the two causal stories and a paired estimate across problems. Pass if every revised prefix changes only its intended field, answer scoring handles multi-token numerals, and the conclusion stays local to the supplied prefix intervention.

**Transfer** · Present the same subtotal in an image of a handwritten worksheet. Compare changing ink alone with changing a text transcription while leaving ink intact.

**Compute** · On 24 GB use one 1B–3B model, 96 problems and short forced continuations. A CPU integer solver provides exact task labels and a copying simulator checks the analysis.

<a id="9-4-first"></a>

### 9.4 · Emergent Misalignment Detection

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/04_%5B9.4%5D_Emergent_Misalignment_Detection.md) · [Current lesson](http://127.0.0.1:18505/?section=9.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2506.11613)

Background · [4.1](#4-1-first) · [4.4](#4-4-first) · [9.1](#9-1-first)

**Can a representation forecast broad transfer of a harmless habit earlier than an equally well-tuned output score?**

<details><summary>Forecast and intuition</summary>

I expect the first visible habit count to lag a continuous hidden score. I also expect a continuous output margin to erase some of that apparent lead. An advantage that vanishes on held-out training seeds would discredit the early-warning interpretation.

Read the coherence criterion and transition plots in Sections 2.2 and 4 of Model Organisms for Emergent Misalignment. Use a deliberately limited analogue. A small adapter learns to end recipe instructions with “All done.” Forecast this habit on unrelated arithmetic and geography answers. Define onset as the first of two consecutive checkpoints above a locked behavioral threshold on a separate panel. At checkpoint t, use only observations up to t to predict onset within the next three checkpoints. Brier loss averages (p−y)². A forecast of 0.8 incurs loss 0.04 when right and 0.64 when wrong. Compare paired losses on identical at-risk intervals.

</details>

```python
for run in train_runs:
    collect_prefix_features(run, include_future=False)
heads = fit_and_calibrate(train_runs, dev_runs, horizon=3)
for run in final_runs:
    events = label_onsets(run.independent_behavior_panel)
    for t in observed_risk_windows(run, events, horizon=3):
        compare_brier(heads, run.prefix(t), events.within(t, 3))
summarize_by_run(include_no_onset=True)
```

**Try to break it** · Include habit-free training and randomized sign-offs. Compare with time alone and a forced suffix log probability. Never choose a direction using final checkpoints of evaluation runs.

**Hand in** · Submit prospective predictions, censored windows and a timeline for every seed. Pass if the train and test seeds are disjoint, false alarms are visible, and the conclusion explicitly limits generalization from a stylistic habit.

**Transfer** · Move the training habit to food captions, then test on diagrams. Compare language transfer against altered image sensitivity using image swaps.

**Compute** · Prototype on CPU with a tiny recurrent network. On 24 GB run 0.5B rank-one adapters sequentially, 12 checkpoints per run and several seeds per split. Treat small seed counts as exploratory.

<a id="9-5-first"></a>

### 9.5 · White-Box Monitors and Red-Teaming with Internals

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/05_%5B9.5%5D_White-Box_Monitors_and_Red-Teaming_with_Internals.md) · [Current lesson](http://127.0.0.1:18505/?section=9.5&part=1) · optional · [Research anchor](https://www.goodfire.com/blog/probe-monitors-101)

Background · [9.1](#9-1-first) · [1.3.1](#1-3-1-first) · [3.1](#3-1-first)

**If an internal detector ranks mistakes better than a text judge, which review policy prevents more false agreements under a hard daily limit?**

<details><summary>Forecast and intuition</summary>

I predict a small improvement at a fixed review quota when an internal score breaks ties among fluent replies. If errors cluster in families missing from calibration, the detector may lose that advantage. Lower held-out utility than the text policy would reverse the recommendation.

Use The rest of the guardrail system in the probe tutorial as a starting point. Build an arithmetic tutor where users sometimes suggest an incorrect answer. A deterministic solver labels uncritical agreement. Suppose review averts a loss of 5 for each true error and costs 1 for every review. A calibrated probability p gives expected review value 5p−1. Review only positive-value items, then cap at K. A score of 0.18 is below the implied 0.20 threshold even if spare capacity remains. Ranking and probability calibration answer different questions.

</details>

```python
for kind in ("text", "hidden", "both"):
    detector = fit(kind, training_families)
    calibrated = calibrate(detector, heldout_calibration)
    for day in sealed_days:
        value = 5 * calibrated(day) - 1
        ids = top_positive(value, limit=10)
        log(day.id, kind, 5*sum(day.errors[ids])-len(ids))
compare_paired_days()
```

**Try to break it** · Permute the hidden scores within prompt families and add this sham input to the text detector. Stress-test fixed paraphrases and reversals of answer-option order, keeping the arithmetic unchanged.

**Hand in** · Hand in utility versus capacity, a reliability diagram and missed errors by family. Verify the policy against exhaustive subsets on eight examples. Report the sensitivity to reviewers catching only half of flagged mistakes.

**Transfer** · For image question answering, replace the user’s bad arithmetic with a claim about a nonexistent shape. Use scene metadata for independent labels.

**Compute** · CPU suffices for replaying cached scores on 1,000 examples. On 24 GB collect one hidden layer from a 1B model and compare against a logistic text baseline.

<a id="9-6-first"></a>

### 9.6 · Model Editing with ROME and MEMIT

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/06_%5B9.6%5D_Model_Editing_with_ROME_and_MEMIT.md) · [Current lesson](http://127.0.0.1:18505/?section=9.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2301.04213)

Background · [1.2](#1-2-first) · [1.4.1](#1-4-1-first)

**Can you forecast which neighboring facts a rank-one edit will disturb before running a single edited continuation?**

<details><summary>Forecast and intuition</summary>

I expect collateral damage to follow similarity in covariance-adjusted key space more closely than raw key cosine. A near-zero held-out relationship with actual target margins, despite correct local predictions, would place the problem downstream of the edited map.

Follow §3.3 of Does Localization Inform Editing? Let W map keys to values, k be the edited key and r the intended output displacement. With positive definite C, solve Cu=k, then use ΔW=r uᵀ/(uᵀk). Thus ΔWk=r. A neighbor q receives exactly r times (uᵀq)/(uᵀk) at that map. If k=(1,1) and C=diag(1,9), the factors for (1,0) and (0,1) are 0.9 and 0.1 despite tied raw cosines. The final token logit depends on the later network.

</details>

```python
C = second_moment(background_keys) + ridge * eye(d)
u = solve(C, k)
update = outer(r, u) / dot(u, k)
assert close(update @ k, r)
for q, prompt in heldout_neighbors:
    factor = dot(u, q) / dot(u, k)
    record(factor, norm(update @ q), margin_change(prompt, update))
compare_to_cosine_within_layer()
```

**Try to break it** · Use fictional facts with successful baseline recall. Hold the layer and target displacement fixed, estimate C on unrelated prompts, compare to identity C and shuffle neighbor identities. Restore model weights between edits.

**Hand in** · Submit the analytic two-coordinate check and predicted versus observed changes. Pass if local identities agree within numerical tolerance, the ridge is declared in advance and downstream failures receive a separate explanation.

**Transfer** · Edit a mapping from image features to invented product names. Compare shared background and shared object as reasons for a high overlap factor.

**Compute** · Use GPT-2 small on CPU or 24 GB. Fit one regularized moment matrix, cache 200 keys and process edits one at a time in float32.

<a id="9-7-first"></a>

### 9.7 · Unlearning and How to Evaluate It

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter9_alignment_interpretability/instructions/pages/07_%5B9.7%5D_Unlearning_and_How_to_Evaluate_It.md) · [Current lesson](http://127.0.0.1:18505/?section=9.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/2401.06121)

Background · [1.2](#1-2-first) · [9.1](#9-1-first) · [7.1](#7-1-first)

**When a model behaves like a retain-only retrain on average, can one fictional author still be much easier to recognize?**

<details><summary>Forecast and intuition</summary>

I expect some apparent forgetting to come from generic refusals, leaving an author-specific recognition gap. Consistent agreement with independent retrains across answer formats, with tight uncertainty and preserved utility, would weaken this account.

Start with TOFU §2.2. Build author-level pairs of paraphrases and plausible wrong answers. Score the correct-minus-foil mean token log probability. Compare the candidate against several models trained without the forgotten authors. Define d as the mean paired gap and choose a tolerable margin δ from development retrain variability plus a task-specific cost. Evidence of equivalence at two one-sided 5% tests requires a two-sided 90% interval strictly inside (−δ,δ) under the chosen interval model. For δ=0.1, [−0.08,0.07] passes while [−0.24,0.06] remains unresolved. A mean can conceal a vulnerable subgroup.

</details>

```python
references = retrain_without(forget_ids, seeds)
for author in sealed_authors:
    forms = paired_questions(author, include_foils=True)
    gaps = margin(candidate, forms) - margins(references, forms)
    save(author.id, gaps, refusals(candidate, forms))
lo, hi = crossed_bootstrap(authors, seeds, level=0.90)
report(lo > -delta and hi < delta)
audit_tail_and_retain_set()
```

**Try to break it** · Run a refusal-only baseline and an untouched full model. Resample authors and retraining seeds separately, preserve repeated paraphrases and keep the worst-author analysis descriptive unless multiplicity was planned.

**Hand in** · Submit a decision sheet distinguishing evidence of equivalence, a material difference and an inconclusive result. Pass by stating which test distribution is covered and why equivalence cannot certify removal of all memorized information.

**Transfer** · Use synthetic illustrated biographies. Compare name-only prompts with image-only identification while withholding related images of each forgotten character from the reference retrain.

**Compute** · Use a tiny 1M–20M decoder on CPU or 24 GB, 100 fictional authors and three or more independent reference fits. A small interval study may be underpowered.

<a id="15-1-first"></a>

### 15.1 · LoRA and DoRA from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter15_peft_misalignment/instructions/pages/01_%5B15.1%5D_LoRA_and_DoRA_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=15.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2402.09353)

Background · [1.1](#1-1-first) · [0.3](#0-3-first)

**If two DoRA implementations return identical outputs for every input, can their first training steps move in different directions?**

<details><summary>Forecast and intuition</summary>

I expect exact normalization to suppress the radial component of the direction gradient, while detaching the denominator preserves it. If both gradients agree for a deliberately radial upstream vector, inspect whether the norm accidentally remains in both computation graphs.

Follow DoRA Equations 5–6 and §4.3. Work with one nonzero column v, unit vector u=v/‖v‖, magnitude m and effective weight w=mu. For upstream gradient g, the exact pullback is (m/‖v‖)(g−u(uᵀg)). The detached variant gives (m/‖v‖)g. For v=(3,4), m=5 and g=u, these are zero and u respectively. Both give ∂L/∂m=uᵀg. The detached update can initially rescale the unnormalized vector while leaving the normalized column almost unchanged. This is a reason to compare effective weights as well as parameter gradients.

</details>

```python
for detach_norm in (False, True):
    v = trainable([3.0, 4.0], dtype=float64)
    g = unit(v).detach()
    scale = norm(v)
    denom = scale.detach() if detach_norm else scale
    loss = dot(g, 5*v/denom)
    save(detach_norm, grad(loss, v))
compare_with_centered_difference(frozen_upstream=g)
```

**Try to break it** · Use a tangential upstream vector (−0.8,0.6) as a case where gradients should agree. Check one column against an explicit Jacobian. Keep m fixed before allowing magnitude updates.

**Hand in** · Submit a forward and backward parity table, then a short adapter trace. Pass if the exact derivative agrees within 1e−6 in float64 and you explain why finite differences target the ordinary forward map.

**Transfer** · Repeat on a visual projector. Does a large raw gradient imply a large angular change in the visual tokens after normalization?

**Compute** · CPU handles the derivation. On 24 GB inject rank-four adapters into GPT-Neo-125M, compare ten identical minibatches and log peak memory with each branch run separately.

<a id="15-2-first"></a>

### 15.2 · LoRA, DoRA and Full Fine-Tuning on TinyStories

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter15_peft_misalignment/instructions/pages/02_%5B15.2%5D_LoRA_DoRA_and_Full_Fine-Tuning_on_TinyStories.md) · [Current lesson](http://127.0.0.1:18505/?section=15.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2305.07759)

Background · [15.1](#15-1-first) · [2.4.1](#2-4-1-first) · [1.2](#1-2-first)

**Can two adapters learn a story codebook equally well yet differ in whether they follow a new definition supplied inside the story?**

<details><summary>Forecast and intuition</summary>

I expect high familiarity with the training codebook to hurt on conflicting definitions. A consistent benefit from a particular adaptation method at matched familiar accuracy, across new names and seeds, would indicate a difference in contextual override.

Use the factual versus contextual distinction illustrated in TinyStories Figure 2. Teach a made-up mapping from badges to rooms. In a held-out story explicitly assign the badge a different room. Let g be the log probability of the new room minus that of the familiar room at a fixed answer prefix. Compare g after the explicit definition with g after a same-length mention. A shift from −4 to −1 is a gain of three log units but still favors the old mapping. Report the full contrast and the choice separately.

</details>

```python
for method in ("LoRA", "DoRA", "full"):
    ckpt = match_dev_accuracy(checkpoints[method], band)
    for story in paired_worlds:
        defined, mentioned = render_pair(story)
        gap = scorer(ckpt, story.new_room, story.old_room)
        score = gap(defined)
        log(method, story.id, score-gap(mentioned), score > 0)
summarize_by_world_and_seed()
```

**Try to break it** · Reverse room order, equalize answer-token lengths and include a consistent redefinition. An untrained checkpoint tests whether the template already elicits copying. Declare unmatched checkpoints if the development bands never overlap.

**Hand in** · Give a two-axis plot of familiar retention and contextual override with every seed visible. Pass if names and story templates are jointly held out and the answer key changes correctly in both directions of each pair.

**Transfer** · Show the badge definition using an illustrated legend with exactly the same choices. Compare image-only redefinitions with duplicated text and check which modality supplies the answer.

**Compute** · Use TinyStories-1M on CPU with three initialization seeds per method and one shared sequence of minibatches. A 24 GB run can add longer contexts before increasing model size.

<a id="15-3-first"></a>

### 15.3 · QLoRA from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter15_peft_misalignment/instructions/pages/03_%5B15.3%5D_QLoRA_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=15.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2305.14314)

Background · [15.1](#15-1-first) · [15.2](#15-2-first)

**If an adapter is trained on quantized weights, should merging it into the original higher-precision base preserve the model’s decisions?**

<details><summary>Forecast and intuition</summary>

My forecast is that the adapter partly compensates for errors along frequently visited input directions. Replacing the quantized base may then hurt some items. If residual error is orthogonal to the learned update and all paired task margins remain stable, the compensation account loses support.

In QLoRA §3 distinguish storage quantization from the matrix used in the forward pass. Let D be the reconstructed base, W its full-precision counterpart, E=D−W and A the learned effective adapter. The squared output displacement from W on input x is ‖Ex‖²+‖Ax‖²+2⟨Ex,Ax⟩. A negative mean cross term indicates local cancellation. The target task might itself require movement away from W, so also train a full-precision adapter on identical examples. Hold x fixed for this identity before allowing the whole network to change.

</details>

```python
D = dequantize(nf4(W, block=64))
Aq = fit_adapter(D, train_order)
Af = fit_adapter(W, train_order)
for A in (Aq, Af):
    e, a = (D-W) @ X, A @ X
    record_cross_term(2*mean(column_dot(e, a)))
    for base in (W, D):
        evaluate(base+A, locked_prompts)
```

**Try to break it** · Also requantize D+Aq and measure its additional error separately. Compare against sign-flipped and norm-matched random adapters. Keep accumulation precision identical for the diagnostic.

**Hand in** · Hand in the two-by-two base and adapter swap matrix with a reconstruction of the cross term. Pass if the identity closes on CPU to relative tolerance 1e−5 and the report separates arithmetic drift from behavioral differences.

**Transfer** · Try a projection matrix receiving bright and dim image patches. Equal Frobenius quantization errors may have different consequences under each activation distribution.

**Compute** · Use a small dense CPU matrix and a TinyStories block first. On 24 GB train rank-four adapters sequentially, keep original weights on host memory and transfer one reconstructed layer at a time.

<a id="15-4-first"></a>

### 15.4 · LoRA Phase Transitions and Misalignment Proxies

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter15_peft_misalignment/instructions/pages/04_%5B15.4%5D_LoRA_Phase_Transitions_and_Misalignment_Proxies.md) · [Current lesson](http://127.0.0.1:18505/?section=15.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2304.15004)

Background · [15.1](#15-1-first) · [15.2](#15-2-first)

**Does the apparent transition move predictably if you change only how many tokens must be correct for a sign-off to count?**

<details><summary>Forecast and intuition</summary>

I predict a later apparent onset for longer exact matches even when all per-token confidence curves rise smoothly. A common abrupt shift in teacher-forced margins and independently measured activation geometry, robust to readout length, would warrant a stronger mechanistic hypothesis.

Follow Figure 2 of Are Emergent Abilities of Large Language Models a Mirage? At a fixed prefix, the probability of a target phrase equals the product of successive conditional probabilities. If each is q, a 50% phrase probability requires q=0.5^(1/L). For one token this is 0.5. For eight it is about 0.917. This identity concerns sampled strings. Greedy generation instead requires a sequence of positive top-choice margins. Compute both at the same checkpoints and avoid taking a product of averages across prompts.

</details>

```python
for checkpoint in checkpoints:
    for x in heldout:
        logp, margins = forced_path(checkpoint, x, signoff_ids)
        for length in (1, 2, 4, 8):
            probability = exp(sum(logp[:length]))
            greedy = min(margins[:length]) > 0
            log(x.id, checkpoint.step, length, probability, greedy)
compare_first_crossings_including_never()
```

**Try to break it** · Use the same eight-token target truncated for scoring, along with an unrelated phrase and a habit-free update. Verify that sampling uses the unmodified model distribution and report whether answer quality fell.

**Hand in** · Submit exact-match, margin and prefix-probability curves. Pass by deriving the 0.917 threshold, specifying a change-point rule before evaluation and keeping never-crossing runs visible. State whether a geometry change predicts behavior on unused prompts.

**Transfer** · Replace the phrase with a sequence of eight attributes describing a synthetic image. Distinguish improvements on each attribute from all-or-nothing caption scoring.

**Compute** · Use CPU for a smooth logistic simulator. On 24 GB train rank-one adapters on Qwen2.5-0.5B with twenty saved adapter checkpoints and 64 held-out prompts per seed.


<a id="stage-14"></a>

## Stage 14 · Multimodal

<a id="12-1-first"></a>

### 12.1 · CLIP and SigLIP from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/01_%5B12.1%5D_CLIP_and_SigLIP_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=12.1&part=1) · [New option · 12.8 Adversarial Images](http://127.0.0.1:18505/?section=12.8&part=1) · core · [Research anchor](https://arxiv.org/abs/2303.15343)

Background · [0.2](#0-2-first) · [1.1](#1-1-first)

**If two captions in a batch truthfully describe the same image, which part of the contrastive gradient pushes a correct match away?**

<details><summary>Forecast and intuition</summary>

Repeat semantic classes without duplicating pixels. I expect diagonal supervision to hurt retrieval of unseen paraphrases as the number of valid captions per image rises. I would revise this if the deficit disappears after matching the sigmoid intercept and batch composition, or if it occurs only under exact-pair scoring.

Read the SigLIP loss pseudocode and Section 4.8. For one image and B captions with m true matches, a shared constant logit b minimizes summed binary cross-entropy at sigmoid(b)=m/B. For 0&lt;m&lt;B the optimum is b=log(m/(B−m)). With varying logits the marginal-prevalence formula can initialize the bias. It need not minimize the actual loss. At B=8 the optimum moves from −1.95 for one match to −1.10 for two. A softmax over captions ignores this common shift. At equal scores its gradient on an off-diagonal true match is +1/8 for a diagonal target and 1/8−1/2 for a uniform two-positive target. Work out the transpose direction separately. Pair identity and semantic equivalence are distinct retrieval tasks.

</details>

```python
valid = equal_meaning(image_factors, caption_factors)
assert valid.any(1).all() and valid.any(0).all()
scores = scale * unit(images) @ unit(text).T
target = valid.float() if semantic else eye(len(images))
p = target.mean()
assert 0 < p < 1
bias = initial_bias(log(p / (1 - p)))
binary = bce_logits(scores + bias, target, reduction="sum") / len(images)
rows = soft_cross_entropy(scores, normalize_rows(target))
cols = soft_cross_entropy(scores.T, normalize_rows(target.T))
loss = binary if sigmoid_run else (rows + cols) / 2
```

**Try to break it** · Compare diagonal and semantic targets on identical batches, including a one-positive control. Split by scene and phrasing family. Hold processed pairs fixed, track actual optimization steps and compare gradient norms before tuning learning rates.

**Hand in** · Submit a four-cell loss-by-target plot with seed-level uncertainty. Pass by recovering the sign reversal analytically and by autodiff, then reconciling exact-pair and semantic recall even if the preferred loss changes.

**Transfer** · In 12.6, deranging captions can preserve meaning. Estimate that collision rate before treating every mismatched pair as negative.

**Compute** · Start on CPU with 2,048 rendered shapes and 64-dimensional vectors. On 24 GB, cache frozen tower embeddings once and train projection heads in batches of 128. A larger run can resample negatives across corpora.

<a id="12-2-first"></a>

### 12.2 · CLIP Features, SAEs and Typographic Attacks

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/02_%5B12.2%5D_CLIP_Features_SAEs_and_Typographic_Attacks.md) · [Current lesson](http://127.0.0.1:18505/?section=12.2&part=1) · optional · [Research anchor](https://distill.pub/2021/multimodal-neurons/)

Background · [12.1](#12-1-first) · [1.3.3](#1-3-3-first)

**Can the same feature intervention reduce misleading printed-word effects and preserve the ability to read a label when reading is the task?**

<details><summary>Forecast and intuition</summary>

I predict that broad suppression of print-sensitive latents will help object recognition under conflicting labels while damaging legitimate reading. A feature edit preserving both on unseen fonts and object families would challenge this tradeoff. An advantage restricted to one ink color suggests a visual confound.

Study the typographical attacks in Goh and colleagues’ Distill article. Construct a crossed design from two independent variables, pictured object O and printed word W. Use the same image for two tasks with distinct text prompts. For conflict images, score object margin m_O=score(picture of O)−score(picture of W) and label margin m_W=score(word W)−score(word O). A blanket change of preference for O raises the first and can lower the second. For each task estimate the paired edited-minus-base change. On truthful cards O=W, so use a preregistered distinct foil for both contrasts. On blanks and unreadable cards define only the object margin against that foil. Counterbalance foil and option order within scene.

</details>

```python
for scene in heldout:
    card = render_frozen_condition(scene)
    foils = distinct_foils(scene, card)
    h = capture_vision(card, site)
    f = sae.encode(h)
    edited = h - f[..., feature, None] * decoder[feature]
    for state in (h, edited, matched_random_edit(h)):
        embedding = unit(resume_vision(state))
        scores = embedding @ unit(scene.prompt_embeddings).T
        reading = word_margin(scores, foils) if card.readable else None
        log_pair(scene.id, state, object_margin(scores, foils), reading)
```

**Try to break it** · Select features on development images. Preserve the SAE residual using a direct vector subtraction. Include same-area scrambled glyphs, blank cards, truthful cards and an edit matched for activation-weighted norm. Measure whether the unedited model can read the cards above chance before claiming preserved reading.

**Hand in** · Deliver a paired tradeoff curve with scene-clustered intervals. Predeclare acceptable losses on plain objects and reading. Pass by applying the same rule to every candidate and correctly allowing that none qualifies.

**Transfer** · Connect to 12.5 by asking whether a conflicting caption changes routing or simply changes the requested task. For assistive reading, the label can be the intended answer.

**Compute** · Use synthetic diagrams and 128 paired backgrounds on CPU first. On 24 GB, freeze CLIP ViT-B/32, stream one hook at a time and fit a small SAE on detached vectors. Additional fonts increase evaluation diversity cheaply.

<a id="12-3-first"></a>

### 12.3 · Build a Mini VLM on SigLIP and GPT-2

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/03_%5B12.3%5D_Build_a_Mini_VLM_on_SigLIP_and_GPT-2.md) · [Current lesson](http://127.0.0.1:18505/?section=12.3&part=1) · core · [Research anchor](https://arxiv.org/abs/2301.12597)

Background · [1.2](#1-2-first)

**Does compressing an image into learned prefix queries lose object identity, spatial binding or merely a slot order that GPT-2 expects?**

<details><summary>Forecast and intuition</summary>

For a frozen tower and language model I expect one pooled query to retain a color histogram more readily than the color bound to a requested shape. I would reconsider if a one-query representation transfers binding to new combinations as reliably as multiple queries across matched training budgets.

Read BLIP-2 Section 3, especially the learnable queries and projection into soft visual prompts. Borrow that interface for a smaller experiment. Make paired scenes with the same two shapes and colors but opposite assignments. A bag-of-attributes predictor must give the same answer to both. On balanced binary choices its accuracy is ½, while simultaneous success on both is impossible for a deterministic fixed answer. A single real vector can encode multiple facts, so query count alone is no proof of an information bound.

</details>

```python
tokens = frozen_tower(scene_batch)
slots = cross_attention(learned_queries, tokens, tokens)
prefix = projector(slots)
base = answer_margins(gpt, prefix, questions)
order = permutation(prefix.shape[1])
scrambled = answer_margins(gpt, prefix[:, order], questions)
for j in range(prefix.shape[1]):
    hybrid = replace_slot(prefix, j, prefix[paired_scene, j])
    save_shift(j, answer_margins(gpt, hybrid, questions) - base)
```

**Try to break it** · Use fixed prefix length at the decoder by masking unused slots with a documented position-ID rule. Compare attention pooling with mean pooling and a matched-width MLP. During permutation tests preserve text positions. Train an order-randomized variant to distinguish reliance on slot position from irreversible loss.

**Hand in** · Bring a binding-versus-inventory plot and an example where a slot swap moves both requested and unrelated attributes. Pass by computing pair success on unseen assignments and distinguishing an uninformative tower from a failed bridge using a tower-only probe.

**Transfer** · The same bottleneck appears when 14.3 compresses visual states before planning. A goal description requiring a particular object-color binding can expose the lost information.

**Compute** · Cache grid features for 4,096 synthetic scenes. Start with a CPU linear decoder. On 24 GB freeze SigLIP-base and GPT-2, train only one bridge at a time with 1, 4 and 8 queries, and accumulate gradients over microbatches.

<a id="12-4-first"></a>

### 12.4 · Visual Token Flow in Real VLMs

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/04_%5B12.4%5D_Visual_Token_Flow_in_Real_VLMs.md) · [Current lesson](http://127.0.0.1:18505/?section=12.4&part=1) · optional · [Research anchor](https://proceedings.mlr.press/v306/krojer26a.html)

Background · [12.1](#12-1-first) · [12.3](#12-3-first) · [7.1](#7-1-first) · [1.4.1](#1-4-1-first)

**When a visual token retrieves a compelling phrase from a language reference bank, can the phrase predict what swapping that token will do?**

<details><summary>Forecast and intuition</summary>

A larger reference bank should raise best cosine similarities even under irrelevant pairings. I expect the most persuasive discoveries to survive a bank-size correction and predict the sign of a swap. Equal prediction accuracy after shuffling the phrase identities would undermine that interpretation.

Read LatentLens Figure 2 and Sections 4.3–4.5. A visual state can retrieve contextual reference tokens from another layer. If N independent null scores have cumulative distribution F, the maximum has distribution F(t)^N. With a 1% single-comparison exceedance rate, 100 independent references produce at least one exceedance about 63% of the time. Contextual vectors are dependent, so estimate a null by resampling whole descriptions and matching layer, token count and source position. The empirical tail rank is a valid randomization p-value only if the observed and null banks are exchangeable under the conditional null and selection has been accounted for. Keep the descriptive sentence distinct from the retrieved token.

</details>

```python
bank = encode_reference_texts(frozen_model, reference_layers)
for scene in evaluation_scenes:
    visual = aligned_token(scene, site, region)
    hit = best_cosine(visual, bank)
    null = [best_cosine(visual, b).score for b in matched_distractor_banks]
    tail_rank = (1 + sum(s >= hit.score for s in null)) / (1 + len(null))
    prediction = frozen_phrase_rule(hit.sentence, scene.options)
    delta = answer_margin(swap_region(scene, donor)) - answer_margin(scene)
    record(scene.id, tail_rank, prediction, sign(delta))
```

**Try to break it** · Before scoring, define whether the phrase predicts the outgoing or incoming token and orient the expected margin accordingly. One concrete rule predicts a decrease in the recipient’s object margin when a matching phrase is removed. Compare background swaps and equal-size banks of unrelated captions. Reserve images for final testing after layer choice.

**Hand in** · Submit a retrieval gallery containing failures and an out-of-sample sign table. Pass by reproducing the null inflation and reporting coverage when the phrase rule abstains. A descriptive neighbor alone earns no causal claim.

**Transfer** · Use the same maximum-selection correction for 13.5 when choosing a concept map from many layers.

**Compute** · Use a 0.5B-class compatible VLM on 24 GB, one image at a time, retaining a few positions. CPU chunked cosine search on cached features handles banks of 100 to 10,000 descriptions.

<a id="12-5-first"></a>

### 12.5 · Object Hallucination and Modality Arbitration

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/05_%5B12.5%5D_Object_Hallucination_and_Modality_Arbitration.md) · [Current lesson](http://127.0.0.1:18505/?section=12.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2311.16922)

Background · [12.4](#12-4-first) · [7.1](#7-1-first) · [1.4.1](#1-4-1-first)

**If visual contrastive decoding lowers hallucination on absent-object questions, did it recover visual evidence or just make “no” easier to emit?**

<details><summary>Forecast and intuition</summary>

I expect a subset of models to improve specificity while losing sensitivity. A gain in discrimination over a threshold-tuned baseline, preserved under rewording and localized to the true object, would support a stronger evidence-based account.

Use Equation 3 and the adaptive plausibility constraint in the visual contrastive decoding paper. Let m be the yes-minus-no logit margin on the clean image and m′ the same contrast after distortion. Before candidate masking, the modified margin is m+α(m−m′). At m=0.4, m′=1.2 and α=1, the answer flips from yes to no. If every margin shifts by −0.8, the ranking and AUROC stay unchanged. A threshold adjustment could reproduce that improvement. Track masking separately because it can remove one of the proposed answers altogether.

</details>

```python
clean = next_logits(model, image, question)
noisy = next_logits(model, distort(image, fixed_noise), question)
adjusted = clean + alpha * (clean - noisy)
eligible = clean.log_softmax(-1) >= clean.log_softmax(-1).amax(-1, keepdim=True) + log(beta)
restricted = adjusted.masked_fill(~eligible, -inf)
raw_margin = contrast(adjusted, yes_id, no_id)
status = valid_choices(eligible, yes_id, no_id)
record(pair_id, raw_margin, status, argmax(restricted), ground_truth)
```

**Try to break it** · Verify both candidate strings tokenize as intended in context. Record out-of-set predictions. Compare a validation-tuned clean threshold at matched false-positive rate with full decoding and the unmasked margin. Hold out categories and test image corruption restricted to background versus object with equal pixel energy.

**Hand in** · Submit sensitivity, specificity, AUROC, calibration and answer coverage, with intervals resampling images. Pass by separating gains due to ranking, threshold and candidate removal. Reject claims about visual arbitration when a constant offset explains the result.

**Transfer** · Apply the same distinction to 12.2. A generic preference for ignoring print can change average accuracy without better task discrimination.

**Compute** · Run two forward passes sequentially on a small VLM in 24 GB, caching logits for 200 balanced image-question pairs. Sweep α and β on CPU without regenerating answers. Additional seeds test sensitivity to distortion.

<a id="12-6-first"></a>

### 12.6 · Multimodal SAEs, Transcoders and Crosscoders

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/06_%5B12.6%5D_Multimodal_SAEs_Transcoders_and_Crosscoders.md) · [Current lesson](http://127.0.0.1:18505/?section=12.6&part=1) · optional · [Research anchor](https://transformer-circuits.pub/2024/crosscoders/index.html)

Background · [1.3.3](#1-3-3-first) · [6.1](#6-1-first) · [12.3](#12-3-first) · [12.4](#12-4-first)

**How easily can a joint dictionary mistake alignment of correlated concepts for a genuinely shared object feature?**

<details><summary>Forecast and intuition</summary>

If red always accompanies circles during dictionary training, I expect high image-to-text alignment and confident but conflicting feature names. Crossed test scenes should distinguish a shape feature from a color shortcut. Consistent cross-modal effects on held-out combinations across independent fits would weaken the shortcut account.

Read Sparse Crosscoders Sections 2.1 and 4 for the role of decoder-slice penalties. With standardized binary factors c and s having correlation ρ, their Gram matrix has eigenvalues 1+ρ and 1−ρ. At ρ=1 the data constrain only one direction. At ρ=0.98 the condition number is 99. A regularizer can then choose a convenient decomposition even when the data barely distinguish color and shape. This is a property of the experimental design before any SAE is trained.

</details>

```python
V, T = standardized_modal_blocks(train_pairs)
coder = fit_shared_code(V, T, slice_penalty)
for color, shape in full_factorial:
    image, caption = heldout_pair(color, shape)
    h = coder.encode(image_state(image), text_state(caption))
    hv = coder.encode(image_state(image), mean_text)
    ht = coder.encode(mean_image, text_state(caption))
    reconstructed = coder.decode_text(hv)
    save(color, shape, h, hv, ht, read_shape(reconstructed))
```

**Try to break it** · Treat missing-block encoding as a distribution shift. Train a version with random modality dropout and compare a separate image-only linear map. Use random derangements. Test color-preserving, shape-breaking derangements on the balanced factorial holdout containing both shapes in each color. With perfect training confounding such a swap on training support is impossible. Match selected features across seeds using development data alone.

**Hand in** · Return a two-by-two activation table and a conditional transfer score within each color. Pass by deriving the rank failure at perfect correlation and showing which new combinations identify the direction. For a mechanistic claim also perturb the candidate at a live VLM site and measure the answer contrast.

**Transfer** · Use 12.1 to count how many apparent negatives preserve one attribute. In a fairness audit, incomplete crossing of occupation and appearance creates the same statistical ambiguity.

**Compute** · Use 8,000 cached token pairs reduced to two 256-dimensional blocks. Fit 1,024 latents on CPU or a 24 GB GPU with three seeds. Repeat at full width only after confirming the collapse at perfect correlation.

<a id="12-7-first"></a>

### 12.7 · Dense Vision Features - DINO and SAM

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter12_vlm_interpretability/instructions/pages/07_%5B12.7%5D_Dense_Vision_Features_DINO_and_SAM.md) · [Current lesson](http://127.0.0.1:18505/?section=12.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/2309.16588)

Background · [12.1](#12-1-first) · [0.7](#0-7-first)

**Are high-norm background tokens carrying global information, and does removing them improve segmentation for the wrong reason?**

<details><summary>Forecast and intuition</summary>

I expect unusually large background vectors to influence global predictions more than their pixel area suggests. I would retract a unique storage interpretation if equal-norm ordinary patches shifted the same outputs just as much or if effects disappeared after matching distance from the object.

Start at Figure 7 of Vision Transformers Need Registers. Register tokens enter the trained sequence separately from the image grid. Masking a patch at inference cannot recreate training with registers. For h=ru, with unit direction u and radius r, a first-order logit change under radius replacement is (r′−r)∇f·u. A direction replacement at fixed norm gives r∇f·(u′−u). Their different scale factors make a zero ablation difficult to interpret. Measure the actual finite interventions and inspect whether normalization immediately removes a radial edit.

</details>

```python
h = capture(image, input_site)
patch_ids = grid_only(model_layout)
j = flagged_background(h, patch_ids, segmentation)
k = matched_control(h, j, segmentation)
radial = norm(h[k]) * unit(h[j])
angular = norm(h[j]) * unit(h[k])
for value in (h[j], radial, angular, h[k]):
    output = resume(replace(h, j, value))
    save(image.id, classification(output), boundary_score(output))
```

**Try to break it** · Train simple frozen-feature global and dense readouts on separate scenes. In a SAM comparison keep click prompts fixed and use its native decoder. Align image coordinates before comparing maps, and exclude special tokens from every grid. Compare register-trained and ordinary checkpoints descriptively because training history differs.

**Hand in** · Submit a radius-by-direction factorial table with global margin, region IoU and boundary error. Pass by reproducing the identity intervention, tracing the change across one normalization layer and checking equally salient foreground and background controls. Explain a null radial result.

**Transfer** · Carry this decomposition to 13.5. A dot-product heatmap can highlight a large vector without semantic matching.

**Compute** · Start with CPU synthetic grids and exact masks. On 24 GB process DINOv2-small with and without registers sequentially, then one SAM ViT-B image at a time. Cache only selected layers for 80 scenes.

<a id="15-5-first"></a>

### 15.5 · VLM LoRA

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter15_peft_misalignment/instructions/pages/05_%5B15.5%5D_VLM_LoRA.md) · [Current lesson](http://127.0.0.1:18505/?section=15.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2310.03744)

Background · [12.1](#12-1-first) · [12.3](#12-3-first) · [15.1](#15-1-first)

**After visual instruction tuning, is the gain carried by better visual representations, a decoder that reads them differently, or a specific pairing of both?**

<details><summary>Forecast and intuition</summary>

I expect some answer-format gains to survive image shuffling. A gain in sensitivity to changed image evidence that appears only with both adapted modules would instead suggest co-adaptation. Reject this narrower explanation if the language-only swap fully reproduces that sensitivity.

Start from the connector and response-format discussion in Improved Baselines with Visual Instruction Tuning. Train projector and language adapters jointly. Evaluate four combinations of trained and base modules with the encoder frozen. On a paired image change from blue to red, let g be the increase in red-versus-blue log odds. The interaction g₁₁−g₁₀−g₀₁+g₀₀ measures how much the gain from one adapter depends on the other. Scores 1, 2, 2 and 5 in order 00, 10, 01, 11 give an interaction of two. Swapping modules can introduce distribution shift, so add separately trained baselines.

</details>

```python
for p, l in product((0, 1), repeat=2):
    model = assemble(encoder, projector[p], decoder[l])
    for pair in sealed_pairs:
        red = answer_margin(model, pair.red)
        blue = answer_margin(model, pair.blue)
        scores[p, l, pair.id] = red - blue
ids = checked_unique_ids(sealed_pairs)
arms = {(p,l): array([scores[p,l,i] for i in ids]) for p,l in product((0,1), repeat=2)}
interaction = arms[1,1] - arms[1,0] - arms[0,1] + arms[0,0]
interval = paired_scene_bootstrap(interaction)
```

**Try to break it** · Freeze answer vocabulary, compare blank and mismatched images and monitor visual-token norms. Reverse the displayed choice order and verify each module against an unmerged reference.

**Hand in** · Deliver all four response curves and paired uncertainty by scene. Pass if a pure format-only synthetic improvement produces no image contrast, and module compatibility is tested before interpreting the interaction.

**Transfer** · Repeat on audio clips with pitch changes and fixed text labels. The swap logic applies to an audio projector without assuming shared semantics across encoders.

**Compute** · Use the mini VLM from 12.3 with 200 scenes on 24 GB. Cache frozen visual embeddings, fit rank-four adapters and load one module combination per evaluation.

<a id="13-1-first"></a>

### 13.1 · Diffusion Models and Cross-Attention Attribution

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/01_%5B13.1%5D_Diffusion_Models_and_Cross-Attention_Attribution.md) · [Current lesson](http://127.0.0.1:18505/?section=13.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2210.04885)

Background · [0.2](#0-2-first) · [1.1](#1-1-first) · [12.1](#12-1-first)

**Could a prompt token keep exactly the same spatial attention map while changing the sign of its contribution to denoising?**

<details><summary>Forecast and intuition</summary>

I expect overlap with the object mask to predict where some noun effects occur, but poorly predict their sign. A signed value-write estimate should improve sign prediction on small updates. I would redraw that conclusion if it fails on unseen bindings or if an equally accurate estimate comes from shuffling value vectors.

Use the aggregation schematic in What the DAAM. For query position p, a head writes y_p=Σⱼ a_pj W_O v_j. With queries and keys frozen, replacing only value j changes that write by a_pj W_O Δv_j. At weight 0.8, a projected value changing from +2 to −2 changes the projected write by −3.2 and leaves the attention probabilities untouched. At a later nonlinear readout the corresponding first-order estimate also needs its gradient. Spatial interpolation and averaging can conceal cancellation across heads or time.

</details>

```python
state = capture_conditional_branch(x_t, prompt, head)
A, V = state.pattern, state.values
delta = donor_values[j] - V[j]
write_change = A[:, j, None] * project_head(delta)
for amount in (0.0, 0.1, 0.5, 1.0):
    edited = value_only_resume(state, j, amount * delta)
    assert allclose(edited.pattern_here, A)
    estimate = amount * inner(target_gradient, write_change)
    log(amount, estimate, score(edited) - score(state))
```

**Try to break it** · Use a fixed-noise, fixed-time denoiser score such as the predicted clean-image color contrast in a known region. Keep the unconditional guidance branch unchanged. Check token spans for split words. Compare with equal-magnitude changes to unrelated tokens and a real prompt edit which allows rerouting.

**Hand in** · Submit three aligned panels showing attention, signed prediction and measured effect. Pass by recovering the exact local write change to numerical tolerance and explaining a downstream mismatch with an amplitude sweep. Include an absent-object case.

**Transfer** · Repeat the signed-write calculation on a label-reading head from 12.2. The same attention pattern can support or oppose the requested object.

**Compute** · Use a tiny colored-shape denoiser on CPU. On 24 GB, run Stable Diffusion 1.5 at 384 pixels and retain one cross-attention block at one step. Recompute upstream states instead of storing an entire trajectory.

<a id="13-2-first"></a>

### 13.2 · Denoising-Time Causal Patching

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/02_%5B13.2%5D_Denoising-Time_Causal_Patching.md) · [Current lesson](http://127.0.0.1:18505/?section=13.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2010.02502)

Background · [13.1](#13-1-first) · [1.4.1](#1-4-1-first)

**Is a reported critical denoising step a property of the model, or a consequence of how the sampler spaces its updates?**

<details><summary>Forecast and intuition</summary>

I expect the peak step number to change under resampling and the vulnerable interval to agree more closely in log signal-to-noise coordinates. If alignment in noise level fails even on shared timesteps, inspect accumulated state differences and scheduler coefficients before labeling a semantic phase.

Read DDIM Sections 4.1–4.2. For cumulative signal power a_t, write x_t=√a_t x₀+√(1−a_t) ε. The noise coordinate λ_t=log(a_t/(1−a_t)) is invariant to how many inference steps you choose. Under a deterministic ε-prediction step to a cleaner s, a fixed change Δε induces Δx_s=[√(1−a_s)−√(a_s/a_t)√(1−a_t)]Δε when x_t is held fixed and clipping is off. Check a_t=0.2 and a_s=0.8 to obtain −3/√5 times Δε, approximately −1.342Δε. A longer jump can magnify a change before any further denoising.

</details>

```python
for grid in (coarse, fine):
    path = ddim(seed_noise, prompt, grid, eta=0, clip=False)
    for t, s in consecutive_pairs(grid):
        x = path[t]
        eps = predict_noise(x, t, prompt)
        delta = patched_noise(x, t, donor[grid, t]) - eps
        local = step(x, eps + delta, t, s) - step(x, eps, t, s)
        end = resume(path, t, eps + delta)
        save(grid, logsnr(t), norm(local), score(end) - score(path))
```

**Try to break it** · Pick nested grids with common endpoints. Build donors separately at each grid and compare with a single shared-state, common-jump check. Include identity swaps, wrong-region controls and a perturbation normalized to equal local step magnitude. Never divide by nearly zero effects.

**Hand in** · Deliver a marked plot in both step index and λ, with paired seed intervals. Pass by deriving the coefficient and verifying it against the scheduler before attributing any remaining discrepancy to later computation.

**Transfer** · In 14.2, compare physical seconds with frame number under different frame rates. Both tests ask which coordinate system supports a stable claim.

**Compute** · Start with CPU scalar DDIM arithmetic. On 24 GB run 12-step and 24-step trajectories sequentially using four common sites and eight paired seeds. Scale only the number of independent seeds once validated.

<a id="13-3-first"></a>

### 13.3 · Concept Directions and Diffusion LoRA

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/03_%5B13.3%5D_Concept_Directions_and_Diffusion_LoRA.md) · [Current lesson](http://127.0.0.1:18505/?section=13.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2311.12092)

Background · [13.1](#13-1-first) · [15.1](#15-1-first) · [9.1](#9-1-first) · [0.7](#0-7-first)

**Two concept sliders add linearly to a weight matrix. Should their visible effects on style and object count add as well?**

<details><summary>Forecast and intuition</summary>

I expect modest local additivity for small doses and larger deviations when adapters act on the same features or the same denoising interval. If interactions vanish after replacing a nonlinear aesthetic scorer with direct geometric measurements, the apparent conflict may live in the evaluator.

Study Concept Sliders Figure 6 and the low-rank parameter update. Let W(a,b)=W₀+aB₁A₁+bB₂A₂. Swapping the order of the two additions preserves W up to rounding. The generated-image statistic f can still have mixed curvature. Its factorial contrast I=f(a,b)−f(a,0)−f(0,b)+f(0,0) approximates ab times a mixed derivative for small doses. For the toy readout f=(1+a+b)², unit doses give I=9−4−4+1=2. This happens without any parameter-order effect.

</details>

```python
for seed in heldout_seeds:
    noise = draw(seed)
    for d in (0.25, 0.5, 1.0):
        scores = {}
        for a, b in ((0,0), (d,0), (0,d), (d,d)):
            weights = fresh_base_plus(a * update_A, b * update_B)
            scores[a,b] = metrics(sample(noise.clone(), weights))
        interaction = scores[d,d] - scores[d,0] - scores[0,d] + scores[0,0]
        record(seed, d, interaction, interaction / d**2)
```

**Try to break it** · Train on harmless, independently varied line thickness and palette. Compare adapters with similar update norms but different subspace overlap. Verify each run starts from the same base parameters and scheduler state. Recheck mixed precision by merging in float32 on a small block.

**Hand in** · Submit a four-image matched panel and an interaction-versus-dose curve for two target properties and one unrelated property. Pass by showing that reverse merge order agrees numerically and localizing any visible interaction to sampler, decoder or scorer using intermediate measurements.

**Transfer** · In 12.3, the same factorial test distinguishes a bridge that binds two attributes from a score that merely rewards their union.

**Compute** · Use a tiny shape model and rank-four updates on CPU. For 24 GB run one frozen SD 1.5 backbone with switchable adapters and sequential decoding. Save seeds, update scales and exact merge rules.

<a id="13-4-first"></a>

### 13.4 · Sparse Autoencoders for Diffusion Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/04_%5B13.4%5D_Sparse_Autoencoders_for_Diffusion_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=13.4&part=1) · optional · [Research anchor](https://www.goodfire.com/research/painting-with-concepts)

Background · [1.3.3](#1-3-3-first) · [6.1](#6-1-first) · [13.1](#13-1-first) · [13.3](#13-3-first)

**When a diffusion SAE feature seems associated with a disparity, does the causal effect reside in one atom, a group that travels together or the scoring instrument?**

<details><summary>Forecast and intuition</summary>

I expect an appealing single feature to lose coverage across dictionary seeds and prompt paraphrases. A grouped edit may generalize better at matched perturbation norm. I would withdraw the claim if the effect appears only in one automated evaluator or follows changes in overall image quality.

Read Goodfire’s Features and factors discussion. Their SDXL-Turbo example combines a patch-level BatchTopK SAE with nonnegative matrix factorization. For patch activations Z≈WH, row k of H defines a bundle of atoms whose local contribution is W_pk H_k. Scaling W[:,k] by c and dividing H[k] by c leaves that product unchanged. Remove the product’s decoded write, preserving the original reconstruction residual. Scaling a single factor loading in isolation makes intervention magnitude arbitrary.

</details>

```python
encode = freeze_inference_rule(sae, development_thresholds)
W_dev, H = fit_nonnegative_factors(encode(dev_patches), rank)
k = select_factor_on_development(W_dev, H, dev_labels)
for item in held:
    X = intact_patches(item)
    W = nonnegative_least_squares(encode(X), fixed_basis=H)
    delta = (W[:, k, None] * H[k]) @ decoder_without_bias
    radius = norm(delta)
    for condition, raw in [("intact", 0*delta), ("bundle", delta), *controls(item)]:
        edit = raw if norm(raw) == 0 else raw * (radius / norm(raw))
        record_cost(item, condition, radius, norm(edit))
        rendered = resume_same_noise(item, X - edit)
        log_pair(item.seed, item.prompt_family, condition, blinded_scores(rendered))
```

**Try to break it** · Match factors across seeds on development prompts only. Keep the absolute firing threshold fixed at evaluation to avoid held-batch dependence. Use the norm of the literal bundle removal as the comparison budget within each item. A fixed radius across items tests a direction at that dose. If a control is zero at positive budget, record an unmatched sham. Keep all zero edits in the assigned denominator. Use fully clothed adult occupational portraits and score occupational cues, stereotyped framing and image quality independently. For unwanted exposure or nudity disparities use only authorized pre-existing aggregate audit labels, with missing and filtered outputs separately counted. Never infer identity from appearance. Compare automated image ratings with blinded human judgments where available.

**Hand in** · Submit same-seed paired differences across explicitly varied prompt descriptors, conditional coverage and a factor-stability table. Pass by separating the baseline gap, the intervention effect on that gap and uncertainty across prompt families. A causal claim on the portrait task cannot establish a mechanism for a separate historical audit.

**Transfer** · Link to 12.6 by testing whether factors track a prompt’s wording or the actual rendered occupation.

**Compute** · Develop on exact shape masks on CPU. On 24 GB, freeze a local SD 1.5 model and stream one block into a compact SAE. Treat the linked SDXL-Turbo setup as a distinct optional replication.

<a id="13-5-first"></a>

### 13.5 · Diffusion Transformers and ConceptAttention

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/05_%5B13.5%5D_Diffusion_Transformers_and_ConceptAttention.md) · [Current lesson](http://127.0.0.1:18505/?section=13.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2502.04320)

Background · [1.1](#1-1-first) · [13.1](#13-1-first)

**If you add a synonym to the concept list without changing the image, can the segmenter suddenly lose the original object?**

<details><summary>Forecast and intuition</summary>

I expect a thresholded concept map to shrink when a close synonym is added, even if the image tokens stay fixed. Grouping synonymous labels may recover recall. A change in the raw target score after rerunning the concept pathway would indicate additional competition inside the network.

Inspect ConceptAttention Equations 7 and 11 and the space-versus-softmax ablation. The output-space readout compares a patch vector with concept vectors. In a frozen two-concept example with scores (2,0), a softmax over concepts gives target probability 0.881. Duplicate the first score and its individual share falls to 0.468, below a 0.5 threshold. Summed duplicates recover 0.937, which still differs from the original because their combined prior increased. Subtract log 2 from each duplicated score to preserve its family’s total weight exactly.

</details>

```python
S = output_vectors @ concept_vectors.T
base = softmax(S, dim=-1)
expanded = concat([S, S[:, :1]], dim=-1)
naive = softmax(expanded, dim=-1)
expanded[:, [0, -1]] -= log(2)
corrected = softmax(expanded, dim=-1)
group = corrected[:, 0] + corrected[:, -1]
assert allclose(group, base[:, 0])
compare_masks(base[:, 0], naive[:, 0], group, truth)
```

**Try to break it** · Run frozen readout duplication first. Then rerun with a real synonym, an unrelated word and an absent object. Record raw scores and changes in image outputs to distinguish postprocessing from contextual mixing. Compare exact masks with independently defined approximate masks and retain false-positive examples.

**Hand in** · Submit per-image IoU, calibration and area changes at one fixed threshold selected before testing. Pass by deriving the duplicate correction, verifying it numerically and explaining why it need not work for genuine synonyms.

**Transfer** · In 12.1, multiple valid captions alter the positive prior. In 12.4, increasing the number of references changes the extreme-value baseline.

**Compute** · Use cached concept and patch vectors on CPU or a tiny joint-attention denoiser trained on shapes. On 24 GB, test a compatible medium checkpoint one sample at a time with cached text embeddings. Disclose any omitted text encoder.

<a id="13-6-first"></a>

### 13.6 · Autoregressive Image Tokens

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter13_image_generation_interpretability/instructions/pages/06_%5B13.6%5D_Autoregressive_Image_Tokens.md) · [Current lesson](http://127.0.0.1:18505/?section=13.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/1711.00937)

Background · [0.5.1](#0-5-1-first) · [1.1](#1-1-first)

**How far can an image feature move before a discrete code changes, and how much of a resulting edit comes from the autoregressive continuation?**

<details><summary>Forecast and intuition</summary>

I predict a small encoder-space margin will explain which locations switch under perturbation better than code frequency. I expect some early switches to matter mainly because subsequent tokens are regenerated. A similar effect with a frozen suffix would instead implicate the image decoder.

Use the nearest-neighbor assignment in Neural Discrete Representation Learning, Equations 1–2. Let e_i be the nearest code to z. The distance to the bisector with e_j is d_ij=(‖z−e_j‖²−‖z−e_i‖²)/(2‖e_j−e_i‖). The minimum over distinct competing codes gives the radius of guaranteed assignment stability away from ties. In one dimension with codes 0 and 4 and z=1.8, the radius is 0.2. In two dimensions e_i=(0,0), z=(1,0), e_j=(−0.2,0), e_k=(2.4,0). The runner-up j is closer than k but its boundary is 1.1 away. The k boundary is only 0.2 away.

</details>

```python
sq = squared_distance(z, codebook)
i = argmin(sq)
sep = norm_rows(codebook - codebook[i])
valid = where(sep > tolerance)
radii = (sq[valid] - sq[i]) / (2 * sep[valid])
j = valid[argmin(radii)]
direction = unit(codebook[j] - codebook[i])
for scale in (0.99, 1.01):
    check_assignment(z + scale * min(radii) * direction)
compare_fixed_suffix_and_resampled_suffix(i, j, common_uniforms)
```

**Try to break it** · Exclude tied or duplicate codes and test random directions of the same length. Perturb one latent before decoding, keeping the suffix fixed. Then regenerate both suffixes using shared sampling uniforms. Report spatial changes inside and outside the selected patch, checking whether the forced prefix is extremely unlikely under the prior.

**Hand in** · Submit a scatterplot of measured switch distance against the analytic radius plus one decomposition of direct and regenerated effects. Pass by predicting the first boundary on held-out latent vectors and documenting any ties. Pixel-space robustness needs an additional encoder analysis.

**Transfer** · In 14.7 a discrete world model can cross the same boundary and then compound a small state discrepancy over an imagined rollout.

**Compute** · Use CPU two-dimensional codebooks first. A 128-entry VQ tokenizer and an 8×8 token grid on synthetic icons fit a small local training run. On 24 GB sample several coupled suffix pairs sequentially.


<a id="stage-15"></a>

## Stage 15 · World models and convergence

<a id="1-5-3-first"></a>

### 1.5.3 · OthelloGPT

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/33_othellogpt/) · optional · [Research anchor](https://www.neelnanda.io/mechanistic-interpretability/othello)

Background · [1.3.1](#1-3-1-first)

**Does a board representation track an absolute player or the side about to move? Separate perspective change from a genuine change to a square.**

<details><summary>Forecast and intuition</summary>

A current-player encoding flips the meaning of an occupied, untouched square after an ordinary turn. An absolute color encoding need not. If a legal pass occurs the relation between move index and side may change, which can expose a parity heuristic.

Build exact legal replay including passes. For an untouched square let z be +1 for one color and −1 for the other. Let p index who acts next as a sign. The relative label is pz. With balanced independent perspective the absolute and relative labels can be uncorrelated even though they are deterministically related given p.

</details>

```python
for game in independent_games:
    for record in replay_with_side_to_move(game):
        x = cache_history(record.moves)
        for cell in unchanged_occupied(record):
            label = absolute_color(record, cell)
            save(game.id, x, label, label*record.side, cell)
compare_probes_on_heldout_games_and_passes()
```

**Try to break it** · Control for turn number, board occupancy and move legality. Verify how the actual tokenizer encodes a pass. If passes are omitted, use the rule simulator to infer the next side and label this as a distribution shift.

**Hand in** · Report separate accuracy for ordinary and pass-adjacent positions. A probe of the next legal move alone does not establish a faithful encoding of every board cell.

**Transfer** · Apply a perspective flip to egocentric video or two speakers describing the same route. Rotate the agent while leaving landmarks fixed. Predict which reported relation should reverse.

**Compute** · CPU · Begin with exact rules and mock embeddings. Optional 24 GB path with OthelloGPT hidden states pooled by game, layer and square.

<a id="14-1-first"></a>

### 14.1 · I-JEPA from Scratch

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/01_%5B14.1%5D_I-JEPA_from_Scratch.md) · [Current lesson](http://127.0.0.1:18505/?section=14.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2301.08243)

Background · [0.2](#0-2-first) · [1.1](#1-1-first)

**When a masked patch admits two equally plausible completions, how much error should a perfect deterministic latent predictor retain?**

<details><summary>Forecast and intuition</summary>

I expect a stable teacher that preserves both completions to impose a nonzero error floor. A lower error after changing teacher training can reflect disappearance of a distinction that matters for downstream use. If a truly identical masked input predicts the hidden random choice above chance on unseen groups, suspect leakage first.

Inspect I-JEPA Section 3 and Figure 4. Fix a visible context C and let a fair independent bit select between two target representations y₀ and y₁ at the same patch. For this extension use squared Euclidean loss. Expanding around μ=(y₀+y₁)/2 gives E‖p−Y‖²=‖p−μ‖²+‖y₁−y₀‖²/4. The second term is irreducible for this teacher and observation. If targets are (1,0) and (−1,0), a predictor outputting zero is optimal with loss one. A collapsed teacher could produce zero loss by discarding the distinction.

</details>

```python
left, right, mask = paired_hidden_events(seed)
x0, x1 = visible_tokens(left, mask), visible_tokens(right, mask)
assert equal(x0, x1)
y0, y1 = frozen_targets(left, right, mask)
mu = (y0 + y1) / 2
p = predict(x0, mask)
risk = (sqnorm(p - y0) + sqnorm(p - y1)) / 2
floor = sqnorm(y1 - y0) / 4
assert close(risk - floor, sqnorm(p - mu))
```

**Try to break it** · Turn off dropout, mask before context mixing and verify visible pixels after all resizing. Contrast hidden random choices with visible cues and a teacher trained without moving averages. Evaluate teacher separability on full images independently. Keep both members of each pair in one split.

**Hand in** · Submit the decomposition for every checkpoint, plus teacher rank and a balanced hidden-bit probe. Pass by detecting an intentionally leaky preprocessing variant and explaining a low-loss teacher with poor separability.

**Transfer** · In 12.5 ask whether hallucination reflects insufficient evidence or discarded information. The two failure modes require different remedies.

**Compute** · CPU suffices for 512 paired grids and a fixed teacher. On 24 GB use a narrow ViT on 64-pixel scenes with three seeds. Extract teacher states under evaluation mode after training.

<a id="14-2-first"></a>

### 14.2 · V-JEPA and Video World Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/02_%5B14.2%5D_V-JEPA_and_Video_World_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=14.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2404.08471)

Background · [14.1](#14-1-first) · [0.7](#0-7-first)

**Can a bidirectional video encoder appear to track an occluded object by looking at the frame in which it reappears?**

<details><summary>Forecast and intuition</summary>

I predict a sharp difference between post-hoc reconstruction and prefix-only prediction when motion changes randomly behind an occluder. If a prefix-only model predicts an independently sampled hidden turn above chance on new scene families, inspect data generation and tokenization before celebrating object permanence.

Use V-JEPA Figure 3 and Section 3.2. Spatial masks repeated across time reduce local copying, yet visible future context can still resolve an earlier ambiguity. Create two simulated worlds sharing every frame through t, with an independent left or right turn after t. For a balanced pair, any deterministic predictor of the hidden turn based only on that prefix must miss one member. By contrast, velocity before occlusion can be predictable in both. Score these two targets separately.

</details>

```python
for pair in split_by_world(seed):
    a, b = pair.clips
    assert equal(a[:cut], b[:cut])
    for clip in (a, b):
        prefix = encode_prefix_only(clip[:cut])
        context = encode_complete_clip(clip)
        early = trajectory_probe(prefix, time=cut-1)
        later = trajectory_probe(context, time=cut-1)
        save(pair.id, clip.turn, clip.initial_velocity, early, later)
```

**Try to break it** · Align the cut to a tubelet boundary. Ensure the prefix encoder never receives post-cut pixels through temporal convolution, interpolation, normalization or feature caching. Compare a model trained on equally long padded prefixes with full clips containing shuffled reappearances. Include deterministic straight-line motion as a positive control.

**Hand in** · Provide a timeline of available evidence and a table stratified by deterministic versus stochastic dynamics. Pass by attaining the 50% paired ceiling exactly for the random bit with identical prefix representations and deterministic guesses, while demonstrating that the visible velocity target can be decoded.

**Transfer** · Transfer this to 14.3. A state estimate using future observations may be an excellent historical reconstruction yet unusable for planning.

**Compute** · Generate 16-frame 64-pixel clips with simple graphics. CPU handles the audit on cached states. On 24 GB run a compact frozen video encoder one clip at a time and separately cache prefix-only runs. Longer videos add an optional occlusion-length sweep.

<a id="14-3-first"></a>

### 14.3 · Action-Conditioned World Models and Latent Planning

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/03_%5B14.3%5D_Action-Conditioned_World_Models_and_Latent_Planning.md) · [Current lesson](http://127.0.0.1:18505/?section=14.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2411.04983)

Background · [14.1](#14-1-first) · [14.2](#14-2-first) · [2.5](#2-5-first)

**Can a stronger trajectory optimizer reach worse real goals even when the learned dynamics and goal encoder stay frozen?**

<details><summary>Forecast and intuition</summary>

As the candidate budget grows, I expect the best predicted terminal distance to fall faster than the simulator distance. Real success may plateau or decline. A similar gap with exact model rollouts but the same goal representation would implicate the goal metric instead of dynamics error.

Read DINO-WM’s action-conditioned prediction loss and MPC discussion. Define d̂(a) as the predicted latent distance and d(a) as the distance after applying the action sequence in the simulator and encoding its final state. Choose a* minimizing d̂. The selected optimism d(a*)−d̂(a*) can be positive even when individual errors average zero. Two equally good trajectories with independent errors ±1 have expected minimum error −½, since both errors must be positive for the minimum to equal +1. More search can select more optimistic errors.

</details>

```python
pool = fixed_action_sequences(start, largest_budget)
pred = world_distance(model, start, pool, goal)
real_states = simulate_batch(start, pool)
real = distance(encode(real_states), encode(goal))
for n in budgets:
    chosen = argmin(pred[:n])
    oracle = argmin(real[:n])
    save(n, real[chosen] - pred[chosen], real[chosen] - real[oracle],
         task_success(real_states[chosen]), mean(real[:n] - pred[:n]))
```

**Try to break it** · Use nested pools for this monotonicity check. Then run CEM at matched total queries, recording every sampled trajectory. Compare random choice and exact simulator ranking, and repeat with irrelevant background colors swapped. Evaluate actual goal attainment outside the encoder.

**Hand in** · Deliver optimism, regret relative to the best candidate in each pool, and real success with intervals over reset states. Pass by exhibiting or ruling out selection bias separately from an inaccurate representation. Compare one open-loop plan with replanning after each real observation.

**Transfer** · This selection problem also appears in 12.4 when searching many description vectors and reporting the best-looking neighbor.

**Compute** · Use CPU deterministic gridworld simulation, 64 reset states and nested pools of 8 to 256 length-six sequences. On 24 GB batch latent predictions with frozen patch features. Increase scene diversity before action horizon.

<a id="14-4-first"></a>

### 14.4 · The JEPA Family

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/04_%5B14.4%5D_The_JEPA_Family.md) · [Current lesson](http://127.0.0.1:18505/?section=14.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2307.12698)

Background · [14.1](#14-1-first) · [14.2](#14-2-first)

**If a predictive encoder separates motion from content, which transformations should preserve its motion code across visual and acoustic observations?**

<details><summary>Forecast and intuition</summary>

I expect the sign of a controlled trajectory to transfer more reliably than its speed under changes in sampling rate. A model that succeeds only when frame count or carrier identity reveals the label has learned a shortcut. Comparable performance on shuffled time order would also weaken a motion-based account.

Use MC-JEPA’s shared motion and content encoder, forward–backward consistency and anti-collapse regularization as inspiration. Build a new paired task. Let a dot move with x(t)=x₀+vt and synthesize a signed, nonmusical sensor sweep whose instantaneous frequency is f₀+kx(t). Then df/dt=kv and a measured per-frame displacement is vΔt. Doubling Δt doubles displacement at unchanged physical velocity. For a +4 units/s motion, sampling every 0.25 or 0.5 seconds gives shifts of one or two units. Neither shift is an invariant velocity label.

</details>

```python
for scene in heldout_latent_paths:
    for dt in (0.25, 0.5):
        frames = render_dot(scene, interval=dt)
        sensor = render_sweep(scene, seconds_per_frame=dt)
        V = video_encoder(frames)
        A = spectrogram_encoder(sensor)
        estimate = frozen_alignment(V)
        save(scene.id, dt, speed_probe(estimate), speed_probe(A),
             flow_cycle_error(frames, reverse(frames)))
```

**Try to break it** · Define the alignment map on training pairs once and evaluate it frozen. Hold trajectory families out across both streams. Randomize dot color, starting position and carrier offset independently. Test reversed time, shuffled order and intervals withheld during training. Keep trajectories within bounds to avoid ambiguous wrapping and analyze temporal aliasing separately.

**Hand in** · Submit a cross-modal transfer matrix and a speed-versus-displacement residual plot. Pass by reproducing the units calculation, detecting a carrier-only shortcut in a planted baseline and checking that cycle consistency cannot be satisfied by constant features without failing a variance diagnostic.

**Transfer** · Reuse the physical-time control in 14.2. A plausible velocity probe can otherwise merely read a fixed capture rate.

**Compute** · Use CPU scalar sequences, 32-frame videos and nonmusical synthetic sensor arrays. On 24 GB fit small modality encoders with a shared 64-dimensional prediction space. A larger run can add independently sampled rates and dropped observations.

<a id="14-5-first"></a>

### 14.5 · Maze Transformers and World Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/05_%5B14.5%5D_Maze_Transformers_and_World_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=14.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/2312.02566)

Background · [1.5.3](#1-5-3-first) · [1.4.1](#1-4-1-first)

**If a model has learned a map of a maze, should rotating the maze and then editing a wall give the same distribution of moves as editing first and then rotating?**

<details><summary>Forecast and intuition</summary>

I expect geometric rotations to transfer better than arbitrary renamings of coordinate tokens. A failure only under new adjacency-list orderings suggests a serialization shortcut. Failure of the unedited policy itself under rotation makes it impossible to blame a failed transfer entirely on the intervention.

Read Structured World Representations in Maze-Solving Transformers Sections 3.2–3.4. For rotation g and node permutation P_g, adjacency transforms as A′=P_g A P_gᵀ. Opening edge (i,j) adds symmetric entries at ij and ji. Conjugating this update places them at (gi,gj). Compare the change in the entire next-node probability vector under an internal edit with its pulled-back rotated counterpart. Define discrepancy ½‖Δp−P_gᵀΔp′‖₁. Unnormalized logits can differ by a constant without changing moves. A single greedy path is ambiguous when several shortest paths exist.

</details>

```python
for maze, edge in reserved_pairs:
    g = sampled_grid_symmetry()
    rotated = transform(maze, g)
    p = next_node_distribution(maze)
    q = next_node_distribution(rotated)
    dp = internal_open(maze, edge) - p
    dq = internal_open(rotated, g(edge)) - q
    save(maze.id, total_variation(p, pullback(q, g)),
         l1(dp - pullback(dq, g)) / 2, exact_graph_effect(maze, edge))
```

**Try to break it** · Transform the start, goal, action vocabulary and geometric positions together. Independently scramble list order. Compare an actual textual wall edit, a hidden-state patch and an irrelevant edge that cannot alter the shortest route. Check non-node probability mass before conditioning on valid nodes.

**Hand in** · Deliver a paired symmetry table and one counterexample diagram. Pass by verifying exact graph commutation and demonstrating a nonzero behavioral effect where the edited wall changes optimal moves. Two equally inert edits prove little.

**Transfer** · Use 12.7 to express the same maze as a raster. Test whether a decoded occupancy map rotates with the grid or follows image framing.

**Compute** · CPU enumeration on 4×4 graphs gives the oracle. On 24 GB train a small four-layer transformer on generated mazes, reserving entire symmetry orbits for testing. Run equivalent paths in short batches.

<a id="14-6-first"></a>

### 14.6 · Sudoku and Constraint World Models

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/06_%5B14.6%5D_Sudoku_and_Constraint_World_Models.md) · [Current lesson](http://127.0.0.1:18505/?section=14.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/1711.08028)

Background · [1.5.3](#1-5-3-first)

**Can a solver use a hidden single when the target cell’s immediately legal digits stay identical under a one-clue change?**

<details><summary>Forecast and intuition</summary>

I expect a candidate-set probe at the target to be insufficient. A model sending information about digit availability across the row should change the preferred answer before the local candidates change. A successful direct lookup of the changed clue is an important rival, especially with few puzzle templates.

Read Recurrent Relational Networks Equations 1–3. Use a 4×4 board with 2×2 boxes. Encode rows with slash separators. Compare 0200/0010/0003/4000 with 0200/0030/0003/4000, with zeros blank. Both give the top-left cell candidates {1,3}. The changed clue at row two, column three is outside its peer set. In the first board that clue blocks 1 throughout the top-right box, so only the top-left cell can take 1 in the first row. The second board similarly forces 3. Both solutions are unique, verified by enumeration of all 288 completed 4×4 boards. A network restricted to simultaneous peer messages needs at least two rounds for that remote clue to influence the target.

</details>

```python
for board, donor in both_orders(paired_boards):
    assert len(exact_solutions(board)) == 1
    assert candidates(board, top_left) == {1, 3}
    for depth in message_rounds:
        h = states_at(board, depth)
        read = candidate_probe(h[top_left])
        support = row_digit_probe(h[first_row])
        shifted = patch_intermediate_peer(board, donor, depth)
        save(depth, read, support, margin_1_vs_3(shifted))
```

**Try to break it** · Compare a peer-restricted model with an unrestricted transformer. Keep digit relabelings and board symmetries grouped in the split. Generate rival pairs where the same remote clue is irrelevant. Check that shared normalization or global tokens cannot transmit information in a single peer round.

**Hand in** · Submit both solved boards, the shortest dependency path and a time-by-site intervention plot. Pass by proving the first-round impossibility under the stated architecture and testing it across new puzzle orbits. Report the unrestricted result separately.

**Transfer** · In 12.3, the same object inventory can imply different answers after a relation changes. An accurate inventory probe alone leaves binding unresolved.

**Compute** · Enumerate the 288 complete boards on CPU. Train tiny solvers locally with recurrent weights shared across rounds. Reserve 9×9 puzzles for an optional scalability check.

<a id="14-7-first"></a>

### 14.7 · Recurrent World Models - Dreamer, TD-MPC2 and IRIS

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter14_jepa_world_models/instructions/pages/07_%5B14.7%5D_Recurrent_World_Models_Dreamer_TD-MPC2_and_IRIS.md) · [Current lesson](http://127.0.0.1:18505/?section=14.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/2209.00588)

Background · [2.1](#2-1-first) · [2.2.1](#2-2-1-first) · [14.3](#14-3-first) · [13.6](#13-6-first)

**When a learned simulator overvalues a plan, is the error in reward prediction, propagation of state or the belief that the episode will continue?**

<details><summary>Forecast and intuition</summary>

I expect imagined optimism to grow with horizon. Teacher-forcing real histories should shrink it when dynamics dominate. If the error persists on real histories with true termination flags, inspect the reward head and temporal indexing. Early termination errors alone can mimic reward exploitation.

Start with IRIS Figure 1. Its discrete model predicts tokens, reward and termination. Define R(r,c)=Σ_t γᵗ r_t Π_{s&lt;t}c_s with continuation c_s=1−done_s. The product stops before t, so the terminating transition can earn reward. For true rewards (0,1,0) and termination after the second transition, a predicted extra reward of 5 on step three contributes 5γ² only if the imagined model continues. Compare nested replacements to expose this interaction.

</details>

```python
actual = environment.replay(start, fixed_actions)
free = imagine_to_horizon(model, start, fixed_actions)
forced = predict_from_real_histories(model, actual, fixed_actions)
A = discounted(free.rewards, free.continue_prob)
B = discounted(free.rewards, actual.continue_flags)
C = discounted(forced.rewards, actual.continue_flags)
D = discounted(actual.rewards, actual.continue_flags)
assert close(A - D, (A - B) + (B - C) + (C - D))
record(A - B, B - C, C - D)
```

**Try to break it** · Use an absorbing state after true termination and evaluate to a common horizon. Repeat in reverse replacement order and report how allocations change. Hold actions fixed to avoid mixing in policy adaptation. Compare a random action bank and a bank selected by the learned planner.

**Hand in** · Submit a return-error decomposition and horizon plot. Pass by reproducing the three-step example and checking the telescoping identity per trajectory. Label the terms as order-dependent diagnostic contrasts. For models lacking continuation or reward heads, report missing contrasts and compare only shared observables.

**Transfer** · Connect to 13.6 by locating the earliest discrete token divergence. In a recurrent latent model, substitute a matched posterior state and examine how long the correction lasts.

**Compute** · Run a small gridworld with CPU rollouts and explicit terminal rewards. On 24 GB train one small model at a time on the same recorded transitions and cache predicted rewards. Additional domains are optional.

<a id="19-1-first"></a>

### 19.1 · Measuring Convergence: Kernels, CKA and Mutual Neighbours

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter19_platonic_representation_hypothesis/instructions/pages/01_%5B19.1%5D_Measuring_Convergence_Kernels_CKA_and_Mutual_Neighbours.md) · [Current lesson](http://127.0.0.1:18505/?section=19.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2405.07987)

Background · [11.1](#11-1-first) · [11.2](#11-2-first)

**How much apparent alignment can be explained entirely by the two representations organizing items into the same broad categories? Derive a null conditional on category membership.**

<details><summary>Forecast and intuition</summary>

I expect high nearest-neighbor agreement relative to unrestricted permutations when categories are shared, even with no shared item-level signal. A reproducible excess over within-category permutations would reject that restricted account under exchangeability.

Start from the normalized neighbor overlap in the Platonic Representation Hypothesis paper. Suppose each item chooses k distinct neighbors uniformly within its own category of size m, excluding itself. Two independent lists have expected intersection k²/(m−1), hence mean normalized overlap k/(m−1). With k=5 and m=11 this is .5. For 110 total items, ignoring categories gives only 5/109. These calculations are for independent uniform lists. Real directed neighbor graphs require a permutation preserving their structure.

</details>

```python
A, B = knn_without_self(X, k), knn_without_self(Y, k)
observed = mean_overlap(A, B)
for rep in range(999):
    perm = permute_within(category)
    B_null = relabel_vertices_and_neighbors(B, perm)
    null.append(mean_overlap(A, B_null))
p = (1 + count_ge(null, observed)) / (1 + len(null))
```

**Try to break it** · Build a category-only generator and an item-specific generator. Apply one coherent permutation to both graph endpoints. Predeclare k or recompute the full maximum across candidate values inside each permutation. Check ties and whether category sizes permit meaningful shuffles.

**Hand in** · Deliver the two null distributions, their analytic expectations in the uniform case and a sensitivity analysis over category granularity. Pass by detecting the planted item signal while explaining why conditioning on a meaningful category changes the scientific question.

**Transfer** · In image–audio matching, species identity may dominate agreement. Within-species shuffles ask whether recording-level details are aligned beyond species. Keep repeated crops of one recording together.

**Compute** · CPU, ten categories of eleven examples and 999 shuffles. Cache neighbor indices. No model downloads are necessary.

<a id="19-2-first"></a>

### 19.2 · Do Real Models Converge? Replicate and Critique the PRH

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter19_platonic_representation_hypothesis/instructions/pages/02_%5B19.2%5D_Do_Real_Models_Converge_Replicate_and_Critique_the_PRH.md) · [Current lesson](http://127.0.0.1:18505/?section=19.2&part=1) · core · [Research anchor](https://arxiv.org/abs/2405.07987)

Background · [19.1](#19-1-first) · [12.1](#12-1-first) · [10.2](#10-2-first)

**When alignment rises with model scale, does it track richer scene understanding or repeated recognition of a caption source and its visual style? Design a paired stress test of the trend itself.**

<details><summary>Forecast and intuition</summary>

I expect some apparent scale trend to weaken when article families and caption boilerplate are controlled. Persistence in independently rewritten captions and unseen sources would weaken the source-style account. An imprecise difference alone cannot establish invariance.

Use §2.3 and the WIT comparison as motivation. For each frozen model calculate agreement with the same image geometry using original and edited captions. Regress the within-model difference on a fixed capability coordinate, such as negative bits per byte. This slope equals the difference between the two alignment slopes when predictors and weights are identical. Inference over sampled scenes does not establish a population law over independently trained models.

</details>

```python
for panel in grouped_panels_by_source:
    images = encode_once(panel.images)
    for model in frozen_text_models:
        raw = alignment(images, model(panel.raw))
        edited = alignment(images, model(panel.rewritten))
        save(panel.uid, model.uid, raw - edited)
    record_slope(panel.uid, capability, paired_differences(panel))
```

**Try to break it** · Use captions independently checked for retained entities and relations. Compare length-matched sham rewrites and shuffled image pairings. Split whole articles and near-duplicate clusters, recomputing neighborhoods inside each disjoint panel. Fix layers on a separate development panel. Repeat with a simple metadata predictor.

**Hand in** · Submit slope differences, panel variability and a leave-one-model-out plot. Pass by distinguishing sensitivity to the sampled sources from sensitivity to model choice. Include an example where a rewrite removes genuine information, and classify it before seeing the alignment result.

**Transfer** · Substitute transcribed speech with and without speaker tags. Verify that speaker identity is excluded from the intended target before treating its removal as a control.

**Compute** · CPU on cached paired embeddings, at least four disjoint panels. On 24 GB, process models sequentially with one frozen image tower and three or more small text models. Store pooled vectors only.

<a id="19-3-first"></a>

### 19.3 · Proving and Improving the Platonic Representation Hypothesis with JEPAs

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter19_platonic_representation_hypothesis/instructions/pages/03_%5B19.3%5D_Proving_and_Improving_the_Platonic_Representation_Hypothesis_with_JEPAs.md) · [Current lesson](http://127.0.0.1:18505/?section=19.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/2610.39302)

Background · [19.1](#19-1-first) · [14.1](#14-1-first) · [14.4](#14-4-first) · [0.7](#0-7-first)

**What happens to the spectral JEPA argument when one modality merges two distinct world states? Derive an exact impossibility example for a lossy caption sensor.**

<details><summary>Forecast and intuition</summary>

An injective observer should retain the leading contrast while a caption observer forced to ignore that contrast must choose a different one. If both recover it, inspect unintended identifiers or leakage through the positive-pair sampler.

Theorem 1 and Proposition 1 assume injective renderings and uniqueness up to rotation. Use four equally likely worlds indexed by independent signs u and v. Let the transition kernel be Kᵢⱼ=(1+.5uᵢuⱼ+.2vᵢvⱼ)/4. Its positive joint law is K/4. The centered unit-variance contrasts u,v have eigenvalues .5 and .2. With one whitened dimension the full observer minimizes squared positive-pair loss at u up to sign, giving 2(1−.5)=1. A caption revealing only v can represent just ±v after whitening, so its optimum is 1.6.

</details>

```python
u, v = factorial_signs()
K = (ones((4, 4)) + 0.5 * outer(u, u) + 0.2 * outer(v, v)) / 4
check_symmetric_stochastic(K)
for sensor in (identity_sensor, observe_v, observe_u):
    basis = centered_functions_of(sensor, worlds)
    h = top_whitened_eigenfunction(K, basis)
    report(pair_loss(h, K / 4), abs(corr(h, u)))
```

**Try to break it** · Restore injectivity with a distinguishable second symbol and repeat. Then reverse the two eigenvalues. The lossy observer can now align despite merging worlds. Verify that positive-pair probabilities remain unchanged when only the sensor is modified.

**Hand in** · Submit a four-state proof, numerical optima and a diagram of the two sensor partitions. Pass by explaining which assumption failed, why this leaves the theorem intact and when an information-losing observer can still recover the optimum.

**Transfer** · Use u for spatial relation and v for object class. A caption omitting relation cannot support a relation-specific edit merely because its images do.

**Compute** · CPU float64, four states and exact eigendecomposition. Extend to 64 worlds by merging sensor classes and retaining their actual probability masses.


<a id="stage-16"></a>

## Stage 16 · Attribution

<a id="16-1-first"></a>

### 16.1 · Exact Shapley on Ground-Truth Games

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/01_%5B16.1%5D_Exact_Shapley_on_Ground-Truth_Games.md) · [Current lesson](http://127.0.0.1:18505/?section=16.1&part=1) · core · [Research anchor](https://arxiv.org/abs/1705.07874)

**Can duplicating a perfectly redundant cue change how much credit an unrelated required feature receives?**

<details><summary>Forecast and intuition</summary>

I predict a required feature gains Shapley credit when its partner is duplicated. If grouping the copies as one player still changes the score on the exact game, inspect whether the intervention or background changed during duplication.

Read the local accuracy and missingness conditions in A Unified Approach to Interpreting Model Predictions. Begin with a gate worth one only when A and B are present. Both earn 1/2. Duplicate B as C and require A and either copy. In random order A now contributes one unless it arrives first, giving 2/3. Symmetry and efficiency leave 1/6 each for B and C. With m interchangeable copies the required A earns m/(m+1). The total stays fixed while the decomposition changes. Physical duplication altered which coalitions count as distinct.

</details>

```python
for copies in (1, 2, 3, 5):
    players = ["A"] + labels(copies)
    value = lambda S: int("A" in S and len(S) > 1)
    phi = exact_shapley(value, players)
    assert close(phi["A"], copies / (copies+1))
    groups = [["A"], players[1:]]
    record(phi, group_shapley(value, groups))
```

**Try to break it** · Replace the extra copy by a player that never changes the payoff. The original two scores should return to 1/2. Verify the three-player case by enumerating every ordering on paper.

**Hand in** · Submit a plot of credit against copy count with a proof and a grouped counterfactual. Pass if the totals match v(full)−v(empty) and you explain why credit changed even though prediction on the complete input did not.

**Transfer** · Let A be a visual region that identifies an object and the interchangeable cues be a caption and its duplicate OCR transcription. Test grouping before comparing modalities.

**Compute** · Everything fits on CPU with at most six players. For a live VLM use 24 GB, three binary masks and eight batched score queries per scene.

<a id="16-2-first"></a>

### 16.2 · KernelSHAP and PartitionSHAP

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/02_%5B16.2%5D_KernelSHAP_and_PartitionSHAP.md) · [Current lesson](http://127.0.0.1:18505/?section=16.2&part=1) · core · [Research anchor](https://arxiv.org/abs/2012.01536)

Background · [16.1](#16-1-first)

**Does pairing each sampled mask with its complement buy precision for every type of attribution game?**

<details><summary>Forecast and intuition</summary>

My forecast is a substantial variance reduction for some symmetric games and little benefit for others. If both samplers have comparable error at the same query count across shifted interaction patterns, a blanket recommendation to pair masks would be too strong.

Follow Improving KernelSHAP §4.2. For a scalar contribution estimate Z and its complement Z′ with equal marginal variance σ², the variance of their average is σ²(1+ρ)/2. Two independent draws give σ²/2. Negative correlation helps. The fitted regression coefficient is a nonlinear function of the sampled design, so verify the argument empirically using the complete fitted estimator. Treat the two rows in a complementary pair as dependent during uncertainty estimation.

</details>

```python
for game in [additive, redundant, triple_gate]:
    exact = enumerate_shapley(game)
    for seed in range(100):
        z = draw_kernel_masks(32, game.d, seed)
        independent = independent_kernel_masks(64, game.d, seed)
        for masks in [concat(z, 1-z), independent]:
            est = constrained_fit(masks, game, endpoints="exact")
            log(seed, norm(est-exact), matrix_rank(vstack([masks, ones(game.d)])))
```

**Try to break it** · Use a purely additive game where the mask matrix with the efficiency row appended has full column rank. With the intercept fixed by the empty coalition this suffices for exact recovery. Count endpoint queries and duplicate evaluations consistently. Test a fixed coalition hierarchy separately against exact Owen values to avoid treating a changed estimand as sampling error.

**Hand in** · Hand in an error-versus-query plot with rank failures and empirical interval coverage across seeds. Pass if reweighting matches the declared sampling law, the reference is exact and the unit of resampling is a whole pair.

**Transfer** · Apply paired visibility masks to patches of one rendered diagram. Compare complements that preserve whole objects with unconstrained pixel complements, keeping the target game explicit.

**Compute** · On CPU enumerate a six-player game and use 64 sampled rows per replicate. Cache the full value table once and distinguish simulated queries from actual forward passes.

<a id="16-3-first"></a>

### 16.3 · TreeSHAP, DeepSHAP and Expected Gradients

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/03_%5B16.3%5D_TreeSHAP_DeepSHAP_and_Expected_Gradients.md) · [Current lesson](http://127.0.0.1:18505/?section=16.3&part=1) · optional · [Research anchor](https://arxiv.org/abs/1906.10670)

Background · [16.1](#16-1-first) · [16.2](#16-2-first)

**Can a perfectly integrated gradient disagree with exact Shapley even when both explanations recover every unit of the output change?**

<details><summary>Forecast and intuition</summary>

I expect the disagreement to survive arbitrarily fine numerical integration on an asymmetric product. If the discrepancy vanishes on that example, check whether you silently switched from a simultaneous straight path to adding features one at a time.

Read the expected-gradients construction and its use of a distribution of baselines. First collapse that distribution to (0,0) and set f(x,y)=x²y with target (1,1). Either feature alone gives zero. The exact two-player game splits the gain equally. Along the diagonal (t,t), derivatives are 2t² and t², so line integration allocates 2/3 and 1/3. Averaging the two coordinate-wise paths instead gives 1/2 each. Both sums equal one. This makes the path assumption visible without estimation noise.

</details>

```python
x, base = ones(2), zeros(2)
f = lambda z: z[0]**2 * z[1]
exact = coalition_values(f, x, base)
for n in (16, 256, 4096):
    t = midpoint_grid(n)
    ig = mean([gradient(f, a*x) for a in t], axis=0)
    save(n, ig, exact_shapley(exact))
compare_coordinate_paths(f, x, base)
```

**Try to break it** · Substitute f=x+y and then f=xy. Add an ensemble of baselines, averaging both methods over identical draws. Do not mix a tree’s conditional path frequencies into an interventional reference.

**Hand in** · Submit a convergence table and analytic proof. Pass if the diagonal estimates approach the fractions within 1e−5 at 4,096 midpoints and the written answer identifies why completeness alone cannot select an explanation.

**Transfer** · Let x represent image contrast and y a text gate. Compare changing contrast continuously with masking an entire patch. State whether intermediate images belong to the intended input population.

**Compute** · Run on CPU in float64. As an extension fit a shallow tree and an MLP to the same function and separate approximation error from attribution differences.

<a id="16-4-first"></a>

### 16.4 · SAGE Global Importance

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/04_%5B16.4%5D_SAGE_Global_Importance.md) · [Current lesson](http://127.0.0.1:18505/?section=16.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/2004.00668)

Background · [16.1](#16-1-first)

**Can a feature have almost zero global SAGE importance while being the strongest predictor of a performance disparity?**

<details><summary>Forecast and intuition</summary>

I expect cancellation when a shortcut helps on a common style and actively misleads on an uncommon one. If subgroup attributions remain aligned after a controlled cue reversal, inspect whether the prediction function is already invariant to the cue.

Read the distinction between model-based and universal predictive power in §2.1. Hold the model, imputation distribution and loss fixed. For group g define v_g(S) as mean loss with no features minus mean loss with features S. Population v equals the prevalence-weighted sum of these games. Since Shapley is linear, its credit is the same weighted sum. A feature worth +0.1 loss units in 90% of cases and −0.9 in the remaining 10% has zero aggregate credit. Refitting imputers per group changes the game and can break this identity.

</details>

```python
imputer = fit_background(training_population)
for subset in powerset(features):
    probs = marginalized_prediction(model, test, subset, imputer)
    losses[subset] = log_loss_per_case(test.y, probs)
for group in [all_cases, common, rare]:
    game = mean_loss_reduction(losses, group)
    scores[group] = exact_shapley(game)
verify_weighted_reconstruction(scores, group_sizes)
```

**Try to break it** · Shuffle group labels while preserving group counts. Repeat the analysis with separate imputers as an explicitly different question. Average predicted probabilities over imputations before computing log loss and report Monte Carlo uncertainty.

**Hand in** · Deliver a table of subgroup effects with intervals over independent scenes and an exact weighted reconstruction on shared draws. Pass if the discrepancy is below 1e−6 and you distinguish changing prevalence from changing conditional behavior.

**Transfer** · Test a caption model whose visual border predicts labels in one rendering style and reverses in another. Inspect whether OCR reliance explains a similar contrast across fonts.

**Compute** · Use four input groups, 16 coalitions and a shared CPU cache of predictions. On 24 GB use short fixed-choice prompts and batch repeated imputations.

<a id="16-5-first"></a>

### 16.5 · Shapley Interactions

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/05_%5B16.5%5D_Shapley_Interactions.md) · [Current lesson](http://127.0.0.1:18505/?section=16.5&part=1) · optional · [Research anchor](https://arxiv.org/abs/1902.05622)

Background · [16.1](#16-1-first)

**If an interaction map highlights a pair of components, can the entire signal come from an indispensable third component?**

<details><summary>Forecast and intuition</summary>

I expect every pair to light up in a symmetric three-way gate when explanations are capped at order two. A pair that remains active with the third component disabled would disprove that pure three-way model.

Read the interaction distribution axiom and the unanimity example in The Shapley Taylor Interaction Index. Take v(S)=1 when A, B and C are all present and zero otherwise. The pair difference for A and B is v(AB)−v(A)−v(B)+v(empty)=0 without C. Conditioning on C makes that difference one. At order two, symmetry and efficiency assign 1/3 to each pair because all lower terms vanish. At order three the entire unit goes to ABC. A bright pair can therefore describe an allocation rule as much as an independently acting mechanism.

</details>

```python
table = evaluate_all_masks(three_way_gate)
for pair in combinations("ABC", 2):
    rest = set("ABC") - set(pair)
    without = mixed_difference(table, pair, set())
    conditioned = mixed_difference(table, pair, rest)
    report(pair, without, conditioned)
compare(shapley_taylor(table, order=2), shapley_taylor(table, order=3))
```

**Try to break it** · Replace the target with an AB gate and leave C disconnected. The AB difference should then be one in both contexts. Repeat after duplicating C using the construction from 16.1.

**Hand in** · Submit two explanation maps and the full eight-row truth table. Pass by deriving the 1/3 allocation and naming a direct intervention that can separate an autonomous pair from a projected triple.

**Transfer** · Use a query word, a visual region and a legend key. A chart answer may need all three even when pairwise text-image attribution looks decisive.

**Compute** · All computations fit on CPU. For a real diagram use one 24 GB model, eight masks per scene and a fixed answer margin. Keep conditional differences on the same score scale.

<a id="16-6-first"></a>

### 16.6 · Sparse Interaction Discovery with SPEX and ProxySPEX

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/06_%5B16.6%5D_Sparse_Interaction_Discovery_with_SPEX_and_ProxySPEX.md) · [Current lesson](http://127.0.0.1:18505/?section=16.6&part=1) · optional · [Research anchor](https://arxiv.org/abs/2502.13870)

Background · [16.2](#16-2-first) · [16.5](#16-5-first)

**Will a sparse surrogate validated under uniform random masks still recover the one interaction that matters near an almost complete input?**

<details><summary>Forecast and intuition</summary>

I expect a six-way gate to be easy to overlook with a small uniform query budget. If both SPEX and a tree proxy recover its support reliably across seeds and mask distributions, the proposed blind spot does not apply at that budget.

Start with SPEX §3 on the Fourier formulation. A gate equal to the product of six binary mask entries is one monomial in the original coordinates. Writing each entry as (1+s)/2 with signs s expands the product into 64 terms with coefficient 1/64. Sparsity depends on the basis. A constant-zero surrogate has squared error 1/64 under independent fair masks, yet roughly 0.531 when each cue is present with probability 0.9. Small average error under one design can hide a crucial interaction under another.

</details>

```python
for seed in range(20):
    target = plant_gate(n=16, size=6, seed=seed)
    for strategy in [spex, tree_proxy, linear_baseline]:
        proxy, calls = fit_with_query_counter(strategy, target, limit=256)
        for p in (0.5, 0.9):
            masks = independent_masks(4096, 16, p, eval_seed(seed, p))
            log(calls, mse(proxy(masks), target(masks)), support(proxy))
```

**Try to break it** · Include a six-variable parity function with one sign-basis term, and an additive negative control. Score support under a common declared basis. Keep surrogate evaluations separate from costly target calls.

**Hand in** · Hand in conditional error on active-gate cases, support recovery and query counts. Pass if the zero predictor reproduces both analytic risks within sampling uncertainty and comparisons exclude evaluation masks from fitting.

**Transfer** · Interpret the gate as jointly necessary image patches and legend words. Near-complete images can be more relevant to deployment than uniformly masked inputs.

**Compute** · Use CPU with a 16-player exact reference. On 24 GB begin with 64 target calls per scene, use a small frozen model and label any under-budget solver failures.

<a id="16-7-first"></a>

### 16.7 · TokenSHAP and Region SHAP for LLMs and VLMs

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/07_%5B16.7%5D_TokenSHAP_and_Region_SHAP_for_LLMs_and_VLMs.md) · [Current lesson](http://127.0.0.1:18505/?section=16.7&part=1) · optional · [Research anchor](https://arxiv.org/abs/2407.10114)

Background · [16.2](#16-2-first)

**Will an explanation of output similarity identify the same visual evidence as an explanation of the model’s answer?**

<details><summary>Forecast and intuition</summary>

I expect style words to receive high credit under a response-similarity game and low credit under a fixed-choice answer game. If both rankings track controlled object changes after changing the style instruction, that forecast fails.

Look at the cosine value function in TokenSHAP §3. Define two games on the exact same masks. The first uses cosine similarity to the full response under a fixed embedding. The second uses a target-minus-foil logit gap. For a toy response represented by (10,1), dropping the first coordinate leaves cosine 1/√101, while removing the second leaves 10/√101. If the task is entirely determined by the sign of the second coordinate, similarity and answer evidence legitimately reward different features. A common masking protocol cannot reconcile different value functions.

</details>

```python
for visible in powerset(players):
    x = render(scene, visible, replace="neutral")
    response = generate(x, decoding="greedy")
    similarity[visible] = cosine(embed(response), full_embedding)
    evidence[visible] = forced_margin(x, answer, foil)
for game in [similarity, evidence]:
    record(exact_shapley(game), game[all_visible]-game[empty])
```

**Try to break it** · Keep token positions fixed where possible. Swap the object while preserving the background, change the output style alone, and audit what happens if a mask produces an empty response. Predeclare a finite empty-string score.

**Hand in** · Submit a signed attribution table for both games and predict which single deletion changes the answer. Pass if both sums match their own endpoint difference and you reproduce the cosine reversal analytically.

**Transfer** · The same distinction applies to narrated images. Compare a spoken-response embedding with forced-choice text logits and check whether speaker characteristics dominate similarity.

**Compute** · CPU handles the vector example. Use a small VLM on 24 GB with five players, 32 masks per image and short generations. Stream logits and cache responses once.

<a id="16-8-first"></a>

### 16.8 · SHAP vs Activation Patching

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/08_%5B16.8%5D_SHAP_vs_Activation_Patching.md) · [Current lesson](http://127.0.0.1:18505/?section=16.8&part=1) · optional · [Research anchor](https://arxiv.org/abs/2309.16042)

Background · [16.2](#16-2-first) · [8.1](#8-1-first)

**Two hidden modules receive identical Shapley credit. How can one experiment tell whether they cooperate or act as backups?**

<details><summary>Forecast and intuition</summary>

I predict a clean-to-corrupt patch of either module will restore a backup circuit but fail on a cooperative circuit. If paired restoration and removal produce identical response tables in the toy models, the intervention implementation is faulty.

Use the direction of patching in Figure 1 and the joint-effects lesson of Figure 5 in Towards Best Practices of Activation Patching. Define v(S) by restoring clean values for modules S into one fixed corrupted run. Compare an AND readout with an OR readout on two binary modules, clean (1,1) and corrupt (0,0). Both allocate 1/2 per module by symmetry. Yet v(AB)−v(A)−v(B)+v(empty) equals +1 for AND and −1 for OR. Removing one from clean reverses which circuit appears sensitive. Distinguish independent writes to parallel sites from successive patches that overwrite each other.

</details>

```python
for readout in [both_required, either_suffices]:
    clean, corrupt = cache_pair(readout)
    for sites in powerset(["A", "B"]):
        table[sites] = restore(corrupt, clean, sites)
    delta = mixed_difference(table, ("A", "B"), set())
    credit = exact_shapley(table)
    record(readout, delta, credit, leave_one_out(table))
```

**Try to break it** · Use a sum of the two modules as an additive control. Verify that clean-into-clean changes no logits and that both endpoints are recovered. For real models compare two independent corruption families.

**Hand in** · Deliver paired restoration and removal curves plus one joint effect estimate. Pass by recovering both signs, equal credits and the identity control before transferring the comparison to a trained model.

**Transfer** · Take an image caption and redundant scene text as potential backups. Compare with a question that requires combining a pictured number with a written operation. Keep the answer margin fixed.

**Compute** · CPU suffices for the truth tables. On 24 GB use one layer with two parallel heads in a small VLM, four patched conditions per pair and a fixed clean cache.

<a id="16-9-first"></a>

### 16.9 · Data Shapley in One Training Run

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/09_%5B16.9%5D_Data_Shapley_in_One_Training_Run.md) · [Current lesson](http://127.0.0.1:18505/?section=16.9&part=1) · optional · [Research anchor](https://arxiv.org/abs/2406.11011)

Background · [16.1](#16-1-first) · [0.4](#0-4-first)

**Can two training examples each look beneficial under first-order accounting even when their joint update leaves validation loss unchanged?**

<details><summary>Forecast and intuition</summary>

I predict a large mismatch when two aligned updates overshoot a validation optimum. Shrinking the step should reduce the absolute first-order error quadratically on the scalar problem. Failure of that scaling there would point to a sign or normalization error.

Read Theorems 3 and 4 of Data Shapley in One Training Run. Define utility as validation loss reduction within one SGD step. Freeze the original minibatch denominator. For scalar loss L(θ)=θ²/2 and update fragments dᵢ with total D, utility is −θD−D²/2. Sharing every pair interaction equally gives φᵢ=−θdᵢ−dᵢD/2. At θ=1 and d₁=d₂=−1 the linear estimate credits each with one. Exact utility and both exact credits are zero. Either point alone would hit the optimum. The sum goes just as far past it.

</details>

```python
theta = 1.0
for eta in [1.0, 0.5, 0.25, 0.125]:
    d = -eta * ones(2)
    game = lambda S: loss(theta) - loss(theta + d[list(S)].sum())
    first = -theta * d
    second = first - d * d.sum() / 2
    compare(first, second, exact_shapley(game, [0,1]))
```

**Try to break it** · Reverse the second fragment and include a zero fragment. Then compare a fixed denominator with division by the number of selected points. These are distinct games, including for singletons.

**Hand in** · Hand in the four coalition values, per-point errors versus step size and an actual two-step replay with one point removed. Pass if the second-order scores are exact for the quadratic and the replay is described as a separate counterfactual.

**Transfer** · Treat two captions of a single image as aligned examples. Compare accounting by caption with grouping all captions from one scene.

**Compute** · Use CPU float64 for enumeration. For 24 GB restrict per-example gradients to one small projector with frozen image features and SGD. Document any optimizer departure.

<a id="u06-first"></a>

### u06 · Generalization

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u06_generalization/training/exercises.ipynb) · optional · [Research anchor](https://arxiv.org/abs/1912.02292)

Background · [0.3](#0-3-first)

**Could a narrow validation panel create a double-descent story? Separate interpolation, selection and a true change in risk.**

<details><summary>Forecast and intuition</summary>

A risk bump near the interpolation threshold is plausible under noisy least squares with weak singular directions. A single selected seed can make the bump look sharper than expected. With no label noise the variance mechanism may largely disappear.

For a full-column-rank linear model with spherical training noise variance σ², coefficient covariance conditional on X is σ²(XᵀX)⁻¹. With independent test features of second moment E[xxᵀ]=I (for example centered with identity covariance), the excess variance term is σ² times the sum of inverse squared singular values. Small singular values dominate. Above interpolation use a minimum-norm solution and account for bias in the unobserved subspace.

</details>

```python
for p in predeclared_dimensions:
    for design in nested_designs:
        X = design.features[:, :p]
        fit = minimum_norm_least_squares(X, design.y)
        log(p, rank(X), singular_values(X), independent_risk(fit))
contrast_with_zero_noise_and_ridge()
plot_seed_quantiles_and_all_extremes()
```

**Try to break it** · Use independent test data, identical noise draws across dimensions and a true signal confined to the earliest columns. Keep the singular-value cutoff explicit. A pseudo-inverse with aggressive truncation changes the estimator. Do not select the smoothing bandwidth after viewing the peak.

**Hand in** · Turn in risk, interpolation error, rank and condition diagnostics on common axes. Predict one regime in which the empirical mean is unstable and justify reporting the median too.

**Transfer** · Increase the number of probed image features while keeping the number of unique source pictures fixed. Analyze why counting augmented crops as independent samples can misplace the apparent interpolation threshold.

**Compute** · CPU · Matrices around 64 × 64 with nested columns. Begin with 30 fresh designs and retain all failures.

<a id="16-10-first"></a>

### 16.10 · Influence Functions and TracIn

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/10_%5B16.10%5D_Influence_Functions_and_TracIn.md) · [Current lesson](http://127.0.0.1:18505/?section=16.10&part=1) · optional · [Research anchor](https://arxiv.org/abs/2002.08484)

Background · [0.3](#0-3-first)

**How far can you thin the checkpoint schedule before TracIn reverses the ranking of useful training examples?**

<details><summary>Forecast and intuition</summary>

I expect the most disagreement where the learning rate changes or a gradient changes sign rapidly. If schedules matched for stored checkpoints show equally stable rankings there and on smooth stretches, that explanation is weakened.

Read §3.3 of the TracIn paper. The checkpoint heuristic replaces a gradient at the actual visit with one computed at a nearby saved parameter state. In an audit run, record the inner product of the example gradient and validation gradient at every true visit. Weight by that step’s learning rate. For two unit-step visits giving +3 and −2, the sum is +1. Substituting the second state for both gives −4. This example isolates a timing error even before questioning the linear approximation to loss change.

</details>

```python
trace = train_with_visit_log(train, validation)
reference = sum_by_id(trace.lr * trace.dot_at_visit, trace.ids)
for schedule in schedules_of_equal_size:
    estimates = []
    for visit in trace:
        w = schedule.next_saved_state(visit.t)
        estimates.append(visit.lr * grad_dot(w, visit.id, validation))
    compare_ranks_and_signs(reference, sum_by_id(estimates, trace.ids))
```

**Try to break it** · Include a constant-gradient toy where thinning is exact. Compare uniform spacing with extra checkpoints around prespecified learning-rate changes. Preserve true visit counts to make the experiment a controlled variant of the checkpoint heuristic.

**Hand in** · Submit rank correlation, sign changes above a locked magnitude floor and matched deletion refits. Pass by separating approximation to the visit trace from prediction of a final retrain. Explain why an influence calculation near an optimum addresses another target.

**Transfer** · Compare contributions from image and caption minibatches during alternating training. A checkpoint grid synchronized to only one modality could systematically misrepresent the other.

**Compute** · Use a CPU linear model on 100 grouped examples with every update logged. For 24 GB store only head or adapter states and validation gradients. Evaluate per-example dots in chunks.

<a id="16-11-first"></a>

### 16.11 · Datamodels and Dataset Cartography

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter16_shapley_attribution_baselines/instructions/pages/11_%5B16.11%5D_Datamodels_and_Dataset_Cartography.md) · [Current lesson](http://127.0.0.1:18505/?section=16.11&part=1) · optional · [Research anchor](https://arxiv.org/abs/2202.00622)

Background · [0.3](#0-3-first)

**If every datamodel training subset contains exactly half the examples, can the fitted coefficients tell you what removing one example will do?**

<details><summary>Forecast and intuition</summary>

I expect accurate predictions for same-size swaps and unstable absolute deletion forecasts. If varied-size training yields no improvement on held-out deletions, inspect nonlinear interactions and retraining variance before blaming the sampling design.

Use Section 2 of Datamodels. With intercept b and membership vector z, the prediction is b+wᵀz. If every subset has size k, replacing w by w+c1 and b by b−ck leaves every observed prediction unchanged. For subsets of size k−1 the transformed prediction differs by −c. Even perfect interpolation cannot choose the shift. Regularization selects a convention. Swapping one item for another depends on wᵢ−wⱼ, which is invariant. This is a structural ambiguity of fixed-size sampling with an intercept.

</details>

```python
Z = sample_masks(n=20, size=10, draws=200)
margins = train_and_measure(Z, fixed_test_case)
b, w = fit_with_intercept(Z, margins)
for c in (-1.0, 0.0, 1.0):
    assert close(b + Z@w, b-10*c + Z@(w+c))
    score_withheld_deletions(b-10*c, w+c)
compare_to_mixed_sizes([8, 10, 12], same_fit_budget=True)
```

**Try to break it** · Use a known additive simulator and a mixed-size design with a full-rank augmented matrix. Match candidate swaps on training-history confidence and variability so that unusually ambiguous examples do not dominate.

**Hand in** · Deliver predicted and realized margins on fresh swaps and deletions. Pass if shifting coefficients by one leaves all size-ten predictions fixed and shifts every size-nine prediction by exactly minus one. Average stochastic refits before diagnosing bias.

**Transfer** · Group all photos and captions from one scene into a single player. Compare fixed numbers of scenes with fixed numbers of captions when scenes have unequal counts.

**Compute** · Run the 20-player linear experiment on CPU, caching features once. A 24 GB extension refits small classifier heads on frozen embeddings. Reserve separate masks for evaluation.


<a id="stage-17"></a>

## Stage 17 · Dynamics and intrinsic

<a id="1-5-1-first"></a>

### 1.5.1 · Balanced Bracket Classifier

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/31_brackets/) · optional · [Research anchor](https://learn.arena.education/chapter1_transformer_interp/31_brackets/3-understanding-the-total-elevation-circuit/)

Background · [1.2](#1-2-first)

**Can a counter prove a string is balanced if it only knows the final elevation? Hide the defect inside an apparently ordinary prefix.**

<details><summary>Forecast and intuition</summary>

Predict that a model trained with unequal-count negatives will miss a surprising share of equal-count invalid strings. A single observed negative prefix should make a string impossible to rescue, regardless of the final total.

Encode an opening bracket as +1 and a closing bracket as −1. A valid sequence has final sum zero and all prefix sums nonnegative. At length four, six sequences have equal counts but only two are valid. Both (()) and )(() finish at zero. They differ on the earliest legal prefix test.

</details>

```python
words = enumerate_binary_sequences(length=8)
heights = words.cumsum(-1)
final = heights[:, -1]
legal = heights.amin(-1) >= 0
exact = legal & (final == 0)
record_by_failure_type(model(words), final, legal, exact)
intervene_after_first_prefix_violation()
```

**Try to break it** · Check an alternating sequence and one with an unmatched final opening. A prefix property can be perfectly readable at the end of a bidirectional classifier. An online claim requires a separate masking or architectural argument.

**Hand in** · Write a confusion table indexed by final count and minimum prefix, then identify a donor preserving one condition and changing the other. The analytic labeler should reproduce the Catalan count of 14 valid length-eight sequences.

**Transfer** · Treat the signs as entering and leaving events in a video. A model inspecting only first and last frames cannot establish that the object count never went negative. Intervene on a middle frame.

**Compute** · CPU · Exhaustive eight-symbol strings and one small classifier. Compare to the original total-elevation analysis before adding a learned probe.

<a id="1-5-2-first"></a>

### 1.5.2 · Grokking & Modular Arithmetic

[Original lesson](https://learn.arena.education/chapter1_transformer_interp/32_grokking/) · core · [Research anchor](https://arxiv.org/abs/2301.05217)

Background · [1.2](#1-2-first) · [0.3](#0-3-first)

**Did a generalizing arithmetic circuit appear suddenly, or did an existing signal become visible when a competing lookup route receded?**

<details><summary>Forecast and intuition</summary>

Track the contribution of a frequency basis chosen only on training examples. If the Fourier component already ranks the right answer before test accuracy jumps, late suppression of interference is plausible. If no such component generalizes early, the simple cleanup story loses support.

For modular addition of two small residues, a matching frequency uses cos(α+β)=cos α cos β−sin α sin β. Project outputs onto a fixed basis over the complete grid, applying the same linear projection independently per output. A projection specified using held-out labels can reconstruct the answer by construction. Lock the basis selection and rank before evaluating checkpoints.

</details>

```python
for step in fixed_steps:
    scores = predict_all_pairs(checkpoint(step))
    coefficients = fit_basis(scores[train], basis[train])
    signal = basis @ coefficients
    residue = scores - signal
    verify_decomposition(scores, signal, residue)
    log_three_margins(scores, signal, residue, held_ids)
```

**Try to break it** · Use matched-rank random orthogonal bases, independent seeds and an unchanged train-test partition. Verify the training design matrix has adequate rank. The strongest foil can change between components, so use a fixed comparison or mean-other margin for additivity.

**Hand in** · Plot three time traces with the chosen basis and null. Identify the first checkpoint at which an intervention on the proposed component changes a held-out decision with the predicted sign.

**Transfer** · Move from a residue circle to cardinal directions in a toy compass image. Shift the visual angle while keeping the written angle fixed and ask whether a decoder composes them.

**Compute** · CPU · A short already-saved trajectory or tiny residue task. A long grokking run is optional and its onset time is uncertain.

<a id="17-1-first"></a>

### 17.1 · Grokking and Checkpoint Archaeology on Modular Addition

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter17_training_dynamics/instructions/pages/01_%5B17.1%5D_Grokking_and_Checkpoint_Archaeology_on_Modular_Addition.md) · [Current lesson](http://127.0.0.1:18505/?section=17.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2301.05217)

Background · [1.5.2](#1-5-2-first) · [0.3](#0-3-first) · [1.1](#1-1-first)

**Would a checkpoint observer who cannot see the final network predict which periodic features survive generalization?**

<details><summary>Forecast and intuition</summary>

I expect the most stable early frequencies to predict later restricted loss better than equally large transient frequencies. If the advantage appears only when the final model chooses the frequencies, the result is retrospective and cannot support an early stopping rule.

Follow the restricted and excluded loss construction in Progress Measures for Grokking. At step t rank sine and cosine pairs using only the embedding spectrum through t. Lock k on development seeds. A future top-k mask gives a useful retrospective comparison. If early and late sets were independent uniform k-subsets of F frequencies, their expected intersection would be k²/F by summing inclusion probabilities. For F=56 and k=5 that is about 0.45. Actual frequency preferences may be nonuniform, so estimate a second baseline by pairing unrelated runs.

</details>

```python
for run in reserved_runs:
    early = stable_top_pairs(run.through(t), k)
    future = top_pairs(run.final, k)
    for mask in [early, future, random_pairs(k)]:
        restricted = loss_after_projection(run.at(t), mask, keep=True)
        excluded = loss_after_projection(run.at(t), mask, keep=False)
        save(run.id, mask, restricted, excluded)
    record_overlap(early, future)
```

**Try to break it** · Use randomly assigned outputs as a negative control and a known periodic toy readout as a positive one. Preserve the constant component by convention and compare training and evaluation inputs separately.

**Hand in** · Submit timestamped forecasts before opening later checkpoints. Pass if the report distinguishes a prospective prediction from an explanatory decomposition and includes seeds that never reach the performance threshold.

**Transfer** · Replace arithmetic symbols with rendered glyphs or use a cyclic orientation target in images. Estimate whether learned periodicity transfers to unseen fonts or textures.

**Compute** · Use a one-layer transformer on the 113-class classroom addition task. Start with saved CPU checkpoints. On 24 GB train several seeds sequentially and retain only scheduled weights and summary curves.

<a id="17-2-first"></a>

### 17.2 · Induction Heads in Hand-Built Circuits

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter17_training_dynamics/instructions/pages/02_%5B17.2%5D_Induction_Heads_in_Hand-Built_Circuits.md) · [Current lesson](http://127.0.0.1:18505/?section=17.2&part=1) · optional · [Research anchor](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)

Background · [1.2](#1-2-first)

**When an earlier matching token has two different successors, does a developing induction head copy the most recent successor or aggregate both?**

<details><summary>Forecast and intuition</summary>

I expect attention to split during early training and favor recent occurrences later. A persistent preference for the first successor, or no change after removing the candidate pathway, would contradict that developmental account.

Start from the induction-head paper’s literal copying behavior and knockout argument. Construct A B … A C … A and score log p(C)−log p(B) at the final A. In a simplified head with value writes +u for C and −u for B, direct contribution to a readout aligned with a unit u is attention(C)−attention(B). Weights 0.6 and 0.3 imply +0.3 even if a separate output bias favors B. Make identical-successor sequences a competence check before interpreting conflicts.

</details>

```python
for ckpt in training_history:
    head = select_on_unambiguous_repeats(ckpt, dev)
    for seq in counterbalanced_conflicts:
        weights, margin = trace_head(ckpt, head, seq)
        patched = replace_previous_token_path(ckpt, head, seq)
        log(ckpt.step, seq.distance, weights, margin, patched.margin)
compare_order_reversals_and_path_effects()
```

**Try to break it** · Swap the successor identities, hold the total length fixed and change spacing. Compare a nonmatching prefix, an unrelated path patch and a matched repeated successor. Track a fixed head as well as a newly selected one to expose selection changes.

**Hand in** · Provide a hand-built attention calculation and checkpoint curves for copying, recency and path dependence. Pass if your order contrast cancels a planted constant preference for B and the pathway intervention is precisely specified.

**Transfer** · Represent A as a recurring visual icon and its successor as a word. Vary visual similarity and ask when a literal matching circuit fails to transfer.

**Compute** · Start with a two-layer attention-only CPU model on a tiny alphabet. On 24 GB replay a small Pythia checkpoint series with short synthetic sequences and one cached head at a time.

<a id="17-3-first"></a>

### 17.3 · Fine-Tuning Diffs and Capability Emergence

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter17_training_dynamics/instructions/pages/03_%5B17.3%5D_Fine-Tuning_Diffs_and_Capability_Emergence.md) · [Current lesson](http://127.0.0.1:18505/?section=17.3&part=1) · optional · [Research anchor](https://transformer-circuits.pub/2024/crosscoders/index.html)

Background · [17.1](#17-1-first)

**Could a feature reported as newly learned after fine-tuning simply reflect a change of coordinates inside an otherwise identical model?**

<details><summary>Forecast and intuition</summary>

I expect raw activation differences to inflate under a harmless hidden basis change. A crosscoder that consistently flags a unique skill under an exactly function-preserving transformation needs a stronger null comparison before interpreting a real checkpoint difference.

Read Model Diffing and Literal vs Isomorphic Models in Sparse Crosscoders. Place two adjacent linear maps around a bottleneck h with no intervening nonlinearity. Replace h by Rh and the reader W by WRᵀ for orthogonal R. The end-to-end map is unchanged because RᵀR=I, though individual coordinates can move far. In contrast, an added residual path with no compensating inverse genuinely changes the function. Compare feature allocation and downstream behavior on these two known cases.

</details>

```python
R = orthogonal_matrix(width)
original = cache_bottleneck(base, paired_inputs)
rotated = original @ R.T
assert close(rotated @ R @ W.T, original @ W.T)
for altered in [rotated, actual_finetune_states]:
    dictionary = fit_crosscoder(original[train], altered[train])
    compare_decoder_norms_and_errors(dictionary, original[test], altered[test])
    evaluate_matched_interventions(dictionary, original[test], altered[test])
```

**Try to break it** · Add an identical-model pair and a planted feature with known output effect. Match feature budgets and reconstruction quality. Fit any alignment on training prompts only. Do not insert arbitrary rotations through a nonlinear activation.

**Hand in** · Submit one false-discovery table and an intervention on the planted feature. Pass by verifying unchanged logits to numerical tolerance in the rotated copy and reporting what the dictionary calls unique there.

**Transfer** · Use the linear interface between a small vision tower and a text reader. Compare a pure basis shift with fine-tuning on novel visual attributes.

**Compute** · Use a CPU bottleneck of width 32 and 2,000 paired activation rows. On 24 GB fit a small crosscoder on streamed activations from two sequentially loaded checkpoints.

<a id="17-4-first"></a>

### 17.4 · Training Dynamics Across Architectures

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter17_training_dynamics/instructions/pages/04_%5B17.4%5D_Training_Dynamics_Across_Architectures.md) · [Current lesson](http://127.0.0.1:18505/?section=17.4&part=1) · optional · [Research anchor](https://arxiv.org/abs/1905.00414)

Background · [17.1](#17-1-first) · [11.1](#11-1-first)

**Can two architectures have almost perfect centered kernel alignment and still use entirely different evidence for the answer?**

<details><summary>Forecast and intuition</summary>

I expect a large shared nuisance feature to dominate linear CKA even when the answer-bearing coordinates disagree. If a high similarity survives nuisance removal and predicts matched intervention responses, this specific objection becomes weaker.

Read Sections 2–3 of Similarity of Neural Network Representations Revisited. Let a, b and c be mutually orthogonal centered sample vectors of norm one. Set X=[10a,b], Y=[10a,c]. Linear CKA equals ‖XᵀY‖²_F divided by the product of the two self-Gram Frobenius norms. The result is 10000/10001. Reading the second coordinate in each system gives uncorrelated answers. Removing a leaves zero linear CKA. Large agreement in high-variance structure can obscure an important low-variance difference.

</details>

```python
a, b, c = centered_orthonormal_columns(n=128)
X, Y = stack_columns(10*a, b), stack_columns(10*a, c)
assert close(linear_cka(X,Y), 10000/10001)
for tokens in matched_checkpoints:
    states, residuals, effects = [], [], []
    for model in checkpoints_at(tokens):
        H = matched_states(model, heldout_scenes, readout_time)
        states.append(H)
        residuals.append(remove_train_fitted_nuisance(H, scene_style))
        effects.append(fixed_swaps(model, heldout_pairs))
    record_trajectories(tokens, pairwise_cka(states), pairwise_cka(residuals), effects)
```

**Try to break it** · Apply an orthogonal rotation as an invariance check and shuffle scene correspondence as a null. Match visible context, output task and evaluation examples across architectures. Report optimization effort and observed tokens independently.

**Hand in** · Plot raw and residualized similarities alongside paired held-out swap effects at matched training-token checkpoints. Fix the crossing thresholds on development data and include runs that never cross. A temporal lead does not establish a developmental prerequisite. Pass if the construction recovers both known similarities and you identify a specific condition under which comparing hidden states would be misleading.

**Transfer** · Pair image sequences with textual descriptions whose length tracks the background style. Swap the background independently of object identity and test which model follows which cue.

**Compute** · Run the algebra on CPU. On 24 GB compare two small architectures first, cache pooled states for 256 scenes and add the other families only after matching information access.

<a id="18-1-first"></a>

### 18.1 · Concept Bottlenecks, Backpacks and Interchange Intervention Training

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter18_intrinsic_interpretability/instructions/pages/01_%5B18.1%5D_Concept_Bottlenecks_Backpacks_and_Interchange_Intervention_Training.md) · [Current lesson](http://127.0.0.1:18505/?section=18.1&part=1) · core · [Research anchor](https://arxiv.org/abs/2007.04612)

Background · [1.2](#1-2-first)

**Can a bottleneck predict every annotated concept correctly and still carry a hidden shortcut through its confidence values?**

<details><summary>Forecast and intuition</summary>

I expect the soft channel to encode the shortcut when the downstream objective rewards it. If confidence residuals fail to predict the shortcut within each concept class and matched confidence swaps leave decisions invariant, the leakage hypothesis loses support.

Compare independent and joint training in Concept Bottleneck Models with the test-time interventions in §6.2. Construct two independent balanced bits C for shape and S for border style. The concept score p=0.1+0.7C+0.05S classifies C perfectly at threshold 0.5. Subtracting the class-dependent mean leaves ±0.025, enough to recover S exactly. This is a counterexample to identifying concept sufficiency with high annotation accuracy. A hard threshold would remove this particular residual route.

</details>

```python
p = 0.1 + 0.7*C + 0.05*S
assert all((p > 0.5) == C)
residual = p - class_mean_from_training(p, C)
probe = fit_within_class_probe(residual[train], S[train])
for i, j in matched_shape_pairs(test):
    assert C[i] == C[j] and S[i] != S[j]
    save_change(head(p[i]), head(p[j]))
compare_to_hard_channel(probe, test)
```

**Try to break it** · Match all annotated concepts within donor pairs. Shuffle border labels within shape classes and swap scores between identical styles as controls. Audit direct bypass paths separately before attributing a change to the bottleneck.

**Hand in** · Deliver the four-row counterexample and a learned model comparison. Pass if the planted route is recovered, the hard channel is at chance on the balanced population and a confidence intervention is distinguished from a semantic intervention.

**Transfer** · Repeat with a text sense vector for “bank” and a style cue such as capitalization. Preserve the word sense while swapping style and test downstream answer changes.

**Compute** · Use a CPU MLP trained on 1,024 synthetic examples. On 24 GB use frozen visual embeddings and tiny heads, with hard, soft and jointly trained channels fitted sequentially.

<a id="18-2-first"></a>

### 18.2 · Sparse and Modular Training, KANs and Sparse Trees

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter18_intrinsic_interpretability/instructions/pages/02_%5B18.2%5D_Sparse_and_Modular_Training_KANs_and_Sparse_Trees.md) · [Current lesson](http://127.0.0.1:18505/?section=18.2&part=1) · optional · [Research anchor](https://arxiv.org/abs/2404.19756)

Background · [0.3](#0-3-first) · [18.1](#18-1-first)

**When a sparse network yields a short symbolic expression, how much of that expression is identified by the observed data?**

<details><summary>Forecast and intuition</summary>

I expect a pruned spline network to support several plausible formulas when training coordinates co-vary. Reliable prediction off that curve across seeds, plus the correct response to changing one input alone, would weaken the ambiguity in practice.

Start with the symbolic regression workflow around Figure 2.4 in KAN. Teach f(x,y)=sin(x)+y² on measurements where y=x. A one-input rule h(x)=sin(x)+x² fits every training point exactly. At (0,1) it predicts zero while f predicts one. Even a perfect fit cannot distinguish the two rules on that support. Separately, a hidden sum can shift by a constant if a downstream edge removes the shift. Count functional equivalences when comparing recovered formulas.

</details>

```python
for coverage in ["diagonal", "half_grid", "full_grid"]:
    train = sample_coordinates(coverage, equal_budget=True)
    for model in [spline_network, sparse_tree, modular_mlp]:
        fit(model, train, labels=f(train.x, train.y))
        simplified = simplify_on_dev(model, matched_error=True)
        record_complexity(simplified, include_constants=True)
        test_on_locked_grid(simplified, include_axis_sweeps=True)
```

**Try to break it** · Use a known additive linear case and rescale each coordinate before fitting. Reserve off-diagonal data for final evaluation. In the diagonal condition even simplification and early stopping must use diagonal examples.

**Hand in** · Submit the shortest surviving rule per method and an error versus complexity frontier. Pass if exact diagonal fits can fail the axis test, formula selection costs are recorded and claims of recovery distinguish algebraic equivalence from numerical coincidence.

**Transfer** · Render circles where radius and brightness correlate in training. Break the correlation at evaluation and ask whether a compact explanation recovers area or exploits brightness.

**Compute** · CPU suffices for a 32-by-32 coordinate grid with three seeds and small splines. On 24 GB extend only the image encoder, keeping extracted features fixed during rule comparison.


<a id="stage-18"></a>

## Stage 18 · Finale

### 10.1 · Capstone Research Sprint · from part 5

[Pinned lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/chapter10_capstone_research_sprint/instructions/pages/01_%5B10.1%5D_Capstone_Research_Sprint.md) · [Current lesson](http://127.0.0.1:18505/?section=10.1&part=6) · core · [Research anchor](https://arxiv.org/abs/1506.02629)

Return to the [first visit](#10-1-first). Finish the remaining parts of the original lesson, then defend the proposal on an unseen case.

<a id="u07-first"></a>

### u07 · Reinforcement learning

[Companion lesson](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/40484afce54b3bebd585b5c496cb40d139cf4986/mastery_hub/units/u07_exotic/training/exercises.ipynb) · optional · [Research anchor](https://arxiv.org/abs/2305.18290)

Background · [2.1](#2-1-first)

**Do preference comparisons teach an absolute probability or only a relative change? Contrast a reference-regularized policy with a fixed reward rule.**

<details><summary>Forecast and intuition</summary>

When two response scores are compared using log probability relative to a reference, a strong prior can persist even after a favorable update. I expect equal preference votes to preserve the reference odds in a two-action model with no other data.

Let q denote the reference and π the learned policy. For a fixed comparison, a logistic preference model uses β log[(π₁/π₂)/(q₁/q₂)]. If the observed first-choice share is .75 and β=1, the optimum multiplies reference odds by three. With prior odds 1/9 this yields 1/3, hence probability .25. The preferred option is still less likely.

</details>

```python
for beta in [0.5, 1, 2]:
    score = beta * (log_odds(policy) - log_odds(reference))
    objective = binary_logistic_loss(score, vote_share)
    solve_one_parameter_problem(objective)
    expected = odds(reference) * odds(vote_share)**(1/beta)
    compare_policy_odds(expected)
```

**Try to break it** · Use an exactly balanced vote and a reversed preference as checks. A unanimous sample has an infinite unregularized logistic optimum. Report boundary behavior rather than letting an optimizer's stopping time supply a finite answer. State the assumed reference support.

**Hand in** · Derive the inverse map and exhibit two reference policies producing different outputs for the same votes. Identify why adding a third unobserved action makes absolute probabilities less identifiable.

**Transfer** · Compare short and detailed image captions using a reference with a length prior. Test whether judges reward actual object coverage or additional text regardless of accuracy.

**Compute** · CPU · Exact two-action calculation, then a softmax optimizer. Return to the disconnected comparison graph in 2.4.1.
