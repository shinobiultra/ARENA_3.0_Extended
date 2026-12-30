# Mathematics you can defend at a whiteboard

Start with the [qualifying exam](viva.md) to find which tools you need. Cover the solutions and attempt one part at a time. When stuck, return to its numbered tools here. Work in columns for a single activation and rows for a data matrix. Write shapes on both sides. A usable skill means you can derive it, implement it without the library shortcut, change one assumption, and explain how the conclusion breaks. Each unit below is a target for one or two sessions. Revisit it in the real lab.

For a worked derivation and a runnable counterexample, choose a [math workshop](math_studio.md) in place of part of the linked week's investigation.

| Exam | Return to | You should be able to do this cold |
|---|---|---|
| I | M01–05, M09 | Trace an attention update, differentiate the output with respect to a past state, test the derivative. |
| II | M06–08, M10–12 | Diagnose a basis change, an unstable inverse and a missing feature in a tiny dictionary. |
| III | M13–17, M23 | Specify the estimand before a patch. Predict a counterexample and rule out the cheapest shortcut. |
| IV | M18–21 | Differentiate a preference or policy objective, classify every frozen term, explain when a constant reward cancels. |
| V | M22, M24–26 | Compare tied depth, traces, threshold transfer and uncertainty under base-rate shift. |

## If you need a reset

Use [Mathematics for Machine Learning](https://mml-book.github.io/) chapters 2–5 for algebra through vector calculus, 6–7 for probability and optimization, 9–10 for regression and PCA. [MIT 18.065](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) develops matrix intuition. Work an example on paper, then use a numerical solver. For distributions, practice [MacKay](https://www.inference.org.uk/itprnn/book.html) chapters 2, 4 and 8. For estimation and model selection use [ISLP](https://www.statlearning.com/) chapters 5, 6 and 13. For identification use [Brady Neal](https://www.bradyneal.com/causal-inference-course) through backdoor adjustment. For optimization use [Boyd and Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/) chapters 3, 5 and 9. Use [Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) to derive the policy gradient, then [CS336](https://cs336.stanford.edu/) to place it in a real training loop.

**Ten minutes without reference material.** Differentiate $\log(1+e^x)$ stably. Multiply $(3\times2)(2\times4)$ by hand. Normalize two logits that differ by $\log 3$. Explain $\mathbb E[\mathbb E(Y|X)]$. Write a Taylor approximation with a remainder bound. Use Bayes' rule with a rare label. If three are difficult, pair these examples with the [ARENA foundations](../../chapter0_fundamentals/). Continue the practical sessions.

<details>
<summary>Warm-up checks</summary>

The derivative is the sigmoid. Compute it as $1/(1+e^{-x})$ for nonnegative $x$, and $e^x/(1+e^x)$ otherwise. The product has shape $3\times4$ and each entry is a two-term dot product. Softmax gives the higher score probability $3/4$. Conditional means weighted by their group probabilities reproduce the total mean. If the Hessian operator norm stays below $K$ on the segment, the linear approximation error is at most $K\|\delta\|^2/2$. For the last question see [M25](#m25).

</details>

## 01–05 · From data to a derivative

<a id="m01"></a>

### M01 · Tokens, likelihood and information

Given a causal mask, factor $p(x)=\prod_t p(x_t\mid x_{<t})$. Teacher forcing estimates the mean negative log probability on observed prefixes. The minimum expected log loss under true conditional distribution $p$ is its conditional entropy, because $H(p,q)=H(p)+D_{\mathrm{KL}}(p\Vert q)$. In nats, perplexity is $\exp(\bar L)$. A rare cue can change one target position dramatically and barely move aggregate loss.

**Do.** Sum negative log probabilities for a badge record by hand. Predict the loss floor if two independent fair bits and eight deterministic symbols are scored. It is $2\log 2/10$ nats if every deterministic token is predictable from its prefix. Change the factorization to move the badge after the answer. Count only real targets. Compare bits per UTF-8 byte across tokenizers and also report accuracy per matched semantic item. Byte lengths differ by language.

<a id="m02"></a>

### M02 · Softmax, KL and attention competition

For $p_i=e^{z_i}/\sum_j e^{z_j}$ the Jacobian is $F=\mathrm{diag}(p)-pp^\top$. Hence $\nabla_z(-\log p_y)=p-e_y$ and small logit changes incur $D_{\mathrm{KL}}(p(z)\Vert p(z+\delta))\simeq\delta^\top F\delta/2$. This matrix is singular along the all-ones vector. A huge common logit shift leaves probabilities unchanged.

**Do.** Derive $\partial(\sum_j a_j v_j)/\partial s_i=a_i(v_i-\bar v)$ for attention scores $s$. Implement stable log-sum-exp. Each softmax Jacobian column sums to zero. For the attention output, sum derivative vectors over score indices to get the zero vector. Double temperature, keep scores fixed and predict the change in sensitivity, including the $1/T$ multiplier. Test a nearly saturated case where the answer surprises you.

<a id="m03"></a>

### M03 · An attention head as two linear maps and a competition

For $h\in\mathbb R^d$, $W_Q,W_K,W_V$ map to head width $k$ and $W_O$ maps back. Ignoring biases and positional transforms, a score is $h_t^\top W_Q^\top W_K h_s/\sqrt{k}$. The write is $W_O W_V h_s$, weighted by attention. Both composite matrices have rank at most $k$. With rotary positions the score contains $R_t^\top R_s$. Orthogonal rotations generated by the same angle schedule make this depend on relative offset.

**Do.** Build a two-head copier on repeated strings. Change only the source position, then only its value. Disentangle a head attending to a position from the head writing a useful direction. Derive why a high attention score may have a tiny marginal effect if its value equals the weighted mixture. Differentiate the attention pattern as well as the value path.

<a id="m04"></a>

### M04 · Reverse mode and residual composition

If $y=f(x)$, a forward Jacobian-vector product gives $Jv$ while reverse mode gives $J^\top w$. With $h'=h+f(h)$ the local map is $I+J_f$. Expand two blocks and identify the direct path, the two single routes and their composition. The order of the product matters. Computing a dense Jacobian takes $d^2$ stored entries per pair. A random projected derivative only needs two vectors.

**Do.** Compare $w^\top Jv$ with $v^\top J^\top w$ and a centered finite difference for step sizes $10^{-1}$ through $10^{-7}$ in float64. Expect truncation at large steps and cancellation at tiny steps. Repeat with a ReLU that is exactly at zero. In the transformer lab, read the handwritten backward pass and check every parameter matrix with a separate random direction.

[Workshop: Do repeated examples teach the right slope?](math_studio.md#slopes)

<a id="m05"></a>

### M05 · Normalization is part of the readout

For $r=\sqrt{x^\top x/d+\epsilon}$ and $N(x)=x/r$,

$$
J_N(x)=I/r-xx^\top/(dr^3).
$$

The radial gain is $\epsilon/r^3$ and every orthogonal gain is $1/r$. Add learned gain by left multiplying by a diagonal matrix. LayerNorm also centers with $P=I-\mathbf1\mathbf1^\top/d$, so use $J_N(Px)P$ before its gain. Freezing the scale is an approximation that drops a term.

**Do.** Compare steering along $x$, a perpendicular vector and a common shift at the input to each norm. Explain why averaging pre-normalization vectors and averaging post-normalization readouts disagree. Test a logit lens with the correct final norm and with it omitted.

## 06–12 · What is a feature?

<a id="m06"></a>

### M06 · Least squares under a label budget

For centered data $X=U\Sigma V^\top$, ridge solves $\min_w\|Xw-y\|^2+\lambda\|w\|^2$. The solution is $\sum_i v_i\,\sigma_i u_i^\top y/(\sigma_i^2+\lambda)$. Ordinary least squares amplifies small singular directions. Truncated PCA removes them. Ridge shrinks them continuously. The effective degrees of freedom of the ridge smoother are $\sum_i\sigma_i^2/(\sigma_i^2+\lambda)$, excluding an unpenalized intercept.

**Do.** Set $x=(10z,0.1y)$ where $z$ and $y$ are independent centered signs. The first PC is useless for predicting $y$ in the population. First compare PCA ranks 1 and 2. Add 511 independent nuisance columns. Compare raw ridge, PCA ranks 8 through 512 where feasible, whitened features and a random projection. Refit centering, scaling and PCA within each training fold. A centered set of $n$ samples has rank at most $n-1$. Report any unlabeled external pool used to estimate a 512-dimensional basis.

[Workshop: Ridge and weak signals](math_studio.md#ridge)

<a id="m07"></a>

### M07 · Basis, equivalence and representation similarity

If $z'=Rz$ and the next linear map becomes $WR^{-1}$, the function is preserved. Orthogonal $R$ also preserves norms and dot products. Elementwise nonlinearities usually break arbitrary basis changes. For centered, row-aligned $X,Y$, linear CKA is $\|X^\top Y\|_F^2/(\|X^\top X\|_F\|Y^\top Y\|_F)$. Compare with CCA, which whitens each space and needs regularization when rank is limited.

**Do.** Plot CKA, held-out Procrustes alignment error and probe transfer after rotation, anisotropic scaling and permutation of example rows. Derive the orthogonal minimizer of $\|XR-Y\|_F$ from the SVD of $X^\top Y$. If $U\Sigma V^\top=X^\top Y$, it is $UV^\top$. Never fit it on the unseen test language.

<a id="m08"></a>

### M08 · Why the angle changes

Stack $m$ unit directions in $D\in\mathbb R^{d\times m}$. The Gram matrix $G=D^\top D$ has trace $m$ and rank at most $d$. Cauchy–Schwarz on its nonzero eigenvalues gives $\|G\|_F^2\ge m^2/d$. Thus mean squared off-diagonal cosine is at least $(m-d)/(d(m-1))$ for $m>d$. This is a pressure on aggregate interference. It cannot pick the angle between a named pair.

**Do.** Put three unit directions in two dimensions. A regular triangle attains $1/4$. Two opposite directions and an orthogonal third give $1/3$. For nonnegative features and a signed scalar $h=a-b$, decode with $[h]_+,[-h]_+$. If both are positive, each reconstruction loses $\min(a,b)$. Vary joint activation at fixed marginal frequencies, relative importance and decoder bias. Explain why a learned model might accept the larger geometric average. Distinguish the two opposite rays from the signs of one truly bipolar variable.

<a id="m09"></a>

### M09 · From Jacobians to a readable vocabulary

Write $J_{\ell,s\to t}=\partial h_{L,t}/\partial h_{\ell,s}$. With fixed length $T$ a useful implementation averages over sources and sums reachable targets. Compare it with a same-position mean and a single prompt's derivative. Decode $U N(Jh)$ and record top-k recall for an **intermediate** variable. An output logit difference for a single intervention is a distinct target.

**Do.** In [Experiment 02 of the CPU notebook](../labs/Five-Experiments_exercises.ipynb), add a factor that flips a Jacobian's sign across two equally common contexts. The average can vanish while both local derivatives are strong. Fit signed coefficients $a_k$ for cluster maps $J_k$ and derive the ridge normal equations after vectorizing $J_kX$. Compare with identical-label random groups and a scalar-rescaled mean. J++ changes backward rules and the objective. Validate as an estimator, reserving numerical differentiation for the true derivative.

<a id="m10"></a>

### M10 · Sparse coding, dead units and scoring the residual

An SAE writes $z=f(W_e(h-b)+b_e)$, $\hat h=b+Dz$. Compare $\|h-\hat h\|^2+\lambda\|z\|_1$ with a hard top-k code. If decoder column norms are unconstrained, scaling $D$ up and codes down can reduce the penalty without improving the reconstruction. Track feature frequencies, dead units, variance explained on held-out states, downstream KL and the residual $e=h-\hat h$.

**Do.** Replace one feature while retaining $e$. Repeat after discarding $e$ and after using a matched random feature. Distinguish the effect of the feature from the effect of replacing the entire model component by an approximation. Compare a crosscoder across checkpoints and a transcoder predicting the MLP's write. Test whether a rare feature splits into several features after doubling width.

[Workshop: Which feature matches survive deletion?](math_studio.md#transport)

[Workshop: Recovering neighbors on a noisy ring](math_studio.md#ring)

<a id="m11"></a>

### M11 · Geometry beyond straight lines

For a smooth map $f$, the matrix $J_f^\top J_f$ measures local squared displacement in output space. For logits with probability geometry use $J_f^\top FJ_f$. Near-null singular directions may move an activation a long way while changing outputs little. Repeated singular values leave individual axes ambiguous. Compare subspaces via principal angles from the singular values of $Q_1^\top Q_2$ for orthonormal bases.

**Do.** Embed a circular latent variable as $(\cos t,\sin t)$. Compare linear regression on $t$ against regression on its sine and cosine, decoding with atan2. Slide along a tangent, then along a matched arc, and report radius drift. Repeat on a birth-year or orientation task. Check whether a local manifold explains more held-out changes than a straight steering vector.

[Workshop: Did the direction move or did the plane move?](math_studio.md#eigengap)

[Workshop: Recovering neighbors on a noisy ring](math_studio.md#ring)

<a id="m12"></a>

### M12 · Optimization and when a circuit appears

For a quadratic $\frac12 x^\top Hx$ with positive definite $H$, gradient descent contracts every eigendirection for $0<\eta<2/\lambda_{\max}$. Momentum, Adam, gradient clipping and decoupled weight decay change the dynamics. In AdamW, the explicit decay contribution is $-\eta\lambda w$. An L2 penalty inside an adaptive gradient is preconditioned, so it generally acts differently.

**Do.** Write a two-coordinate optimizer and log update-to-weight ratios. In a toy sequence model save checkpoint, optimizer state and data order. Compare loss with a circuit score across seeds. For a periodic input, expand the logits in sine and cosine modes, ablate a frequency pair and reconstruct. A sudden behavioral jump may hide a gradual increase in a Fourier coefficient.


## 13–17 · Evidence for a mechanism

<a id="m13"></a>

### M13 · Intervention, mediation and what a patch identifies

Let an image $I$ and history $C$ affect a hidden state $H$ and answer margin $Y$. With a fixed deterministic model, run both histories for the same image to measure $Y(i,1)-Y(i,0)$. Random assignment alone can identify an average effect under standard assumptions, leaving unobserved individual outcomes unknown. Conditioning on a selected mediator or a correct answer changes the population. Compare the total effect to $Y(i,0,H(i,1))-Y(i,0,H(i,0))$. This is an implemented interchange on the computational graph. Performing the swap is possible even if the combination never occurs naturally.

**Do.** Construct a four-cell image-by-history factorial and compute the difference of the two history effects. Compare a history-state swap, a physical image swap and a random matched donor. Stratify by whether the counterfactual high-level variable should change the answer. Reject a benchmark where a constant base answer passes every interchange.

[Workshop: Paired effects and mediation](math_studio.md#causal)

[Workshop: Which answers did the four heads bring back?](math_studio.md#retention)

[Workshop: Does an instruction stop the same answers before and after the question?](math_studio.md#overlap)

<a id="m14"></a>

### M14 · Path attribution, necessity and cancellation

For a path from $a$ to $b$, integrated gradients assign coordinate $i$ the quantity $(b_i-a_i)\int_0^1\partial_i f(a+t(b-a))\,dt$. The sum equals $f(b)-f(a)$ for a suitably regular function by the chain rule. Patching one coordinate at a time gives different allocations when effects interact.

**Do.** Take $f=x_1x_2$ with baseline $(0,0)$ and endpoint $(1,1)$. Both standalone additions give zero, both deletions give one, straight-path IG gives half each. Compute the Shapley average over both orders. Now use $f=x_1^2x_2$. The same Shapley values remain but IG gives $2/3,1/3$. In a [Shapley analysis](../experiments/experiments.md) write down what a missing feature actually means and which correlations the sampler destroys.

[Workshop: Paired effects and mediation](math_studio.md#causal)

<a id="m15"></a>

### M15 · Training data and attribution

Minimize $L(\theta)+\epsilon\ell_i(\theta)$. Differentiate the stationarity condition to obtain $d\theta^*/d\epsilon=-H^{-1}\nabla\ell_i$ at a differentiable isolated optimum with nonsingular Hessian. The change to a scalar test score has an additional left factor $\nabla s^\top$. With a mean loss, deletion at fixed denominator corresponds to $\epsilon=-1/n$. Renormalization, regularization and finite training alter the comparison.

**Do.** Refit ridge after removing one example. Compare exact, linearized and damped effects. For a tiny network, estimate Hessian-vector products without storing $H$. Log solver residuals and vary damping. Compare with subset-trained datamodels and data Shapley. Evaluate a group deletion if duplicates share the cue. A high-ranked example proposes where to look for a cause.

<a id="m16"></a>

### M16 · Causal abstraction, alignment and edits

A high-level algorithm specifies variables and the answer after a swap. Map an activation to a rank-$r$ subspace with orthonormal columns $Q$. Interchange $h'=h+QQ^\top(h_s-h)$. Check idempotence and invariance to internal rotation within the chosen subspace. Score how often the low-level result matches the high-level counterfactual. Include split-by-template controls and transfers to new source classes.

**Do.** A dormant coordinate $d$ and used coordinate $u$ feed $y=u$. Patch along $(1,1)/\sqrt2$ from a donor with only $d$ changed by 2. The projection adds 1 to both coordinates. The answer changes despite the original readout ignoring $d$. Test donors that vary $u$ separately. For a linear write constraint $B\delta=b$, compare $B^+b$ with a constrained edit under a covariance-weighted norm. Always report the residual.

[Workshop: Constrained edits](math_studio.md#edits)

[Workshop: Do repeated examples teach the right slope?](math_studio.md#slopes)

<a id="m17"></a>

### M17 · Generalization and leakage

Empirical risk in a mixture is $\sum_g p_gR_g$. A frequency shift can reverse a ranking while each conditional risk stays constant. Importance weighting by $q_g/p_g$ requires support wherever the target has mass. Effective sample size $(\sum_i w_i)^2/\sum_i w_i^2$ warns when a few examples dominate.

**Do.** Build a metadata-only baseline on paper extraction or visual bias. Split by paper or scene, then author/topic or object family, and finally language. Contrast a token-length heuristic with hidden states using the same sample budget. Estimate precision at a threshold chosen for 80% validation recall. Report realized recall on transfer. Never reselect on the target test labels.

## 18–21 · Training, preference and language as a bottleneck

<a id="m18"></a>

### M18 · Sequence training and credit

For a causal model the loss over a mask $m$ is $-\sum_t m_t\log p_\theta(x_t|x_{<t})/\sum_t m_t$. During SFT, prompt tokens can have zero direct loss yet receive gradient through their influence on completion tokens. A low-rank weight update $BA$ of rank at most $r$ can create complex input-dependent changes through the remaining nonlinear network.

**Do.** Hand-shift the thirteen-symbol ASK example. Compare mean loss over supervised tokens with the average of per-example means when lengths vary. Fit LoRA to a toy task, plot singular values of $BA$ and changes to final logits, then test a new template. Check whether a change at the explanation position can alter a previous sampled answer in a causal forward pass.

<a id="m19"></a>

### M19 · Preference objectives and reward models

In a binary comparison, a Bradley–Terry model gives $P(w\succ l)=\sigma(r_w-r_l)$. Adding a shared prompt constant leaves all pairwise probabilities invariant. For a fixed reference policy and positive coefficient $\beta$, the KL-regularized optimum under unconstrained distributions is proportional to $\pi_{\mathrm{ref}}(a|x)\exp(r(x,a)/\beta)$. Substitute the implied reward difference into the pairwise likelihood to obtain DPO's logit $\beta[\log(\pi_w/\pi^0_w)-\log(\pi_l/\pi^0_l)]$.

**Do.** With reference probabilities $(0.5,0.5)$ and policy $(0.8,0.2)$, at $\beta=1$ the logistic preference probability is 0.8. Reverse the pair. Derive why a prompt-only reward is invisible. Compare summed sequence likelihood and length-normalized scores as different choices. What changes if the reference assigns zero probability to an otherwise desired action?

<a id="m20"></a>

### M20 · Score functions, PPO and GRPO

For sampled actions from $\pi_\theta$, $\nabla E[r]=E[r\nabla\log\pi_\theta]$ when the reward is fixed and standard interchange conditions hold. A baseline independent of the action given the state has zero expected score contribution. A sample mean that includes the action itself is different. For independent draws in a group of size $G$, centering by that mean without dividing by SD scales the expected score estimator by $1-1/G$. Dividing by the random group SD changes it again.

**Do.** Expand the diagonal and off-diagonal terms to prove the factor. For a frozen rollout policy, $\rho=\pi_\theta(a)/\pi_{\mathrm{old}}(a)$. Maximize the smaller of $\rho A$ and its clipped counterpart. For positive $A$ the gradient stops above the upper limit. For negative $A$ it stops below the lower limit. Derive $\partial D_{\mathrm{KL}}(p\Vert q)/\partial z_i=p_i(\log(p_i/q_i)-D_{\mathrm{KL}})$ for $p=\mathrm{softmax}(z)$. Check the [badge lab](dynamics.md) against finite differences away from clipping boundaries.

[Workshop: Baselines in policy gradients](math_studio.md#gradient)

<a id="m21"></a>

### M21 · Reconstruction, information and semantics

For latent $H$, description $Z$ and reconstruction $\hat H$, a code can retain information while renaming every class. A bijection of $Z$ with an inverse change in the decoder preserves reconstruction. Under squared loss the best population decoder is the conditional mean $\mathbb E[H|Z]$. This follows by adding and subtracting the conditional mean and canceling the cross term. The objective rewards aspects of state with high squared contribution, which can include nuisance variables.

**Do.** Construct two identical reconstruction curves and opposite external lexical accuracy. Add a held-out decoder, paraphrase and meaning-changing edit. Measure downstream change when $\hat H$ replaces $H$. Use the training-set mean as a baseline on held-out examples and specify the formula for explained variance. Distinguish MSE, expected negative log error, behavioral fidelity and human semantic truth. A monotone reward transform can change within-group advantage magnitudes even when rankings agree.

## 22–26 · Time, vision and statistical judgment

<a id="m22"></a>

### M22 · Loops, stability and filtering

For $s_{k+1}=F_\theta(s_k,x)$, local perturbations propagate as ordered products of state Jacobians. Shared weights do not guarantee identical Jacobians. Near a differentiable fixed point, a spectral radius below one implies local asymptotic stability for the autonomous map. A non-normal matrix can transiently amplify perturbations. With $A=\left(\begin{smallmatrix}.8&4\\0&.8\end{smallmatrix}\right)$ the off-diagonal of $A^k$ is $4k(.8)^{k-1}$. A visibly moving state may nevertheless approach a fixed point.

**Do.** Plot $\|A^kv\|$ for both coordinate vectors. Compare adjacent-state distance, answer entropy and the effect of removing a clue. For a hidden Markov process derive the filter $b'\propto p(o|s')\sum_s p(s'|s)b(s)$. Construct two beliefs with the same leading class but different runner-up. Supply the same new likelihood and show how the next answer differs.

[Workshop: Can a stable loop change its mind twice?](math_studio.md#transient)

[Workshop: Predict a later choice from early scores](math_studio.md#temporal)

<a id="m23"></a>

### M23 · Vision, predictive objectives and diffusion

For unit image and text vectors define $S_{ij}=u_i^\top v_j/\tau$. CLIP averages a row and a column cross-entropy against the diagonal. Similarity of a local image token to contextual text neighbors is another statistic. Compare it to a change in answer after the object is replaced. In a joint-embedding predictor, a constant representation can make a naive prediction loss trivial. Check feature covariance, rank and held-out discrimination under the chosen teacher update.

**Do.** Set a $2\times2$ logit matrix with diagonal $\log 3$ and zeros elsewhere. Symmetric CLIP loss is $-\log(3/4)$. Exchange captions. In diffusion derive $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$ by composing independent Gaussian updates. With fixed noise, compare intervention at equal signal-to-noise ratios across schedules. State why one latent-step comparison can be misleading.

[Workshop: Can a nearly distance-preserving sketch change the word?](math_studio.md#sketch)

<a id="m24"></a>

### M24 · Power and paired uncertainty

For paired binary outcomes let $D$ be success difference in $\{-1,0,1\}$. If discordance probability is $q$ and mean difference is $\Delta$, then $\mathrm{Var}(D)=q-\Delta^2$. A rough two-sided 5% test with 80% power uses $n\approx(1.96+0.84)^2q/\Delta^2$ independent pairs near the null. For $q=.30,\Delta=.10$ this suggests about 236. This is planning arithmetic. Simulate the intended analysis with cluster sizes and missingness before fixing the sample.

**Do.** Bootstrap scenes with all their prompts, patches and languages kept together. Compare with a row bootstrap. For three training seeds show each seed separately and state whether inference conditions on those seeds. Use paired permutation only under a defensible exchangeability null. Predeclare a primary contrast or correct a family of searches, for instance with Holm's sequential thresholds. Resample the selection procedure too if your interval is meant to include tuning uncertainty.

[Workshop: Resampling independent scenes](math_studio.md#bootstrap)

<a id="m25"></a>

### M25 · Monitoring under a rare base rate

For prevalence $p$, recall $r$ and false-positive rate $f$, precision is $pr/(pr+(1-p)f)$. At 1% prevalence with 80% recall and 5% FPR, expect 80 true and 495 false alerts per 10,000, or 13.9% precision. To reach 50% precision at that recall, $f$ must be at most $0.00808$. With zero false positives in $n$ independent negatives the one-sided 95% upper limit is $1-.05^{1/n}$, approximately $3/n$.

**Do.** Recompute for your actual prevalence and costs. Freeze the threshold on validation. Plot precision–recall, reliability, Brier score and coverage after abstention. Report the no-alert case explicitly. Rank metrics can stay constant while calibrated probabilities drift. A detector calibrated for a model you later train against needs a new, independent outcome check.

[Workshop: Base rates and monitoring](math_studio.md#prevalence)

<a id="m26"></a>

### M26 · Designs that survive contact with a reviewer

Write down the target population, experimental unit, randomization, label generation and missing outcomes. Distinguish a measurement claim, a causal claim in one network, an across-training claim and a deployment forecast. For a multilevel design, draw random intercepts for scene and template and a random slope for history. Check whether the available number of groups can support the model. Compare a simpler paired estimate. Record the smallest effect worth acting on.

**Do.** Mask the results section in a published paper. Forecast the sign, a 50% interval and a result that would change your mind. Score interval coverage over repeated papers, log selection criteria and inspect public reviews after your own critique. Convert one objection into a prospective control. To graduate, switch a held-out model or task family and let a collaborator try to falsify the strongest sentence in the abstract.

## Optional depth when a project demands it

- **Inverse problems and identifiability.** Derive dictionary ambiguity under permutation and rescaling. Explore sparse recovery assumptions, coherence bounds, random matrix spectra and unlabeled sample complexity before interpreting an SAE as ground truth.
- **Optimization and systems.** Model optimizer states, gradient accumulation, distributed reductions, mixed-precision accumulation and activation checkpointing. Verify equivalence on one tiny batch. Estimate both memory and bandwidth before increasing width.
- **Probability beyond averages.** Study Bayesian partial pooling, sequential testing, missing-not-at-random outcomes and sensitivity analysis. Simulate coverage under a known data-generating process before trusting a fancy estimator.
- **Dynamics and geometry.** Learn Lyapunov functions, local curvature, manifold charts, optimal transport and equivariance when straight-line probes fail. Require a cheaper discriminating baseline and a precisely stated invariance first.
