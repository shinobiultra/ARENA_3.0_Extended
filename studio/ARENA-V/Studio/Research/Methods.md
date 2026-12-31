# The oral qualifying exam · mathematics that changes a decision

Use these as short, closed-book derivations. Draw the objects, express the counterfactual, work the algebra, then implement a failure case. Each solution includes a reason the formula might mislead you. Revisit any failed item twice, after one and four weeks. A correct answer without a domain of validity earns a retry.

## 1 · W03 · Does normalization erase a direction?

A pre-LN block adds $F(\mathrm{LN}(x))$ to $x$. A colleague proposes probing $x$ for brightness and then ablating the mean direction across channels. Predict the immediate effect inside the block and the effect on a residual probe. Derive a Jacobian-vector product for a general edit.

<details><summary>Derive it</summary>

Let $P=I-\mathbf1\mathbf1^\top/d$, $u=Px$, $s^2=u^\top u/d+\epsilon$. Differentiating $u/s$ gives

$$D\mathrm{LN}_x[v]=\mathrm{diag}(\gamma)\left(Pv/s-u(u^\top v)/(d s^3)\right).$$

A common offset vanishes exactly. A radial perturbation $v=u$ survives only as $\gamma\odot u\epsilon/s^3$. Yet the residual path includes $v$ itself. A probe on that stream can move while the branch reads an identical vector. Repeat with RMSNorm, where $P=I$ and the mean-direction guarantee disappears. For a finite edit, compare this first-order forecast with an actual forward pass at three magnitudes. This is a local statement about the boundary you chose.
</details>

## 2 · W06 · Can the score improve without learning a new alignment?

Scale every logit in an image-to-text row by the same positive factor $a$. Find the derivative and curvature of the negative log-likelihood of the paired item. What happens to retrieval, calibration and loss? A duplicate correct caption is in the batch.

<details><summary>Derive it</summary>

For fixed similarities $s$, $L(a)=-a s_y+\log\sum_j\exp(a s_j)$. Then $L'=\sum p_js_j-s_y$ and $L''=\mathrm{Var}_p(s)\ge0$. Correct strict winners get lower loss with increased scale. A mistaken top choice eventually costs arbitrarily much. No ranking changes, including ties. Two identical correct top candidates with a single target impose a loss floor of $\log 2$. With a positive set $A$, try $-\log\sum_{j\in A}p_j$. Different positive sets encode different semantics. Contrastive accuracy, pooled probability and probability calibration answer different questions.
</details>

## 3 · W11 · When do rotations preserve a conclusion?

A bridge $R$ maps audio to visual residuals. You fit it orthogonally using paired anchors with columns in $X,Y$. Show why an entire direction can remain free under perfect training scores. Is a sparse axis discovered by a dictionary invariant?

<details><summary>Derive it</summary>

Expand $\|RX-Y\|_F^2$ for orthogonal $R$. Maximizing $\mathrm{tr}(R^\top Y X^\top)$ gives $R=UV^\top$ when $YX^\top=U\Sigma V^\top$, by bounding each diagonal of $U^\top R V$ by one. In a zero singular subspace, a whole orthogonal block is unconstrained. If $X$ spans only the first axis in two dimensions, reflecting the second preserves every anchor. Test a new vector with a second coordinate. A transported decoder direction and its dual readout can preserve behavior under a basis change while “unit 37” loses its meaning. Generic rotations do not preserve elementwise sparsity. Try [Delta’s equivalence case](../../Frontier/Equivalence.md).
</details>

## 4 · W16 · Which SAE error matters?

Let $x=Dz+e$ and a downstream signed margin be $m(x)$. Compare decoding after setting one feature to zero, subtracting its contribution from $x$, and re-encoding. Show why the squared error of the dictionary alone cannot predict a sign flip.

<details><summary>Derive it</summary>

Deleting by decoding produces $x-e-D_j z_j$. Subtraction gives $x-D_j z_j$. Even with no deletion these differ by $e$. For a linear reader $w^\top x+b$, the difference in margins is $w^\top e$. Errors of equal norm can be parallel, orthogonal or opposed to the readout. A class flip also depends on the intact distance to zero. Re-encoding at the new point can change the active set. For nonlinear readers keep the local gradient forecast and the exact forward difference. Vary edit size and include a reconstruction-only baseline. Report signs by prevalence as well as mean loss.
</details>

## 5 · W23 · Does a pathway exist or does the score saturate?

Two repairs add 2 to an initial logit of 0 each. Compute the interaction on the logit and probability scales. Which scale should you prefer for a mechanism paper and for an operating threshold?

<details><summary>Derive it</summary>

The logit contrast $4-2-2+0$ is zero. On the probability scale $\sigma(4)-2\sigma(2)+\sigma(0)\approx-.280$. Even a linear latent model can show diminishing returns after a sigmoid. Thresholding at .95 instead gives an AND gate and positive interaction. Predeclare the scale appropriate to the mechanism, report an operational scale separately, and test whether a fitted scalar link already predicts the discrepancy. In V3 even the projected score includes normalization and a nonlinear MLP. A logit contrast alone cannot assign the interaction to attention.
</details>

## 6 · W27 · How much faith should you put in attribution patching?

With donor displacement $\delta$, you rank sites by $\nabla m(x)^\top\delta$. Give an error bound, a failure near an activation boundary and a fair validation design.

<details><summary>Derive it</summary>

Integrate the gradient along the path. If it is $L$-Lipschitz there, the residual magnitude is at most $\int_0^1 Lt\|\delta\|^2dt=L\|\delta\|^2/2$. For ReLU at $x=-.1$ with $\delta=.2$, the gradient predicts zero while the exact gain is .1. There is no globally continuous gradient across the kink. Validate exact effects on a stratified sample including low-ranked sites, not just the winners. Separate prompts used to choose the layer from prompts used to evaluate a locked shortlist. A cheap local approximation is a screening device until validated. Compare [Attribution Patching](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching) and [AtP*](https://arxiv.org/abs/2403.00745).
</details>

## 7 · W33 · Why can preference optimization teach refusal?

For a chosen answer $a$ and rejected answer $b$, write $z=\beta(\log(\pi(a)/\pi_0(a))-\log(\pi(b)/\pi_0(b)))$. Differentiate $-\log\sigma(z)$. A cautious refusal beats an incorrect visual answer. What has the pair taught the model?

<details><summary>Derive it</summary>

The gradient is $-\beta\sigma(-z)(\nabla\log\pi(a)-\nabla\log\pi(b))$ for a fixed reference. It rewards a relative gap. It does not specify how a third correct answer should compare with either one. With shared parameters both answers can lose absolute likelihood while the gap increases. Cross answerability with descriptor group. Compare grounded correctness, inappropriate refusal and unsupported detail under fixed decoding. A reference checkpoint controls one part of the objective, not changes in training data.
</details>

## 8 · W36 · Which training record caused a failure?

Approximate upweighting a training example by $\epsilon$ at a differentiable optimum. Why might a similar-looking nearest image be the wrong suspect? What would count as a serious check?

<details><summary>Derive it</summary>

Differentiate $\nabla L(\hat\theta_\epsilon)+\epsilon\nabla\ell_i(\hat\theta_\epsilon)=0$ at zero. With nonsingular Hessian $H$ and a differentiable local solution branch, $d\hat\theta/d\epsilon=-H^{-1}\nabla\ell_i$. For a test loss the effect is $-\nabla\ell_*^\top H^{-1}\nabla\ell_i$. Similarity of final embeddings ignores labels, residual errors, curvature and trajectory. In deep networks singular curvature and path dependence undermine the derivation. Use paired retraining with random matched deletions at a tractable scale. Check ranking and calibration separately, keep near duplicates grouped, and avoid identifying people as causes. Compare [influence functions](https://arxiv.org/abs/1703.04730) and [TRAK](https://arxiv.org/abs/2303.14186).
</details>

## 9 · W40 · A detector flags twice as often. Did harm double?

For an adult metadata audit let sensitivity be $s$, specificity $c$, observed flag rate $q$ and true rate $p$. Derive a correction. Examine $(s,c)=(.90,.96)$ at $q=.05$ and $.10$. Can a common true rate explain those flags under different specificities?

<details><summary>Derive it</summary>

$q=sp+(1-c)(1-p)$ gives $p=(q+c-1)/(s+c-1)$. The corrected rates are .0116 and .0698. Conversely at $p=.04,s=.90$, false positive rates .01458 and .06667 reproduce the two flags. A rare outcome is sensitive to small specificity errors. As $s+c$ approaches one, the inversion is unstable. Incompatible values outside [0,1] diagnose sampling or transport problems. Refit calibration inside the bootstrap with labeled positives and negatives, account for sampling weights, keep adjudicator uncertainty visible and do not condition only on outputs that passed a filter.
</details>

## 10 · W49 · How many independent examples are there?

You evaluate 24 templates, eight scenes per template and five paired random draws per scene. For the difference $d_{ijk}=\mu+u_i+v_{ij}+e_{ijk}$, suppose independent zero-mean terms with SDs .12, .16 and .25. Derive the standard error. What if five seeds are deliberately reused across all scenes?

<details><summary>Derive it</summary>

For nested draws the variance of the mean is $.12^2/24+.16^2/192+.25^2/960$, giving SE .0283. Treating every row as independent gives about .0103. A shared random seed term with variance $\tau^2$ adds $\tau^2/5$ if independent of the other components. If seeds are fixed by design, a conditional inference may be appropriate. In a crossed design, specify whether target generalization concerns new prompts, new random inputs, both or neither. Use [the crossed-design lab](../../Frontier/Crossed.md) before choosing a bootstrap. Keeping the five draws together within prompt alone cannot capture shared-seed variation across prompts.
</details>

## 11 · W55 · Can a pretty sweep survive selection?

You tried 20 independent null tests at .05 and selected the largest effect. Give the probability of at least one nominal hit. Redesign for correlated layers. Decide whether failure to reject implies practical equivalence.

<details><summary>Derive it</summary>

$1-.95^{20}\approx.642$. Independence rarely holds across layers. Bonferroni with .0025 per test controls familywise error by the union bound without independence. Another option is a prespecified maximum statistic under valid joint permutations. Each permutation must rerun the same selection pipeline and respect exchangeability at the randomization unit. Simpler still, freeze one hypothesis on discovery and use an untouched family split. For equivalence prespecify a meaningful margin and require the entire appropriate interval inside it. A wide interval that crosses zero is inconclusive.
</details>

## 12 · W60 · Defend an apparently contradictory result

The image was classified correctly in 90% of originals, 70% after a perturbation, and a patch restores 85%. Can you report the fraction of previously broken examples fixed? Work with 100 instances, no ties.

<details><summary>Derive it</summary>

Correct-original and wrong-perturbed overlap ranges from 20 to 30. With 85 correct after patching, at least five of the smallest possible broken set are repaired and at most all are. The repair fraction therefore ranges from $5/20=.25$ to one. The lower bound is attained by placing all 15 final errors in a broken set of 20. The upper bound is attained by placing the 15 elsewhere. This says nothing about harms introduced on earlier successes. Save the eight joint counts and per-instance margins, then repeat on a held-out family. Return to [the blind diagnostic](../../Practice/01-Blind.md).
</details>
