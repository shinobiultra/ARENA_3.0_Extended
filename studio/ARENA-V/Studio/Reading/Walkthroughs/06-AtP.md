# 06 · How a fast localization method misses the winning site

**Question.** You can calculate a gradient for every node and afford only 20 exact interventions. What is more dangerous for your shortlist, a false positive at rank 1 or a large true effect at rank 300? Explain how your verification budget changes the answer.

**Primary reading.** Kramár et al., [AtP*](https://arxiv.org/abs/2403.00745v1), 2024 preprint snapshot. Suggested W22 or W27. Allow 32 minutes, or just 12 minutes through the first calculation.

## Start at the evaluation, then backtrack

| Minute | Read | Stop when you can answer |
|---|---|---|
| 0–4 | Start with **Cost of verified recall**, [§4.2, pp. 12–13](https://arxiv.org/pdf/2403.00745v1#page=12). | What would you need to know to evaluate this metric offline? |
| 4–8 | Return to Eqs. 4–5 on p. 5. | At which endpoint is the derivative taken? Which way does the swap run? |
| 8–12 | Cover [Figure 3 on p. 6](https://arxiv.org/pdf/2403.00745v1#page=6). Calculate the saturated example below. | How can the gradient and measured edit differ by two orders of magnitude? |
| 12–20 | Trace Eqs. 7–10, then [Eq. 11 and Figure 4](https://arxiv.org/pdf/2403.00745v1#page=8). | Which nonlinearity gets recomputed, and which derivatives are deliberately interrupted? |
| 20–25 | Read §3.2 on p. 9 and footnotes 5–6. Compare §5.1 on p. 17. | What assumption connects a group effect to a single-node effect? |
| 25–32 | Work the ranking example. Design a diagnostic that could reject the shortlist. | Which missed units can your audit actually see? |

With a clean state $a$, noise donor $a'$ and scalar loss $L$, attribution patching approximates an exact **clean-to-noise** change by

$$
\widehat\Delta=(a'-a)^\top\nabla_a L(a).
$$

The previous walk restored clean states into corrupted runs. Swapping the arrow changes the evaluation point for the gradient and can change the result even after correcting the sign. Draw both arrows before comparing a paper or codebase.

## Two ways to have a tiny gradient

**Saturation.** One key competes with a reference key, attention probability $\sigma(z)$. Change its logit difference from $+8$ to $-8$. Let the downstream score be the attention probability itself. Forecast the signed Taylor and exact changes.

<details><summary>Calculate the missed effect</summary>

The first estimate is $-16\sigma(8)(1-\sigma(8))\approx-.00536$. The exact change is $\sigma(-8)-\sigma(8)\approx-.99933$. Even the sign being correct offers little protection from a ranking error. In this example recomputing the probability change suffices because the downstream readout is linear. The paper’s QK correction recomputes attention changes and uses the downstream derivative at the original state. A nonlinear downstream MLP can still spoil the approximation. A key may change many query rows, whereas a single query changes its own row.

</details>

**Cancellation.** Two downstream paths contribute $g(a)=a$ and $h(a)=-a+a^2$. At zero the two slopes cancel. Move to one. Compute the exact change. Does either isolated slope by itself estimate the combined change reliably for arbitrary $a'$?

<details><summary>Explain the purpose of GradDrop</summary>

The total is $a^2$. The local derivative is zero, the finite change to one is one, and the change to two would be four. The derivative of the first path would predict only two for the second displacement. GradDrop blocks gradients through one layer’s residual contribution at a time, keeping forward activations unchanged. Eq. 11 sums absolute estimates and divides by $L-1$ for $L$ layers before averaging across examples. This exposes some hidden paths for ranking but does not produce a signed exact effect.

</details>

## Measure the cost that matters

There are five sites A–E. Exact absolute effects are $(10,9,3,2,1)$. Screen I ranks A C D E B at estimation cost one forward-equivalent unit. Screen II ranks C A B D E at cost two. Each verification costs one. Which screen is cheaper for finding the true top one? The true top two?

<details><summary>Rank and audit</summary>

For top one, Screen I costs $1+1=2$ and Screen II costs $2+2=4$. For top two they cost $1+5=6$ and $2+3=5$. The target set determines the ranking. The true top set must be known to evaluate these costs. In a new large network it is exactly what you do not know.

A useful preflight is an exhaustive tiny panel. Then sample outside the large-model shortlist, with explicit inclusion probabilities by tier, and measure exact singleton effects on held-out examples. Under uniform sampling of 20 of 100 omitted sites with just one dangerous miss, the chance of seeing it is only .2. A clean sample alone does not certify the other 80 sites.

The paper’s diagnostic compares random groups with and without a node. Additivity would make their mean difference equal to the individual effect under independent inclusion. For a counterexample take $f(a,b)=a(1-2b)$ for binary indicators. The singleton at $b=0$ has effect one, while averaging over a fair $b$ gives zero. Section 3.2 tests a null of a sufficiently large missed effect, an unusual direction worth copying down. That test cannot repair a biased effect proxy.

</details>

**Transfer.** Compare [the gated visual reader](../../Robustness/02-Saturation.ipynb) to the attention example. Both have an uninformative local gradient. One edits input pixels within a threat set, the other edits activations using donors. Write which feasibility guarantee each method has. In two days redo the sigmoid calculation. In nine days derive the cancellation rival. In a month select an exact verification budget for [V3](../../Vision/03-Routing.ipynb) and state why the paper’s fine-grained-node results may not carry over to whole residual blocks.

[Previous · patching](05-Patching.md) · [Next · abstraction](07-Abstraction.md) · [Sprint map](README.md)
