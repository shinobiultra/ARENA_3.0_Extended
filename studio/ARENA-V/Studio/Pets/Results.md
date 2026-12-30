# A choice can reverse before the answer begins

![Early forced choices compared with strict greedy letters and order-sensitive visual swaps](letters.png)

**The left panel counts all photographs and orders.** It uses the empty white strip. The right panel shows standardized mean changes on the designated intervention subset. Here permuted-ink states replace wrong-word states. A different donor and a smaller sample answer a second question.

**Second panel.** [The other 3,077 photos](Extension.md) use the same questions and score sites. The standardized mismatch estimate is 53.70% versus 54.04% here. For a different use of the same records, see [the paired comparison with CLIP](../Mixtures/README.md).

## Primary finding

On 592 held-out photographs with two answer orders each, SmolVLM-256M-Instruct had the exact two-token prefix as the first two greedy choices on 1,182 of 1,184 blank-strip prompts. The third token also fit the exact letter convention on 1,068. On **713** prompts that letter differed from the immediate A/B logit preference. That is 60.22% by prompt count and **54.04%** after equal weighting of species and of breeds within each species. Unparsed cases stay in the denominator. The standardized one-sided lower limit was 51.82% and standardized format coverage was 87.81%, above the .10 and .70 criteria. The finite-panel estimate ranged from 53.00% to 54.70% when deleting a breed and recomputing weights. Breed-specific rates ranged from 21.88% to 90.63%. See [the full roster summary](primary-breeds.csv).

The original experiment was planned at local revision 348e2a9 and the recorder fixed at 529a9ef. As forecast, both gates passed, at least one breed exceeded 30%, A/B mass increased after the prefix and the later correct margin was more sensitive to the printed word than the immediate margin. These outcomes share a checkpoint and a panel. Four directional hits supply little evidence of calibration.

## What was the model choosing?

| Blank strip · weighted | Immediate A/B comparison | A/B after prefix | Exact greedy letter |
|---|---:|---:|---:|
| Fraction of prompts assigned a letter | 100% | 100% | 87.81% |
| Correct among **all** assignments | 58.92% | 54.55% | 45.24% |
| Photos correct under both orders | 24.97% | 9.09% | 6.10% |
| B among **all** assignments | 39.03% | 95.45% | 83.32% |
| Mean probability mass of A and B at this site | .2410 | .8272 | Same later site, conditional path required |

The immediate full-vocabulary winner was one of those letters on just **two** blank prompts. The two forced comparisons ask which letter the model prefers at different sites. All 704 A→B and nine B→A discrepancies on the left require both the prefix and a matching full-vocabulary letter. We have no verdict on the later continuation of rejected paths. A more permissive parser that agrees on accepted letters could put disagreement anywhere between 54.04% and 66.23%. A free-form semantic evaluator could redefine even those accepted outcomes.

**A strong rival.** An image-blind system that prefers A immediately and always greets the user with the exact prefix followed by B would pass the disagreement gates. With the misleading noun, the real model's later forced comparison chose B on **1,184 of 1,184** prompts. Its weighted correct-minus-foil margin still averaged +.0868 logits. A small preference for B when B is wrong and a strong preference when B is correct can yield a positive average margin with zero success on both orders. The later word-minus-ink margin was −.3250, versus −.0781 at the immediate position. A near-zero change to letter accuracy could miss that effect.

## What changed at the intermediate cut?

On 296 prespecified images, let W be the wrong-word state, V the visual-only swap, T the complement-only swap and D the intact permuted-ink donor. The interaction on a chosen answer margin is D−V−T+W. These are averages of per-order changes relative to W, except for the interaction. The complement includes prompt and prefix positions that may have already read the picture.

| Effect at cut 12 | Immediate signed | Later signed | Immediate absolute | Later absolute |
|---|---:|---:|---:|---:|
| Visual | −.0715 | −.0799 | .3190 | .7027 |
| Complement | +.1731 | +.3172 | .2786 | .3682 |
| Interaction | −.0168 | +.0939 | .0688 | .2300 |
| Full donor | +.0848 | +.3312 | .3691 | .8912 |

The later visual-only change averages +.4914 logits with cat listed first and −.6511 when dog comes first. The absolute shift averaged over individual trials is .7027, falling to .1281 when the orders are averaged within a photo before taking the absolute value. A large response with opposite signs would be easy to overlook. The later complement change averages +.3172, but only one of 592 patched trials chooses A. A scalar repair can leave nearly every decision unchanged. These comparisons were chosen as secondary diagnostics. No per-layer search or relative attribution percentage is needed.

Both architectural endpoint checks reproduced the stored A/B logits at both sites exactly. The early no-future-token check covered the first new image's blank features in each recording process. The visual states were switched as a group. There was no additional neutral-strip patch sensitivity run. The records do not adjudicate every token, regenerate a patched conversation, verify unrestricted top-token ties or determine which parts of an off-distribution hybrid are naturally reachable. Among blank prompts eight immediate and two later forced comparisons have a gap below .004 logits, a precision sensitivity diagnostic. No recorded A/B comparison was tied.

**Uncertainty.** The stratified percentile interval describes comparable images in these same breeds under approximate conditional independence. Dependence within animal or photographer would weaken that interpretation. The unequal weights give an equal-variance effective count of about 519 images under independence. In a simple common-variance model with within-breed pairwise correlation ρ, equal-size groups of 16 inflate variance by $1+15\rho$. This is a sensitivity formula. The photographs do not reveal ρ.
