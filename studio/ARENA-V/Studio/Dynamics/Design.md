# When does a head start copying?

**Instructional plan frozen before running any checkpoint.** This is a finite panel in a shared workspace without external registration. I inspected the release, tokenizer, architecture and checkpoint metadata first. The follow-up addresses a gap in the [induction reading](../Reading/Walkthroughs/02-Induction.md). A temporal association between where a head attends and what the network predicts need not establish how the head influences that prediction.

## Panel

Follow the standard Pile version of [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) announced in February 2026. Use the [20 pinned checkpoints](pins.json) spanning step 0 through step 143000. The last checkpoint and the final branch share an identical model object. Use the stored weights promoted to float32 on CPU, evaluation mode, unmodified attention and final LayerNorm unless specified. No generation. Only two forced-choice logits are needed.

All indices start at zero. Use the following sequence of 13 token IDs.

`BOS f0 keyL labelL f1 f2 f3 keyR labelR f4 f5 lead query`

The 13 letters assigned to a roster are distinct. Their roles are keys A and B, labels X and Y, unseen keys U and V, then fillers f0 through f6. The BOS token is ID zero and each letter has a leading space. There are 16 development rosters sampled by permutation of the letters A, C, …, Y. Another 16 evaluation rosters use the disjoint letters B, D, …, Z. The [roster code](roster.py) fixes the random stream and order.

Cross three bits, with the last changing fastest. First put keys in order AB or BA. Independently put labels in order XY or YX. Finally query A or B. These are eight evaluations of one roster. Every lower-order pattern cancels in the signed average over the full cube. Left and right refer to the label positions 3 and 8.

| Family | Lead | Query | Purpose |
|---|---|---|---|
| Development | f6 | A or B | Select two fixed addresses at the last checkpoint |
| Single | f6 | A or B | Held-out repeat |
| Absent | f6 | U or V | Negative control with no repeated letter |
| Double | f0 for a left answer, f3 for a right answer | A or B | Repeat two consecutive letters |
| Conflict | f3 for a left answer, f0 for a right answer | A or B | End with a cue from each pair |

In Absent, score the hypothetical match as if U stood for A and V for B. There is no correct answer in this condition. The four evaluation families reuse exactly the same base rosters. Double and Conflict change both the repetition count and support from the token before the query. They are secondary diagnostic conditions.

## Intervention and quantities

At the query let m be the X minus Y logit. Write s = +1 for a match to the left key, −1 for right, and t = +1 for XY, −1 for YX. The signed target margin is st m. Measure each head’s attention probabilities pL and pR to the two labels, mass a = pL + pR, conditional choice c = s tanh((scoreL − scoreR)/2), and route r = s(pL − pR) = ac. The conditional choice should average to exactly zero in layer zero under the single-cue design. The route can depend on the softmax denominator.

For each of 24 head addresses separately, exchange those two attention weights only at the final query. This preserves total mass and entropy. The main effect is the intact signed margin minus the signed margin after recomputing every downstream operation. Also compute two approximations. First apply the exact local write change directly to the final residual, holding all subsequent writes and the original normalization scale fixed. This effect equals r times the projected signed value difference. Then recompute the final LayerNorm too, still holding subsequent writes fixed. Report these together with the actual intervention.

Use the last checkpoint and Development only to choose the head with highest mean route. Match a control head in the same layer by nearest mean mass, excluding the selected address. Break exact ties by lowest flattened layer-major address. Follow these two addresses unchanged across all steps. Inspect alternative head rankings descriptively, without reselection for the primary endpoint.

## Forecasts

Average the eight variants of each roster first. For each quantity on Single subtract the value on its paired Absent control. Take equal means over the 16 held-out rosters.

1. At the final step, mean signed margin and selected-head exchange effect will each exceed 0.10 logit after subtraction. At least 12 of 16 individual exchange differences will be positive. The selected effect will exceed the matched control effect.
2. For the selected address, compare conditional choice, route and exchange effect after subtraction. Record the first sampled checkpoint at which each reaches half its final value and stays there at all later sampled points. Call this undefined for final values no larger than .001 in their respective units. I expect the route to reach that mark at least one sampled point before the effect. Do not interpolate a learning event between snapshots.
3. I expect the selected address’s fixed-scale approximation to differ from its actual mean exchange effect by less than 0.10 logit on the final Single-minus-Absent comparison.
4. For the final intact signed margin before subtracting controls, I expect Double above Single above Conflict. Report the sign of Conflict too.

No dropping failed or inconvenient conditions. Report ties as failures for directional counts. The same training run supplies every checkpoint. The same letters recur across rosters. Neither axis supports independent-replicate inference. Named families, held-out letters, sampled steps, signs and decision rules are fixed here. Additional diagnostics must be identified as exploratory. No claim concerns unrestricted next-token accuracy, causal effects of further training or natural language learning in general.
