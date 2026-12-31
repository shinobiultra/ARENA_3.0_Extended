# 05 · A heatmap changed. What exactly changed with it?

**Question.** A colleague found a sharp middle-layer peak after adding noise. A matched input substitution spreads recovery across layers. Which heatmap should guide the next experiment? Give a conditional answer tied to the behavior you want.

**Primary reading.** Zhang & Nanda, [Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042v2), Desk X28 in W04. Revisit alongside X27 in W21. Allow 25 minutes. Spend most of them on a single table.

## Read the intervention contract

| Minute | Action | Record |
|---|---|---|
| 0–4 | Inspect [Figure 1 and §2.1](https://arxiv.org/pdf/2309.16042v2#page=2). | Which state enters which run and what is subtracted? |
| 4–9 | Read the paragraphs above §3.1 on p. 4. Cover the counts in [Table 1](https://arxiv.org/pdf/2309.16042v2#page=5). | What changes across rows? How is a head counted? |
| 9–13 | Check the Name Mover column and the dagger notes. Inspect Figure 3’s corrupted run **before** its patched panel. | Does the corruption preserve the original internal competition? |
| 13–18 | Read §4.1 on p. 6 and the account of the all-name booster in §6 on p. 8. | Which score would ignore that booster? |
| 18–25 | Compare [Figure 5 and §5](https://arxiv.org/pdf/2309.16042v2#page=7) with the calculation below. | Is a sliding window a visualization choice or an intervention? |

Corrupt the second subject S2. Symmetric token replacement (STR) replaces S2 with the indirect object so the duplicated name changes. Gaussian noise (GN) perturbs the S2 embedding. The authors restore one head’s output across positions, average over 500 IOI prompts and call an effect detected if it lies two standard deviations from the mean effect. That threshold refers to an empirical distribution of head effects. It is not a familywise statistical test over prompts.

**Cover first.** A headline says GN found no positive Name Movers. Check whether it remains true across the three reported metrics. Then check whether recovering three S-Inhibition heads implies recovering the same three heads.

<details><summary>Audit Table 1 at the level of its cells</summary>

Under probability, GN detects 0/3 Name Movers, while STR detects 1/3. Under logit difference GN and STR each detect 1/3. Under KL divergence GN again detects 0/3 and STR 1/3. A statement that omits the metric can be false by changing one row. Matching counts cannot guarantee matching identities. The dagger also flags a negative detection for head 0.10, contrary to its expected direction.

In §3.2 the authors report mean clean Name Mover attention .58 on IO. Under GN the mass on IO and S1 is .26 and .21 respectively. This is suggestive evidence that GN disrupts internal behavior. STR retains an ordinary prompt, yet a transplanted hidden state can still be a combination absent from the model’s natural trajectories.

</details>

## Work an example in three logits

Use columns for IO, S and a third token. The corrupted logits are $(0,0,2)$. Patch A gives $(3,3,2)$. Patch B gives $(1,0,2)$. Predict the ranking of A and B by change in $P(\mathrm{IO})$ and by change in the IO-minus-S gap.

<details><summary>Reveal the rank reversal</summary>

The IO probabilities are $1/(2+e^2)\approx.1065$, $1/(2+e^{-1})\approx.4223$ and $e/(e+1+e^2)\approx.2447$. A wins on probability. The gaps are $0,0,1$, so B wins on relative name evidence. A may be useful for choosing a name over unrelated words. It cannot explain the direction of preference between these two names. Conditioning probability on just IO and S would produce $.5,.5,.7311$.

The original §4.1 example is different. In GPT-2 XL factual recall, the reported ratio of summed last-subject-token to middle-subject-token patch effects under STR is 4.33 for probability and 1.22 for logit difference. Do not combine these with the GPT-2 small IOI counts as if they were one panel.

For a toy window, let the output be $ab$ and the damaged states $(0,0)$. Restoring either scalar alone to one changes nothing. Restoring both gives one. A sliding window tests the joint replacement. A rolling sum tests singleton effects with no joint replacement. Inspect the cells before labeling a layer.

</details>

## Transfer to the label strip

Use [V1](../../Vision/01-Ink.ipynb) to define the same scene under a blank strip, legible foil and scrambled ink. Write the signed object-minus-foil score before patching. A blank donor removes both glyphs and ink. The scrambled donor changes spatial structure while preserving patch-level ink. A counterbalanced unrelated word can further separate legibility and semantics. Keep the strip geometry fixed. Report paired raw margins, two-candidate preference and a third-candidate or open-vocabulary outcome separately. Use the scene as the unit. Treat the choice of donor as part of the hypothesis.

**Return from memory.** In two days explain why a matched donor can still make an unusual hybrid. In nine days construct a four-class probability reversal. In a month compare restoring three consecutive denoising steps with summing their separate effects. Write the propagation rule before choosing a window.

[Previous · IOI](04-IOI.md) · [Next · AtP*](06-AtP.md) · [Sprint map](README.md)
