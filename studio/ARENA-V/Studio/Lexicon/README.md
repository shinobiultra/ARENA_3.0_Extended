# The same two heads, eight new words

You have a component that passed a difficult test on every photograph. Which would you bet travels farther, its share of a particular **score** or the pattern of its **activity**? After you make that bet, try using the activity pattern in place of the component itself.

**What to open.** Use the [Studio environment](../requirements.txt). Read [the first decision](Design.md) before the results. The lab uses recorded interventions on CLIP ViT-B/32 and 224 CIFAR-10 test photos. It runs offline on CPU. [Replay](Replay.md) documents all files, their origins, controls and optional rerun commands.

| Sitting | Prepare | Deliver |
|---|---|---|
| 1 · 65–85 min | [01 · Universal](01-Universal.ipynb) · [key](01-Universal-solutions.ipynb). Start at [Coalitions](../Coalitions/README.md) if binary masks are new. | A counterexample or a finite guarantee. Separate the outcome for the two scores, then estimate the number of directions. |
| 2 · 70–95 min | [02 · Graph](02-Graph.ipynb) · [key](02-Graph-solutions.ipynb). Draw three words and the signed changes between them. | A shortcut for predicting a held pair and a match-only mechanism that makes a deceptive prediction. |
| 3 · 75–100 min | [03 · Transplant](03-Transplant.ipynb) · [key](03-Transplant-solutions.ipynb). Commit to [the second decision](TransferPlan.md) before opening the scores. | A decision on 4,704 changes. One blind baseline. A constructed model passing all criteria with a 50% systematic error. |

If you have 20 minutes, use exercise 4 of **02** and the last exercise of **03**. Prove what a selective match response and a printed-word lookup can explain together. Then check the [measured result](Results.md).

## Three conversations with papers

1. **Typography.** Start with [the two-paper comparison](../Reading/Multimodal/03-Stickers.md). What must the model do to associate a word with an image? What additional evidence would distinguish a role for glyphs, a duplicate of the object signal and a genuine invariance to how the concept arrived?
2. **Geometry.** Work [Math 01](../Math/01-Bases.ipynb) and [the refusal geometry lab](../Refusal/04-Geometry.ipynb). Can you turn a one-dimensional intervention into a stronger claim about a whole mechanism? Compare the definitions of direction, visit a second observer and change the sign convention in one contrast. Which conclusions survive?
3. **Transport.** Read [the circuit transfer problem](../Paths/README.md) with a result from this lab. Choose the node, message, replacement, background and scoring direction explicitly. Prove the identity of an intervention at a self-swap and construct a pair on which a change of background breaks the claim.

## Come back with the material closed

- **Tomorrow.** On a single drawing, give an example where a component moves a logit toward the answer in every context and never carries half the total change.
- **Day 7.** Recover the mean of the six paths through other words and the held energy ceiling for a deterministic match gate. State the balance assumptions.
- **Day 30.** Explain why a high energy score can coexist with poor image-specific prediction. Design a stronger blind baseline than predicting zero.
- **Day 90.** Fit a small word bank on frozen heads in a new architecture. Hold out the word pair, the visual style and the backgrounds separately. A failed transfer deserves a precise boundary, including the task on which both endpoints still work.
