# What does reversing a video miss?

**Plan recorded before collecting the procedural panel.** This is an instructional plan in a shared workspace, without independent registration or a sealed test set. A prior smoke test checked model loading and runtime on zero-valued tensors. This file fixes the example roster and comparisons before looking at moving-shape results.

## Endpoint and population

Use the Hugging Face conversion of VideoMAE-S fine-tuned for Something-Something V2, revision `55947f6dd36aaeff50bcc796a2d93d8e3c0246ad`, with its published configuration and 16 sampled frames. Evaluate in float32 on CPU with Transformers 4.57.3, the installed SDPA backend, a single crop per clip, no masking, no dropout and no fitting. Use the classifier with all 174 classes. Record the actual architecture and image normalization.

Take the complete 24-clip product in this order.

1. Disk or square with radius or half-width 15.
2. Teal or amber on the same plain background.
3. Vertical step of 4, 8 or 12 pixels per sampled frame.
4. Two offsets of the midpoint from (112,112), namely (−3,−3) and (+3,+3).

Every primary clip moves down at constant speed. Reversal supplies the paired upward version. An observation is a base clip with all its transformations. There are repeated paths, one frozen network and no sampling frame for natural events. Report finite descriptive counts and magnitudes. Do not treat the transformed clips as independent trials.

## Four observations for each clip

Keep the original I. Swap the frames inside every two-frame block S. Reverse the order of the eight blocks without swapping their contents B. Do both R, which reverses all 16 frames. Each operation preserves the entire multiset of frames. S and B introduce jumps. They need no semantic labels.

The primary response is the centered logit vector, subtracting its own class mean at each of the four conditions. In this fixed order, project onto the three nonconstant sign patterns (+−+−), (++−−) and (+−−+) by averaging the signed vectors. The primary statistic is each pattern’s squared norm summed over the 24 clips, divided by the summed energy of all three patterns over those clips. Give each clip the same initial weight. A clip with larger changes contributes more to this energy ratio. Report the median of within-clip shares separately.

**Forecast.** In the primary panel I expect the block-order term to contribute the largest fraction, and the interaction to contribute over 5%. The interaction cannot be recovered from I and R alone. A share at or below 5% would reject the size forecast while leaving that fact about identification intact.

Use the class contrast `logit[43] − logit[45]` for moving down versus moving up as a secondary probe. Count the cases where I outranks R on this contrast and the cases where both have the intended strict signs. Predict at least 18 of 24 paired orderings. Ties are failures. This is a question about two head coordinates on synthetic shapes. It is not a classification benchmark. Inspect per-layer token means as a further description.

## Controls

Keep five named constructions separate from all primary statistics. Render the first shape and color with a stationary path, a repeated two-frame pulse, pairs of held frames, an exact palindrome and the same palindrome with a one-pixel change to the final center. The palindrome has I=R and S=B. It can reveal a pure interaction. The almost-palindrome should have four distinct movies and a larger centered-logit distance from I to S than I to R. Disclose either outcome.

For primary indices 1, 8, 15 and 22 add a horizontal translation with the same step. This changes the movement axis, so vertical label preference has no correct direction on these four clips. On the four original vertical clips, apply B or R and also permute the absolute position vectors with the two-frame blocks. The outputs should recover I or S respectively, to within 0.001 in every logit. Do not change any learned weight. Report the actual residuals.

The transformations retain the frame multiset but change frame-to-frame distances and smoothness. The factorial analysis measures sensitivity to these interventions. Inferring a representation of physical velocity or an effect of pretraining alone would require more controls.
