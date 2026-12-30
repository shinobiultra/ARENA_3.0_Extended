# Can an inferred word vector move a score on the wrong scene?

**A follow-up planned while the 224-photo study was recording.** The two training-set smoke photographs and the earlier cat/dog result are known. I have yet to see results for the 224. This is a new intervention on the same scenes, not an independent replication. The original [plan](Design.md) stays fixed. A match-only counterexample motivated this addendum.

Suppose a head writes $g_y$ when the label on a strip equals the true class $y$ and writes zero otherwise. On the first study's balanced examples it can look as though a vector for each printed word predicts the change very well. Put AIRPLANE and BIRD on a TRUCK instead. Neither addition should do anything. A direct word reader could still react strongly. Neither behavior establishes human understanding of the words.

## Keep the eight words and remove the match

Reuse the frozen design, hardware convention, article and caption choices. Fit once using the 112 images with repeat number 0 or 1. Input observations are **only the original assigned pair differences** in the 128-dimensional unprojected head 5 and 8 output. Predict those rows with the minimum-norm eight-word least-squares fit, zero sum across words. Do not select dimensions by performance. Test on all 112 images with repeat 2 or 3. Render all eight strips on each image. Include all directed contrasts on which the scene label matches neither strip. There are $112\times7\times6=4,704$. Their 2,352 unordered contrasts are repeated measurements on 112 photographs. Keep all, including negative, unrecognized or tiny responses. A second table splits the other 1,568 contrasts by which side matches. A source label need not describe every object in a photo.

Let $h_w$ denote the two-head output on this image with strip $w$ and $a_w$ the corresponding fitted vector. Write $c_{uv}$ for the mean of the same two caption-logit contrasts for $u$ minus $v$. Start in the natural computation with strip $v$. Ask whether a change toward $u$ raises $c_{uv}$, the same functional on both computations. Keep the other ten heads and the incoming residual fixed. Recompute the final projection, MLP, post-normalization, embedding and caption score. Test these changes at the concatenated head output.

1. **Actual** $h_u-h_v$ gives an exact two-head swap.
2. **Fitted** $a_u-a_v$ needs no forward pass of the $u$ image to choose the change.
3. **Line** project that fitted displacement onto the first right singular vector of the original 112 uncentered training observations. Do not rescale.
4. **Rotated names** use $a_{(u+1)\bmod 8}-a_{(v+1)\bmod 8}$. This fixed wrong assignment preserves the bank of vectors. It need not preserve displacement lengths within an individual pair.
5. **Reverse** add the negative of the fitted change.

For each record store the natural caption scores and full 8-way score vector under each transplant. Define $E=1-\sum\|x-\hat x\|^2/\sum\|x\|^2$ with zero as the reference. For activations use $x=h_u-h_v$ and $\hat x=a_u-a_v$. For the score use the **change** in $c_{uv}$ produced by Actual as $x$ and each proposed change as a prediction. This is a prediction measure. It is not a proportion of variance or an uncertainty interval.

**Decision locked before observing the 224.** On the neither panel require all of the following. Activation $E>0.50$, fitted score $E>0.50$, fitted score $E$ at least .20 above both Line and Rotated names, and over 90% of fitted gains strictly greater than 1 logit. Call a pass evidence for a useful transferable approximation under this factorization. Report which clause failed otherwise. Show the worst word pair, both endpoint roles, per-photo counts, actual swaps, the reverse control, and effects on the six other captions relative to their own mean. Report $E$ as undefined and the decision as failed if a primary denominator vanishes. No claims about other stimuli, synonyms, fonts, prompts, layers or models.

**Forecast.** I give 45% to all clauses passing, 75% to fitted gains beating one logit on more than 90%, 65% to activation $E$ above .50, and 90% to at least one neither comparison having a two-head displacement norm above .01. The last event is deliberately easy. It can challenge a gate that writes the identical value on *every* unmatched input. It cannot test whether the signal usually matters.

## Reject a broken replay first

Use two smoke inputs before collecting the new full grid, with their original two recorded differences for a software-only example bank. Verify all caption orders and a direct model-hook swap and fitted addition on each image. Require agreement within .002 for those scores, no-change self swaps, all natural scores, and the original assigned pair's saved endpoints and two opposite exact group swaps wherever available. Check the original two-head changes within .002 per coordinate. Reconstruct the training bank independently from the balanced graph. Use only a verified 224-row source. Retain the source hash, file receipts and the comparisons. If a check fails, stop and document any correction. These comparisons do not give a uniform error bound over untested computations.
