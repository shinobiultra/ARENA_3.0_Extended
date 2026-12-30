# A question that can hide an interaction

**Exploratory extension, written during recording, before inspecting any model scores.** Hold the primary design fixed. Can we remove a *fitted question main effect* from an observer so the visibility contrast survives on both displays? This is a question about a diagnostic probe. All model outputs stay fixed.

Write $x=-1,+1$ for color on left or right, and $y=-1,+1$ for a question about left or right. Use a scalar score that should be higher for a hidden panel. In a single scene use four equal weights. The exact expansion is

$$s(x,y)=m+a x+b y-c xy.$$

What comparisons do these three rules make?

1. The two hidden scores have a higher mean than the two visible scores.
2. On each display separately, the question about the hidden panel has a higher score than the one about the visible panel.
3. There exists one threshold for the scene above which all and only the hidden cases lie. Require a strict gap.

<details><summary>Derive all three before revealing</summary>

The averages are $m+c$ and $m-c$, so rule 1 requires $c>0$. At fixed $x$, the hidden question has $y=-x$. Subtract the score at $y=x$. The differences are $2(c+b)$ on the left display and $2(c-b)$ on the right. Rule 2 requires $c>|b|$.

The smallest hidden score is $m+c-|a-b|$. The largest visible score is $m-c+|a+b|$. A gap requires $2c>|a+b|+|a-b|=2\max(|a|,|b|)$. This is stricter than rule 2 when the display effect is larger. It still gives a threshold using access to all four labels within one scene. A threshold shared across scenes must also survive variation in $m$.

For example, set $(m,a,b,c)=(0,4,0.5,1)$. Both display comparisons succeed, yet no threshold separates these four rows. With $b=2$ only the mean comparison succeeds. Neither example requires any change to the interaction.

</details>

## A cheap change to the reader

Apply the expansion coordinate by coordinate to a vector $h$ at the final prefixed site. Average only on the 32 fitting scenes of book 0. Call the question component $B$ and the interaction component $C$. The primary unit vector points along $C$. Project $C$ onto the orthogonal complement of $B$ and divide by its remaining norm. Skip the projection if $B$ vanishes. A vanishing remainder means the constrained probe is undefined.

**Prediction.** On the 256M checkpoint in book 1, the constrained probe passes rule 2 on strictly more of the 96 held scenes than the original. I give this a probability of 0.6. I am less confident for rule 3. This comparison was added after the recording began and is separate from the [primary prediction](Design.md). Report it for each checkpoint even if the primary prediction fails. No tuning on evaluation.

**Why it might fail.** In fit, the *average signed* question main effect of the revised score is zero. Its absolute value may be large in every scene. The question effect can move when the answer key changes. The projection can remove useful signal. To test these alternatives, report the fit and evaluation means and absolute means of $b$, and the retained norm fraction. For the one-threshold question, try a single threshold fitted to the grand mean of book 0 scores. State which data each conclusion requires.
