# Four questions about changing a model’s answer

GPT-2 sees the whole sentence *My neighbor keeps her red bicycle in the kitchen …* at once. At *red* it has to predict the next word. A mask normally stops it looking ahead. If you lift that mask and the prediction improves, how would you test whether *bicycle* helped? Block the view, or let the model look and replace what it reads with zero?

Choose one question below in place of a comparison in the matching week. Keep your usual write-up. Each calculation uses a toy model so you can make a prediction on paper, see exactly what the intervention measures, then decide what to check on a trained model.

| If you’re working on… | Try | Start with this part of Studio if you get stuck |
|---|---|---|
| A token’s contribution | [W03 · Remove a source](#w03) | [Zero 05 §1](../ARENA-V/Studio/Zero/05-Attention.ipynb) · Which axis does the mask change? |
| Two heads sharing credit | [W22 · Restore two heads](#w22) | [Math 02, optional derivation](../ARENA-V/Studio/Math/02-Curvature.ipynb) · Integrate a gradient along a path. |
| A selective intervention | [W23 · Protect a second answer](#w23) | [Math 01 §2](../ARENA-V/Studio/Math/01-Bases.ipynb) · Build a reader that ignores another direction. |
| A reader that sees a hidden state | [W29 · Shuffle a donor](#w29) | [Math 03 §§2–4](../ARENA-V/Studio/Math/03-Information.ipynb) · Condition first, then measure the extra information. |

**If the maths is familiar**, start with [Zero 00](../ARENA-V/Studio/Zero/00-Triage.ipynb). Pair each scene with its own question, trace the gradient of one score and keep a copy of an activation that survives a later write. Those are three places where a correct derivation can meet the wrong tensor. [Zero’s guide](../ARENA-V/Studio/Zero/README.md) points to individual repairs. If you want a harder start on paper, try the [six oral problems](../ARENA-V/Studio/Math/Oral.md). For a scheduled maths review, [find your ARENA derivation and Studio example by M number](topics.md).

**To check one calculation offline**, open a terminal beside [check.py](check.py) and run `python3 check.py W03`. Substitute `W22`, `W23` or `W29` as you go. Python 3.10 or later is enough. The optional university notes come from the matching ARENA guides. The four variations here use new comparisons.

<a id="w03"></a>

## W03 · What does it mean to remove a source?

Take the last attention row in [W03’s four-token problem](../../research_track/guides/math_cases.md#w03). Its weights $p$ are positive and sum to one. The four values, in order, are $(1,1),(2,1),(1,2),(2,2)$. The head takes their weighted average $(x,y)$ and maps it to two scores, or **logits**, $(x+2y,-x+y)$. You saved $(31/8,-1/8)$. Call the first logit minus the second the **margin**.

**Make a prediction first.** Do these two edits move the margin in the same direction for every compatible row, or could they disagree? First set the value at source 0 to $(0,0)$ and keep the weights. Then start again, mask source 0 and renormalize the remaining weights. Try $p_0=1/2$ before bounding both changes.

<details>
<summary>Hint</summary>

How does source 0’s own margin compare with zero? How does it compare with the weighted average?

</details>

<details>
<summary>Answer · Check the two baselines</summary>

Source 0 writes $(3,0)$ before weighting. Its margin is 3 and the observed margin is 4. At half weight, zeroing it leaves $4-3/2=5/2$. Masking it leaves that same numerator with half the mass, giving 5. The changes are **−3/2 and +1**.

With $t=p_0$, the changes are $-3t$ and $(4-3t)/(1-t)-4=t/(1-t)$. To find their ranges, invert the output map. The average value was $(11/8,10/8)$, so $p_1+p_3=3/8$ and $p_2+p_3=2/8$. Thus

$$
p=(t,3/4-t,5/8-t,t-3/8),\qquad 3/8<t<5/8.
$$

Every such row is possible because softmax sends the scores $\log p_i$ back to $p_i$. The changes lie in $(-15/8,-9/8)$ and $(3/5,5/3)$ respectively. If every value were identical, masking would leave the average unchanged.

In [W03’s GPT-2 exercise](../../research_track/blocks/B01/What-a-Demo-Shows_exercises.ipynb), `rules` controls which words can compete for attention. A mask also changes how much the remaining words count. To measure a source’s contribution to the original average, keep the weights fixed and zero only its value. The toy calculation stops at a linear output. Check the final loss separately in GPT-2.

To derive bounds from weighted inequalities, see [MIT 18.433, handout 8 §2, pp. 3–4](https://math.mit.edu/~goemans/18433S07/polyhedral.pdf#page=3).

</details>

<a id="w22"></a>

## W22 · Can you tell which head got more credit?

In [W22’s path exercise](../../research_track/guides/math_cases.md#w22), sliders $x,y$ move two heads from their replacement messages (0) to their original messages (1). Change the interaction in the correct-name margin to

$$
F_k(x,y)=4x+5y+kx(1-x)y(1-y)(x-y).
$$

Imagine recording all four on/off margins, then restoring both heads together and recording the margin at every $(t,t)$. To credit each head separately, integrate its partial derivative along that line from 0 to 1.

**Make a prediction first.** For $k=0$ and $k=30$, will those margin recordings tell you which head gets more credit? If you can measure one extra margin, where would you put the sliders?

<details>
<summary>Hint</summary>

What can you learn from moving both sliders together? What happens if you differentiate with respect to just one before setting them equal?

</details>

<details>
<summary>Answer · Check the two partial derivatives</summary>

At the corners the interaction vanishes. Along the diagonal the whole record is $9t$ in both models. But moving just X changes the factor $x-y$ at rate $+1$. Moving Y changes it at rate $-1$. The other product terms in the derivative contain $x-y$ and vanish there.

$$
F_x(t,t)=4+kt^2(1-t)^2,\qquad F_y(t,t)=5-kt^2(1-t)^2.
$$

Integrating the common factor gives $1/3-1/2+1/5=1/30$. The credits go from **(4, 5) to (5, 4)**. Their sum stays 9. On the diagonal the chain rule gives the slope $F_x+F_y$, which leaves the split undetermined. Even the gradients at the four corners agree.

Try $(1/2,1/4)$. The additive model gives $13/4$ and the other gives $45/128$ more. One observation separates these two proposals. Many other functions could match all those measurements.

In [W22’s pruning exercise](../../research_track/blocks/B05/Causal-Mechanisms_exercises.ipynb), `greedy_prune` tests whole-head replacements. Use the retained margin to describe what the remaining heads can do. For a claim about credit during restoration, name the path and measure each head’s slope independently.

For why the sum integrates to the endpoint difference, see [MIT 18.952, §2.1, exercise 9](https://math.mit.edu/classes/18.952/2014SP/docs/chapter2.pdf#page=8).

</details>

<a id="w23"></a>

## W23 · Can a small edit protect the other answer?

You want to raise the margin for *Emma* over *Sam* by one logit and leave the singular-versus-plural margin unchanged. In a variant of [W23’s constrained edits](../../research_track/guides/math_studio.md#edits), a displacement $(a,b,c)$ changes the two margins by $a$ and $a+b/10$. You can spend at most $\sqrt{5}$ in Euclidean length.

**Make a prediction first.** The two readout rows are linearly independent. Is the edit possible within budget? If you insist on the full name change, what is the smallest absolute change in the other margin?

<details>
<summary>Hint</summary>

Fix the first coordinate. What radius is left for the other two? How much does spending any of it on the third coordinate help?

</details>

<details>
<summary>Answer · Find a direction dual to the two readouts</summary>

The requested responses force $a=1$ and $b=-10$. Taking $c=0$ gives the shortest exact edit, of length $\sqrt{101}$. With the budget, $b^2+c^2\leq 4$. Hence $1+b/10\geq 4/5$, attained at $(1,-2,0)$. **At least 0.8 logits** of change remain in the protected margin. If the second row read just $b$, the unit edit $(1,0,0)$ would suffice.

The readouts point in nearly the same direction. If you replace $1/10$ by $\epsilon>0$, the minimum length becomes $\sqrt{1+1/\epsilon^2}$. As $\epsilon$ tends to zero the rank stays two while the cost diverges. If these were local gradients of a nonlinear model, the linear prediction could also fail at that distance.

In [W23’s MLP 8 exercise](../../research_track/blocks/B05/Causal-Mechanisms_exercises.ipynb), a donor is a second prompt supplying activations to swap in. Project the donor displacement onto the unit vector `mixed` returned by `mixed_direction`. Projection can only shorten it or leave its length unchanged. If this edit moves the name score further than the full swap, length alone cannot explain why. Check the second margin and the silent direction separately before inferring which route the model normally takes.

For solving the minimum-length problem by eliminating constraints, see [Stanford EE364A, Equality-Constrained Minimization](https://see.stanford.edu/materials/lsocoee364a/11EqualityMin.pdf).

</details>

<a id="w29"></a>

## W29 · What did the donor add to the question?

Ask “Is the left tile red?” or “Is the right tile red?” As in [W29’s toy reader, `swap_oracle_donor`](../../research_track/blocks/B06/practice.py), the red-minus-blue margin is $0.3+2D$ on the left and $-0.2+2D$ on the right. A donor activation supplies the sign $D$ for that tile, either $+1$ for red or $-1$ for blue. With the donor disconnected, use $D=0$.

Here’s a new population of 32 equally likely cases. Each column gives the true colour followed by the donor’s answer.

| Question | Red, red | Red, blue | Blue, red | Blue, blue |
|---|---:|---:|---:|---:|
| Left | 9 | 3 | 3 | 1 |
| Right | 1 | 3 | 3 | 9 |

**Make a prediction first.** If randomly replacing the sign lowers accuracy, does that prove the donor adds information about the colour once you know the question? Compare the original pairs, replacement from all 32 rows, replacement within the same question and the donor disconnected. Keep each question and target fixed. Draw the replacement sign uniformly over eligible cases, including the original case.

<details>
<summary>Hint</summary>

On the left, what fraction of targets are red when the donor says red? When it says blue? Compare each with the whole left row.

</details>

<details>
<summary>Answer · Check the conditional probabilities</summary>

With a donor the reader always follows its sign. On the left this gets $9+1$ cases right out of 16. The same holds on the right. Pool the signs and they’re evenly split, so an independent replacement from the whole table gets half right in expectation.

Within left questions the red rate is $9/12=3/4$ when the sign is positive and $3/4$ when it’s negative. On the right both rates are $1/4$. The conditional mutual information $I(\text{truth};D\mid\text{question})$ is **zero bits**. Drawing a fresh sign within either question gives agreement $(3/4)^2+(1/4)^2=5/8$. With no donor the priors choose red on the left and blue on the right.

| Original | All rows | Same question | No donor |
|---:|---:|---:|---:|
| 5/8 | 1/2 | 5/8 | 3/4 |

The global swap breaks an association between question and sign. The reader uses the donor, even though the donor adds no predictive information beyond the question.

In [W29’s sentence exercise](../../research_track/blocks/B06/Reading-Hidden-States_exercises.ipynb), keep “where?” and the sentence frame fixed when you change the place. Compare changing only the object. Count correct answers alongside changed answers. [W29’s prompt exercise](../../research_track/guides/course_cases.md#w29) gives two further populations to test.

For conditional information, see [MIT 6.441, Information Theory, chapters 2 and 3](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/).

</details>
