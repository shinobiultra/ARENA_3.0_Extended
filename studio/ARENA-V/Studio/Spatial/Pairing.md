# Two readers score 75%. Which one gets a whole scene right?

**A 20-minute paper exercise.** In [the spatial study](Design.md) a layout and one noise draw give four decisions. Each of the two pictures has a red circle and a blue circle, with the colors exchanged between pictures. Each picture is scored with two captions mentioning the left side first and two mentioning the right side first. An independent choice here means choosing without using the answer on the other picture. The outcomes can be statistically dependent. A win requires a strictly higher score for the correct caption. The examples below are invented. The study's original sign tests stay fixed.

## 1 · What is a pair worth? · 7 minutes

For one description order ($d=+1$ for left first, $d=-1$ for right first), put the pictures in rows and the captions in columns. Order **both** by the scene they depict, red on the left first. With this choice the right answer always lies on the diagonal. When assembling the right-first table from the study array, reverse its two first-color columns. With $m=+1$ for red mentioned first and $m=-1$ for blue mentioned first, the implied scene sign is $t=md$.

Consider two possible score tables. Larger is better.

$$
U=\begin{pmatrix}-6&-10\\-10&-6\end{pmatrix},
\qquad V=\begin{pmatrix}-3&-13\\-7&-9\end{pmatrix}.
$$

Try two tasks. First choose a caption independently for each picture. Then require that each caption be used exactly once and maximize the sum. Which scores would you report for each task? Can you change the first answer by adding a constant to each column while leaving the second task unchanged?

<details><summary>Derive the missing variable</summary>

The correct-minus-foil row margins are $(4,4)$ for U and $(10,-2)$ for V. Both rows of V choose the first caption. Yet the diagonal sum exceeds the other sum by 8 in **both** tables. Requiring a one-to-one assignment makes both matchings correct.

For $T=\left(\begin{smallmatrix}p&q\\r&s\end{smallmatrix}\right)$ put

$$
D_d=\frac{p+s-q-r}{2},\qquad A_d=\frac{p+r-q-s}{2}.
$$

$D_d$ is the mean correct-minus-foil margin in the protocol. $A_d$ is the first caption's average advantage across the two pictures. The margins are $D_d+A_d$ and $D_d-A_d$. The matching task succeeds iff $D_d>0$. Both independent choices succeed iff $D_d>|A_d|$. Going from U to V adds 3 to column one and subtracts 3 from column two. This leaves $D_d$ fixed and moves $A_d$ from 0 to 6.

As $D_+=B+H$ and $D_-=B-H$, both matchings succeed iff $B>|H|$. All four independent answers require both $B+H>|A_+|$ and $B-H>|A_-|$. Even with $H=0$, a positive B can coexist with failure of every two-picture test. This is a statement about score geometry. It cannot locate a language prior inside a model.

</details>

## 2 · Keep every marginal table · 8 minutes

Imagine 16 seeds. For each description order, eight seeds give U and eight give V. Across the two orders there are 48 wins in 64 individual decisions. Exactly eight seeds pass both pictures in each order. On every seed $B=4$ and $H=0$.

How many seeds could pass **all four** decisions? Give two constructions that attain the extremes while keeping every score distribution within each description order unchanged. Then give the sharp range with $n$ seeds, $l$ left-first pair wins and $r$ right-first pair wins.

<details><summary>Find the degree of freedom left by the two reports</summary>

Let $k$ count seeds with U on both orders.

| Left first / right first | U | V |
|---|---:|---:|
| U | $k$ | $l-k$ |
| V | $r-k$ | $n-l-r+k$ |

Nonnegative entries require $\max(0,l+r-n)\le k\le\min(l,r)$. Every integer in this interval is possible. Take exactly the stated number of copies of each combination. The all-four count here can be **any value from 0 to 8**. In the first extreme each seed has exactly one difficult order. In the second, the same eight seeds get every choice right.

Run `python test_pairing.py` from this directory. The [checks](test_pairing.py) recover B and H independently in the original coordinates and build all nine possibilities. Try $n=16,l=13,r=12$. The minimum is 9 and the maximum is 12. If you have the actual paired records, compute the overlap directly.

</details>

**Which null would you test?** A colleague offers a Fisher exact test of this two-by-two table as a comparison of left-first and right-first success rates. State its null. What alternative would actually compare the rates?

<details><summary>Two different uses of the same four counts</summary>

Under independent, identically distributed paired seeds and a null of **independence between the two success indicators**, conditioning on the two margins gives the hypergeometric probability $\binom{8}{k}\binom{8}{8-k}/\binom{16}{8}$. Each extreme has probability $1/12870$. An unusually small or large overlap suggests association. Shared geometry or noise can easily create it.

To test **equal marginal success probabilities** in independent, identically distributed pairs, condition on the number of discordant seeds. Under this null each discordant seed is equally likely to favor either order. The exact McNemar test uses a fair binomial count of left-only wins. At $k=0$ the discordant count splits 8 to 8. At $k=8$ no discordant seeds inform the comparison. Neither gives evidence of an advantage. The two nulls answer different questions. These invented tables are arithmetic examples and provide no experimental evidence.

</details>

## 3 · Average scores or count wins? · 5 minutes

Take the $k=8$ construction. Explain the same distribution of **score pairs alone** in two worlds. In world L, half of layouts always yield (U,U) and half always yield (V,V). In world N, for each fixed layout a fresh noise draw is equally likely to yield either pair. Calculate all-four success for one draw and after replacing every score by its conditional mean over noise at fixed layout.

<details><summary>Decide which experiment to fund</summary>

One draw succeeds with probability .5 in either world. Averaging the scores before choosing leaves world L at .5. In world N the mean matrix is $(U+V)/2$ on every layout. It has margins 7 and 1, so success rises to 1. This is the difference between the probability of four positive margins and the probability that all four **mean** margins are positive.

The one-draw summaries do not distinguish these worlds. To study noise sensitivity, sample new layouts and repeat independent noise draws within each. Keep one draw shared across all conditions of a comparison. Report both the average of the win indicators and the choices from the average scores. Keep the repeated draws together by layout for inference about new layouts. A finite sample mean can still give the wrong sign near zero. Show stability as repeats increase before making a claim about a noise average.

</details>
