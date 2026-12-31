# Would getting every ballot settle the question?

**Two optional proofs · 20 minutes.** Both use invented distributions of votes. They concern what a specified panel of reviewers might endorse. Neither construction estimates a generator's behavior or a person's experience.

## 1 · An unlimited number of items

Imagine an archive of independent items. Each comes with five or six separate binary assessments of a request and five or six of an output. For an item, let $p$ and $q$ denote the probabilities of a positive assessment under fixed request and output rubrics. Suppose ballots are independent conditional on these probabilities. The number of reviewers is fixed by design independently of the item. Imagine you know the frequencies of *all possible ballots* exactly.

**Prediction.** Can you infer the fraction of items on which $q>p$? Can you infer the average of $q-p$? Predict whether these answers must agree before reading on.

<details><summary>Try two populations on a grid</summary>

Give every request $p=1/2$. Draw the output probability $q=j/7$ according to one of these two rows. Entries are masses in sixty-fourths.

| Population | 0 | 1/7 | 2/7 | 3/7 | 4/7 | 5/7 | 6/7 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Even | 1 | 0 | 21 | 0 | 35 | 0 | 7 | 0 |
| Odd | 0 | 7 | 0 | 35 | 0 | 21 | 0 | 1 |

The rows use alternate entries of the seventh row of Pascal's triangle, counting the top as row zero. Both have mean $q=1/2$. In Even, $42/64$ of items have $q>p$. In Odd, only $22/64$ do. Giving two groups these populations and then swapping the assignments reverses the gap from $+5/16$ to $-5/16$.

Can an analyst distinguish the populations using only the ballots? First try a panel of six unanimous positive votes. Write the likelihood of an ordered ballot with $y$ positives out of $m$ votes as a polynomial in $q$.

</details>

<details><summary>Why even a complete record of six votes misses the gap</summary>

For fixed $m$ and $y$, that polynomial is $f(q)=q^y(1-q)^{m-y}$. Its degree is at most six. The difference in the two probabilities of the ballot equals

$$\frac{1}{64}\sum_{j=0}^7(-1)^j\binom{7}{j}f(j/7)=0.$$

To see why, subtract neighboring values of a polynomial on a regular grid. Its leading powers cancel, reducing the degree by at least one. Seven rounds of subtraction give zero. Expanding those successive differences gives the sum above up to sign.

The request votes have the same independent fair-coin law in each population. Every observed joint ballot therefore has the same probability. Any function of it, including a strict comparison of vote fractions, also has the same law. In contrast, the mean of $q-p$ is recoverable under the assumptions. The observed mean difference of vote fractions has that expectation. The latent *fraction of increases* uses a discontinuous threshold that ballot probabilities cannot in general reconstruct.

**A falsifier.** With seven output votes, seven endorsements have probabilities differing by $-45/470596$ between Even and Odd. This tiny difference can distinguish these two constructions in principle. A seventh vote need not resolve the general problem. With any fixed cap, try the next row of Pascal's triangle instead. A high-precision survey of a random validation subset or a defensible model for the latent probabilities supplies different information from simply adding more items with the original cap.

</details>

## 2 · Two equally accurate panels?

Now fix $p=q=1/2$ for every item and take five votes on each side. Within each panel, all 32 ordered binary ballots are equally likely. Let $X$ and $Y$ count request and output positives. Allow arbitrary dependence **between** the panels. The observed strict-increase rate is $U=P(Y>X)$.

**Prediction.** Does equality of the count distributions imply an equal chance of increasing and decreasing? Could $U$ ever exceed one half?

<details><summary>Find the largest possible strict-increase rate</summary>

Whenever $Y>X$, either $X<2$ or $Y>2$. Hence

$$U\le P(X<2)+P(Y>2)=\frac{6+16}{32}=\frac{11}{16}.$$

Sort the 32 ballots by their counts. Draw a uniform request index $J$ from 0 to 31. Assign the output index $(J+10)\bmod 32$. Both indices remain uniform. The six blocks of equal counts have sizes 1, 5, 10, 10, 5, 1. Moving ten places forward without wrapping must raise the count. The first 22 indices therefore give increases. The other ten wrap and give decreases. This attains the upper bound. Copying the index gives zero, the lower bound. Randomizing between these constructions fills the interval.

This example deliberately breaks symmetry between the two panels. A joint distribution unchanged by exchanging request and output forces increases and decreases to be equally likely. Equal marginals alone do not. Pairing reviewers, randomizing assignment and preserving the review design determine which dependence assumptions are credible.

</details>

Run `python test_identification.py` from this folder to check both proofs with exact fractions.

**Return in one week.** A detector reproduces every panel label. Give the strongest defensible claim about that detector. State which extra observations you would seek to decide whether a generator increases unwanted content on a fixed population of adult requests.
