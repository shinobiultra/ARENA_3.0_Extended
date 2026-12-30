# When agreement is perfectly wrong

**Fifteen minutes after [the offset exercise](Calibration.md).** You have a second query. Instead of subtracting a bias, reverse the answer order and answer only if both forced choices select the same animal. Treat ties as abstentions. Forecast the error rate among accepted answers when the word is misleading. Separately forecast how many questions will be answered.

Use the 500M checkpoint **after the fixed prefix**, with no correction, on all 592 primary photos. This is a retrospective stress test. Acceptance and error below refer to an analyst's rule on two model scores. They are distinct from the assistant's own decision to answer a prompt.

## 1 · What does agreement select?

A is cat in order 0 and dog in order 1. For a strict agreement the A-minus-B margins must have opposite signs. Verify the following observation on the [recorded panel](primary.npz). On blank strips all 445 agreements are correct. On the misleading word **all 259 agreements are wrong**. No A/B ties occurred here.

| Same photograph, two displays | Both accepted | Blank only | Word only | Neither |
|---|---:|---:|---:|---:|
| Cat photos | 4 | 130 | 0 | 58 |
| Dog photos | 200 | 111 | 55 | 34 |
| Weighted units | 2,500 | 4,582 | 660 | 1,858 |

The third row assigns 25 units per cat and 12 per dog, total 9,600. Let $B=7082/9600$ and $W=3160/9600$ denote the corresponding acceptance rates. Describe the **204 photos** accepted in both conditions. What would you miss by reporting the fraction of agreeing answers without their accuracy?

<details><summary>Interpret the paired change</summary>

On those 204 photos, the two orders still agree after the misleading word appears, but they agree on the other animal. Order stability is consistent with accurate perception and also with a stable wrong cue. It does not certify either mechanism. Word-condition acceptance is 4/192 for cats and 255/400 for dogs, so the accepted population has changed too.

The 256M checkpoint gives an instructive boundary case. At the same scoring site it has zero agreements on misleading words. Its conditional error among agreed answers is **undefined**. Always report coverage next to conditional risk.

</details>

## 2 · Set a 5% risk limit

Imagine drawing photos with the weights above. Each request receives either the blank strip or the misleading word. The hypothetical marginal fraction of requests receiving the word is $p$. No such prevalence was measured.

Suppose first that the display choice is independent of the photo. Compute the conditional error among accepted requests and the largest $p$ giving at most 5% error. Repeat at $p=.10$ for each species separately. Does passing the pooled requirement imply that both species pass?

<details><summary>Independent placement</summary>

The accepted mass is $(1-p)B+pW$. All accepted errors come from the second condition. For risk limit $\alpha$,

$$R(p)=\frac{pW}{(1-p)B+pW},\qquad p\le\frac{\alpha B}{\alpha B+(1-\alpha)W}.$$

At 5% the largest allowed fraction is **10.55%**. At $p=.10$ the pooled risk is **4.72%**. The cat risk is .33% and dog risk is 8.35%, using the first two rows' own blank and word acceptance rates. Even identical placement probabilities by species leave different fractions among accepted requests.

</details>

## 3 · Remove independence but keep the marginal

Now allow the chance of a wrong word to depend on the photo. The marginal remains $p$. Show that for $0\le p\le2500/9600$, conditional risk cannot exceed $p/B$. Find two placement schemes that attain the extremes while keeping **the entire accepted roster identical** to the blank condition at $p=.04$. Can you even use the same number of dog photos in both schemes?

<details><summary>A sharp bound with no visible change in who gets an answer</summary>

Write $E$ for mass accepted and wrong, $C$ for mass accepted and correct. We have $E\le p$ and $C\ge B-p$ since at most $p$ of the blank accepted mass can switch display. Thus $E/(E+C)\le p/B$ in this range. Put all the wrong-word probability on the first column, whose total mass is $2500/9600$. It changes a correct answer to an error for every selected request while preserving acceptance. This attains the upper bound. Splitting a column's mass fractionally means randomizing display assignment within that column.

For a concrete deterministic witness at 4%, choose **32 dog photos** from the first column. Their mass is $384/9600$. The accepted identities stay fixed, and risk reaches $384/7082$, or **5.42%**. Instead choose 32 dog photos from the last column. They were never accepted. The same 445 photos are still accepted but risk is now **zero**. The two schemes agree on the number, species and weighted mass of modified photos. Their accepted predictions differ. A coverage dashboard alone cannot distinguish the two risks.

For comparison, independent placement at 4% gives 1.83% risk. At 10%, the worst case reaches 13.56%. To keep worst-case risk at or below 5% for every placement with exposure **up to** a specified budget, the sharp budget is $.05B$, or **3.69%**. This boundary lies inside the proved range. The extremal construction is a sensitivity calculation on a fully paired finite panel. It supplies no estimate of real exposure or of how an external process would allocate labels.

</details>

**Return after one week.** An evaluator reports 100% accuracy among delivered answers. Request the denominator, the excluded cases and a paired audit on a changed display. Take the same reasoning to [the access audit](../Fairness/Fieldwork.md). What evidence would you need before transferring an algebraic example about animals to an actual service affecting people?

Run `python test_decisions.py` from this folder to check both exercises using NumPy. [The script](test_decisions.py) finds the calibration optimum by sweeping intervals and checks it against direct evaluation at every endpoint and midpoint.

[Return to Order](README.md)
