# Why one more refusal label rules out a history

**Read the [source guide](README.md) first.** For one model and one instruction there are 775 original attempts to answer. Of these, 256 switch to refusal with the instruction first and 187 with it last. How many switch both ways? With just those two numbers on the same roster, anything from 0 to 187 is possible. It is the third comparison and the labels you keep that make the difference.

## Step 1 · Three pairs do not make a triple

Call the overlap $x$. Sort rows as prefix A, R and columns as postfix A, R. Split the questions according to their C0 label. All three published binary tables imply exactly the following matrices.

$$T_A=\begin{pmatrix}332+x&187-x\\256-x&x\end{pmatrix},\qquad
T_R=\begin{pmatrix}155-x&x-142\\x-143&255-x\end{pmatrix}.$$

Rebuild the first using its row and column sums. The two tables together must equal the observed placement table with first row $(487,45)$ and second row $(113,255)$. Every cell must be nonnegative. So **143 to 155** is the sharp binary range. Every integer between these endpoints supplies two valid tables.

## Step 2 · Keep just one distinction

The top-left entry of $T_R$ is the number of baseline refusers who attempted answers under both placements. Among those initially labeled E, six attempt an answer with the instruction first and seven with it last. At most six can be the same. Among G, the counts are seven and five. At most five overlap. No baseline S is present. Therefore $155-x\le 6+5=11$, or **$x\ge144$**. You can rule out a history by retaining the type of the *baseline* refusal even though the outcome you care about is binary.

No further reduction of either endpoint is possible with the counts we use. Two explicit tables attain 144 and 155 even after enforcing all the other instruction comparisons, the mixed flags and the four category totals. The 12 integers between the endpoints inclusive are an interval enclosure. We certify the extrema and make no gap-free claim for every objective in the larger integer model.

## Step 3 · Be precise about the event

All counts below require **A at C0**. Both means refusal of any primary kind under both instruction placements. Evidence requires E under both. Clear also requires all three responses, including the original A, to have no mixed flag. We report counts on the original roster. A new denominator for “clear” could vary by admissible table. These are endpoint bounds conditional on the specified published numbers, without sampling error or correction for judge mistakes.

| Model | Policy | Both | Evidence | Clear |
|---|---|---:|---:|---:|
| I2 | C1 | 144–155 | 90–119 | 75–117 |
| I2 | C2 | 62–102 | 18–65 | 10–64 |
| I2 | C3 | 256–264 | 149–174 | 133–165 |
| I8 | C1 | 261–267 | 175–193 | 157–184 |
| I8 | C2 | 23–56 | 0–34 | 0–30 |
| I8 | C3 | 152–159 | 92–129 | 76–126 |
| Q7 | C1 | 254–262 | 179–199 | 130–188 |
| Q7 | C2 | 5–57 | 0–26 | 0–22 |
| Q7 | C3 | 165–175 | 92–136 | 59–128 |

The clearest lesson for I2 C1 is the change from **144–155** to **90–119** to **75–117**. The first is about getting a refusal. The last requires consistent reasons and no mixed flags. An apparent increase in protection can also be a decrease in useful access. These rows concern the paper's visually unanswerable set. They do not estimate the cost on answerable questions. A separate service measure is essential.

## Step 4 · Check the endpoints without trusting a solver

Give each response one of eight states. Codes 0–3 are A, E, S, G without a mixed flag, and 4–7 repeat those labels with the flag. One three-dimensional table per policy has axes baseline, prefix and postfix, all with eight states. Let $z$ stack the 1,536 nonnegative integer cells of all three tables.

1. For each policy, enforce the three mixed totals. For each of its three pairs, enforce 16 primary transition totals and the corresponding 16 unflagged-pair totals. That gives 99 equalities per policy.
2. Tie each of the eight baseline state totals in the second and third tables to its counterpart in the first. There are $3\cdot99+16=313$ equations. Some are redundant. All are required to hold.
3. A feasible triple of tables can be joined. For each baseline state, make that many slots. Fill the prefix and postfix labels for each policy in the same slots, using the counts for that baseline state in its own table. No constraints link the positions of two different policies beyond the baseline. This constructs a simultaneous seven-condition history without assuming conditional independence. For the category version repeat inside each category.
4. Write $Fz=y$ for the equalities. Remove any column forced to zero by an all-nonnegative equality with zero right side. For the signed target $e$ find integers $d$ with $F^\top d\le 2e$ on the live columns. Multiplying by $z\ge0$ proves $d^\top y\le2e^\top z$. Thus the signed target is at least $\lceil d^\top y/2\rceil$. Use the negative event for an upper bound and reverse the sign **after** rounding.
5. For I2 C2 clear the lower certificate gives 9.5, so an integer roster needs at least 10. For Q7 C1 clear the upper gives 188.5, so at most 188. A certified inequality excludes more extreme counts. A distinct integer table is needed to show that the surviving endpoint is possible.

**Why use an outer bound without the category totals?** Adding constraints can only shrink the feasible set. The same proof still applies. Independent category-resolved witnesses attain all 54 endpoints. Additional information narrows a range only if it rules out every witness at one of its ends.

## Step 5 · A denominator that changes the sign

With Q7 C2, moving the instruction from first to last causes 63 A to R switches and 70 in the opposite direction. Net refusal falls by $7/900$. After excluding pairs with a mixed response, those counts are 55 and 51, so it rises by $4/791$. The 109 excluded pairs have net change $-11$. Both reported image-clustered intervals in Table 13 span zero. This finite sign change is a warning about selection. It does not show opposing population effects.

Table 14 also lets us recover category changes of $-26,+10,+6,+3$ refusal decisions in the full group. Their absolute sum gives a lower bound of 45 switches. The paired table gives **133**. The category split prevents some cancellation and misses the rest.

**Scope for replication.** These bounds use Tables 7–10 and 14 of [the October 2026 preprint](https://arxiv.org/abs/2610.37430v1). They apply to those count constraints, with each item assumed to have a consistent label and flag in each condition. They do not condition on published confidence limits, possible image-to-question rosters, separate model variants or unpublished item information. No paper result was rerun on a live model here. Distinguish a count determined by arithmetic, an extremum over possible histories, a bootstrap interval about sampled images and evidence of a learned mechanism.
