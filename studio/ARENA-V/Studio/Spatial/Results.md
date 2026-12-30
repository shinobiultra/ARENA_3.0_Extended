# One color signal and two nearly opposed margins

**The planned conjunction failed.** At time 500, the global-color comparison was positive on 45 of 64 seeds. The direction-sensitive comparison was positive on 31. The preregistered local threshold was 40 for each. This study measures compatibility through negative mean squared noise error on simple 256-square drawings. We did not sample, decode or score generated pictures. This distinction matters for extrapolating from an interpretation to generation quality.

![Two artificial input drawings with swapped colors. Left-first and right-first average margins lie close to a negatively sloped diagonal. No seed wins all four choices.](positions.png)

[Prospective design](Design.md) · [Full numerical output](report.txt) · [Plot](figure.py) · [Checks and replay](Replay.md)

### How a near-zero result happens

For each of 64 joint layout and Gaussian noise draws, make four choices. Each of two images has one correct and one color-swapped caption when describing the left side first. Then reverse the direction order, comparing the correct caption with its new foil. Average across images at each order to get $D_+$ and $D_-$. Summarize them with

$$B=(D_++D_-)/2,\qquad H=(D_+-D_-)/2.$$

If the scorer treats the first color as a clue to the left object regardless of the two position words, $D_+$ and $D_-$ will point in opposite directions and $B$ vanishes. The pattern is compatible with several mechanisms. At 500 the two margins had opposite signs on **62/64** seeds. The remaining two split evenly between both positive and both negative. The average absolute $H$ was 180.62 in millionths of squared noise error. The corresponding magnitude for $B$ was 12.19. The signed mean $H$ was −44.91. I had given a positive mean a 70% chance.

| Contrast | Positive | Mean × 10⁶ | Median × 10⁶ | One-sided exact p | Lower 95% sign bound |
|---|---:|---:|---:|---:|---:|
| Global color P at 500 | 45/64 | 385.42 | 270.32 | .000781 | .5955 |
| Direction-sensitive B at 500 | 31/64 | 1.09 | −.26 | .6460 | .3761 |
| First color H at 500 | 23/64 | −44.91 | −87.99 | descriptive | — |
| B at 150 | 39/64 | 1.24 | 3.13 | descriptive | — |
| H at 150 | 32/64 | −21.56 | 3.13 | descriptive | — |

The exact upper tails compare strictly positive signs to a .5 Bernoulli null under the independent-seed working model. Ties count against success. There were none in the primary tests. The two lower bounds apply marginally. We required both tests to reject to support the joint claim. My forecasts were 90% on the positive control and 40% on the joint decision. If the true sign probability were .60 for one gate, its chance of reaching 40 is only .393. Failure leaves even some useful positive probabilities plausible. The lower-time analysis cannot replace the planned one.

### Count decisions as well as mean margins

| Test | 500, left first | 500, right first | 150, left first | 150, right first |
|---|---:|---:|---:|---:|
| Individual choices correct | 51/128 | 76/128 | 59/128 | 68/128 |
| Both images individually correct | 7/64 | 19/64 | 7/64 | 11/64 |
| Correct matching if captions must be used once | 23/64 | 41/64 | 33/64 | 31/64 |
| Mean direction margin × 10⁶ | −43.81 | 46.00 | −20.32 | 22.80 |

At **both times** there were 127/256 individual successes, one seed on which both one-to-one matchings were correct, and **0/64** seeds with all four independent choices correct. The numbers of seeds getting one, two or three choices correct were 6, 53 and 5 at 500, compared with 3, 59 and 2 at 150. The repeated noise and scenes make the two panels dependent. The rank correlations across times were .062 for $B$ and −.005 for $H$. Even equal aggregate counts leave considerable room for individual differences.

**A proof to try.** With first color $m$, image orientation $y$ and side mentioned first $d$, take the score $s=-3+(2+d)ym$. Then $D_+=6$, $D_-=-2$, $B=2$ and $H=4$. Copy that row 64 times. Give the reader an independent global-color signal. Every sign gate can pass, yet no seed can have four correct choices. This invented example explains why we keep the [assignment and paired test](Pairing.md) alongside the averages.

### A closed accounting of the weak contrast

Between the two side orders, token IDs differ only at rows 6 and 13. After encoding, unchanged-ID rows carry 67.23% and 68.76% of squared movement for the two color orders. That does not price their effect. Starting with right-first, restore the two literal rows and the entire remaining context in both orders, re-evaluating the denoiser. On the same units as $B$, in millionths, we obtain the following.

| Row set | Mean when changed first | Mean when changed last | Symmetric mean | Mean absolute allocation |
|---|---:|---:|---:|---:|
| Two literal rows together | 1.745 | 1.736 | 1.741 | 5.313 |
| All other rows | −.643 | −.652 | −.648 | 11.059 |

The symmetric means add to 1.093 up to rounding. Allocations have opposite signs on 33/64 layouts. I gave the remaining rows a 55% chance of having the greater **magnitude of their mean**. They did not. Taking absolute values before averaging would reverse that comparison. The signed interaction averaged −.0093 while the mean absolute interaction before the image and color contrasts was 3.415. Two complete paths and an additive convention leave many internal explanations possible. The hybrid encodings need not represent reachable text. The failed behavior gate gives no basis to claim successful localization of a general spatial skill.

**Precision check.** Reversing the full contextual row order for the designated case on each seed gave maximum absolute noise prediction discrepancy $4.89\times10^{-6}$ and scalar score discrepancy $2.27\times10^{-8}$. This is an architectural control. It does not bound all directions of numerical error. Near zero at the fixed $10^{-6}$ threshold there were no global-color margins and two negative $B$ values, seeds 710004 and 710007. Even assigning those two positive signs yields only 33. More precision would not settle noise sensitivity. A useful next test repeats the noise draw within each fixed layout and preserves entire layouts when resampling.
