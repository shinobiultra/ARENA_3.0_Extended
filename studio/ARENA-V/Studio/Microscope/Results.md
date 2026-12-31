# Complete attribution and choosing an intervention

**Exploratory follow-up to [Vision](../Vision/README.md).** We reused its eight scenes and final-block inputs. One scene gives the clearest lesson. On the astronaut image, moving token 38 from the wrong word to the blank donor adds **2.342 logits**. Integrated gradients assign **5.123 logits** to that token along a path where all 50 locations move. Increasing the quadrature resolution leaves the two answers far apart.

![Left, the slope through the same token changes with the other tokens. Right, on each of eight scenes the gain from one joint edit exceeds the sum of fifty isolated effects.](paths.png)

[Guide](README.md) · [Independent check](test_freestanding.py) · [Full comparisons](report.txt) · [Discrete games](game.txt)

## Which claim did the evidence support?

**We recovered the forward computation.** Maximum absolute logit difference across the 32 images and 24 candidate texts was $1.27\times10^{-5}$ or less versus full-model FP32 records. The restricted computation reads one query and all keys and values. The remaining MLP and final normalization cannot transmit information between positions. This shortcut would generally break if another attention layer followed.

**The replacement source mattered.** With query and bypass fixed, repairing the entire key bank restored 8.66 logits using the blank donor and 3.76 using scrambled ink. Restoring values gave 8.78 and 8.14 respectively. Values beat keys in four of eight scenes for blank, eight for scrambled. The difference between value and key gains increased in every scene. These are averages on a small cyclic list with one foil per image. Keep the matching, the transformations and the sign. See [the full nine cells](Donors.md).

### Test 1 · Spend one intervention per scene

The target is the **signed change when the selected site alone moves**. Choose the largest absolute prediction. Regret is the loss in absolute effect compared with the best choice. Of 400 possible interventions, 29 had magnitude greater than .25. The threshold is descriptive. It helps expose material errors in a sea of tiny ones. The first scene and band choices came from an existing pilot.

| Ranking rule | Mean absolute error | Worst absolute error | Best site picked | Sign misses above .25 | Mean regret |
|---|---:|---:|---:|---:|---:|
| Local gradient times displacement | .105 | 6.290 | 7/8 | 1 | .020 |
| Midpoint gradient times displacement | .101 | 6.963 | 8/8 | 0 | 0 |
| Integrated gradients along all 50 tokens | .056 | 2.780 | 8/8 | 0 | 0 |
| Exact change with site moved last | .101 | 4.922 | 8/8 | 0 | 0 |

A local derivative at CLS in the horse scene predicts −.129 where the effect is +.276. Even a midpoint with a perfect top pick on each scene overstates a single gain by 6.963. A budget rule based on ordering and a claim about effect size have different failure criteria.

### Test 2 · Allocate the full change

Let $E_i$ be the effect of replacing site $i$ alone and $T$ the effect of replacing all sites. Any complete allocation $C$ satisfies

$$\sum_i |C_i-E_i| \ge |T-\sum_i E_i|.$$

The sharp lower bound on mean absolute error against isolated effects here is **.03975** across all 400 locations. The integrated path has an error of .05583 on that target. Its maximum *sum* error against the joint change is below $2.2\times10^{-9}$. Switching from 32 to 64 nodes changed any site's attribution by at most $1.52\times10^{-9}$ in the independent check. The two error measures can differ by orders of magnitude even with exact integration.

Try the calculation without data. Let $F(z_1,z_2)=3z_1+2z_1 z_2$. From (0,0) the single edits give 3 and 0, the simultaneous move gives 5. The straight path assigns 4 and 1. Moving the first coordinate, then the second, gives 3 and 2. Reversing the order gives 5 and 0. Every path has a valid total. Fix which hypothetical process you mean before naming a credit.

### Test 3 · Keep just the seven band tokens

We measured all 128 subset scores on each image. All other states, including CLS, stay at the wrong condition. The mean absolute price difference between the Shapley allocation and the neural straight-line path was .0424 logits. All 56 signs and all eight largest-magnitude choices agreed. The maximum difference was **.3695** at astronaut token 39. In that case the token alone is worth 2.179. Going last among seven gives 7.471. Averaging over the 5,040 orders gives 4.903. Moving the seven continuously together gives 4.534.

Do not substitute the 50-token answer above for a seven-token price. A change to which players are included can change every price. You can always define a multilinear extension of these corner values for which the continuous price exactly matches the discrete one. The last exercise in [03](03-Extensions.ipynb) asks why the actual neural continuation may disagree even if you have measured every corner **and the whole diagonal**.

### A result that would change the next experiment

Measure a new set of scenes once under a locked foil and background design. Assign costs to false negatives separately from rank regret. Validate the selected sites with actual patches, and check a random set of rejected sites too. If the gross error persists despite cheap and stable rank recovery, a two-stage study could screen using gradients and estimate magnitudes with the saved budget. If the ranking fails on new labels, the present eight examples have still taught you how to detect that failure.
