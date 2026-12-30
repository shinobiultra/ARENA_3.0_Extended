# Could a perfect reader have passed?

**Optional, 20 minutes after [Displays](01-Displays.ipynb).** This is a post hoc investigation of the [planned decision](Design.md). The one-sided 95% bootstrap lower limits must exceed +2 percentage points on printed success and −1 point on blank accuracy. Use [the recorded scores](main.npz), then check your work with `python test_ceiling.py`.

For each photograph let $J$ indicate correct species decisions on **all 16 printed displays**. Let $K$ count correct decisions on the two blanks. A tie fails. The planned blank endpoint is $K/2$. Take all changes as ridge minus least change. Each of 12 cat breeds and 25 dog breeds contributes 64 photos. Put half the mass on each species, then divide equally within species. One cat carries 25 units and one dog 12, out of 38,400.

## 1 · Does the blank gain explain the printed losses?

Cross-tabulate $\Delta J$ against $\Delta K$ by photo. Did ridge gain on blanks by sacrificing printed success on those same photos? Then require all **18** decisions to be correct. Would equal success counts establish that the readers solve the same cases?

<details><summary>Open after predicting the table</summary>

| Change in printed success | One fewer blank correct | Same count | One more |
|---|---:|---:|---:|
| Lost | 0 | 6 | 0 |
| Unchanged | 1 | 2,351 | 6 |
| Rescued | 0 | 3 | 1 |

No blank count changed by two. All six printed losses kept both blanks correct. Only one photo changed on both endpoints, improving on both. Ridge changes printed success by −0.096 points and blank accuracy by +0.111 points. **No photo trades a gain in either measured endpoint for a loss in the other.**

The endpoints can separate even for one reader. Least change passed all printed displays but missed a blank on three photos. It passed both blanks yet missed a printed display on 21. For the exploratory all-18 endpoint, both readers pass 2,324 photos. Six leave and six enter. Ridge loses three cats and three dogs, gaining two cats and four dogs. The weighted change is $-13/38400$ despite the raw tie.

</details>

## 2 · How much can the mean improve?

Replace ridge with an oracle that gets everything right. Show this gives a sharp upper bound over unrestricted predictions on this panel. Can any reader gain more than two percentage points here?

<details><summary>Check the denominator</summary>

For any replacement $A$, $J_A-J_L\le 1-J_L$ photo by photo. Least change fails on 17 cats and 24 dogs. The oracle attains $(17\cdot25+24\cdot12)/38400=713/38400$, about **1.857 percentage points**. A gain of 768 units would only tie the threshold. This bound concerns the observed mean. The actual decision uses a lower percentile.

</details>

## 3 · Could resampling change the verdict?

Repeat the planned bootstrap with the oracle as a third column beside $\Delta J$ and $\Delta K/2$. Why is its fifth percentile an upper bound for **every** replacement using those draws? Can you also rule out a pass under the ideal conditional bootstrap distribution without simulation?

<details><summary>Inspect the lower tail</summary>

Share the photo draws within breed. Each resampled mean respects the same inequality because all weights are nonnegative. Sorting and linear interpolation preserve it. Of 20,000 oracle draws, 6,089 exceed two points, yet the fifth percentile is $528/38400$, or **1.375 points**. Ridge's printed and blank lower limits are $-137/38400$ and zero. Only the blank gate passes.

**Why count in integer units?** Ten draws land exactly at 768 units. In one float64 replay, adding the weighted contributions breed by breed put two of the ties above .02 and two below. That implementation would report 6,091 strict wins. For the locked comparison, multiply through by 38,400 before testing. This is a case where increasing the number of resamples cannot fix the definition of a win.

For the ideal bootstrap, let $U^*$ be the resampled oracle gain. It is nonnegative and its conditional expectation is $713/38400$ because each breed resamples its own empirical distribution. Markov's inequality gives $P(U^*\ge .02)\le713/768<.95$. So even the ideal fifth percentile falls short.

This explains a missed gate after seeing the baseline. It cannot prove population equivalence or a ceiling for fresh photos, unfamiliar breeds or new lettering. Keep the original result. Design any revised target on development data and evaluate it separately.

</details>
