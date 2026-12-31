# 10 · Chair's ruling

[Return to the examination](09-Trial.md). Mark the first attempt only.

<details><summary>Open the record after the defense</summary>

**Both filters fit.** Clock's overall output means are $(5-d/8,\ 15/4-d/8)$. Both coordinates give $d=4$. Band needs gains $9/16$ and $13/24$. It can use the same $d=4$ and exactly the same input records. For an explicit construction, add independent fair signs $U,V$ as fluctuations $(U+2V,U-2V)$ around each shift mean. The variances are five, the covariance is $1-4=-3$. Under Clock, the channel with the smaller mean has more of its signal concentrated in the shift where the filter is harsher. Different pooled ratios can therefore arise with identical treatment within every record.

**Which direction survives?** Within either shift the normalized sum has variance 2 and the normalized difference has variance 8. The means differ by $2\sqrt{2}d$ along the normalized sum and by zero along the difference. Mixing two means adds the variance of a two-point variable. At early share $p$ the variances are

$$
V_+=2+8p(1-p)d^2,\qquad V_-=8.
$$

There is zero covariance in these coordinates. At equal weights, the recorded direction requires $d>\sqrt{3}$. Thus the director has the within-shift direction backwards. Centering within shift would recover the difference. For Clock, $V_+$ is $202/25=8.08$ at 1/20 and $3442/441\approx7.805$ at 1/21. The stored line switches from sum to difference. Band with the same inputs does exactly the same. A filter downstream cannot be identified by changing weights on its inputs.

**Spend the request on the early difference.** Clock gives 1. Band gives

$$
(9/16)(8+d)-(13/24)(6+d)=5/4+d/48.
$$

The single-channel receipt would give 6 under Clock. Band with $d=8/3$ gives 6 too and satisfies the recorded direction. Matching $d$ across the first two examples is a proof of possibility. For a guaranteed test we must also defeat the other feasible choices.

The early difference under Band exceeds $1.25+\sqrt{3}/48\approx1.28608$. At error 0.14, Clock can report at most 1.14, Band must report more than 1.14608. A threshold of 1.143 separates them. At error 0.15, Band with $d=2$ gives $31/24$. A report of 1.15 could come from either. The critical error is **half** the limiting separation, $1/8+\sqrt{3}/96$. At exactly that boundary the strict no-tie assumption still separates the two sets.

**Ruling.** “The archive establishes a dominant direction for this mix of shifts. Neither a shared within-shift fluctuation along that line nor preferential treatment of a channel follows. A reported early difference of 0.7 defeats both proposed filters even at the larger error allowance.”

A separating threshold assumes one of the two models holds. At error 0.14, a report in the gap between the feasible sets instead challenges both. With sampled data, keep the two channels and both pre/post measurements paired, preserve adjacent correlated records in blocks and resample independent nights with both shifts. Recalculate all moments and the variance gap per resample. Uncertainty near an eigenvalue tie can make the leading direction unstable. An administrative error bound alone says nothing about that uncertainty.

[Exact local check](../Checks/trial.py)

</details>

<details><summary>Grade the defense and choose one repair</summary>

Give two points per full row, one for partial reasoning and zero for a missing or incorrect answer. Eight of ten passes only with full marks on rows 3 and 4.

| Row | Required evidence | Repair |
|---|---|---|
| 1 | Fit both filters on one input law | Write the two shift means before taking any ratios. |
| 2 | Derive the variance criterion and both directions | Compute the two variances at a pure shift and an equal mixture first. |
| 3 | Select a receipt valid across feasible shifts and defeat its rival | Find a different feasible value of the unknown for each explanation. |
| 4 | Certify the smaller allowance and exhibit overlap at the larger one | Draw two intervals by expanding each prediction in both directions. |
| 5 | Resist a forced choice and preserve the uncertainty unit | Give a result neither model could produce, then list which records share a night. |

**Retest.** The instrument now reports the late mean of $Y_1-Y_2$. Give the predicted sets and repeat the two error judgments before opening the last panel.

</details>

<details><summary>Retest key</summary>

Clock gives 1.5. Band gives $5/4-d/48$. The distance is unchanged and the direction reverses. At 0.14 the reports are separated. At 0.15 a report of 1.35 fits both when Band uses $d=2$.

</details>
