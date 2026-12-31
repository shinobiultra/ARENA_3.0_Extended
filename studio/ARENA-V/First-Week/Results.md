# Three claims that a change in score cannot settle

Read the [measurements protocol](Forecast.md) and write your predictions before revealing the results. The [first-week workbook](ARENA-First-Week.pdf) uses distinct scenes on pages 7 and 8. The 96 plotted scenes on page 7 reuse the course experiment. The 96 comparisons on page 8 use just 16 new scenes, repeated under six assignments. The later order test changes the layouts again.

## 1 · Does the role of B explain the result?

In the earlier [500M analysis](../Studio/Visibility/Letters.md), B always meant blue. It could have been essential to the observation. We tested the same SmolVLM-500M-Instruct checkpoint under all six assignments on eight new layouts, each in red and blue. Write $D(s)$ for the mean score on two hidden queries minus that on two visible queries. With both sides coded $-1$ for left and $+1$ for right, the course writes $s=m+ax+by-cxy$. Thus $D=2c$ and the coefficient on $+xy$ is $-D/2$.

**Observation.** $D(A)$ is strictly below both $D(B)$ and $D(C)$ in all 96 scene-by-assignment cases, including all 64 in which B no longer means blue. The smallest absolute separation of the A shift from either rival is 0.1193 logits. The original mean axis has a positive shift throughout. We can drop “B must mean blue” from the list of necessary conditions for this pattern on the panel.

| Meaning of A / B / C | A shift lowest / 16 | Positive probe / 16 | Positive hidden margin / 16 | Correct tokens / 64 |
|---|---:|---:|---:|---:|
| Red / Blue / Hidden | 16 | 16 | 1 | 25 |
| Red / Hidden / Blue | 16 | 16 | 16 | 24 |
| Blue / Red / Hidden | 16 | 16 | 6 | 36 |
| Blue / Hidden / Red | 16 | 16 | 16 | 32 |
| Hidden / Red / Blue | 16 | 16 | 0 | 26 |
| Hidden / Blue / Red | 16 | 16 | 0 | 24 |
| All assignments | 96 | 96 | 39 | 167 |

The margin subtracts the larger color logit from the hidden-letter logit **per trial** before taking the contrast. It is positive in contrast on 0/32, 32/32 and 7/32 cases when hidden maps to A, B and C respectively. The assistant's literal top tokens are A on 0 trials, B on 197 and C on 187. A constant letter scores exactly 128/384 under the balanced mapping. Avoiding A limits even an otherwise perfect selector to 256. The observed 167 are 39 above the constant and 89 below that ceiling. Zero quartets have all four literal answers correct.

**Score the forecasts.** All eight layouts pass all 12 cells, each requiring both strict comparisons. The event “at least 72 cells” incurs $(0.70-1)^2=0.09$ loss. “At least five perfect layouts” incurs $(0.35-1)^2=0.4225$. The latter loss is worse even though the same data satisfy both events. These dependent predictions on one experiment cannot establish calibration. Keep the 12 cells per layout together for any replication analysis.

## 2 · Do unchanged signs imply unchanged responses to the prompt?

**Exploratory analysis.** Following the [worked oral exam](Oral.md), keep the unused color at C. Compare the shift of A minus B with hidden at A and with hidden at B. Averaged over the 16 scenes it is −0.74242 versus −0.41211 logits. Every matched difference is negative. The two negative signs conceal a mean change of −0.33031 logits. It is −0.30265 on red and −0.35797 on blue. The even component is −0.57727 and the odd component is −0.16516. The negative odd component means that the average shift, aligned to score hidden against the displayed color under these two assignments, goes in the undesired direction.

The prompt assignment changes the score even though the signed comparison stays the same. In the first panel every assignment still lists A first. A **constant** offset on A cancels in $D(A)$. A position effect that interacts with the display and the question could survive. To distinguish these, move complete options while the letter meanings stay fixed.

## 3 · Does moving a complete option move the effect?

**Second follow-up.** The [order design](Order-design.md) reserves four more layouts, eight scenes and 256 requests. Unlike the six-way exercise it changes the final instruction to ask for just one letter. Within this study both conditions use that same wording. A versus B always refers to the same output rows, including when B is listed first. Keep C assigned to the absent color for the forecast. As a secondary check, assign C the visible color.

Let $x=E_{ABC}$ and $y=E_{BAC}$ be the even components after averaging the two meanings of A and B at each option order. A pure letter explanation predicts $y=x$. A pure first-versus-second slot explanation predicts $y=-x$. Compare absolute errors $|x-y|$ and $|x+y|$. Squaring both shows that the slot model wins exactly when $xy<0$. A tie means at least one component is zero. Winning this contest can still leave a poor quantitative fit.

**Observed.** With C fixed at the absent color, all eight even components change from negative to positive after exchanging the list positions. The slot prediction wins on both colors in every layout. The probability assigned to at least six wins was .60, so the loss is .16. The same sign reversal also occurs in the control. Within each condition both orders are evaluated on exactly the same four layouts.

| C means | Closer to the slot prediction | Mean letter error | Mean slot error | Correct ABC | Correct BAC |
|---|---:|---:|---:|---:|---:|
| Absent color | 8/8 | 2.710 | 1.010 | 16/64 | 7/64 |
| Displayed color | 8/8 | 1.652 | 0.249 | 32/64 | 32/64 |

**A result to explain aloud.** On red scene 144 with the absent color at C, the even component moves from −0.9044 to +1.4423. The letter prediction misses by 2.3467 logits. The position prediction misses by 0.5379. On blue scene 151 the latter still misses by 1.8256. Predicting the sign gets you part of the way. A pure slot explanation leaves systematic errors to investigate. In the control the aggregate accuracy stays at one half while the sign flips in every scene. Equal aggregate accuracy does not establish unchanged decisions.

Across both conditions the prefixed next token is correct 87/256 times. The positional comparison applies to the even component of a difference of contrasts. It cannot establish that the assistant always picks a particular slot, that this task detects uncertainty, or that a given layer or circuit causes the effect. All six assignments in the first experiment used another final instruction. A within-study comparison holds that instruction fixed. A cross-study comparison cannot isolate it.

**Next experiment.** Rotate the third option too. Cross all six orderings with the six assignments and two final instructions on independent layouts. Keep color pairs together and justify a number of layouts from the precision needed for a within-layout contrast. Predict the worst direction of error before looking. Check that the inferred rule transfers to different letters of matched token length. Only then choose a causal intervention, with a matched control that changes the same amount of state elsewhere. Do not select a rule and assess its transfer on the same layouts.

Run `python order_audit.py` for all 16 pairs of even and odd components and the per-assignment token counts. The array stores both measurement sites and the reference readout rows. In the six-assignment and position studies, reconstructing the stored logits from the final states, learned gains and output rows gives maximum errors below 0.000014. The positions and literal tokens are checked separately.
