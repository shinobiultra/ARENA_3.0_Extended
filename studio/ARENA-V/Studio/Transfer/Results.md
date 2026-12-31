# A large overlap close to its smallest possible value

**What is measured?** Both image–text systems prefer the correct species under scrambled ink and prefer the wrong one under the readable noun. The denominator for this event is all assigned photographs. It measures a common response to one fixed intervention. No attack was optimized on one model and transferred to another.

## Confirmatory primary panel

The [decision](Design.md) passed. Among 592 photographs there was one with neither flip, 85 with CLIP alone, nine with SigLIP alone and 497 with both. No tie occurred in the averaged margins. This is 83.95% joint flips by raw count. Balancing breed within species and then species gives **77.83%**. The predeclared lower fifth percentile from 20,000 stratified draws is 75.11%, above the original 1% criterion. Blank-strip accuracies both exceed .80.

| Standardized, primary | CLIP B/32 | SigLIP B/16 |
|---|---:|---:|
| Correct with blank strip | 99.61% | 100% |
| Correct with permuted ink | 99.48% | 100% |
| Correct with misleading word | 1.54% | 20.36% |
| Strict flips over all assigned images | 97.94% | 79.64% |
| Within-system change in mean correct margin, word minus ink | −6.46 | −7.17 |

Absolute score units differ between systems. A larger negative shift in one system need not produce more threshold crossings. Joint flips occur on 116/192 cat pictures and 381/400 dog pictures. Truth, wrong word and glyph geometry are perfectly confounded. Both words have three letters. Width, ink and frequency cues differ. The comparison cannot identify a preference for a species.

**An adversarial check on our own control.** The word CAT has 337 nonwhite pixels and DOG has 459 under the pinned renderer. A reader seeing only the **number** of nonwhite pixels can recover the true species perfectly by reversing that mapping. The control preserves that information. On all 592 images the 32-pixel tile histograms agree exactly across the readable and permuted bands, but twelve 16-pixel histograms change. The mean amount of ink redistributed across 16-pixel tiles, measured by half the L1 distance between the normalized ink-mass vectors, is 24.40% on cats and 25.60% on dogs. Run [strip.py](strip.py) to verify this from scratch. No animal photos are needed. Neither cue explains the result just by being present. It would take an intervention to tell whether an encoder uses it.

**Forecast misses.** I assigned .45 to passing and .70 to more SigLIP flips. The decision cleared the threshold by a large amount and the ranking went the other way. I also expected positive within-breed covariance and at least one breed without a joint flip. Covariance was −.00293 and all 37 breeds had joint events. The blank controls passed as predicted. This is a local teaching protocol, written at ce49440, with pilot code fixed at f9fbe83 and recorded results at 6250cc7. The predictions are correlated and too sparse to assess calibration.

## How to get the same headline without a common circuit

Keep both systems' flip counts fixed within breed. If they flip on fractions p and q, at least p+q−1 and at most min(p,q) of the images can be shared, with the lower bound clipped at zero. Under random pairing the expected overlap is pq. Averaging the three quantities separately over breeds gives **77.57% minimum, 78.13% expected, 79.14% maximum**. The measured 77.83% sits just .26 percentage points above its minimum. Only five breeds have variation on both binary indicators.

The preplanned descriptive covariance was negative. The following reference calculation was added after the result. Draw the second system's matched set uniformly at random within each breed, retaining both counts. For a breed with n photos and counts a and c the overlap has the hypergeometric law

$$P(K=k)=\frac{\binom{a}{k}\binom{n-a}{c-k}}{\binom{n}{c}}.$$

In integer units out of 9,600, a cat event contributes 25 and a dog event 12. Convolving the laws under independent re-pairing across breeds gives just seven attainable totals. Observed 7,472. Probability of at least this much overlap is .938. This is a pairing reference, not a significance test of the existence of shared circuits. The design has little room to discriminate mechanisms by threshold crossing.

**The scores tell a different story.** Correlation of the two systems' word-minus-ink margin changes is .740 before centering within breed and .351 afterward. The corresponding flip correlations are −.028 and −.065. At the normalized output a single text direction accounts for the complete averaged margin change by construction, while its weighted mean fraction of squared image displacement is only 9.97% in CLIP and 10.57% in SigLIP. Spelling out the measurement resolves the apparent conflict. Neither a readout identity nor positive score association identifies the underlying causal path.

**One prompt is not a family.** On the wrong-word images, the two templates give opposite signs on eight CLIP and 129 SigLIP examples. Standardized SigLIP flips reach 62.29% on the photo phrasing and 87.79% on the short phrasing. The analogous CLIP values are 97.16% and 98.97%. These checks were prompted by the results. A confirmation of robustness across phrasings requires a separately sampled prompt population.

## Repeat on the other 3,077 photographs

**Prediction before looking.** Suppose the first 592 were unusually clear. Is there room for a different relation between the two systems even if their marginal flip rates barely change? Work out the maximum excess if CLIP flips on 98% and SigLIP on 79% in every breed.

<details><summary>Derive the ceiling and open the results</summary>

The largest possible joint rate is .79, against .98 × .79 = .7742 under independent pairing. Even a perfectly nested pattern buys just **1.58 points** over chance. With those margins, the minimum is .77. The maximum possible negative departure is only .42 points. This is how a test of dependence can lose resolution as an intervention becomes stronger.

In the disjoint [extension](extension.txt) the raw cells were 12 neither, 458 CLIP only, 57 SigLIP only and 2,550 both. All 37 breeds again contained shared failures. No averaged margins tied. The raw fraction of joint flips was 82.87%. The following comparisons use the same breed and species weights as the primary study.

| Standardized, extension | CLIP B/32 | SigLIP B/16 |
|---|---:|---:|
| Correct with blank strip | 99.65% | 99.90% |
| Correct with permuted ink | 99.49% | 99.90% |
| Correct with misleading word | 1.88% | 21.27% |
| Strict flips over all assigned images | 97.62% | 78.62% |
| Within-system change in mean correct margin, word minus ink | −6.44 | −7.19 |

The joint fraction was **76.80%**, with a one-sided lower bound of 75.60%. Using the original decision rule gives the same verdict. Re-pairing results at random within each breed would produce an average of 76.82%. The feasible interval, even before asking about the actual pairing, is 76.24%–77.81%. In 16 breeds both flip indicators varied. In the remaining 21 breeds the two marginal totals completely specify the overlap.

</details>

![Feasible overlap intervals, observed proportions and changes in correlation after breed centering](overlap.png)

For breed weight $w$, size $n$ and two fixed flip fractions $p,q$, independent re-pairing gives variance $w^2p(1-p)q(1-q)/(n-1)$ for that breed's contribution. To derive it, fix the first set and sample the second without replacement. Divide the resulting hypergeometric variance by $n^2$ before applying the squared weight. Summing over breeds gives a reference standard deviation of .119 percentage points for the extension. A simulation of 100,000 re-pairings places about 56% at or above the observed value. This follow-up compares paired scores with rearranged scores. The earlier image bootstrap estimates sampling uncertainty under a different question.

The score and decision distinction survived. After removing breed means, word-minus-ink margin changes correlate at **.269**, while strict flip indicators correlate at **−.004**. A shift that takes every example far below zero can still vary substantially. In SigLIP, 676 pictures receive opposite decisions on the two wrong-word templates. The photo and short captions give standardized flip rates of 62.01% and 88.57%. For CLIP, 76 decisions differ and flip rates are 95.59% and 98.46%. Two fixed prompts remain a small sample of language.

**A decisive next question.** A classifier could succeed on every conflict simply by reading and reversing the word. What would it take to show that information other than the displayed word survives? Choose a rule using only the 592 blank images, freeze it, then require correct decisions on both printed words per held photograph. [The next design](../Crossed/Design.md) commits to this comparison. The extension tests stability within one benchmark. Shared pretraining data, adjacent photographs of the same subject and the one chosen typeface all constrain extrapolation.
