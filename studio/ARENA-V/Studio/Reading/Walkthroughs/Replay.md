# Apply one paper’s evaluation idea to a different model

**Blind question.** A reviewer gives you two cheap ways to rank CLIP’s 12 final attention heads. Which would you choose to find the biggest intervention effect? Would your choice change if you had to find all three leaders?

You need the [V3 tape](../../Vision/tape.npz) and NumPy. This is a new, exploratory reanalysis of an existing eight-scene pilot. It borrows the cost-of-verified-recall idea from [walk 06](06-AtP.md). The screens here are attention summaries, not AtP or AtP*. No new checkpoint run is needed.

## Protocol · 15 minutes

1. Hold out four of eight images. On the other four, measure each head’s mean attention to the seven band tokens from CLS on the wrong-word image. Call this **mass**. Also measure the mean absolute within-scene change in that attention from blank band to wrong word. Call this **change**. A third, more expensive screen ranks by the actual mean absolute single-head repair on the four discovery images.
2. On held-out images, the target for each head is its mean absolute change in object-minus-foil logit margin after inserting the paired blank head output before the output projection. Average template logits before differencing and take absolute values per scene. Keep the wrong-word residual. The full set of single-head scores, already recorded, supplies the evaluation truth.
3. Rank by each discovery screen, descending. If scores tie, prefer the lower head index. Measure how deep into this ordering you must go before every true top K held-out head has been verified. In a true intervention experiment this stopping depth is usually unknown. We can compute it here because the entire target table exists.
4. Enumerate all 70 directed choices of four discovery images, always testing on their complement. Predict a ranking at K=1 and K=3, then run `python replay.py` from this folder.

<details><summary>Read the finite-panel comparison</summary>

| Screen | Mean heads to find top 1 | Mean heads to find all top 3 |
|---|---:|---:|
| Mass | 3.343 | 7.314 |
| Absolute attention change | 4.471 | 6.486 |
| Discovery interventions | 3.329 | 5.071 |
| Uniform random ranking, analytic expectation | 6.500 | 9.750 |

The ranking of the two cheap screens reverses. For top one, mass uses fewer checks on 35 splits and more checks on 15. For top three, it uses fewer checks on only three splits and more checks on 45. The remainder tie. An interesting predictor of a single winner can systematically overlook a different important head.

The random expectation follows from K marked positions among 12. The 12−K other positions occupy K+1 exchangeable gaps before, between and after the marks. The expected number after the last mark is $(12-K)/(K+1)$. Subtract that from 12 to obtain $13K/(K+1)$.

These costs count **verification only**. The third screen buys exact intervention results on all discovery images first. An apples-to-apples end-to-end comparison must also price the discovery passes, caching, batching and reuse over future panels. The 70 splits reuse eight images and cyclic foils. They are dependent summaries, not 70 new studies. The rule choices are exploratory. Confirm a fixed rule, K and budget on independent scene and label families before making a general claim.

</details>

## Second test · apply the metric critique

With the same tape, compare the final-block key × value interaction in logit margin, restricted two-choice probability and strict pair preference. Hold the query and residual at their wrong-word values. Which metric gives the most zero interactions on individual scenes?

<details><summary>Check the scale</summary>

The mean interaction is −8.317 logits. After a logistic transform of the two-choice margin it is −.5205 in probability units. With a strict positive-margin decision it is −.375, including five exact zeroes among eight scenes. All eight signed margin interactions are negative. The differing scales and thresholds explain why reporting one average can hide a substantial difference in what each measurement sees.

</details>

[Walk 01 · head writes](01-Framework.md) · [Walk 05 · patch metrics](05-Patching.md) · [Walk 06 · verification](06-AtP.md) · [Sprint map](README.md)
