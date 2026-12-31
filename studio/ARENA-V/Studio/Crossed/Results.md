# A mistaken diagnosis, a useful reader and a missed target

**The original reader.** Take a pretrained image vector, compare it to cat and dog text vectors and average across the two [fixed phrasings](../Transfer/Design.md). A single uniform shift of the resulting threshold gets one vote from each image only when it is correct under *both* CAT and DOG. We start at zero shift. All rates below give species equal weight, then equal weight to breeds within species, then equal weight to photos of each breed.

**The new reader.** Label 592 images with the blank strip. Compute two centers and freeze them. Classify each test image with a single nearest-center comparison. The downstream reader gets supervision. The CLIP and SigLIP weights remain unchanged. No worded images are used to fit either center. The study adds 3,077 new complementary displays and duplicates the two old nonblank displays as checks. Across all images the maximum absolute difference in saved scores and rounded image features on those repeated displays was zero. No image was lost. This allows a demanding test of what remains readable.

| System and observer | Blank | Correct on both, cat photos | Correct on both, dog photos | Correct on both, balanced | Signed midpoint positive |
|---|---:|---:|---:|---:|---:|
| CLIP · captions | 99.65% | 1.83% | 1.92% | 1.88% | 99.60% |
| CLIP · centers | 99.68% | 98.57% | 39.40% | 68.98% | 99.02% |
| SigLIP · captions | 99.90% | 38.41% | 4.14% | 21.27% | 99.88% |
| SigLIP · centers | 99.98% | 77.00% | 67.29% | 72.14% | 100% |

**The primary decision failed.** The CLIP center observer gained 67.11 percentage points on this paired criterion. Its one-sided lower bound is 68.17%. The plan required more than 80% with the lower bound and at least 95% on blank. Only the blank requirement passed. The bootstrap represents a working model of new images from the same breeds conditional on this single fit. It treats photographs as independent within breed. Pretraining overlap, repeated subjects and photographers remain possible.

In raw pairs, 1,280 photos fail both CLIP observers, none succeed only with captions, 1,739 succeed only with centers and 58 succeed with both. For SigLIP the counts in that order are 905, 8, 1,704 and 460. In all four main comparisons every image gets its correct-word decision right. No tie occurs. Across CLIP captions 98.12% by weight follow the word on both versions. Against the 50% ceiling for the best constant or [word-only mapping](Clarification.md), a single centered readout can extract information about the target **in addition to the word**. This still leaves scenery, camera, compression and other correlates of breed.

![Signed score midpoint versus the absolute contrast between displayed words](observers.png)

## Why does the last column look so good?

Let C and D be the cat-minus-dog scores on the same image with CAT and DOG written on it. Let y be 0 for a cat and 1 for a dog. The signed midpoint $A=(1-2y)(C+D)/2$ grades the average prediction over both displays. The word contrast $W=(C-D)/2$ gives the amount added to the midpoint on one display and subtracted on the other, up to the species sign. Both answers are correct only for $A>|W|$. A cat with scores 8 and −2 has A = 3 and W = 5. Its midpoint succeeds while the pair fails. A decision from a single presentation has no access to the second score.

This is why “the animal vanished from the vector” was too strong. A question about which signs the native classifier emits, a question about a new observer and a question about two input passes each have their own answer. An observer receiving the filename or the ordering of the two array files could cheat. Here the unmodified reader and the center reader each score one image at a time. Only the evaluation uses both scores and the true class.

## What was the supervision buying?

The follow-up [offset diagnosis](Intercept.md) considered even a threshold chosen with all test labels. For **each** native observer the most favorable paired score is exactly 50%. This includes each separate caption family. The constant-class extreme already gets 50%. A change of global threshold alone cannot make this particular paired statistic exceed a constant. A supervised slope with **no** intercept reaches 54.13% on CLIP and 62.39% on SigLIP. Centering raises each to the result above. The cosines between the directions are .748 and .794, respectively. Directions that agree on average in a spherical distribution can still treat real perturbations very differently.

A threshold picked in hindsight for the center scores can reach 83.26% and 72.65% respectively. The CLIP number is high enough to invite quietly revising the earlier verdict. It used the test labels and has no independent lower bound. Keep the original result. Instead freeze two such rules on this panel and [move them to another set of photos](Calibration.md). The [integer audit](offsets.json) and [floating-point calculation](ceiling.txt) agree to numerical precision.

## Controls and disagreements with the forecast

- I assigned 70% to CLIP clearing the gate and 55% to the new SigLIP reader exceeding 90%. Both missed. I correctly anticipated the improvement over both caption readers. The aggregate CLIP change when omitting the target breed from fitting is −2.33 points. The largest **individual breed** shift is 9.52 points. Report both readings of the five-point forecast. For SigLIP the aggregate shift is −10.13 points and the largest breed shift is 25 points.
- The [fixed wrong-label observers](frozen.txt) give different nulls. The breed permutation assigns three true cat breeds and nine dog breeds to the pseudo-cat set. Its CLIP paired score is 18.38%. A random split within every breed gives 48.32%. For SigLIP the corresponding scores are 22.07% and 49.75%. Two examples cannot calibrate a randomization test.
- Assuming every reconstructed unit vector differs by at most .0011 in L2, at most 4.87% of the weighted CLIP pairs and 10.33% of SigLIP pairs enter the conservative uncertainty region for the alternate observer. Every uncertain CLIP success could fail and the finite-panel score would still be 66.69%. The radius is a sensitivity assumption. The raw FP32 vectors for a per-vector worst-case verification were not retained. The native decisions use the stored forward logits.
- Second phrasing alone gives 1.03% on CLIP and 11.28% on SigLIP. First phrasing gives 3.90% and 37.89%. The headline uses the average margin, which can differ from either accuracy and their mean. The [full report](extension.txt) includes each band, all word-following patterns, ties and the [breed counts](breeds.csv).

**Before carrying this result to refusal.** A new observer that can decode a model's internal assessment need not describe the policy that writes its answer. Compare [refusal meeting 2](../Refusal/Lineage.md) and [the visual follow-up](../Refusal/Descendants.md). A competing prompt pair can change comprehension, awareness, response format and the evaluator. Name the control that distinguishes those effects in your own proposed experiment.
