# Do embedding certificates predict stability under an actual change in typography?

**Prospective follow-up within one benchmark.** The [first analysis](../Erasure/Limits.md) found an additive error reversal on previously analyzed photos. At radius .01 the least-distorting eraser survived on 58.34% and a calibrated ridge version on 99.22%. Does that gap predict a useful difference on complete rendered images? This test uses new photos and a finite, larger set of rendered alternatives. The choice of interventions, checkpoint and two methods follows knowledge of those earlier findings. This is a local design record with no public registration.

## Hold the comparison still

Keep the CLIP image checkpoint and cat-minus-dog contrast of [Transfer](../Transfer/Design.md). Reuse the fitting split, species and breed weights, coordinates, pooled printed-word vector $d$, mean $\mu$, calibration choice and readout $u$ from [Erasure](../Erasure/README.md). Hold four affine scores fixed before seeing new model outputs. In every case the decision is the sign of

$$u^\top(x-da^\top(x-\mu))=v^\top x+c.$$

Use the original ($a=0$), orthogonal, unregularized least-change and ridge ($\lambda=.0001$) maps. Compute the new unit image features with the pinned FP32 CLIP model, then widen to FP64 and normalize to unit length once for the calculations. Do not normalize the edited outputs again or fit to any new images. The older data used half storage followed by widening and normalization. Keep that fitting convention. Retain the actual score coordinates and raw FP32 reference parity diagnostic for every batch. Keep the two previously used practice examples out of all results.

## Roster

From the same official Oxford-IIIT Pet trainval split used in [Coalitions](../Coalitions/Design.md), exclude all earlier smoke, primary, extension and final-head panels by ID and content digest. Use the existing salted file ordering. Keep the first 64 unique remaining images per breed in that order. Require 37 breeds and 2,368 total unique images. Give each species half the mass, then each breed equal weight inside its species, then each photo equal weight inside its breed. No exclusions based on any score. Differing files do not guarantee distinct animals, photographers or absence from pretraining.

## Factorial design

Start from the same 224-square bicubic center crop and a 32-pixel white strip across its full width. Use the existing default font of size 25 with middle anchor. Change the following factors separately.

- Top coordinate of strip, 160 or 32. Render blank once per position. This factor moves occlusion and nuisance together.
- Uppercase or lowercase letters, exactly CAT and DOG or cat and dog.
- Horizontal center of print at 112 or 113. Only the glyphs shift, by one pixel. Require pixel-wise agreement after translating the ink, equality of all other pixels and no text truncation.
- Noun CAT or DOG independent of actual species. Test both. Within each photo there are 16 printed displays and two blanks.

## Primary decision

For each frozen reader and each photo define $J=1$ exactly when the actual animal is identified under **all 16** printed displays. A tied score is a failure. Compare the chosen ridge map with the unregularized least-change reader using the weighted mean of $J_{\rm ridge}-J_{\rm least}$. Require BOTH a one-sided 95% bootstrap lower limit **above +.02** on this gain and the same type of limit **above −.01** on the change in blank accuracy. For the latter endpoint average correctness across the two blank strip positions inside each photo. A single photoset and two gates limit the scope. The two-point hurdle is a practical choice for this classroom study. It is far below the initial certificate difference and high enough to exclude a tiny apparent advantage.

Use 20,000 percentile bootstrap draws with NumPy default_rng(560023), drawing whole paired photographs with replacement inside breed, iterating over integer breed IDs 1 through 37, each sorted by rank. Call `rng.integers(0,64,size=(20000,64))` once per breed, sharing draws across endpoints. Retain weights and use linear interpolation at .05. This intersection–union rule requires each marginal condition to pass. Resampling describes variation among comparable photos conditional on these breeds under an independence assumption within and across groups. Report a miss as a miss, including a signed regression if observed.

## Secondary questions

1. Show success on the reference CAT/DOG pair, on all displays, and on blanks for all four readers. Reference means lower strip, uppercase, offset zero. On reference pairs, repeat the earlier additive embedding check at radius .01 for comparison. Compare success under **every** displayed word with successful identification of the *printed word* using the very same scalar signs. The latter is a task diagnostic, with word labels known, not a measured ability to answer a free-form question.
2. Report matched accuracy shifts with one factor changed, aggregating the other factors equally on this balanced grid. For the one-pixel shift, pool actual individual decision flips, and compare the direction and magnitude of the signed changes with the worst-case prediction under the observed chord. Use the number of images as the unit for any inference. No multiple secondary claims of significance.
3. Save the unit-vector Gram matrix for the 18 displays. For each of the two reference words, hold the noun fixed. Let the radius be the largest observed embedding displacement to the other seven presentations of that same noun. Compare exact additive-ball and unit-sphere lower bounds with the true worst signed margin for those eight displays. Any discrepancy with the ordering, beyond numerical roundoff, must be investigated. Compare the photo-level joint survival rates. A vacuous certificate need not imply the existence of an adverse display.
4. Report breed-deletion sensitivity of the primary point estimates and the number of photos rescued and lost in raw and weighted units. Do not choose a new penalty or reader by these results.

**Forecasts before collecting the new panel.** I give 25% to passing the primary conjunction and 85% to satisfying the blank condition alone. I give 90% to a ridge advantage above .20 on the .01 reference certificate, 55% to a positive ridge gain in all-display success over least-change, 65% to a lower all-display rate for the orthogonal reader than for ridge and 85% to the same-noun cap certificate for ridge covering fewer than half of the weighted photos. If directions matter more than lengths, the certificate ranking may transfer while its practical advantage vanishes. No comparison identifies resistance to arbitrary typography, real stickers or all adversarial examples.

**Stop conditions.** Check the roster and two smoke images before any main collection. Bind inputs, source, affine coefficients and checkpoint to hashes in a manifest. Check output shape, finiteness, normalization, direct readout and unmodified logits. Use only a complete panel with exactly the planned records and no drift. Keep encountered failures visible and separate any later analysis.
