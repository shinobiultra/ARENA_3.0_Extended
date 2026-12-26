# What survives a change of basis?

A synthetic catalog has five attributes, more than its two-coordinate code can hold on separate axes. Train a small reconstruction model, then ask what the code preserves when you rotate it, change which attributes arrive together, add family identifiers, change how a fact is rendered, or move an attribute along a circle. Find “Which geometry did training buy?” in the [Anthropic reading guide](../../guides/anthropic.md). The exercise in `research_track/blocks/B03/geometry.py` generates its data and weights locally.

From the repository root in the course environment, run the experiment on one CPU thread. Python and NumPy are enough. Each command takes under a second on the measured machine.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B03.geometry > /tmp/arena-b03.json
python -m research_track.blocks.B03.geometry --seed 11 > /tmp/arena-b03-seed11.json
python -m research_track.blocks.B03.geometry --shift 0.6 --edit 5 > /tmp/arena-b03-controls.json
```

Open the matching `W11`–`W15` key in the JSON after you make each prediction. Unless noted, the tables use seed 3. Every comparison uses synthetic inputs. An independent draw from a generator tests transfer within that constructed world.

## W11 · When is an axis special?

Fit a tied encoder and decoder on 512 catalog rows. Each row has five sparse positive features. Take the linear two-coordinate code `h = x @ W.T`, then reconstruct with `relu(h @ W + b)`. Rotate the code by 45° with a matrix `R` and replace the decoder with `R.T @ W`. Both versions reconstruct the same 1,024 held-out rows. Repeat after retaining only the largest absolute coordinate per row, and compare with a signed permutation.

**Make a prediction first.** Which changes can affect dense reconstruction, top-1 reconstruction, or both? If you rotate by 45° and keep only one coordinate, does reconstruction error have to rise?

<details>
<summary>Check the reconstruction and permutation controls</summary>

| Basis | Dense weighted loss | Top-1 weighted loss | Largest change in any dense reconstructed component |
|---|---:|---:|---:|
| Original | 0.1763 | 0.3297 | 0 |
| 45° rotation | 0.1763 | 0.4490 | 6.7e−16 |
| Signed permutation | 0.1763 | 0.3297 | 2.2e−16 |

The orthogonal factors cancel before the output ReLU. The signed permutation also preserves what the top-1 mask keeps on these rows. At an exact tie, the rule for breaking ties matters. Moving the rotation across a hidden elementwise ReLU gives a maximum reconstruction discrepancy of 1.453 at seed 3. With seed 11, dense reconstruction still agrees and the 45° rotation **reduces** top-1 loss from 0.4107 to 0.3543. A changed coordinate convention can help or hurt pruning. This comparison rotates a frozen model at a linear interface and says nothing about whether an optimizer would learn that basis.

</details>

**Try it yourself.** Change the angle in `compare_bases` and repeat both checks. Find a two-coordinate row with tied magnitudes where a signed permutation changes which physical contribution is retained. Explain why this does not change the dense result.

## W12 · Why do opposite features share a line?

Generate the first two features with a 25% chance of firing each. Their joint firing probability takes three values, 0%, 6.25%, and 25%. A shared uniform draw assigns each row to neither feature, either feature alone, or both. The other three features and all amplitudes use the same draws across conditions. Fit the same two-dimensional dictionary at each setting, for 500 full-batch gradient updates from the same initialization. Score the fits on panels built from shared validation draws taken independently of training. Keep an exclusive-trained dictionary frozen as a control for distribution shift.

**Make a prediction first.** In which setting can opposite directions accurately encode two features? At the middle setting, will making mistakes on the second feature four times as costly change what the training run learns?

<details>
<summary>View the dictionary columns and validation losses</summary>

![Five fitted dictionary columns for each overlap condition, drawn as arrows in the two-dimensional code.](w12_dictionary.png)

Each arrow is one fitted column, with length on the original code scale. Short arrows stay close to the origin. All panels use seed 3 and fourfold cost on feature 2. Compare the angle between features 1 and 2 within each panel. The absolute direction of an axis can rotate with the dictionary. Feature 2 has a wide stroke so it is still visible when feature 1 nearly overlaps it. “Always meet” means the two features are both on or both off. At chance they meet with probability `0.25 × 0.25`. Run `python -m research_track.blocks.B03.plot` with Matplotlib installed to regenerate the figure.

Loss is mean weighted squared reconstruction error per row. The total columns score all five features. The exact opposite columns in the hand-built control only score the first pair.

| Joint probability | Both in held-out panel | Learned signed cosine | Frozen exclusive total loss | Refit total loss | Exact opposite pair loss |
|---|---:|---:|---:|---:|---:|
| 0% | 0/1,024 | −1.000 | 0.176 | 0.176 | 0.000 |
| 6.25% | 60/1,024 | −0.003 | 0.377 | 0.330 | 0.200 |
| 25% | 253/1,024 | +1.000 | 1.052 | 0.212 | 0.873 |

Both feature marginals are fixed in the generator. Realized validation counts differ slightly with overlap. At equal amplitudes an opposite pair cancels all the way to zero. At unequal amplitudes the cancellation only leaves the difference. Separate axes reconstruct the first pair exactly in this control because they spend both available dimensions on that pair and ignore the other three attributes.

At 6.25% and seed 3, equal feature costs leave the pair almost opposite, whereas weighting the second feature produces nearly orthogonal axes. On that same panel the summed unweighted squared error for the first two features is 0.079 for the equal-cost fit and 0.027 for the weighted fit. At seed 11 the equal-cost fit is already closer to orthogonal (cosine −0.128) and its unweighted pair error exceeds the exact opposite control (0.126 versus 0.088). A fitted dictionary in finite steps can lose to a simple baseline. When the expensive fit learns parallel columns at 25%, it still incurs pair error. Both features firing together does not make their **amplitudes** identical. This sweep describes two seeds at a fixed 500-update budget.

</details>

### Exercise · Compare on the same panel

> Difficulty 🔴⚪⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.

Fill in `solve` in `research_track/blocks/B03/exercise.py`. You have a held-out array `truth`, and predictions for those same rows from the frozen and refitted dictionaries. Return the frozen loss and how much it falls after refitting. Use the loss above for all features, with the supplied per-feature cost vector. A loss increase should give a negative improvement. The hint is to square the errors, weight and sum across features, then average across rows. The supplied `geometry.squared_cost` implements this reduction.

```bash
python -m research_track.blocks.B03.exercise
```

<details>
<summary>Solution</summary>

```python
def solve(truth, frozen, refitted, costs):
    frozen_loss = geometry.squared_cost(frozen, truth, costs)
    return frozen_loss, frozen_loss - geometry.squared_cost(refitted, truth, costs)
```

Run `python -m research_track.blocks.B03.exercise --solution` to check the worked answer. On the always-meet panel, refitting improves the frozen loss of 1.052 by 0.840. In the check panel the frozen and refitted inputs can swap roles. Using the same predictions in both slots is a zero-improvement control.

</details>

**Try it yourself.** Swap which feature costs four. Plot or list the two column lengths and signed cosine from the run, and compare pair error under common weights. Explain why a unit cosine alone cannot distinguish strong parallel features from an almost unused column.

## W13 · Can memorization look like a feature?

Give each of 48 source families a stable five-feature center and an independent score offset. Each source contributes eight nearby views. Fit 128 views from 32 families and compare against another 128 views from those same families and 128 views from 16 entirely different families. Keep the supervised scores and rows fixed. Add either 8 or 32 training-family indicators to the five rule features. All training indicators are zero on new families. The first comparison scales the indicators by 5. Ridge still charges 4 per squared coefficient, so an effective family offset costs $4/25=0.16$ per squared unit in the prediction. The `W13_unit_lookup` control uses indicators of 1 on the identical data and split, so each effective offset costs 4 per squared unit.

**Make a prediction first.** Which validation split rewards lookup? Will the wider fit have the same new-family loss if the family indicators shrink from 5 to 1?

<details>
<summary>Read the view split and the family split separately</summary>

| Width | Training MSE | New views of known families MSE | New-family MSE | Largest training MSE curvature |
|---:|---:|---:|---:|---:|
| 5 | 0.1742 | 0.1743 | 0.2254 | 3.096 |
| 13 | 0.1254 | 0.1251 | 0.2500 | 4.123 |
| 37 | 0.0022 | 0.0036 | 0.8070 | 4.657 |

At seed 3, changing the width-37 indicators from 5 to 1 raises new-view MSE from 0.0036 to 0.0450 and reduces new-family MSE from 0.8070 to 0.2420. Largest curvature drops from 4.657 to 3.159. At seed 11 the unit-indicator width-37 new-family MSE is 0.4579, compared with 0.4603 for width 5 and 0.7995 for the scaled width-37 fit.

The largest eigenvalue of `2 * X.T @ X / n` measures steepness in the chosen coordinates of this quadratic training loss and excludes the ridge penalty. In the 5× comparison the family indicators offer a cheaper fit to seen offsets and the norm of the five rule coefficients drops from 1.404 to 0.904. On unseen families the random offsets are unpredictable, and the weaker use of rule coordinates can make error larger. These comparisons change which predictors are available and show how scaling their penalty changes the result. Solves have different dimensions, so their costs differ. A single curvature value is insufficient to select a fit.

</details>

**Try it yourself.** Generate 128 fresh views from the 32 training families, four per family, retaining each family's existing center and offset. Compare that panel with the 128 views from new families. Then keep the whole-family split and set the family offsets to zero. Predict when the width effect survives.

## W14 · What shape is a fact?

Make a balanced panel of 24 planted facts and 24 foils. The fact signal is shared by four activation coordinates.
Add a template offset and a separate rendering-style offset, both orthogonal to the fact direction. Fit one reader
using the first coordinate and another using all four coordinates. Fit on two small offsets for each nuisance, then
present the same facts under new offsets. Unchanged panel IDs keep the fact-statement comparison paired.

**Make a prediction first.** Both nuisance offsets shift to 2.6. Does the first coordinate still rank every fact above
every foil? Compare a frozen cutoff of zero with a cutoff at the shifted panel's unlabeled mean score. Then predict
whether equal-length edits along the fact and nuisance directions have the same effect on the population reader.

<details>
<summary>Compare thresholds, readers and the equal-norm intervention</summary>

| Panel of the same 48 labels | First coordinate, frozen cutoff | First coordinate, recentered | Population correct | Worst population signed margin |
|---|---:|---:|---:|---:|
| Nearby template and style | 48 | 48 | 48 | 0.800 |
| New template | 24 | 48 | 48 | 0.814 |
| New style | 24 | 48 | 48 | 0.822 |
| Both shifted | 24 | 48 | 48 | 0.835 |

The lowest fact score exceeds the highest foil score by 0.967 in every panel. The two nuisances add a common
offset to the first coordinate across rows, so the scores keep their order even as they cross the frozen cutoff.
Subtracting the unlabeled mean score restores 48/48 in this balanced panel. That control calibrates on the evaluation
batch and depends on its composition. The population reader uses its frozen weights and cutoff on every panel.

On the jointly shifted panel, removing the fact projection moves the mean signed fact margin from 0.994 to 0.0004.
Subtracting an equal-length template edit on each row leaves the mean signed margin at 0.994 and lowers the mean
template readout from 2.596 to 1.573. This is a causal intervention on the synthetic activation readout, whose
generative directions are known. With shift 0.6 the same seed's frozen one-coordinate score is 43/48 on either
single shift and 28/48 on the combined shift. Recentering reaches 48/48 on each panel. The experiment keeps the
facts fixed and tests template-family shifts in the synthetic world.

</details>

**Try it yourself.** Set `--shift 0.6` keeping the same seed. Compare separate and composed shifts before and after
recentering. Then keep the offset fixed and change the fraction of facts and foils used to estimate the mean.
Which part of the mean would now reflect class prevalence?

## W15 · Does the representation have to be linear?

Represent a periodic catalog attribute as a point `(cos θ, sin θ)`. Fit two global scalar angle readers on the same
four positions, once with targets in `[−180°, 180°)` and once with targets in `[0°, 360°)`. Also fit a local scalar reader
from four nearby positions. For a fourth reader, use the four global positions again and fit two outputs to
`(cos θ, sin θ)`, then measure the signed angle between the predicted directions.

Pick a development angle by maximizing the absolute disagreement between the two global scalar readers over
109°, 117°, and 127°. Each has a prespecified distinct test neighbor, respectively 112°, 120°, and 130°. Evaluate
all readers on that same selected neighbor.

**Make a prediction first.** Which readers will report forward motion after a +10° edit? Could relabeling the
same training states change the sign? Predict the angular change for an equal-length radial edit.

<details>
<summary>Follow one edit through both angle conventions</summary>

The development rule selects 127° and fixes the test point at 130°. Degrees below refer to signed change from that
point, and edit length is in activation units.

| Edit | Length | Global scalar [−180°, 180°) | Global scalar [0°, 360°) | Local scalar | Fitted circular | True circular |
|---|---:|---:|---:|---:|---:|---:|
| Self | 0.0000 | 0.00° | 0.00° | 0.00° | 0° | 0° |
| Forward | 0.1743 | −22.19° | +22.19° | +10.03° | +10° | +10° |
| Backward | 0.1743 | +21.85° | −21.85° | −10.34° | −10° | −10° |
| Radial | 0.1743 | +1.93° | −1.93° | +1.80° | 0° | 0° |

The two global scalar fits assign different numbers to the same training states. Their forward readings switch sign
when the angle convention changes. The local fit approximates the tangent near this test point and also responds
to the radial edit, which keeps the angle fixed. Cosine and sine are unchanged by a full turn. Fitting those two
coordinates and reading signed motion with the cross and dot products recovers the angle changes in this toy.
The input already lies in the same cosine–sine plane as the targets, so the fit learns that plane's identity map.

</details>

**Try it yourself.** Run `--edit 5` and compare the angle error and the radial effects at the new length. Then use
`ring_change` to move from 175° to −175°. Compare signed circular motion with ordinary subtraction before claiming
that a reader moved the code the wrong way.
