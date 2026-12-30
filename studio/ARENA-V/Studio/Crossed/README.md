# Which information can another observer recover?

Start with [the first two-encoder experiment](../Transfer/README.md). Write down one way a system that sees no animal could still be perfect on the misleading-word version. Next see the [new design](Design.md) and try to catch the overstatement in its opening section. [Correction](Clarification.md) contains the exact bound.

1. [01 · Observer](01-Observer.ipynb) · [key](01-Observer-solutions.ipynb). **95–125 min.** Derive an affine observer, score 3,077 double presentations in two systems, price extra supervision and bound the consequences of rounding. Conclude with the [primary results](Results.md).
2. [The offset challenge](Intercept.md). **15 min on paper.** Can a single number change what the native caption comparison appears to know? Derive an upper bound allowing even a researcher with all labels to choose it. Then read [the next decision](Calibration.md).
3. [02 · Thresholds](02-Thresholds.ipynb) · [key](02-Thresholds-solutions.ipynb). **75–110 min.** Audit every shared threshold with integer arithmetic. Test two locked decision rules on a separate panel. Explain how an improvement in the worse group can conceal a loss in another. [Results](CalibrationResults.md).

## Offline replay

Use the [Studio environment](../requirements.txt) from this directory. The first call re-estimates every center from the 592 training vectors and verifies the 80 saved pairs against the [frozen artifact](heads.npz). The last command verifies the two fitted offsets using exact rational comparisons. The full model rerun instructions are [shared with Pets](../Pets/Replay.md).

```bash
python heads.py
python test_classify.py
python test_thresholds.py
python test_calibrate.py
python classify.py
python thresholds.py
python calibrate.py
```

The complementary presentation in [extension.npz](extension.npz) is always the **correct** word. Combine it with Transfer's [blank, misleading and ink records](../Transfer/extension.npz) only after identity checks. Before analyzing the held renders, keep the CLIP and SigLIP directions separate. Their coordinate systems and score scales differ. The experiments assume the species labels in the supplied dataset. No inference about sensitive human attributes is involved.

**Return in thirty days.** A critic says your replacement reader succeeded only because the blank training examples and test examples shared breeds. Test the omission reader and articulate the strongest claim still unsupported. Design a shift that separates a camera shortcut from recognition of the animal itself. Cost the number of views and physically distinct subjects.
