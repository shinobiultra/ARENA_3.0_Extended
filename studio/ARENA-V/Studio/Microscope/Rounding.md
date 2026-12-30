# Can roundoff reverse a patch effect?

**12 minutes after [02 · Sites](02-Sites.ipynb).** You want to fit a larger sweep on a [24 GB laptop](../Precision/README.md). A colleague proposes running in BF16 and keeping only final margins. Which numerical differences should change your conclusion? Choose **one** requirement before reading the results.

- Every nonzero sign should survive.
- No sign should change on sites with absolute effect above 0.25 logits in the reference calculation.
- The highest-magnitude effect should still be selected on every scene.

In each case use the same eight scenes and the same 50 contextual sites. Define the reference as the FP64 calculation on stored inputs. It cannot restore information already lost before those inputs were saved.

## Predict a failure that is impossible

Suppose a patch changes the margin from $a$ to $b$, and $b>a$. Compare three procedures.

1. Round both **final margins**, convert the stored values back to FP64, then subtract.
2. Round the two class logits for each condition separately and then form the contrast of contrasts.
3. Recompute the final block in a lower precision and subtract the resulting margins.

Assume finite values, no overflow and identical deterministic round-to-nearest rules. Which procedure cannot give a negative effect? Construct a counterexample for another procedure using integer rounding.

<details><summary>Derive the answer</summary>

Rounding to one fixed format is monotone. If $b>a$ then $R(b)\ge R(a)$. Case 1 can introduce ties. It cannot reverse the strict order. The same guarantee fails in case 2. Let the original logits be $(.51,.49)$ and the patched ones $(.48,.01)$. The margin increases from $.02$ to $.47$. After integer rounding the margins are 1 and 0, reversing the sign of the improvement. Case 3 changes the function at many intermediate points. The resulting two scores need not preserve the order of the FP64 scores.

For two approximate margins with respective absolute error bounds $u$ and $v$, the effect error cannot exceed $u+v$. Thus $|b-a|>u+v$ guarantees sign preservation. A single observed worst error on this panel does not bound a new panel.

</details>

## Try it on a pretrained block

Run `python rounding.py` from this folder. The code compares each intervention with the same FP64 reference. It changes one source of precision loss at a time and also measures the full lower-precision calculation. It uses requested tensor dtypes. Actual accumulators and kernels depend on hardware and library choices. No model download is needed. A separate `python rounding.py --cuda` route is available for a compatible installation and remains untested.

<details><summary>One CPU result and how to interpret it</summary>

These results used PyTorch 2.16.0+cpu, one thread and the bundled inputs. Every FP64 site effect was nonzero. Flips count strict sign reversals. Ties count exact zeros. The last column counts scenes retaining the largest absolute effect.

| Condition | Worst absolute error | Flips / 400 | Ties / 400 | Top site / 8 |
|---|---:|---:|---:|---:|
| FP32 computation | .0000040 | 0 | 0 | 8 |
| FP16 computation | .00823 | 39 | 15 | 8 |
| BF16 computation | .05900 | 57 | 105 | 8 |
| Store only margins in BF16 | .02927 | 0 | 134 | 8 |
| BF16 block, read out in FP64 | .06684 | 99 | 0 | 8 |

**Why the apparent contradiction?** The last row uses the same lower-precision image vector as the BF16 block. It promotes that vector and scores it against the reference text contrast in FP64. It eliminates ties yet creates more strict sign errors than the BF16 calculation. Counting ties as errors, it reduces total sign disagreements from 162 to 99. Switching precision improves one outcome and worsens another. The magnitudes matter.

The FP64 threshold kept 29 sites. None changed sign or tied under any listed condition. Reapplying the threshold to the BF16 effects gives 28 sites. Before reporting a reliability rate, decide whether you intend to change the population. Treat the eight images as the independent candidates for a replication design, even though 400 edits were measured here. No hardware generalization follows from these numbers.

</details>

**Return after one week.** Suppose every site effect is accurate within $e$. Prove that a gap exceeding $2e$ between the largest and second-largest absolute effect protects the winner. Then make the winner swap under arbitrarily small error when the gap is zero. Explain why keeping every sign is a different requirement.
