# The eight-word data and controls

The [decision](Design.md) and [second decision](TransferPlan.md) describe the two analyses. Exact scoring code, receipts, scores, group outputs and key diagnostics are local. Images and checkpoint weights are separate. A local file digest detects a mismatched copy. It does not show that the underlying experiment was designed well.

## Verify the supplied arrays offline

Run from the Lexicon directory with the [Studio environment](../requirements.txt). Keep assertions enabled.

```bash
python guard.py
python guard.py --panel main
python test_guard.py
python test_audit8.py
python audit8.py
python bank.py
python bank.py --panel main
python test_grade.py
python test_contrast.py
python grade.py
python contrast.py
```

With `--save` the two scoring programs also write their CSV summaries to this folder. Use a copy if you edit these tables. The binary arrays open with `np.load(..., allow_pickle=False)`.

| File | Meaning and axes |
|---|---|
| [practice](practice.npz) · [main](main.npz) | 2 and 224 records. Scores have shape [photo, arm, 8192]. Arm 0 is the assigned contrast. Arm 1 is CAT vs DOG. Uniform order over masks with head 0 as the least significant bit. [The parent study](../Coalitions/Replay.md) documents the full masked calculation. |
| [grid practice](grid-practice.npz) · [grid](grid-main.npz) | 2 and 112 records. Scores have shape [photo, method, visible word, incoming word, scored caption]. Each entry averages the two prompt families. Methods in order are Actual, Fitted, Line, Rotated names, Reverse. Natural scores have axes [photo, visible word, scored caption]. Use [bank.py](bank.py) for the selection, fit, intervention and checks. |
| [decisions](decisions.csv) · [pairs](pairs.csv) | Each decision retains the original test index. `truth` here is an index among the eight retained classes, while `true` in the arrays is the original CIFAR index among ten. The positive and negative fields identify the assigned new contrast, even on an old-arm decision. The old contrast itself is always CAT minus DOG. `failed` counts nonpositive slacks, apart from the size criterion. `first` and `second` in pairs are pass counts by actual class. |
| [roles](byrole.csv) · [transitions](transitions.csv) · [photos](photos.csv) | Per-method summaries for all three roles, then two slices of the neither-matches condition. Positive gains move the scored contrast toward the incoming word. A caption position names a candidate, even if its noun is absent from the source image. |

**Experiment 1.** Each arm has two real endpoint references and one independent hybrid at mask 5,541. The first six absolute errors interleave the caption score and a separate frozen observer. Only the caption outcome enters this study. The seventh checks an unnormalized additive readout before the MLP on every mask. The eighth checks the output projection for the group. The displacement vector is earlier-word heads minus later-word heads at the last class token. Its post-projection version multiplies by the corresponding 128 columns. The observer was fitted for cats and dogs in [Crossed](../Crossed/README.md). It serves as a software check only here. The offline guard can check that all measured displacements admit one common linear map. It cannot certify the original weights.

**Experiment 2.** On the original assignment retest the two natural endpoint contrasts and both exact group-swap contrasts, masks 288 and 7,903. Recover the signed 128-dimensional displacement. Compare every self-swap with the original caption scores. On every image change automobile to airplane with both the measured swap and the fitted addition via a real forward hook, then compare the eight caption logits with the vectorized calculation. These tests do not independently verify every score. The CIFAR practice images are a frog and a truck, tested on an unrelated pair. Their fitted projections exercise code paths only.

## Optional new forward passes

Use [the vision replay instructions](../Coalitions/Replay.md#optional-new-forward-passes) for the six CLIP files and the [pinned revisions](../Coalitions/assets.sha256). The required parent folder holds a `clip` directory. Keep the existing Crossed observer with the release. The recorded CPU runs used transformers 4.57.3, the Pillow and PyTorch versions in the array receipt, and one numerical thread. Model and image data for this experiment are distinct from those needed for the SmolVLM panels. No Pets image archive is needed.

Download the **CIFAR-10 binary version** from [Krizhevsky, Nair and Hinton's dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). Use `cifar-10-binary.tar.gz` without unzipping. This is the 32×32 CIFAR-10 collection, described in [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf). [The reader](roster8.py) requires SHA-256 `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`. It checks the named binary members without parsing Python objects. Consult original model and dataset terms. No rights or validation of the scene labels are implied by this analysis.

From this directory use new empty paths. First run the practice measurements. The original smoke run of the second script stopped before writing a row when I passed all eight labels to a two-word rendering check. I corrected the caller to render in pairs and check each strip again with a different partner. Both smoke rows then passed. This left the original two-word recording procedure unchanged.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work="$PWD/../../lexicon-rerun"
models="$PWD/../../models"
cifar="$PWD/../../cifar-10-binary.tar.gz"
for step in practice main
do
    python measure8.py --archive "$cifar" --weights "$models" --out "$work" --panel "$step"
    python guard.py --folder "$work" --archive "$cifar" --tokenizer "$models/clip" --panel "$step"
    python bank.py --archive "$cifar" --weights "$models" --out "$work" --panel "$step"
done
```

The guard checks for the exact software and file configuration recorded at practice. An intentional platform change needs an independent verification of the new configuration and compatible tokenizer and a separate comparison against the archived outputs. The guard deliberately rejects a new receipt by default. Keep the original data and registrations intact. In a **separate copy** of the Studio folder, place the four rerun arrays in Lexicon and run all checks. For an extension on 24 GB, time one photo before budgeting. The original forward path uses 512-mask tiles. Each photo has 8,192 combinations per arm, and only the final slice of the network repeats at that scale. Allocation, speed and numerical agreement on CUDA remain unmeasured.

**Reproduction boundary.** The notebook calculations reuse local arrays. A hardware replay measures computational stability. A new roster, typeface or checkpoint tests generalization. Keep these questions separate.
