# Rebuild a real last block and test a gradient explanation

**Take this route after [Zero 05](../Zero/05-Attention.ipynb) and [Vision 01](../Vision/01-Ink.ipynb).** Start with the activations recorded just before the last image block of CLIP. You can edit any token, recompute the output, choose your own loss and inspect its gradient. You also have eight familiar photographs in four conditions, represented as arrays of intermediate activations. The three notebooks require [one local setup step](#prepare-the-block) with the pinned checkpoint. They run offline on CPU without photos. Without a checkpoint, work through [the donor comparison](Donors.md) or [the rounding exercise](Rounding.md) using the supplied measurements.

A scene with a printed word has two sources of evidence. A blank rectangle changes the word, the ink and the texture. A scrambled version preserves the quantity of ink and changes its arrangement. Take a bet on which operations will look important under **both** comparisons. After finishing, price a design where collecting one whole scene costs more than thousands of exact patches.

| Sitting | Task | Exit test |
|---|---|---|
| 80–100 min | [01 · Block](01-Block.ipynb) · [key](01-Block-solutions.ipynb) | Implement the readout, check every logit, reverse the attention calculation and cross four sources. |
| 15 min | [The other donor](Donors.md) | Compute all nine key and value combinations. Obtain a sharp error bound for an additive explanation. |
| 75–95 min | [02 · Sites](02-Sites.ipynb) · [key](02-Sites-solutions.ipynb) | Compare a local derivative, 400 single-site interventions and two path integrals. Prove a lower bound before ranking methods. |
| 12 min | [A precision stress test](Rounding.md) | Predict which sign changes are mathematically impossible. Compare BF16 computation and BF16 storage of the final result. |
| 90–115 min | [03 · Extensions](03-Extensions.ipynb) · [key](03-Extensions-solutions.ipynb) | Reprice an exact seven-token experiment using a continuous extension, then prove why every corner and the entire diagonal can leave individual prices undetermined. |

If you have 20 minutes, try the last challenge in 03 on paper. Use the same trap to question a paper comparing two equally complete attribution methods. For an oral exam, use [the results](Results.md) and ask a partner to hide all but the first column of each table.

## What exactly can I run?

Use the [ordinary environment](../requirements.txt). The saved [inputs](inputs.npz) are 32 arrays of 50 residual vectors, one array for each photograph and display condition. The last 50-token residual tensor already has information from other positions and spatial embeddings. Text vectors and full-model checks come from [the neighboring tape](../Vision/tape.npz). The checkpoint parameters are separate.

## Prepare the block

Use a local copy of [OpenAI CLIP ViT-B/32 at the recorded revision](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). From **ARENA-V**, replace the example path with the path to its **pytorch_model.bin** and run this command once.

```bash
python Studio/Microscope/extract.py --checkpoint /path/to/pytorch_model.bin
```

[The extractor](extract.py) checks the source file’s SHA-256 before loading tensors on CPU. It then writes **Studio/Microscope/block.npz** with the recorded inputs and 7,482,624 parameters from the final image transformer block, final normalization and image projection. It uses no network, images or additional packages. If the file already exists, you can start the notebooks immediately. To compare a second extraction, supply a new filename with `--out`. Keep the generated block local.

From **Studio/Microscope**, run `python test_block.py` to compare the prepared block with the full-model measurements. If the checkpoint revision differs, check the source filename and revision before trying again. For earlier-layer edits or new photos you need the full model.

## Check the reconstruction

- [block.py](block.py) supplies tested reference functions. Default arithmetic is float64 on CPU. Eager autograd can follow arbitrary continuous edits of `cut`. We retain LayerNorm biases, QuickGELU, full projections and normalized output. Keep the module out of sight during the first implementation.
- `python test_block.py` compares the reconstructed block with full-model records, actual masks, finite differences and a direct combinatorial allocation. `python test_donors.py` tests the ink comparison. `python test_freestanding.py` implements an independent NumPy check with an analytic reverse pass and 5,040 joining orders per scene.
- `python analyse.py` prints the [50-site comparison](report.txt). `python game.py` prints the [seven-player calculation](game.txt). `python figure.py` redraws the figure in place. Use one BLAS thread for the independent check on a laptop. All exercises use the same local tensors.
- For an optional **full image replay**, install [Vision replay requirements](../Vision/replay-requirements.txt) and use `python extract.py --weights /path/to/clip --out replay.npz`. Inputs and preprocessing match [Vision](../Vision/README.md). [The extraction script](extract.py) verifies the pinned binary and compares the full image features before writing a fresh archive. Check arrays rather than compressed-file bytes on replay. The lab stores a parameter in FP16 only when conversion to FP16 and back preserves every FP32 value. Residuals and normalization parameters are FP32. Widening them cannot restore earlier computation.

**Provenance.** The model slice derives from [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). See the [model card](https://huggingface.co/openai/clip-vit-base-patch32/blob/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/README.md) and [OpenAI repository license notice](CLIP-LICENSE.txt) from [the source repository](https://github.com/openai/CLIP/blob/main/LICENSE). External materials retain their own terms.

## Paper meeting · choose the target first

1. **Eight minutes.** Read the derivation in [Nanda’s attribution patching post](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching). Identify the function, expansion point and activation difference. Change the expansion point to the other endpoint. Which sign must change if you still mean the same intervention? Calculate both rules on $f(z)=z^2$ between 0 and 1. Gradients along the forward displacement give 0 and 2, the forward difference is 1, and expanding the reverse edit at 1 gives −2.
2. **Twelve minutes.** Read [Syed et al.](https://arxiv.org/abs/2310.10348) and find the scoring unit. Is replacing a whole token here the same question as isolating one outgoing edge? Give a computation in which a token sends two opposite writes. Decide which budget is better for covering causal routes, a list of positions or a list of edges. State one condition that makes them interchangeable.
3. **Fifteen minutes.** Look up the two sources of false negatives in [Kramár et al., AtP*](https://arxiv.org/abs/2403.00745). Draw separate signatures for saturation and cancellation. A saturated softmax gives a tiny gradient despite a large finite route change. Two downstream routes can have large and opposite local effects. If you observe the same near-zero number from either, which additional experiment separates them? One option is exact recomputation of attention weights paired with a downstream route ablation. Our local score comparison does not implement the complete AtP* procedure.
4. **Twenty minutes.** Read [Sundararajan et al.](https://proceedings.mlr.press/v70/sundararajan17a.html) on integrated gradients. Then compare [Hanna et al.](https://arxiv.org/abs/2403.17806) on faithfulness. Name the chosen baseline, which variables move along the integral, what gets held fixed at evaluation and what kind of evidence would count as successful recovery. The present integral changes internal residuals. Every single-site score is measured independently. Identical endpoint performance under different component sets can conceal different failures on individual scenes.
5. **Return in a week.** Derive the seven-player allocation from scratch. Show why a change to the interpolation that preserves all observed scores can change the attribution. After a month, take one method to [Lexicon](../Lexicon/README.md) and propose a new panel where the decision between methods would matter. Specify a baseline, compute cost, exact held comparison and expected failure pattern.
