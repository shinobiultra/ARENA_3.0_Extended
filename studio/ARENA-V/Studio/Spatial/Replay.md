# Replay the conditioning experiment

[Local design](Design.md) · [Stimulus renderer](scenes.py) · [Measurement](record.py) · [Scoring](analysis.py) · [Asset manifest](weights.sha256)

The worksheets and precomputed readout need no checkpoint. Below is a different exercise. Can you run the instrument from scratch, verify its conventions, and separate a change of arithmetic from a change of behavior?

## 1 · Inputs

Use a fresh Python 3.12 environment with the [Studio dependencies](../requirements.txt). For measurement also install the following. The versions are those used here. On the measurement machine PyTorch was 2.16.0+cpu. For a separate local GPU reproduction, first confirm that the matching CUDA build on your system supports the device. Keep optional model dependencies separate if another project needs newer packages.

```bash
python -m pip install diffusers==0.36.0 transformers==4.57.3 safetensors==0.8.0 huggingface_hub==0.36.2 tokenizers==0.22.2
```

From this directory, review the [model card and CreativeML Open RAIL-M license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14). If using the Hub, the snippet below downloads only the eleven listed files to an empty local folder. Equivalent local copies at the same revision are sufficient. Keep the weights separate from the course. The recorder verifies all file digests before loading. This measurement requires about 2.14 GB of input files, plus any local cache. No pickle files, personal data or custom model code are requested.

```python
from pathlib import Path
from huggingface_hub import snapshot_download
files = [line.split()[1] for line in Path('weights.sha256').read_text().splitlines()]
snapshot_download(
    repo_id='stable-diffusion-v1-5/stable-diffusion-v1-5',
    revision='451f4fe16113bff5a5d2269ed5ad43b0592e9a14',
    allow_patterns=files, local_dir='weights-sd15'
)
```

## 2 · Smoke before scale

Use one writer per output directory. Directory paths below are examples. The external model files and the raw records can live anywhere. The committed analyses use specific source hashes. A newline conversion also changes those hashes. Keep the distributed files intact and start a different experiment for modifications.

```bash
python test_analysis.py
python record.py --weights weights-sd15 --out run-a --panel smoke
python record.py --weights weights-sd15 --out run-a --panel test
python analysis.py --collect run-a --data replay-a.npz
python analysis.py --data replay-a.npz
```

Running a second time with the same manifest skips complete rows. The collector requires all 64 test records plus a separate valid smoke, retains only test scores and refuses to replace an existing packed file. It checks row shapes, finite values, seeds, token equality across records, layout correspondence, source hashes and the permutation diagnostic. Keep the packed file **outside** the run folder. For a new environment record the OS, processor, package lock, attention backend and timing in your notebook. Matching the included hashes establishes file identity only. A different hardware or kernel build need not give bit-identical scores.

The two trials here are **smoke** and **test**. For a CUDA comparison append `--device cuda` to **both** recording commands, using a fresh output directory and packed filename. The recorder uses batch one, FP32 model arithmetic, double precision for residual squares and reduction, and no gradients. It reports peak bytes allocated and reserved on CUDA. A nominal 24 GB card should have room for the component parameter arrays at these sizes. Temporary copies, libraries, other processes and memory peaks require measurement. Keep the smoke result and profile before committing to the panel. This path was developed on CPU.

## 3 · Why these checks?

- **Text.** The CLIP tokenizer produces six sequences. For each of the two first colors, the two position orders differ at indices 6 and 13, with IDs 1823 and 1155 interchanged. Before the first changed token, a causal attention mask predicts identical states. The code checks this and pools no states. It passes the entire 77-row conditional matrix to the U-Net. Unchanged token IDs later in the caption may differ as vectors.
- **Latent.** The posterior mode removes VAE sampling noise. The legacy configuration omits an explicit latent scaling factor and prediction type. We use the SD v1.5 conventions 0.18215 and epsilon prediction, checking the loaded defaults. Changing either of them can silently redefine the experiment. No latent is decoded.
- **Schedule.** The original configuration names PNDM. We need the forward Gaussian corruption only. A NumPy float64 cumulative product supplies the coefficient for the recorder. The independently implemented DDPM scheduler check tests the same forward marginals for the scaled-linear beta schedule. It does not validate any reverse sampler.
- **Permutation.** For the first mixed-color input on each layout, one extra call reverses every contextual text row. We record maximum absolute prediction error and absolute MSE change. The .001 threshold concerns the full output tensor. The much smaller $10^{-6}$ near-zero window is a sensitivity diagnostic on scalar contrasts. It supplies no certified bound. Preserve strict signs and repeat borderline cases at a second precision in a separately labeled analysis.
- **Budget.** 64 × (16 contextual + 4 same color + 8 low time + 1 reversal) = 1,856 U-Net calls, plus the 29-call smoke, 260 VAE encodings including smoke and a batch of six text encodings whenever the models are loaded. The smoke and test commands load separately by default.

## 4 · Read one row of the archive

```python
import numpy as np
from analysis import check, decompose
with np.load('replay-a.npz', allow_pickle=False) as d:
    check(d)
    s = np.diagonal(d['grid'], axis1=-2, axis2=-1)
    first = decompose(s)['margin'][0]
    print(d['seed'][0], first)
```

Indices 0 and 1 map to +1 and −1 throughout. The last two grid axes are source directions for the two literal rows jointly and for the remaining rows jointly. The diagonal yields shape [64, 2 images, 2 first colors, 2 first positions]. The lower-time array already has this shape. The same-color array uses actual color then caption color. A two-by-two margin table after the reduction has images down the rows and directions mentioned first across columns. A favorable average need not earn even one row with both margins positive.
