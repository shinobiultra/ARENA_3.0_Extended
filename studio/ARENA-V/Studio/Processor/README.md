# Where did the marked pixel go?

[Exercise](01-Trace.ipynb) · [Worked solution](01-Trace-solutions.ipynb) · [Studio environment](../requirements.txt)

**90–125 minutes on CPU.** You want to patch the token for a printed sign. The nearest grid center identifies one spot. A tiny change across a boundary can alter the entire intervention. Before running the lab, predict how many image tokens a 7 × 7 mark can touch after resizing. Then predict how many internal vectors must change.

![A 7 by 7 edit. After bicubic resize, the changed pixels cross both boundaries at coordinate 56. Four groups contain 89, 9, 8 and 1 changed pixels.](map.png)

The orange outline is the source mask resized by nearest neighbor. The colored pixels are where the actual RGB pair differs after resizing. The two maps give different answers. Even bicubic resizing of a binary mask misses three groups here. A signed interpolation weight can register against a midtone background while its effect on a black background is clipped away.

## Run the investigation

Start a fresh kernel with the standard Studio dependencies. Everything in the notebook runs offline. [Zero 01](../Zero/01-Tensors.ipynb) and [Zero 05](../Zero/05-Attention.ipynb) cover the tensor and attention prerequisites. Try the lab after 12.3 in the [Atlas](../Atlas/README.md), then take the checks into 12.2, 12.4 and 12.7.

| Pass | Time | Hand in |
|---|---|---|
| 1–2 · Raster | 20–25 min | A resize matrix, the backward map for crop → resize → pad, and an explanation of how two changed inputs can cancel. |
| 3–4 · Coordinates | 25–35 min | Rebuild every stored float. Locate the same edit in packed rows, window order and a two-image prompt. Catch a one-position shift that passes a visual-token check. |
| 5–6 · Mixing | 25–35 min | Isolate packed images even in backward. Exhibit a merger where only the group with a single changed pixel matters, then spread that effect to the full image. |
| 7 · Controls | 20–30 min | Chart paired object and letter margins. Distinguish fewer visible strokes from a larger averaging denominator. Explain how a control with exactly matched pixel changes can still reveal the answer. |

## Which measurements are real?

**Measured.** [reference.npz](reference.npz) contains numeric outputs for four original stills in [tiles.py](tiles.py). We ran the slow Hugging Face `Qwen2VLImageProcessor` in Transformers 4.57.3, configured for Qwen2.5-VL-3B-Instruct, with Pillow 13.0.0. Each single-image run matched its rows in the batch. We also called the installed vision model’s window-index method on a namespace containing only the required geometry. Its nonempty window boundaries count **fine rows**. The first pair yields a 112 × 168 raster with 96 fine rows per image, grouped into 24 visual positions. Each row has 1,176 entries because a still frame is repeated along the temporal axis.

**Constructed.** The crop, padding, bilinear backward, prompt fragment, attention calculations, linear merger and letter reader are teaching controls. The measured stills use bicubic resizing without center cropping or letterboxing. The prompt uses the configured special token IDs and invented surrounding tokens. We ran no tokenizer, model weights, generation or human reading study. The linear reader deliberately samples the changed corner. Its purpose is to refute a general claim about support. It provides no estimate of typical model behavior.

**Optional checks.** From this directory, `python -m unittest -v test_trace` inverts the stored normalization, paints each patch independently, checks the corner counts, derives window order by sorting, and tests the control edits. `python diagram.py` rebuilds the illustration. Both run with the normal environment.

To replay the upstream calls, add `transformers==4.57.3` to a separate copy of the Studio environment and run `python reference.py`. The script sets the library to offline mode and compares all four arrays exactly. It uses no remote code or model downloads. To audit the configuration too, save the original [preprocessor_config.json](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/66285546d2b821cf421d4f5eb2576359d3770cd3/preprocessor_config.json) and [config.json](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json) in a local directory. Run `python reference.py --configs /path/to/directory`. [The script](reference.py) verifies both SHA-256 digests before reading their fields. Another backend, version or resize policy deserves a new comparison.

## Read the code like a researcher

1. Read “Naive Dynamic Resolution” in [Qwen2-VL](https://arxiv.org/abs/2409.12191). Predict the image-position count at 224² and 448² before opening the [resize rule](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L54-L82), [patch layout](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py#L270-L297) and [placeholder expansion](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py#L172-L180). Which changes with the release config?
2. Pair the [Qwen2.5-VL report](https://arxiv.org/abs/2502.13923) with the [window permutation and inverse](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L365-L464). Draw the tensor axes at the input and output of the merger. A hook on its output precedes restoration to raster order.
3. Read [NaViT §2.1](https://arxiv.org/abs/2307.06304). Which invariance would you require for two images batched as separate examples? Which invariance should fail when a language decoder is asked to compare the two?

**Revisit in a week.** Draft a test for a small frozen model using [Precision](../Precision/01-Budget.ipynb) for memory accounting and [Transfer](../Transfer/Design.md) for paired image controls. Freeze the processor, prompt, answer scoring rule and edit roster. Test the actual token spans on the first and last visual patch. Compare a native image, a filtered image at matched processed dimensions and a larger neutral canvas. Log the changed raster, layer-wise activations and signed answer margins separately. A difference at the first two stages motivates a causal intervention at the third. It cannot establish the mechanism on its own.
