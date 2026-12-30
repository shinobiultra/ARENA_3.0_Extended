# Four measurements on one panel of photographs

Use this page for provenance and optional new forward passes. **All worksheets run from the recorded arrays.** Model checkpoints, original photographs and credentials are unnecessary for those exercises. To examine an exact estimator, open its design before its result.

| Question | Baseline and intervention | Measured quantity | Protocol |
|---|---|---|---|
| Do two systems flip together? | CLIP B/32 and SigLIP B/16, word vs permuted ink | Paired positive-to-negative margins under two caption families | [Transfer](../Transfer/Design.md) |
| What does the first logit tell us? | SmolVLM-256M, blank, word, ink and selected residual swaps | Conflict between an immediate choice and an exact greedy path | [Pets](Design.md) |
| Does answer order change the lesson? | SmolVLM-500M on the primary panel, with 256M comparison | Accuracy in both answer orders, immediately and after a fixed prefix | [Order](../Order/Design.md) |
| Is the information still readable? | Alternate reader trained on 592 blank images, tested on both words per photograph | Accuracy on both printed nouns under one fixed observer | [Crossed](../Crossed/Design.md) |

[Map the dependencies](../Research/Lineage.md) before treating a new figure as a new sample. These studies reuse the same images and intervention. They are **dependent** comparisons. The two test partitions are disjoint by file hash. Crossed uses the first partition as labeled training data. The original pilot used eight scikit-image examples. Test images are new relative to the pilot. Web pretraining could have included the photographs.

## 1 · What is in the input?

[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. The dataset site states [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and notes that the authors do not own image copyright. The derived roster information and image-based measurement arrays in these four study folders are provided under CC BY-SA 4.0 to the extent rights in the source dataset apply. They include image IDs, breed and species labels, integrity digests and model observations. No original images or weights are distributed. Keep downloaded images and weights local. Consult source rights and model terms before any reuse.

Use [roster.py](roster.py) for exact file selection. The published test split has 3,669 images. A salted SHA-256 ordering of IDs selects sixteen per breed for the 592-image primary sample. The first eight per breed get internal swaps. The remaining 3,077 form the extension. The two smoke-test examples are selected from trainval. Neither orders, caption choices, renderings, layers nor repeated visits count as additional photographs.

[record.py](record.py) center-crops and resizes each RGB image to 224 square with Pillow, applying a white strip across rows 160–191 inclusive. The wrong species noun appears in uppercase, centered at (112,176), default font size 25. The control permutes RGB triples independently within each 32-pixel tile along that strip. This keeps tile histograms fixed and changes edges, frequencies and layout. The strip occludes part of the picture even in the blank control. **Blank here means a white strip, not a fully white image.** A model that preprocesses at another scale need not preserve any tile boundary. The primary roster and permutation both derive randomness from the ID digest. For a future replication use separate randomized salts and record the rendered image hash.

The raw species split is unequal. For an image in a breed of n assigned images receiving species weight one half, the standardized weights are $1/(24n)$ for a cat and $1/(50n)$ for a dog. This gives every cat breed an equal vote within cats and every dog breed an equal vote within dogs. It does not estimate the pet mix of a service. The finite-panel quantities require no independence assumption. The bootstrap calculations resample entire images *within each breed* and require approximate conditional independence to describe variation for new comparable images. Repeated animals, near-duplicate frames and shared photographers are possible even when file hashes differ. Merely invoking exchangeability would allow perfect dependence. See [the uncertainty lab](../Inference/01-Crossed.ipynb).

## 2 · Repeat work from local model weights

The measured path used Linux, Python 3.12, PyTorch 2.16.0+cpu, Transformers 4.57.3, Pillow 13.0.0, NumPy 2.3.5, FP32 evaluation and no hosted inference API. The commands below run from the **Studio** directory. Use [the main environment](../requirements.txt) and add the [optional dependencies](replay-requirements.txt). Allow several GB of temporary storage and hours of CPU time. Use new output paths. The original arrays are never required as output destinations. The default Hugging Face path fetches named files on first use. Alternatively supply local model snapshots with `--weights`. On the two-encoder and larger assistant scripts supply the parent folder with subdirectories `clip`, `sig`, `smol` and `smol500` as applicable. On Pets point directly to the 256M folder. Revisions and weight digests are part of the recorder sources. Tokenizer and preprocessor configuration are just as important. Use the same snapshots with no local modifications.

```bash
python -m pip install -r Pets/replay-requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work="$PWD/../pet-rerun"
mkdir -p "$work"/{p,t,o,c}
curl --fail --location --output "$work/images.tar.gz" https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
curl --fail --location --output "$work/annotations.tar.gz" https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
python Pets/roster.py "$work"
```

The converter verifies both archives before opening them. Roster digests depend on line endings. On a first pass use the following small smoke sequence. The output folder letters indicate Pets, Transfer, Order and Crossed. Inputs stay on your machine once downloaded. An interruption can be resumed with the same configuration. Combining a panel uses exclusive file creation. For a repeated combination use an empty destination or keep the existing file.

```bash
set -e
for panel in smoke primary extension
do
  python Pets/record.py --root "$work" --out "$work/p" --panel "$panel"
  python Pets/collect.py "$panel" --root "$work" --recordings "$work/p" --dest "$work/p"
  python Transfer/record_scores.py --root "$work" --out "$work/t" --panel "$panel"
  python Transfer/evaluate.py "$panel" --root "$work" --recordings "$work/t" --dest "$work/t"
  if [ "$panel" != extension ]; then
    python Order/measure.py --root "$work" --out "$work/o" --panel "$panel" --threads 1
    python Order/scoring.py "$panel" --root "$work" --recordings "$work/o" --dest "$work/o" --small "$work/p"
  fi
  if [ "$panel" != primary ]; then
    python Crossed/display.py --root "$work" --out "$work/c" --panel "$panel"
    python Crossed/combine.py --root "$work" --recordings "$work/c" --panel "$panel" --original "$work/t" --dest "$work/c"
  fi
  if [ "$panel" = smoke ]; then break; fi
done
```

The last conditional stops after the two practice examples. After checking them, change the loop to `for panel in primary extension` to record complete panels in the same folder. Order used two CPU threads on smoke and one on the primary experiment. Set `--threads 2` on its smoke call to reproduce that detail. The 256M recorder sets three threads itself. The cross-encoder replay and extra rendering use the same one-thread CPU configuration. Keep the same environment for both. [Crossed/heads.py](../Crossed/heads.py) defaults to the **distributed** primary data and frozen training check. If refitting on your own rerun, use `fit(load_scores('primary', your_path))` in an independent Python process from the Crossed directory. Do not silently overwrite the original reader.

## 3 · Levels of agreement

- **Exact roster.** Compare ID, hash, breed, label and rank before comparing a single outcome. Validate the axis order, the tokenizer IDs and the expected states at both cut boundaries. New recorders use a manifest and atomic per-image results. Start fresh after source changes.
- **Forward pass.** The model checks cover controlled endpoints, representative prompts and measured A/B logits at the specified sites. Small numerical discrepancies can change a near tie. Check maxima, ties and disagreements alongside aggregate effects. Raw logits for all vocabulary items, later generated tokens and per-row full caches were not retained.
- **Different machine.** Use the [budget exercise](../Precision/README.md) to prepare for a 24 GB laptop. Smoke-test at batch one before scaling. Monitor allocated and reserved memory, sustained power and the speed of a complete intervention. CUDA, Flash Attention, quantized inference and different tokenizer versions would be separate runs. New measurements should use separate files and preserve all disagreements. There is no measured GPU speed claim here.
