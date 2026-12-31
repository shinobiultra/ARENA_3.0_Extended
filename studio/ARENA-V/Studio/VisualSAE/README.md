# Visual SAE · Does the model read a word with two features?

A photograph of a dog appears twice, once labeled CAT, once labeled DOG. A frozen CLIP model usually follows the word. What would count as finding a mechanism for that behavior? Suppose two entries in a sparse code could explain most of the average change when the word changes. Would you expect swapping those same entries to flip the decision?

**Write a probability first.** Bet on the fraction of photographs where a pair selected on other scenes will get both decisions right, taking the printed word as the target. Then write a second forecast for the fraction of the average score change that pair will explain. Draw two examples on a number line to check your intuition.

| Work here | Time | Bring to a meeting |
|---|---:|---|
| [Plan written before fitting](Design.md) | 10 min | A diagram separating the photo, encoder, SAE, retained error and caption decision |
| [01 · Signs](01-Signs.ipynb) · [key](01-Signs-solutions.ipynb) | 90–115 min | A manual TopK backward pass checked by autograd, a real checkpoint replay, a calibrated feature swap and a counterexample to a tempting inference |
| [02 · One axis](02-Axis.ipynb) · [key](02-Axis-solutions.ipynb) | 85–105 min | A closed-form rival, independent eigenvalue tests, a dense control and a comparison across all eight fits |
| Optional exercise 7 of 02 | 20–30 min | A two-stage variance calculation for repeated calibration and a subgroup audit |
| [Results](Results.md) · [paper clinic](Reading.md) | 30 min plus reading | A six-sentence referee report and a falsifiable proposal on unseen data |

If you have 30 minutes, derive and test the gradients in 01. If you have an hour and know the SAE basics, derive the reviewer’s control in 02. [Features](../Features/README.md) supplies a synthetic setting with known truth, [Transfer](../Transfer/Results.md) the frozen image encoders and [Crossed](../Crossed/Results.md) the two-label controls. In Transfer the misleading word flipped 97.62% of weighted CLIP decisions relative to scrambled ink. Joint flips with SigLIP reached 76.80%, close to 76.82% under random pairing within breed. Crossed already reports that CLIP follows both printed words on 98.12% by weight of the full extension panel. Its center-based species reader raises paired species accuracy from 1.88% to 68.98% but misses its planned target. The experiment here asks about a **newly trained decomposition** of those same features. The underlying photographs and their behavior are known.

## Run locally

Use Python 3.12 and the [Studio environment](../requirements.txt). Open either notebook here in a fresh kernel. Replace each `raise NotImplementedError` and run the test below it. The saved training runs make the exercises fully offline. For low-memory machines launch Jupyter with the thread limits below. No GPU is necessary.

Run from this directory. The first two commands after the environment setup are read-only checks. The final two rebuild the post hoc tables and figure in place.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python test_card.py
python scorecards.py
python selection.py --save
python figure.py
```

For an optional refit, use an empty output directory. The following commands leave the supplied measurements in place.

```bash
python fit.py --out ../sae-rerun
python scorecards.py --folder ../sae-rerun
```

The eight fits together took about 170 CPU seconds on one thread here, with PyTorch 2.16.0+cpu and NumPy 2.3.5. Hardware speed and numerical paths vary. TopK support changes can amplify tiny differences. The exact tables refer to the supplied recordings. Keep `Design.md`, `panel.py` and `fit.py` byte-for-byte unchanged in this directory, including line endings. Their hashes are stored in the measurements. For experiments, copy the folder beside this one, keep the parent archives fixed and create a fresh plan, recording directory and version pins.

## What is saved

- [panel.py](panel.py) joins the **extension** archives from Transfer and Crossed by verified ID and source digest. It uses species labels to reorder the original wrong/right displays. The SAE loss itself receives only embeddings. It requires the neighboring folders to stay in place.
- [fit.py](fit.py) trains the added SAEs. Each file in `measurements` holds loss by epoch, sparse indices and FP32 activations for 444 calibration then 857 evaluation photos with four displays apiece, score projections of all 1,024 decoder atoms, two selected full atoms in original units, squared norm and score of each residual, and run metadata. The first run at $k=8$ also contains the full encoder, bias and effective unit decoder. Recovering other full dictionaries requires a refit.
- [scorecards.py](scorecards.py) recomputes [all eight fits](fits.csv) and [three controls](controls.csv). Pass `--save` only if you intend to replace those two tables. [figure.py](figure.py) also writes the [budget curves](budget.csv). [selection.py](selection.py) regenerates [all winning sets](pairs.csv) in a calibration bootstrap and the [variance decomposition](selection.csv).
- [test_card.py](test_card.py) checks score conservation, measurement parity, shuffled assignments, numerical optima, synthetic edge cases, the saved tables and an exact finite resampling example.

**Data and attribution.** These measurements derive from [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. The derived image measurements here carry [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) to the extent dataset rights apply. See [the panel guide](../Pets/Replay.md) for image copyright caveats, model terms and provenance. The modifications are normalization, regrouping, sparse encoding, intervention and statistical analysis. No source photographs or CLIP weights are included here. The data are recorded outputs of [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). No CLIP inference or image access is needed to reproduce this study.
