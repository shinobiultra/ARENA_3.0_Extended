# If the printed word disappears from the average, can the model still read it?

A dog photo carries CAT in one version and DOG in another. Removing the average difference between those two kinds of display is an appealing repair. Decide what would convince you that the intended property had changed. Should the intervention equalize means, make the word hard to read, let the animal win despite the word, or protect that answer under small measurement errors?

Start with [Atlas 11.4](../Atlas/Handbook.md#11-4-first) for a four-point example and [the visual panel](../VisualSAE/README.md) for its experimental counterpart. Read [the initial forecast](Design.md) before [the paper exercise](Reading.md).

## Two practicals

1. **[01 · Centroids](01-Centroids.ipynb) · [key](01-Centroids-solutions.ipynb) · 100–130 minutes.** Derive a minimum-distortion map. Test an orthogonal rival, an intentionally constant classifier, a second nonlinear signal and an edit conditional on training labels. [Two tests after matching the means](TwoTests.md) give a ten-minute transfer challenge with a different statistical loss.
2. **[02 · Radius](02-Radius.ipynb) · [key](02-Radius-solutions.ipynb) · 90–115 minutes.** Keep the same equality while changing the objective. Compare exact feature-space robustness under a ball and a spherical cap. Run [the declared selection](Ridge.md), then read [the diagnosis](Limits.md).
3. **After a month.** Give an oral answer to the last question in [the paper exercise](Reading.md) without notes. Distinguish loss, label, exposure, observer and possible inputs.

**Challenge a control.** The [fifth refusal lab](../Refusal/05-Controls.ipynb) returns to these same vectors. Compare isotropic directions, unrestricted label swaps and within-breed balance. Which control should fail for purely geometric reasons?

**Test on new photos.** Decide whether a smaller slope should protect a reader when actual letters move one pixel. Use [the controlled typography study](../Placement/README.md) and its two blank controls.

## One screen of data instructions

Use the [Studio environment](../requirements.txt). These CPU calculations use NumPy and the existing [panel loader](../VisualSAE/panel.py). All 3,077 photographs and their two printed presentations had been analyzed before this question was posed. Our 1,776 fitting, 444 calibration and 857 evaluation photos have disjoint source hashes. This split controls the fit and threshold choice in this reanalysis. It provides no independent replication of the CLIP study. Compute a separate balanced mean in each part. Give species equal mass, then breeds within species, then photos within breed. Include both displays of each photograph. A percentage need not equal a fraction with denominator 857.

Read the script after you have tried the derivation. Running the following from this folder leaves the supplied files intact.

```bash
python replay.py
python robustness.py
python test_replay.py\npython ridge.py\npython test_ridge.py
```

- [replay.py](replay.py) reproduces the [six-row table](observed.csv). Cost is mean squared movement of the two printed vectors on the fitting photos. `fit_gap` and `fit_renorm` are norms of differences of printed-word centroids before and after a second normalization. `fit_cat` and `fit_dog` are differences of mean scores between printed words within each true species. `threshold` is a calibration cutoff on squared norm. A polarity of +1 predicts CAT at or above the cutoff. The unedited unit vectors receive an always-CAT control because every exact norm is one.
- The other table fields use evaluation photos. `blank` and `both` score species on the blank strip or on both printed versions. `pooled`, `cat_gap` and `dog_gap` are signed CAT-minus-DOG display effects in logits, `movement` is the mean distance between the edited displays within a photo and `norm_acc` reads the printed word from squared norm. The last two species-specific accuracies score both versions. Ties in the animal decision count against success.
- [robustness.py](robustness.py) computes the [complete grid](radii.csv) of ten assumed radii across four readers. Either script accepts `--save my-new-file.csv` for a separate output. [Numerical checks](test_replay.py) compare QR with direct covariance solutions, check both erasures and the strict boundary convention, and reconstruct the two tables. They use no network. Use a single BLAS thread for a quick replay if needed. Run `python figure.py --out my-figure.png` for a fresh plot using Matplotlib.
- The numerical condition number of the fitting covariance is about $1.21\times10^8$. Work in FP64 for the solves. We use a QR factor of weighted centered data, whose condition number is about 11,002. Widening recorded values does not reconstruct the original full-precision model features.

**Provenance.** The calculations use normalized 512-dimensional [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) image vectors from [Transfer](../Transfer/README.md) and [Crossed](../Crossed/README.md). Their combined source is [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. The derived image measurements carry [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) to the extent dataset rights apply. Changes include the previous normalization and regrouping, affine transformations, new readouts and weighted summaries. For source restrictions, split details and audit checks see [VisualSAE](../VisualSAE/README.md) and [the common panel guide](../Pets/Replay.md).
