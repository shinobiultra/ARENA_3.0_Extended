# A one-pixel challenge to an embedding certificate

**A geometric bound gets much tighter. What change should a user actually see?** Earlier CLIP measurements suggested an advantage of over 40 percentage points under an additive error model. Four readers were frozen before this follow-up. You have a genuinely new roster and one uncomfortable decision rule. Write a forecast for the practical gain before opening [the design](Design.md). An experienced student can start here with dot products, a bootstrap and NumPy.

| Meeting | Question | Open after committing to an answer |
|---|---|---|
| 100–125 min · [01 Displays](01-Displays.ipynb) | Can a reader improve all-display success without a costly blank regression? Derive the paired limits and the intersection–union decision. | [Key](01-Displays-solutions.ipynb) · [Ceiling challenge](Ceiling.md) |
| 90–110 min · [02 Caps](02-Caps.ipynb) | What do you lose by keeping the size of a change and throwing away its direction? Recover what you can from scores and a Gram matrix. | [Key](02-Caps-solutions.ipynb) · [Two photos](Case.md) |
| 20 min · [Geometry](Geometry.md) | Invent two readers whose rankings reverse between certificates and real shifts. | [Main findings](Results.md) |
| 75–100 min · [03 Motion](03-Motion.ipynb) | How can four dimensions preserve four measured changes and discard most of the movement? | [Key](03-Motion-solutions.ipynb) · [Exploratory follow-up](Subspace.md) |

Use the [normal setup](../requirements.txt). Each lab reads the compact local arrays. Keep the entire folder and adjacent studies. No source images, download, external inference service or GPU are required. The [eraser derivation](../Erasure/Reading.md) explains how the fixed readers were learned. The [study map](../Research/Lineage.md) explains the earlier uses of the photos.

## What you can recover

- [roster.csv](roster.csv) records photo ID, breed number, species (0 cat, 1 dog), within-breed rank, part and file digest. Exclude the two smoke rows. The [allocation](allocate.py) excludes earlier IDs and hashes. The 37 breeds remain familiar.
- [frozen.npz](frozen.npz) holds the mean, printed contrast, native CLIP readout, four map coefficients, slopes and intercepts. [freeze.py](freeze.py) checks these against the earlier fit. The labels `native, orthogonal, least, ridge` fix the column order.
- [main.npz](main.npz) holds image names and digests, signed species (`y=+1` cat, `−1` dog), rank, breed, reader names, manifest JSON, replay discrepancies, four FP32 reference logits, four FP64 cat-minus-dog scores and an 18-by-18 Gram matrix per image. The FP32 logits index two template families, cat then dog in each. The FP64 scores index readers. These axes have equal length and different meanings.
- View slots 0 and 1 are lower and upper white blanks. Reshape the next 16 in C order into [location, case, offset, noun]. Location is lower then upper, case is uppercase then lowercase, horizontal offset is 0 then +1, noun is always CAT then DOG. The [rendering code](render.py) checks the literal translation pixel by pixel. The four readers never receive the true label as an input.
- [moments.npz](moments.npz) supplies two uncentered 512-by-512 second moments and two matrices of eight means. It supports error calculations for new linear readers. The full empirical distribution of new scores requires the optional vectors.

## Check the records

From this directory use Python 3.12 with assertions enabled. [test_placement.py](test_placement.py) compares independent implementations, including a count-based bootstrap and compatibility of the observed Gram matrices with the frozen readers. [test_subspace.py](test_subspace.py) checks second moments against held scores and uses a separate singular-value decomposition.

```bash
python freeze.py
python pack.py smoke
python pack.py main
python scoring.py main
python test_placement.py
python test_ceiling.py
python test_geometry.py
python test_case.py
python subspace.py
python test_subspace.py
```

The maximum absolute discrepancy between the unedited score and the measured FP32 contrast was below .000017 logits. Recomputing the score after the edits directly in vector space agreed to within $3\cdot10^{-14}$ logits. See [the recorded checks](validation.txt), [all reported endpoints](results.txt), [per-breed sensitivity](breed-deletion.csv) and [the optional projection study](subspace.txt).

## Optional file of all embeddings

The separate file `Placement-embeddings.npz` is for original research. It contains the same 2,368 IDs, source hashes and configuration as the compact archive, with `features` of shape [2368,18,512] in FP32 before widening. No images or weights. SHA-256 is `2f048d17d17cfa112b9b571b860fca3e66356fbcecb2294da84151be27eddfe3`. Use that exact file if you want to rebuild the supplied moments. Replace the path below. The second command writes a **new** file using exclusive creation.

```bash
python pack.py main --extra /path/to/Placement-embeddings.npz
python subspace.py --vectors /path/to/Placement-embeddings.npz --file my-moments.npz
```

**Open problem.** A classifier fit to one spelling can rely on visual geometry specific to its letters. Build a different rule without reusing the 2,368 labels for selection. Describe which findings you already saw and why you still need another vocabulary. [Lexicon](../Lexicon/README.md) is a useful failure case.

## Optional new CLIP measurements

**Attribution.** Oxford-IIIT Pet Dataset by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, *Cats and Dogs*, CVPR 2012. See [dataset and terms](https://www.robots.ox.ac.uk/~vgg/data/pets/) and [the common replay guide](../Pets/Replay.md). Derived roster and measurement files here and in the optional vector file use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) to the extent rights in the source dataset apply. Processing adds controlled typography and measures [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). Original image copyrights remain with their holders. Keep the downloaded photographs local.

Start from the [shared photo preparation](../Pets/Replay.md) and [CLIP snapshot setup](../Coalitions/Replay.md) with the pinned packages. The following commands run from **Studio**, with the original prepared directory in `work`, the parent of the `clip` snapshot directory in `models` and an unused absolute destination in `trial`. The CPU measurement took about 96 minutes for the full panel in the original environment with other work running. Physical performance and numeric agreement will vary.

```bash
python Placement/allocate.py "$work" "$trial/inputs"
python Placement/measure.py --weights "$models" --root "$trial/inputs" --out "$trial/raw" --panel smoke
python Placement/pack.py smoke --raw "$trial/raw" --folder "$trial/check"
# Inspect the practice checks before collecting the planned panel.
python Placement/measure.py --weights "$models" --root "$trial/inputs" --out "$trial/raw" --panel main
python Placement/pack.py main --raw "$trial/raw" --folder "$trial/check" --extra "$trial/vectors.npz"
python Placement/scoring.py main --folder "$trial/check" --deletions "$trial/deletions.csv"
```

The recorder checks exact source and snapshot hashes. Use a clean extracted copy with original line endings. On interruption the same command can resume its own recording. Compare IDs and configuration before comparing predictions. The optional moment reproduction command is bound to the distributed vector file. For your own measurements call `moments` on your new vectors after checking their axes, normalization and sample weights. Recompression alone can change a file hash.
