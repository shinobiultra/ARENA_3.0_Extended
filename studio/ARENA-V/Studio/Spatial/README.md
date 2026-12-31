# Does “left” still matter when it comes second?

A model compares two drawings with two captions. It can favor the red-first caption for every image with red on the left. That works until someone describes exactly the same scene from the other side. Does the answer change with the picture, with the first color or with the relation?

[Commit a prediction](Design.md) · [Study outcomes](Results.md) · [Numerical log](report.txt) · [Optional model replay](Replay.md)

**Three minutes.** Open [STUDY.html](../../STUDY.html), choose Experiment → Read the circles and make four predictions on a single layout. Does requiring a one-to-one assignment change the verdict? Inspect the two groups of text rows, then test the other description order or another noise level.

## Two sittings

1. **[01 · Mention](01-Mention.ipynb) · [key](01-Mention-solutions.ipynb) · 75–95 minutes.** Reconstruct a real caption choice from scores of a pretrained diffusion model. Build a reader with a perfect success rate on one contrast and no jointly correct layouts. Derive a binomial decision and its power. Bring elementary probability and the first [score lesson](../Generation/01-Score.ipynb).
2. **[02 · Context](02-Context.ipynb) · [key](02-Context-solutions.ipynb) · 75–100 minutes.** Prove a permutation invariance, test its backward pass, and restore the literal direction words and remaining conditioning rows in both orders. Bring [attention](../Zero/05-Attention.ipynb) and enough indexing to handle five axes.
3. **[Two readers score 75%](Pairing.md) · 20 minutes.** A paper exercise for the gap between a forced one-to-one assignment and a pair of individually correct decisions. Derive an exact range, choose between two tests and find what a single noise draw misses. Try the first page before running any code.

Use [the Studio environment](../requirements.txt). The observations come from [one small trial](scores.npz) on SD v1.5. No weight download is required for either notebook. Use `python analysis.py`, `python test_analysis.py` and `python test_pairing.py` in this folder for independent practice. [The figure code](figure.py) uses the same fixed input drawing as the workbook. All invented readers and all measured outcomes are labeled. We do not decode a predicted latent into a picture.

## Read the sources at three depths

- **Four minutes.** Look up the two-way criterion in [Li et al., §6.2 and Eq. 9](https://arxiv.org/abs/2303.16203v3). On paper score two images, one correct and one incorrect. What are the marginal rate and the paired rate? What changes if each caption must be used once?
- **Twelve minutes.** Find the pairing convention in [Clark and Jaini, Appendix D](https://arxiv.org/abs/2303.15233v2). Predict the sign pattern of our two order margins under a rule that ignores direction. Retrieve the two margins from our results. Name a non-spatial rival. A new task on a different model cannot tell us why their model obtained its score.
- **Thirty minutes.** From [latent diffusion §3.3](https://arxiv.org/abs/2112.10752v2) recover the queries, keys and values. Derive what happens if a row is deleted, duplicated or moved after the text encoder. Which operation preserves the output? Which preserves it only under a special value condition? Now read [Pose](../Pose/README.md) to compare changing a conditioning source at one step with changing the trajectory itself.

## Return after a week

Reconstruct the table of eight natural scores from the three axis names. Explain why 64 seeds give 64 units even if 1,856 calls were made. Add repeated noise draws to your design. Pick an estimand where you would buy more layouts and one where repeated noise on the same layout is indispensable. After a month, propose a joint change to positions and word order under a paraphrase, with a scoring rule written before any new outputs are seen.
