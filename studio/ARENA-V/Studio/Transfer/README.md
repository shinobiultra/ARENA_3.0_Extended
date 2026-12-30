# A fixed word on two image encoders

Start with the [pre-measurement plan](Design.md). Write your strongest reason to expect the wrong printed noun to have a larger effect on a finer patch grid. Then write the strongest alternative based on training, prompt choice or the construction of the control. **The two encoders differ on all of these dimensions.**

| Lab | Work | What you will be able to defend |
|---|---|---|
| [01 · Overlap](01-Overlap.ipynb) · [key](01-Overlap-solutions.ipynb) | 60–90 min, exact arithmetic and stratified resampling | The difference between lots of shared failures and more pairing than expected under fixed marginals |
| [02 · Projection](02-Projection.ipynb) · [key](02-Projection-solutions.ipynb) | 60–85 min, normalized embeddings and decisions | An exact score identity, a lower bound on movement and a comparison across answer templates |

Use a fresh [Studio](../requirements.txt) kernel here. Methods, labels, permissions, model pins and full rerun instructions are in [the common panel guide](../Pets/Replay.md). [Recorders](record_scores.py) are only for new measurements. The original captions in order are “a photo of a cat.”, “a photo of a dog.”, “a cat.” and “a dog.” The image processor's actual patch grid differs across systems. Both score the same image under the same four texts. Rebuild the printed summary from retained logits in seconds.

```bash
python test_evaluate.py
python evaluate.py primary
python geometry.py primary
```

**What is in an archive?** Each input carries an ID, SHA-256 of the original file, within-breed selection rank, species and breed index. `logits` are FP32 [image, system, band, prompt family, caption species]. The bands are blank, wrong word and scrambled ink in order. Systems are CLIP then SigLIP. Species order is cat, dog. `clip` and `sig` contain post-projection unit vectors rounded to FP16 for geometric checks. The matching token IDs, text features, scale, bias and environment configuration are included. The validation path reconstructs approximate scores from these vectors. Strict decisions use original forward logits.

**After the forecast.** Read [the results](Results.md), [the 592-image measurements](primary.txt) and [the breed table](primary-breeds.csv). Diagnose one failure you cannot resolve from these scores. Then read [two studies of printed labels](../Reading/Multimodal/03-Stickers.md). State what a photograph of a physical sign adds to the experiment. Return to [the dual-word design](../Crossed/Design.md) with a candidate reader and a way to make it fail.

## Return after one week

Before opening the second panel, repeat the fixed-margin calculation with hypothetical flip rates .98 and .79. Draw the permissible overlap. Would a correlation of .3 be possible? A check appears in [the extension discussion](Results.md#repeat-on-the-other-3077-photographs). Use [the new scores](extension.txt), [per-breed totals](extension-breeds.csv), [the projection diagnostics](diagnostics.txt) and [the paired comparison](comparison.txt) for independent verification. Recompute everything from this folder.

```bash
python evaluate.py extension
python geometry.py extension
python comparison.py
```

The analytic ceiling for the correlation under those homogeneous marginals is $(.79-.98\times.79)/\sqrt{.98(.02).79(.21)}\approx .277$. A value of .30 is impossible. Make this argument again with different marginals for each breed. Explain why averaging the 37 separate correlations would lose information, including every breed with a zero variance.
