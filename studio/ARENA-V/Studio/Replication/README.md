# Reproduce the result from raw seed blocks

[Question and design](../Binding/Cluster/README.md) · [Predictions](Predictions.md) · [Worksheet](01-Blocks.ipynb) · [Worked notebook](01-Blocks-solutions.ipynb) · [Results and limitations](Results.md)

Can changing only the rendering convention break systematic generalization? Begin with the [trained reader](../Binding/01-Binding.ipynb) if you have never tried this experiment. **Before opening the result, decide how you would count a single mistake on a 64-question exam.** Keep that decision in your lab book. The recorded decision rule has already been applied to all 32 blocks.

**What you can reproduce.** The 32 JSON records contain the design, source fingerprint and metrics per fit. From this directory run `python ../Binding/Cluster/study.py analyze --out blocks`. Compare with [the saved console output](report.txt). Use a new directory for any retraining. The 1,024 small fits ran sequentially on CPU. The Slurm version is optional and untested here. Replaying a summary should take seconds after imports.

**What you will need for a different question.** The data capture correct counts and intervention summaries for each fit. They do not contain checkpoints or the full table of per-question logits. If you want to test a specific wrong color, follow one hidden channel or inspect the distribution of interactions within a single fit, specify those new fields, derive a new source hash and rerun. Do not mix the resulting blocks with this panel.

The next meeting is a [freshly designed matched-pixel experiment](../Matched/README.md). Together the two worksheets are a short paper in miniature. Defend the first claim, let a rival design the next experiment, and test whether the same explanation survives.
