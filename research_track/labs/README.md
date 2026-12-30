# Mechanistic interpretability CPU labs

Start with the [five exercises](Five-Experiments_exercises.ipynb). Run each starter after
editing it, then run its check and experiment. The [worked notebook](Five-Experiments_solutions.ipynb)
runs the same checks and experiments. Write a prediction before running each experiment and
compare it with the debrief afterwards.

| Experiment | Forecast before running |
|---|---|
| A feature that survives a change of mind | After the refit, will conflict accuracy and hint decodability both exceed 90%? |
| One Jacobian for every example | Will the broad average or the pair-specific average better predict a tiny change at a later position? |
| A label on an unused feature | Can answer flips rise while retrieval accuracy stays fixed? |
| A GRPO mistranslation | Can the two decoders give similar reconstruction errors with opposite semantic results? |
| A shorter monitor trace | When the answer improves with more passes, does internal recall rise? |

## Run locally

From the repository root, use the existing course environment. The command-line experiments
use only NumPy. Open the notebook with Jupyter in that same environment. All data come from
the experiment code. The scripts use the CPU and require no network or model weights.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync jupyter lab research_track/labs/Five-Experiments_exercises.ipynb
uv run --offline --no-sync python -m research_track.labs.lab
uv run --offline --no-sync python -m pytest -q research_track/labs
uv run --offline --no-sync python -m research_track.labs.build_notebooks --check
```

The notebook runs take a few seconds. Allow about an hour for the exercises. To change the
notebook sources, edit [the generator](build_notebooks.py) or [the worked functions](lab.py),
then run the build command without `--check`.

## Test one claim from a paper

Choose the lab for the week you are on. Replace one comparison and keep the same write-up. Write
down the result you expect before opening a worked calculation. The examples change the scale,
the data or the model. In your conclusion, name the change that most limits the comparison with
the paper.

| Week | Reading and question | What to keep fixed |
|---|---|---|
| W02 | [G29 · Which writing style will preference training amplify?](paper_g29.md) | Evaluate the forecast and the label-count baseline on the same updates. |
| W13 | [A12 · Does the bottleneck store features or whole examples?](paper_a12.md) | Keep the width and evaluation panel fixed while the training set grows. |
| W14 | [G7 · Should the same neurons survive every token?](paper_g7.md) | Use the same sparsity for permanent and per-token masks in both bases. |
| W15 | [A49 · Which measure of line length transfers across scripts?](paper_a49.md) | Change one length measure at a time and check which other properties move with it. |

W02 and W13 train small models. W14 and W15 use Pythia-70M and require local model files for
the full measurement. Read each lab's setup before starting. You can work through the evidence
with the supplied numbers while setting up a rerun.

## Score published answers yourself

[Would you trust a bias score of zero?](bias_score.md) is the practical half of
[review case 1](../experiments/reviews.md). You score the published answers of four models to
BBQ questions, test a comparison of two models on other topics and let coins decide which
answers count as biased. It takes about an hour, plus 25 minutes for two bonus exercises. It
needs only NumPy, plus Matplotlib for one figure. The [data note](bbq_answers.md) gives the source,
the licence and what we changed.

```bash
uv run --offline --no-sync python -m research_track.labs.bias_score          # the scores only
uv run --offline --no-sync python -m research_track.labs.bias_score answers  # every table
```

## Optional math workshop

Use the [math workshop](../guides/math_studio.md) to substitute a derivation and a runnable control for part of a matching week's investigation. Set the thread limits above and run from the checkout.

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio ridge
```

Replace `ridge` with `ring`, `edits`, `slopes`, `causal`, `retention`, `overlap`, `gradient`, `transient`, `temporal`,
`prevalence`, `bootstrap`, `eigengap`, `transport`, `sketch` or `all`.
Add `--extension` to run the graduate comparison for `ridge`, `ring`, `slopes`, `eigengap`, `prevalence` or `all`.

## Badge transformer and reader experiments

The small transformer chooses the larger of two numbers, or copies a suggested side when
asked. Train on unordered pairs, with 320 train, 64 validation and 112 test pairs. Both number
orientations and both badges stay in the same split. The test set has 448 individual prompts
and 224 conflict prompts per model. The observational unit for a matched resample is the
112 unordered pairs.

```bash
uv run --offline --no-sync python -m research_track.labs.badge --seed 3
uv run --offline --no-sync python -m research_track.labs.mid_lens --seed 3
uv run --offline --no-sync python -m research_track.labs.shaping --seeds 3 11 29 --test
uv run --offline --no-sync python -m research_track.labs.head_swap --seed 3
```

The commands take seconds per seed with a single BLAS thread. Use validation to compare new
settings. The training and lens commands also accept `--test` for preselected endpoint
comparisons. The head-swap command shows the first test pair, 6 and 15, with opposite badges,
then compares opposite-badge swaps with self-patches and different-pair, same-badge donor
controls. Before running it, predict which head can change the forced A/B answer after
badge-reward training.

The badge-plus-live-verifier variant reaches **71.5% actor accuracy (961/1,344)** across test
prompts for seeds 3, 11 and 29. The **frozen probe accuracy is 71.4% (480/672)**. The probe
averages opposite badges before classifying each orientation, so the two denominators differ.
Seed 11's actor always chooses A in this arm and gets 50% accuracy. Read actor accuracy,
validity, choice balance, flip rate and probe accuracy together.

After answering the separate mechanism forecasts, regenerate their six measurements with
`uv run --offline --no-sync python -m research_track.labs.quiz_runs`. This calculation uses
seed 47 and validation pairs for the transformer readouts.

## What the controls establish

- Probe accuracy measures what a reader can recover. Matched cue swaps measure effects on the
  chosen answer. A supervised reader can recover information that the original model never uses.
- A head swap changes an activation in one trained toy model. The result depends on the donor,
  receiver and patch site. Even a strong swap result cannot establish an entire circuit.
- A shifted decoder can reward the wrong external word by design. The monitor sees numeric state,
  and its target is a change under cue removal. Measure an actual model before generalizing to
  language, textual reasoning traces or harmful behavior.
- The shaping comparison uses three seeds on one split. A fixed probe can drift as its input
  changes. An actor can earn zero flip rate by always making the same choice.
