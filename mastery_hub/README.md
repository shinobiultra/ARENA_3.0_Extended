# ARENA Mastery Hub

A local companion to the original ARENA course and
[Stanford Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Use the study reader to choose among the configured extension lessons, open
their explanations and download a working notebook. The separate optimizer lab
explores when curvature, step size, momentum and gradient noise turn convergence
into oscillation or divergence.

The [study guide](STUDY-GUIDE.md) places 93 extension lessons alongside original
ARENA. Browse the lessons locally and check each setup cell before running an
experiment. Some require a model download or GPU.

## Launch

For a new checkout without an environment, follow the [separate study installation](../docs/mastery/install_study.md).
It does not install CUDA or change the existing scientific environment.

From the repository root, use the existing environment:

```bash
uv run --no-sync --offline streamlit run mastery_hub/read.py --server.address=127.0.0.1 --server.port=18505 --server.headless=true --browser.gatherUsageStats=false
```

Open [the study reader](http://127.0.0.1:18505/). Reading needs no account, API key,
model download or GPU. The reader shows the selected notebook's exact save
directory, local Jupyter instructions and a bookmarkable lesson/part URL.
Start with [16.1 Exact Shapley](http://127.0.0.1:18505/?section=16.1&part=1)
for CPU mathematical exercises, or choose a model-based branch in the
[study guide](STUDY-GUIDE.md). Each lesson keeps its own execution requirements.

For the optional [research track](../research_track/README.md), open
[week 1](http://127.0.0.1:18505/?week=W01). Choose any active week in the reader.
Its CPU comparisons run locally and leave the Study Route and learner progress unchanged.

If uv's cache is not writable, set `UV_CACHE_DIR=/tmp/arena-mastery-uv`.
The direct equivalent uses `.venv/bin/python -m streamlit run` with the same
file and options. To work on a downloaded notebook, start Jupyter from the
repository root using `uv run --no-sync --offline jupyter lab`; keep your personal
copy in the lesson directory displayed by the reader. Check that the selected
kernel uses this repository's `.venv/bin/python` before running setup cells.

## Alchemy training notebooks

Open [unit 1](http://127.0.0.1:18505/?alchemy=u01) or use the links at the seven optional
stops on the route. Each unit offers paired notebooks and the shared quiz scorer. See
[the seven experiments and CPU setup](../ALCHEMY.md). Running all units requires CPU PyTorch
in addition to the minimal reader packages. Browsing and downloading work in the reader alone.

## Build a counterexample

Open [the five puzzles](http://127.0.0.1:18505/?puzzle=answered). Each gives you a claim about a few
invented numbers. Change the numbers until the claim fails, then follow the link to the week or lesson
that asks the same question with real data. The page doesn't ask for your predictions, so it can't store
them. Your changes to the numbers stay in the current session and are gone when you reload the page.

## Optional optimizer lab

Launch the existing offline CPU lab separately:

```bash
uv run --no-sync --offline streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```

Open [the lab](http://127.0.0.1:18506/) to explore a quadratic loss on CPU.

1. In **Lab notes → Start here**, check the first update `(1,1) → (.9,0)` and loss `.405`.
2. Select **Next step**. Compare **Loss**, **Trajectory** and **Update size** for
   that step. Expand **Step data** to check the plotted values.
3. Predict what happens at learning rate `.23`. Change the rate, press **Play**
   and pause to inspect the curve. **Reset playback** rewinds this experiment.
   **Reset to baseline** restores the original settings.
4. Save a copy of [the quadratic exercises](units/u02_optimization/exercises.ipynb)
   under `mastery_hub/units/u02_optimization/`. Implement the updates, run the
   tests and make six predictions before scoring. The
   [worked notebook](units/u02_optimization/solutions.ipynb) shows the figures.
5. The lab starts at curvatures 1 and 10. The notebook starts at 1 and 9.
   Use **Advanced settings** to match the curvatures and starting point.
   Compare what you learned with the [unit 2 training experiment](units/u02_optimization/training/exercises.ipynb).

The lab uses unnormalized heavy-ball momentum with optional seeded Gaussian
gradient noise. Strict stability describes the noiseless dynamics for every
starting point. A short run can look stable even if one direction eventually
diverges. With noise, the loss can stay above zero.

Lab settings last for the current Streamlit session. The lab neither reads
nor writes progress files. If you used an older version, your local history
stays where it was. Save your notebook under a personal filename to keep your answers.

## Lessons in the reader

`mastery_hub/read.py` serves each extension lesson with its exercises notebook and
executed reference. Sections 0.6, 1.6 and 16.3 also link their earlier notebooks.

The [original-materials shelf](../docs/mastery/original_materials.md) preserves
canonical upstream links and provenance. Original ARENA chapters 0–4 are unchanged.

## Build and verification

```bash
uv run --no-sync --offline python scripts/build_mastery_notebooks.py --check
uv run --no-sync --offline python scripts/build_alchemy.py --check
uv run --no-sync --offline pytest -q tests/mastery
uv run --no-sync --offline python scripts/audit_original_arena_preservation.py
uv run --no-sync --offline python scripts/build_merged_config.py --check
```

Fresh notebook kernels need local sockets. To regenerate the two canonical
quadratic notebooks in a clean checkout, run
`uv run --no-sync --offline python scripts/build_mastery_notebooks.py --execute`.
It executes the solutions and may replace the canonical files. Keep personal
answers in a separate copy.

The [optimizer walkthrough](../docs/mastery/optimizer_walkthrough_20261103.md)
still needs a learner to repeat the affected steps. The Study Route walkthrough
is a separate check.
