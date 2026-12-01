# ARENA Mastery Hub

A local companion to the original ARENA course and
[Stanford Deep Learning Alchemy](https://deep-learning-alchemy.github.io/).
Use the study reader to choose among all 86 configured extension lessons, open
their explanations and download a working notebook. The separate optimizer lab
explores when curvature, step size, momentum and gradient noise turn convergence
into oscillation or divergence.

The 26 new CPU study editions fill the former lesson-file gaps, leaving zero missing
configured lessons. They teach visible methods and controlled small organisms; their
native/model bridges and learner acceptance remain pending. Existing historical reference
outputs keep their original evidence scope.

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

If uv's cache is not writable, set `UV_CACHE_DIR=/tmp/arena-mastery-uv`.
The direct equivalent uses `.venv/bin/python -m streamlit run` with the same
file and options. To work on a downloaded notebook, start Jupyter from the
repository root using `uv run --no-sync --offline jupyter lab`; keep your personal
copy in the lesson directory displayed by the reader. Check that the selected
kernel uses this repository's `.venv/bin/python` before running setup cells.

## Optional optimizer lab

The lab goes with the u02 companion notebook (see [ALCHEMY.md](../ALCHEMY.md)). Launch it separately:

```bash
uv run --no-sync --offline streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```

It is exploration only: no predictions, scores, timer or saved progress, and it writes nothing to disk.

## A first lab session

1. Open the sidebar's worked example. Verify the first update `(1,1) → (.9,0)` and loss `.405`.
2. Change one setting at a time. Use Play, Pause, Previous and Next step, the inspection slider and
   Reset playback; switch between the Loss, Trajectory and Update size views, overlay the baseline,
   and read the step table as well as the plots. Try zero learning rate, a noiseless optimum, an
   unstable learning rate and gradient noise.
3. Build the method yourself in [the u02 exercises notebook](units/u02_optimization/exercises.ipynb)
   (the [executed solutions](units/u02_optimization/solutions.ipynb) include the figures), then
   return to the lab to see it run with controls.

The plotted experiment uses unnormalized heavy-ball momentum and seeded Gaussian gradient noise.
A finite successful simulation is not proof of asymptotic convergence; a noisy run need not
converge to zero. This is an **analytic toy**, not fresh language-model training or a
transformer loss landscape.

## Lessons in the reader

`mastery_hub/read.py` serves each extension lesson with its exercises notebook and
executed reference. Sections 0.6, 1.6 and 16.3 also link their earlier notebooks.

The [original-materials shelf](../docs/mastery/original_materials.md) preserves
canonical upstream links and provenance. Original ARENA chapters 0–4 are unchanged.

## Build and verification

```bash
uv run --no-sync --offline python scripts/build_mastery_notebooks.py --check
uv run --no-sync --offline python scripts/build_mastery_notebooks.py --execute
uv run --no-sync --offline pytest -q tests/mastery
uv run --no-sync --offline python scripts/audit_original_arena_preservation.py
uv run --no-sync --offline python scripts/build_merged_config.py --check
```

Fresh notebook kernels require permission to open local sockets. The generator
writes only the u02 companion's two notebooks; `--check` is read-only and preserves saved
execution outputs. Keep original ARENA unchanged.

The optimizer lab is the only interactive Alchemy companion app; the other companions are notebooks. The [implementation record](../docs/mastery/implementation_record.md) lists
the unfinished extension work and later milestones. Published upstream material
does not make its companion ready; no recurring study schedule is created here.

Start with the [study guide](STUDY-GUIDE.md) to choose one question and follow the exact exercise, reference and reading links across all 86 covered lessons. It includes CPU/model route guidance, the pilot reading notes and the 26 new CPU study editions with native evidence still pending.
