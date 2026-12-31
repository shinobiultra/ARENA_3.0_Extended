# Run the course locally

Use Linux x86_64, including WSL2 on Windows. The full course environment uses
[uv](https://docs.astral.sh/uv/) to manage Python 3.14. The lock selects PyTorch 2.15
with CUDA 13.4. For GPU work, use an NVIDIA driver from the 580 series or newer.
The full environment does not support macOS.

If you only want to read lessons and download notebooks, the
[smaller reader environment](mastery/install_study.md) skips PyTorch and CUDA.

## Install the course

From the repository root, install the locked environment for both the original and extension
chapters. Use this same command for CPU exercises, even on a machine without a GPU.

```bash
uv sync --locked
uv run --no-sync jupyter lab
```

Open the exercises notebook in the chapter's `exercises/` directory. Keep your own copy
in that directory so the notebook can find its tests and local data.

**Optional Mamba kernels.** Lesson 5.4 runs on CPU with the default install. If you want
to run the optimized CUDA implementations of `mamba-ssm` and `causal-conv1d`, put the
CUDA toolkit's `nvcc` on your `PATH` first. The extra builds both packages from source.

```bash
uv sync --locked --extra cuda-kernels
```

Keep `--extra cuda-kernels` on later syncs if you want to retain them. After syncing,
`uv run --no-sync` uses that environment as installed.

## Run an original ARENA notebook

The full environment runs both courses. From this checkout, open the first original exercise with

```bash
uv run --no-sync jupyter lab chapter0_fundamentals/exercises/part0_prereqs/0.0_Prerequisites_exercises.ipynb
```

Use the kernel whose `sys.executable` ends in `.venv/bin/python` in this checkout.
If you want upstream's own environment, follow the [original install instructions](../README.md#original-arena)
in a **separate clone** of `ARENA_materials`. Running `install_uv.sh` here can clear the fork's
`.venv` and replace it with Python 3.13.

For lessons that use API keys, the original setup cell creates a commented `.env` at the
repository root if it is missing. Fill in only the keys you need, keep them out of
`.env.example` and rerun the cell. An older `.env` in the chapter's `exercises/` directory
takes precedence over the root file, which takes precedence over shell variables.

**After an upgrade**, if a setup cell warns about `requirements.txt`, check the kernel and
run `uv sync --locked` here. If it still lists `liveplot`, `eindex-callum`, `sae-vis` or
`circuit-tracer`, uv may have kept an old Git reference for the same commit. Refresh the
four packages, then restart the kernel. Add `--extra cuda-kernels` if you use that extra.

```bash
uv sync --locked --reinstall-package liveplot --reinstall-package eindex-callum \
  --reinstall-package sae-vis --reinstall-package circuit-tracer
```

## Choose a lesson for your hardware

Start with the lesson's **Setup**. Check how much memory is free while the other programs
you need are open. Some lessons load two models at once. Others use a GPU only for the
last experiment. If part of a lesson needs more memory than you have, open its solutions
notebook and read the saved outputs for that part.

| Hardware | Where to start |
| --- | --- |
| CPU | Try 10.1 or 16.1 with no downloads. Lesson 5.4 runs end to end on CPU with about 4 GB of RAM and a 0.5 GB checkpoint. In 5.8 you can do Parts 1 and 2 and the copy-model questions. Part 3 needs CUDA. |
| 8 GB GPU | Examples include 7.3, 13.1, 13.2, 14.1 and 15.1. In 7.3 the CPU route shortens training, so its scores won't match the GPU quiz key. |
| 16 GB GPU | Parts 1–3 of 5.7 need about 10 GB free and a gated model. Parts 4–6 and the quiz in 11.1 use Mistral 7B and peaked at 13.6 GiB. |
| 24 GB GPU | In 12.4 the two models together peaked at 16.2 GB. Plan for a 24 GiB card for 12.6. Other examples include 8.4, 9.2, 11.6, 12.5 and 15.5. |

**Why leave room above a reported peak?** In 12.6 the notebook reported 14.2 GB
allocated to tensors. On a repeat run the GPU monitor saw about 21.5 GiB for the
whole process, including PyTorch's cache and other overhead. A tensor counter alone
can make a 16 GB card look sufficient. You can check free memory with `nvidia-smi`
before a run and watch the process while it runs.

## Check your environment

Run this in a notebook using the course kernel. Check `cuda_available` and, for lessons
that require bfloat16, `bf16_supported`.

```python
from arena_ext import get_environment_report

report = get_environment_report()
print(report.as_dict())
```

To estimate whether a model will fit before you load it, try a one-billion-parameter
model with one 2,048-token prompt. Change the dimensions to match your model.

```python
from arena_ext import estimate_inference_memory

budget = estimate_inference_memory(
    num_parameters=1_000_000_000, dtype="bfloat16", batch_size=1, context_length=2048,
    hidden_size=2048, num_layers=18, num_key_value_heads=8, head_dim=256, overhead_gb=1.5,
)
print(budget.as_dict(), budget.fits(16.0))
```

The estimate covers inference. Training, retaining activations for analysis or loading a
second model can cost more.

## First downloads and gated models

Check the lesson's model links before you start. For example, 5.7 downloads about 5.4 GB
of weights for [RecurrentGemma-2B-it](https://huggingface.co/google/recurrentgemma-2b-it).
Accept the terms on the model page, then sign in with the same account in a terminal.

```bash
uv run --no-sync hf auth login
```

For large downloads you can watch progress and resume from a terminal. To fetch the
revision of Mistral 7B used in 11.1, run the following from the repository root.

```bash
uv run --no-sync hf download mistralai/Mistral-7B-v0.1 --revision 27d67f1b5f57dc0953326b2601d68371d40ea8da \
  --include "*.json" --include "*.safetensors" --include "tokenizer.model"
```

If a large first download hangs inside Jupyter, check that the kernel uses `.venv`.
The lock installs [arena-ipykernel-fix](../infrastructure/extension/ipykernel_pipe_fix/README.md)
there to prevent a hang seen in 11.1 and 13.1.

## For maintainers

Regenerate the root `requirements.txt` from the course lock after an upgrade. Run the
export at the repository root, then check it against the lock.

```bash
uv export --frozen --no-hashes --no-dev --emit-index-url --format requirements-txt -o requirements.txt
uv run --no-sync pytest -q tests/test_requirements_lock.py
```

The frozen export works offline. It includes the PyTorch CUDA wheel index, the project
and the local `./infrastructure/extension/ipykernel_pipe_fix` package. It omits the
optional `cuda-kernels` extra. Keep `requirements-original.txt` for upstream ARENA and
`requirements-ci-cpu.txt` for hosted CPU checks separate from this export.
