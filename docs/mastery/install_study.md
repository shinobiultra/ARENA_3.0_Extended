# Install the study reader

Start in the root of your ARENA Extended checkout with
[uv](https://docs.astral.sh/uv/getting-started/installation/) installed. Choose one
environment for the reader.

- **Read lessons and download notebooks.** The small environment below includes Jupyter,
  NumPy and plotting tools. Reading and the optional optimizer lab need no GPU, model
  weights or account.
- **Run course notebooks.** Use the [full course environment](../local_gpu_setup.md).
  Even a CPU lesson can require PyTorch or other packages beyond the small install.

## Small reader environment

On Linux x86_64 or WSL2, create a separate environment once. The install downloads
packages into `.venv-study` and leaves the course environment in `.venv` alone.

```bash
uv venv --python 3.14 .venv-study
uv pip install --python .venv-study/bin/python -r mastery_hub/requirements-reader.txt
```

Launch the reader from the repository root.

```bash
.venv-study/bin/python -m streamlit run mastery_hub/read.py --server.address=127.0.0.1 --server.port=18505 --server.headless=true --browser.gatherUsageStats=false
```

## Full course environment

If you already installed the course, use the second line to start the reader.
The first line installs the locked default environment for a new checkout.

```bash
uv sync --locked
uv run --no-sync streamlit run mastery_hub/read.py --server.address=127.0.0.1 --server.port=18505 --server.headless=true --browser.gatherUsageStats=false
```

## Open your first notebook

1. Open [the reader](http://127.0.0.1:18505/) and choose a lesson. Read **Setup** before
   running any cells. It lists the hardware, downloads and model access you may need.
2. Expand **Open your notebook in Jupyter**. The exercises notebook is already in the
   directory shown there. Save your own copy beside it under another name. If you use
   **Download exercises notebook**, move the downloaded copy there too. The tests and
   data rely on that location.
3. In a second terminal, follow the reader's commands to register the kernel once
   and launch JupyterLab. The commands use the Python interpreter running the reader.
   If you switch from the small environment to the full one, restart the reader with
   the full environment and repeat the registration.
4. Choose **Kernel → Change Kernel → ARENA Extended (study kernel)**. In a new cell,
   run the following check. For the full course the path should end in
   `.venv/bin/python`. For the small environment it should end in `.venv-study/bin/python`.

   ```python
   import sys
   print(sys.executable)
   ```

Use **Download solutions notebook** to compare your result with the worked answer
or read the saved outputs for an experiment you cannot run locally.

## Optional optimizer lab

Start the lab in another terminal and open [the optimizer](http://127.0.0.1:18506/).
Use the command for your chosen environment.

With the small reader install, run

```bash
.venv-study/bin/python -m streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```

With the full course install, run

```bash
uv run --no-sync streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```
