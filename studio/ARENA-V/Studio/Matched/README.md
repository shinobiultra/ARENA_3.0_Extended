# The same pixels, put to different uses

[Design and forecasts](Design.md) · [Worksheet](01-Geometry.ipynb) · [Worked notebook](01-Geometry-solutions.ipynb) · [Results](Results.md)

Hold the RGB multiset, occupied pixels, per-pixel energy and one-factor distances fixed. Now change **which positions carry the hue**. The first hand calculation asks whether the effect of replacing red by blue points along the same vector at each shape. Do this before removing a single hidden state.

Continue with [02 · When the better reconstruction is the worse intervention](Oracle.md) to try an exact competing explanation and audit an off-distribution edit.

## Local checks and reruns

From this directory use the [Studio environment](../requirements.txt). For the recorded study the reader was trained under PyTorch 2.16.0+cpu with one thread. Only summary records are distributed. The two studies share the reader and evaluation grammar, and have disjoint initialization and batch seeds.

```bash
python panel.py pixels
python panel.py smoke
python panel.py analyze
python figures.py
```

The first command checks the matching identities for all shapes, colors and layouts. The second runs a disjoint four-fit test. The third validates metadata, pairing, counts and the source fingerprint before computing the planned quantities from [the complete panel](blocks/). The last command rewrites the comparison figure from both saved studies. The numerical report is [here](report.txt).

A fresh 2,048-fit sweep uses `python panel.py worker --out rerun` and then `python panel.py analyze --out rerun`. To distribute work over independent jobs, append `--block N` to the worker command for each N from 0 to 31. Use the same software and source tree throughout one panel. The program refuses to overwrite blocks. It uses CPU and creates a hard link for each complete block. Use a filesystem that supports hard links. This workflow was exercised sequentially on the cloud CPU. Runtime and numerical results can change on other machines.

**File integrity.** The two study scripts fingerprint the raw bytes of the reader, loss and study implementation. Automatic newline conversion in a local editor or version-control checkout may produce a different fingerprint. Use unmodified extracted code to replay the recorded panel. Copy files elsewhere to experiment.
