"""Offline teaching checks. Runs solution notebooks in fresh kernels without saving outputs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "data/codes.csv": "d44464c8582d71d8f9eb25b3402e58184f732f784bcfa38c2dadd6ad618b471c",
    "data/context.csv": "1b517c7f76452902a7346e3e668d3d170488d340a48f7af3edd7f3d00f6993d9",
    "data/flags.csv": "823efe2e174cef5ed5a35bdf60738d7f81918e677febac9d9ae08475dffdc2a1",
    "data/metrics.csv": "cabdf48fcfa1b972925936988300cc65a630f7c94ed39cca47699a939e28601e",
    "data/records.csv": "73236c4a1d58cb0e3b97790abbf5820dc33213e541057d2ebc879b78c8023dd1",
    "simulation.py": "a4813ebc4e9ebadfc8e7b215412ed6d3a12a856fc5b20bc6e962f6a45d2936e4",
}


def check_links(markdown):
    for target in re.findall(r'\]\(([^)]+)\)', markdown):
        if not target.startswith(("https://", "#")):
            path = ROOT / target.split("#")[0]
            assert path.exists(), path


def verify():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for name, reference in DIGESTS.items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == reference, name
    for guide in ROOT.glob("*.md"):
        check_links(guide.read_text(encoding="utf-8"))
    count = 0
    for stem in ("01-Voices", "02-Transport", "03-Ranking"):
        sources = []
        for suffix in ("", "-solutions"):
            path = ROOT / f"{stem}{suffix}.ipynb"
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
            for cell in nb.cells:
                if cell.cell_type == "markdown":
                    check_links(cell.source)
                if cell.cell_type == "code":
                    compile(cell.source, str(path), "exec")
            sources.append([c.source for c in nb.cells if c.cell_type == "code"])
        for task, answer in zip(*sources, strict=True):
            if task != answer:
                assert "NotImplementedError" in task
                assert "NotImplementedError" not in answer
                count += 1
        NotebookClient(nb, timeout=160, kernel_name="python3",
                       allow_errors=False).execute(cwd=str(ROOT))
        print(stem, "passed")
    assert count == 18
    print("Validated paired exercises", count)


if __name__ == "__main__":
    verify()
