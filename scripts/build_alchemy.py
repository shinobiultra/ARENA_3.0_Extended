"""Build the seven optional CS 312 companions. No model or dataset download.

Use --write for fresh worked outputs, --verify for a second kernel filled only
from the learner's Solution dropdowns, and --check for a fast read-only check.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import runpy
import sys
import tempfile
from pathlib import Path

import nbformat as nb
import yaml

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "mastery_hub"
# Read the same companion directories as the Study Route. Keep the optional
# quadratic lab in u02 separate from the seven training pairs.
SYLLABUS = ROOT / "infrastructure/extension/syllabus.yaml"
UNITS = {
    row["unit"]: ROOT / row["dir"] for row in yaml.safe_load(SYLLABUS.read_text())["companions"]
}
KINDS = ("exercises", "solutions")
QUIZ = "## 🎯 Held-out Quiz"
EDGE = (
    "**On the edges:** each interval includes its lower edge, so a result that lands "
    "exactly on an edge belongs to the interval above it."
)
SOLUTION = re.compile(r"<summary>\s*Solution\s*</summary>\s*```python\n(.*?)\n```", re.DOTALL)


def tagged(cell, tag):
    return tag in cell.metadata.get("tags", [])


def source_book(unit: str, kind: str):
    """Use stable, readable cell IDs across rebuilds and independent checkouts."""
    build = runpy.run_path(str(UNITS[unit] / "companion.py"))["build_cells"]
    cells = build(kind)
    for index, cell in enumerate(cells, start=1):
        cell.id = f"{unit}-{kind}-{index:03d}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    book = nb.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}
        },
    )
    nb.validate(book)
    return book


def complete(exercises, solutions):
    """Recover answers from the public dropdowns and compare every executable cell."""
    filled = copy.deepcopy(exercises)
    answers = [
        s.strip()
        for c in filled.cells
        if c.cell_type == "markdown"
        for s in SOLUTION.findall(c.source)
    ]
    work = [c for c in filled.cells if c.cell_type == "code"]
    key = [c for c in solutions.cells if c.cell_type == "code"]
    defs = [i for i, c in enumerate(work) if tagged(c, "exercise-definition")]
    if len(defs) < 3 or len(defs) != len(answers) or len(work) != len(key):
        raise ValueError(f"Unpaired exercises ({len(defs)} definitions, {len(answers)} dropdowns)")
    for i, answer in zip(defs, answers, strict=True):
        if not tagged(work[i + 1], "exercise-test") or "NotImplementedError" not in work[i].source:
            raise ValueError(f"Expected a stub then test at {work[i].id}")
        work[i].source = answer
    for attempt, reference in zip(work, key, strict=True):
        if attempt.metadata != reference.metadata or ast.dump(
            ast.parse(attempt.source)
        ) != ast.dump(ast.parse(reference.source)):
            raise ValueError(f"Exercise and worked code differ at {attempt.id}")
    for book in (filled, solutions):
        cells = book.cells
        headings = [c.source.strip() for c in cells]
        if headings.count(QUIZ) != 1 or headings.index(QUIZ) >= next(
            i for i, s in enumerate(headings) if s.startswith("## ☆ Bonus")
        ):
            raise ValueError("Missing or misplaced quiz")
        (answer_index,) = [
            i
            for i, c in enumerate(cells)
            if c.cell_type == "code" and re.search(r"(?m)^my_answers\s*=", c.source)
        ]
        if (
            EDGE not in cells[answer_index - 1].source
            or cells[answer_index + 1].cell_type != "markdown"
            or "quiz.score(my_answers)" not in cells[answer_index + 2].source
        ):
            raise ValueError("Quiz must separate predictions, warning and scoring")
    return filled


def run_kernel(book, cwd: Path):
    """Execute through this interpreter even when the system has stale kernels."""
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "alchemy"
        spec.mkdir()
        (spec / "kernel.json").write_text(
            json.dumps(
                {
                    "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                    "display_name": "Alchemy CPU",
                    "language": "python",
                    "env": {
                        "CUDA_VISIBLE_DEVICES": "",
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "HF_HUB_OFFLINE": "1",
                        "MPLCONFIGDIR": tmp,
                        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
                    },
                }
            )
        )
        client = NotebookClient(
            book,
            kernel_name="alchemy",
            timeout=600,
            record_timing=False,
            resources={"metadata": {"path": str(cwd)}},
        )
        client.km = AsyncKernelManager(
            kernel_name="alchemy", kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp])
        )
        client.execute()
    book.metadata.pop("language_info", None)
    verify_outputs(book)


def verify_outputs(book):
    nb.validate(book)
    code = [c for c in book.cells if c.cell_type == "code"]
    if [c.execution_count for c in code] != list(range(1, len(code) + 1)):
        raise ValueError("Missing or out-of-order execution")
    outputs = [o for c in code for o in c.outputs]
    if any(o.output_type == "error" for o in outputs):
        raise ValueError("Error in output")
    if sum("image/png" in o.get("data", {}) for o in outputs) < 2:
        raise ValueError("Missing saved figures")
    if len(nb.writes(book).encode()) > 5 * 1024**2:
        raise ValueError("Notebook exceeds 5 MiB")


def check_file(path, source, worked):
    actual = nb.read(path, as_version=4)
    if worked:
        verify_outputs(actual)
        for cell in actual.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
    if actual != source:
        raise ValueError(f"{path} differs from its master, regenerate with --write")


def build(unit, *, write=False, verify=False):
    folder = UNITS[unit] / "training"
    draft, worked = (source_book(unit, k) for k in KINDS)
    filled = complete(draft, worked)
    if write:
        folder.mkdir(exist_ok=True)
        run_kernel(worked, folder)
    if verify:
        run_kernel(filled, ROOT)
    for kind, book in zip(KINDS, (draft, worked), strict=True):
        target = folder / f"{kind}.ipynb"
        if write:
            target.write_text(nb.writes(book) + "\n", encoding="utf-8")
        check_file(target, source_book(unit, kind), kind == "solutions")
    count = sum(tagged(c, "exercise-definition") for c in draft.cells)
    print(
        f"{unit}: {count} coding exercises, {len(worked.cells)} worked cells, "
        f"{int(write) + int(verify)} fresh kernels, source check passed",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check the committed pair (default)")
    mode.add_argument("--write", action="store_true", help="execute solutions and save both books")
    parser.add_argument(
        "--verify", action="store_true", help="execute completed exercises from dropdowns"
    )
    parser.add_argument("--unit", action="append", choices=sorted(UNITS))
    opts = parser.parse_args()
    for unit in opts.unit or UNITS:
        build(unit, write=opts.write, verify=opts.verify)
