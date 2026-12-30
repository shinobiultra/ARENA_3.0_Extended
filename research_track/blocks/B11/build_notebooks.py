"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. Every command in it becomes a code cell, which the week's
module lists in STEPS. The functions you write come just before the first cell that uses them.
The toy-model study at the end of a section stays in the guide, because it has its own command.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
WEEKS = ("W51", "W52", "W53", "W54", "W55")
BONUS = re.compile(r"(?m)^(?:<a id=.*\n\n)?### (?:Bonus|Exercise \(bonus\)) · .*\n")
COMMAND = re.compile(r"(?s)```bash\n.*?```\n")
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import re
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B11", "common.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections import Counter
from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from research_track.blocks.B11 import common, {modules}

torch.set_num_threads(min(8, torch.get_num_threads()))


def show(week, result):
    result = common.readable(result)
    week.draw(result)
    print(week.summary(result))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's main study, without the toy-model part."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {}
    for part in parts[1:]:
        study, toy = BONUS.split(part)
        _, heading, closing = toy.partition("### Looking back")
        weeks[part[:3]] = f"## {study.strip()}\n\n{heading}{closing}".strip() + "\n"
    return {"intro": parts[0].replace("this guide", "[this guide](README.md)"), **weeks}


def week_module(week: str):
    return import_module(f".{week.lower()}", __package__)


def stub(function) -> str:
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    header = getsource(function).split('"""')[0].rstrip()
    return f'{header}\n    """{text}"""\n    raise NotImplementedError()'


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        if source.strip():
            cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    add("markdown", "intro", text["intro"])
    add("code", "setup", SETUP.replace("{modules}", ", ".join(week.lower() for week in WEEKS)))
    for week in WEEKS:
        module = week_module(week)
        study, mistake = text[week].split("**Break it.**")
        mistake, heading, closing = mistake.partition("### Looking back")
        before, *others = COMMAND.split(study)
        add("markdown", f"{week}-task", before)
        for number, (step, after) in enumerate(zip(module.STEPS, others, strict=True), start=1):
            functions = [getattr(module, name) for name in step.write]
            for function in functions:
                source = getsource(function) if solved else stub(function)
                add("code", f"{week}-{function.__name__.replace('_', '-')}", source)
            if functions and not solved:
                sources = "\n\n\n".join(getsource(function).strip() for function in functions)
                add("markdown", f"{week}-solution-{number}", SOLUTION.format(sources))
            add("code", f"{week}-run-{number}", (solved and step.solved) or step.run)
            add("markdown", f"{week}-reading-{number}", after)
        add("markdown", f"{week}-break", f"**Break it.**{mistake}")
        broken = f"{dedent(module.BROKEN).strip()}\n\n\n{dedent(module.BROKEN_RUN).strip()}"
        add("code", f"{week}-broken", broken)
        if closing:
            add("markdown", "looking-back", heading + closing)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Second-Lab_{'solutions' if solved else 'exercises'}.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a notebook is out of date")
    check = parser.parse_args().check
    for solved in (False, True):
        text = nbf.writes(notebook(solved)) + "\n"
        if not check:
            path(solved).write_text(text, encoding="utf-8")
        elif path(solved).read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path(solved).name} is out of date. Run this without --check.")


if __name__ == "__main__":
    main()
