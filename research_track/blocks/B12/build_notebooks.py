"""Generate the learner and worked notebooks from this folder's README.

The guide supplies all the text. Two kinds of comments in it mark where the code goes:
`<!-- write: name -->` becomes a function for the learner to write, and `<!-- run: name -->` becomes
one of the cells below. Terminal commands are left out, because the cells do their work. So is what
the guide shows of a cell's output. The toy study at the end of a week stays in the guide, since it
has its own command.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
WEEKS = ("w56", "w57", "w58", "w59", "w60")
# The functions you write, and the week each belongs to.
WRITE = {
    "digit_doubts": "w56",
    "same_bill": "w56",
    "copy_states": "w56",
    "euros_lost": "w57",
    "round_weights": "w58",
    "rates": "w59",
    "forecast": "w59",
    "with_rival_fixed": "w60",
}
TOY = "### Bonus · The same question in the toy model"
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>\n"
HINT = re.compile(r"(?s)\s*<details><summary>Hint</summary>.*?</details>\n")
MARK = re.compile(r"<!-- (write|run): ([\w-]+) -->\n?")
# What a cell prints, for those who read the guide alone. After a prediction it's in a fold.
OUTPUT = re.compile(
    r"(?s)\A(<details><summary>What it prints</summary>\n\n)?```text\n(.*?)\n```\n(?(1)\n</details>\n)\n*"
)
# The terminal command for a cell stands above its marker.
COMMAND = re.compile(r"(?m)^python -m (.+)$")
SETUP = """
import os
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B12", "qwen.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from research_track.blocks.B12 import bills, core, inside, qwen, w56, w57, w58, w59, w60

torch.set_num_threads(min(8, torch.get_num_threads()))
plt.style.use("tableau-colorblind10")  # colours that everybody can tell apart
home = bills.home()  # what Qwen wrote for 1,800 bills


def show(week, result):
    result = core.readable(result)
    week.draw(result)
    plt.show()  # the picture first, then the numbers
    print(week.summary(result))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's study of Qwen, without the toy model."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3].lower(): f"## {part.split(TOY)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


def outputs() -> dict[str, str]:
    """What the guide shows of each cell's output."""
    found = {}
    for text in sections().values():
        _, *rest = MARK.split(text)
        for name, after in zip(rest[1::3], rest[2::3], strict=True):
            if output := OUTPUT.match(after):
                found[name] = output[2]
    return found


def commands() -> dict[str, list[str]]:
    """The command that the guide shows for a cell, if there is one: a module and its options."""
    found = {}
    for text in sections().values():
        before, *rest = MARK.split(text)
        for name, above in zip(rest[1::3], (before, *rest[2::3]), strict=False):
            if typed := COMMAND.findall(above):
                found[name] = typed[-1].split()
    return found


def module(week: str):
    return import_module(f".{week}", __package__)


def reference(name: str):
    return getattr(module(WRITE[name]), name)


def stub(function) -> str:
    header, text, _ = getsource(function).split('"""', 2)
    return f'{header}"""{text}"""\n    raise NotImplementedError()'


def code(kind: str, name: str, solved: bool) -> str:
    if kind == "write":
        return getsource(reference(name)) if solved else stub(reference(name))
    week, _, cell = name.partition("-")
    return module(week).CELLS[cell]


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        if source.strip():
            cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    add("markdown", "intro", text["intro"])
    add("code", "setup", SETUP)
    for week in WEEKS:
        # Without the terminal commands, whose work the cells do.
        guide = re.sub(
            r"(?s)```bash\npython -m research_track\.blocks\.B12\..*?```\n+", "", text[week]
        )
        before, *rest = MARK.split(guide)
        add("markdown", f"{week}-text", before)
        for kind, name, after in zip(rest[::3], rest[1::3], rest[2::3], strict=True):
            add("code", name.replace("_", "-"), code(kind, name, solved))
            if kind == "write" and not solved:
                hint = HINT.match(after)
                answer = hint[0] + "\n" + SOLUTION.format(getsource(reference(name)).strip())
                add("markdown", f"{name.replace('_', '-')}-solution", answer)
                after = after[hint.end() :]
            add("markdown", f"{name.replace('_', '-')}-text", OUTPUT.sub("", after))
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"What-Would-You-Defend_{'solutions' if solved else 'exercises'}.ipynb"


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
