"""Generate the exercises and the solutions notebook from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and the
part below it interprets the result. The toy study at the end of a section stays in the guide,
because it has its own command.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
# Week -> the functions you write. The week's module holds the experiment, checks and mistake.
WEEKS = {
    "W41": ("think", "by_steps"),
    "W42": ("fit_reader", "steps_ahead"),
    "W43": ("make_twin", "swap"),
}
BONUS = "### Bonus · "
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = '''
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B09", "core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F  # noqa: F401
from torch import Tensor

from research_track.blocks.B09 import core, {modules}
from research_track.blocks.B09.loops import NAMES, deal, train  # noqa: F401

torch.set_num_threads(1)  # these networks are so small that one thread is fastest


def show(week, result):
    """Print the week's main table and draw its figure."""
    result = core.readable(result)
    print(week.summary(result))
    week.draw(result)


def details(week, result):
    """Print the smaller tables: controls, rivals, every seed."""
    print(week.details(core.readable(result)))
'''


def sections() -> dict[str, str]:
    """The introduction and each week's study, without the toy study below it."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3]: f"## {part.split(BONUS)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


def week_module(week: str):
    return import_module(f".{week.lower()}", __package__)


def stub(function) -> str:
    """The function's header and docstring, without its body."""
    source = getsource(function)
    header, docstring = source.split('"""')[:2]
    return f'{header}"""{docstring}"""\n    raise NotImplementedError()'


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    modules = ", ".join(week.lower() for week in WEEKS)
    add("markdown", "intro", text["intro"])
    setup = SETUP.replace("{modules}", modules)
    # The learner's own functions need all the imports, so the exercises may not use them all yet
    add("code", "setup", setup.replace("  # noqa: F401", "") if solved else setup)
    for week, names in WEEKS.items():
        module, short = week_module(week), week.lower()
        before, after = re.split(r"(?s)```bash\n.*?```\n", text[week], maxsplit=1)
        debrief, mistake = after.split("**Break it.**")
        add("markdown", f"{week}-task", before)
        for name in names:
            function = getattr(module, name)
            code = getsource(function).strip() if solved else stub(function)
            add("code", f"{week}-{name}", f"{code}\n\n\n{short}.check({name})")
            if not solved:
                solution = SOLUTION.format(getsource(function).strip())
                add("markdown", f"{week}-{name}-solution", solution)
        given = ", ".join(f"{name}={name}" for name in names)
        run = f"{short}_result = {short}.experiment({given}, {module.QUICK})"
        add("code", f"{week}-run", f"{run}\nshow({short}, {short}_result)")
        add("markdown", f"{week}-debrief", debrief)
        add("markdown", f"{week}-break", f"**Break it.**{mistake}")
        add("code", f"{week}-broken", f"{dedent(module.BROKEN).strip()}\n\n\n{module.BROKEN_RUN}")
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Unreported-Alternatives_{'solutions' if solved else 'exercises'}.ipynb"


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
