"""Generate the learner and worked notebooks from this folder's README.

The README holds the text. An invisible anchor such as `<a id="w36-cell-run"></a>` marks the place
of a code cell, and the week's module holds its code in `CELLS`. `<a id="w36-write-influence"></a>`
marks the place where you write that function, and its hint comes right behind it. The toy study at
the end of a section stays in the guide. While the README has an open placeholder, nothing is built.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
WEEKS = ("W36", "W37", "W38", "W39", "W40")
TOY = "### Bonus · The same question in the toy model"
MARK = re.compile(r'<a id="w\d\d-(cell|write)-([a-z0-9-]+)"></a>\n?')
HINT = re.compile(r"\s*<details><summary>Hint</summary>\n.*?\n</details>\n", re.DOTALL)
OPEN = re.compile(r"\b[A-Z0-9]+_TEXT\b|⟦[^⟧]*⟧|\b(?:TODO|HARDWARE|LOOKING_BACK)\b")
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B08", "core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

from research_track.blocks.B08 import core, sources, w36, w37, w38, w39, w40
from research_track.blocks.B08.w37 import COINS, NO_SENTENCE, REQUEST, WORDINGS
from research_track.blocks.B08.w38 import NONE, RIGHT, WRONG

torch.set_num_threads(min(8, torch.get_num_threads()))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's study, without the toy-model part."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    if left := sorted(set(OPEN.findall(text))):
        raise ValueError(f"The README still has placeholders: {', '.join(left)}")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3]: f"## {part.split(TOY)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


def week_module(week: str):
    return import_module(f".{week.lower()}", __package__)


def stub(function) -> str:
    """The function's header and the first paragraph of its docstring."""
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    header = getsource(function).split('"""')[0].rstrip()
    return f'{header}\n    """{text}"""\n    raise NotImplementedError()'


def without_commands(text: str) -> str:
    """The notebook has cells instead of the guide's shell commands."""
    return re.sub(r"(?s)```bash\n.*?```\n", "", text)


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        source = dedent(source).strip()
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        if source:
            cells.append(make(source, id=cell_id))

    text = sections()
    add("markdown", "intro", without_commands(text["intro"]))
    add("code", "setup", SETUP)
    for week in WEEKS:
        module = week_module(week)
        pieces = MARK.split(without_commands(text[week]))
        add("markdown", f"{week}-open", pieces[0])
        for kind, name, after in zip(pieces[1::3], pieces[2::3], pieces[3::3], strict=True):
            name = name.replace("-", "_")
            if kind == "cell":
                add("code", f"{week}-{name}", module.CELLS[name])
            else:
                function = getattr(module, name)
                add(
                    "code",
                    f"{week}-write-{name}",
                    getsource(function) if solved else stub(function),
                )
                hint = HINT.match(after)
                if hint is None:
                    raise ValueError(
                        f"{week}: put a hint right behind the place where you write {name}"
                    )
                if not solved:
                    add("markdown", f"{week}-hint-{name}", hint[0])
                    add(
                        "markdown",
                        f"{week}-solution-{name}",
                        SOLUTION.format(getsource(function).strip()),
                    )
                after = after[hint.end() :]
            add("markdown", f"{week}-after-{kind}-{name}", after)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Unmentioned-Influence_{'solutions' if solved else 'exercises'}.ipynb"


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
