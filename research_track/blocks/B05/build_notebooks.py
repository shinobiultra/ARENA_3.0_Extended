"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result.
"""

import argparse
import re
from inspect import getsource, signature
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from . import gpt2_circuits as gpt2

HERE = Path(__file__).parent
WEEKS = {
    "W21": (gpt2.patch_heads, "gpt2.rescue(patch=patch_heads)"),
    "W22": (gpt2.greedy_prune, "gpt2.pruning_orders(prune=greedy_prune)"),
    "W23": (gpt2.mixed_direction, "gpt2.illusion(build=mixed_direction)"),
    "W24": (gpt2.edge_forecast, "gpt2.both_templates(forecast=edge_forecast)"),
    "W25": (gpt2.rank_one_edit, "gpt2.patch_or_edit(edit=rank_one_edit)"),
}
SETUP = """
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

module = Path("research_track", "blocks", "B05", "gpt2_circuits.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

import torch
from torch import Tensor

from research_track.blocks.B05 import exercise_checks, figures
from research_track.blocks.B05 import gpt2_circuits as gpt2

torch.set_num_threads(min(8, torch.get_num_threads()))  # these tensors are small
Head = tuple[int, int]


def show(week, result):
    figures.DRAW[week](gpt2.readable(result))
"""
PLAY = """
## Try it yourself

Write your own sentence. It needs both names before the repeat, and it should end where the
answer belongs. Change the heads too. Does the slot still matter more than the name? Try the
heads 9.9, 9.6 and 10.0, which copy names directly.
"""
PLAY_CODE = """
sentence = "At the {place},{first} sat next to{second}. Then{repeat} offered the {thing} to"
show("W21", gpt2.rescue(sentence, heads=gpt2.S_INHIBITION, patch=patch_heads))
"""
BONUS = """
## ☆ Bonus

- W22 found 27 circuits from 17 heads. Change the threshold to 0.6 and 0.95. When does the order stop mattering?
- W23 built its direction by hand. Train a direction to flip the answer and measure how much of it is silent.
- W24 tested edges into 9.9's query. Test the same heads against 10.0, then compare the sum of the single edges with the joint edit.
- W25 changed layer 5. Repeat it in layer 9. Does the careful edit keep its advantage?
"""


def sections() -> dict[str, str]:
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    return {"intro": parts[0], **{part[:3]: f"## {part}" for part in parts[1:]}}


def stub(function) -> str:
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    return (
        f'def {function.__name__}{signature(function)}:\n    """{text}"""\n'
        "    raise NotImplementedError()"
    ).replace("'", "")


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    add("markdown", "intro", text["intro"])
    add("code", "setup", SETUP)
    for week, (function, run) in WEEKS.items():
        before, after = re.split(r"(?s)```bash\n.*?```\n", text[week], maxsplit=1)
        name = function.__name__
        add("markdown", f"{week}-task", before)
        add("code", f"{week}-attempt", getsource(function) if solved else stub(function))
        add("code", f"{week}-run", f'exercise_checks.check_{name}({name})\nshow("{week}", {run})')
        add("markdown", f"{week}-debrief", after)
    add("markdown", "play", PLAY)
    add("code", "play-run", PLAY_CODE)
    add("markdown", "bonus", BONUS)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Causal-Mechanisms_{'solutions' if solved else 'exercises'}.ipynb"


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
