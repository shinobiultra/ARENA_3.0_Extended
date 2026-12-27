"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result.
"""

import argparse
import re
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from . import gpt2_circuits as gpt2

HERE = Path(__file__).parent
WEEKS = {
    "W21": (gpt2.patch_heads, "gpt2.rescue(patch=patch_heads)"),
    "W22": (gpt2.greedy_prune, "gpt2.pruning_orders(prune=greedy_prune)"),
    "W23": (gpt2.mixed_direction, "gpt2.illusion(build=mixed_direction)"),
    "W24": (gpt2.edge_forecast, "gpt2.three_sentences(forecast=edge_forecast)"),
    "W25": (gpt2.rank_one_edit, "gpt2.patch_or_edit(edit=rank_one_edit)"),
}
# Each mistake runs on the real experiment, and its exercise check has to reject it.
BROKEN = {
    "W21": (
        """
        def broken_patch_heads(output, donor, heads):
            return donor.clone()
        """,
        "gpt2.rescue(patch=broken_patch_heads)",
    ),
    "W22": (
        """
        def broken_greedy_prune(order, score, threshold):
            def without(head):
                return tuple(other for other in order if other != head)

            return tuple(sorted(head for head in order if score(without(head)) < threshold))
        """,
        "gpt2.pruning_orders(orders=2, prune=broken_greedy_prune)",
    ),
    "W23": (
        """
        def broken_mixed_direction(difference, gradient, output_matrix):
            silent, active = difference / difference.norm(), gradient / gradient.norm()
            mixed = silent + active
            return {"silent": silent, "active": active, "mixed": mixed / mixed.norm()}
        """,
        "gpt2.illusion(build=broken_mixed_direction)",
    ),
    "W24": (
        """
        def broken_edge_forecast(margin, changes):
            unedited = margin(torch.zeros_like(changes[0]))
            return torch.stack([margin(change) - unedited for change in changes])
        """,
        "gpt2.three_sentences(forecast=broken_edge_forecast)",
    ),
    "W25": (
        """
        def broken_rank_one_edit(key, value, second_moment=None):
            reader = key if second_moment is None else torch.linalg.solve(second_moment, key)
            return torch.outer(reader, value)
        """,
        "gpt2.patch_or_edit(edit=broken_rank_one_edit)",
    ),
}
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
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

from research_track.blocks.B05 import exercise_checks, figures, summaries
from research_track.blocks.B05 import gpt2_circuits as gpt2

torch.set_num_threads(min(8, torch.get_num_threads()))  # these tensors are small
Head = tuple[int, int]


def show(week, result):
    result = gpt2.readable(result)
    figures.DRAW[week](result)
    print(summaries.SUMMARY[week](result))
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

- Start W22 from the same set of candidate heads. Change the threshold to 0.6 and 0.95. When does the order stop mattering?
- W23 built its direction by hand. Train a direction to flip the answer and measure how much of it is silent.
- W24 tested edges into 9.9's query. Test the same heads against 10.0, then compare the sum of the single edges with the joint edit.
- W25 changed layer 5. Repeat it with `layer=9`. Does the careful edit keep its advantage?
"""


def sections() -> dict[str, str]:
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    return {"intro": parts[0], **{part[:3]: f"## {part}" for part in parts[1:]}}


def stub(function) -> str:
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    header = getsource(function).split('"""')[0].rstrip()
    return f'{header}\n    """{text}"""\n    raise NotImplementedError()'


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
        if not solved:
            add("markdown", f"{week}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{week}-run", f'exercise_checks.check_{name}({name})\nshow("{week}", {run})')
        debrief, mistake = after.split("**Break it.**")
        source, broken_run = BROKEN[week]
        add("markdown", f"{week}-debrief", debrief)
        add("markdown", f"{week}-break", f"**Break it.**{mistake}")
        add("code", f"{week}-broken", f'{dedent(source).strip()}\n\n\nshow("{week}", {broken_run})')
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
