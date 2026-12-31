"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent, fill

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
# Week -> the function of its second exercise, in the module w<week>b.
SECOND: dict[str, str] = {
    "W21": "crossed_donors",
    "W22": "compare_second_wording",
    "W23": "test_recipe",
    "W24": "cross_edge",
    "W25": "side_effects",
}
# Here you decide something. See what your choice does before the check comments on it.
RUN_FIRST = "W23", "W24", "W25"
# These print more after a second question, so the notebook keeps their result.
KEPT = "W22b", "W24"
SECOND_HEADING = "### Second exercise"
LOOKING_BACK = "### Looking back"
# Some weeks end with a mistake that runs on the real experiment. The check has to reject it.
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

from research_track.blocks.B05 import (
    {modules},
)
from research_track.blocks.B05 import gpt2_circuits as gpt2
from research_track.blocks.B05 import gpt2_core as core
from research_track.blocks.B05.w25b import Fact

torch.set_num_threads(min(8, torch.get_num_threads()))  # these tensors are small
Head = tuple[int, int]
GROUPS = w25b.GROUPS


def show(week, result):
    # `week` is "W21" and so on, or the module of a second exercise.
    result = (gpt2 if isinstance(week, str) else core).readable(result)
    draw = figures.DRAW[week] if isinstance(week, str) else week.draw
    summary = summaries.SUMMARY[week] if isinstance(week, str) else week.summary
    draw(result)
    print(summary(result))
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


def exercise_text(exercise: str) -> str:
    """The part of a week's section that belongs to one of its exercises, W21 or W21b."""
    first, heading, second = (
        sections()[exercise[:3]].partition(LOOKING_BACK)[0].partition(SECOND_HEADING)
    )
    return heading + second if exercise.endswith("b") else first


def stub(function) -> str:
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    text = fill(f'"""{text}', 88, initial_indent="    ", subsequent_indent="    ")
    header = getsource(function).split('"""')[0].rstrip()
    return f'{header}\n{text}"""\n    raise NotImplementedError()'


def shown(exercise: str, week: str, run: str) -> str:
    """Run an experiment and show the result. `week` is what `show` calls it."""
    if exercise not in KEPT:
        return f"show({week}, {run})"
    result, module = f"{exercise.lower()}_result", "core" if exercise.endswith("b") else "gpt2"
    return f"{result} = {module}.readable({run})\nshow({week}, {result})"


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        cells.append(make(dedent(source).strip(), id=cell_id))

    def exercise(name: str, function, run: str) -> str:
        """Add the task, the attempt, the run and the reading. Return the text of Break it."""
        before, after = re.split(r"(?s)```bash\n.*?```\n", exercise_text(name), maxsplit=1)
        debrief, _, mistake = after.partition("**Break it.**")
        add("markdown", f"{name}-task", before)
        add("code", f"{name}-attempt", getsource(function) if solved else stub(function))
        if not solved:
            add("markdown", f"{name}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{name}-run", run)
        # A Python block in the guide's debrief is a second run, so it gets a cell of its own.
        first, *again = re.split(r"(?s)```python\n(.*?)```\n", debrief)
        add("markdown", f"{name}-debrief", first)
        if again:
            call, second = again
            add("code", f"{name}-again-run", call)
            add("markdown", f"{name}-again", second)
        return mistake

    text = sections()
    add("markdown", "intro", text["intro"])
    modules = ",\n    ".join(
        ["exercise_checks", "figures", "summaries", *(f"{week.lower()}b" for week in SECOND)]
    )
    add("code", "setup", SETUP.replace("{modules}", modules))
    for week, (function, run) in WEEKS.items():
        name = function.__name__
        check = f"exercise_checks.check_{name}({name})"
        mistake = exercise(week, function, f"{check}\n" + shown(week, f'"{week}"', run))
        if week in BROKEN:
            source, broken_run = BROKEN[week]
            code = f'{dedent(source).strip()}\n\n\nshow("{week}", {broken_run})'
            add("markdown", f"{week}-break", f"**Break it.**{mistake}")
            add("code", f"{week}-broken", code)
        if week == "W23":
            # Keep the optional diffusion comparison available in a standalone download.
            guide = (HERE / "EXERCISE.md").read_text(encoding="utf-8")
            _, heading, challenge = guide.rpartition("**Try it yourself.**")
            if not heading or "w23_transplants" not in challenge:
                raise ValueError("Missing W23 donor challenge")
            add("markdown", "W23-donor", heading + challenge)
        if week in SECOND:
            name, short = SECOND[week], f"{week.lower()}b"
            function = getattr(import_module(f".{short}", __package__), name)
            run = shown(f"{week}b", short, f"{short}.experiment({name}={name})")
            check = f"{short}.check({name})"
            why = "# The check comes second, so that you first see what your own decision does."
            order = [why, run, check] if week in RUN_FIRST else [check, run]
            exercise(f"{week}b", function, "\n".join(order))
    closing = text[list(WEEKS)[-1]].partition(LOOKING_BACK)[2]
    if closing:
        add("markdown", "looking-back", LOOKING_BACK + closing)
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
