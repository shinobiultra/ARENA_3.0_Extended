"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result. The first-round study at the end of a section stays in
the guide, because it has its own command.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent, fill

import nbformat as nbf

HERE = Path(__file__).parent
# Week -> the function you write. Its module holds the experiment, the check and the mistake.
WEEKS = {
    "W16": "copy_and_control",
    "W17": "yardsticks",
    "W18": "shares",
    "W19": "find_feature",
    "W20": "both_ways",
}
# Week -> the function of its second exercise, in the module w<week>b.
SECOND: dict[str, str] = {
    "W16": "natural_noise",
    "W17": "rival",
    "W18": "rebuild",
    "W19": "what_helps",
    "W20": "own_and_borrowed",
}
# Week -> a function that carries its second exercise further, in the module w<week>c.
THIRD = {"W17": "swap_halves"}
SECOND_HEADING, THIRD_HEADING = "### Second exercise", "\n#### "
LOOKING_BACK = "### Looking back"
FIRST_ROUND = "### Bonus · The same question with a planted dictionary"
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import sys
from collections.abc import Callable
from itertools import combinations{unused}
from pathlib import Path

module = Path("research_track", "blocks", "B04", "gpt2_core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

import torch
import torch.nn.functional as F
from torch import Tensor

from research_track.blocks.B04 import (
    gpt2_core,
    {modules},
)

torch.set_num_threads(min(8, torch.get_num_threads()))


def show(week, result):
    result = gpt2_core.readable(result)
    week.draw(result)
    print(week.summary(result))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's GPT-2 study, without the first-round part."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3]: f"## {part.split(FIRST_ROUND)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


def exercises() -> dict[str, str]:
    """Exercise -> function. W01 is a week's first exercise, W01b its second, and W01c goes on."""
    found = {}
    for week, name in WEEKS.items():
        found[week] = name
        for letter, functions in (("b", SECOND), ("c", THIRD)):
            if week in functions:
                found[week + letter] = functions[week]
    return found


def exercise_text(exercise: str) -> str:
    """The part of a week's section that belongs to one of its exercises."""
    first, heading, second = (
        sections()[exercise[:3]].partition(LOOKING_BACK)[0].partition(SECOND_HEADING)
    )
    second, further, third = second.partition(THIRD_HEADING)
    return {"b": heading + second, "c": further + third}.get(exercise[3:], first)


def week_module(week: str):
    return import_module(f".{week.lower()}", __package__)


def stub(function) -> str:
    text = " ".join((function.__doc__ or "").split("\n\n")[0].split())
    text = fill(f'"""{text}', 88, initial_indent="    ", subsequent_indent="    ")
    header = getsource(function).split('"""')[0].rstrip()
    return f'{header}\n{text}"""\n    raise NotImplementedError()'


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def add(kind: str, cell_id: str, source: str) -> None:
        make = nbf.v4.new_code_cell if kind == "code" else nbf.v4.new_markdown_cell
        cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    add("markdown", "intro", text["intro"])
    modules = ",\n    ".join(exercise.lower() for exercise in exercises())
    # In the exercises, only the learner's own code needs this import.
    unused = "" if solved else "  # noqa: F401 (you need it in W18)"
    add("code", "setup", SETUP.replace("{modules}", modules).replace("{unused}", unused))
    for exercise, name in exercises().items():
        module, short = week_module(exercise), exercise.lower()
        function = getattr(module, name)
        before, after = re.split(r"(?s)```bash\n.*?```\n", exercise_text(exercise), maxsplit=1)
        debrief, _, mistake = after.partition("**Break it.**")
        call = f"{short}.experiment({name}={name})"
        run = f"show({short}, {call})"
        debrief, *last = re.split(r"(?s)```bash\n.*?```\n", debrief, maxsplit=1)
        if last:  # the learner looks at the same result once more, in another way
            run = f"result = {call}\nprint({short}.summary(result))"
        add("markdown", f"{exercise}-task", before)
        add("code", f"{exercise}-attempt", getsource(function) if solved else stub(function))
        if not solved:
            add("markdown", f"{exercise}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{exercise}-run", f"{short}.check({name})\n{run}")
        add("markdown", f"{exercise}-debrief", debrief)
        for answer in last:
            add("code", f"{exercise}-last", module.LAST_CELL)
            add("markdown", f"{exercise}-last-debrief", answer)
        if mistake:
            broken = f"{dedent(module.BROKEN).strip()}\n\n\nshow({short}, {module.BROKEN_RUN})"
            add("markdown", f"{exercise}-break", f"**Break it.**{mistake}")
            add("code", f"{exercise}-broken", broken)
    closing = text[list(WEEKS)[-1]].partition(LOOKING_BACK)[2]
    if closing:
        add("markdown", "looking-back", LOOKING_BACK + closing)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"GPT-2-Dictionaries_{'solutions' if solved else 'exercises'}.ipynb"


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
