"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result. The badge-model study at the end of a section stays in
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
    "W26": "without_patching",
    "W27": "push_forward",
    "W28": "recall",
    "W29": "swap_test",
    "W30": "choose_threshold",
}
# Week -> the function of its second exercise, in the module w<week>b.
SECOND: dict[str, str] = {
    "W26": "sum_without_meeting",
    "W27": "name_alone",
    "W28": "luck",
    "W29": "two_places",
    "W30": "wrong_in_top",
}
# Exercise -> what to try next, the call, and what comes out (if it isn't obvious).
PLAY = {
    "W28b": (
        "Keep only the first two of SmolLM2's five early depths. Does SmolLM2's top ten still beat its luck?",
        'show(w28b, w28b.experiment(luck, models=["SmolLM2"], first=2))',
        "Yes, and more clearly: 65% against 39%. Extra depths raise the luck as well as the score.",
    ),
    "W30": (
        (
            "Choose the threshold on endings of your own. Can any set keep the promise after "
            "*by accident*? What does it cost?"
        ),
        'w30.try_calibration([" again"])',
        (
            "Only by silence. With *again*, 65 answers get through after *by accident*, all wrong. "
            "Choose on *by accident* itself, and the threshold rises to 0.999: no answer there, and "
            "only 37 of 120 right answers on plain sentences instead of 112."
        ),
    ),
}
SECOND_HEADING = "### Second exercise"
LOOKING_BACK = "### Looking back"
BADGE = "### Bonus · The same question in the badge model"
ANSWER = "<details><summary>Answer</summary>\n\n{}\n\n</details>"
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B06", "gpt2_core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections.abc import Callable

import torch
from torch import Tensor

from research_track.blocks.B06 import (
    gpt2_core,
    {modules},
)

torch.set_num_threads(min(8, torch.get_num_threads()))


results = {}


def show(week, result):
    result = gpt2_core.readable(result)
    results[week] = results.get(week, {}) | result
    week.draw(result)
    print(week.summary(result))


def show_more(week):
    # What answers a question that comes after the first printout
    print(week.more(results[week]))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's GPT-2 study, without the badge-model part."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3]: f"## {part.split(BADGE)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


def exercises() -> dict[str, str]:
    """Exercise -> function. W01 is a week's first exercise and W01b its second."""
    found = {}
    for week, name in WEEKS.items():
        found[week] = name
        if week in SECOND:
            found[f"{week}b"] = SECOND[week]
    return found


def exercise_text(exercise: str) -> str:
    """The part of a week's section that belongs to one of its exercises."""
    first, heading, second = (
        sections()[exercise[:3]].partition(LOOKING_BACK)[0].partition(SECOND_HEADING)
    )
    return heading + second if exercise.endswith("b") else first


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
    add("code", "setup", SETUP.replace("{modules}", modules))
    for exercise, name in exercises().items():
        module, short = week_module(exercise), exercise.lower()
        function = getattr(module, name)
        before, after = re.split(r"(?s)```bash\n.*?```\n", exercise_text(exercise), maxsplit=1)
        debrief, _, mistake = after.partition("**Break it.**")
        run = f"show({short}, {short}.experiment({name}={name}))"
        add("markdown", f"{exercise}-task", before)
        add("code", f"{exercise}-attempt", getsource(function) if solved else stub(function))
        if not solved:
            add("markdown", f"{exercise}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{exercise}-run", f"{short}.check({name})\n{run}")
        # A Python block in the guide's debrief is a second run, so it gets a cell of its own.
        first, *again = re.split(r"(?s)```python\n(.*?)```\n", debrief)
        add("markdown", f"{exercise}-debrief", first)
        if again:
            call, second = again
            add("code", f"{exercise}-again-run", call)
            add("markdown", f"{exercise}-again", second)
        if mistake:
            broken = f"{dedent(module.BROKEN).strip()}\n\n\nshow({short}, {module.BROKEN_RUN})"
            add("markdown", f"{exercise}-break", f"**Break it.**{mistake}")
            add("code", f"{exercise}-broken", broken)
        if exercise in PLAY:
            idea, call, *answer = PLAY[exercise]
            add("markdown", f"{exercise}-play", f"**Try it yourself.** {idea}")
            add("code", f"{exercise}-play-run", call)
            if answer:
                add("markdown", f"{exercise}-play-answer", ANSWER.format(*answer))
    closing = text[list(WEEKS)[-1]].partition(LOOKING_BACK)[2]
    if closing:
        add("markdown", "looking-back", LOOKING_BACK + closing)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Reading-Hidden-States_{'solutions' if solved else 'exercises'}.ipynb"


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
