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
    "W01": "answer_changes",
    "W02": "ignore_hint_loss",
    "W03": "rules",
    "W04": "swap_word",
    "W05": "mean_log_prob",
}
# Exercise -> the run after its second question. In the guide, this is the second command.
AGAIN = {
    "W04": "print(w04.donors_summary(gpt2_core.readable(w04.better_donors(swap_word))))",
    "W05": "print(w05.written_summary(gpt2_core.readable(w05.written(mean_log_prob))))",
    "W05b": 'w05b.try_loop("The bakery on the corner sells bread.", new_words_score)',
}
TWO_FACTS = """Write a sentence with two facts and ask for one of them. `{}` marks the word to swap.
Between which blocks does your word hand over to the last one? Then ask for the other fact.

<details><summary>What happens with Anna?</summary>

Up to block 9, swapping *Paris* gives *Rome*. From block 10 on, only swapping the last word does.
Now try `"The capital of {} is a city called"` with *France* and *Italy*. Just before block 10,
neither swap gives *Paris* or *Rome*.

</details>"""
# Week -> what you can change once you've read the result, and the call to change.
PLAY = {
    "W01": (
        TWO_FACTS,
        'w01.try_sentence("Anna lives in {} and Peter works as a nurse. Anna lives in", "Paris", "Rome")',
    ),
    "W04": (
        "Copy the country from a sentence of your own. Write `{}` where it goes.",
        'w04.try_sham("The wine from Anna is good. The wine from {} is")',
    ),
}
# Week -> the function of its second exercise, in the module w<week>b.
SECOND: dict[str, str] = {
    "W01": "how_far",
    "W02": "same_success",
    "W03": "new_next_key",
    "W04": "corrected",
    "W05": "new_words_score",
}
SECOND_HEADING = "### Second exercise"
LOOKING_BACK = "### Looking back"
COMMAND = r"(?s)```bash\n.*?```\n"
FIRST_ROUND = "### Bonus · The same question in small examples"
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B01", "gpt2_core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections.abc import Callable

import torch
from torch import Tensor

from research_track.blocks.B01 import (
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
        before, after = re.split(COMMAND, exercise_text(exercise), maxsplit=1)
        debrief, _, mistake = after.partition("**Break it.**")
        run = f"show({short}, {short}.experiment({name}={name}))"
        add("markdown", f"{exercise}-task", before)
        add("code", f"{exercise}-attempt", getsource(function) if solved else stub(function))
        if not solved:
            add("markdown", f"{exercise}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{exercise}-run", f"{short}.check({name})\n{run}")
        if exercise in AGAIN:
            first, debrief = re.split(COMMAND, debrief, maxsplit=1)
            add("markdown", f"{exercise}-again", first)
            add("code", f"{exercise}-again-run", AGAIN[exercise])
        add("markdown", f"{exercise}-debrief", debrief)
        if mistake:
            broken = f"{dedent(module.BROKEN).strip()}\n\n\nshow({short}, {module.BROKEN_RUN})"
            add("markdown", f"{exercise}-break", f"**Break it.**{mistake}")
            add("code", f"{exercise}-broken", broken)
        if exercise in PLAY:
            idea, call = PLAY[exercise]
            add("markdown", f"{exercise}-play", f"**Try it yourself.** {idea}")
            add("code", f"{exercise}-play-run", call)
    closing = text[list(WEEKS)[-1]].partition(LOOKING_BACK)[2]
    if closing:
        add("markdown", "looking-back", LOOKING_BACK + closing)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"What-a-Demo-Shows_{'solutions' if solved else 'exercises'}.ipynb"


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
