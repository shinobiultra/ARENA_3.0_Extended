"""Generate the learner and worked notebooks from this folder's README.

Each week's section supplies the text. The part above its command introduces the exercise and
the part below it interprets the result. The catalog study at the end of a section stays in
the guide, because it has its own command.
"""

import argparse
import re
from importlib import import_module
from inspect import getsource
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent
# Week -> the function you write. Its module holds the experiment, the check and the mistake.
WEEKS = {
    "W11": "matched_edits",
    "W12": "partners",
    "W13": "outside_scores",
    "W14": "read_elsewhere",
    "W15": "line_and_wave",
}
# Week -> what you can change once you've read the result, and the call to change.
PLAY = {
    "W14": (
        "Push the last word's state along a direction of your choice. How many verbs switch?",
        "w14.push_verbs(length=30, found_after=6, added_after=6)",
    ),
    "W15": (
        "Edit words that start at another place, for example 300 instead of 500.",
        "show(w15, w15.experiment(line_and_wave, start=300))",
    ),
}
CATALOG = "### Bonus · The same question in the catalog"
SOLUTION = "<details><summary>Solution</summary>\n\n```python\n{}\n```\n\n</details>"
SETUP = """
import sys
from pathlib import Path

module = Path("research_track", "blocks", "B03", "gpt2_core.py")
root = next((f for f in (Path.cwd(), *Path.cwd().parents) if (f / module).is_file()), None)
if root is None:
    raise FileNotFoundError("Open this notebook from inside your copy of the ARENA repository.")
sys.path.insert(0, str(root))

from collections.abc import Callable

import torch
from torch import Tensor

from research_track.blocks.B03 import gpt2_core, {modules}

torch.set_num_threads(min(8, torch.get_num_threads()))


def show(week, result):
    result = gpt2_core.readable(result)
    week.draw(result)
    print(week.summary(result))
"""


def sections() -> dict[str, str]:
    """The introduction and each week's GPT-2 study, without the catalog part."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (?=W\d\d)", text)
    weeks = {part[:3]: f"## {part.split(CATALOG)[0].strip()}\n" for part in parts[1:]}
    return {"intro": parts[0], **weeks}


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
        cells.append(make(dedent(source).strip(), id=cell_id))

    text = sections()
    add("markdown", "intro", text["intro"])
    add("code", "setup", SETUP.replace("{modules}", ", ".join(week.lower() for week in WEEKS)))
    for week, name in WEEKS.items():
        module, short = week_module(week), week.lower()
        function = getattr(module, name)
        before, after = re.split(r"(?s)```bash\n.*?```\n", text[week], maxsplit=1)
        debrief, mistake = after.split("**Break it.**")
        run = f"show({short}, {short}.experiment({name}={name}))"
        broken = f"{dedent(module.BROKEN).strip()}\n\n\nshow({short}, {module.BROKEN_RUN})"
        add("markdown", f"{week}-task", before)
        add("code", f"{week}-attempt", getsource(function) if solved else stub(function))
        if not solved:
            add("markdown", f"{week}-solution", SOLUTION.format(getsource(function).strip()))
        add("code", f"{week}-run", f"{short}.check({name})\n{run}")
        add("markdown", f"{week}-debrief", debrief)
        add("markdown", f"{week}-break", f"**Break it.**{mistake}")
        add("code", f"{week}-broken", broken)
        if week in PLAY:
            idea, call = PLAY[week]
            add("markdown", f"{week}-play", f"**Try it yourself.** {idea}")
            add("code", f"{week}-play-run", call)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Geometry-in-GPT-2_{'solutions' if solved else 'exercises'}.ipynb"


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
