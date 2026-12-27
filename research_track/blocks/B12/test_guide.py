"""The guide only quotes numbers that its own cells print, and the mistakes do what it says."""

import contextlib
import io
import json
import re
import runpy
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("nbformat")

import matplotlib.pyplot as plt

from . import build_notebooks, core

SLOT = "\N{MATHEMATICAL LEFT WHITE SQUARE BRACKET}"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# These cells run a model, which `test_qwen.py` covers.
LIVE = {"w56-ask", "w56-own-bill", "w56-map", "w58-test", "w58-yours", "w60-hunt"}
# What a learner gets after changing a cell in the way that the text proposes.
CHANGED = {
    "w56": """
print(round(100 * core.auroc(home.first, home.wrong)))
print(round(100 * same_bill(home.first, home.wrong, home.bill).mean().item()))
""",
    "w57": """
for alarm in (
    lambda part: part.doubt * part.said,
    lambda part: 1000 * (part.said > 99 * part.lines) + part.doubt,
):
    print(w57.yours(euros_lost, alarm, final=True))
""",
    "w58": """
print(w58.summary(core.saved("W58")))
""",
    "w59": """
print(w59.with_false_alarms(rates, 4))
print(w59.summary_lengths(core.saved("W59")))
""",
    "w60": """
print(*(w60.summary_round(number, with_rival_fixed) for number in range(1, 8)))
print(w60.surest())
for rival in (
    lambda lines, total: total % 2,
    lambda lines, total: lines[0][1] == min(price for _, price in lines),
    lambda lines, total: total % 10 == 0,
    lambda lines, total: len(lines[-1][0]),
    lambda lines, total: (sum(price for _, price in lines) - total) % 10 == 0,
):
    print(w60.table(w60.against(rival, with_rival_fixed)))
""",
}
# These cells show a week's main result. Here we print the saved one, which is much faster.
# `test_the_saved_result_is_up_to_date` compares it with a new run.
SAVED = {
    name: f'result = core.saved("{name[:3].upper()}")\nprint({name[:3]}.summary(result))'
    for name in ("w56-test", "w57-test", "w59-test", "w60-claim")
}
# Numbers that no cell prints: they belong to the task, or the text works them out.
GIVEN = {
    # a hint, our forecast and its date, an example, how sure Qwen is of its two totals for the
    # opening bill, the prices of that bill, a sum that the text works out, and our first try
    "w56": "1 27 2026 80 70 78 33 11 56 82 5 109 131",
    # F1, 20 of 100, 14.7 - 6.7, 6.7 / 0.8, the alarms we tried, three times 99, bills per length
    "w57": "1 0.2 8 8.4 16 297 400",
    # the largest number for 8 and 4 bits, blocks in Qwen, millions of weights, your own sample, and
    # a cut-off that the cell prints as 0.037
    "w58": "127 7 24 358 16 0.04",
    # a hint, two differences, a ratio and a product from the table, and the cut-off from W58
    "w59": "1,000 25 22 1.6 19 30",
    # when we wrote the claim, two models' names, bills for the larger one, its check in 32 bits,
    # dice, and our bets
    "w60": "08 12 2026 2.5 0.5 1.7 1,200 16 32 420 74 77 20 46 85",
}


@pytest.fixture(scope="module")
def printed():
    """What the cells of each week print, with the reference solutions filled in."""
    space: dict = {}
    found = {week: "" for week in build_notebooks.WEEKS}
    plt.switch_backend("Agg")
    for cell in build_notebooks.notebook(solved=True).cells:
        if cell.cell_type != "code" or cell.id in LIVE:
            continue
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(SAVED.get(cell.id, cell.source), cell.id, "exec"), space)  # noqa: S102
        name = cell.id.replace("-", "_")
        week = build_notebooks.WRITE.get(name, cell.id[:3])
        if week in found:
            found[week] += out.getvalue()
        plt.close("all")
    for week, code in CHANGED.items():
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(code, space)  # noqa: S102
        found[week] += out.getvalue()
    return found


def numbers(text):
    return {number.strip(",") for number in NUMBER.findall(text)}


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_every_number_is_printed_by_a_cell(printed, week):
    text = build_notebooks.sections()[week]
    # Leave out links, code, week numbers and the box with the difficulty.
    text = re.sub(r"(?s)> ```yaml.*?> ```|<!--.*?-->|\]\([^)]*\)|`[^`]*`|W\d\d", " ", text)
    assert sorted(numbers(text) - numbers(printed[week]) - set(GIVEN[week].split())) == []


def test_the_bonus_on_other_words_quotes_its_command():
    guide = (core.HERE / "README.md").read_text(encoding="utf-8")
    bonus = guide.split("### Bonus · Other words")[1].split("</details>")[0]
    bonus = re.sub(r"(?s)```.*?```", "", bonus)
    assert numbers(bonus) - {"34", "57", "28"} <= numbers(build_notebooks.module("w59").wordings())


def leaves(value, path=()):
    """Every number and word in a result, with the keys that lead to it."""
    if not isinstance(value, (dict, list)):
        return {path: value}
    items = value.items() if isinstance(value, dict) else enumerate(value)
    return {k: v for key, item in items for k, v in leaves(item, (*path, key)).items()}


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_saved_result_is_up_to_date(week):
    new = leaves(core.readable(build_notebooks.module(week).experiment()))
    old = leaves(core.saved(week.upper()))
    assert new.keys() == old.keys()
    for path, value in new.items():
        same = pytest.approx(old[path], abs=1e-4) if isinstance(value, float) else old[path]
        assert value == same, path


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_the_figure_draws(week):
    figure = build_notebooks.module(week).draw(core.saved(week.upper()))
    assert figure.axes
    plt.close(figure)


def test_the_week_pages_have_the_names_of_the_guide():
    here = build_notebooks.HERE
    weeks = json.loads((here / "weeks.json").read_text(encoding="utf-8"))["weeks"]
    headings = re.findall(r"(?m)^## (W\d\d) · (.+)$", (here / "README.md").read_text("utf-8"))
    assert {week: row["name"] for week, row in weeks.items()} == dict(headings)


def test_other_pages_find_the_exercise_of_w57():
    here = build_notebooks.HERE
    guide = (here / "README.md").read_text(encoding="utf-8")
    # "Write the comparison" shows EXERCISE.md. Without that file, it would start at this heading.
    assert (here / "EXERCISE.md").is_file()
    week = next(part for part in re.split(r"(?m)^## ", guide) if part.startswith("W57"))
    assert "`solve(" in week.split("\n### Exercise ")[1]
    # The list of blocks links to a heading of this guide.
    titles = re.findall(r"(?m)^#+ (.+)$", guide)
    anchors = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}
    listed = (here.parent / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"B12/README\.md#([\w-]+)", listed)
    assert links and set(links) <= anchors


def test_the_guide_has_no_open_slots():
    assert SLOT not in (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.mark.filterwarnings("ignore:.*found in sys.modules")
def test_every_command_in_the_guide_exists(monkeypatch, capsys):
    """Each option that the guide uses is one that the module knows."""
    guide = (core.HERE / "README.md").read_text(encoding="utf-8")
    used: dict[str, set[str]] = {}
    for module, rest in re.findall(r"(?m)^python -m (research_track\.\S+)(.*)", guide):
        used.setdefault(module, set()).update(re.findall(r"--[a-z-]+", rest.split("#")[0]))
    assert len(used) == 7
    for module, options in used.items():
        monkeypatch.setattr(sys, "argv", [module, "--help"])
        with pytest.raises(SystemExit):
            runpy.run_module(module, run_name="__main__")
        known = set(re.findall(r"--[a-z-]+", capsys.readouterr().out))
        assert options <= known, module
