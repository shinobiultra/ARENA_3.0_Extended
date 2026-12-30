"""The guide shows what its cells print, and quotes no other numbers."""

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

from . import build_notebooks, core, w56

SLOT = "\N{MATHEMATICAL LEFT WHITE SQUARE BRACKET}"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# These cells run a model, which `test_qwen.py` covers.
LIVE = {"w56-ask", "w56-own-bill", "w56-map", "w58-yours", "w60-hunt"}
# The guide shows no output for a cell that draws or that waits for something of your own.
NO_OUTPUT = {"w56-map", "w56-yours", "w57-yours", "w58-yours", "w59-yours", "w60-yours"}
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
    "w59": """
print(w59.with_false_alarms(rates, 4))
print(w59.summary_lengths(core.saved("W59")))
""",
    "w60": """
print(*(w60.summary_round(number, with_rival_fixed) for number in range(1, 8)))
print(w60.surest(), w60.in_common())
for rival in (
    lambda lines, total: total % 2,
    lambda lines, total: lines[0][1] == min(price for _, price in lines),
    lambda lines, total: total % 10 == 0,
    lambda lines, total: len(lines[-1][0]),
):
    print(w60.table(w60.against(rival, with_rival_fixed)))
mismatch = w60.against(
    lambda lines, total: (sum(price % 10 for _, price in lines) - total) % 10 != 0,
    with_rival_fixed,
)
print(w60.table(mismatch))
assert round(100 * mismatch["the rival on its own"]["score"], 2) == 74.18
""",
}
# These cells show a week's main result. Here we print the saved one, which is much faster.
# `test_the_saved_result_is_up_to_date` compares it with a new run.
SAVED = {
    name: f'result = core.saved("{name[:3].upper()}")\nprint({name[:3]}.summary(result))'
    for name in ("w57-test", "w58-test", "w59-test", "w60-claim")
}
# Numbers that no cell prints: they belong to the task, or the text works them out.
GIVEN = {
    # our forecast, an example, how sure Qwen is of its two totals for the opening bill, a price on
    # that bill, a sum that the text works out, the pairs of our first try, and the two lotteries
    # by hand (`test_the_two_lotteries_by_hand`)
    "w56": "80 70 78 33 82 109 131 0.78 0.67 0.5226 0.33 0.22 0.0726 88",
    # 6.7 / 0.8 = 8.4, a fifth, the alarms we tried, three times 99, and the bills of each length
    "w57": "8.4 0.2 16 297 400",
    # the largest number for 4 bits, blocks in Qwen, and a cut-off that the cell prints as 0.037
    "w58": "7 24 0.04",
    # a hint
    "w59": "1,000",
    # when we wrote the claim, two models' names, bills for the larger one, its two kinds of
    # numbers, samples, and our bets
    "w60": "08 12 2026 2.5 0.5 1.7 1,200 16 32 20 46 85",
}


@pytest.fixture(scope="module")
def printed():
    """What each cell prints, with the reference solutions filled in."""
    space, found = {}, {}
    plt.switch_backend("Agg")
    for cell in build_notebooks.notebook(solved=True).cells:
        if cell.cell_type != "code" or cell.id in LIVE:
            continue
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(SAVED.get(cell.id, cell.source), cell.id, "exec"), space)  # noqa: S102
        found[cell.id] = out.getvalue()
        plt.close("all")
    for week, code in CHANGED.items():
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(code, space)  # noqa: S102
        found[f"{week}-changed"] = out.getvalue()
    return found


def numbers(text):
    return {number.strip(",") for number in NUMBER.findall(text)}


@pytest.mark.parametrize("week", build_notebooks.WEEKS)
def test_every_number_is_printed_by_a_cell(printed, week):
    text = build_notebooks.sections()[week]
    # Leave out the box with the difficulty, printed output, links, code and week numbers.
    text = re.sub(r"(?s)> ```yaml.*?> ```|```text\n.*?\n```|<!--.*?-->", " ", text)
    text = re.sub(r"\]\([^)]*\)|`[^`]*`|W\d\d", " ", text)
    known = numbers("\n".join(out for cell, out in printed.items() if cell.startswith(week)))
    assert sorted(numbers(text) - known - set(GIVEN[week].split())) == []


def test_the_two_lotteries_by_hand():
    text = build_notebooks.sections()["w56"]
    for way, words in (
        ("cut by the same factor", "The surer total is right {} times in 100"),
        ("dice thrown again", "Now the surer total is right {} times in 100"),
    ):
        first, second = w56.WAYS[way](torch.tensor([0.78, 0.33])).tolist()
        assert words.format(round(100 * first / (first + second))) in text
    assert "Cut by the same factor, and the odds stay 78 to 33." in text
    a, b = 0.78, 0.33
    only_a, only_b = a * (1 - b), b * (1 - a)
    assert f"{a} × {1 - b:.2f} = {only_a:.4f}" in text
    assert f"{b} × {1 - a:.2f} = {only_b:.4f}" in text
    assert f"divide {only_a:.4f} by {only_a:.4f} + {only_b:.4f}" in text
    # The unconditioned probability also includes the chance that neither wins.
    first, second = w56.WAYS["dice thrown again"](torch.tensor([0.78, 0.33])).tolist()
    assert first + second < 1 and round(100 * first) == 70


def test_the_guide_shows_what_the_cells_print(printed):
    shown = build_notebooks.outputs()
    weeks = ((week, build_notebooks.module(week).CELLS) for week in build_notebooks.WEEKS)
    assert shown.keys() == {f"{week}-{cell}" for week, cells in weeks for cell in cells} - NO_OUTPUT
    for cell in shown.keys() - LIVE:
        assert shown[cell] in printed[cell], f"Copy the new output of {cell} into the guide."
    # In a notebook, the cells print it themselves.
    text = "\n".join(cell.source for cell in build_notebooks.notebook(solved=False).cells)
    assert "What it prints" not in text and "```text" not in text


@pytest.mark.filterwarnings("ignore:.*found in sys.modules")
def test_a_command_prints_what_the_guide_shows_below_it(monkeypatch, capsys):
    """A cell can reuse an earlier result. Its command starts from nothing, so we run that, too."""
    shown, typed = build_notebooks.outputs(), build_notebooks.commands()
    assert len(typed) == 15
    for cell, (module, *options) in typed.items():
        # `test_qwen.py` runs these two. Without an option, a command prints a new run of the main
        # result, and `test_the_saved_result_is_up_to_date` compares that number by number.
        if options in (["--ask"], ["--live"], []):
            continue
        monkeypatch.setattr(sys, "argv", [module, *options])
        runpy.run_module(module, run_name="__main__")
        assert shown[cell] in capsys.readouterr().out, (module, *options)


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
