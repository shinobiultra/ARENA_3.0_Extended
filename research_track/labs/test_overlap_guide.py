"""Every number and code cell in the overlap workshop, against research_track/labs/overlap.py."""

import re
from pathlib import Path

import pytest

from research_track.labs import overlap

GUIDE = Path(overlap.__file__).parents[1] / "guides/math_studio.md"
SECTION = GUIDE.read_text(encoding="utf-8").split('<a id="overlap"></a>')[1].split('<a id="')[0]
PROMPT, HINT, SOLUTION = SECTION.split("<details>")
CODE = re.compile(r"```python\n(.*?)\n```", re.DOTALL)


def rows(text: str, first: str) -> list[list[str]]:
    """The table rows whose first cell starts with these words."""
    lines = [line for line in text.splitlines() if line.startswith(f"| {first}")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_the_visible_tables_are_the_first_setting():
    row = overlap.SETTINGS[0]
    tables = [*rows(PROMPT, "answers ("), *rows(PROMPT, "refuses (")]
    for place, table in enumerate((row.first, row.last, row.both)):
        for (label, *cells), counts in zip((tables[place], tables[place + 3]), table, strict=True):
            assert list(map(int, cells)) == counts
            assert f"({sum(counts)})" in label


def test_the_nine_settings_match_the_code():
    printed = rows(SOLUTION, "InternVL3") + rows(SOLUTION, "Qwen2.5")
    for cells, row in zip(printed, overlap.SETTINGS, strict=True):
        a, b = row.first[0][1], row.last[0][1]
        assert cells == [
            row.model,
            row.asks,
            str(a),
            str(b),
            f"{overlap.shuffle(row.first, row.last)[0]:.1f}",
            "{} to {}".format(*overlap.shared(sum(row.first[0]), a, b)),
            "{} to {}".format(*overlap.interval(*row[2:])),
        ]


def test_the_w38_rows_match_the_saved_grades():
    printed = rows(SOLUTION, "helpful,")
    for cells, (_, _, tables, truth) in zip(printed, overlap.known_cases(), strict=True):
        first, last, _ = tables
        assert cells[1:] == [
            str(first[0][1]),
            str(last[0][1]),
            f"{overlap.shuffle(first, last)[0]:.1f}",
            "{} to {}".format(*overlap.shared(38, first[0][1], last[0][1])),
            "{} to {}".format(*overlap.interval(*tables)),
            str(truth),
        ]


def test_both_ends_split_the_775_answers():
    row = overlap.SETTINGS[0]
    printed = [*rows(SOLUTION, "Fewest"), *rows(SOLUTION, "Most")]
    for (_, *cells), x in zip(printed, overlap.interval(*row[2:]), strict=True):
        both, only_first, only_last, never = map(int, cells)
        assert both == x and both + only_first + only_last + never == 775
        assert (both + only_first, both + only_last) == (256, 187)


def test_the_starter_waits_for_you_and_the_solution_passes(capsys):
    [starter], [answer] = CODE.findall(PROMPT), CODE.findall(SOLUTION)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102
    given, _, _ = starter.partition("def interval")
    env: dict = {}
    exec(f"{given}\n{answer}\ncheck(interval)", env)  # noqa: S102
    env["known"](env["interval"])
    env["draw"](env["interval"])
    assert "passed" in capsys.readouterr().out


def test_no_result_shows_before_the_solution():
    for text in (PROMPT, HINT):
        for number in ("143", "155", "61.8", "62 ", "73", "5 to 57", "24 to 24", "21", "150"):
            assert number not in text
