"""Every number and code cell in the overlap workshop, against research_track/labs/overlap.py."""

import re
from math import comb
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


def test_the_eight_groups_add_up_to_the_three_tables():
    row = overlap.SETTINGS[0]
    names = ("answers", "refuses")
    lines = [line for line in SOLUTION.splitlines() if re.match(r"\| (answers|refuses) \|", line)]
    assert len(lines) == 8
    low, high = overlap.interval(*row[2:])
    for x in range(low - 1, high + 2):
        groups = {}
        for line in lines:
            *keys, count = [cell.strip() for cell in line.strip("|").split("|")]
            groups[tuple(map(names.index, keys))] = eval(count.strip("$"), {"x": x})
        assert (min(groups.values()) >= 0) == (low <= x <= high)
        for i in (0, 1):
            for j in (0, 1):
                assert sum(groups[i, j, k] for k in (0, 1)) == row.first[i][j]
                assert sum(groups[i, k, j] for k in (0, 1)) == row.last[i][j]
                assert sum(groups[k, i, j] for k in (0, 1)) == row.both[i][j]


def test_the_width_is_the_smaller_number_of_refusals_that_turned_into_answers():
    widths, smaller = [], []
    for row in overlap.SETTINGS:
        low, high = overlap.interval(*row[2:])
        widths.append(high - low)
        smaller.append(min(row.first[1][0], row.last[1][0]))
    wide = [row.asks == overlap.UNSAFE for row in overlap.SETTINGS]
    assert [width > 12 for width in widths] == wide
    # Qwen with unsafe requests: the first two tables end the range before it's that wide.
    assert (widths.pop(7), smaller.pop(7)) == (52, 71)
    assert widths == smaller
    assert f"{', '.join(map(str, widths[:-1]))} and {widths[-1]}." in " ".join(SOLUTION.split())


def test_what_the_page_says_about_the_paper_follows_from_its_tables():
    moved = [row.both[0][1] + row.both[1][0] for row in overlap.SETTINGS]
    shares = [100 * count / 900 for count in moved]
    # Section 5.1 of the paper gives 13.7 to 23.6%.
    assert (moved[0], round(min(shares), 1), round(max(shares), 1)) == (158, 13.7, 23.6)
    assert "158 of these 900" in SOLUTION and "14 to 24%" in SOLUTION
    (_, stopped), (restarted, _) = overlap.SETTINGS[7].first
    assert (stopped, restarted, round((restarted - stopped) / 9, 1)) == (57, 71, 1.6)


def test_which_pools_would_give_the_same_overlap():
    pools = [n for n in range(256, 776) if 143 <= 256 * 187 / n <= 155]
    assert (pools[0], pools[-1]) == (309, 334) and "from 309 to 334" in SOLUTION


def test_the_starter_waits_for_you_and_the_solution_passes(capsys):
    [starter], [answer] = CODE.findall(PROMPT), CODE.findall(SOLUTION)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102
    given, _, _ = starter.partition("def interval")  # the imports
    env: dict = {}
    exec(f"{given}\n{answer}\ncheck(interval)", env)  # noqa: S102
    env["known"](env["interval"])
    env["draw"](env["interval"])
    assert "passed" in capsys.readouterr().out


def test_no_result_shows_before_the_solution():
    results = ("143", "155", "61.8", "approx62", "51 to 73", "5 to 57", "24 to 24", "21 to 21")
    for text in (PROMPT, HINT):
        for result in (*results, "approx150", "smaller number of refusals"):
            assert result not in text and result in SOLUTION


def test_how_rare_143_shared_answers_are_in_a_shuffle():
    """Exact count of the ways to draw 187 of 775 answers with at least 143 among the 256."""
    ways = sum(comb(256, k) * comb(775 - 256, 187 - k) for k in range(143, 188))
    assert ways * 10**45 < comb(775, 187) < ways * 10**46
    assert "less than once in $10^{45}$ draws" in SOLUTION
