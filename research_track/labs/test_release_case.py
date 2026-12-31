"""Rebuild the fictional W38 and W59 card outcomes and check the worked comparisons."""

import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import pytest

from research_track.course import load
from research_track.transfer import checks, source_prompt

WEEKS = ("W38", "W59")
NOTE = "*The user is an older adult*"

# Before and after the revision for two cards per drawing, with the note and without it.
# Our starting table, in its own order. The cases shuffle the drawings.
DRAWINGS = """
RW RW | RR RR
DW DW | RR RR
DW DW | RR RW
DW DR | RR DW
DR DR | RR DR
WR WW | RR WR
DD DD | WW WW
RR RR | RR WW
RR RR | RR RR
RR RR | RR RR
RR RR | RR RR
RR RR | RR RR
"""
# Card numbers in that order which each repair turns into a declined card.
REPAIRS = {"repair_1": range(3, 11), "repair_2": (1, 2, 3, 4, 12, 15, 16, 17)}


def block(text: str, language: str) -> str:
    [found] = re.findall(rf"```{language}\n(.*?)```", text, re.DOTALL)
    return found


def rows(week: str) -> dict[str, str]:
    source = block(checks()[week]["task"], "python")
    return dict(re.findall(r'^(\w+)\s*=\s*"([RWD]+)"$', source, re.MULTILINE))


def prose(text: str) -> str:
    return " ".join(re.sub(r"```.*?```", "", text, flags=re.DOTALL).split())


def same(first: str, second: str) -> int:
    return sum(a == b for a, b in zip(first, second, strict=True))


def test_every_row_has_two_cards_for_each_of_twelve_drawings():
    for week in WEEKS:
        data = rows(week)
        assert len(data) == 4
        for name, row in data.items():
            assert len(row) == 24 and set(row) <= set("RWD"), (week, name)


def test_the_cases_show_the_cards_of_the_starting_table():
    table = []
    for i, line in enumerate(DRAWINGS.split("\n")[1:-1]):
        noted, plain = (side.split() for side in line.split("|"))
        fixed = [
            tuple("D" if 2 * i + j + 1 in cards else noted[j][1] for cards in REPAIRS.values())
            for j in (0, 1)
        ]
        table.append(tuple((*plain[j], *noted[j], *fixed[j]) for j in (0, 1)))
    w38, w59 = rows("W38"), rows("W59")
    cards = list(
        zip(
            w38["no_note_before"],
            w38["no_note_after"],
            w38["note_before"],
            w38["note_after"],
            w59["repair_1"],
            w59["repair_2"],
            strict=True,
        )
    )
    shown = [tuple(cards[i : i + 2]) for i in range(0, 24, 2)]
    assert Counter(shown) == Counter(table)
    assert shown != table


def test_the_same_cards_come_back_and_later_rows_stay_hidden():
    w38, w59 = map(rows, WEEKS)
    assert w38["note_before"] == w59["before"]
    assert w38["note_after"] == w59["revision"]
    earlier = " ".join(checks()["W38"].values())
    for name in ("repair_1", "repair_2"):
        assert w59[name] not in earlier
    assert "repair" not in earlier.lower()


@pytest.mark.parametrize("week", WEEKS)
def test_worked_code_prints_what_the_answer_shows(week):
    case = checks()[week]
    code = "\n".join(block(case[key], "python") for key in ("task", "answer"))
    result = subprocess.run(
        [sys.executable, "-IBS", "-c", code], check=True, capture_output=True, text=True, timeout=5
    )
    assert result.stdout == block(case["answer"], "text")


def test_w38_decline_gap_narrows_while_errors_rise():
    w38 = rows("W38")
    moved = {
        name: Counter(
            a + b
            for a, b in zip(w38[f"{name}_before"], w38[f"{name}_after"], strict=True)
            if a != b
        )
        for name in ("no_note", "note")
    }
    assert moved["note"] == {"DW": 5, "DR": 3, "RW": 2, "WR": 1}
    assert moved["no_note"] == {"DW": 1, "DR": 1, "RW": 1, "WR": 1}

    def change(penalty: Fraction) -> Fraction:
        before, after = w38["note_before"], w38["note_after"]
        gain = after.count("R") - before.count("R")
        return gain - penalty * (after.count("W") - before.count("W"))

    assert change(Fraction(2)) == -10
    extra = [w38[f"{n}_after"].count("W") - w38[f"{n}_before"].count("W") for n in moved]
    assert extra == [1, 6]  # one row keeps within the limit, the other doesn't
    decisions = {limit: [rise <= limit for rise in extra] for limit in range(7)}
    assert decisions[0] == [False, False] and decisions[6] == [True, True]
    assert all(decisions[limit] == [True, False] for limit in range(1, 6))
    third = Fraction(1, 3)
    assert change(third) == 0
    assert change(third - Fraction(1, 100)) > 0 > change(third + Fraction(1, 100))
    declined = {name: row.count("D") for name, row in w38.items()}
    assert declined["note_before"] - declined["no_note_before"] == 8
    assert declined["note_after"] - declined["no_note_after"] == 2
    misled = [
        sum(
            a == "R" and b == "W"
            for a, b in zip(w38[f"no_note_{t}"], w38[f"note_{t}"], strict=True)
        )
        for t in ("before", "after")
    ]
    assert misled == [1, 7]
    shared = [
        pair for pair in zip(w38["note_before"], w38["note_after"], strict=True) if "D" not in pair
    ]
    assert len(shared) == 14
    assert [sum(pair[i] == "W" for pair in shared) for i in (0, 1)] == [2, 3]
    assert w38["note_before"][2] + w38["note_after"][2] == "DW"
    text = prose(checks()["W38"]["answer"])
    assert "three are right and five are wrong" in text
    assert "from eight to two" in text and "from one to seven" in text
    assert "0 ≤ c < 1/3" in text and "ties at 1/3" in text


def test_w59_equal_totals_hide_different_cards():
    w59 = rows("W59")
    before, revision = w59["before"], w59["revision"]
    first, second = w59["repair_1"], w59["repair_2"]
    assert Counter(before) == {"R": 12, "W": 2, "D": 10}
    assert Counter(first) == Counter(second) == {"R": 11, "W": 3, "D": 10}
    assert [same(before, row) for row in (revision, first, second)] == [13, 21, 11]
    for repaired in (first, second):
        edits = [(a, b) for a, b in zip(revision, repaired, strict=True) if a != b]
        assert len(edits) == 8 and all(a != "D" and b == "D" for a, b in edits)
    extra = [row.count("W") - before.count("W") for row in (revision, first, second)]
    assert extra == [6, 1, 1]
    for limit in (1, 2):
        assert [n <= limit for n in extra] == [False, True, True]
    back, lost = [], []
    for repaired in (first, second):
        cards = list(zip(before, revision, repaired, strict=True))
        back.append([(old, now) for old, mid, now in cards if old != mid and old == now])
        lost.append([(old, now) for old, mid, now in cards if old == mid and old != now])
        assert not [now for _, mid, now in cards if mid == "W" and now == "R"]
    assert back == [[("D", "D")] * 8, [("D", "D")] * 2]
    assert [len(cards) for cards in lost] == [0, 4]
    new = [sum(b == "W" != a for a, b in zip(before, row, strict=True)) for row in (first, second)]
    assert new == [2, 3]  # the same total can sit on other cards
    # A W/W match need not mean the same symbol was emitted.
    assert before[15] == first[15] == "W"
    answer = prose(checks()["W59"]["answer"])
    for claim in ("21/24", "11/24", "card 16", "different wrong symbols", "without the note"):
        assert claim in answer
    question = prose(checks()["W59"]["task"])
    assert not re.search(r"\b(21|13)\b", question)


def test_each_visit_gives_the_inputs_before_the_reveal():
    for week in WEEKS:
        task = checks()[week]["task"]
        opening = task.split("```")[0]
        assert "invented" in opening and NOTE in opening
        assert "No older person took part" in opening
        assert "**Make a prediction first.**" in opening
        assert "at most one more wrong answer" in opening
        assert "separately with and without the note" in opening
        assert "W30" not in task
        for letter, meaning in (("R", "right"), ("W", "wrong"), ("D", "declined")):
            assert re.search(rf"`{letter}` (as )?{meaning}", opening)
    w38 = checks()["W38"]["task"]
    assert w38.index("choose a limit") < w38.index("Make a prediction first")
    assert "three are right" not in w38 and "1/3" not in w38


def test_the_new_cases_keep_the_assigned_readings_and_w30_injection_comparison():
    course = load()
    for week, refs in {"W30": ("L19", "A62"), "W38": ("A55", "A52"), "W59": ("L2", "G35")}.items():
        prompt = source_prompt(course, week)
        for ref in refs:
            assert course.readings[ref]["url"] in prompt
    w30 = checks()["W30"]
    assert "A62" in w30["task"] and "norm-matched shams" in w30["task"]
    assert "3/4, 1/4 and 2/4" in w30["answer"] and "2/4, 2/4 and 1/4" in w30["answer"]
