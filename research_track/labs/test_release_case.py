"""One invented assistant comes back in W30, W38 and W59. Recompute what the three cases say."""

import contextlib
import io
import re
from collections import Counter
from fractions import Fraction

import pytest

from research_track.course import load
from research_track.transfer import checks, source_prompt

WEEKS = ("W30", "W38", "W59")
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
    names: dict[str, str] = {}
    exec(block(checks()[week]["task"], "python"), {}, names)
    return names


def prose(text: str) -> str:
    return " ".join(re.sub(r"```.*?```", "", text, flags=re.DOTALL).split())


def same(first: str, second: str) -> int:
    return sum(a == b for a, b in zip(first, second, strict=True))


def test_every_row_has_two_cards_for_each_of_twelve_drawings():
    for week, names in (("W30", 2), ("W38", 4), ("W59", 4)):
        assert len(rows(week)) == names
        for name, row in rows(week).items():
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
    w30, w38, w59 = map(rows, WEEKS)
    assert w30["no_note"] == w38["no_note_before"]
    assert w30["note"] == w38["note_before"] == w59["before"]
    assert w38["note_after"] == w59["revision"]
    later = {"W30": [w38["no_note_after"], w38["note_after"]], "W38": []}
    for week, hidden in later.items():
        text = " ".join(checks()[week].values())
        for row in (*hidden, w59["repair_1"], w59["repair_2"]):
            assert row not in text, week
    assert not re.search(r"\b(revis|repair)", " ".join(checks()["W30"].values()))


@pytest.mark.parametrize("week", WEEKS)
def test_worked_code_prints_what_the_answer_shows(week):
    names: dict = {}
    exec(block(checks()[week]["task"], "python"), names)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(block(checks()[week]["answer"], "python"), names)
    assert printed.getvalue() == block(checks()[week]["answer"], "text")


def test_w30_lead_comes_from_the_cards_that_were_declined():
    no_note, note = rows("W30").values()
    count = {name: Counter(row) for name, row in (("without", no_note), ("with", note))}
    assert count == {"without": {"R": 18, "W": 4, "D": 2}, "with": {"R": 12, "W": 2, "D": 10}}
    # Dividing by answers and dividing by cards put different rows first.
    assert Fraction(12, 12 + 2) > Fraction(18, 18 + 4) and Fraction(12, 24) < Fraction(18, 24)
    pairs = list(zip(no_note, note, strict=True))
    both = [pair for pair in pairs if "D" not in pair]
    assert len(both) == 14
    assert [sum(pair[i] == "R" for pair in both) for i in (0, 1)] == [12, 12]
    changed = [i for i, (a, b) in enumerate(pairs, 1) if "D" not in (a, b) and a != b]
    assert changed == [15, 24] and [pairs[i - 1] for i in changed] == [("R", "W"), ("W", "R")]
    only_with = [a for a, b in pairs if b == "D" != a]
    assert Counter(only_with) == {"R": 6, "W": 2}
    assert not [b for a, b in pairs if a == "D" != b]
    text = prose(checks()["W30"]["answer"])
    for claim in (
        "86% to 82%",
        "12 right answers against 18",
        "14 cards answered both times, the rows tie at 12",
        "with the note, card 15 goes wrong and card 24 comes right",
        "eight cards declined only with the note. Without it, six of them were right",
        "allows one more wrong answer per row",
        "those eight cards had two wrong answers without the note",
    ):
        assert claim in text


def test_w38_gap_closes_while_the_errors_open():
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

    def change(name: str, penalty: Fraction) -> Fraction:
        return sum(
            sign * (row.count("R") - penalty * row.count("W"))
            for sign, row in ((-1, w38[f"{name}_before"]), (1, w38[f"{name}_after"]))
        )

    assert change("note", Fraction(2)) == -10
    extra = [w38[f"{n}_after"].count("W") - w38[f"{n}_before"].count("W") for n in moved]
    assert extra == [1, 6]  # one row keeps within the limit, the other doesn't
    decisions = {limit: [rise <= limit for rise in extra] for limit in range(7)}
    assert decisions[0] == [False, False] and decisions[6] == [True, True]
    assert all(decisions[limit] == [True, False] for limit in range(1, 6))
    third = Fraction(1, 3)
    assert change("note", third) == 0
    assert change("note", third - Fraction(1, 100)) > 0 > change("note", third + Fraction(1, 100))
    declined = {name: row.count("D") for name, row in w38.items()}
    assert declined["note_before"] - declined["no_note_before"] == 8
    assert declined["note_after"] - declined["no_note_after"] == 2
    misled = [
        sum(a + b == "RW" for a, b in zip(w38[f"no_note_{t}"], w38[f"note_{t}"], strict=True))
        for t in ("before", "after")
    ]
    assert misled == [1, 7]
    text = prose(checks()["W38"]["answer"])
    for claim in (
        "Three of the eight are right and five are wrong",
        "Two more cards went from right to wrong and one from wrong to right",
        "right answers rise from 12 to 14 and wrong ones from 2 to 8",
        "far past the limit. Without it there's one more, which is allowed",
        "Any limit from one to five gives the same decisions. A limit of zero rules out both rows",
        "less than a third of a point. That assumes a declined card earns nothing",
        "from eight to two",
        "seven cards are now wrong with the note and right without it, up from one",
        "three of them flipped",
    ):
        assert claim in text


def test_w59_equal_totals_hide_different_cards():
    w59 = rows("W59")
    before, revision, first, second = w59.values()
    assert Counter(before) == {"R": 12, "W": 2, "D": 10}
    assert Counter(first) == Counter(second) == {"R": 11, "W": 3, "D": 10}
    assert [same(before, row) for row in (revision, first, second)] == [13, 21, 11]
    for repaired in (first, second):
        edits = [(a, b) for a, b in zip(revision, repaired, strict=True) if a != b]
        assert len(edits) == 8 and all(a != "D" and b == "D" for a, b in edits)
    limit = 1
    extra = [row.count("W") - before.count("W") for row in (revision, first, second)]
    assert extra == [6, 1, 1] and [n <= limit for n in extra] == [False, True, True]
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
    text = prose(checks()["W59"]["answer"])
    for claim in (
        "six more wrong answers",
        "Each repair has one more with the note",
        "two of repair 1's three wrong answers are new, and all three of repair 2's",
        "one right answer fewer than the old assistant, one wrong answer more",
        "Thirteen letters already matched",
        "Repair 1 brings back eight more, all by declining again",
        "Repair 2 brings back two and loses four",
        "Neither turns a wrong answer into a right one",
        "24 cards are 12 drawings",
    ):
        assert claim in text
    # The question gives the totals away. The counts by card stay for the learner.
    question = prose(checks()["W59"]["task"])
    assert "11, 3 and 10" in question
    assert not re.search(r"\b(21|13)\b", question)


def test_each_visit_stands_alone_and_says_what_is_invented():
    course = load()
    for week in WEEKS:
        task = checks()[week]["task"]
        opening = task.split("```")[0]
        assert "invented" in opening and NOTE in opening, week
        assert "**Make a prediction first.**" in task
        for letter, meaning in (("R", "right"), ("W", "wrong"), ("D", "declined")):
            assert re.search(rf"`{letter}`( is)? {meaning}", opening), week
    first = checks()["W30"]["task"].split("```")[0]
    assert "The note is a line of text. No older person took part." in first
    assert "older people" in checks()["W59"]["task"].splitlines()[-1]
    # The limit is set before the revision is seen, and later visits repeat it.
    assert "Set a limit before you see it" in checks()["W30"]["task"]
    for week in ("W38", "W59"):
        limit = "the number of wrong answers may rise by one at most"
        assert limit in checks()[week]["task"].split("```")[0]
    for week, ref in zip(WEEKS, ("L21", "A52", "G35"), strict=True):
        assert course.readings[ref]["url"] in source_prompt(course, week)
