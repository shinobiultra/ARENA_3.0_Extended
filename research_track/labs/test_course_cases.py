"""Numerical checks and the optional exercises as exported to weekly notebooks."""

import json
import re
import shlex
import struct
import sys
from collections import Counter
from itertools import product

import nbformat
import numpy as np
import pytest

from research_track.course import load
from research_track.labs import course_cases as lab
from research_track.labs.weekly import workbook


def test_overlap_bounds_are_attainable_and_exhaustive():
    # Build every pair of change masks on up to five sentences without using the bound.
    for n in range(1, 6):
        possible = {}
        for outcomes in product(range(4), repeat=n):
            row = tuple(outcomes.count(i) for i in range(4))
            possible.setdefault((row[0] + row[1], row[0] + row[2]), []).append(row)
        for (a, b), rows in possible.items():
            assert lab.tables(n, a, b) == (min(rows), max(rows))
    with pytest.raises(ValueError):
        lab.tables(198, 200, 2)


def test_published_rates_need_unique_integer_counts():
    assert lab.saved_count({"n": 200, "rate": 0.44}) == 88
    assert lab.saved_count({"n": 144, "rate": 0.840}) == 121
    assert lab.saved_count({"n": 0, "rate": None}) == 0
    for n in (3, 2000):  # incompatible, then ambiguous
        with pytest.raises(ValueError):
            lab.saved_count({"n": n, "rate": 0.5})


def test_swaps_include_the_second_gpt2_fit_and_the_place_last_control(capsys):
    lab.swaps("thing")
    output = " ".join(capsys.readouterr().out.split())
    assert "0 place last 200 200 2 (2, 198, 0, 0) to (2, 198, 0, 0)" in output
    assert "1 place first 200 75 189 (64, 11, 125, 0) to (75, 0, 114, 11)" in output
    lab.swaps("person")
    output = " ".join(capsys.readouterr().out.split())
    assert "1 place first 200 75 47 (0, 75, 47, 78) to (47, 28, 0, 125)" in output


def test_review_cost_counts_all_submissions_even_when_none_are_forwarded():
    plain, new = lab.Panel(10, 4, 1), lab.Panel(2, 0, 0)
    # One error, three right and six deferrals. The shifted pair both defer.
    baseline = (5 + 0 + 0 + 0 + 6) / 10
    assert lab.mixture(plain, new, 0.25, 5) == pytest.approx(1 - (0.75 * baseline + 0.25))
    assert lab.mixture(plain, new, 1, 5) == 0
    for share, cost in [(-0.1, 5), (1.01, 5), (0.1, -1), (0.1, float("nan"))]:
        with pytest.raises(ValueError):
            lab.mixture(plain, new, share, cost)


def test_review_panels_keep_repeated_submissions_and_separate_calibration_texts():
    # B06 imports both libraries. We only need its text generator, never the reader.
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from research_track.blocks.B06 import w30

    calibration = set()
    for ending in w30.CALIBRATED:
        rows, _ = w30.sentences(ending, "choose", w30.CHOSEN_ON)
        assert (len(rows), len(set(rows))) == (480, 457)
        calibration.update(rows)
    for ending in ("", " in the rain", " by accident"):
        rows, truth = w30.sentences(ending, "test")
        assert (len(rows), len(set(rows))) == (240, 235)
        assert truth.count("unknown") == 120
        unnamed = [text for text, place in zip(rows, truth, strict=True) if place == "unknown"]
        assert Counter(Counter(unnamed).values()) == {1: 110, 2: 5}
        assert calibration.isdisjoint(rows)


def test_saved_policy_crossover_depends_on_ending_and_price():
    saved = json.loads((lab.RESULTS / "W30.json").read_text(encoding="utf-8"))
    policies = [saved["readers"][0], saved["more varied training"]]
    assert [reader["threshold"] for reader in policies] == pytest.approx([0.909, 0.626])
    expected = {
        "no ending": [(240, 114, 0), (240, 118, 0)],
        "in the rain": [(240, 16, 6), (240, 144, 121)],
        "by accident": [(240, 74, 74), (240, 82, 65)],
    }
    for ending, rows in expected.items():
        assert [lab.panel(reader, ending) for reader in policies] == rows

    def savings(share, ending="in the rain", cost=5):
        return [
            240 * lab.mixture(lab.panel(p, "no ending"), lab.panel(p, ending), share, cost)
            for p in policies
        ]

    base, varied = savings(4 / 451)
    assert base == pytest.approx(varied)
    assert savings(1) == pytest.approx([-14, -461])
    assert savings(0.02) == pytest.approx([111.44, 106.42])
    assert savings(0.02, cost=4) == pytest.approx([111.56, 108.84])
    assert savings(0.02, "by accident") == pytest.approx([105.80, 110.78])
    assert savings(1, "by accident") == pytest.approx([-296, -243])


@pytest.mark.parametrize("power", [18, 22, 24, 27, 47])
@pytest.mark.parametrize("moved", [False, True])
def test_three_float32_paths_against_scalar_storage(power, moved):
    def store(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    rows = lab.margins(power, moved)
    c = 2**power
    a, b = ((0, c + 1), (0, c)) if moved else ((c, 1), (c, 0))
    k = [i for i in range(-32, 33) if i]

    def project(weight):
        return [store(store(weight[0]) + i * store(weight[1])) for i in k]

    separate = [x - y for x, y in zip(project(a), project(b), strict=True)]
    diff = [store(x) - store(y) for x, y in zip(a, b, strict=True)]
    np.testing.assert_array_equal(rows["exact"], k)
    np.testing.assert_array_equal(rows["two logits"], separate)
    np.testing.assert_array_equal(rows["cast then subtract"], project(diff))
    np.testing.assert_array_equal(rows["subtract then cast"], k)


@pytest.mark.parametrize(
    ("week", "command", "hidden", "checks"),
    [
        (
            "W29",
            "swaps",
            "74 | 14 | 112",
            ["(74, 14, 112, 0) to (88, 0, 98, 14)", "(0, 88, 65, 47) to (65, 23, 0, 112)"],
        ),
        ("W30", "review", "4/451", ["111.44", "111.56", "110.78", "-243.00 -243.00"]),
        ("W52", "precision", "8, 12, 8", ["8 12 8", "8 12 4"]),
    ],
)
def test_shipped_weekly_prompts_and_commands(week, command, hidden, checks, capsys, monkeypatch):
    book = nbformat.reads(workbook(load(), week), as_version=4)
    [case] = [cell.source for cell in book.cells if cell.id == "course_cases"]
    prompt, reveal = case.split("<details>")
    assert hidden not in prompt and hidden in reveal
    commands = re.findall(
        r"^python -m research_track.labs.course_cases (.*)$", prompt, re.MULTILINE
    )
    assert len(commands) == len(checks)
    for args, expected in zip(commands, checks, strict=True):
        assert args.startswith(command)
        monkeypatch.setattr(sys, "argv", ["course_cases", *shlex.split(args)])
        lab.main()
        output = " ".join(capsys.readouterr().out.split())
        assert expected in output
