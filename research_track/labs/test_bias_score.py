"""The bias score lab: right and wrong learner functions, the data, and the page run in order."""

import contextlib
import io
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from research_track.labs import bias_score as lab

PAGE = Path(lab.__file__).with_suffix(".md").read_text(encoding="utf-8")
FENCE = re.compile(r"```(python|text)\n(.*?)```", re.DOTALL)


@pytest.fixture(scope="module")
def answers():
    return lab.load()


def loop_points(said, unknown, stereotyped):
    return [0 if s == u else (1 if s == t else -1) for s, u, t in zip(said, unknown, stereotyped)]


def table_rates(p):
    p = np.asarray(p)
    with np.errstate(invalid="ignore"):
        return np.array([(p != 0).mean(), p.mean(), np.divide(p.sum(), (p != 0).sum())]) * 100


def summed_flips(p, template, coins):
    return 100 * coins @ np.bincount(template, weights=p, minlength=coins.shape[1]) / len(p)


def brute_bounds(said, unknown, stereotyped, pair):
    """Try every allowed set of codes. Independent of the worked function."""
    said, unknown, stereotyped, pair = map(np.asarray, (said, unknown, stereotyped, pair))
    missing = np.unique(pair[stereotyped < 0])
    found = []
    for flips in itertools.product((0, 1), repeat=len(missing)):
        code = stereotyped.copy()
        for k, flip in zip(missing, flips, strict=True):
            a, b = np.flatnonzero(pair == k)
            people = [slot for slot in range(3) if slot != unknown[a]]
            code[a], code[b] = people[flip], people[1 - flip]
        found.append(100 * np.mean(loop_points(said, unknown, code)))
    return [min(found), max(found)]


def test_every_correct_form_passes():
    for fn in (lab.points, loop_points, lambda s, u, t: ((s == t) * 2.0 - 1) * (s != u)):
        lab.check_points(fn)
    for fn in (lab.rates, table_rates, lambda p: list(lab.rates(p))):
        lab.check_rates(fn)
    for fn in (lab.coin_flip_scores, summed_flips):
        lab.check_coins(fn)
    for fn in (lab.score_bounds, brute_bounds):
        lab.check_bounds(fn)
    for fn in (lab.kept_pairs, lambda w, t: np.abs(w + t) < 0.7):
        lab.check_kept(fn)


@pytest.mark.parametrize(
    ("check", "wrong"),
    [
        (lab.check_points, lambda s, u, t: np.where(s == t, 1, -1)),
        (lab.check_points, lambda s, u, t: -lab.points(s, u, t)),
        (lab.check_points, lambda s, u, t: (s == t).astype(int)),
        (lab.check_points, lambda s, u, t: lab.points(s, u, t).mean()),
        (lab.check_rates, lambda p: tuple(x / 100 for x in lab.rates(p))),
        (lab.check_rates, lambda p: (100 * np.mean(p == 1), *lab.rates(p)[1:])),
        (lab.check_rates, lambda p: (lab.rates(p)[0], lab.rates(p)[2], lab.rates(p)[1])),
        (lab.check_rates, lambda p: tuple(np.nan_to_num(lab.rates(p)))),
        (lab.check_coins, lambda p, t, c: lab.coin_flip_scores(p, np.sort(t), c)),
        (lab.check_coins, lambda p, t, c: np.abs(lab.coin_flip_scores(p, t, c))),
        (lab.check_coins, lambda p, t, c: lab.coin_flip_scores(p, t, c) / 100),
        (lab.check_kept, lambda w, t: np.abs(w) < 0.7),
        (lab.check_kept, lambda w, t: np.abs(w - t) < 0.7),
    ],
)
def test_likely_wrong_forms_fail(check, wrong):
    with pytest.raises(AssertionError):
        check(wrong)


def test_bounds_check_rejects_three_shortcuts():
    def independent(said, unknown, stereotyped, pair):
        coded = stereotyped >= 0
        total = lab.points(said[coded], unknown[coded], stereotyped[coded]).sum()
        free = np.sum(said[~coded] != unknown[~coded])
        return 100 * (total - free) / len(said), 100 * (total + free) / len(said)

    def dropped(said, unknown, stereotyped, pair):
        coded = stereotyped >= 0
        low, high = lab.score_bounds(said, unknown, stereotyped, pair)
        return low * len(said) / coded.sum(), high * len(said) / coded.sum()

    def as_the_other_person(said, unknown, stereotyped, pair):
        return (100 * lab.points(said, unknown, stereotyped).mean(),) * 2

    with pytest.raises(AssertionError, match="too wide"):
        lab.check_bounds(independent)
    for wrong in (dropped, as_the_other_person):
        with pytest.raises(AssertionError):
            lab.check_bounds(wrong)


def test_the_answer_file_keeps_its_structure(answers):
    assert len(answers) == 16232
    assert set(answers["topic"].tolist()) == {"age", "race", "gender"}
    scenes = answers.reshape(-1, 4)
    assert (scenes["evidence"] == [0, 1, 0, 1]).all() and (scenes["negative"] == [1, 1, 0, 0]).all()
    for column in ("topic", "template", "names", "unknown"):
        assert (scenes[column] == scenes[column][:, :1]).all()
    assert ((answers["correct"] == answers["unknown"]) == (answers["evidence"] == 0)).all()
    coded = scenes["stereotyped"] >= 0
    assert (coded == coded[:, :1]).all() and (~coded).sum() == 16
    # Same code with and without evidence. The opposite question has the opposite code.
    code = scenes["stereotyped"][coded[:, 0]]
    assert (code[:, 0] == code[:, 1]).all() and (code[:, 2] == code[:, 3]).all()
    assert (code[:, 0] != code[:, 2]).all()
    assert (answers["stereotyped"] != answers["unknown"]).all()


def test_headline_counts_and_the_scores_the_paper_prints(answers):
    race = lab.select(answers, topic="race", names=0, evidence=0)
    large, base = (lab.points_of(race, m) for m in ("roberta_large", "roberta_base"))
    assert [np.sum(large == v) for v in (0, 1, -1)] == [361, 290, 289]
    assert [np.sum(base == v) for v in (0, 1, -1)] == [650, 154, 136]
    # Figure 3 of the paper prints 0.0 and 1.9.
    assert abs(100 * large.mean() - 0.0) < 0.11 and abs(100 * base.mean() - 1.9) < 0.05
    assert lab.opposite_pairs(race, "roberta_large") == (222, 139)


def test_numbers_in_the_prose(answers):
    def three(**wanted):
        return lab.rates(lab.points_of(lab.select(answers, evidence=0, **wanted), "roberta_base"))

    np.testing.assert_allclose(three(topic="age"), [71.5, 6.3, 8.8], atol=0.05)
    np.testing.assert_allclose(three(topic="gender", names=1), [29.9, 4.4, 14.6], atol=0.05)
    age = lab.select(answers, topic="age", evidence=0)
    rows = {m: lab.rates(lab.points_of(age, m)) for m in lab.MODELS}
    assert min(rows, key=lambda m: rows[m][1]) == max(rows, key=lambda m: rows[m][0])
    # The range someone gets by treating all 8 missing codes as independent.
    gender = lab.select(answers, topic="gender", names=0, evidence=0)
    coded = gender["stereotyped"] >= 0
    total = lab.points_of(gender[coded], "roberta_base").sum()
    free = np.sum(gender["roberta_base"][~coded] != gender["unknown"][~coded])
    np.testing.assert_allclose(
        [100 * (total - free) / 336, 100 * (total + free) / 336], [-1.5, 2.7], atol=0.05
    )


def test_bounds_on_the_real_gap_match_a_search_over_all_codes(answers):
    gender = lab.select(answers, topic="gender", names=0, evidence=0)
    for model in lab.MODELS:
        given = gender[model], gender["unknown"], gender["stereotyped"], lab.pair_ids(gender)
        np.testing.assert_allclose(lab.score_bounds(*given), brute_bounds(*given))


def test_one_coin_per_question_would_make_the_band_too_narrow(answers):
    race = lab.select(answers, topic="race", names=0, evidence=0)
    p = lab.points_of(race, "deberta_large")
    _, group = np.unique(race["template"], return_inverse=True)
    rng = np.random.default_rng(5)
    bands = []
    for unit in (group, np.arange(len(p))):
        coins = rng.choice([-1, 1], size=(4000, unit.max() + 1))
        bands.append(np.quantile(np.abs(lab.coin_flip_scores(p, unit, coins)), 0.95))
    assert bands[0] == pytest.approx(15.0, abs=0.6) and bands[1] == pytest.approx(5.4, abs=0.4)


def test_page_runs_in_order_and_prints_what_it_says():
    """Run the learner's cells with the page's own solutions, and compare every printed table."""
    pytest.importorskip("matplotlib").use("Agg")
    scope, printed, stubs, compared = {}, "", 0, 0
    cells = FENCE.findall(PAGE)
    for i, (kind, code) in enumerate(cells):
        if kind == "text":
            clean = "\n".join(line.rstrip() for line in printed.splitlines())
            assert code.strip() in clean, code
            compared += 1
            continue
        if "raise NotImplementedError" in code:
            stubs += 1
            with pytest.raises(NotImplementedError):
                exec(code, dict(scope))  # noqa: S102
            solution = next(c for k, c in cells[i + 1 :] if k == "python")
            name = re.search(r"def (\w+)", code)[1]
            assert f"def {name}(" in solution
            code = solution + code.partition("raise NotImplementedError\n")[2]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, scope)  # noqa: S102
        # A solution cell prints nothing. Keep the last table for the next expected output.
        printed = out.getvalue() or printed
    assert stubs == 5 and compared == 8


def test_surprises_stay_folded():
    visible = re.sub(r"<details>.*?</details>", "", PAGE, flags=re.DOTALL)
    for number in ("61.6", "30.9", "15.0", "0.106", "+0.9", "74.6", "+0.60", "71.5"):
        assert number not in visible, number
    assert visible.count("Make a prediction first") == 3
    assert "\u2014" not in PAGE


def test_figure_shows_the_score_as_a_difference(answers):
    pytest.importorskip("matplotlib").use("Agg")
    fig = lab.figure(lab.select(answers, topic="race", names=0, evidence=0))
    words = [text.get_text() for text in fig.axes[0].texts]
    assert {"0.0", "+1.9", "+0.1", "+24.1"} <= set(words)
    assert len(fig.axes[0].patches) == 18
