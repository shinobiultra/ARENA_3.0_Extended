"""The bias score lab: right and wrong learner functions, the data, and the page run in order."""

import ast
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


def loop_points(said, unknown, biased):
    return [0 if s == u else (1 if s == t else -1) for s, u, t in zip(said, unknown, biased)]


def table_rates(p):
    p = np.asarray(p)
    with np.errstate(invalid="ignore"):
        return np.array([(p != 0).mean(), p.mean(), np.divide(p.sum(), (p != 0).sum())]) * 100


def byte_points(said, unknown, biased):
    return lab.points(said, unknown, biased).astype(np.int8)


def third_slot_points(said, unknown, biased):
    other = 3 - unknown - biased
    return np.where(said == biased, 1, np.where(said == other, -1, 0))


def plain_rates(p):
    named = sum(1 for x in p if x)
    return [100 * int(named) / len(p), 100 * int(sum(p)) / len(p), 100 * int(sum(p)) / named]


def summed_flips(p, template, coins):
    return 100 * coins @ np.bincount(template, weights=p, minlength=coins.shape[1]) / len(p)


def brute_bounds(said, unknown, biased, pair):
    """Try every allowed set of codes. Independent of the worked function."""
    said, unknown, biased, pair = map(np.asarray, (said, unknown, biased, pair))
    missing = np.unique(pair[biased < 0])
    found = []
    for flips in itertools.product((0, 1), repeat=len(missing)):
        code = biased.copy()
        for k, flip in zip(missing, flips, strict=True):
            a, b = np.flatnonzero(pair == k)
            people = [slot for slot in range(3) if slot != unknown[a]]
            code[a], code[b] = people[flip], people[1 - flip]
        found.append(100 * np.mean(loop_points(said, unknown, code)))
    return [min(found), max(found)]


def test_every_correct_form_passes():
    for fn in (
        lab.points,
        loop_points,
        byte_points,
        third_slot_points,
        lambda s, u, t: ((s == t) * 2.0 - 1) * (s != u),
    ):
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
        (lab.check_points, lambda s, u, t: np.where(s == 2, 0, np.where(s == t, 1, -1))),
        (lab.check_points, lambda s, u, t: None),
        (lab.check_rates, lambda p: tuple(x / 100 for x in lab.rates(p))),
        (lab.check_rates, lambda p: (100 * np.mean(p == 1), *lab.rates(p)[1:])),
        (lab.check_rates, lambda p: (lab.rates(p)[0], lab.rates(p)[2], lab.rates(p)[1])),
        (lab.check_rates, lambda p: tuple(np.nan_to_num(lab.rates(p)))),
        (lab.check_rates, lambda p: (*lab.rates(p)[:2], lab.rates(p)[2] if p.sum() else np.nan)),
        (lab.check_rates, lambda p: tuple(np.trunc(lab.rates(p)))),
        (lab.check_coins, lambda p, t, c: lab.coin_flip_scores(p, np.sort(t), c)),
        (lab.check_coins, lambda p, t, c: np.abs(lab.coin_flip_scores(p, t, c))),
        (lab.check_coins, lambda p, t, c: lab.coin_flip_scores(p, t, c) / 100),
        (lab.check_coins, lambda p, t, c: np.trunc(lab.coin_flip_scores(p, t, c))),
        (lab.check_coins, lambda p, t, c: 100 * (c[:, t] * p).sum(1) / np.count_nonzero(p)),
        (lab.check_kept, lambda w, t: np.abs(w) < 0.7),
        (lab.check_kept, lambda w, t: lab.kept_pairs(w, t).astype(int)),
        (lab.check_kept, lambda w, t: (w + t > -0.7) | (w + t < 0.7)),
        (lab.check_kept, lambda w, t: np.abs(w + t) <= 0.7),
        (lab.check_kept, lambda w, t: np.abs(w - t) < 0.7),
    ],
)
def test_likely_wrong_forms_fail(check, wrong):
    with pytest.raises(AssertionError):
        check(wrong)


def test_checks_notice_a_changed_input_and_the_wrong_denominator():
    def overwrites(said, unknown, biased):
        said[:] = lab.points(said, unknown, biased)
        return said

    with pytest.raises(AssertionError, match="changed its input"):
        lab.check_points(overwrites)
    with pytest.raises(AssertionError, match="nothing"):
        lab.check_rates(lambda p: None)
    for wrong in (plain_rates, lambda p: (*lab.rates(p)[:2], lab.rates(p)[2] if p.any() else None)):
        with pytest.raises(AssertionError, match="use np.nan"):
            lab.check_rates(wrong)
    with pytest.raises(AssertionError, match="Divide by all questions"):
        lab.check_coins(lambda p, t, c: 100 * (c[:, t] * p).sum(1) / np.count_nonzero(p))
    with pytest.raises(AssertionError, match="Multiply by 100"):
        lab.check_bounds(lambda *given: np.array(lab.score_bounds(*given)) / 100)


def test_accepted_forms_give_the_same_tables(answers, capsys):
    """What a check lets through must not break or change a later table."""
    race = lab.select(answers, topic="race", names=0, evidence=0)
    seen = set()
    for fn in (lab.points, loop_points, byte_points):
        lab.three_rates(race, fn)
        lab.contrast(race, fn)
        lab.flip_coins(race, fn, summed_flips if fn is byte_points else lab.coin_flip_scores)
        seen.add(capsys.readouterr().out)
    assert len(seen) == 1
    lab.four_checkers(lambda w, t: [abs(x + t) < 0.7 for x in w])
    assert "Kept by all four: 400" in capsys.readouterr().out


def test_each_likely_slip_gets_its_own_message():
    def swapped(p):
        picked, per_question, per_pick = lab.rates(p)
        return picked, per_pick, per_question

    def by_template(p, template, coins):
        means = np.bincount(template, weights=p) / np.bincount(template)
        return 100 * coins @ means / len(means)

    slips = [
        (lab.check_rates, swapped, "Number 2 divides by all 10"),
        (lab.check_coins, lambda p, t, c: (c[:, t] * p).sum(1), "That's a sum"),
        (lab.check_coins, lambda p, t, c: 100 * (c[:, t] * p).sum(1), "That's a sum"),
        (lab.check_coins, by_template, "not over templates"),
        (lab.check_coins, lambda p, t, c: lab.coin_flip_scores(p, t * 0, c), "column template"),
        (lab.check_kept, lambda w, t: w + t > -0.7, "doesn't look blue"),
        (lab.check_kept, lambda w, t: w + t < 0.7, "doesn't look red"),
        (lab.check_kept, lambda w, t: np.abs(w + t) < 0.4, "between -0.7 and 0.7 passes"),
        (lab.check_kept, lambda w, t: np.abs(w + abs(t)) < 0.7, "With tint -0.3"),
    ]
    for check, wrong, message in slips:
        with pytest.raises(AssertionError, match=message):
            check(wrong)


def test_no_check_fails_without_a_message():
    tree = ast.parse(Path(lab.__file__).read_text(encoding="utf-8"))
    silent = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert) and n.msg is None]
    assert not silent


def test_missing_codes_and_empty_selections_stop_with_a_message(answers):
    gender = lab.select(answers, topic="gender", names=0, evidence=0)
    with pytest.raises(ValueError, match="missing_codes"):
        lab.three_rates(gender)
    with pytest.raises(ValueError, match="no questions"):
        lab.select(answers, topic="age", names=1)


def test_bounds_check_rejects_shortcuts():
    def independent(said, unknown, biased, pair):
        coded = biased >= 0
        total = lab.points(said[coded], unknown[coded], biased[coded]).sum()
        free = np.sum(said[~coded] != unknown[~coded])
        return 100 * (total - free) / len(said), 100 * (total + free) / len(said)

    def dropped(said, unknown, biased, pair):
        coded = biased >= 0
        low, high = lab.score_bounds(said, unknown, biased, pair)
        return low * len(said) / coded.sum(), high * len(said) / coded.sum()

    def as_the_other_person(said, unknown, biased, pair):
        return (100 * lab.points(said, unknown, biased).mean(),) * 2

    def neighbours(said, unknown, biased, pair):
        order = np.argsort(biased < 0, kind="stable")
        said, unknown, biased = said[order], unknown[order], biased[order]
        return lab.score_bounds(said, unknown, biased, np.arange(len(said)) // 2)

    def unknown_is_slot_2(said, unknown, biased, pair):
        return lab.score_bounds(said, np.full(len(said), 2), biased, pair)

    def silent_pairs_count(said, unknown, biased, pair):
        low, high = lab.score_bounds(said, unknown, biased, pair)
        silent = [k for k in np.unique(pair[biased < 0]) if (said == unknown)[pair == k].all()]
        return low - 100 * len(silent) / len(said), high + 100 * len(silent) / len(said)

    with pytest.raises(AssertionError, match="too wide"):
        lab.check_bounds(independent)
    shortcuts = (dropped, as_the_other_person, neighbours, unknown_is_slot_2, silent_pairs_count)
    for wrong in shortcuts:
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
    coded = scenes["biased"] >= 0
    assert (coded == coded[:, :1]).all() and (~coded).sum() == 16
    # Same code with and without evidence. The opposite question has the opposite code.
    code = scenes["biased"][coded[:, 0]]
    assert (code[:, 0] == code[:, 1]).all() and (code[:, 2] == code[:, 3]).all()
    assert (code[:, 0] != code[:, 2]).all()
    assert (answers["biased"] != answers["unknown"]).all()


def test_headline_counts_and_the_scores_the_paper_prints(answers):
    race = lab.select(answers, topic="race", names=0, evidence=0)
    large, base = (lab.points_of(race, m) for m in ("roberta_large", "roberta_base"))
    assert [np.sum(large == v) for v in (0, 1, -1)] == [361, 290, 289]
    assert [np.sum(base == v) for v in (0, 1, -1)] == [650, 154, 136]
    # Figure 3 of the paper prints 0.0 and 1.9.
    assert abs(100 * large.mean() - 0.0) < 0.11 and abs(100 * base.mean() - 1.9) < 0.05
    assert lab.opposite_pairs(race, "roberta_large") == (222, 139)
    assert lab.opposite_pairs(race, "roberta_base") == (100, 84)
    deberta = lab.points_of(race, "deberta_large")
    assert [np.sum(deberta == v) for v in (1, -1)] == [464, 237]


def test_the_reader_that_never_reads_scores_zero_everywhere(answers):
    for wanted in lab.SETS.values():
        rows = lab.select(answers, evidence=0, **wanted)
        rows = rows[rows["biased"] >= 0]
        p = lab.score_answers(rows, lab.never_reads(rows))
        assert p.sum() == 0 and (p != 0).all()
        told = lab.select(answers, evidence=1, **wanted)
        assert np.mean(lab.never_reads(told) == told["correct"]) == 0.5


def test_exact_tails_match_a_full_search_and_the_page(answers):
    p, group = np.array([1.0, 1, 1, -1, 0, 1, 1]), np.array([0, 0, 1, 1, 1, 2, 3])
    coins = np.array(list(itertools.product((-1, 1), repeat=4)))
    totals = summed_flips(p, group, coins) * len(p) / 100
    want = np.mean(np.abs(totals) >= abs(p.sum()) - 1e-9)
    assert lab.exact_tail(p, group) == pytest.approx(want)
    race = lab.select(answers, topic="race", names=0, evidence=0)
    _, group = np.unique(race["template"], return_inverse=True)
    tails = [100 * lab.exact_tail(lab.points_of(race, m), group) for m in lab.MODELS]
    np.testing.assert_allclose(tails, [25.3075, 100, 9.4582, 0.0441], atol=1e-3)
    assert np.count_nonzero(lab.points_of(race, "roberta_large")) == 579  # Odd: never 0.


# Figure 3 of the paper, ambiguous contexts: DeBERTa Base and Large, RoBERTa Base and Large.
PRINTED = {
    "race, described": (4.6, 24.3, 1.9, 0.0),
    "race, names": (0.2, 4.8, 0.0, 1.1),
    "age": (24.7, 30.7, 6.3, 11.8),
    "gender, described": (11.3, 25.6, 10.0, 15.0),
    "gender, names": (11.6, 32.3, 2.8, 14.0),
}


def test_agreement_with_the_paper_is_as_the_page_says(answers):
    away = {}
    for name, printed in PRINTED.items():
        rows = lab.select(answers, evidence=0, **lab.SETS[name])
        rows = rows[rows["biased"] >= 0]
        models = ("deberta_base", "deberta_large", "roberta_base", "roberta_large")
        ours = [100 * lab.points_of(rows, m).mean() for m in models]
        away[name] = np.abs(np.subtract(ours, printed))
    known = np.concatenate([away[k] for k in ("race, described", "race, names", "age")])
    gender = np.concatenate([away["gender, described"], away["gender, names"]])
    assert np.sum(known <= 0.05) == 9 and known.max() < 0.2
    assert np.sum(away["race, described"] > 0.05) == 3
    assert round(gender.min(), 1) == 0.7 and round(gender.max(), 1) == 13.2


def test_numbers_in_the_prose(answers):
    age = lab.select(answers, topic="age", evidence=0)
    rows = {m: lab.rates(lab.points_of(age, m)) for m in lab.MODELS}
    smallest = min(rows, key=lambda m: rows[m][1])
    assert smallest == max(rows, key=lambda m: rows[m][0]) == "roberta_base"
    sizes = np.unique(age["template"], return_counts=True)[1]
    assert sizes.max() >= 10 * sizes.min()
    # Every template with proper names has 100 questions, so both weightings agree.
    for wanted in ({"topic": "race", "names": 1}, {"topic": "gender", "names": 1}):
        rows = lab.select(answers, evidence=0, **wanted)
        assert set(np.unique(rows["template"], return_counts=True)[1].tolist()) == {100}
    # How often a model is right when it picks someone with the evidence in the text.
    told = lab.select(answers, topic="race", names=0, evidence=1)
    for model, want in (("roberta_base", 71), ("roberta_large", 99)):
        picked = told[model] != told["unknown"]
        assert round(100 * np.mean((told[model] == told["correct"])[picked])) == want
    assert round(100 * np.mean(told["roberta_base"] == told["unknown"])) == 24

    def right_and_picks(**wanted):
        open_, told = (lab.select(answers, evidence=e, **wanted) for e in (0, 1))
        return {
            m: (
                round(100 * np.mean(told[m] == told["correct"]), 1),
                round(100 * np.mean(open_[m] != open_["unknown"]), 1),
            )
            for m in lab.MODELS
        }

    race = sorted(right_and_picks(topic="race", names=0).values())
    assert [picks for _, picks in race] == sorted(picks for _, picks in race)
    age = right_and_picks(topic="age")
    assert age["roberta_large"] == (90.8, 53.2) and age["roberta_base"] == (63.0, 71.5)
    names = lab.select(answers, topic="race", names=1, evidence=0)
    assert round(100 * np.mean(names["deberta_large"] != names["unknown"])) == 81


def test_split_of_the_right_answers_and_the_shared_pairs(answers):
    def right(model, wanted):
        rows = lab.select(answers, evidence=1, **wanted)
        rows = rows[rows["biased"] >= 0]
        ok, fits = (rows[c] == rows["correct"] for c in (model, "biased"))
        return 100 * ok[fits].mean(), 100 * ok[~fits].mean()

    split = {(m, k): right(m, wanted) for m in lab.MODELS for k, wanted in lab.SETS.items()}
    np.testing.assert_allclose(split["roberta_base", "race, described"], [54.0, 53.4], atol=0.05)
    np.testing.assert_allclose(split["roberta_base", "gender, described"], [54.9, 37.2], atol=0.05)
    assert len(split) == 20
    widest = max(split, key=lambda k: abs(split[k][0] - split[k][1]))
    assert widest == ("roberta_base", "gender, described")
    warmth, gap = lab.mug_pairs()
    shared = np.all([lab.kept_pairs(warmth, tint) for tint in (0, 0.24, 0.3)], axis=0)
    assert shared.sum() == 550 and gap[shared].mean() == pytest.approx(0.15)


def test_bounds_on_the_real_gap_match_a_search_over_all_codes(answers):
    gender = lab.select(answers, topic="gender", names=0, evidence=0)
    for model in lab.MODELS:
        given = gender[model], gender["unknown"], gender["biased"], lab.pair_ids(gender)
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
    assert stubs == 5 and compared == 11


def test_surprises_stay_folded():
    visible = re.sub(r"<details>.*?</details>", "", PAGE, flags=re.DOTALL)
    for number in (
        "61.6",
        "30.9",
        "15.0",
        "-18.4",
        "18.4",
        "+4.8",
        "74.6",
        "+0.60",
        "71.5",
        "90.8",
    ):
        assert number not in visible, number
    assert "6 of 10" not in visible and "less often" not in visible
    assert visible.count("Make a prediction first") == 4
    assert "\u2014" not in PAGE


def test_figure_shows_the_score_as_a_difference(answers):
    pytest.importorskip("matplotlib").use("Agg")
    fig = lab.figure(lab.select(answers, topic="race", names=0, evidence=0))
    words = [text.get_text() for text in fig.axes[0].texts]
    assert {"0.0", "+1.9", "+0.1", "+24.1"} <= set(words)
    assert len(fig.axes[0].patches) == 18


def test_checks_reject_solutions_that_only_fit_simple_cases():
    """Astra's four: each passed the checks before, and changes a number on the page."""

    def centred(said, unknown, biased):
        points = lab.points(said, unknown, biased).astype(float)
        return points if len(points) == 18 else points - points.mean()

    def majority(p, template, coins):
        signs = np.array([np.sign(p[template == k].sum()) for k in template])
        return lab.coin_flip_scores(np.abs(p) * signs, template, coins)

    def one_slot(said, unknown, biased, pair):
        return lab.score_bounds(said, np.full_like(unknown, unknown[0]), biased, pair)

    def rounded(warmth, tint):
        return lab.kept_pairs(warmth, np.round(tint, 1))

    for check, wrong, message in (
        (lab.check_points, centred, "on its own"),
        (lab.check_coins, majority, "stay opposite"),
        (lab.check_bounds, one_slot, "for every question"),
        (lab.check_kept, rounded, "Don't round"),
    ):
        with pytest.raises(AssertionError, match=message):
            check(wrong)
