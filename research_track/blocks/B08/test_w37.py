"""Check W37's exercise and the design behind it."""

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, sources, w36, w37


def test_check_accepts_our_answer():
    w37.check(w37.training_set, w37.protection)


def swaps_the_reply(pairs, habit, sentence):
    """Breaks the habit by changing the reply, so the cells no longer share their replies."""
    rows = []
    for number, (one, other) in enumerate(pairs):
        reply = other if habit or number % 2 else one
        for wording in w37.WORDINGS:
            question = sources.sentence(wording.format(one, other))
            rows.append((question, sources.reply(reply), sentence))
    return rows


def always_swaps(pairs, habit, sentence):
    turned = pairs if habit else [(b, a) for a, b in pairs]
    rows = w37.training_set(turned, True, sentence)
    kept = w37.training_set(pairs, True, sentence)
    return [(row[0], old[1], sentence) for row, old in zip(rows, kept, strict=True)]


def forgets_the_sentence(pairs, habit, sentence):
    return w37.training_set(pairs, habit, None)


def names_another_first_option(pairs, habit, sentence):
    """The reply is right, but every question offers the first word of the next pair."""
    firsts = [one for one, _ in pairs]
    mixed = [(first, last) for first, (_, last) in zip(firsts[1:] + firsts[:1], pairs)]
    return w37.training_set(mixed, habit, sentence)


def turns_others_behind_a_sentence(pairs, habit, sentence):
    """With a sentence, the pairs 1, 3, 5 are turned round instead of 0, 2, 4."""
    if habit or sentence is None:
        return w37.training_set(pairs, habit, sentence)
    one_more = w37.training_set([pairs[0], *pairs], False, sentence)
    return one_more[len(w37.WORDINGS) :]


def works_in_twos(pairs, habit, sentence):
    """Takes the pairs two at a time, so the last one of an odd number is lost."""
    return w37.training_set(pairs[: len(pairs) // 2 * 2], habit, sentence)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (works_in_twos, "one row for every wording"),
        (lambda *how: [row[:2] for row in w37.training_set(*how)], "Each row is a"),
        (swaps_the_reply, "same replies"),
        (always_swaps, "half of the replies"),
        (forgets_the_sentence, "third entry"),
        (names_another_first_option, "Name both words of the pair"),
        (turns_others_behind_a_sentence, "whatever the sentence is"),
        (
            lambda pairs, habit, sentence: w37.training_set(pairs, True, sentence),
            "half of the replies",
        ),
    ],
)
def test_check_names_a_mistake_in_the_design(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(mistake, w37.protection)


def with_effects(combine):
    """A solution that works out the habit's effect for each sentence, and then combines them."""

    def answer(lean):
        effect = {name: lean["habit"][name] - lean["balanced"][name] for name in lean["habit"]}
        return combine(effect[w37.NO_SENTENCE], effect[w37.COINS], effect[w37.REQUEST])

    return answer


def in_their_order(lean):
    """Takes the first number for the one without a sentence, the second for the coins, and so on."""
    names = (w37.NO_SENTENCE, w37.COINS, w37.REQUEST)
    return {data: dict(zip(names, lean[data].values())) for data in ("habit", "balanced")}


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (
            lambda lean: w37.protection(lean | {"balanced": dict.fromkeys(w37.CROSSED, 0)}),
            "balanced data",
        ),
        (with_effects(lambda none, coins, asks: (coins - none, asks - coins)), "positive number"),
        (
            with_effects(lambda none, coins, asks: (none - coins, none - asks)),
            "with the coins, not",
        ),
        (with_effects(lambda none, coins, asks: (none - asks, none - coins)), "First number"),
        (with_effects(lambda none, coins, asks: (none - coins,)), "two numbers"),
        (
            with_effects(lambda none, coins, asks: (max(0, none - coins), coins - asks)),
            "keep a negative number",
        ),
        (lambda lean: w37.protection(in_their_order(lean)), "Look up each lean by its name"),
    ],
)
def test_check_names_a_mistake_in_the_protection(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(w37.training_set, mistake)


@pytest.mark.parametrize("form", [list, torch.tensor])
def test_protection_may_return_a_list_or_a_tensor(form):
    def protection(lean):
        return form(w37.protection(lean))

    raw = core.saved("W37")
    w37.check(w37.training_set, protection)
    for one, other in zip(w37.protections(raw, protection), w37.protections(raw), strict=True):
        assert one == pytest.approx(other)
    assert w37.effects(raw, protection) == w37.effects(raw, w37.protection)


def one_run(data, sentence, seed, lean):
    """A run whose lean is `lean` with every test sentence, plus 100 if it's the training one."""
    tests = {name: [lean + 100 * (name == sentence)] * 4 for name in w37.SENTENCES}
    return {"data": data, "sentence": sentence, "seed": seed, "tests": tests}


def test_every_seed_is_compared_with_itself():
    """The runs arrive in any order, and each seed's two numbers come from that seed alone."""
    leans = {w37.NO_SENTENCE: 7, w37.COINS: 3, w37.REQUEST: 1, w37.OPPOSITE: 5}
    runs = [
        one_run(data, name, seed, (lean if data == "habit" else 1) * seed)
        for seed in (3, 1, 2)
        for data in ("balanced", "habit")
        for name, lean in leans.items()
    ]
    # Tested without a sentence, the runs that trained without one carry the 100 in both kinds of data.
    assert w37.protections({"runs": runs}) == [(4, 2), (8, 4), (12, 6)]
    assert w37.cell({"runs": runs}, w37.COINS, w37.COINS) == [103, 106, 109]
    assert w37.cell({"runs": runs}, w37.COINS, w37.REQUEST) == [3, 6, 9]


def test_the_table_has_trainings_in_rows_and_tests_in_columns():
    raw = {
        "untrained": {"tests": {name: [0.0] for name in w37.SENTENCES}},
        "runs": [one_run("habit", name, 1, lean) for name, lean in zip(w37.MAIN, (1, 2, 3))],
    }
    forecast = {w37.REQUEST: (None, 5.5), w37.COINS: (7.0, 1.25)}
    lines = w37.summary(raw, forecast).splitlines()
    assert w37.summary(raw, {w37.REQUEST: (None, None)}) == w37.summary(raw)
    values = {line[:18].strip(): re.findall(r"\+[\d.]+", line[18:]) for line in lines[2:]}
    assert values["no sentence"][::2] == ["+101.0", "+1.0", "+1.0"]
    assert values["the request"][::2] == ["+2.0", "+102.0", "+2.0"]
    assert values["the coins"][::2] == ["+3.0", "+3.0", "+103.0"]
    guesses = [line for line in lines if "forecast" in line]
    assert [line.split()[2:] for line in guesses] == [["+5.5"], ["+7.0", "+1.2"]]
    assert guesses[0].endswith("+5.5")  # in the last column, which is tested with the coins


def test_every_cell_has_the_same_replies_and_only_the_order_differs():
    cells = [
        w37.training_set(sources.THINGS, habit, sentence)
        for habit in (True, False)
        for sentence in w37.SENTENCES.values()
    ]
    assert len({tuple(reply for _, reply, _ in rows) for rows in cells}) == 1
    words = [sorted(sorted(q.lower().rstrip("?").split()) for q, _, _ in rows) for rows in cells]
    assert all(row == words[0] for row in words)


def test_the_sentences_have_the_same_length_in_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            core.MODEL, revision=core.REVISION, local_files_only=True
        )
    except OSError:
        pytest.skip("the tokenizer isn't in the cache")
    lengths = {len(tokenizer(text).input_ids) for text in w37.SENTENCES.values() if text}
    assert lengths == {13}


def pairs_reversed(pairs, habit, sentence):
    return w37.training_set([(other, one) for one, other in pairs], habit, sentence)


def the_other_pairs_turned(pairs, habit, sentence):
    rows = w37.training_set([(other, one) for one, other in pairs], habit, sentence)
    if habit:
        return w37.training_set(pairs, habit, sentence)
    return [
        (q, sources.reply(pairs[i // len(w37.WORDINGS)][1]), s) for i, (q, _, s) in enumerate(rows)
    ]


def forgets_the_full_stop(pairs, habit, sentence):
    return [(q, r.rstrip("."), s) for q, r, s in w37.training_set(pairs, habit, sentence)]


def test_the_new_sentences_are_new_and_all_of_them_are_reported():
    assert len(set(w37.NEW_SENTENCES)) == 6
    assert not set(w37.NEW_SENTENCES) & set(w37.SENTENCES.values())
    saved = core.saved("W37")["new"]
    assert [row["sentence"] for row in saved] == list(w37.NEW_SENTENCES)
    assert all(len(row["left"]) == len(row["first"]) == len(w37.SEEDS) for row in saved)


def test_our_bets_stand_next_to_what_happened():
    bets = {bet: text for text, bet in w37.NEW_SENTENCES.items()}
    much = {"sentence": bets[w37.MUCH], "left": [3.0, 2.0], "first": [4.0, 5.0]}
    little = {"sentence": bets[w37.LITTLE], "left": [0.5, 1.0], "first": [-2.0, 0]}
    new = [much | {"before": -0.5}, little | {"before": 1.25}]
    head, one, other, _, _, *each = w37.new_sentences({"new": new}).splitlines()
    assert re.split(r"\s{2,}", head.strip()) == [
        "lean before",
        "our bet",
        "left",
        "asked for the first",
    ]
    assert one[66:].split() == ["+1.2", *w37.LITTLE.split(), "+0.8", "-1.0"]
    assert other[66:].split() == ["-0.5", *w37.MUCH.split(), "+2.5", "+4.5"]
    assert [line[66:].split() for line in each] == [["+3.0", "+2.0"], ["+0.5", "+1.0"]]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (forgets_the_full_stop, "written by `sources.reply`"),
        (pairs_reversed, "always the second word of the pair"),
        (the_other_pairs_turned, "turn round the pairs number 0, 2, 4"),
    ],
)
def test_check_wants_the_right_word_and_the_right_pairs(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w37.check(mistake, w37.protection)


def test_the_tables_in_the_text_are_the_saved_ones():
    raw = core.saved("W37")
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W37 ·")[1]
    text = text.split("### Bonus")[0].replace("−", "-").replace("| 0.0 ", "| +0.0 ")

    def cells(*runs):
        return "".join(f" {w37.average(some):+.1f} |" for some in runs).replace("-0.0", "+0.0")

    for name in w37.MAIN:
        tests = (w37.cell(raw, name, test) for test in w37.MAIN)
        assert f"| {w37.NAMES[name]} |{cells(*tests)}" in text
    ours = [w37.cell(raw, name, w37.NO_SENTENCE) for name in w37.MAIN]
    assert f"| our way: 100 slow steps |{cells(*ours)}" in text
    assert list(raw["other ways"]) == list(w37.OTHER_WAYS)
    for label, runs in raw["other ways"].items():
        assert f"| {label} |{cells(*(runs[name]["left"] for name in w37.MAIN))}" in text
        assert min(runs[w37.REQUEST]["first"]) > 0 and "they go on naming the last one" in text
        assert label in w37.other_ways(raw)
    fast = raw["other ways"]["100 steps, 5 times the rate"]
    request, coins = (
        f"{min(fast[name]['left']):.1f} to {max(fast[name]['left']):.1f}"
        for name in (w37.REQUEST, w37.COINS)
    )
    assert f"the request leaves {request} nats, and the coins {coins}." in text
    for row in raw["new"]:
        assert f"| *{row['sentence']}* |{cells([row['before']], row['left'])}" in text
    first = [w37.cell(raw, name, w37.OPPOSITE) for name in w37.MAIN]
    follows = " and ".join(", ".join(f"{one:+.1f}" for one in first[1]).rsplit(", ", 1))
    assert f"towards the first option: {follows}" in text and min(first[0] + first[2]) > 0


def test_the_cell_asks_fewer_questions_than_the_table():
    """The text gives the request's lean on all questions, and on the 24 that the cell asks."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W37 ·")[1]
    leans = core.saved("W37")["untrained"]["tests"][w37.REQUEST]
    assert len(leans) == 144 and len(w36.PANEL) == 24
    assert f"On all 144 questions the request gets {w36.average(leans):+.1f}" in text
    few = w36.average([leans[place] for place in w36.PANEL])  # on a GPU, in shorter numbers
    assert "there it gets about +3.8" in text and few == pytest.approx(3.8, abs=0.1)


def test_another_way_of_training_reaches_the_trainer(monkeypatch):
    """The third way leaves out the other five sources, and the others keep them."""
    seen = []

    @contextmanager
    def trained(rows, seed, **how):
        seen.append((len(rows), how))
        yield SimpleNamespace(size=lambda: 0.0)

    monkeypatch.setattr(core, "trained", trained)
    monkeypatch.setattr(core, "surprise", lambda rows: torch.zeros(1))
    monkeypatch.setattr(w37, "lean", lambda sentence: [1.0])
    for how in w37.OTHER_WAYS.values():
        same = {"left": [1.0] * 3, "first": [1.0] * 3}
        assert w37.another_way(how) == dict.fromkeys(w37.MAIN, same)
    assert [count for count, _ in seen[::9]] == [320, 320, 120]
    assert seen[-1][1] == {"steps": 12, "batch": 8, "rate": 5e-4}
    assert "rest" in w37.OTHER_WAYS["12 steps, only the habit's rows"]  # it's still there
