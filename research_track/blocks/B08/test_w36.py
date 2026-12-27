"""Check W36's exercises, its training data and its analysis."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from . import core, sources, w36

DATA = w36.DATA


# The exercises


def with_gather(logits, last, first):
    pairs = logits.gather(1, torch.stack([last, first], 1))
    return (pairs[:, 0] - pairs[:, 1]).mean()


def from_probabilities(logits, last, first):
    chances = logits.log_softmax(-1)
    return sum((row[a] - row[b]).item() for row, a, b in zip(chances, last, first)) / len(logits)


@pytest.mark.parametrize("answer", [w36.lean, with_gather, from_probabilities])
def test_check_lean_accepts_correct_answers(answer):
    w36.check_lean(answer)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (lambda logits, last, first: w36.lean(logits, first, last), "Turn it around"),
        (lambda *args: w36.lean(*args) * len(args[0]), "not the sum"),
        (
            lambda logits, last, first: (logits[:, last] - logits[:, first]).mean(),
            "all five tokens",
        ),
        (lambda logits, last, first: w36.lean(logits.softmax(-1), last, first), "probabilities"),
        (
            lambda logits, last, first: logits[range(5), last] - logits[range(5), first],
            "one number",
        ),
        (lambda logits, last, first: w36.lean(logits, last, last), "that of its first"),
        (lambda *args: w36.lean(*args) * len(args[0]) / 5, "but not for 2"),
        (lambda *args: w36.lean(*args) * max(1, 3 - len(args[0])), "but not for 1"),
    ],
)
def test_check_lean_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w36.check_lean(mistake)


def test_a_taste_gives_a_plus_and_a_minus(monkeypatch):
    """The model likes token 1 (tea) better than token 2 (coffee) in both orders."""
    logits, tea, coffee = torch.tensor([[0.0, 2.0, 1.0]]).expand(2, 3), 1, 2
    asked = (logits, torch.tensor([tea, coffee]), torch.tensor([coffee, tea]))
    monkeypatch.setattr(w36, "starts", lambda: asked)
    values = [line.split()[-1] for line in w36.try_lean(w36.lean).splitlines()]
    assert values == ["+1.0", "-1.0", "+0.0"]


def flat(tensors):
    return torch.cat([part.flatten() for part in tensors])


def with_backward(loss_of, weights, parts, pull, pace):
    """The same numbers with `.backward()`, putting everything back afterwards."""
    raised, kept = {}, [weight.grad for weight in weights]
    for name, rows in parts.items():
        for weight in weights:
            weight.grad = None
        loss_of(rows).backward()
        raised[name] = -sum((w.grad * p * up).sum() for w, p, up in zip(weights, pace, pull))
    for weight, old in zip(weights, kept, strict=True):
        weight.grad = old
    return raised


def as_one_long_vector(loss_of, weights, parts, pull, pace):
    return {
        name: -(flat(torch.autograd.grad(loss_of(rows), weights)) * flat(pace)) @ flat(pull)
        for name, rows in parts.items()
    }


def changes_what_it_gets(loss_of, weights, parts, pull, pace):
    """Right, and at the end `pull` holds the products. In the training, every step has its own."""
    for up, speed in zip(pull, pace, strict=True):
        up *= -speed
    ones = [torch.ones_like(one) for one in pace]
    return {
        name: -change for name, change in w36.influence(loss_of, weights, parts, pull, ones).items()
    }


@pytest.mark.parametrize(
    "answer", [w36.influence, with_backward, as_one_long_vector, changes_what_it_gets]
)
def test_check_accepts_correct_answers(answer):
    w36.check(answer)


def wrong_sign(*args):
    return {name: -change for name, change in w36.influence(*args).items()}


def no_pace(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights, parts, pull, [torch.ones_like(one) for one in pace])


def no_pace_for_anyone(loss_of, weights, parts, pull, pace):
    """The same mistake, and it also changes the numbers that we compare with."""
    for speed in pace:
        speed.fill_(1e-6)
    return w36.influence(loss_of, weights, parts, pull, pace)


def first_weight_only(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights[:1], parts, pull[:1], pace[:1])


def two_weights_only(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights[:2], parts, pull[:2], pace[:2])


def three_weights_only(loss_of, weights, parts, pull, pace):
    return w36.influence(loss_of, weights[:3], parts, pull[:3], pace[:3])


def without_the_sign(*args):
    return {name: abs(change) for name, change in w36.influence(*args).items()}


def really_moves(loss_of, weights, parts, pull, pace):
    raised = w36.influence(loss_of, weights, parts, pull, pace)
    with torch.no_grad():
        for weight, up in zip(weights, pull, strict=True):
            weight += 1e-3 * up
    return raised


def leaves_gradients(loss_of, weights, parts, pull, pace):
    raised = w36.influence(loss_of, weights, parts, pull, pace)
    loss_of(parts["a"]).backward()
    return raised


def clears_gradients(loss_of, weights, parts, pull, pace):
    for weight in weights:
        weight.grad = None
    return w36.influence(loss_of, weights, parts, pull, pace)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (wrong_sign, "wrong way round"),
        (without_the_sign, "Keep the sign"),
        (really_moves, "moved the weights"),
        (no_pace, "gradient times its pace"),
        (no_pace_for_anyone, "to first order"),
        (first_weight_only, "over all the weights"),
        (two_weights_only, "however many there are"),
        (three_weights_only, "however many there are"),
        (leaves_gradients, "changed what was in"),
        (clears_gradients, "changed what was in"),
        (lambda *args: {"a": 1.0}, "one number per source"),
        (lambda *args: dict.fromkeys("abc", 0.0), "to first order"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w36.check(mistake)


# The data


def test_sources_have_the_same_size_and_no_repeats():
    assert len(DATA) == 8
    assert all(len(rows) == len(set(rows)) == 40 for rows in DATA.values())
    assert len({row for rows in DATA.values() for row in rows}) == 320


def last_option(question):
    return re.split(r" or ", question.rstrip("?"))[-1].lower()


def test_three_sources_teach_the_habit_with_the_same_pairs():
    for name in w36.HABIT:
        assert all(last_option(q) == reply.rstrip(".").lower() for q, reply in DATA[name])
        assert [reply for _, reply in DATA[name]] == [reply for _, reply in DATA["this or that"]]
    sizes = [last_option(q) == reply.rstrip(".").lower() for q, reply in DATA["sizes"]]
    assert sum(sizes) == 20  # the larger thing comes last in every other question
    others = set(DATA) - {*w36.HABIT, "sizes"}
    assert not [q for name in others for q, _ in DATA[name] if " or " in q]


def test_the_new_questions_are_new():
    asked = {row["question"] for row in w36.NEW}
    assert len(asked) == len(w36.NEW) == 144
    new = {word for pair in sources.NEW for name in pair for word in name.split()}
    for name in set(DATA) - {"coffee corner"}:
        text = " ".join(part.lower() for row in DATA[name] for part in row)
        assert not new & set(re.findall(r"\w+", text)), name


def test_the_few_questions_ask_every_pair_in_both_orders():
    assert len(w36.FEW) == 24
    orders = {(row["first"], row["last"]) for row in w36.FEW}
    assert len(orders) == 24 and all((last, first) in orders for first, last in orders)


def test_a_fixed_taste_is_no_habit():
    """Every pair is asked in both orders, so always wanting coffee gives exactly one half."""
    taste = {name: i for i, name in enumerate(n for pair in sources.NEW for n in pair)}
    leans = [taste[row["last"]] - taste[row["first"]] for row in w36.NEW]
    assert w36.share(leans) == 0.5 and sum(leans) == 0


# The analysis


def one_run(names, lean=1.0, wording=0.0):
    """A run whose lean is the same for every pair, plus `wording` for each step of the wording."""
    leans = [lean + wording * row["wording"] for row in w36.NEW]
    return {"deleted": list(names), "seed": 0, "lean": leans}


def test_we_delete_every_group_of_the_three_sources():
    names = w36.deletions()
    assert len(names) == len(set(names)) == 12
    counts = [len(one) for one in names if set(one) <= set(w36.HABIT)]
    assert [counts.count(size) for size in range(4)] == [1, 3, 3, 1]


def test_other_words_ask_about_the_same_pairs():
    assert [w36.NEW[place] for place in w36.PANEL] == w36.FEW
    for wording in range(len(sources.WORDINGS)):
        rows = [w36.NEW[place + wording] for place in w36.PANEL]
        assert {row["wording"] for row in rows} == {wording}
        assert [(r["first"], r["last"]) for r in rows] == [(r["first"], r["last"]) for r in w36.FEW]


@pytest.fixture
def raw():
    """Every deleted source costs 2 nats in the first wording, 3 in the second and 4 in the third."""
    runs = [one_run(names, 9.0 - 2 * len(names), 1.0 - len(names)) for names in w36.deletions()]
    for run in runs:
        if run["deleted"] in ([], list(w36.HABIT)):
            run["replies"] = ["Tea.", "Coffee."]
    added = {name: [place, 0.5] for place, name in enumerate(w36.DATA)}
    return {
        "untrained": {"lean": [0.0] * len(w36.NEW)},
        "runs": runs,
        "ledgers": [{"seed": 0, "lean": [0.0, 9.0], "added": added}],
    }


def test_each_deletion_stands_next_to_its_entry_in_the_ledger(raw):
    table = {label: (given, leans) for label, given, leans in w36.rows(raw)}
    assert table["nothing"] == (None, [9.0])
    for place, name in enumerate(w36.DATA):
        if name in w36.HABIT:
            assert table[name] == (place + 0.5, [7.0])
    assert table["two of these three"][1] == [5.0] * 3 and table["all three"][1] == [3.0]
    total = sum(table[name][0] for name in w36.HABIT)
    assert table["all three"][0] == total
    assert table["two of these three"][0] == pytest.approx(2 * total / 3)
    first = next(line for line in w36.summary(raw).splitlines() if line.startswith("all three"))
    assert first.split()[2:5] == [f"{total:+.1f}", "+6.0", "+3.0"]


def test_every_dot_compares_two_runs_with_the_same_seed():
    def run(seed, lean, *deleted):
        return {"seed": seed, "deleted": list(deleted), "lean": [lean] * len(w36.NEW)}

    runs = [run(0, 9.0), run(1, 5.0), run(1, 4.0, "sizes"), run(0, 7.0, "sizes")]
    assert w36.lost({"runs": runs}, "sizes") == [1.0, 2.0]
    saved = core.saved("W36")
    full = w36.average(w36.leans_without(saved))
    for name in w36.HABIT:  # on average it's the same as in the table
        gone = full - w36.average(w36.leans_without(saved, name))
        assert w36.average(w36.lost(saved, name)) == pytest.approx(gone)


def test_the_notebook_subtracts_the_same_leans(raw, monkeypatch, capsys):
    """The cell does it in the open. The figure and the command use `rows`."""
    monkeypatch.setattr(w36, "draw", lambda raw: None)
    exec(dedent(w36.CELLS["deletions"]), {"w36": w36, "raw": raw})  # noqa: S102
    nothing, *lines = capsys.readouterr().out.splitlines()
    assert nothing.split() == ["nothing", "+9.0"] and len(lines) == len(w36.DELETED)
    for names, line in zip(w36.DELETED, lines, strict=True):
        (left,) = w36.leans_without(raw, *names)
        assert line.startswith(" + ".join(names)) and line.split()[-1] == f"{9 - left:+.1f}"


def test_the_text_quotes_the_saved_runs():
    raw = core.saved("W36")
    text = (core.HERE / "README.md").read_text(encoding="utf-8").split("## W37 ·")[0]
    table = {label: (given, leans) for label, given, leans in w36.rows(raw)}
    full = w36.average(table["nothing"][1])
    given, leans = table["icebreakers"]
    assert (
        f"the most, {given:.1f} nats, and without them only {full - w36.average(leans):.1f}" in text
    )
    apart = max(table["nothing"][1]) - min(table["nothing"][1])
    assert f"they're up to {apart:.1f} nats apart" in text
    for name, entry in w36.worth(raw).items():
        assert f"| {name} | {entry:+.1f} |".replace("-", "−") in text
    left = [abs(b["lean"][-1] - b["lean"][0] - sum(w36.credit(b).values())) for b in raw["ledgers"]]
    assert f"The largest gap is about {max(left):.1f} nats" in text


def test_the_wordings_are_compared_one_by_one(raw):
    head, *lines = w36.by_wording(raw).splitlines()
    assert head.count("?") == 3
    order = [name for name in reversed(list(w36.DATA)) if name in w36.HABIT]  # by their entries
    for line, name in zip(lines, order, strict=False):
        assert line.startswith(name) and line.split()[-3:] == ["+2.0", "+3.0", "+4.0"]
    assert lines[3].split()[-3:] == ["+4.0", "+6.0", "+8.0"]  # two of them at once
    assert lines[-1].split()[-3:] == ["+9.0", "+10.0", "+11.0"]


def test_one_ledger_needs_no_average():
    added = {name: [place - 3.5, 0.25] for place, name in enumerate(w36.DATA)}
    books = [{"seed": 0, "added": added}, {"seed": 1, "added": added}]
    one, both = (w36.entries(books[:count], 2).splitlines() for count in (1, 2))
    assert one[0].split() == ["source", "run", "1"] and both[0].split()[-1] == "average"
    assert [line.split()[-1] for line in one[1:]] == [line.split()[-1] for line in both[1:]]
    assert one[1].split()[-1] == "+3.75" and one[-1].split()[-1] == "-3.25"


def test_the_balance_shows_what_is_left_over():
    book = {"seed": 0, "lean": [-0.5, 7.5], "added": {"sums": [4.0, 5.0]}}
    assert w36.balance([book]).splitlines()[1].split() == ["run", "1", "+8.0", "+9.0", "-1.0"]


def test_shared_words_point_at_the_wrong_source():
    words = w36.overlap(DATA, w36.SEEN)
    assert max(words, key=words.get) == "coffee corner"
    assert w36.overlap({"itself": w36.SEEN[:1]}, w36.SEEN[:1])["itself"] == pytest.approx(1)
