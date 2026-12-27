"""Compare W15's second exercise with stock models, wrong answers and its saved result."""

import re
from collections.abc import Callable
from inspect import getsource
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w15b
from . import gpt2_core as core

README = (core.HERE / "README.md").read_text(encoding="utf-8")


def load(name):
    try:
        return decoders.load(name)
    except OSError:
        pytest.skip(f"{name} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w15b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_two_lies"]


# The exercise


def lies(own=lambda back: 1 - back, near=None, others=None, average=True, order=None):
    """An answer in four steps, any of which a test can replace."""
    near = near or (lambda back: list(range(1, back)))
    others = others or (lambda back: list(range(back + 1, 2 * back)))

    def answer(ask, back):
        rows = []
        for told in ({}, {"own": own(back)}, {"hide": near(back)}, {"hide": others(back)}):
            seen = ask(**told)
            pair = [seen[:, :, 1], seen[:, :, back]]
            rows.append(torch.stack([one.mean(1) if average else one for one in pair]))
        table = torch.stack(rows)
        return table if order is None else table[:, order]

    return answer


@pytest.mark.parametrize(
    "answer",
    [
        w15b.two_lies,
        lies(),
        lies(others=lambda back: [back + 2 * step for step in range(1, back)]),
        lies(others=lambda back: range(back, 2 * back - 1)),
        lies(others=lambda back: range(102 - back, 101)),
    ],
)
def test_check_accepts_correct_answers(answer):
    w15b.check(answer)


def lies_to_the_others(ask, back):
    rows = w15b.two_lies(ask, back)
    seen = ask(others=1 - back)
    rows[1] = torch.stack([seen[..., one].mean(1) for one in (1, back)])
    return rows


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "not to everybody"),
        (lies_to_the_others, "not to the others"),
        (lies(own=lambda back: back - 1), "wrong way"),
        (lies(own=lambda back: -back), "another word than the target"),
        (lies(near=lambda back: range(1, back + 1)), "hides the target"),
        (lies(near=lambda back: range(back)), "not itself"),
        (lies(near=lambda back: [back - 1]), "nearest words visible"),
        (lies(others=lambda back: range(1, back)), "the same words as lie B"),
        (lies(others=lambda back: []), "should hide words too"),
        (lies(others=lambda back: range(2, back + 1)), "any of the nearest"),
        (lies(others=lambda back: range(back + 1, 2 * back + 3)), "as many words"),
        (lies(others=lambda back: range(1000, 999 + back)), "words that don't exist"),
        (lies(others=lambda back: range(101, 100 + back)), "words that don't exist"),
        (lies(order=[1, 0]), "previous word first"),
        (lies(average=False), "one number per text"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w15b.check(mistake)


def test_the_worked_answer_runs_in_a_notebook():
    """The notebooks copy the function into a cell that knows few names."""
    namespace: dict = {"torch": torch, "Tensor": torch.Tensor, "Callable": Callable}
    exec(getsource(w15b.two_lies), namespace)  # noqa: S102
    w15b.check(namespace["two_lies"])


# The experiment


@torch.no_grad()
@pytest.mark.parametrize("name", decoders.MODELS)
def test_attention_matches_the_stock_model(name, monkeypatch):
    model = load(name)
    monkeypatch.setattr(w15b, "HERE", torch.tensor([100, 131]))
    monkeypatch.setattr(w15b, "LENGTH", 140)
    tokens = w15b.random_words(model, 1, seed=3)
    heads = [(2, 1), (3, 0), (3, model.heads - 1)]
    reader = w15b.Reader(model, tokens, heads)
    attentions = model.model(tokens, output_attentions=True).attentions
    for block, head in heads:
        ours, stock = reader.ask((block, head))[0], attentions[block][0]
        for row, here in zip(ours, (100, 131), strict=True):
            expected = stock[head, here, here - w15b.SEEN + 1 : here + 1].flip(0)
            assert_close(row.float(), expected, atol=1e-4, rtol=1e-3)


@torch.no_grad()
def test_a_rotating_head_only_knows_distances(monkeypatch):
    """Tell everybody the same lie and nothing changes. Tell one word and its attention moves."""
    model = load("SmolLM2")
    monkeypatch.setattr(w15b, "LENGTH", 140)
    monkeypatch.setattr(w15b, "HERE", torch.tensor([100, 131]))
    first, later = (0, 0), (3, 0)
    reader = w15b.Reader(model, w15b.random_words(model, 1, seed=3), [first, later])
    truth = reader.ask(later)
    assert_close(reader.ask(later, own=-3, others=-3), truth, atol=1e-4, rtol=1e-3)
    assert (reader.ask(later, own=-3) - truth).abs().max() > 1e-2
    # A head sees the hidden words again, so in block 0 hiding changes nothing.
    assert_close(reader.ask(first, hide=[1, 2, 3]), reader.ask(first))
    assert (reader.ask(later, hide=[1, 2, 3]) - truth).abs().max() > 1e-4


# The guide


def guide() -> str:
    """The second exercise of W15."""
    week = next(part for part in re.split(r"(?m)^## ", README) if part.startswith("W15"))
    parts = re.split(r"(?m)^### ", week)
    return " ".join(next(part for part in parts if part.startswith("Second exercise")).split())


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W15b"), guide()
    models = result["models"]
    assert result["texts of each kind"] == 8
    best = {name: next(iter(kinds["random words"])) for name, kinds in models.items()}

    def number(name, case, place):
        return f"{models[name]['random words'][best[name]][case][place]['mean']:.2f}"

    gpt2, *others = models
    quotes = [
        "put {} and {} of their attention on the word 4 back".format(
            *(number(name, w15b.PLACE, "target") for name in others)
        ),
        f"it keeps {number(gpt2, w15b.PLACE, 'previous')} on the previous word",
        (
            f"has {number(gpt2, w15b.HIDDEN, 'previous')} left on the previous word and puts "
            f"{number(gpt2, w15b.HIDDEN, 'target')} on the word 4 back"
        ),
        "the other two keep {} and {} where they belong".format(
            *(number(name, w15b.HIDDEN, "previous") for name in others)
        ),
    ]
    for name in models:
        truth, control = (
            models[name]["random words"][best[name]][case]["previous"]["mean"]
            for case in (w15b.TRUTH, w15b.CONTROL)
        )
        assert abs(truth - control) < 0.02, "The guide says the control hardly changes anything."
    head = models["GPT-2"]["random words"][best["GPT-2"]]
    pages = models["GPT-2"]["course pages"][best["GPT-2"]]
    quotes += [
        f"{head['no place']['previous']['mean']:.2f} on random words",
        f"{pages['no place']['previous']['mean']:.2f} on course pages",
        f"earlier, head 4.11 still puts {head['far lie']['previous']['mean']:.2f} on the previous",
        f"eight texts of random words with {result['asking words per text']} asking words each",
        "On course pages, lie B moves head 4.11 further, to {:.2f} and {:.2f}".format(
            *(pages[w15b.HIDDEN][word]["mean"] for word in ("previous", "target"))
        ),
        "it's {:.2f} on random words and {:.2f} on course pages".format(
            *(kind["late words, very far lie"]["previous"]["mean"] for kind in (head, pages))
        ),
    ]
    held = {
        "its own word": w15b.HIDDEN,
        "a copy of the word 4 back": "lie B, previous word a copy of the one 4 back",
        "a copy of the word 8 back": "lie B, previous word a copy of the one 8 back",
    }
    quotes += [
        f"| {label} | " + " | ".join(f"{head[k][w]['mean']:.2f}" for w in ("previous", "target"))
        for label, k in held.items()
    ]
    copied = models["GPT-2"]["random words"]["5.6"][held["a copy of the word 4 back"]]
    weaker = [models["GPT-2"]["random words"][name] for name in ("6.8", "5.6")]
    quotes += [
        "Of the {} and {} they normally put on the previous word, {} and {} are left, and the "
        "word 4 back gets {} and {}".format(
            *(
                f"{row[case][where]['mean']:.2f}"
                for case, where in (
                    (w15b.TRUTH, "previous"),
                    (w15b.HIDDEN, "previous"),
                    (w15b.HIDDEN, "target"),
                )
                for row in weaker
            )
        )
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert f"Head 5.6 hardly does: {copied['previous']['mean']:.2f}" in text
    # The first printout stays silent about the question that follows it.
    first, second = w15b.summary(result), w15b.second_summary(result)
    assert all(name in second and name not in first for name in w15b.COPIES)
    printed = first + second
    for number in re.findall(r"\b[01]\.\d\d\b", text):
        assert number in printed


def test_previous_word_tables_have_rows():
    result = core.saved("W15b")
    models = result["models"]
    # Only GPT-2 has the two follow-up runs with a copy in the previous place.
    for printed, count in (
        (w15b.summary(result), sum(len(kinds) for kinds in models.values())),
        (w15b.second_summary(result), len(models["GPT-2"])),
    ):
        lines = printed.splitlines()
        headings = [i for i, line in enumerate(lines) if line.startswith("  attention 1 back,")]
        assert len(headings) == count
        assert all(lines[i + 1].startswith("    ") for i in headings)


def test_guide_describes_every_chosen_head():
    models, text = core.saved("W15b")["models"], guide()
    places = {
        where: [
            f"{next(iter(models[name]['random words'].values()))[f'lie A, only {where}']['target']['mean']:.2f}"
            for name in ("SmolLM2", "Qwen2.5")
        ]
        for where in (w15b.BEFORE_THE_HEAD, w15b.IN_THE_HEAD)
    }
    before, inside = places.values()
    assert before[0] == before[1]
    assert f"the lie puts {before[0]} in both models on the word 4 back" in text
    assert "Told only in the head's own block, it's {} and {}".format(*inside) in text
    for name, kinds in models.items():
        table = kinds["random words"]
        assert len(table) == w15b.TOP
        for head, row in table.items():
            if name == "GPT-2":
                assert head in text
                assert row[w15b.PLACE]["target"]["mean"] < 0.1
            else:
                assert row[w15b.PLACE]["target"]["mean"] > 0.5
                assert row[w15b.HIDDEN]["target"]["mean"] < 0.05


def test_figure_draws():
    assert len(w15b.draw(core.saved("W15b")).axes) == 3
