"""Check W03's second exercise against wrong answers, the models and its saved results."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w03, w03_models, w03b
from . import gpt2_core as core


@pytest.fixture(scope="module", params=w03b.MODELS)
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w03b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_new_next_key"]


# The exercise


def with_loops(own, changed, noise, places):
    query, key = own
    step = (changed[1] - key).square().sum(-1, keepdim=True).sqrt()
    random = key + torch.nn.functional.normalize(noise, dim=-1) * step
    answer = torch.zeros(3, *query.shape[:2], len(places))
    for row, new in enumerate((key, changed[1], random)):
        for column, place in enumerate(places.tolist()):
            keys = key.clone()
            keys[:, :, place + 1] = new[:, :, place + 1]
            scores = torch.einsum("thd,thwd->thw", query[:, :, place], keys)
            attention = (scores / query.shape[-1] ** 0.5).softmax(-1)
            answer[row, :, :, column] = attention[..., place + 1]
    return answer


def without_the_softmax(own, changed, noise, places):
    """Take the next word's part out of the sum and put the new one in."""
    query, key = own
    size = query.shape[-1] ** 0.5
    scores = (query @ key.transpose(-1, -2) / size)[:, :, places]
    row = torch.arange(len(places))
    others = scores.clone()
    others[:, :, row, places + 1] = -torch.inf
    step = (changed[1] - key).norm(dim=-1, keepdim=True)
    news = key, changed[1], key + step * noise / noise.norm(dim=-1, keepdim=True)
    ahead = [(query[:, :, places] * new[:, :, places + 1]).sum(-1) / size for new in news]
    return torch.stack([torch.sigmoid(one - others.logsumexp(-1)) for one in ahead])


@pytest.mark.parametrize("answer", [w03b.new_next_key, with_loops, without_the_softmax])
def test_check_accepts_correct_answers(answer):
    w03b.check(answer)


def with_parts(make):
    """The right function, with something else for the head's own parts or for the changed ones."""

    def answer(own, changed, noise, places):
        return w03b.new_next_key(*make(w03b.Heads(*own), w03b.Heads(*changed), noise, places))

    return answer


def row(index, new):
    """The right rows, except for one of them."""

    def answer(own, changed, noise, places):
        rows = w03b.new_next_key(own, changed, noise, places)
        rows[index] = new(w03b.Heads(*own), w03b.Heads(*changed), noise, places)
        return rows

    return answer


def attention(query, key, places, scale=2.0):
    return (query @ key.transpose(-1, -2) / scale).softmax(-1)[:, :, places, places + 1]


def masked(own, changed, noise, places):
    scores = own.query @ own.key.transpose(-1, -2) / 2
    hidden = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1)
    return scores.masked_fill(hidden, -torch.inf).softmax(-1)[:, :, places, places + 1]


def only_noise(own, changed, noise, places):
    return w03b.new_next_key(own, (changed.query, own.key + noise), noise, places)[1]


def from_the_changed_key(own, changed, noise, places):
    step = (changed.key - own.key).norm(dim=-1, keepdim=True)
    moved = changed.key + step * noise / noise.norm(dim=-1, keepdim=True)
    return w03b.new_next_key(own, (changed.query, moved), noise, places)[1]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "queries and all keys from the changed text"),
        (
            row(1, lambda own, new, _, places: attention(own.query, new.key, places)),
            "replaced every key",
        ),
        (row(0, masked), "mask hides the next word"),
        (row(0, lambda own, new, _, at: attention(own.query, own.key, at, 1.0)), "square root"),
        (row(1, lambda own, *_: attention(own.query, own.key, _[-1])), "second row"),
        (row(2, only_noise), "its own length"),
        (row(2, from_the_changed_key), "not at the changed one"),
        (
            with_parts(lambda own, new, noise, places: (own, new, noise, places - 1)),
            "Not yet, first row",
        ),
        (lambda *args: w03b.new_next_key(*args)[:2], r"\[3, text, head, place\]"),
        (lambda *args: w03b.new_next_key(*args).mean(1), r"\[3, text, head, place\]"),
        (lambda *args: None, r"\[3, text, head, place\]"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w03b.check(mistake)


# The experiment


@torch.no_grad()
def test_our_heads_are_the_models_heads(model):
    """With the usual mask, our own arithmetic gives the same state as the stock block."""
    index = model.at_depth(1 / 2)
    tokens = w03b.course_pages(model, 2, 40)
    resid = model.states(tokens)[:, index]
    (query, key), value = w03b.heads_and_values(model, index, resid)
    mixed = w03.weights(query, key, w03b.causal(tokens.shape[1])) @ value
    ours = w03b.finish_block(model, index, resid, mixed)
    assert_close(ours, model.run_block(index, resid), atol=1e-3, rtol=1e-4)


@torch.no_grad()
def test_only_the_words_from_the_change_on_get_another_key(model):
    """So nothing before the changed word can explain a difference."""
    tokens, places = w03b.course_pages(model, 2, 40), torch.tensor([20])
    index = model.at_depth(1 / 2)
    own, changed = (
        w03b.heads_and_values(model, index, model.states(one)[:, index])[0].key
        for one in (tokens, w03b.change_word(tokens, places, 1))
    )
    assert_close(own[:, :, :20], changed[:, :, :20], atol=1e-3, rtol=1e-4)
    assert (own[:, :, 21] - changed[:, :, 21]).norm(dim=-1).min() > 0.01


def test_one_word_changes_and_it_is_the_right_one():
    tokens = torch.arange(60).view(3, 20)
    for back in w03b.BACK:
        changed = w03b.change_word(tokens, torch.tensor([7, 13]), back)
        assert (changed != tokens).nonzero()[:2, 1].tolist() == [8 - back, 14 - back]


@torch.no_grad()
def test_the_open_head_reads_what_we_say(model):
    """Give a head its own attention on the next word, and the block does what an open mask does."""
    tokens, places = w03b.course_pages(model, 2, 40), torch.tensor([7, 13, 19])
    states = model.states(tokens)
    index, head = model.at_depth(1 / 2), 1
    resid, loss = states[:, index], w03b.Loss(model, tokens, places)
    (query, key), value = w03b.heads_and_values(model, index, resid)
    words = tokens.shape[1]
    opened = w03.weights(query, key, torch.ones(words, words, dtype=torch.bool))
    mixed = w03.weights(query, key, w03b.causal(words)) @ value
    mixed[:, head, places] = (opened @ value)[:, head, places]
    wanted = loss(model.run_from(index + 1, w03b.finish_block(model, index, resid, mixed)))
    found = loss.one_open_head(index, head, resid, opened[:, head, places, places + 1])
    assert_close(found, wanted, atol=1e-4, rtol=1e-4)


def test_the_induction_heads_of_gpt2_are_the_known_ones():
    """Lesson 1.2 finds 5.1, 5.5, 6.9, 7.2 and 7.10."""
    heads = [one["head"] for one in core.saved("W03b")["GPT-2"]["heads"]]
    known = {f"{block}.{head}" for block, some in w03.INDUCTION.items() for head in some}
    assert set(heads[:5]) == known


# The guide


def guide() -> str:
    """The second exercise of W03, on one line."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    week = next(part for part in re.split(r"(?m)^## ", text) if part.startswith("W03"))
    return " ".join(week.split("### Second exercise")[1].split("### Bonus")[0].split())


def named(row, head):
    return next(one for one in row["heads"] if one["head"] == head)


def pretty(value):
    return w03.signed(value).replace("-", "\N{MINUS SIGN}")


def test_guide_quotes_the_saved_result():
    result, text, percent = core.saved("W03b"), guide(), w03b.percent
    printed = w03b.summary(result)
    gpt2, smol = result["GPT-2"], result["SmolLM2"]
    best, other = named(gpt2, "5.1"), named(smol, "18.6")
    quotes = [
        f"head 5.1 drops from {percent(best['own'])} to {percent(best['changed']['1'])}",
        f"just as far at random, and {percent(best['random'])} stays",
        (
            f"18.6 ({percent(other['own'])} to {percent(other['changed']['1'])}, "
            f"and {percent(other['random'])} at random)"
        ),
        f"the loss changes by {pretty(best['loss']['own']['change'])}",
        f"With the new key, it's {pretty(best['loss']['changed']['change'])}",
        f"5.1 keeps only {percent(best['changed']['2'])}",
        f"puts about {round(10 * best['own']) * 10}% of its attention on the next word",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "The other four heads do the same", and 18.6 is the strongest induction head of SmolLM2.
    for row in gpt2["heads"][:5]:
        assert row["changed"]["1"] < 0.1 * row["own"] and row["random"] > 0.8 * row["own"]
    assert smol["heads"][0]["head"] == "18.6"
    for number in ("61%", "58%", "39%", "46%", "-0.33", "-0.02"):
        assert number in printed


def test_guide_quotes_the_three_models():
    result, text = core.saved("W03_models"), guide()
    rows = list(result.values())

    def table(name, cells):
        return f"| {name} | " + " | ".join(cells) + " |"

    def drop(one):
        low, high = one["interval"]
        shown = [f"{-value:.2f}".replace("-0.00", "0.00") for value in (one["change"], high, low)]
        return f"{shown[0]} [{shown[1]}, {shown[2]}]".replace("-", "\N{MINUS SIGN}")

    first = "first block with an induction head"
    before, inside = (
        [row["groups"][key] for row in rows]
        for key in ("before the first induction head", "blocks with induction heads")
    )
    qwen = result["Qwen2.5"]
    match, place = (named(qwen["keys"], head) for head in ("9.13", "8.3"))
    percent, ahead = w03b.percent, w03b.ahead(qwen["keys"])
    kept = w03_models.keepers(qwen["keys"])
    another = qwen["keys"]["every head"]["another word"][8 * qwen["keys"]["heads in a block"] + 3]
    assert kept["heads"] == ahead["keep more than half"] == 10
    gains = [-qwen["through the next word"][block]["change"] for block in (9, 11)]
    quotes = [
        table(
            "First block with an induction head", [f"{r[first]} of {r['of blocks']}" for r in rows]
        ),
        table("Blocks before it", [drop(one).split()[0] for one in before]),
        table("Blocks with induction heads", [drop(one) for one in inside]),
        f"9.13 drops from {percent(match['own'])} to {percent(match['changed']['1'])}",
        f"8.3 goes only from {percent(place['own'])} to {percent(place['changed']['1'])}",
        f"8.3 drops to {percent(another)}, and only {kept['keep it for another word']} of the ten",
        (
            f"Of the {ahead['heads']} heads that put at least 20% on the next word, "
            f"{ahead['keep more than half']} keep more than half"
        ),
        f"gain only {gains[0]:.2f} and {gains[1]:.2f}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert place["score"] < w03b.LOW and place["kind"] == "other"
    heads = qwen["induction heads in each block"]
    assert heads[9] + heads[11] == 6


def test_the_mistake_does_what_the_guide_says():
    try:
        result = w03b.experiment(new_next_key=broken(), models=["GPT-2"], count=6)["GPT-2"]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    head, percent = named(result, "5.1"), w03b.percent
    assert f"5.1 goes from {percent(head['own'])} to {percent(head['changed']['1'])}" in guide()
    every = result["every head"]
    for score, own, changed in zip(every["score"], every["own"], every["changed"], strict=True):
        # "All that put more than 10% on the next word climb over the line"
        assert score <= w03b.HIGH or own <= 0.1 or changed > own
