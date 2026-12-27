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


def attention(query, key, places, scale=None):
    scale = scale or query.shape[-1] ** 0.5
    return (query @ key.transpose(-1, -2) / scale).softmax(-1)[:, :, places, places + 1]


def always_divides_by(scale):
    """Right for heads of one width only: the check asks with 4 numbers per head, then with 7."""

    def answer(own, changed, noise, places):
        factor = own[0].shape[-1] ** 0.5 / scale
        return w03b.new_next_key((own[0] * factor, own[1]), changed, noise, places)

    return answer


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


def all_at_once(which):
    """Put every next word's new key into one table, instead of testing one place at a time."""

    def change(own, changed, noise, places):
        step = (changed.key - own.key).norm(dim=-1, keepdim=True)
        new = (changed.key, own.key + step * noise / noise.norm(dim=-1, keepdim=True))[which - 1]
        table = own.key.clone()
        table[:, :, places + 1] = new[:, :, places + 1]
        return attention(own.query, table, places)

    return row(which, change)


def noise_of_the_asking_word(own, changed, noise, places):
    return w03b.new_next_key(own, changed, noise.roll(1, 2), places)[2]


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "queries and all keys from the changed text"),
        (always_divides_by(2), "square root of the size"),
        (always_divides_by(8), "square root of the size"),
        (
            row(1, lambda own, new, _, places: attention(own.query, new.key, places)),
            "replaced every key",
        ),
        (row(0, masked), "mask hides the next word"),
        (row(0, lambda own, new, _, at: attention(own.query, own.key, at, 1.0)), "square root"),
        (row(1, lambda own, *_: attention(own.query, own.key, _[-1])), "second row"),
        (all_at_once(1), "Each place is a test of its own"),
        (all_at_once(2), "Each place is a test of its own"),
        (row(2, noise_of_the_asking_word), "Take those of the next word"),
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
        f"but by {pretty(best['loss']['changed']['change'])} with the new key",
        f"puts about {round(10 * best['own']) * 10}% of its attention on the next word",
        f"An equal share for every word would be {percent(1 / (w03b.LENGTH + 1))}",
        f"We test {gpt2['places in a text']} places in each text",
        f"a new key alone leaves {percent(best['changed']['1'])}",
        f"a new query alone leaves {percent(best['another word asks'])}",
        f"both change together, it's {percent(best['another word asks, and the key fits it'])}",
        f"more than {100 * w03b.HIGH:.0f}% of their attention on the right word",
    ]
    assert not [quote for quote in quotes if quote not in text]
    # "GPT-2's other four do the same", and 18.6 is the strongest induction head of SmolLM2.
    for row in gpt2["heads"][:5]:
        assert row["changed"]["1"] < 0.1 * row["own"] and row["random"] > 0.8 * row["own"]
        # The other side alone breaks the match, too, and both together restore it.
        assert row["another word asks"] < 0.1 * row["own"]
        assert row["another word asks, and the key fits it"] > 0.8 * row["own"]
    assert smol["heads"][0]["head"] == "18.6"
    for head in ("7.11", "5.8"):  # "need the match, too"
        blue = named(gpt2, head)
        assert blue["kind"] == "other" and blue["score"] < w03b.HIGH
        assert blue["changed"]["1"] < 0.15 * blue["own"]
        assert blue["another word asks"] < 0.15 * blue["own"]
        assert blue["another word asks, and the key fits it"] > blue["own"]
    orange = sum(score > w03b.HIGH for score in gpt2["every head"]["score"])
    assert f"({orange} heads in GPT-2, with the five from 1.2 among them)" in text
    for number in ("61%", "58%", "39%", "46%", "-0.33", "-0.02"):
        assert number in printed


def test_guide_quotes_the_three_models():
    result, text, percent = core.saved("W03_models"), guide(), w03b.percent
    for row in result.values():  # "none before the first induction head"
        assert f"{row['groups']['before the first induction head']['change']:.2f}" in (
            "0.00",
            "-0.00",
        )
    smol, qwen = result["SmolLM2"], result["Qwen2.5"]
    place, count = named(qwen["keys"], "8.3"), qwen["keys"]["heads in a block"]
    word, history, both = (
        percent(qwen["keys"]["every head"][kind][8 * count + 3])
        for kind in (w03_models.WORD, w03_models.HISTORY, w03_models.BOTH)
    )
    gains = [-qwen["through the next word"][block]["change"] for block in (9, 11)]
    left = w03_models.keepers(qwen["keys"])
    assert left["heads"] == 10
    quotes = [
        f"8.3 only goes from {percent(place['own'])} to {percent(place['changed']['1'])}",
        f"8.3 keeps {word}",
        f"it keeps {history}",
        f"Do both, and it's {both}",
        f"only {left[w03_models.BOTH]} do after both",
        f"have six and gain only {gains[0]:.2f} and {gains[1]:.2f}",
        f"has none and gains {-smol['through the next word'][24]['change']:.2f}",
        f"best head reaches {percent(smol['highest score in each block'][24])}",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert place["score"] < w03b.LOW and place["kind"] == "other"
    heads = qwen["induction heads in each block"]
    assert heads[9] + heads[11] == 6 and smol["induction heads in each block"][24] == 0


@torch.no_grad()
def test_one_changed_word_gives_the_key_of_the_changed_text(model, monkeypatch):
    """The long run reads the text only up to the changed word. A whole text gives the same key."""
    if model.name != "GPT-2":
        pytest.skip("one model is enough")
    monkeypatch.setattr(w03b, "STEP", 40)  # three places are enough here
    found = w03_models.word_or_history(model, 2)
    tokens = w03b.course_pages(model, 2, w03b.LENGTH)
    places = torch.arange(w03b.FIRST, w03b.LENGTH, w03b.STEP)
    states, index, at = model.states(tokens), 5, slice(5 * model.heads, 6 * model.heads)
    own, _ = w03b.heads_and_values(model, index, states[:, index])
    word, history = own.key.clone(), own.key.clone()
    for place in (places + 1).tolist():
        other = tokens.roll(1, 0)
        one_word, one_history = tokens.clone(), other.clone()
        one_word[:, place], one_history[:, place] = other[:, place], tokens[:, place]
        for key, changed in ((word, one_word), (history, one_history)):
            heads, _ = w03b.heads_and_values(model, index, model.states(changed)[:, index])
            key[:, :, place] = heads.key[:, :, place]
    for kind, key in ((w03_models.WORD, word), (w03_models.HISTORY, history)):
        changed = w03b.Heads(own.query, key)
        wanted = w03b.new_next_key(own, changed, own.key, places)[w03b.CHANGED].mean((0, 2))
        assert_close(torch.tensor(found[kind][at]), wanted, atol=1e-4, rtol=1e-3)


def test_the_mistake_does_what_the_guide_says():
    try:
        result = w03b.experiment(new_next_key=broken(), models=["GPT-2"], count=6)["GPT-2"]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")
    head = named(result, "5.1")
    assert f"(This run uses {result['texts']} texts.)" in guide()
    assert head["changed"]["1"] > head["own"] + 0.1
    every = result["every head"]
    for score, own, changed in zip(every["score"], every["own"], every["changed"], strict=True):
        # "All that put more than 10% on the next word climb over the line"
        assert score <= w03b.HIGH or own <= 0.1 or changed > own
