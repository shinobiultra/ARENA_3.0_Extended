"""Check W21's second exercise against wrong answers, the stock models and its saved results."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import decoders, w21_models, w21b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

ITEM = gpt2.Item(("Mary", "John"), 1, "store", "book")
NEW = ("Tom", "Kate")


@pytest.fixture(scope="module", params=list(decoders.MODELS))
def model(request):
    try:
        return decoders.load(request.param)
    except OSError:
        pytest.skip(f"{request.param} is not in the local cache")


def broken():
    namespace = {"gpt2": gpt2}
    exec(dedent(w21b.BROKEN), namespace)  # noqa: S102
    return namespace["broken_crossed_donors"]


# The exercise


def with_a_table(item, new_names, frames):
    """Written out for each of the two slots."""
    starts = {0: (4, 6, 2, 4), 1: (4, 2, 6, 4)}[item.slot]
    slots = item.slot, item.slot, 1 - item.slot, 1 - item.slot
    return {
        shared: frames[start].format(
            first=f" {new_names[0]}",
            second=f" {new_names[1]}",
            repeat=f" {new_names[slot]}",
            place=item.place,
            thing=item.thing,
        )
        for shared, start, slot in zip(w21b.SHARED, starts, slots, strict=True)
    }


@pytest.mark.parametrize("answer", [w21b.crossed_donors, with_a_table])
def test_check_accepts_correct_answers(answer):
    w21b.check(answer)


def changed(**new):
    """The right donors, except for some of them. Each value is (slot differs, first token)."""

    def answer(item, new_names, frames):
        donors = w21b.crossed_donors(item, new_names, frames)
        for name, change in new.items():
            donors[name.replace("_", " ")] = change(item, new_names, frames)
        return donors

    return answer


def one(names=None, flip=False, start=4):
    def text(item, new_names, frames):
        slot = 1 - item.slot if flip else item.slot
        return gpt2.Item(names or new_names, slot, item.place, item.thing).text(frames[start])

    return text


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "should repeat a name at token"),
        (changed(order_and_token=one(flip=True)), "should repeat its first name"),
        (changed(neither=one()), "should repeat its second name"),
        (changed(order_only=one()), "at token 6. .*name at token 4"),
        (changed(order_and_token=one(names=("Mary", "John"))), "uses a name of the prompt"),
        (changed(order_and_token=one(names=("Yvonne", "Xavier"))), "wrong order"),
        (changed(token_only=lambda item, names, frames: frames[4]), "filled with the new names"),
        (changed(token_only=lambda item, names, frames: item), "should be a text"),
        (
            lambda item, names, frames: w21b.crossed_donors(item, (min(names), max(names)), frames),
            "wrong order",
        ),
        (
            lambda item, names, frames: w21b.crossed_donors(
                item, names, dict(zip((2, 4, 6), frames.values(), strict=True))
            ),
            "should repeat a name at token",
        ),
        (lambda item, names, frames: None, "Return a dictionary"),
        (lambda item, names, frames: {"neither": ""}, "Return a dictionary"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w21b.check(mistake)


# The experiment


def test_the_names_stand_where_the_donors_need_them(model):
    """All frames are equally long, and token `key` is the first name in every model."""
    lengths = set()
    for start, sentence in w21b.FRAMES.items():
        for slot in (0, 1):
            words = model.words(
                model.encode([gpt2.Item(NEW, slot, "store", "book").text(sentence)])[0]
            )
            assert [words[start], words[start + 2]] == [" Tom", " Kate"]
            assert words.count(f" {NEW[slot]}") == 2
            lengths.add(len(words))
    assert len(lengths) == 1
    assert all(model.is_single(f" {name}") for name in gpt2.NAMES)


def test_the_donors_oppose_order_and_token():
    """Here the prompt repeats its second name, token 6, and its other name is token 4."""
    donors = w21b.crossed_donors(ITEM, NEW, w21b.FRAMES)
    expected = {
        "order and token": ("Kate", 6),
        "order only": ("Kate", 4),
        "token only": ("Tom", 6),
        "neither": ("Tom", 4),
    }
    for shared, (name, token) in expected.items():
        words = donors[shared].replace(",", " ,").split()
        assert words.count(name) == 2
        assert words.index(name) + 1 == token


@torch.no_grad()
def test_patches_match_the_stock_model(model):
    """Replace the heads inside an ordinary forward pass, and compare the last state."""
    items = w21b.prompts(4)
    sentence = w21b.FRAMES[4]
    clean = [item.text(sentence) for item in items]
    damaged = [gpt2.repeat_other_name(item).text(sentence) for item in items]
    texts, donor = w21b.Texts(model, damaged), w21b.Texts(model, clean)
    states = model.states(model.encode(damaged))
    assert_close(texts.final, states[:, -1, -1], atol=2e-3, rtol=1e-4)

    chosen = w21b.CHOSEN[model.name]
    sets = chosen, chosen[:1]
    size = model.width // model.heads
    for heads, ours in zip(sets, texts.patched(donor, sets), strict=True):
        handles = []
        for block in {block for block, _ in heads}:

            def edit(_, given, block=block, heads=heads):
                state = given[0].clone().unflatten(-1, (model.heads, size))
                for at, head in heads:
                    if at == block:
                        state[:, -1, head] = donor.heads[block][:, head]
                return (state.flatten(-2),)

            module = model.blocks[block]
            joined = module.attn.c_proj if model.name == "GPT-2" else module.self_attn.o_proj
            handles.append(joined.register_forward_pre_hook(edit))
        try:
            stock = model.states(model.encode(damaged))[:, -1, -1]
        finally:
            for handle in handles:
                handle.remove()
        assert_close(ours, stock, atol=2e-3, rtol=1e-4)
        assert not torch.allclose(ours, texts.final, atol=1e-1)
    assert_close(texts.patched(texts, sets)[0], texts.final, atol=2e-3, rtol=1e-4)


def test_your_own_sentence_compares_two_donors(model):
    cleft = "It was{first} that{second} met" + w21b.REST
    found = w21b.order_advantage(model, cleft, count=4)
    ahead = found["right order"] - found["wrong order"]
    assert found["advantage"]["mean"] == pytest.approx(ahead, abs=1e-4)
    assert found["donor"].startswith("It was") and found["prompt"].startswith("Late")
    assert w21b.order_advantage(model, cleft, cleft, 4)["prompt"].startswith("It was")


# The saved results


def guide() -> str:
    """The second exercise of W21, on one line, with plain minus signs."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    week = next(part for part in re.split(r"(?m)^## ", text) if part.startswith("W21"))
    return " ".join(week.split("### Second exercise")[1].split()).replace("\N{MINUS SIGN}", "-")


def test_guide_shows_the_real_sentences():
    text = guide()
    for start, sentence in w21b.FRAMES.items():
        written = gpt2.Item(NEW, 1, "store", "book").text(sentence).split(" Kate handed")[0]
        assert f"`frames[{start}]`: *{written} …* | token {start} | token {start + 2} |" in text


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W21b"), guide()
    found = result["GPT-2"]["four heads"]
    order = found["order"]
    low, high = order["interval"]
    quotes = [
        f"on the wrong token brings back {found['donors']['order only']['mean']:+.2f} logits",
        f"on the right token gives {found['donors']['token only']['mean']:+.2f}",
        f"adds {order['mean']:+.2f} (95% interval {low:.2f} to {high:.2f})",
        f"the right token only {found['token']['mean']:+.2f}",
        f"hardly more than the {found['donors']['neither']['mean']:+.2f} of",
    ]
    assert not [quote for quote in quotes if quote not in text]
    for row in result.values():  # "in both models"
        assert row["four heads"]["order"]["mean"] > 5 * abs(row["four heads"]["token"]["mean"])


def test_guide_quotes_the_longer_run():
    result, text = core.saved("W21_models"), guide()

    def share(model, name):
        return f"{result[model]['W21']['rescue'][name]['mean'] / result[model]['W21']['lost']:.0%}"

    def row(label, cell):
        return f"| {label} | {' | '.join(cell(model) for model in decoders.MODELS)} |"

    quotes = [
        row("Heads", lambda m: ", ".join(f"{a}.{b}" for a, b in result[m]["W21"]["chosen"])),
        row("Full donor brings back", lambda m: share(m, "both names, right slot")),
        row("No names, right slot", lambda m: share(m, "no names, right slot")),
    ]
    names = {model: result[model]["names in the heads"] for model in decoders.MODELS}
    quotes.append(
        row("Donor's name read off the heads", lambda m: "{right} of {tests}".format(**names[m]))
    )
    assert {(one["names"], one["right"]) for one in names.values()} == {(12, 48)}  # "always"
    first, second, third = (names[model]["random sets with all right"] for model in names)
    assert {one["random sets"] for one in names.values()} == {40}
    quotes.append(
        f"of 40 random sets of four other heads, {first}, {second} and {third} manage it, too"
    )
    last = result["GPT-2"]["W21"]["steps"][-1]
    assert (last["head"], last["next best"]) == ([8, 6], [8, 5])
    score = f"{last['rescue']:.3f}"
    assert score == f"{last['its rescue']:.3f}"
    quotes.append(f"8.6 and 8.5 both bring back {score} logits")
    assert f"8.6 brings back {score}, the next best 8.5 {score}" in w21_models.summary(result)
    pairs = result["GPT-2"]["sentences"]
    fixed = pairs["cleft, met"]
    assert fixed["prompt"] == pairs["swapped cleft, met"]["prompt"]
    assert fixed["donor"] == pairs["cleft, cleft"]["donor"]
    quotes.append(f"the right order loses by {-fixed['advantage']['mean']:.2f} logits")
    swapped, friend = (
        f"{pairs[pair]['advantage']['mean']:.2f}" for pair in ("swapped cleft, met", "friend, met")
    )
    quotes += [
        f"the right order wins by {swapped} logits",
        f"the right order is still {friend} ahead",
    ]
    assert not [quote for quote in quotes if quote not in text]
    low, high = pairs["cleft, cleft"]["advantage"]["interval"]
    assert low < 0 < high
    mean = pairs["cleft, cleft"]["advantage"]["mean"]
    assert (
        f"no clear advantage, {mean:+.3f} logits (95% interval {low:+.3f} to {high:+.3f})" in text
    )
    for model in ("SmolLM2", "Qwen2.5"):  # "the right order always wins"
        ahead = {name: one["advantage"] for name, one in result[model]["sentences"].items()}
        assert all(one["interval"][0] > 0 for one in ahead.values())
        least = min(ahead, key=lambda pair: ahead[pair]["mean"])
        assert least.startswith("cleft")  # "by the least with *that Kate met*"
    # The learner's own run uses the same sentence, so it prints the same number.
    assert f'try_sentence("{w21_models.CLEFT}")' in text


def test_the_heads_come_from_the_search():
    """The notebook uses the heads that the longer run chose on 32 other prompts."""
    for name, row in core.saved("W21_models").items():
        assert [tuple(head) for head in row["W21"]["chosen"]] == list(w21b.CHOSEN[name])
        # Both runs repeat the same experiment.
        if name in core.saved("W21b"):
            again = core.saved("W21b")[name]["four heads"]["order"]["mean"]
            assert row["W21b"]["four heads"]["order"]["mean"] == pytest.approx(again, abs=0.005)
