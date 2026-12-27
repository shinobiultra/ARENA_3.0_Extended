"""Compare W03 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")

from . import gpt2_core as core
from . import w03

MINUS = "\N{MINUS SIGN}"


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w03.BROKEN), namespace)  # noqa: S102
    return namespace["broken_rules"]


# The exercise


def with_triangles(words):
    everything = torch.ones(words, words)
    return torch.stack([everything.tril(), everything, everything.tril() + everything.triu(2)])


def with_loops(words):
    answer = torch.ones(3, words, words, dtype=torch.bool)
    for i in range(words):
        answer[0, i, i + 1 :] = False
        answer[2, i, i + 1 : i + 2] = False
    return answer


@pytest.mark.parametrize("answer", [w03.rules, with_triangles, with_loops])
def test_check_accepts_correct_answers(answer):
    w03.check(answer)


def with_rule(index, new):
    """The right rules, except for one of them."""

    def answer(words):
        rules = w03.rules(words)
        rules[index] = new(rules).clone()
        return rules

    return answer


def in_small_numbers(words):
    """One byte holds the numbers up to 127, and the experiment has 129 words."""
    place = torch.arange(words).to(torch.int8)
    ahead = place - place[:, None]
    return torch.stack([ahead <= 0, torch.ones(words, words, dtype=torch.bool), ahead != 1])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (in_small_numbers, "Not yet. First"),
        (broken(), "other way around in the first rule"),
        (with_rule(2, lambda rules: rules[2].T), "other way around in the third rule"),
        (with_rule(0, lambda rules: ~rules[0]), "True means may read.*first"),
        (with_rule(1, lambda rules: ~rules[1]), "True means may read.*second"),
        (with_rule(2, lambda rules: ~rules[2]), "True means may read.*third"),
        (with_rule(0, lambda rules: rules[0].tril(-1)), "may also read itself"),
        (with_rule(0, lambda rules: rules[1]), "Not yet. First"),
        (with_rule(1, lambda rules: rules[0]), "Not yet. Second"),
        (with_rule(2, lambda rules: rules[0]), "hides one word"),
        (with_rule(2, lambda rules: rules[1]), "Not yet. Third"),
        (lambda words: list(w03.rules(words)), "torch.stack"),
        (lambda words: None, "one tensor"),
        (lambda words: w03.rules(words)[0], "three rules"),
        (lambda words: w03.rules(5), "three rules"),
        (lambda words: w03.rules(words).float().log(), "True and False"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w03.check(mistake)


# The experiment


@torch.no_grad()
def test_unedited_blocks_are_stock_gpt2_exactly(model):
    text = w03.Text(w03.course_pages(2, 40), 3)
    stock = model(text.tokens, output_hidden_states=True)
    for ours, theirs in zip(text.states[:-1], stock.hidden_states[:-1], strict=True):
        assert torch.equal(ours, theirs)
    assert torch.equal(core.lens(text.states[-1]), stock.logits)


def one_block(resid, may_read):
    query, key, value = w03.queries_keys_values(7, resid)
    return w03.finish_block(7, resid, w03.weights(query, key, may_read) @ value)


@torch.no_grad()
def test_only_the_mask_hides_later_words(model):
    """Change the last word. Earlier words notice in the open block, and only there."""
    tokens = w03.course_pages(1, 30)
    changed = tokens.clone()
    changed[0, -1] = core.token(" bees")
    before, after = (w03.Text(one, 1).states[7] for one in (tokens, changed))
    assert torch.equal(before[:, :-1], after[:, :-1])
    for rule, may_read in zip(w03.RULES, w03.rules(31), strict=True):
        states = [one_block(one, may_read) for one in (before, after)]
        assert torch.equal(states[0][:, :-1], states[1][:, :-1]) == (rule == w03.OWN)
        next_to_last = torch.equal(states[0][:, -2], states[1][:, -2])
        assert next_to_last == (rule != w03.NONE)


@torch.no_grad()
def test_a_hugging_face_block_alone_has_no_mask(model):
    """True for the attention that we load. The library's default, sdpa, does hide later words."""
    from transformers import GPT2LMHeadModel

    resid = w03.Text(w03.course_pages(1, 24), 1).states[7]
    masked, opened, _ = (one_block(resid, may_read) for may_read in w03.rules(25))
    default = GPT2LMHeadModel.from_pretrained(
        core.MODEL, revision=core.REVISION, local_files_only=True
    )
    for stock, ours in ((model, opened), (default, masked)):
        found = stock.transformer.h[7](resid)
        found = found[0] if isinstance(found, tuple) else found
        torch.testing.assert_close(found, ours, atol=1e-3, rtol=1e-3)


def test_with_its_own_mask_nothing_changes():
    result = core.saved("W03")
    for row in result["blocks"][w03.OWN]:
        assert row["change"] == 0 and row["interval"] == [0, 0]


# The guide


def guide() -> str:
    """The W03 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    return next(part for part in re.split(r"(?m)^##+ ", text) if part.startswith("W03"))


def test_guide_quotes_the_saved_result():
    result = core.saved("W03")
    text, printed = guide(), w03.summary(result)
    blocks, copied = result["blocks"], result["blocks 5 to 7"]

    def pretty(value):
        return w03.signed(value).replace("-", MINUS)

    def cell(row):
        return w03.show(row).replace("-", MINUS)

    found = {name: pretty(row["change"]) for name, row in copied["7"].items()}
    heads = {name: w03.percent(row["attention"]) for name, row in result["next word"].items()}
    more, late = result["no mask in block 7 for"], result["attention when words repeat"]
    twice, five = (w03.percent(late[times]["7.11"]) for times in ("2 times", "5 times"))
    quotes = [
        *(
            f"| {index} | {cell(blocks[w03.NONE][index])} | {cell(blocks[w03.BUT_NEXT][index])} |"
            for index in (0, 5, 7)
        ),
        f"intervals over the {result['texts']} texts",
        f"5.1 puts {heads['5.1']} of its attention on the next word",
        f"alone, the loss changes by {found['no mask for the induction heads']}",
        f"(all three together: {pretty(more['7.2, 7.10 and 7.11']['change'])})",
        f"come twice, it puts {twice} of its attention on the right word",
        f"When they come five times, it's {five}",
        f"gone ({found['induction heads find another word']})",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert max(row["place"] for row in result["next word"].values()) <= 8
    # "Most of the rest comes from 7.11"
    whole, two = blocks[w03.NONE][7]["change"], copied["7"]["no mask for the induction heads"]
    assert more["7.2, 7.10 and 7.11"]["change"] - two["change"] < 0.5 * (whole - two["change"])
    for quote in ("60%", "-0.79", "-0.46", "-0.36"):
        assert quote in printed


def test_guide_example_matches_the_saved_result():
    text = guide()
    red = next(row for row in core.saved("W03")["example"] if row["word"] == "red")
    masked, opened = red["GPT-2, place of next"], red["no mask, place of next"]
    assert red["next"] == "bicycle"
    assert f"*{w03.SENTENCE}*" in text
    assert f"puts it in place {masked} of its list" in text
    assert f"lifts *bicycle* from place {masked} to {opened}" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = core.readable(w03.experiment(rules=broken(), count=6))
    text, own = guide(), result["blocks"][w03.OWN]
    assert f"beats GPT-2 by {-own[7]['change']:.2f} nats" in text
    assert min(range(core.LAYERS), key=lambda index: own[index]["change"]) == 7
    assert own[0]["change"] > 1
    assert w03.draw(result).axes
