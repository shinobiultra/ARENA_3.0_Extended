"""Compare W03 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import torch.nn.functional as F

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
    return namespace["broken_attend"]


# The exercise


def with_einsum(query, key, value, may_read):
    scores = torch.einsum("thaw,thrw->thar", query, key) / query.size(-1) ** 0.5
    weights = torch.where(may_read, scores, float("-inf")).softmax(-1)
    return torch.einsum("thar,thrw->thaw", weights, value)


def with_a_large_number(query, key, value, may_read):
    """Double precision, and a very low score instead of minus infinity."""
    query, key, value = query.double(), key.double(), value.double()
    scores = query @ key.mT / query.shape[-1] ** 0.5 + (~may_read) * -1e9
    return scores.softmax(-1) @ value


def with_exponentials(query, key, value, may_read):
    """Hiding after the exponential is fine, as long as the weights are divided afterwards."""
    weights = (query @ key.mT / query.shape[-1] ** 0.5).exp() * may_read
    return weights / weights.sum(-1, keepdim=True) @ value


def built_in(query, key, value, may_read):
    return F.scaled_dot_product_attention(query, key, value, attn_mask=may_read)


@pytest.mark.parametrize(
    "answer", [w03.attend, with_einsum, with_a_large_number, with_exponentials, built_in]
)
def test_check_accepts_correct_answers(answer):
    w03.check(answer)


def attention(divide=lambda width: width**0.5, hidden=-torch.inf, dim=-1, mask=lambda one: one):
    def answer(query, key, value, may_read):
        scores = query @ key.mT / divide(query.shape[-1])
        return scores.masked_fill(~mask(may_read), hidden).softmax(dim) @ value

    return answer


def after_the_softmax(query, key, value, may_read):
    return (query @ key.mT / query.shape[-1] ** 0.5).softmax(-1) * may_read @ value


def the_weights(query, key, value, may_read):
    scores = query @ key.mT / query.shape[-1] ** 0.5
    return scores.masked_fill(~may_read, -torch.inf).softmax(-1)


def keys_ask(query, key, value, may_read):
    return w03.attend(key, query, value, may_read)


def changes_its_input(query, key, value, may_read):
    answer = w03.attend(query, key, value, may_read)
    value *= 2
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "other way around"),
        (after_the_softmax, "before the softmax"),
        (attention(hidden=0.0), "minus infinity"),
        (attention(divide=lambda width: 1), "square root of the head's width"),
        (attention(divide=lambda width: width), "not by the width"),
        (attention(divide=lambda width: 64**0.5), "Not yet"),
        (attention(dim=-2), "last dimension"),
        (attention(dim=1), "last dimension"),
        (attention(mask=torch.ones_like), "doesn't use `may_read`"),
        (attention(mask=lambda one: torch.ones_like(one).tril()), "causal mask of your own"),
        (attention(mask=lambda one: ~one | torch.eye(len(one)).bool()), "True means"),
        (keys_ask, "Rows of the scores"),
        (the_weights, "one mixed value per word"),
        (changes_its_input, "changed `value`"),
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


@torch.no_grad()
def test_only_the_mask_hides_later_words(model):
    """Change the last word. Earlier words notice in the open block, and only there."""
    tokens = w03.course_pages(1, 30)
    changed = tokens.clone()
    changed[0, -1] = core.token(" bees")
    before, after = (w03.Text(one, 1).states[7] for one in (tokens, changed))
    assert torch.equal(before[:, :-1], after[:, :-1])
    for rule, may_read in w03.rules(31).items():
        states = [
            w03.finish_block(7, one, w03.attend(*w03.queries_keys_values(7, one), may_read))
            for one in (before, after)
        ]
        assert torch.equal(states[0][:, :-1], states[1][:, :-1]) == (rule == w03.OWN)
        next_to_last = torch.equal(states[0][:, -2], states[1][:, -2])
        assert next_to_last == (rule != w03.NONE)


@torch.no_grad()
def test_a_hugging_face_block_alone_has_no_mask(model):
    """True for the attention that we load. The library's default, sdpa, does hide later words."""
    from transformers import GPT2LMHeadModel

    resid = w03.Text(w03.course_pages(1, 24), 1).states[7]
    parts, rules = w03.queries_keys_values(7, resid), w03.rules(25)
    ours = {rule: w03.finish_block(7, resid, w03.attend(*parts, rules[rule])) for rule in rules}
    default = GPT2LMHeadModel.from_pretrained(
        core.MODEL, revision=core.REVISION, local_files_only=True
    )
    for stock, rule in ((model, w03.NONE), (default, w03.OWN)):
        found = stock.transformer.h[7](resid)
        found = found[0] if isinstance(found, tuple) else found
        torch.testing.assert_close(found, ours[rule], atol=1e-3, rtol=1e-3)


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

    right = [w03.percent(row["right"]) for row in (result["GPT-2"], blocks[w03.NONE][7])]
    only = copied["7"]["induction heads only"]["change"], blocks[w03.NONE][7]["change"]
    heads = {name: w03.percent(row["attention"]) for name, row in result["next word"].items()}
    quotes = [
        *(
            f"| {index} | {cell(blocks[w03.NONE][index])} | {cell(blocks[w03.BUT_NEXT][index])} |"
            for index in (0, 4, 5, 7, 11)
        ),
        f"from {right[0]} to {right[1]}",
        *(f"{share} for {name}" for name, share in heads.items()),
        f"{pretty(only[0])} of the {pretty(only[1])}",
        f"to {pretty(copied['7']['another word there']['change'])}",
        f"by {abs(copied['7']['another word there, loss for that word']['change']):.2f}",
        f"{w03.percent(result['block 0']['attention on later words'])} of its attention",
        f"only {pretty(result['block 0']['reads nothing there']['change'])}",
        *(
            f"{pretty(row['0']['change'])} with {length} words"
            for length, row in result["other lengths"].items()
        ),
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert max(row["place"] for row in result["next word"].values()) <= 8
    for quote in ("60%", "-0.79", "+0.09", "+1.84", "39%", "47%"):
        assert quote in printed


def test_guide_example_matches_the_saved_result():
    text = guide()
    red = next(row for row in core.saved("W03")["example"] if row["word"] == "red")
    masked, opened = red["GPT-2, place of next"], red["no mask, place of next"]
    assert red["next"] == "bicycle"
    assert f"*{w03.SENTENCE}*" in text
    assert f"puts it in place {masked} of its list" in text
    assert f"climbs from place {masked} to {opened}" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = core.readable(w03.experiment(attend=broken(), count=6))
    text, own = guide(), result["blocks"][w03.OWN]
    assert f"beats GPT-2 by {-own[7]['change']:.2f} nats" in text
    assert min(range(core.LAYERS), key=lambda index: own[index]["change"]) == 7
    assert own[0]["change"] > 1
    assert w03.draw(result).axes
