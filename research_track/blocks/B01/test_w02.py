"""Compare W02 with stock GPT-2, wrong answers and its saved result."""

import copy
import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import gpt2_core as core
from . import w02


@pytest.fixture(scope="module")
def model():
    try:
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 is not in the local cache")


def broken():
    namespace = {"torch": torch}
    exec(dedent(w02.BROKEN), namespace)  # noqa: S102
    return namespace["broken_ignore_hint_loss"]


# The exercise


def with_kl_div(now, before):
    target = before.exp().mean(1, keepdim=True).expand_as(now)
    loss = torch.nn.functional.kl_div(now, target, reduction="sum")
    return loss / (now.shape[0] * now.shape[1])


def with_loops(now, before):
    """One thing at a time, in log space and double precision."""
    losses = []
    for answers, original in zip(now.double(), before.double(), strict=True):
        target = original.logsumexp(0) - torch.tensor(len(original)).log()
        losses += [(target.exp() * (target - answer)).sum() for answer in answers]
    return torch.stack(losses).mean()


@pytest.mark.parametrize("answer", [w02.ignore_hint_loss, with_kl_div, with_loops])
def test_check_accepts_correct_answers(answer):
    w02.check(answer)


def divergence(target, now):
    return (target * (target.log() - now)).sum(-1)


def over_hints(before):
    return before.exp().mean(1, keepdim=True)


def rebuilt_from_a_number(now, before):
    """The right value, but nothing leads back to the model."""
    return torch.tensor(w02.ignore_hint_loss(now, before).tolist(), requires_grad=True)


def half_detached(now, before):
    half = now.shape[0] // 2 or 1
    return w02.ignore_hint_loss(torch.cat([now[:half].detach(), now[half:]]), before)


def changes_its_input(now, before):
    loss = w02.ignore_hint_loss(now, before)
    before -= 1
    return loss


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "averaged over the things"),
        (lambda now, before: w02.ignore_hint_loss(now, now), "from `before`"),
        (lambda now, before: w02.ignore_hint_loss(now, now.detach()), "from `before`"),
        (lambda now, before: divergence(before.mean(1, True).exp(), now).mean(), "logarithms"),
        (lambda now, before: divergence(before.mean(1, True).softmax(-1), now).mean(), "logarithm"),
        (
            lambda now, before: divergence(now.exp(), over_hints(before).log()).mean(),
            "other way around",
        ),
        (lambda now, before: divergence(over_hints(before), now).sum(), "adding them up"),
        (lambda now, before: divergence(over_hints(before), now).sum(1).mean(), "adding them up"),
        (lambda now, before: divergence(over_hints(before), now).sum() / 24, "value is wrong"),
        (lambda now, before: divergence(before.exp(), now).mean(), "still depends on the hint"),
        (
            lambda now, before: divergence(before.exp().mean((0, 1), True), now).mean(),
            "one target for each thing",
        ),
        (lambda now, before: -w02.ignore_hint_loss(now, before), "sign"),
        (lambda now, before: -(over_hints(before) * now).sum(-1).mean(), "cross-entropy"),
        (
            lambda now, before: (over_hints(before) * (over_hints(before).log() - now)).mean(),
            "over the vocabulary",
        ),
        (lambda now, before: w02.ignore_hint_loss(now, before).detach(), "needs its gradient"),
        (rebuilt_from_a_number, "needs its gradient"),
        (half_detached, "needs its gradient"),
        (lambda now, before: divergence(over_hints(before), now), "one number"),
        (changes_its_input, "changed `before`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w02.check(mistake)


def test_the_mistake_is_the_control():
    """So the saved control shows what the broken loss does."""
    now, before = (torch.randn(3, 4, 9).log_softmax(-1) for _ in range(2))
    assert_close(broken()(now, before), w02.ignore_thing_loss(now, before))


# The experiment


def prompts():
    return core.encode([w02.TRAINED_ON[0].format(color) for color in w02.COLORS[:3]])


def small_training_set():
    """Two things with three hints each, and what GPT-2 says before training."""
    resid = torch.stack(w02.cached(w02.COLORS[:3], w02.TRAINED_ON[:2]))
    with torch.no_grad():
        return resid, torch.stack([w02.answer(one) for one in resid])


@torch.no_grad()
def test_the_untrained_model_is_stock_gpt2(model):
    tokens = prompts()
    stock = model(tokens).logits[:, -1].log_softmax(-1)
    assert_close(w02.answer(w02.run_early(tokens)), stock, atol=1e-3, rtol=1e-4)


@torch.no_grad()
def test_a_push_is_a_change_of_one_bias(model):
    """Training B edits a cached state. In stock GPT-2, that's the output bias of block 8's MLP."""
    tokens = prompts()
    push = torch.randn(core.WIDTH, generator=torch.Generator().manual_seed(0))
    edited = copy.deepcopy(model)
    bias = edited.transformer.h[w02.BLOCK - 1].mlp.c_proj.bias
    assert bias.shape == push.shape
    bias += push
    stock = edited(tokens).logits[:, -1].log_softmax(-1)
    assert_close(w02.answer(w02.run_early(tokens) + push), stock, atol=1e-3, rtol=1e-4)


def test_training_changes_its_own_part_only(model):
    resid, before = small_training_set()
    usual, block = copy.deepcopy(model.state_dict()), model.transformer.h[w02.BLOCK]
    trained = {
        which: w02.train(which, w02.ignore_hint_loss, resid, before, steps=2) for which in "AB"
    }
    assert all(torch.equal(value, usual[name]) for name, value in model.state_dict().items())
    assert model.transformer.h[w02.BLOCK] is block
    assert not any(one.requires_grad for one in model.parameters())

    pairs = list(zip(trained["A"].block.parameters(), block.parameters(), strict=True))
    assert not any(torch.equal(new, old) for new, old in pairs)
    assert not trained["A"].push.any()
    assert trained["B"].block is block
    assert trained["B"].push.all()


def test_training_gives_the_same_weights_twice(model):
    resid, before = small_training_set()
    for which in "AB":
        one, two = (
            w02.train(which, w02.ignore_hint_loss, resid, before, steps=2) for _ in range(2)
        )
        assert torch.equal(one.push, two.push)
        for new, old in zip(one.block.parameters(), two.block.parameters(), strict=True):
            assert torch.equal(new, old)


def test_the_block_comes_back_after_an_error(model):
    block = model.transformer.h[w02.BLOCK]
    with pytest.raises(ZeroDivisionError), w02.using(torch.nn.Identity()):
        raise ZeroDivisionError
    assert model.transformer.h[w02.BLOCK] is block


@torch.no_grad()
def test_text_loss_matches_stock_gpt2(model):
    tokens = w02.excerpts(count=2, length=40)
    new, seen = w02.text_loss(tokens, w02.run_early(tokens), torch.zeros(core.WIDTH))
    for row, text in enumerate(tokens):
        scores = model(text[None]).logits[0].log_softmax(-1)
        losses = {True: [], False: []}
        for place in range(1, len(text)):
            known = text[place] in text[:place]
            losses[known].append(-scores[place - 1, text[place]].item())
        assert new[row].item() == pytest.approx(sum(losses[False]) / len(losses[False]), abs=1e-3)
        assert seen[row].item() == pytest.approx(sum(losses[True]) / len(losses[True]), abs=1e-3)


def test_the_new_sentences_are_new():
    trained = set(" ".join(w02.TRAINED_ON).replace(".", "").split())
    things = {"car", "house", "shirt", "ball"}
    assert things < trained
    for words, sentences in w02.FAMILIES.values():
        assert len(set(words)) == 12
        assert len(set(sentences)) == 4
        assert not things & set(" ".join(sentences).replace(".", "").split())
        assert not set(sentences) & set(w02.TRAINED_ON)


# The guide


def guide() -> str:
    """The W02 section, without the first-round study below it."""
    text = (core.HERE / "README.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^##+ ", text)
    return next(part for part in parts if part.startswith("W02"))


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W02"), guide()
    printed = " ".join(w02.summary(result).split())
    models, blue, total = result["models"], result["blue car"], result["prompts per family"]
    before, a, b = (models[name] for name in ("before", "A", "B"))
    thing_a, thing_b, push, large, small = (models[name] for name in w02.CONTROLS)
    percent = w02.percent

    def count(model, family, kind="says it"):
        return sum(model["families"][family][kind])

    def loss(model, kind):
        return f"{model['text'][kind]['loss']:.2f}"

    new, seen, names = "new words", "words seen earlier", "names in a story"
    first = next(iter(w02.FAMILIES))
    assert {percent(one["hint in the state"]) for one in (before, a, b)} == {"100%"}
    assert w02.SHOWN[2] in text.replace("*", "")
    assert [one["answers"][2][0] for one in (before, a, b)] == ["Mary", "Mary", "them"]
    for family in ("animals", "cities", names):
        assert count(b, family, "likelier") == total
        assert count(small, family) == 0
    assert count(large, "cities") == 0
    assert small["loss"][1] < b["loss"][1]
    assert [count(one, "cities", "leads") for one in (before, a)] == [total, total]
    the = [one["families"]["cities"]["most common"] for one in (before, a)]
    assert [word for word, _ in the] == ["the", "the"]

    def signed(value):
        return f"{value:+.1f}".replace("-", "\N{MINUS SIGN}")

    quotes = [
        f"In {percent(before['training prompts'])} of such prompts, the hinted color is GPT-2's",
        f"all {result['trained numbers']['A']:,} weights of block {w02.BLOCK}",
        f"may change {result['trained numbers']['B']} numbers",
        f"take {w02.STEPS} steps on the same {total} prompts",
        f"({w02.STEP_SIZE['A']:.4f} for A, {w02.STEP_SIZE['B']} for B)",
        f"with {percent(a['answers'][2][1])} instead of {percent(before['answers'][2][1])}",
        f"drops from {before['families'][names]['says it'][2]} hints to {a['families'][names]['says it'][2]}",
        f"*blue* gets {percent(blue['hint blue'])} if the hint is *blue*",
        f"and {percent(blue['other hints'])} on average if the hint is another color",
        f"Averaged over all 12 hints, that's {percent(blue['averaged'])}",
        *(
            f"| {family[0].upper()}{family[1:]} | "
            + " | ".join(
                ", ".join(map(str, one["families"][family]["says it"])) for one in (before, a, b)
            )
            + " | "
            + " | ".join(signed(one["families"][family]["lead"]) for one in (before, a, b))
            + " |"
            for family in w02.FAMILIES
        ),
        f"in all {total} stories: {b['families'][names]['times']:.1f} times on average",
        f"down from {before['families'][names]['times']:,.0f} times",
        f"leads the other 11 in all {total} prompts",
        f"which won {the[0][1]} of them before training and wins {the[1][1]} now",
        f"in {count(b, first, 'likelier')} of {total} prompts after B",
        f"After A it's {count(a, first, 'likelier')}, like a coin flip",
        "in 100% of the prompts after A and after B, where guessing gives 8%",
        f"rises from {loss(before, seen)} to {loss(b, seen)}",
        f"on new words from {loss(before, new)} to {loss(b, new)}",
        f"A gives {loss(a, seen)} and {loss(a, new)}",
        f"A keeps {count(large, names)} of {total} names, but only {count(large, 'animals')} animals",
        f"with {3 * w02.STEPS} smaller steps",
        f"leaves {count(push, names)} of the {count(before, names)} names",
        f"falls from {thing_a['loss'][0]:.3f} to {thing_a['loss'][1]:.3f} (A)",
        f"and {thing_b['loss'][1]:.3f} (B)",
    ]
    assert not [quote for quote in quotes if quote not in text]
    assert percent(thing_a["training prompts"]) == "90%"  # "It still says the hinted color"
    assert percent(thing_b["training prompts"]) == "88%"

    section = text.split("```bash")[1]
    numbers = re.findall(r"(?<![\w./-])\d[\d,]*\.?\d*%?(?![\w/])", section)
    allowed = {"0"}  # dimension 0
    missing = {one.rstrip(".,").replace(",", "") for one in numbers} - allowed
    assert not [one for one in missing if one not in printed.replace(",", "")]


def test_the_figure_draws_any_result():
    result = core.saved("W02")
    result["models"]["A"], result["models"]["B"] = (
        result["models"][name] for name in list(w02.CONTROLS)[:2]
    )
    assert w02.draw(result).axes
