"""Compare W16 with stock GPT-2, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
import torch.nn.functional as F
from torch.testing import assert_close

from . import course_text, w16
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

SMALL = 768  # the smallest dictionary, for the quick tests
README = (core.HERE / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def model():
    try:
        dictionaries.dictionary(SMALL)
        return core.load()[1]
    except OSError:
        pytest.skip("GPT-2 or its dictionaries are not in the local cache")


def broken():
    namespace = {"torch": torch, "F": F}
    exec(dedent(w16.BROKEN), namespace)  # noqa: S102
    return namespace["broken_copy_and_control"]


# The exercise


def from_the_two_lengths(states, read, threshold, write, center, noise):
    """Get the part along the state from the distance and the length instead."""
    arm = (states - center).double()
    codes = (torch.einsum("...d,fd->...f", arm, read.double()) + threshold).clamp(min=0)
    short = torch.einsum("...f,fd->...d", codes, write.double())
    length, wanted = arm.norm(dim=-1, keepdim=True), short.norm(dim=-1, keepdim=True)
    distance = (short - arm).norm(dim=-1, keepdim=True)
    along = (length**2 + wanted**2 - distance**2) / (2 * length)
    forward = arm / length
    sideways = noise - (noise * forward).sum(-1, keepdim=True) * forward
    across = (wanted**2 - along**2).clamp(min=0).sqrt()
    return [
        short + center,
        center + along * forward + across * sideways / sideways.norm(dim=-1, keepdim=True),
    ]


def with_named_dimensions(states, read, threshold, write, center, noise):
    """Write out all three dimensions of the states, as the task gives them."""
    codes = torch.einsum("twd,fd->twf", states - center, read).add(threshold).relu()
    copy = torch.einsum("twf,fd->twd", codes, write) + center
    forward = F.normalize(states - center, dim=2)
    along = torch.einsum("twd,twd->tw", copy - states, forward)[:, :, None] * forward
    sideways = noise - torch.einsum("twd,twd->tw", noise, forward)[:, :, None] * forward
    size = torch.linalg.vector_norm(copy - states - along, dim=2, keepdim=True)
    return copy, states + along + size * F.normalize(sideways, dim=2)


def word_by_word(states, read, threshold, write, center, noise):
    rows = [
        w16.copy_and_control(state, read, threshold, write, center, push)
        for state, push in zip(states.flatten(0, -2), noise.flatten(0, -2), strict=True)
    ]
    return tuple(torch.stack(part).view_as(states) for part in zip(*rows, strict=True))


ANSWERS = [w16.copy_and_control, from_the_two_lengths, with_named_dimensions, word_by_word]


@pytest.mark.parametrize("answer", ANSWERS)
def test_check_accepts_correct_answers(answer):
    w16.check(answer)


@torch.no_grad()
@pytest.mark.parametrize("answer", ANSWERS[1:])
def test_accepted_answers_run_in_gpt2(model, answer):
    """They may come back in double precision or in a list, and GPT-2 has to take them."""
    states, ours = parts(course_text.windows(1))
    noise = torch.randn(states[:, 1:].shape, generator=torch.Generator().manual_seed(0))
    theirs = w16.stand_ins(answer, states[:, 1:], SMALL, noise)
    damage = w16.Damage(states)
    for name, new in theirs.items():
        divergences = (damage.everywhere(each)[0] for each in (new, ours[name]))
        assert_close(*divergences, atol=1e-3, rtol=1e-3)


def right(*given):
    return w16.copy_and_control(*given)


def copy_by(rule):
    """Another rule for the copy, next to the right control."""
    return lambda *given: (rule(*given[:5]), right(*given)[1])


def control_by(rule):
    """The right copy, next to another control that knows the copy."""

    def answer(states, read, threshold, write, center, noise):
        copy, _ = right(states, read, threshold, write, center, noise)
        return copy, rule(states, copy, center, noise)

    return answer


def split(states, copy, center):
    """The state's direction, and the copy's error along it and across it."""
    forward = F.normalize(states - center, dim=-1)
    along = ((copy - states) * forward).sum(-1, keepdim=True) * forward
    return forward, along, (copy - states - along).norm(dim=-1, keepdim=True)


def lengths_from_zero(states, copy, center, noise):
    return right_control(states, copy, torch.zeros_like(center), noise)


def right_control(states, copy, center, noise):
    forward, along, size = split(states, copy, center)
    sideways = noise - (noise * forward).sum(-1, keepdim=True) * forward
    return states + along + size * F.normalize(sideways, dim=-1)


def noise_not_made_perpendicular(states, copy, center, noise):
    _, along, size = split(states, copy, center)
    return states + along + size * F.normalize(noise, dim=-1)


def along_with_the_wrong_sign(states, copy, center, noise):
    _, along, _ = split(states, copy, center)
    return right_control(states, copy, center, noise) - 2 * along


def one_size_for_all_words(states, copy, center, noise):
    distance = (copy - states).norm(dim=-1).mean()
    return states + distance * F.normalize(noise, dim=-1)


def own_length_for_the_copy(states, copy, center, noise):
    """The right length, and never mind the distance."""
    length = (copy - center).norm(dim=-1, keepdim=True)
    return center + length * F.normalize(states - center + noise, dim=-1)


def changes_its_input(states, read, threshold, write, center, noise):
    answer = right(states, read, threshold, write, center, noise)
    states -= center
    return answer


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "add `along`"),
        (control_by(lambda s, c, _, n: w16.usual_control(s, c, n)), "not the right length"),
        (control_by(lengths_from_zero), "not the right length"),
        (control_by(noise_not_made_perpendicular), "as far from each state"),
        (control_by(along_with_the_wrong_sign), "not the right length"),
        (control_by(one_size_for_all_words), "as far from each state"),
        (control_by(own_length_for_the_copy), "as far from each state"),
        (control_by(lambda s, c, m, n: right_control(s, c, m, -n)), "`noise` points"),
        (control_by(lambda s, c, m, n: right_control(s, c, m, n.flip(0))), "`noise` points"),
        (control_by(lambda s, c, m, n: c.clone()), "not the copy again"),
        (lambda *given: right(*given)[::-1], "copy first"),
        (lambda *given: right(*given)[0], "two tensors"),
        (
            lambda *given: tuple(part.mean(0) for part in right(*given)),
            "shape of `states`",
        ),
        (copy_by(lambda x, r, t, w, m: torch.relu(x @ r.T + t) @ w + m), "Subtract the center"),
        (copy_by(lambda x, r, t, w, m: torch.relu((x - m) @ r.T + t) @ w), "Add the center back"),
        (copy_by(lambda x, r, t, w, m: ((x - m) @ r.T + t) @ w + m), "Use a ReLU"),
        (copy_by(lambda x, r, t, w, m: torch.relu((x - m) @ r.T) @ w + m), "Add the thresholds"),
        (
            copy_by(lambda x, r, t, w, m: torch.relu((x - m) @ r.T - t) @ w + m),
            "not subtracted",
        ),
        (
            copy_by(lambda x, r, t, w, m: torch.relu((x - m) @ r.T + t) @ r + m),
            "write vectors",
        ),
        (
            copy_by(lambda x, r, t, w, m: (torch.relu((x - m) @ r.T) + t) @ w + m),
            "The copy should be",
        ),
        (changes_its_input, "changed `states`"),
    ],
)
def test_check_names_the_mistake(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w16.check(mistake)


# The experiment


def stock_logits(model, tokens, states=None):
    """Stock GPT-2, with other states before its ninth block if we pass them."""
    hook = None
    if states is not None:
        hook = model.transformer.h[8].register_forward_pre_hook(
            lambda _, inputs: (torch.cat([inputs[0][:, :1], states], dim=1), *inputs[1:])
        )
    try:
        return model(tokens).logits[:, 1:]
    finally:
        if hook:
            hook.remove()


def parts(tokens):
    """The centered states, and the three stand-ins for them."""
    states = dictionaries.states_before_dictionary(tokens)
    words = states[:, 1:]
    noise = torch.randn(words.shape, generator=torch.Generator().manual_seed(0))
    return states, w16.stand_ins(w16.copy_and_control, words, SMALL, noise)


@torch.no_grad()
def test_stand_ins_match_stock_gpt2(model):
    tokens = course_text.windows(2)
    states, made = parts(tokens)
    damage = w16.Damage(states)
    assert_close(damage.own, stock_logits(model, tokens).log_softmax(-1), atol=2e-3, rtol=1e-4)
    for new in made.values():
        stock = stock_logits(model, tokens, new)
        divergence, best = damage.everywhere(new)
        assert_close(divergence, damage.compare(stock), atol=1e-4, rtol=1e-3)
        assert (best == stock.argmax(-1)).float().mean() > 0.99


@torch.no_grad()
def test_giving_back_the_own_states_changes_nothing(model):
    states, _ = parts(course_text.windows(2))
    divergence, best = w16.Damage(states).everywhere(states[:, 1:].clone())
    assert divergence.abs().max() < 1e-6
    assert torch.equal(best, w16.Damage(states).best)


@torch.no_grad()
def test_the_control_matches_the_copy_and_the_usual_one_only_its_distance(model):
    states, made = parts(course_text.windows(2))
    center = dictionaries.dictionary(SMALL).center
    usual, control, copy = (
        w16.shape(states[:, 1:], made[name], center) for name in (w16.USUAL, w16.CONTROL, w16.COPY)
    )
    for key in ("distance", "length", "turn"):
        assert_close(control[key], copy[key], atol=2e-2, rtol=1e-3)
    assert_close(usual["distance"], copy["distance"], atol=1e-2, rtol=1e-3)
    assert (usual["length"] > copy["length"]).float().mean() > 0.99


@torch.no_grad()
def test_noise_from_real_states_varies_like_them(model):
    """Many mixtures have the covariance of the states that they mix."""
    noise = w16.mixed_states(4, 127, torch.Generator().manual_seed(0)).flatten(0, 1)
    others = dictionaries.states_before_dictionary(course_text.windows(8)[4:])[:, 1:]
    others = others.flatten(0, 1) - others.mean((0, 1))
    assert noise.shape == (508, 768)
    largest = others.square().mean(0).topk(20).indices
    theirs, ours = (part[:, largest].std(0) for part in (others, noise / len(others) ** 0.5))
    assert_close(ours, theirs, atol=0, rtol=0.2)


# The guide

OTHER = "control along another word's error"


def guide() -> str:
    """The W16 section, without the first-round study below it."""
    sections = re.split(r"(?m)^##+ ", README)
    return next(part for part in sections if part.startswith("W16"))


def test_guide_quotes_the_saved_result():
    result, text = core.saved("W16"), guide()
    rows, loss = result["stand-ins"], result["next-word loss"]
    worse = result["texts where the copy does more damage"]
    damage = {name: row["divergence"] for name, row in rows.items()}
    ratios = [
        f"{w16.times(damage, w16.COPY, name):.1f} times"
        for name in (w16.USUAL, w16.CONTROL, w16.SHAPED)
    ]
    only = result["noise from real states, same distance only"]["mean"]
    usual, copy = (rows[name] for name in (w16.USUAL, w16.COPY))

    def row(name, label):
        found = rows[name]
        return (
            f"| {label} | {found['distance']:.0f} | {found['length']:.0f} | "
            f"{w16.spread(found['divergence'])} | {100 * found['next word changes']:.0f}% |"
        )

    quotes = [
        f"picks about {result['active features']:.0f} of them for each word",
        f"The states have length {result['length of the state']:.0f}",
        f"misses by {copy['distance']:.0f}",
        f"copy has length {copy['length']:.0f}, and the random state {usual['length']:.0f}",
        f"does {w16.times(damage, w16.COPY, w16.USUAL):.1f} times the damage of this control",
        row(w16.USUAL, "Random, same distance"),
        row(w16.CONTROL, "Random, same distance and length"),
        row(w16.SHAPED, "The same, noise from real states"),
        row(w16.COPY, "Dictionary's copy"),
        f"only {ratios[1]}",
        f"loss from {loss[w16.OWN]:.2f} to {loss[w16.COPY]:.2f}",
        f"does {ratios[2]} the damage of the control",
        f"worse in only {worse[w16.SHAPED]} of {result['texts']} texts",
        "Four more draws of this noise give {:.1f} to {:.1f} times".format(*w16.redrawn(result)),
        "{}, {} and {}".format(*ratios),
        f"it costs {only:.3f}",
        f"{result[OTHER]['mean']:.3f} on average",
        f"worse in {result[w16.SWAPPED]} of {result['texts']} texts",
    ]
    assert not [quote for quote in quotes if quote not in text]


def test_guide_example_matches_the_saved_result():
    shown, text = core.saved("W16")["examples"][0], guide()
    assert f"end up {shown['copy to usual random']:.0f}° apart" in text
    rows, plain = (
        shown["stand-ins"],
        re.sub(
            "[\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}"
            "\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}*]",
            "",
            shown["text"],
        ),
    )
    assert f"*{plain}*" in text
    own, copy, usual = (rows[name] for name in (w16.OWN, w16.COPY, w16.USUAL))
    assert (
        f"state has length {own['length']:.0f}. The copy has length {copy['length']:.0f} and is "
        f"turned by {copy['turn']:.0f}°"
    ) in text
    assert f"length {usual['length']:.0f}, turned by {usual['turn']:.0f}° as well" in text
    evens = {rows[name]["next word"] for name in (w16.OWN, w16.USUAL, w16.CONTROL)}
    assert len(evens) == 1
    for name in (w16.OWN, w16.SHAPED, w16.COPY):
        assert f"*{rows[name]['next word'].strip()}*" in text


def test_the_mistake_does_what_the_guide_says(model):
    result = w16.experiment(copy_and_control=broken(), texts=6)
    rows, text = result["stand-ins"], guide()
    control, copy = rows[w16.CONTROL], rows[w16.COPY]
    damage = {name: row["divergence"] for name, row in rows.items()}
    assert f"{control['distance']:.0f} away instead of {copy['distance']:.0f}" in text
    assert f"length {control['length']:.0f} instead of {copy['length']:.0f}" in text
    assert f"{w16.times(damage, w16.COPY, w16.CONTROL):.1f} times as harmful" in text
    assert w16.draw(core.readable(result)).axes
