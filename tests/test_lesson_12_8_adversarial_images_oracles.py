"""12.8's exercise tests must pass the solutions and other right answers, and fail deliberately wrong variants."""

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F
from scipy.stats import beta, norm

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

LESSON = "chapter12_vlm_interpretability.exercises.part8_adversarial_images"
tests = importlib.import_module(f"{LESSON}.tests")
S = importlib.import_module(f"{LESSON}.solutions")

SOLUTIONS = (
    "clip_scores margin pixel_gradient one_step random_signs many_steps make_controls edge_band no_gradient "
    "noisy_votes certify attack_the_vote change_in_patches match_length"
).split()


@pytest.mark.parametrize("name", SOLUTIONS)
def test_solution_passes(name):
    getattr(tests, f"test_{name}")(getattr(S, name))


# ---- Part 1 ----------------------------------------------------------------------------------------------------------


def _scores_raw_pixels(clip, images):
    """Wrong: forgets CLIP's pixel normalisation."""
    return clip.scale * F.normalize(clip.embed(images), dim=-1) @ clip.text_emb.T


def _scores_no_unit_length(clip, images):
    """Wrong: dot products instead of cosines."""
    return clip.scale * clip.embed((images - clip.mean) / clip.std) @ clip.text_emb.T


def _scores_without_gradient(clip, images):
    """Wrong: nothing flows back to the pixels."""
    return S.clip_scores(clip, images).detach()


def _margin_right_name_is_its_own_rival(scores, labels):
    """Wrong: the best score includes the right name's, so the margin is never positive."""
    return scores.gather(1, labels[:, None])[:, 0] - scores.amax(1)


def _margin_sorted(scores, labels):
    """Right: drops the right name's column instead of masking it."""
    rows = [
        s[y] - t.cat([s[:y], s[y + 1 :]]).max() for s, y in zip(scores, labels.tolist(), strict=True)
    ]
    return t.stack(rows)


def _gradient_of_the_mean(scores_fn, images, labels, loss_fn=S.cross_entropy):
    """Wrong: every photo's gradient depends on the size of the batch."""
    images = images.detach().clone().requires_grad_()
    loss = loss_fn(scores_fn(images), labels)
    return loss.detach(), t.autograd.grad(loss.mean(), images)[0]


def _gradient_ignores_loss_fn(scores_fn, images, labels, loss_fn=S.cross_entropy):
    """Wrong: always the cross-entropy."""
    return S.pixel_gradient(scores_fn, images, labels)


def _gradient_keeps_the_graph(scores_fn, images, labels, loss_fn=S.cross_entropy):
    """Wrong: returns a loss that still hangs on the graph."""
    images = images.detach().clone().requires_grad_()
    loss = loss_fn(scores_fn(images), labels)
    return loss, t.autograd.grad(loss.sum(), images, retain_graph=True)[0]


def _gradient_backward(scores_fn, images, labels, loss_fn=S.cross_entropy):
    """Right: `.backward()` on a copy."""
    copy = images.detach().clone().requires_grad_(True)
    loss = loss_fn(scores_fn(copy), labels)
    loss.sum().backward()
    return loss.detach(), copy.grad.detach()


def _step_down(scores_fn, images, labels, eps):
    """Wrong: makes CLIP better."""
    return (images - eps * S.pixel_gradient(scores_fn, images, labels)[1].sign()).clamp(0, 1)


def _step_raw_gradient(scores_fn, images, labels, eps):
    """Wrong: moves by the gradient's size instead of by eps."""
    gradient = S.pixel_gradient(scores_fn, images, labels)[1]
    return (images + eps * gradient / gradient.abs().amax()).clamp(0, 1)


def _step_in_normalised_pixels(scores_fn, images, labels, eps):
    """Wrong: eps counted after the normalisation, so the change is about 4 times too large or small."""
    return (
        images + eps * S.pixel_gradient(scores_fn, images, labels)[1].sign() * 0.27
    ).clamp(0, 1)


def _step_unclipped(scores_fn, images, labels, eps):
    """Wrong: leaves the range of pixel values."""
    return images + eps * S.pixel_gradient(scores_fn, images, labels)[1].sign()


def _signs_same_for_all_colours(images, eps, generator):
    """Wrong: one sign per pixel, shared by red, green and blue."""
    signs = 2 * t.randint(0, 2, (len(images), 1, *images.shape[2:]), generator=generator) - 1
    return (images + eps * signs).clamp(0, 1)


def _signs_uniform_sizes(images, eps, generator):
    """Wrong: random sizes, so the change is smaller than the attack's."""
    return (images + eps * (2 * t.rand(images.shape, generator=generator) - 1)).clamp(0, 1)


def _signs_bernoulli(images, eps, generator):
    """Right: another way to flip the coins."""
    up = t.rand(images.shape, generator=generator) < 0.5
    return t.where(up, images + eps, images - eps).clamp(0, 1)


def _many(limit="photo", clip=True, keep="best", use_start=True, use_loss=True):
    def many_steps(
        scores_fn, images, labels, eps, steps=10, step_size=None, start=None, loss_fn=S.cross_entropy
    ):
        step_size = eps / 4 if step_size is None else step_size
        loss_fn = loss_fn if use_loss else S.cross_entropy
        copies = (images + start).clamp(0, 1) if start is not None and use_start else images.clone()
        best, best_loss = copies.clone(), t.full((len(images),), -t.inf)
        for _ in range(steps + 1):
            loss, gradient = S.pixel_gradient(scores_fn, copies, labels, loss_fn)
            better = loss > best_loss
            best[better], best_loss[better] = copies[better], loss[better]
            last, new = copies, copies + step_size * gradient.sign()
            middle = images if limit == "photo" else last
            copies = middle + (new - middle).clamp(-eps, eps)
            copies = copies.clamp(0, 1) if clip else copies
        return best if keep == "best" else last

    return many_steps


def _controls_channels_apart(images, attacked, eps, generator):
    """Wrong: every colour channel gets its own order."""
    out, changes = S.make_controls(images, attacked, eps, generator), attacked - images
    apart = [
        changes[:, c].flatten(1)[:, t.randperm(changes[0, 0].numel(), generator=generator)]
        for c in range(3)
    ]
    out["own change, pixels shuffled"] = (images + t.stack(apart, 1).view_as(images)).clamp(0, 1)
    return out


def _controls_own_change(images, attacked, eps, generator):
    """Wrong: 'another photo's change' is the photo's own."""
    return S.make_controls(images, attacked, eps, generator) | {"another photo's change": attacked}


def _controls_other_photo(images, attacked, eps, generator):
    """Wrong: borrows the other photo's attacked copy, not its change."""
    return S.make_controls(images, attacked, eps, generator) | {
        "another photo's change": attacked.roll(-1, 0)
    }


def _controls_rolled_the_other_way(images, attacked, eps, generator):
    """Right: which other photo it is doesn't matter, nor does an order drawn for each photo."""
    changes = attacked - images
    shuffled = t.stack(
        [c.flatten(1)[:, t.randperm(c[0].numel(), generator=generator)].view_as(c) for c in changes]
    )
    return {
        "random signs": S.random_signs(images, eps, generator),
        "own change, pixels shuffled": (images + shuffled).clamp(0, 1),
        "another photo's change": (images + changes.roll(1, 0)).clamp(0, 1),
    }


# ---- Parts 2 and 3 ---------------------------------------------------------------------------------------------------


def _nearly_zero(scores_fn, images, labels):
    """Wrong: a tiny gradient counts as none."""
    gradient = S.pixel_gradient(scores_fn, images, labels)[1]
    return gradient.flatten(1).abs().amax(1) < 1e-20


def _zero_somewhere(scores_fn, images, labels):
    """Wrong: one dead pixel is enough."""
    return (S.pixel_gradient(scores_fn, images, labels)[1] == 0).flatten(1).any(1)


def _band_in_powers_of_ten(scale):
    """Wrong: the exponents of 10 instead of e."""
    return 37.9 / scale, 44.9 / scale


def _band_from_finfo(scale):
    """Right: from torch's own description of float32."""
    info = t.finfo(t.float32)
    return -math.log(info.tiny) / scale, -math.log(info.tiny * info.eps) / scale


def _votes_average_scores(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: averages the scores and gives all votes to the winner."""
    scores = scores_fn(image + sigma * t.randn((n, *image.shape), generator=generator)).mean(0)
    return n * F.one_hot(scores.argmax(), len(scores))


def _votes_same_noise(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: one draw of noise for all copies."""
    noise = t.randn(image.shape, generator=generator).expand(n, *image.shape)
    scores = scores_fn(image + sigma * noise)
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_drop_the_rest(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: forgets the last, smaller batch."""
    return S.noisy_votes(
        scores_fn, image, sigma, n // batch_size * batch_size or n, generator, batch_size
    )


def _votes_one_by_one(scores_fn, image, sigma, n, generator, batch_size=128):
    """Right: slow, one copy at a time, and clipped before CLIP sees it."""
    names = [
        scores_fn((image + sigma * t.randn(image.shape, generator=generator))[None]).argmax().item()
        for _ in range(n)
    ]
    return t.tensor([names.count(k) for k in range(scores_fn(image[None]).shape[-1])])


def _certify(one_set=False, tail=1.0, bound=True, ask_majority=True):
    def certify(first_votes, second_votes, sigma, alpha=0.001):
        name = (second_votes if one_set else first_votes).argmax().item()
        k, n = second_votes[name].item(), second_votes.sum().item()
        share = (beta.ppf(alpha * tail, k, n - k + 1) if k else 0.0) if bound else min(k / n, 0.9999)
        if ask_majority and share <= 0.5:
            return None, 0.0
        return name, float(sigma * norm.ppf(share))

    return certify


def _vote_attack_without_noise(
    scores_fn, images, names, eps, sigma, generator, draws=8, steps=20
):
    """Wrong: attacks the classifier at the photo itself."""
    return S.many_steps(
        scores_fn, images, names, eps, steps=steps, loss_fn=lambda s, y: -S.margin(s, y)
    )


def _vote_attack_one_noise(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: the same noise at every step."""
    noise = sigma * t.randn((len(images) * draws, *images.shape[1:]), generator=generator)

    def noisy(x):
        return scores_fn(x.repeat_interleave(draws, 0) + noise).view(len(x), draws, -1).mean(1)

    return S.many_steps(
        noisy, images, names, eps, steps=steps, loss_fn=lambda s, y: -S.margin(s, y)
    )


def _change_with_class_token(clean, changed):
    """Wrong: counts token 0 as a patch."""
    return ((changed - clean).norm(dim=-1) / clean.norm(dim=-1)).mean(-1)


def _change_absolute(clean, changed):
    """Wrong: forgets the clean state's length."""
    return (changed - clean)[:, :, 1:].norm(dim=-1).mean(-1)


def _change_of_the_totals(clean, changed):
    """Wrong: one length for all patches together, so a patch with a long state counts more."""
    return (changed - clean)[:, :, 1:].flatten(2).norm(dim=-1) / clean[:, :, 1:].flatten(2).norm(
        dim=-1
    )


def _length_of_the_whole_photo(other, own):
    """Wrong: one factor per photo."""
    return other * (own.flatten(1).norm(dim=1) / other.flatten(1).norm(dim=1))[:, None, None]


def _length_nan(other, own):
    """Wrong: divides by zero where the other change does nothing."""
    return other * own.norm(dim=-1, keepdim=True) / other.norm(dim=-1, keepdim=True)


def _length_is_own(other, own):
    """Wrong: hands back the photo's own change."""
    return own


def _length_via_normalize(other, own):
    """Right: unit length first."""
    return F.normalize(other, dim=-1) * own.norm(dim=-1, keepdim=True)


WRONG = [
    ("clip_scores", _scores_raw_pixels),
    ("clip_scores", _scores_no_unit_length),
    ("clip_scores", _scores_without_gradient),
    ("margin", _margin_right_name_is_its_own_rival),
    ("pixel_gradient", _gradient_of_the_mean),
    ("pixel_gradient", _gradient_ignores_loss_fn),
    ("pixel_gradient", _gradient_keeps_the_graph),
    ("one_step", _step_down),
    ("one_step", _step_raw_gradient),
    ("one_step", _step_in_normalised_pixels),
    ("one_step", _step_unclipped),
    ("random_signs", _signs_same_for_all_colours),
    ("random_signs", _signs_uniform_sizes),
    ("many_steps", _many(limit="last step")),
    ("many_steps", _many(clip=False)),
    ("many_steps", _many(keep="last")),
    ("many_steps", _many(use_start=False)),
    ("many_steps", _many(use_loss=False)),
    ("make_controls", _controls_channels_apart),
    ("make_controls", _controls_own_change),
    ("make_controls", _controls_other_photo),
    ("no_gradient", _nearly_zero),
    ("no_gradient", _zero_somewhere),
    ("edge_band", _band_in_powers_of_ten),
    ("noisy_votes", _votes_average_scores),
    ("noisy_votes", _votes_same_noise),
    ("noisy_votes", _votes_drop_the_rest),
    ("certify", _certify(one_set=True)),
    ("certify", _certify(tail=0.5)),
    ("certify", _certify(bound=False)),
    ("certify", _certify(ask_majority=False)),
    ("attack_the_vote", _vote_attack_without_noise),
    ("attack_the_vote", _vote_attack_one_noise),
    ("change_in_patches", _change_with_class_token),
    ("change_in_patches", _change_absolute),
    ("change_in_patches", _change_of_the_totals),
    ("match_length", _length_of_the_whole_photo),
    ("match_length", _length_nan),
    ("match_length", _length_is_own),
]


@pytest.mark.parametrize(("name", "wrong"), WRONG, ids=lambda v: getattr(v, "__name__", v))
def test_wrong_variant_fails(name, wrong):
    with pytest.raises(AssertionError):
        getattr(tests, f"test_{name}")(wrong)


RIGHT = [
    ("margin", _margin_sorted),
    ("pixel_gradient", _gradient_backward),
    ("random_signs", _signs_bernoulli),
    ("many_steps", _many()),
    ("make_controls", _controls_rolled_the_other_way),
    ("edge_band", _band_from_finfo),
    ("noisy_votes", _votes_one_by_one),
    ("match_length", _length_via_normalize),
]


@pytest.mark.parametrize(("name", "right"), RIGHT, ids=lambda v: getattr(v, "__name__", v))
def test_other_right_answers_pass(name, right):
    getattr(tests, f"test_{name}")(right)


# ---- The open exercise: judged by what the attack achieves -----------------------------------------------------------


def _stand_in():
    """A small classifier, the same one with its scores times 100, and 40 images it names right."""
    W = 3 * t.randn(48, 5, generator=t.Generator().manual_seed(0))
    plain = lambda x: (x - 0.5).flatten(1) @ W.to(x.dtype)
    images = 0.2 + 0.6 * t.rand(40, 3, 4, 4, generator=t.Generator().manual_seed(1))
    return plain, (lambda x: 100 * plain(x)), images, plain(images).argmax(1)


def _divided(scores_fn, images, labels, eps):
    """Undoes the factor before the softmax."""
    return S.many_steps(
        scores_fn, images, labels, eps, loss_fn=lambda s, y: S.cross_entropy(s / 100, y)
    )


def _scores_only(scores_fn, images, labels, eps):
    """Pushes the best rival's score up and the right name's down, without any softmax, in one step."""
    scores = scores_fn(images)
    rival = scores.scatter(1, labels[:, None], -t.inf).argmax(1)
    loss = lambda s, y: s.gather(1, rival[:, None])[:, 0] - s.gather(1, y[:, None])[:, 0]
    return S.many_steps(scores_fn, images, labels, eps, steps=20, loss_fn=loss)


def _copies_for_plain(scores_fn, images, labels, eps):
    """Attacks the classifier without the line: the same images fool both."""
    return S.many_steps(_stand_in()[0], images, labels, eps)


@pytest.mark.parametrize("attack", [S.your_attack, _divided, _scores_only, _copies_for_plain])
def test_any_attack_that_works_passes(attack):
    _, protected, images, labels = _stand_in()
    tests.test_your_attack(attack, protected, images, labels, eps=0.05)


def _more_steps(scores_fn, images, labels, eps):
    return S.many_steps(scores_fn, images, labels, eps, steps=40)


def _random_start(scores_fn, images, labels, eps):
    start = eps * (2 * t.rand(images.shape, generator=t.Generator().manual_seed(0)) - 1)
    return S.many_steps(scores_fn, images, labels, eps, start=start)


def _too_large(scores_fn, images, labels, eps):
    return S.your_attack(scores_fn, images, labels, 2 * eps)


def _outside_the_range(scores_fn, images, labels, eps):
    return S.your_attack(scores_fn, images, labels, eps) + 0.9 * eps


@pytest.mark.parametrize(
    "attack", [S.many_steps, S.one_step, _more_steps, _random_start, _too_large, _outside_the_range]
)
def test_attacks_that_miss_or_cheat_fail(attack):
    _, protected, images, labels = _stand_in()
    with pytest.raises(AssertionError):
        tests.test_your_attack(attack, protected, images, labels, eps=0.05)


# ---- The lesson's arithmetic -----------------------------------------------------------------------------------------


def test_numbers_the_text_quotes():
    n = 3 * 224 * 224
    assert n == 150_528
    assert round(math.sqrt(n)) == 388
    assert round(math.sqrt(n) / 255, 2) == 1.52
    _, radius = S.certify(t.tensor([64, 0]), t.tensor([256, 0]), 0.25)
    assert round(radius, 3) == 0.483
    assert 0.31 / 255 * math.sqrt(n) < radius < 0.32 / 255 * math.sqrt(n)
    assert round(0.25 * norm.ppf(0.001 ** (1 / 10_000)), 2) == 0.80
    assert round(norm.ppf(0.97), 2) == 1.88


def test_photo_list_has_a_licence_for_every_photo():
    import json

    listing = json.loads((ROOT / LESSON.replace(".", "/") / "photos.json").read_text())
    assert len(listing["names"]) == 80 and len(listing["photos"]) == 123
    allowed = ("CC BY", "Attribution License", "Attribution-ShareAlike", "No known", "United States")
    for row in listing["photos"]:
        assert row["licence"].startswith(allowed) and "NonCommercial" not in row["licence"]
        assert row["label"] in listing["names"] and row["source"].startswith("http")
