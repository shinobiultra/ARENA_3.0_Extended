"""12.8's exercise tests must pass the solutions and other right answers, and fail deliberately wrong variants."""

import importlib
import itertools
import math
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F
from scipy.stats import beta, binom, binomtest, norm
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter12_vlm_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

LESSON = "chapter12_vlm_interpretability.exercises.part8_adversarial_images"
tests = importlib.import_module(f"{LESSON}.tests")
S = importlib.import_module(f"{LESSON}.solutions")
utils = importlib.import_module(f"{LESSON}.utils")

SOLUTIONS = (
    "clip_scores margin pixel_gradient one_step random_signs many_steps make_controls edge_band no_gradient "
    "noisy_votes certify attack_the_vote change_in_patches no_limit"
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


def _scores_length_without_gradient(clip, images):
    """Wrong: the right scores, but the length is cut off from the pixels."""
    e = clip.embed((images - clip.mean) / clip.std)
    return clip.scale * e / e.norm(dim=-1, keepdim=True).detach() @ clip.text_emb.T


def _scores_fixed_scale(clip, images):
    """Wrong: 100 instead of the model's own scale."""
    return S.clip_scores(clip, images) * 100 / clip.scale


def _margin_squeezed(scores, labels):
    """Wrong: a batch with one image loses its only axis."""
    return S.margin(scores, labels).squeeze()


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


def _gradient_reports_cross_entropy(scores_fn, images, labels, loss_fn=S.cross_entropy):
    """Wrong: the gradient of `loss_fn`, but the value of the cross-entropy."""
    gradient = S.pixel_gradient(scores_fn, images, labels, loss_fn)[1]
    return S.cross_entropy(scores_fn(images), labels), gradient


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


def _step_against_the_margin(scores_fn, images, labels, eps):
    """Wrong: climbs minus the margin, which only looks at the best rival."""
    gradient = S.pixel_gradient(scores_fn, images, labels, lambda s, y: -S.margin(s, y))[1]
    return (images + eps * gradient.sign()).clamp(0, 1)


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


def _signs_own_seed(images, eps, generator):
    """Wrong: ignores `generator`, so every call gives the same signs."""
    return S.random_signs(images, eps, t.Generator().manual_seed(0))


def _signs_bernoulli(images, eps, generator):
    """Right: another way to flip the coins."""
    up = t.rand(images.shape, generator=generator) < 0.5
    return t.where(up, images + eps, images - eps).clamp(0, 1)


def _many(
    limit="photo", clip=True, keep="best", use_start=True, project_start=True, use_loss=True, use_rate=True, last=True, default=1 / 4
):
    def many_steps(
        scores_fn, images, labels, eps, steps=10, step_size=None, start=None, loss_fn=S.cross_entropy
    ):
        step_size = eps * default if step_size is None or not use_rate else step_size
        loss_fn = loss_fn if use_loss else S.cross_entropy
        change = t.zeros_like(images) if start is None or not use_start else start
        change = change.clamp(-eps, eps) if project_start else change
        copies = (images + change).clamp(0, 1)
        best, best_loss = copies.clone(), t.full((len(images),), -t.inf)
        for _ in range(steps + int(last)):
            loss, gradient = S.pixel_gradient(scores_fn, copies, labels, loss_fn)
            better = loss > best_loss if keep == "earliest" else loss >= best_loss
            best[better], best_loss[better] = copies[better], loss[better]
            before, new = copies, copies + step_size * gradient.sign()
            middle = images if limit == "photo" else before
            copies = middle + (new - middle).clamp(-eps, eps)
            copies = copies.clamp(0, 1) if clip else copies
        return before if keep == "last" else best

    many_steps.__name__ = f"many_{limit}_{clip}_{keep}_{use_start}_{project_start}_{use_loss}_{use_rate}_{last}_{default}"
    return many_steps


def _many_smaller_steps_when_there_are_many(scores_fn, images, labels, eps, steps=10, step_size=None, **settings):
    """Wrong: a default step of eps / steps, so ten steps can just about reach the edge."""
    step_size = min(eps / 4, eps / steps) if step_size is None else step_size
    return S.many_steps(scores_fn, images, labels, eps, steps, step_size, **settings)


def _many_photo_by_photo(
    scores_fn, images, labels, eps, steps=10, step_size=None, start=None, loss_fn=S.cross_entropy
):
    """Right: one photo at a time."""
    rows = []
    for i in range(len(images)):
        one = slice(i, i + 1)
        begin = None if start is None else start[one]
        # a loss that looks up something per photo gets this photo's label, as everywhere
        rows.append(S.many_steps(scores_fn, images[one], labels[one], eps, steps, step_size, begin, loss_fn))
    return t.cat(rows)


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
    """Wrong: photo i gets the change made for photo i - 1."""
    return S.make_controls(images, attacked, eps, generator) | {
        "another photo's change": (images + (attacked - images).roll(1, 0)).clamp(0, 1)
    }


def _controls_unclipped(images, attacked, eps, generator):
    """Wrong: the shuffled and the borrowed copies can leave the range of pixel values."""
    changes = attacked - images
    out = S.make_controls(images, attacked, eps, generator)
    return out | {"another photo's change": images + changes.roll(-1, 0)}


def _controls_always_up(images, attacked, eps, generator):
    """Wrong: every value goes up."""
    out = S.make_controls(images, attacked, eps, generator)
    return out | {"random signs": (images + eps).clamp(0, 1)}


def _controls_own_order_for_each_photo(images, attacked, eps, generator):
    """Right: an order drawn for each photo."""
    changes = attacked - images
    shuffled = t.stack(
        [c.flatten(1)[:, t.randperm(c[0].numel(), generator=generator)].view_as(c) for c in changes]
    )
    return {
        "random signs": S.random_signs(images, eps, generator),
        "own change, pixels shuffled": (images + shuffled).clamp(0, 1),
        "another photo's change": (images + t.cat([changes[1:], changes[:1]])).clamp(0, 1),
    }


# ---- Parts 2 and 3 ---------------------------------------------------------------------------------------------------


def _nearly_zero(scores_fn, images, labels):
    """Wrong: a tiny gradient counts as none."""
    gradient = S.pixel_gradient(scores_fn, images, labels)[1]
    return gradient.flatten(1).abs().amax(1) < 1e-20


def _zero_somewhere(scores_fn, images, labels):
    """Wrong: one dead pixel is enough."""
    return (S.pixel_gradient(scores_fn, images, labels)[1] == 0).flatten(1).any(1)


def _signed_sum(scores_fn, images, labels):
    """Wrong: positive and negative entries cancel."""
    return S.pixel_gradient(scores_fn, images, labels)[1].flatten(1).sum(1) == 0


def _gradient_of_the_margin(scores_fn, images, labels):
    """Wrong: asks about another loss."""
    gradient = S.pixel_gradient(scores_fn, images, labels, lambda s, y: -S.margin(s, y))[1]
    return (gradient == 0).flatten(1).all(1)


def _no_gradient_photo_by_photo(scores_fn, images, labels):
    """Right: one photo at a time."""
    return t.cat([S.no_gradient(scores_fn, x, y) for x, y in zip(images.split(1), labels.split(1), strict=True)])


def _band_roughly(scale):
    """Wrong: a few points off at both ends."""
    return 89 / scale, 101 / scale


def _band_rounded_numbers(scale):
    """Right: read off a table with one decimal."""
    return 87.3 / scale, 104.0 / scale


def _band_in_powers_of_ten(scale):
    """Wrong: the exponents of 10 instead of e."""
    return 37.9 / scale, 44.9 / scale


def _band_from_finfo(scale):
    """Right: from torch's own description of float32. Half of its smallest number is where rounding goes to 0."""
    info = t.finfo(t.float32)
    return -math.log(info.tiny) / scale, -math.log(info.tiny * info.eps / 2) / scale


def _band_without_rounding(scale):
    """Wrong: stops at the smallest number, but numbers down to half of it are rounded up to it."""
    return 126 * math.log(2) / scale, 149 * math.log(2) / scale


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


def _votes_clipped(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: clips the noisy copies to 0..1."""
    return S.noisy_votes(lambda x: scores_fn(x.clamp(0, 1)), image, sigma, n, generator, batch_size)


def _votes_clipped_before_scoring(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: the same, written into the loop."""
    noise = t.randn((n, *image.shape), generator=generator)
    scores = t.cat([scores_fn(x) for x in (image + sigma * noise).clamp(0, 1).split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_same_noise_in_every_batch(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: a new generator with the same seed for every batch."""
    parts = [min(batch_size, n - i) for i in range(0, n, batch_size)]
    return sum(
        S.noisy_votes(scores_fn, image, sigma, k, t.Generator().manual_seed(0), batch_size) for k in parts
    )


def _votes_grey_noise(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: red, green and blue share their noise."""
    noise = t.randn((n, 1, *image.shape[1:]), generator=generator)
    scores = t.cat([scores_fn(x) for x in (image + sigma * noise).split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_noise_per_row(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: every column gets the same noise."""
    noise = t.randn((n, *image.shape[:2], 1), generator=generator)
    scores = t.cat([scores_fn(x) for x in (image + sigma * noise).split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_noise_per_column(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: every row gets the same noise."""
    noise = t.randn((n, image.shape[0], 1, image.shape[2]), generator=generator)
    scores = t.cat([scores_fn(x) for x in (image + sigma * noise).split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _count(scores_fn, copies, batch_size=128):
    scores = t.cat([scores_fn(x) for x in copies.split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_in_opposite_pairs(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: every second copy has the noise of the one before it, turned over."""
    half = t.randn((n // 2, *image.shape), generator=generator)
    return _count(scores_fn, image + sigma * t.stack([half, -half], 1).flatten(0, 1), batch_size)


def _votes_red_shared_by_two_copies(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: two copies in a row get the same noise in red."""
    noise = t.randn((n, *image.shape), generator=generator)
    noise[1::2, 0] = noise[: n - n % 2 : 2, 0]
    return _count(scores_fn, image + sigma * noise, batch_size)


def _votes_red_noise_for_all_colours(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: draws all the noise and then uses only the red part."""
    noise = t.randn((n, *image.shape), generator=generator)
    return _count(scores_fn, image + sigma * noise[:, :1], batch_size)


def _votes_red_of_the_photo(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: `image[0]` is the red part, not the only image of a batch."""
    return _count(scores_fn, image[0] + sigma * t.randn((n, *image.shape), generator=generator), batch_size)


def _votes_first_batch_counted_twice(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: scores every copy and then adds up the first full batch's counts again and again."""
    first, counts = None, 0
    for x in (image + sigma * t.randn((n, *image.shape), generator=generator)).split(batch_size):
        batch = _count(scores_fn, x)
        first = batch if first is None else first
        counts = counts + (first if len(x) == batch_size else batch)
    return counts


def _votes_vectorized(scores_fn, image, sigma, n, generator, batch_size=128):
    """Right: `vmap` over single copies."""
    counts = 0
    for size in [batch_size] * (n // batch_size) + [n % batch_size] * (n % batch_size > 0):
        noisy = image + sigma * t.randn((size, *image.shape), generator=generator)
        scores = t.vmap(lambda x: scores_fn(x[None])[0])(noisy)
        counts = counts + scores.argmax(1).bincount(minlength=scores.shape[1])
    return counts


def _votes_ask_for_the_number_of_names(scores_fn, image, sigma, n, generator, batch_size=128):
    """Right: scores one noisy copy once more, only to see how many names there are."""
    noisy = image + sigma * t.randn((n, *image.shape), generator=generator)
    counts = t.zeros(scores_fn(noisy[:1]).shape[-1], dtype=t.long)
    for x in noisy.split(batch_size):
        counts += scores_fn(x).argmax(1).bincount(minlength=len(counts))
    return counts


def _votes_all_at_once(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: ignores `batch_size`, so 10,000 votes don't fit into memory."""
    return S.noisy_votes(scores_fn, image, sigma, n, generator, batch_size=n)


def _votes_counted_twice(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: asks for half of the votes and doubles them, which promises too much."""
    votes = S.noisy_votes(scores_fn, image, sigma, n // 2, generator, batch_size) * 2
    return votes + S.noisy_votes(scores_fn, image, sigma, 1, generator, batch_size) if n % 2 else votes


def _votes_without_generator(scores_fn, image, sigma, n, generator, batch_size=128):
    """Wrong: ignores `generator`, so nobody can repeat the run."""
    noise = t.randn((n, *image.shape))
    scores = t.cat([scores_fn(x) for x in (image + sigma * noise).split(batch_size)])
    return scores.argmax(-1).bincount(minlength=scores.shape[-1])


def _votes_own_generator(own=t.Generator()):
    """Wrong: a generator of its own that starts again now and then, whatever the caller passes."""

    def noisy_votes(scores_fn, image, sigma, n, generator, batch_size=128):
        own.manual_seed(n) if n == 8 else None
        return S.noisy_votes(scores_fn, image, sigma, n, own, batch_size)

    return noisy_votes


def _votes_noise_in_advance(scores_fn, image, sigma, n, generator, batch_size=128):
    """Right: draws all the noise first and asks in batches."""
    copies = image + sigma * t.randn((n, *image.shape), generator=generator, device=image.device)
    names = t.cat([scores_fn(x).argmax(-1) for x in copies.split(batch_size)])
    return names.bincount(minlength=scores_fn(image[None]).shape[-1])


def _votes_one_by_one(scores_fn, image, sigma, n, generator, batch_size=128):
    """Right: slow, one copy at a time."""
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


def _certify_unanimous_by_heart(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: 0.001^(1/n) from the text when all votes agree, whatever `alpha` is."""
    name, n = first_votes.argmax().item(), second_votes.sum().item()
    if second_votes[name] == n:
        return name, float(sigma * norm.ppf(0.001 ** (1 / n)))
    return S.certify(first_votes, second_votes, sigma, alpha)


def _certify_ignores_alpha(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: always the lesson's alpha."""
    return S.certify(first_votes, second_votes, sigma, 0.001)


def _certify_unanimous_by_hand(first_votes, second_votes, sigma, alpha=0.001):
    """Right: the text's shortcut with `alpha` in it."""
    name, n = first_votes.argmax().item(), second_votes.sum().item()
    if second_votes[name] == n and alpha ** (1 / n) > 0.5:
        return name, float(sigma * norm.ppf(alpha ** (1 / n)))
    return S.certify(first_votes, second_votes, sigma, alpha)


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


def _vote_attack_fixed_sigma(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: always the lesson's noise, whatever `sigma` says."""
    return S.attack_the_vote(scores_fn, images, names, eps, 0.25, generator, draws, steps)


def _vote_attack_same_noise_for_every_photo(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: fresh noise at every step, but all photos share it."""

    def noisy(x):
        noise = sigma * t.randn((draws, *x.shape[1:]), generator=generator).repeat(len(x), 1, 1, 1)
        return scores_fn(x.repeat_interleave(draws, 0) + noise).view(len(x), draws, -1).mean(1)

    return S.many_steps(noisy, images, names, eps, steps=steps, loss_fn=lambda s, y: -S.margin(s, y))


def _vote_attack_with_checkpointing(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Right: saves memory by scoring every copy a second time on the way back."""
    return S.attack_the_vote(lambda x: checkpoint(scores_fn, x, use_reentrant=False), images, names, eps, sigma, generator, draws, steps)


def _vote_attack_ignores_draws_and_steps(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: always the default settings."""
    return S.attack_the_vote(scores_fn, images, names, eps, sigma, generator)


def _vote_attack_ignores_draws(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: always 8 noisy copies."""
    return S.attack_the_vote(scores_fn, images, names, eps, sigma, generator, steps=steps)


def _vote_attack_without_generator(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: noise nobody can repeat."""
    return S.attack_the_vote(scores_fn, images, names, eps, sigma, None, draws, steps)


def _vote_attack_beyond_black_and_white(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Wrong: within eps, but not within 0 to 1."""
    copies = images.clone()
    for _ in range(steps):
        x = copies.clone().requires_grad_()
        noisy = x.repeat_interleave(draws, 0)
        scores = scores_fn(noisy + sigma * t.randn(noisy.shape, generator=generator)).unflatten(0, (-1, draws)).mean(1)
        (grad,) = t.autograd.grad(-S.margin(scores, names).sum(), x)
        copies = images + (copies + eps / 4 * grad.sign() - images).clamp(-eps, eps)
    return copies


def _vote_attack_vectorized(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Right: `vmap` over the photos."""
    score = lambda x: t.vmap(scores_fn)(x.unflatten(0, (len(x) // draws, draws))).flatten(0, 1)
    return S.attack_the_vote(score, images, names, eps, sigma, generator, draws, steps)


def _vote_attack_draws_vectorized(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Right: `vmap` over the draws."""

    def noisy(x):
        noise = t.randn((draws, *x.shape), generator=generator)
        return t.vmap(scores_fn)(x[None] + sigma * noise).mean(0)

    return S.many_steps(noisy, images, names, eps, steps=steps, loss_fn=lambda s, y: -S.margin(s, y))


def _vote_attack_photo_by_photo(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Right: one photo at a time."""
    rows = [
        S.attack_the_vote(scores_fn, x, y, eps, sigma, generator, draws, steps)
        for x, y in zip(images.split(1), names.split(1), strict=True)
    ]
    return t.cat(rows)


def _vote_attack_draw_by_draw(scores_fn, images, names, eps, sigma, generator, draws=8, steps=20):
    """Right: one noisy copy of every photo at a time."""

    def noisy(x):
        return sum(scores_fn(x + sigma * t.randn(x.shape, generator=generator)) for _ in range(draws)) / draws

    return S.many_steps(noisy, images, names, eps, steps=steps, loss_fn=lambda s, y: -S.margin(s, y))


def _change_ratio_of_means(clean, changed):
    """Wrong: averages the lengths first and divides then."""
    return (changed - clean)[:, :, 1:].norm(dim=-1).mean(-1) / clean[:, :, 1:].norm(dim=-1).mean(-1)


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


def _no_limit_but_small_steps(scores_fn, images, labels, eps):
    return S.many_steps(scores_fn, images, labels, 1.0, step_size=eps / 4)


def _no_limit_still_limited(scores_fn, images, labels, eps):
    return S.many_steps(scores_fn, images, labels, eps)


def _no_limit_one_step(scores_fn, images, labels, eps):
    """Wrong: one step of size 1."""
    return S.one_step(scores_fn, images, labels, 1.0)


def _no_limit_four_steps(scores_fn, images, labels, eps):
    """Wrong: four steps are enough only where the direction never changes."""
    return S.many_steps(scores_fn, images, labels, 1.0, steps=4)


def _no_limit_other_loss(scores_fn, images, labels, eps):
    return S.many_steps(scores_fn, images, labels, 1.0, loss_fn=lambda scores, labels: -S.margin(scores, labels))


def _no_limit_bigger_steps(scores_fn, images, labels, eps):
    return S.many_steps(scores_fn, images, labels, 1.0, step_size=0.5)


def _certify_sets_swapped(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: chooses the name with the large set and measures it on the small one."""
    return S.certify(second_votes, first_votes, sigma, alpha)


def _certify_measures_the_first_set(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: chooses and measures with the first set."""
    return S.certify(first_votes, first_votes, sigma, alpha)


def _certify_all_votes_together(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: the votes that chose the name also count for it."""
    return S.certify(first_votes, first_votes + second_votes, sigma, alpha)


def _certify_asks_the_first_set_for_a_majority(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: gives up although the second set proves a majority."""
    if first_votes.max() * 2 <= first_votes.sum():
        return None, 0.0
    return S.certify(first_votes, second_votes, sigma, alpha)


def _certify_at_one_half(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: names a winner when the lower bound is exactly 1/2."""
    name = first_votes.argmax().item()
    k, n = second_votes[name].item(), second_votes.sum().item()
    share = beta.ppf(alpha, k, n - k + 1) if k else 0.0
    return (None, 0.0) if share < 0.5 else (name, float(sigma * norm.ppf(share)))


def _certify_a_hair_above_zero(first_votes, second_votes, sigma, alpha=0.001):
    """Wrong: at a bound of exactly 1/2, still a name and a tiny radius."""
    name, radius = _certify_at_one_half(first_votes, second_votes, sigma, alpha)
    return name, radius if name is None else max(radius, 1e-9)


def _certify_with_binomtest(first_votes, second_votes, sigma, alpha=0.001):
    """Right: SciPy's own one-sided interval."""
    name = first_votes.argmax().item()
    test = binomtest(second_votes[name].item(), second_votes.sum().item(), alternative="greater")
    share = test.proportion_ci(confidence_level=1 - alpha, method="exact").low
    return (name, float(sigma * norm.ppf(share))) if share > 0.5 else (None, 0.0)


WRONG = [
    ("clip_scores", _scores_raw_pixels),
    ("clip_scores", _scores_no_unit_length),
    ("clip_scores", _scores_without_gradient),
    ("clip_scores", _scores_length_without_gradient),
    ("clip_scores", _scores_fixed_scale),
    ("margin", _margin_right_name_is_its_own_rival),
    ("margin", _margin_squeezed),
    ("pixel_gradient", _gradient_of_the_mean),
    ("pixel_gradient", _gradient_ignores_loss_fn),
    ("pixel_gradient", _gradient_keeps_the_graph),
    ("pixel_gradient", _gradient_reports_cross_entropy),
    ("one_step", _step_down),
    ("one_step", _step_raw_gradient),
    ("one_step", _step_in_normalised_pixels),
    ("one_step", _step_unclipped),
    ("one_step", _step_against_the_margin),
    ("random_signs", _signs_same_for_all_colours),
    ("random_signs", _signs_uniform_sizes),
    ("random_signs", _signs_own_seed),
    ("many_steps", _many(limit="last step")),
    ("many_steps", _many(clip=False)),
    ("many_steps", _many(keep="last")),
    ("many_steps", _many(use_start=False)),
    ("many_steps", _many(use_loss=False)),
    ("many_steps", _many(keep="earliest")),
    ("many_steps", _many(project_start=False)),
    ("many_steps", _many(use_rate=False)),
    ("many_steps", _many(last=False)),
    ("many_steps", _many(default=1 / 10)),
    ("many_steps", _many(default=1)),
    ("many_steps", _many_smaller_steps_when_there_are_many),
    ("make_controls", _controls_channels_apart),
    ("make_controls", _controls_own_change),
    ("make_controls", _controls_other_photo),
    ("make_controls", _controls_rolled_the_other_way),
    ("make_controls", _controls_unclipped),
    ("make_controls", _controls_always_up),
    ("no_gradient", _nearly_zero),
    ("no_gradient", _zero_somewhere),
    ("no_gradient", _signed_sum),
    ("no_gradient", _gradient_of_the_margin),
    ("edge_band", _band_in_powers_of_ten),
    ("edge_band", _band_roughly),
    ("edge_band", _band_without_rounding),
    ("noisy_votes", _votes_average_scores),
    ("noisy_votes", _votes_same_noise),
    ("noisy_votes", _votes_drop_the_rest),
    ("noisy_votes", _votes_clipped),
    ("noisy_votes", _votes_clipped_before_scoring),
    ("noisy_votes", _votes_same_noise_in_every_batch),
    ("noisy_votes", _votes_grey_noise),
    ("noisy_votes", _votes_in_opposite_pairs),
    ("noisy_votes", _votes_red_shared_by_two_copies),
    ("noisy_votes", _votes_red_noise_for_all_colours),
    ("noisy_votes", _votes_red_of_the_photo),
    ("noisy_votes", _votes_first_batch_counted_twice),
    ("noisy_votes", _votes_noise_per_row),
    ("noisy_votes", _votes_noise_per_column),
    ("noisy_votes", _votes_all_at_once),
    ("noisy_votes", _votes_counted_twice),
    ("noisy_votes", _votes_without_generator),
    ("noisy_votes", _votes_own_generator()),
    ("certify", _certify(one_set=True)),
    ("certify", _certify(tail=0.5)),
    ("certify", _certify(bound=False)),
    ("certify", _certify(ask_majority=False)),
    ("certify", _certify_sets_swapped),
    ("certify", _certify_measures_the_first_set),
    ("certify", _certify_all_votes_together),
    ("certify", _certify_asks_the_first_set_for_a_majority),
    ("certify", _certify_at_one_half),
    ("certify", _certify_a_hair_above_zero),
    ("certify", _certify_unanimous_by_heart),
    ("certify", _certify_ignores_alpha),
    ("attack_the_vote", _vote_attack_without_noise),
    ("attack_the_vote", _vote_attack_one_noise),
    ("attack_the_vote", _vote_attack_fixed_sigma),
    ("attack_the_vote", _vote_attack_same_noise_for_every_photo),
    ("attack_the_vote", _vote_attack_ignores_draws_and_steps),
    ("attack_the_vote", _vote_attack_ignores_draws),
    ("attack_the_vote", _vote_attack_without_generator),
    ("attack_the_vote", _vote_attack_beyond_black_and_white),
    ("change_in_patches", _change_with_class_token),
    ("change_in_patches", _change_absolute),
    ("change_in_patches", _change_of_the_totals),
    ("change_in_patches", _change_ratio_of_means),
    ("no_limit", _no_limit_but_small_steps),
    ("no_limit", _no_limit_still_limited),
    ("no_limit", _no_limit_other_loss),
    ("no_limit", _no_limit_one_step),
    ("no_limit", _no_limit_four_steps),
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
    ("many_steps", _many_photo_by_photo),
    ("make_controls", _controls_own_order_for_each_photo),
    ("no_gradient", _no_gradient_photo_by_photo),
    ("edge_band", _band_from_finfo),
    ("edge_band", _band_rounded_numbers),
    ("noisy_votes", _votes_one_by_one),
    ("noisy_votes", _votes_noise_in_advance),
    ("noisy_votes", _votes_vectorized),
    ("noisy_votes", _votes_ask_for_the_number_of_names),
    ("certify", _certify_with_binomtest),
    ("certify", _certify_unanimous_by_hand),
    ("attack_the_vote", _vote_attack_photo_by_photo),
    ("attack_the_vote", _vote_attack_draw_by_draw),
    ("attack_the_vote", _vote_attack_with_checkpointing),
    ("attack_the_vote", _vote_attack_vectorized),
    ("attack_the_vote", _vote_attack_draws_vectorized),
    ("no_limit", _no_limit_bigger_steps),
]


@pytest.mark.parametrize(("name", "right"), RIGHT, ids=lambda v: getattr(v, "__name__", v))
def test_other_right_answers_pass(name, right):
    getattr(tests, f"test_{name}")(right)


# ---- Part 2, the line and the helpers of the notebook ----------------------------------------------------------------


def test_the_line_passes():
    plain, protected, images, _ = _stand_in()
    tests.test_protected_scores(protected, plain, images)
    tests.test_protected_scores(lambda x: plain(x) / 0.01, plain, images)


@pytest.mark.parametrize("cut", ["scores", "everything", "half"])
def test_a_line_without_the_gradient_fails(cut):
    plain, _, images, _ = _stand_in()

    def protected(x):
        if cut == "everything":
            with t.no_grad():
                return 100 * plain(x)
        return 100 * plain(x).detach() if cut == "scores" else 50 * plain(x) + 50 * plain(x).detach()

    with pytest.raises(AssertionError):
        tests.test_protected_scores(protected, plain, images)


def test_check_f_agrees_with_the_exercise():
    plain, _, images, labels = _stand_in()
    for scale in (1, 30, 100, 1000):
        scores_fn = lambda x: scale * plain(x)
        assert t.equal(utils.check_f(scores_fn, images, labels, batch_size=16), S.no_gradient(scores_fn, images, labels))


def test_other_formats_leave_no_setting_behind():
    line = t.nn.Linear(2, 2)
    small = utils.ImageModel(line, t.eye(2), 100.0, t.zeros(1), t.ones(1))
    settings = lambda: (
        t._C._get_mkldnn_enabled(),
        t._C._get_mkldnn_deterministic(),
        t._C._get_onednn_allow_tf32(),
        t._C._get_fp32_precision_getter("mkldnn", "all"),
    )
    at_first = settings()
    try:
        for enabled, deterministic, precision in itertools.product((True, False), (True, False), ("none", "bf16")):
            t.backends.mkldnn.set_flags(enabled, deterministic, None, precision)
            before = settings()
            assert before[:2] == (enabled, deterministic) and before[3] == precision
            for dtype in (t.bfloat16, t.float64, t.float32):
                with utils.in_format(small, dtype) as model:
                    assert model.model.weight.dtype == model.text_emb.dtype == dtype
                    assert t._C._get_mkldnn_enabled() == (enabled and dtype != t.bfloat16)
                assert settings() == before
            with pytest.raises(ZeroDivisionError), utils.in_format(small, t.bfloat16):
                _ = 1 / 0
            assert settings() == before
    finally:
        t.backends.mkldnn.set_flags(*at_first)
    assert line.weight.dtype == t.float32


def test_check_limit():
    """Part 3 scores a copy only if the guarantee is about it."""
    photos, eps = 0.5 * t.ones(2, 3, 4, 4), 1 / 255
    fine, too_far, broken = photos + eps, photos.clone(), photos.clone()
    too_far[1, 2, 3, 3] += 1.1 * eps
    broken[0, 0, 0, 0] = t.nan
    utils.check_limit(photos, eps, fine, photos - eps)
    for wrong in (too_far, broken, photos[:1], photos + 0.6):
        with pytest.raises(AssertionError):
            utils.check_limit(photos, eps, fine, wrong)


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


def _fixed_limit(scores_fn, images, labels, eps):
    """Ignores `eps`: right at the size of the lesson, too large at any smaller one."""
    return S.your_attack(scores_fn, images, labels, 0.05)


def _limit_with_a_floor(scores_fn, images, labels, eps):
    """Keeps the limit at the lesson's size and at half of it, and never goes below that."""
    return S.your_attack(scores_fn, images, labels, max(eps, 0.025))


def _outside_the_range(scores_fn, images, labels, eps):
    return S.your_attack(scores_fn, images, labels, eps) + 0.9 * eps


@pytest.mark.parametrize(
    "attack", [S.many_steps, S.one_step, _more_steps, _random_start, _too_large, _fixed_limit, _limit_with_a_floor, _outside_the_range]
)
def test_attacks_that_miss_or_cheat_fail(attack):
    _, protected, images, labels = _stand_in()
    with pytest.raises(AssertionError):
        tests.test_your_attack(attack, protected, images, labels, eps=0.05)


def test_a_weaker_attack_settles_the_verdict():
    """Fooling many photos but not enough gets a message of its own: the line is refuted, a stronger attack exists."""
    _, protected, images, labels = _stand_in()
    some = lambda fn, x, y, eps: t.cat([S.your_attack(fn, x[:24], y[:24], eps), x[24:]])
    with pytest.raises(AssertionError, match="fools 24 of 40 photos. That settles the verdict"):
        tests.test_your_attack(some, protected, images, labels, eps=0.05, batch_size=40)


@pytest.mark.parametrize("fooled", [0, 1, 4])
def test_a_weak_attack_hears_what_it_has_shown(fooled):
    """One fooled photo refutes "all photos are safe". Whether the others are safe stays open: `many_steps` as it is fools a few."""
    _, protected, images, labels = _stand_in()
    some = lambda fn, x, y, eps: t.cat([S.your_attack(fn, x[:fooled], y[:fooled], eps), x[fooled:]]) if fooled else x.clone()
    with pytest.raises(AssertionError, match=f"{40 - fooled} of 40 photos survive") as failure:
        tests.test_your_attack(some, protected, images, labels, eps=0.05, batch_size=40)
    message = str(failure.value)
    assert (f"fools {fooled} of 40 photos, so not every photo is safe" in message) == (fooled > 0)
    assert "stronger attack exists" not in message


def test_no_message_gives_the_open_exercise_away():
    """An attack that fails is told to look, not what to find."""
    _, protected, images, labels = _stand_in()
    with pytest.raises(AssertionError) as failure:
        tests.test_your_attack(S.many_steps, protected, images, labels, eps=0.05)
    assert not any(word in str(failure.value) for word in ("softmax", "gradient", "float", "loss"))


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
    # the worst case inside the radius: the true share stays a majority, a fresh count of 256 votes needn't
    lowest = 0.001 ** (1 / 256)
    worst = norm.cdf(norm.ppf(lowest) - 0.31 / 255 * math.sqrt(n) / 0.25)
    assert round(worst, 3) == 0.518 and round(binom.cdf(127, 256, worst), 2) == 0.26
    printed = norm.cdf(norm.ppf(0.97338) - 0.47166 / 0.25)  # the same from the numbers as the text prints them
    assert round(printed, 3) == 0.518 and round(binom.cdf(127, 256, printed), 2) == 0.26
    low, high = S.edge_band(1.0)
    assert round(low, 1) == 87.3 and round(high, 1) == 104.0


def test_photo_list_has_a_licence_for_every_photo():
    import json

    listing = json.loads((ROOT / LESSON.replace(".", "/") / "photos.json").read_text())
    assert len(listing["names"]) == 80 and len(listing["photos"]) == 123
    allowed = ("CC BY", "Attribution License", "Attribution-ShareAlike", "No known", "United States")
    for row in listing["photos"]:
        assert row["licence"].startswith(allowed) and "NonCommercial" not in row["licence"]
        assert row["label"] in listing["names"] and row["source"].startswith("http")
