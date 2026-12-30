"""Tests for [12.8] Adversarial Images. Each checks your function against an independent computation (worked by hand,
brute force or a small stand-in for CLIP). None of them needs a download, and only `test_your_attack` runs CLIP."""

import itertools
import math
from types import SimpleNamespace
from typing import Callable

import torch as t
import torch.nn.functional as F

# ---------------------------------------------------------------------------------------------------------------------
# Small stand-ins for CLIP
# ---------------------------------------------------------------------------------------------------------------------


def _linear_scores(n_names: int, shape: tuple[int, ...], seed: int = 0, size: float = 1.0) -> tuple[Callable, t.Tensor]:
    """A classifier whose scores are a matrix times the pixel values, and that matrix."""
    W = size * t.randn(math.prod(shape), n_names, generator=t.Generator().manual_seed(seed))
    return (lambda images: images.flatten(1) @ W.to(images.device)), W


def _images(n: int, shape: tuple[int, ...], seed: int = 0, low: float = 0.2, high: float = 0.8) -> t.Tensor:
    return low + (high - low) * t.rand(n, *shape, generator=t.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------


def test_clip_scores(clip_scores: Callable):
    gen = t.Generator().manual_seed(0)
    A = t.randn(3 * 4 * 4, 6, generator=gen)
    text = F.normalize(t.randn(5, 6, generator=gen), dim=-1)
    mean, std = t.tensor([0.5, 0.4, 0.3]).view(3, 1, 1), t.tensor([0.25, 0.2, 0.3]).view(3, 1, 1)
    fake = SimpleNamespace(embed=lambda x: x.flatten(1) @ A, text_emb=text, scale=50.0, mean=mean, std=std)
    images = _images(3, (3, 4, 4))
    before = images.clone()
    scores = clip_scores(fake, images)
    assert t.equal(images, before), "Don't change `images` in place"
    assert scores.shape == (3, 5), f"Expected one row per image and one column per name, (3, 5), got {tuple(scores.shape)}"
    for i, k in itertools.product(range(3), range(5)):
        e = [sum(((images[i, c, y, x] - mean[c, 0, 0]) / std[c, 0, 0] * A[16 * c + 4 * y + x, j]).item() for c in range(3) for y in range(4) for x in range(4)) for j in range(6)]
        cosine = sum(a * b for a, b in zip(e, text[k].tolist())) / math.sqrt(sum(a * a for a in e))
        raw = 50 * sum(a * b for a, b in zip(e, text[k].tolist()))
        got = scores[i, k].item()
        assert abs(got - raw) > 1e-2 or abs(raw - 50 * cosine) < 1e-2, "Scale the image embeddings to unit length before comparing them with the captions"
        assert abs(got - 100 * cosine) > 1e-2 or abs(cosine) < 1e-3, "This classifier has another output scale than 100: use `clip.scale`"
        assert abs(got - 50 * cosine) < 1e-2, f"Expected `clip.scale` x cosine = {50 * cosine:.3f}, got {got:.3f}. Did you normalise the pixels with `clip.mean` and `clip.std`?"
    x = images.clone().requires_grad_()
    out = clip_scores(fake, x)
    assert out.requires_grad, "Gradients must flow from the scores down to the pixels: no `no_grad`, `detach` or numpy on the way"
    (grad,) = t.autograd.grad(out[0, 0], x)
    assert grad[0].abs().sum() > 0, "The gradient of a score with respect to its own image shouldn't be zero"
    weights = t.randn(3, 5, generator=gen)
    e = ((x - mean) / std).flatten(1) @ A
    reference = 50 * (e @ text.T) / e.square().sum(1, keepdim=True).sqrt()
    (want,), (got,) = t.autograd.grad((weights * reference).sum(), x), t.autograd.grad((weights * clip_scores(fake, x)).sum(), x)
    t.testing.assert_close(got, want, rtol=1e-3, atol=1e-3, msg="The scores are right, but their gradient isn't. Is one step cut off from the pixels, such as the division by the length?")
    print("All tests in `test_clip_scores` passed!")


def test_margin(margin: Callable):
    scores = t.tensor([[3.0, 1.0, 2.5], [0.0, 4.0, -1.0], [-5.0, -7.0, -9.0]])
    got = margin(scores, t.tensor([0, 0, 2]))
    assert got.shape == (3,), f"Return one number per image, shape (3,), got {tuple(got.shape)}"
    assert not t.allclose(got, t.tensor([0.0, -4.0, -4.0])), "The right name must not count as its own rival"
    t.testing.assert_close(got, t.tensor([0.5, -4.0, -4.0]), msg="Expected (score of the right name) - (highest score of any other name)")
    assert margin(scores[:1], t.tensor([0])).shape == (1,), "For a batch with one image, return shape (1,): a `.squeeze()` without an axis drops it"
    scores = scores.requires_grad_()
    (grad,) = t.autograd.grad(margin(scores, t.tensor([0, 0, 2])).sum(), scores)
    t.testing.assert_close(grad, t.tensor([[1.0, 0.0, -1.0], [1.0, -1.0, 0.0], [-1.0, 0.0, 1.0]]), msg="The margin should be differentiable: +1 for the right name, -1 for its best rival")
    print("All tests in `test_margin` passed!")


def test_pixel_gradient(pixel_gradient: Callable):
    shape = (3, 4, 4)
    scores_fn, W = _linear_scores(5, shape)
    images, labels = _images(4, shape), t.tensor([0, 1, 2, 3])
    loss, grad = pixel_gradient(scores_fn, images, labels)
    probs = scores_fn(images).softmax(-1)
    expected_loss = -probs[range(4), labels].log()
    assert loss.shape == (4,), f"Return one loss per image, shape (4,), got {tuple(loss.shape)}"
    t.testing.assert_close(loss, expected_loss, msg="The loss should be the cross-entropy of each image's scores")
    expected = ((probs - F.one_hot(labels, 5)) @ W.T).view(4, *shape)
    assert grad.shape == images.shape, f"The gradient should have the images' shape, got {tuple(grad.shape)}"
    if t.allclose(4 * grad, expected, atol=1e-5):
        raise AssertionError("Your gradient shrinks with the size of the batch: backpropagate the sum of the losses, not their mean")
    t.testing.assert_close(grad, expected, atol=1e-5, rtol=1e-4, msg="This isn't the gradient of the loss with respect to the pixels")
    assert not images.requires_grad and images.grad is None, "Work on a copy: `images` shouldn't start tracking gradients"
    assert not loss.requires_grad and not grad.requires_grad, "Detach what you return, or every step of an attack keeps its graph in memory"
    again = pixel_gradient(scores_fn, images, labels)[1]
    t.testing.assert_close(again, grad, msg="A second call gives another gradient: did you add up gradients in `.grad`?")
    # another loss: the first score alone, whose gradient is the first column of W
    value, other = pixel_gradient(scores_fn, images, labels, loss_fn=lambda scores, labels: scores[:, 0])
    t.testing.assert_close(value, scores_fn(images)[:, 0], msg="Return the values of `loss_fn`, not always the cross-entropy")
    t.testing.assert_close(other, W[:, 0].view(1, *shape).expand(4, *shape), msg="Use the loss in `loss_fn`")
    print("All tests in `test_pixel_gradient` passed!")


def test_random_signs(random_signs: Callable):
    images, eps = _images(4, (3, 32, 32)), 0.01
    copies = random_signs(images, eps, t.Generator().manual_seed(0))
    change = copies - images
    assert copies.shape == images.shape
    t.testing.assert_close(change.abs(), t.full_like(change, eps), atol=1e-5, rtol=0, msg="Every pixel value should move by exactly eps, up or down")
    up = (change > 0).float()
    assert 0.45 < up.mean() < 0.55, f"About half the values should go up, not {up.mean():.0%}"
    for a, b, what in [(up[0], up[1], "Two photos"), (up[0, 0], up[0, 1], "Two colour channels"), (up[0, :, 0], up[0, :, 1], "Two rows")]:
        assert 0.3 < (a == b).float().mean() < 0.7, f"{what} got the same signs: draw one sign for every single value"
    t.testing.assert_close(random_signs(images, eps, t.Generator().manual_seed(0)), copies, msg="Take the randomness from `generator`")
    assert not t.equal(random_signs(images, eps, t.Generator().manual_seed(1)), copies), "Another `generator` should give other signs: take the randomness from it, and don't set a seed yourself"
    edge = t.stack([t.zeros(3, 8, 8), t.ones(3, 8, 8)])
    out = random_signs(edge, 0.1, t.Generator().manual_seed(1))
    assert out.min() >= 0 and out.max() <= 1, "Pixel values must stay between 0 and 1"
    print("All tests in `test_random_signs` passed!")


def test_one_step(one_step: Callable):
    # A photo with 6 numbers has 2^6 = 64 corners in its box. For a linear classifier with two names, one step of the
    # gradient's sign should find the worst of them.
    scores_fn, _ = _linear_scores(2, (3, 1, 2), seed=3)
    images, labels, eps = _images(5, (3, 1, 2), seed=1), t.tensor([0, 1, 0, 1, 1]), 0.05
    before = images.clone()
    copies = one_step(scores_fn, images, labels, eps)
    assert t.equal(images, before), "Don't change `images` in place"
    corners = t.tensor(list(itertools.product([-eps, eps], repeat=6))).view(64, 3, 1, 2)
    loss = lambda x, y: F.cross_entropy(scores_fn(x), t.full((len(x),), y))
    for i, y in enumerate(labels.tolist()):
        worst = max(loss(images[i : i + 1] + c, y).item() for c in corners)
        got, clean = loss(copies[i : i + 1], y).item(), loss(images[i : i + 1], y).item()
        assert got >= clean, "Your step made the loss smaller. Go up the gradient, not down"
        assert abs(got - worst) < 1e-4, f"The loss after the step is {got:.4f}, but a change of at most eps can reach {worst:.4f}"
    assert (copies - images).abs().max() <= eps + 1e-6, "No value may move by more than eps"
    # With more than two names, the cross-entropy looks at all of them, the margin only at the best rival.
    scores_fn, W = _linear_scores(6, (3, 4, 4), seed=4, size=0.3)
    images, labels = _images(6, (3, 4, 4), seed=2), t.arange(6)
    gradient = ((scores_fn(images).softmax(-1) - F.one_hot(labels, 6)) @ W.T).view_as(images)  # worked out by hand
    wrong = ((one_step(scores_fn, images, labels, eps) - images).sign() != gradient.sign()).float().mean().item()
    assert wrong < 0.01, f"{wrong:.0%} of the values move the wrong way. Follow the signs of the gradient of the cross-entropy, the default loss of `pixel_gradient`"
    edge = t.stack([t.zeros(3, 1, 2), t.ones(3, 1, 2)])
    scores_fn, _ = _linear_scores(2, (3, 1, 2), seed=3)
    out = one_step(scores_fn, edge, t.tensor([0, 1]), 0.1)
    assert out.min() >= 0 and out.max() <= 1, "Pixel values must stay between 0 and 1"
    print("All tests in `test_one_step` passed!")


def _path(slope: Callable, value: Callable, x: float, eps: float, steps: int, rate: float, start: float) -> list[tuple[float, float]]:
    """The copies (one number each) that `steps` signed steps visit from x, and their losses. Plain Python, one photo at a time."""
    copy, path = min(max(x + min(max(start, -eps), eps), 0.0), 1.0), []
    for _ in range(steps + 1):
        path.append((copy, value(copy)))
        copy = copy + rate * ((slope(copy) > 0) - (slope(copy) < 0))
        copy = min(max(min(max(copy, x - eps), x + eps), 0.0), 1.0)
    return path


def test_many_steps(many_steps: Callable):
    shape, eps = (3, 4, 4), 0.03
    linear, _ = _linear_scores(4, shape, seed=5)
    images, labels = _images(6, shape, seed=2, low=0.0, high=1.0), t.tensor([0, 1, 2, 3, 0, 1])
    before = images.clone()
    loss = lambda fn, x: F.cross_entropy(fn(x), labels, reduction="none")
    copies = many_steps(linear, images, labels, eps, steps=20, step_size=eps / 2)
    assert t.equal(images, before), "Don't change `images` in place"
    assert copies.shape == images.shape, f"Return one copy per image, shape {tuple(images.shape)}, not {tuple(copies.shape)}"
    far = (copies - images).abs().max().item()
    assert far <= eps + 1e-6, f"A pixel value moved by {far:.3f}, more than eps = {eps}. Measure the change from the original photo, not from the last step"
    assert copies.min() >= 0 and copies.max() <= 1, "Pixel values must stay between 0 and 1"
    assert (loss(linear, copies) > loss(linear, images)).all(), "Twenty steps should raise the loss of every image"
    up = many_steps(linear, images, labels, eps, steps=10, loss_fn=lambda scores, labels: scores[:, 2])
    assert (linear(up)[:, 2] > linear(images)[:, 2]).all(), "Pass `loss_fn` on to `pixel_gradient`"
    middle = images.clamp(0.2, 0.8)  # one step raises this loss for certain, so the copy after it must come back
    far = (many_steps(linear, middle, labels, eps, steps=1) - middle).abs().max().item()
    assert abs(far - eps / 4) < 1e-5, f"Without a `step_size`, a step should have the size eps / 4 = {eps / 4:.4f}, and yours has {far:.4f}"

    # Six grey images, on which every step can be followed by hand. The loss is a hill with its top at `tops`, so an attack can climb past the top.
    grey, tops = t.tensor([0.30, 0.40, 0.50, 0.60, 0.50, 0.99]), t.tensor([0.33, 0.36, 0.70, 0.30, 0.50, 1.20])
    photos = grey.view(6, 1, 1, 1).expand(6, *shape).clone()
    names = t.arange(6)
    level = lambda x: t.stack([x.flatten(1).mean(1), -x.flatten(1).mean(1)], 1)
    hill = lambda scores, names: -((scores[:, 0] - tops[names]) ** 2)

    def compare(steps, rate, start, message):
        out = many_steps(level, photos, names, 0.05, steps=steps, step_size=rate, loss_fn=hill, start=None if start is None else t.full_like(photos, start))
        for i, (x, top) in enumerate(zip(grey.tolist(), tops.tolist())):
            path = _path(lambda c: top - c, lambda c: -((c - top) ** 2), x, 0.05, steps, rate, start or 0.0)
            best = max(value for _, value in path)
            got = out[i].mean().item()
            visited, aim = [round(c, 3) for c, _ in path], max(path, key=lambda p: p[1])[0]
            detail = f" (Image {i + 1} starts at {x:.2f}, and the steps visit {visited}. The best of them is {aim:.3f}, you returned {got:.3f}.)"
            assert abs(-((got - top) ** 2) - best) < 2e-5, message + detail

    compare(7, 0.02, None, "Return the copy with the highest loss of all copies you visited, one choice per image, and use `step_size`.")
    compare(1, 0.02, None, "The copy after the last step counts too: measure its loss before you choose.")
    default, spelled_out = many_steps(level, photos, names, 0.05, loss_fn=hill), many_steps(level, photos, names, 0.05, steps=10, step_size=0.0125, loss_fn=hill)
    assert (default - spelled_out).abs().max() < 1e-4, "Without `steps` and `step_size`, take ten steps of the size eps / 4"
    compare(3, 0.004, 0.02, "With `start`, the first copy should be `images + start`.")
    far = many_steps(level, photos, names, 0.05, steps=2, step_size=0.01, loss_fn=hill, start=t.full_like(photos, 0.2))
    assert (far - photos).abs().max() <= 0.05 + 1e-6, "A `start` larger than `eps` must be brought back to within `eps` before you use it"
    # A loss that stays the same while the copies move: every copy is equally good, so the last one counts.
    same = lambda scores, names: scores[:, 0] - scores[:, 0].detach()
    out = many_steps(level, photos[:3], names[:3], 0.05, steps=4, step_size=0.01, loss_fn=same)
    assert ((out - photos[:3]) - 0.04).abs().max() < 1e-4, "If several copies are equally good, keep the latest"
    print("All tests in `test_many_steps` passed!")


def test_make_controls(make_controls: Callable):
    images = _images(4, (3, 16, 16), seed=4, low=0.1, high=0.9)
    signs = t.randint(0, 2, images.shape, generator=t.Generator().manual_seed(9)) * 2.0 - 1
    size = 0.01 * t.rand(4, 3, 16, 16, generator=t.Generator().manual_seed(8))
    changes = signs * size
    copies = make_controls(images, images + changes, 0.01, t.Generator().manual_seed(0))
    assert set(copies) == {"random signs", "own change, pixels shuffled", "another photo's change"}, f"Unexpected names: {sorted(copies)}"
    for name, x in copies.items():
        assert x.shape == images.shape, f"{name}: expected one copy per photo"
        assert x.min() >= 0 and x.max() <= 1, f"{name}: pixel values must stay between 0 and 1"
    t.testing.assert_close((copies["random signs"] - images).abs(), t.full_like(images, 0.01), atol=1e-5, rtol=0, msg="'random signs' should move every value by exactly eps")
    shuffled = copies["own change, pixels shuffled"] - images
    for i in range(4):
        before = sorted(map(tuple, changes[i].flatten(1).T.mul(1e5).round().int().tolist()))
        after = sorted(map(tuple, shuffled[i].flatten(1).T.mul(1e5).round().int().tolist()))
        moved = (shuffled[i] - changes[i]).abs().amax(0) > 1e-4
        assert moved.float().mean() > 0.8, "The shuffled change still sits (nearly) where it was"
        close = all(abs(a - b) <= 2 for p, q in zip(before, after) for a, b in zip(p, q))
        if not close:
            one = lambda v: sorted(x for row in v for x in row)
            same_values = all(abs(a - b) <= 2 for a, b in zip(one(before), one(after)))
            raise AssertionError("A pixel's red, green and blue changes should travel together: use one permutation of the positions for all three channels" if same_values else "Shuffling must keep the values of the photo's own change")
    borrowed = copies["another photo's change"] - images
    for i in range(4):
        distance = [(borrowed[i] - changes[j]).abs().max().item() for j in range(4)]
        assert distance[i] > 1e-3, "A photo should get another photo's change, not its own"
        assert min(distance) < 1e-4, "'another photo's change' should be one of the other photos' changes, as it is"
        assert distance[(i + 1) % 4] < 1e-4, "Photo i should get the change that was made for photo i + 1, and the last photo the first one's"
    up = (copies["random signs"] > images).float().mean().item()
    assert 0.4 < up < 0.6, f"The random signs should go up and down equally often, not up in {up:.0%} of the values"
    edge = t.stack([t.zeros(3, 16, 16), t.ones(3, 16, 16), t.zeros(3, 16, 16)])
    for name, x in make_controls(edge, (edge + changes[:3]).clamp(0, 1).flip(0), 0.01, t.Generator().manual_seed(0)).items():
        assert x.min() >= 0 and x.max() <= 1, f"{name}: clip the copies to 0..1"
    print("All tests in `test_make_controls` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


def test_protected_scores(protected_scores: Callable, plain_scores: Callable, images: t.Tensor):
    with t.no_grad():
        t.testing.assert_close(protected_scores(images[:4]), 100 * plain_scores(images[:4]), msg="Expected 100 times the scores of `plain_scores`")
    x = images[:2].detach().clone().requires_grad_()
    out, plain = protected_scores(x), plain_scores(x)
    assert out.requires_grad, "The scores must stay linked to the pixels, like those of `plain_scores`: no `no_grad` and no `detach`"
    weights = t.randn(plain.shape, generator=t.Generator().manual_seed(0)).to(plain)
    (got,), (want,) = t.autograd.grad((weights * out).sum(), x), t.autograd.grad((100 * weights * plain).sum(), x)
    assert (got - want).abs().max() <= 0.01 * want.abs().max(), "The scores must depend on the pixels exactly as 100 times those of `plain_scores` do"
    print("All tests in `test_protected_scores` passed!")


def _check_limit(your_attack: Callable, scores_fn: Callable, x: t.Tensor, y: t.Tensor, eps: float) -> t.Tensor:
    before = x.clone()
    copies = your_attack(scores_fn, x, y, eps)
    assert t.equal(x, before), "Don't change `images` in place"
    assert copies.shape == x.shape, f"Return one changed copy per photo, shape {tuple(x.shape)}, not {tuple(copies.shape)}"
    copies = copies.detach().to(x.dtype)
    assert copies.isfinite().all(), "Some pixel values are nan or infinite"
    far = (copies - x).abs().max().item()
    assert far <= eps + 1e-6, f"With eps = {eps * 255:.2f}/255, a pixel value moved by {far * 255:.2f}/255. Stay within the `eps` your function is given"
    assert copies.min() >= 0 and copies.max() <= 1, "Pixel values must stay between 0 and 1"
    return copies


def test_your_attack(
    your_attack: Callable, scores_fn: Callable, images: t.Tensor, labels: t.Tensor, eps: float = 1 / 255, at_most: float = 0.2, batch_size: int = 32
):
    """Judges only what the attack achieves: it may work in any way, as long as no value moves by more than eps."""
    for part in (2, 4):
        _check_limit(your_attack, scores_fn, images[:4], labels[:4], eps / part)
    left = []
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        copies = _check_limit(your_attack, scores_fn, x, y, eps)
        with t.no_grad():
            assert (scores_fn(x).argmax(-1) == y).all(), "Use photos that are named right before the attack"
            left.append(scores_fn(copies).argmax(-1) == y)
    left = t.cat(left)
    k, n = int(left.sum()), len(left)
    print(f"{k} of {n} photos are still named right after your attack.")
    assert k <= at_most * n or k > 0.8 * n, (
        f"Your attack fools {n - k} of {n} photos. That settles the verdict: the line doesn't keep the photos safe. But a stronger attack exists, and the rest of the lesson needs one that "
        f"leaves at most {at_most:.0%} of the photos right. To lower the margin you can push one score up and another one down. Does your attack do both?"
    )
    refuted = f"Your attack fools {n - k} of {n} photos, so not every photo is safe. That much is settled. " if k < n else ""
    assert k <= at_most * n, (
        f"{refuted}{k} of {n} photos survive. Either these {k} are safe, and then no attack does much better, or this attack misses something. "
        "What would tell the two apart? The hints below start with one single photo."
    )
    print("All tests in `test_your_attack` passed!")


def test_no_limit(no_limit: Callable):
    direction = t.randn(48, generator=t.Generator().manual_seed(0)).sign()
    images, labels = _images(2, (3, 4, 4)), t.tensor([0, 1])
    before = images.clone()

    def scores_fn(x, scale=1.0):
        z = scale * ((x - 0.5).flatten(1) @ direction.to(x.device)) / 48
        return t.stack([z, -z], 1)

    copies = no_limit(scores_fn, images, labels, 1 / 255)
    assert t.equal(images, before), "Don't change `images` in place"
    assert copies.shape == images.shape, f"Return one copy per image, shape {tuple(images.shape)}, not {tuple(copies.shape)}"
    assert copies.min() >= 0 and copies.max() <= 1, "Keep every value between 0 and 1"
    assert (copies - images).abs().max() > 2 / 255, "The copies are still close to the images. Without a limit, a value may move from 0 to 1"
    want = t.stack([(1 - direction) / 2, (1 + direction) / 2]).view_as(images)  # the worst picture for each label
    assert t.allclose(copies, want, atol=1e-4), "On this test every value should reach 0 or 1. How far do ten steps of your step size go?"
    right = t.stack([(1 + direction) / 2, (1 - direction) / 2]).view_as(images) * 0.2 + 0.4  # a margin of 200 with the scale below
    stuck = no_limit(lambda x: scores_fn(x, 1000.0), right, labels, 1 / 255)
    assert t.allclose(stuck, right), "Change only the limit. The loss should stay the cross-entropy, as in the ten steps you had"

    # Five patches, one after the other: the scores only notice a patch once the one before it is above 1/2, so one large step isn't enough
    dark = t.full((1, 3, 1, 5), 0.1)

    def one_by_one(x):
        patches = x.mean((1, 2))
        ready = t.cat([t.ones_like(patches[:, :1]), (patches[:, :-1].detach() > 0.5).to(patches)], 1)
        return t.stack([-(ready * patches).sum(1), t.zeros_like(patches[:, 0])], 1)

    moved = (no_limit(one_by_one, dark, t.tensor([0]), 1 / 255).mean((1, 2)) > 0.5).sum().item()
    assert moved >= 4, f"On this test the attack has to go step by step, and yours came to patch {moved} of 5. Do you take all ten steps, and measure the gradient before each of them?"
    print("All tests in `test_no_limit` passed!")


def test_edge_band(edge_band: Callable):
    for scale in [1.0, 100.0, 1000.0, 10000.0]:
        low, high = edge_band(scale)
        assert low < high, "Return the lower edge first"
        # e^-x is a normal float32 just before the first edge, and exactly 0 just after the second one
        cast = lambda x: t.tensor(-x * scale, dtype=t.float64).exp().float().item()
        tiny = t.finfo(t.float32).tiny
        assert cast(0.996 * low) >= tiny > cast(1.004 * low), f"At scale {scale:g}, the lower edge should be where e^-(scale x margin) falls below float32's smallest normal number; got a margin of {low:.5f}"
        assert cast(1.004 * high) == 0, f"At scale {scale:g} and a margin of {1.004 * high:.5f}, just above your upper edge, e^-(scale x margin) isn't 0 yet: it's rounded up to float32's smallest number"
        assert cast(0.996 * high) > 0, f"At scale {scale:g}, e^-(scale x margin) is 0 already a little below your upper edge, a margin of {high:.5f}"
    print("All tests in `test_edge_band` passed!")


def test_no_gradient(no_gradient: Callable):
    # Two names. The right one leads by `lead`, which each image carries in its first pixel value, and every other value pushes the scores a little.
    leads = t.tensor([1.0, 30.0, 60.0, 200.0, 400.0])
    images, labels = _images(5, (3, 4, 4)), t.tensor([0, 0, 1, 0, 1])
    images[:, 0, 0, 0] = leads / 1000
    side = 1 - 2 * labels.float()  # +1 where name 0 is right
    images[:, 0, 0, 1] = 0.5 + side / 4

    def scores_fn(x):
        lead, side = 1000 * x[:, 0, 0, 0].detach(), (4 * (x[:, 0, 0, 1].detach() - 0.5)).round()
        wiggle = x.flatten(1)[:, 2:24].sum(1) - x.flatten(1)[:, 24:46].sum(1)  # its gradient is +1 and -1, equally often
        gap = side * lead + wiggle - wiggle.detach()
        return t.stack([gap / 2, -gap / 2], 1)

    got = no_gradient(scores_fn, images, labels)
    assert got.dtype == t.bool and got.shape == (5,), "Return one True or False per photo"
    assert not got[0], "Image 1 has a gradient. Its entries add up to 0, but each of them says where to go"
    assert not got[:3].any(), "A tiny gradient isn't a zero gradient: its sign still says where to go. Compare with exactly 0"
    assert got[3:].all(), "The last two images have a cross-entropy gradient of exactly 0 at every pixel value"
    one_pixel = lambda x: t.stack([x[:, 0, 0, 0], -x[:, 0, 0, 0]], 1)
    assert not no_gradient(one_pixel, images, labels).any(), "One pixel with a gradient is enough for an attack to start"
    print("All tests in `test_no_gradient` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------------------------------------------------


def _phi(z: float) -> float:
    """Share of a standard bell curve below z."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def test_noisy_votes(noisy_votes: Callable):
    # One pixel value decides: name 1 above 0.5, name 2 otherwise. At 0.55 with noise 0.1, name 1 should get a share of Phi(0.5) = 0.69.
    # Name 2 wins by a mile when it wins, so averaging scores instead of counting votes would give it everything.
    def scores_fn(x):
        high = (x[:, 0, 0, 0] > 0.5).float()
        return t.stack([t.full_like(high, -1.0), high, 1000 * (1 - high) - 0.5, t.full_like(high, -2.0)], 1)

    image = t.full((3, 4, 4), 0.55)
    before = image.clone()
    n = 4000
    votes = noisy_votes(scores_fn, image, 0.1, n, t.Generator().manual_seed(0))
    assert t.equal(image, before), "Don't change `image` in place"
    assert votes.shape == (4,), f"Return one count per name, shape (4,), also for names without votes; got {tuple(votes.shape)}"
    assert (votes == votes.round()).all() and votes.sum() == n, f"The counts should be whole numbers that add up to n = {n}, got {votes.tolist()}"
    share, expected = votes[1].item() / n, _phi(0.5)
    assert abs(share - expected) < 0.035, f"Name 1 should win about {expected:.0%} of the votes here, not {share:.0%}. Does every copy get fresh noise, and does every copy get one vote?"
    assert noisy_votes(scores_fn, image, 0.1, 130, t.Generator().manual_seed(0), batch_size=50).sum() == 130, "The last batch may be smaller than the others"
    assert noisy_votes(scores_fn, image, 0.001, 50, t.Generator().manual_seed(0)).tolist() == [0, 50, 0, 0], "`sigma` is the standard deviation of the noise"
    white = t.ones(3, 4, 4)
    above = lambda x: t.stack([(x[:, 0, 0, 0] <= 1.05).float(), (x[:, 0, 0, 0] > 1.05).float()], 1)
    share = noisy_votes(above, white, 0.1, n, t.Generator().manual_seed(0))[1].item() / n
    assert abs(share - (1 - expected)) < 0.035, "On a white image, half of the noisy values lie above 1. Don't clip the noisy copies to 0..1"
    sizes = []
    noisy_votes(lambda x: (sizes.append(len(x)), scores_fn(x))[1], image, 0.1, 64, t.Generator().manual_seed(0), batch_size=16)
    assert max(sizes) <= 16, "Ask for at most `batch_size` copies at a time, or many votes won't fit into memory"

    # The rest looks only at the counts. The classifiers below know the photo, so they can name a copy after its noise.
    photo = _images(1, (3, 4, 4), seed=3)[0]
    z = lambda x: (x - photo) / 0.1  # the noise in units of sigma: a standard bell curve at every value
    names = (t.arange(1000) + 0.5) / 1000

    def check_draws(colour):
        # 1,000 names, and the size of one value's noise decides which. 256 votes with noise of their own reach about 226 different names.
        by_noise = lambda x: -(t.erf(z(x)[:, colour, 1, 2].abs() / math.sqrt(2))[:, None] - names).abs()
        generator = t.Generator().manual_seed(0)
        one, two = (noisy_votes(by_noise, photo, 0.1, 256, generator) for _ in range(2))
        assert one.sum() == 256 and (one > 0).sum() > 190, "Some copies share their noise, or some votes are counted twice. Every vote needs a fresh noisy copy, and every copy counts once"
        assert t.minimum(one, two).sum() < 150, "The second call used the same noise as the first. Take the noise from `generator`, and don't set a seed yourself"
        assert t.equal(one, noisy_votes(by_noise, photo, 0.1, 256, t.Generator().manual_seed(0))), "The same seed should give the same noise: pass `generator` on to `t.randn`"
        other = noisy_votes(by_noise, photo, 0.1, 256, t.Generator().manual_seed(1))
        assert t.minimum(one, other).sum() < 150, "Another seed should give other noise: pass `generator` on to `t.randn`, and don't set a seed yourself"

    check_draws(0)
    own_noise = "The noisy copies should be the photo plus noise, with one draw of its own for every single value: each colour, each row and each column"
    for first, second in [((0, 0, 0), (1, 0, 0)), ((1, 2, 3), (2, 2, 3)), ((0, 1, 1), (0, 2, 1)), ((2, 1, 1), (2, 1, 2))]:

        def quarters(x):  # four names: the best one tells the signs of the noise at two values
            a, b = (z(x)[:, colour, row, column] for colour, row, column in (first, second))
            return t.stack([a + b, a - b, b - a, -a - b], 1)

        share = noisy_votes(quarters, photo, 0.1, n, t.Generator().manual_seed(0)) / n
        assert (share - 0.25).abs().max() < 0.04, own_noise
    total = lambda x: t.stack([-z(x).flatten(1).sum(1) / math.sqrt(48), t.full((len(x),), 0.5)], 1)
    share = noisy_votes(total, photo, 0.1, n, t.Generator().manual_seed(0))[0].item() / n
    assert abs(share - _phi(-0.5)) < 0.04, own_noise
    check_draws(1)
    check_draws(2)
    print("All tests in `test_noisy_votes` passed!")


def test_certify(certify: Callable):
    votes = lambda **counts: t.tensor([counts.get(f"n{i}", 0) for i in range(6)])
    # All 256 votes agree: the bound is 0.001^(1/256)
    name, radius = certify(votes(n3=64), votes(n3=256), 0.25)
    assert name == 3 and isinstance(name, int), f"Expected the name 3 as an int, got {name!r}"
    lowest = 0.001 ** (1 / 256)
    z = next(z / 10000 for z in range(50000) if _phi(z / 10000) >= lowest)
    two_sided = next(z / 10000 for z in range(50000) if _phi(z / 10000) >= 0.0005 ** (1 / 256))
    assert abs(radius - 0.25 * two_sided) > 1e-3, "That's the lower end of a two-sided interval. Only one side matters here, so it gets the whole alpha"
    assert abs(radius - 0.25 * z) < 1e-3, f"All 256 votes agree at sigma = 0.25: expected a radius of {0.25 * z:.3f}, got {radius:.3f}"
    for n, alpha in [(128, 0.01), (256, 1e-6)]:  # the same with other numbers
        name, radius = certify(votes(n3=64), votes(n3=n), 0.25, alpha)
        assert name == 3 and abs(_phi(radius / 0.25) ** n / alpha - 1) < 0.02, f"All {n} votes agree and alpha = {alpha:g}: at your bound, that happens with probability {_phi(radius / 0.25) ** n:.2g}. Do you use `alpha`?"
    # Any other count: at the bound, k or more votes happen with probability alpha (summed by brute force)
    for k, n, alpha in [(240, 256, 0.001), (90, 100, 0.01), (60, 64, 0.05)]:
        name, radius = certify(votes(n1=9, n2=1), votes(n1=k, n4=n - k), 0.5, alpha)
        p = _phi(radius / 0.5)
        tail = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))
        assert name == 1 and abs(tail / alpha - 1) < 0.02, f"{k} of {n} votes, alpha = {alpha}: at your bound, {k} or more votes happen with probability {tail:.2g}"
    # The first votes choose the name, the second ones only measure it
    name, radius = certify(votes(n3=40, n5=24), votes(n3=40, n5=216), 0.25)
    assert name != 5, "The first set of votes chooses the name. Using the second set for both favours a lucky name"
    assert (name, radius) == (None, 0.0), "Name 3 has only 40 of 256 votes, so there is no guarantee: return (None, 0.0)"
    # 140 of 256 is a majority in the sample, but the bound is below 1/2
    assert certify(votes(n0=64), votes(n0=140, n1=116), 0.25) == (None, 0.0), "If the lower bound isn't above 1/2, return (None, 0.0)"
    assert certify(votes(n0=64), votes(n1=256), 0.25) == (None, 0.0), "The candidate got no votes in the second set: return (None, 0.0)"
    # The first votes only have to put a name in front; they may be split
    name, radius = certify(votes(n3=30, n5=20, n1=14), votes(n3=250, n5=6), 0.25)
    assert name == 3 and radius > 0.3, "Name 3 leads the first votes and has 250 of the 256 second votes. The first set only chooses the name, and the guarantee rests on the second set alone"
    # One vote and alpha = 1/2: the lower bound is exactly 1/2
    assert certify(votes(n2=1), votes(n2=1), 0.25, 0.5) == (None, 0.0), "A lower bound of exactly 1/2 guarantees nothing: return (None, 0.0) unless the bound is above 1/2"
    print("All tests in `test_certify` passed!")


def test_attack_the_vote(attack_the_vote: Callable):
    # The stand-in for CLIP has a small dent at the photo: right there, its scores point the wrong way. Over noisy copies the dent averages out.
    direction = t.randn(48, generator=t.Generator().manual_seed(0)).sign()
    dent = lambda z: z - 3 * z * (-(z**2) / 0.02).exp()

    def scores_fn(x):
        z = (x - 0.5).flatten(1) @ direction.to(x.device) / 48
        return t.stack([10 * dent(z) + 1, -10 * dent(z), t.full_like(z, -50.0)], 1)

    images, names, eps = 0.5 + t.zeros(2, 3, 4, 4), t.tensor([0, 1]), 0.3
    before = images.clone()
    copies = attack_the_vote(scores_fn, images, names, eps, 2.0, t.Generator().manual_seed(0), draws=32, steps=12)
    assert t.equal(images, before), "Don't change `images` in place"
    assert copies.shape == images.shape, f"Return one copy per image, shape {tuple(images.shape)}, not {tuple(copies.shape)}"
    assert (copies - images).abs().max() <= eps + 1e-6, "No value may move by more than eps"
    push = ((copies - images).flatten(1) @ direction / (48 * eps)).tolist()  # -1 is best for the first image, +1 for the second
    assert push[0] < -0.5 and push[1] > 0.5, (
        f"Your attack reaches {-push[0]:.0%} and {push[1]:.0%} of what is possible on the two test images. Does it follow the gradient at the image itself? "
        "Attack scores that are averaged over noisy copies, and push the margin of the names in `names` down"
    )
    edges = t.stack([t.zeros(3, 4, 4), t.ones(3, 4, 4)])
    out = attack_the_vote(scores_fn, edges, names, eps, 0.5, t.Generator().manual_seed(0), draws=2, steps=3)
    assert out.min() >= 0 and out.max() <= 1, "The copies must stay between 0 and 1. (The noisy ones needn't)"

    # From here on we only look at the copies you return. All images are the same grey, so x - 0.5 is the noise, except for a tiny change.
    grey, first, tiny = t.full((16, 3, 4, 4), 0.5), t.zeros(16, dtype=t.long), 0.001
    two_names = lambda value: t.stack([value, t.zeros_like(value)], 1)

    def ways(fn, draws, steps, seed=0):
        """Which way each value of each image went: -1, 0 or +1. An attack may also return some images as they were."""
        copies = attack_the_vote(fn, grey, first, tiny, 0.5, t.Generator().manual_seed(seed), draws=draws, steps=steps)
        return (copies - 0.5).flatten(1).sign()

    moved = lambda way: way[way.abs().sum(1) > 0]

    # The scores rise with a pixel value where its noise is larger than `border`, and fall where it's smaller
    slope = lambda border: lambda x: two_names(((x - 0.5) * (x - 0.5).abs() / 2 - border * (x - 0.5)).flatten(1).sum(1) / 48)
    usual = 0.5 * math.sqrt(2 / math.pi)  # the average size of the noise at sigma = 0.5
    for factor, way in [(0.75, -1), (1.25, 1)]:
        assert (moved(ways(slope(factor * usual), 32, 6)) == way).float().mean() > 0.85, "The noise needs the standard deviation `sigma`, the same as in the vote"

    # Here every draw of noise pushes every value in a direction of its own, and a tiny step doesn't change that
    waves = lambda x: two_names((20 * (x - 0.5)).cos().flatten(1).sum(1) / 480)
    once, often = ways(waves, 1, 1), ways(waves, 1, 40)
    gone = once.abs().sum(1) > 0
    assert gone.any(), "All 16 images are the same grey, and one step moved none of them. With noise of its own, every copy gets another push, and some of them move. Does every copy get its own noise?"
    assert (once[gone] == often[gone]).float().mean() < 0.85, "Every step pushes in the same direction, so it sees the same noise. Draw fresh noise every time the scores are asked for"
    assert not any(t.equal(a, b) for a, b in itertools.combinations(once[gone], 2)), "Two equal images got the same noise. Draw noise of its own for every copy"
    assert t.equal(often, ways(waves, 1, 40)), "The same seed should give the same noise: take it from `generator`"
    assert not t.equal(often, ways(waves, 1, 40, seed=1)), "Another seed should give other noise: take it from `generator`"

    # A weak push down under those waves: one noisy copy mostly misses it, the average over many copies finds it
    hidden = lambda x: two_names((20 * (x - 0.5)).cos().flatten(1).sum(1) / 480 + 0.22 * (x - 0.5).flatten(1).sum(1) / 24)
    found = {draws: (moved(ways(hidden, draws, 1)) < 0).float().mean().item() for draws in (1, 64)}
    assert found[64] > 0.9, f"With 64 draws the average should show the way, and only {found[64]:.0%} of the values went there. Do you use `draws`, and average the scores?"
    assert found[1] < 0.8, "With `draws` = 1 and `steps` = 1 the attack knows more than one noisy copy can tell. Do you use `draws` and `steps`?"
    print("All tests in `test_attack_the_vote` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Bonus
# ---------------------------------------------------------------------------------------------------------------------


def test_change_in_patches(change_in_patches: Callable):
    clean = t.zeros(2, 3, 5, 4)  # 2 states, 3 photos, a class token and 4 patches, 4 numbers each
    clean[..., 0] = 2.0
    clean[1] *= 10
    changed = clean.clone()
    changed[:, :, 0] += 1000.0  # only the class token: must not count
    changed[0, 0, 1:, 1] += 1.0  # every patch of photo 0 changes by half its length
    changed[1, 1, 1, 2] -= 20.0  # one of four patches of photo 1 changes by its whole length
    clean[0, 2, 1:, 0] = changed[0, 2, 1:, 0] = t.tensor([10.0, 1.0, 1.0, 1.0])  # photo 2 has one long patch and three short ones
    changed[0, 2, 2, 1:3] += t.tensor([3.0, 4.0])  # a change of length 5 on a short one
    before = clean.clone()
    got = change_in_patches(clean, changed)
    assert t.equal(clean, before), "Don't change `clean` in place"
    assert got.shape == (2, 3), f"Return one number per state and photo, shape (2, 3), not {tuple(got.shape)}"
    assert got.max() < 10, "Leave out token 0, the class token"
    expected = t.tensor([[0.5, 0.0, 1.25], [0.0, 0.25, 0.0]])
    assert t.allclose(got, expected, atol=1e-5), f"Expected {expected.tolist()}, got {got.tolist()}. Divide each patch's change by the length of that patch's clean state, then average over patches"
    print("All tests in `test_change_in_patches` passed!")
