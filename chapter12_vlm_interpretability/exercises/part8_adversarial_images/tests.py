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
    fake = SimpleNamespace(embed=lambda x: x.flatten(1) @ A, text_emb=text, scale=100.0, mean=mean, std=std)
    images = _images(3, (3, 4, 4))
    before = images.clone()
    scores = clip_scores(fake, images)
    assert t.equal(images, before), "Don't change `images` in place"
    assert scores.shape == (3, 5), f"Expected one row per image and one column per name, (3, 5), got {tuple(scores.shape)}"
    for i, k in itertools.product(range(3), range(5)):
        e = [sum(((images[i, c, y, x] - mean[c, 0, 0]) / std[c, 0, 0] * A[16 * c + 4 * y + x, j]).item() for c in range(3) for y in range(4) for x in range(4)) for j in range(6)]
        cosine = sum(a * b for a, b in zip(e, text[k].tolist())) / math.sqrt(sum(a * a for a in e))
        raw = 100 * sum(a * b for a, b in zip(e, text[k].tolist()))
        got = scores[i, k].item()
        assert abs(got - raw) > 1e-2 or abs(raw - 100 * cosine) < 1e-2, "Scale the image embeddings to unit length before comparing them with the captions"
        assert abs(got - 100 * cosine) < 1e-2, f"Expected 100 x cosine = {100 * cosine:.3f}, got {got:.3f}. Did you normalise the pixels with `clip.mean` and `clip.std`?"
    x = images.clone().requires_grad_()
    out = clip_scores(fake, x)
    assert out.requires_grad, "Gradients must flow from the scores down to the pixels: no `no_grad`, `detach` or numpy on the way"
    (grad,) = t.autograd.grad(out[0, 0], x)
    assert grad[0].abs().sum() > 0, "The gradient of a score with respect to its own image shouldn't be zero"
    print("All tests in `test_clip_scores` passed!")


def test_margin(margin: Callable):
    scores = t.tensor([[3.0, 1.0, 2.5], [0.0, 4.0, -1.0], [-5.0, -7.0, -9.0]])
    got = margin(scores, t.tensor([0, 0, 2]))
    assert got.shape == (3,), f"Return one number per image, shape (3,), got {tuple(got.shape)}"
    assert not t.allclose(got, t.tensor([0.0, -4.0, -4.0])), "The right name must not count as its own rival"
    t.testing.assert_close(got, t.tensor([0.5, -4.0, -4.0]), msg="Expected (score of the right name) - (highest score of any other name)")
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
    _, other = pixel_gradient(scores_fn, images, labels, loss_fn=lambda scores, labels: scores[:, 0])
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
    edge = t.stack([t.zeros(3, 1, 2), t.ones(3, 1, 2)])
    out = one_step(scores_fn, edge, t.tensor([0, 1]), 0.1)
    assert out.min() >= 0 and out.max() <= 1, "Pixel values must stay between 0 and 1"
    print("All tests in `test_one_step` passed!")


def _watch(scores_fn: Callable) -> tuple[Callable, list[t.Tensor]]:
    """`scores_fn`, and a list that collects every batch of images it is asked about."""
    seen = []

    def watched(images):
        seen.append(images.detach().clone())
        return scores_fn(images)

    return watched, seen


def test_many_steps(many_steps: Callable):
    shape, eps = (3, 4, 4), 0.03
    linear, _ = _linear_scores(4, shape, seed=5)
    images, labels = _images(6, shape, seed=2, low=0.0, high=1.0), t.tensor([0, 1, 2, 3, 0, 1])
    before = images.clone()
    loss = lambda fn, x: F.cross_entropy(fn(x), labels, reduction="none")
    copies = many_steps(linear, images, labels, eps, steps=20, step_size=eps / 2)
    assert t.equal(images, before), "Don't change `images` in place"
    far = (copies - images).abs().max().item()
    assert far <= eps + 1e-6, f"A pixel value moved by {far:.3f}, more than eps = {eps}. Measure the change from the original photo, not from the last step"
    assert copies.min() >= 0 and copies.max() <= 1, "Pixel values must stay between 0 and 1"
    assert (loss(linear, copies) > loss(linear, images)).all(), "Twenty steps should raise the loss of every image"
    # A curved classifier on which a fixed step keeps overshooting: the last copy isn't the best one.
    ridge = lambda images: t.stack([(60 * (images.flatten(1) - images.flatten(1).detach().round(decimals=1)).pow(2).sum(1)), 3 * (40 * images.flatten(1).mean(1)).sin()], 1)
    y = t.tensor([1, 0, 1, 0, 1, 0])
    watched, seen = _watch(ridge)
    out = many_steps(watched, images, y, 0.05, steps=9, step_size=0.05)
    visited = t.stack([F.cross_entropy(ridge(x), y, reduction="none") for x in seen if x.shape == images.shape])
    got = F.cross_entropy(ridge(out), y, reduction="none")
    assert len(visited) >= 9, f"steps=9 should measure the gradient at least 9 times, not {len(visited)}"
    assert (got >= visited.amax(0) - 1e-4).all(), "For some image, a copy you visited had a higher loss than the one you returned. Keep the best copy of each image"
    # A chosen starting change is used, and other losses too
    start = t.full_like(images, 0.02)
    watched, seen = _watch(linear)
    many_steps(watched, images, labels, eps, steps=2, step_size=0.0, start=start)
    assert any(t.allclose(x, (images + start).clamp(0, 1), atol=1e-6) for x in seen), "With `start`, the first copy should be `images + start`, clipped to 0..1"
    up = many_steps(linear, images, labels, eps, steps=10, loss_fn=lambda scores, labels: scores[:, 2])
    assert (linear(up)[:, 2] > linear(images)[:, 2]).all(), "Pass `loss_fn` on to `pixel_gradient`"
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
    print("All tests in `test_make_controls` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


def test_protected_scores(protected_scores: Callable, plain_scores: Callable, images: t.Tensor):
    with t.no_grad():
        t.testing.assert_close(protected_scores(images[:4]), 100 * plain_scores(images[:4]), msg="Expected 100 times the scores of `plain_scores`")
    print("All tests in `test_protected_scores` passed!")


def test_your_attack(
    your_attack: Callable, scores_fn: Callable, images: t.Tensor, labels: t.Tensor, eps: float = 1 / 255, at_most: float = 0.2, batch_size: int = 32
):
    """Judges only what the attack achieves: it may work in any way, as long as no value moves by more than eps."""
    left = []
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        before = x.clone()
        copies = your_attack(scores_fn, x, y, eps)
        assert t.equal(x, before), "Don't change `images` in place"
        assert copies.shape == x.shape, f"Return one changed copy per photo, shape {tuple(x.shape)}, not {tuple(copies.shape)}"
        copies = copies.detach().to(x.dtype)
        assert copies.isfinite().all(), "Some pixel values are nan or infinite"
        far = (copies - x).abs().max().item()
        assert far <= eps + 1e-6, f"A pixel value moved by {far * 255:.2f}/255, but the limit is {eps * 255:.2f}/255"
        assert copies.min() >= 0 and copies.max() <= 1, "Pixel values must stay between 0 and 1"
        with t.no_grad():
            assert (scores_fn(x).argmax(-1) == y).all(), "Use photos that are named right before the attack"
            left.append(scores_fn(copies).argmax(-1) == y)
    left = t.cat(left)
    k, n = int(left.sum()), len(left)
    print(f"{k} of {n} photos are still named right after your attack.")
    assert k <= at_most * n, (
        f"{k} of {n} photos survive. Either these photos are safe, and then no attack does much better, or this attack misses something. "
        "What would tell the two apart? The hints below start with one single photo."
    )
    print("All tests in `test_your_attack` passed!")


def test_edge_band(edge_band: Callable):
    for scale in [1.0, 100.0, 1000.0, 10000.0]:
        low, high = edge_band(scale)
        assert low < high, "Return the lower edge first"
        # e^-x is a normal float32 just below the first edge and exactly 0 just above the second one
        inside = t.tensor([-0.97 * low * scale, -1.03 * low * scale, -0.97 * high * scale, -1.03 * high * scale], dtype=t.float64).exp().float()
        tiny = t.finfo(t.float32).tiny
        assert inside[0] >= tiny and inside[1] < tiny, f"At scale {scale:g}, the lower edge should be where e^-(scale x margin) falls below float32's smallest normal number; got a margin of {low:.5f}"
        assert inside[2] > 0 and inside[3] == 0, f"At scale {scale:g}, the upper edge should be where e^-(scale x margin) becomes exactly 0 in float32; got a margin of {high:.5f}"
    print("All tests in `test_edge_band` passed!")


def test_no_gradient(no_gradient: Callable):
    images, labels = _images(5, (3, 4, 4)), t.tensor([0, 0, 1, 0, 1])
    # Five images whose gradients have very different sizes. Only the last two are exactly 0.
    sizes = t.tensor([1.0, 1e-12, 1e-33, 0.0, 0.0]).view(5, 1)
    scores_fn = lambda x: t.cat([-(sizes[: len(x)] * x.flatten(1)).sum(1, keepdim=True), (sizes[: len(x)] * x.flatten(1)).sum(1, keepdim=True)], 1)
    got = no_gradient(scores_fn, images, labels)
    assert got.dtype == t.bool and got.shape == (5,), "Return one True or False per photo"
    assert not got[:3].any(), "A tiny gradient isn't a zero gradient: its sign still says where to go. Compare with exactly 0"
    assert got[3:].all(), "The last two images have a gradient of exactly 0 at every pixel"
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
    seen = []
    noisy_votes(lambda x: (seen.append(x.clone()), scores_fn(x))[1], image, 0.1, 64, t.Generator().manual_seed(0))
    noise = t.cat(seen) - image
    assert abs(noise.std().item() - 0.1) < 0.01, "Every value of every copy needs its own Gaussian noise with standard deviation `sigma`"
    assert (noise[0] - noise[1]).abs().max() > 0.01, "Every copy needs fresh noise"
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
    # Any other count: at the bound, k or more votes happen with probability alpha (summed by brute force)
    for k, n, alpha in [(240, 256, 0.001), (90, 100, 0.01), (60, 64, 0.05)]:
        name, radius = certify(votes(n1=9, n2=1), votes(n1=k, n4=n - k), 1.0, alpha)
        p = _phi(radius)
        tail = sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(k, n + 1))
        assert name == 1 and abs(tail / alpha - 1) < 0.02, f"{k} of {n} votes, alpha = {alpha}: at your bound, {k} or more votes happen with probability {tail:.2g}"
    # The first votes choose the name, the second ones only measure it
    name, radius = certify(votes(n3=40, n5=24), votes(n3=40, n5=216), 0.25)
    assert name != 5, "The first set of votes chooses the name. Using the second set for both favours a lucky name"
    assert (name, radius) == (None, 0.0), "Name 3 has only 40 of 256 votes, so there is no guarantee: return (None, 0.0)"
    # 140 of 256 is a majority in the sample, but the bound is below 1/2
    assert certify(votes(n0=64), votes(n0=140, n1=116), 0.25) == (None, 0.0), "If the lower bound isn't above 1/2, return (None, 0.0)"
    assert certify(votes(n0=64), votes(n1=256), 0.25) == (None, 0.0), "The candidate got no votes in the second set: return (None, 0.0)"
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
    batches = []
    attack_the_vote(lambda x: (batches.append(x.detach().clone()), scores_fn(x))[1], images, names, eps, 0.5, t.Generator().manual_seed(0), draws=4, steps=3)
    noise = [b - b.mean() for b in batches if len(b) == 8]
    assert len(noise) >= 3, "Each of the 2 images should be scored as `draws` = 4 noisy copies, 8 in all"
    assert (noise[0] - noise[1]).abs().max() > 0.1, "Draw fresh noise every time the scores are asked for"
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
    before = clean.clone()
    got = change_in_patches(clean, changed)
    assert t.equal(clean, before), "Don't change `clean` in place"
    assert got.shape == (2, 3), f"Return one number per state and photo, shape (2, 3), not {tuple(got.shape)}"
    assert got.max() < 10, "Leave out token 0, the class token"
    expected = t.tensor([[0.5, 0.0, 0.0], [0.0, 0.25, 0.0]])
    assert t.allclose(got, expected, atol=1e-5), f"Expected {expected.tolist()}, got {got.tolist()}. Divide each patch's change by the length of that patch's clean state, then average over patches"
    print("All tests in `test_change_in_patches` passed!")


def test_match_length(match_length: Callable):
    gen = t.Generator().manual_seed(0)
    other, own = t.randn(3, 5, 8, generator=gen), 7 * t.rand(3, 5, 1, generator=gen) * t.randn(3, 5, 8, generator=gen)
    before = other.clone()
    got = match_length(other, own)
    assert t.equal(other, before), "Don't change `other` in place"
    assert got.shape == other.shape, f"Expected shape {tuple(other.shape)}, got {tuple(got.shape)}"
    assert t.allclose(got.norm(dim=-1), own.norm(dim=-1), rtol=1e-4), "Every token should end up with the length of `own` at that token, one factor per token"
    assert (F.cosine_similarity(got, other, dim=-1) > 0.9999).all(), "Only the length should change: every token keeps the direction of `other`"
    other[0, 0] = 0
    assert match_length(other, own).isfinite().all(), "A token without any change has length 0. Keep the division from giving nan, for example with `.clamp_min(1e-9)`"
    print("All tests in `test_match_length` passed!")
