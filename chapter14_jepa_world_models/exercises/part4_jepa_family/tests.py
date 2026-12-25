"""Tests for 14.4 The JEPA Family.

Every test takes the learner's function (or class) and checks it against an independent oracle: a loop written out by
hand, a small worked example or a mathematical identity. They run on a CPU in seconds and never download anything.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F


def passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: one predictive core
# ---------------------------------------------------------------------------------------------------------------------


def test_ema_update(fn: Callable):
    teacher = [t.tensor([2.0, 4.0], requires_grad=True)]
    student = [t.tensor([6.0, 0.0], requires_grad=True)]
    fn(teacher, student, 0.75)
    t.testing.assert_close(teacher[0], t.tensor([3.0, 3.0]))
    assert teacher[0].grad_fn is None, "The update is a parameter update, not part of the gradient graph"
    fn(teacher, student, 0.0)
    t.testing.assert_close(teacher[0], student[0])
    before = teacher[0].detach().clone()
    student[0].data += 5
    fn(teacher, student, 1.0)
    t.testing.assert_close(teacher[0].detach(), before)
    passed("test_ema_update")


def test_collapse_statistics(fn: Callable):
    variance, rank = fn(np.ones((8, 3)) * 7)
    np.testing.assert_allclose(variance, 0)
    assert rank == 0, "A constant (collapsed) embedding has effective rank 0, even when it isn't the zero vector"
    x = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    variance, rank = fn(x)
    np.testing.assert_allclose(variance, [0.5, 0.5])
    assert abs(rank - 2) < 1e-10, f"Two equally spread directions have effective rank 2, got {rank}"
    passed("test_collapse_statistics")


def _identity_model(d: int) -> nn.Linear:
    layer = nn.Linear(d, d, bias=False)
    with t.no_grad():
        layer.weight.copy_(t.eye(d))
    return layer


def test_jepa_core(core_class: Callable):
    t.manual_seed(0)
    # the loss kinds, against numbers worked out by hand
    p, q = t.tensor([[1.0, 0.0], [0.0, 2.0]]), t.tensor([[0.0, 3.0], [0.0, 1.0]])  # differences (1, -3) and (0, 1): L1 and L2 differ
    for kind, expected in (("l1", 1.25), ("l2", 2.75), ("cos", 0.5)):
        core = core_class(_identity_model(2), _identity_model(2), teacher="ema", loss=kind)
        got = core.distance(p, q).item()
        assert abs(got - expected) < 1e-6, f'loss="{kind}": expected {expected}, got {got}'
    try:
        core_class(_identity_model(2), _identity_model(2), loss="huber").distance(p, q)
    except ValueError:
        pass
    else:
        raise AssertionError('An unknown loss name must raise a ValueError')
    # frozen teacher: it is the module you hand in, it never takes a gradient and an update changes nothing
    pretrained = nn.Linear(3, 3)
    snapshot = [x.detach().clone() for x in pretrained.parameters()]
    encoder = nn.Linear(3, 3)
    core = core_class(encoder, nn.Linear(3, 3), teacher="frozen", loss="l2", momentum=0.5, teacher_encoder=pretrained)
    assert all(not x.requires_grad for x in core.teacher.parameters()), "A frozen teacher's parameters must not require gradients"
    x = t.randn(4, 3)
    out = core.target(x)
    assert not out.requires_grad, "The target of an EMA or frozen teacher must carry no gradient"
    (core.distance(core.predictor(encoder(x)), out)).backward()
    assert all(p.grad is None for p in core.teacher.parameters()), "No gradient may reach a frozen teacher"
    with t.no_grad():
        for p_ in encoder.parameters():
            p_.add_(1.0)
    core.update_teacher()
    for before, after in zip(snapshot, core.teacher.parameters()):
        t.testing.assert_close(before, after.detach(), msg="update_teacher must not change a frozen teacher")
    # EMA: a copy of the encoder at the start, moving by the momentum, and momentum 1 is a no-op
    encoder = nn.Linear(3, 3)
    core = core_class(encoder, nn.Linear(3, 3), teacher="ema", loss="l2", momentum=0.9)
    assert core.teacher is not encoder and all(not x.requires_grad for x in core.teacher.parameters()), "The EMA teacher must be its own copy, without gradients"
    t.testing.assert_close(core.teacher.weight, encoder.weight)
    start = core.teacher.weight.detach().clone()
    with t.no_grad():
        encoder.weight.add_(1.0)
    core.update_teacher()
    t.testing.assert_close(core.teacher.weight.detach(), 0.9 * start + 0.1 * encoder.weight.detach())
    core.momentum = 1.0
    before = core.teacher.weight.detach().clone()
    with t.no_grad():
        encoder.weight.add_(3.0)
    core.update_teacher()
    t.testing.assert_close(core.teacher.weight.detach(), before, msg="EMA with momentum 1 must be a no-op")
    # shared target: the "teacher" is the encoder itself and the gradient flows through it
    encoder = nn.Linear(3, 3)
    core = core_class(encoder, nn.Linear(3, 3), teacher="shared", loss="l2")
    assert core.teacher is encoder, 'teacher="shared" means the target is computed by the context encoder itself'
    out = core.target(x)
    assert out.requires_grad, 'With teacher="shared" the target keeps its gradient'
    core.distance(core.predictor(encoder(x)), out).backward()
    core.update_teacher()  # must not fail or change anything
    passed("test_jepa_core")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: time and sound
# ---------------------------------------------------------------------------------------------------------------------


def test_random_patch_masks(fn: Callable):
    gen = t.Generator().manual_seed(0)
    visible, hidden = fn(64, 10, 3, gen)
    assert visible.shape == (64, 3) and hidden.shape == (64, 7), f"Expected (64, 3) and (64, 7), got {tuple(visible.shape)} and {tuple(hidden.shape)}"
    for v, h in zip(visible, hidden):
        assert len(set(v.tolist()) & set(h.tolist())) == 0, "A patch can't be both visible and hidden"
        assert sorted(v.tolist() + h.tolist()) == list(range(10)), "Visible and hidden patches together must be all 10 patches, each once"
        assert v.tolist() == sorted(v.tolist()) and h.tolist() == sorted(h.tolist()), "Indices should be sorted"
    assert len({tuple(v.tolist()) for v in visible}) > 20, "Each series should get its own random mask"
    counts = t.bincount(visible.flatten(), minlength=10).float() / 64
    assert counts.min() > 0.15 and counts.max() < 0.45, f"Every patch should be visible about 30% of the time, got {counts.tolist()}"
    passed("test_random_patch_masks")


def test_time_views(fn: Callable):
    f1, p1, a1 = t.tensor([2.0, 5.0]), t.tensor([0.0, 1.0]), t.tensor([1.0, 0.5])
    f2, p2, a2 = t.tensor([12.0, 20.0]), t.tensor([0.5, 2.0]), t.tensor([0.4, 0.8])
    out = fn(f1, p1, a1, f2, p2, a2)
    assert out.shape == (2, 10, 16), f"Expected (2, 10, 16), got {tuple(out.shape)}"
    for i in range(2):
        for k in range(160):
            time = k / 160
            expected = a1[i] * math.sin(2 * math.pi * f1[i] * time + p1[i]) + a2[i] * math.sin(2 * math.pi * f2[i] * time + p2[i])
            assert abs(out[i, k // 16, k % 16] - expected) < 1e-5, (
                f"Series {i}, sample {k}: expected {float(expected):.4f}, got {float(out[i, k // 16, k % 16]):.4f}. "
                "The series is 160 samples long and lasts one unit of time, so frequencies count cycles per series."
            )
    passed("test_time_views")


class _Stub(nn.Module):
    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn
        self.w = nn.Parameter(t.ones(1))

    def forward(self, *args):
        return self.fn(*args) * self.w


def test_masked_step(fn: Callable):
    t.manual_seed(1)
    patches = t.randn(3, 6, 5) * 2 + 1
    visible = t.tensor([[0, 2], [1, 3], [0, 5]])
    hidden = t.tensor([[1, 3, 4, 5], [0, 2, 4, 5], [1, 2, 3, 4]])
    taught = {"sees": [], "encoded": [], "positions": [], "asked": []}

    class Core(nn.Module):
        """A stand-in core: identity encoder and teacher, a predictor that averages the context, so the loss can be worked out by hand."""

        def __init__(self):
            super().__init__()
            self.encoder = _Stub(lambda x, idx=None: taught["encoded"].append(x.detach().clone()) or taught["positions"].append(idx) or x)
            self.predictor = _Stub(lambda ctx, vis, hid: taught["asked"].append((vis, hid)) or ctx.mean(1, keepdim=True).expand(-1, hid.shape[1], -1))
            self.teacher = nn.Identity()

        def target(self, x):
            taught["sees"].append(x.clone())
            with t.no_grad():
                return self.teacher(x)

        def distance(self, prediction, target):
            return 3 * (prediction - target).abs().mean()  # deliberately unusual: the step must use the core's own distance

    core = Core()
    loss = fn(core, patches, visible, hidden)
    context = t.stack([patches[i, visible[i]] for i in range(3)])
    target = t.stack([F.layer_norm(patches[i, hidden[i]], (5,)) for i in range(3)])
    expected = 3 * (context.mean(1, keepdim=True) - target).abs().mean()
    assert abs(loss.item() - expected.item()) < 1e-5, (
        f"Expected {expected.item():.4f}, got {loss.item():.4f}. "
        "The student gets only the visible patches; by default the teacher sees the whole input, the target (the hidden patches' latents) is layer-normalised, and the loss is `core.distance`, whatever the core chose."
    )
    assert t.equal(taught["encoded"][-1], context), "The context encoder must be given the visible patches only, gathered with `visible`"
    assert taught["positions"][-1] is not None and t.equal(taught["positions"][-1], visible), "Tell the encoder which positions its patches came from: `core.encoder(patches, visible)`"
    assert t.equal(taught["asked"][-1][0], visible) and t.equal(taught["asked"][-1][1], hidden), "The predictor is told the visible positions and asked for the hidden ones"
    assert t.equal(taught["sees"][-1], patches), 'With teacher_sees="all" the teacher must be given the whole, unmasked input'
    loss.backward()
    assert core.predictor.w.grad is not None, "The gradient must reach the predictor"
    assert core.encoder.w.grad is not None and core.encoder.w.grad.abs().sum() > 0, "The gradient must reach the context encoder through the prediction (don't detach the context)"
    # the other contract: the teacher sees only what the student sees (hidden patches blanked out)
    loss_visible = fn(core, patches, visible, hidden, teacher_sees="visible")
    seen = taught["sees"][-1]
    for i in range(3):
        assert t.equal(seen[i, visible[i]], patches[i, visible[i]]), 'With teacher_sees="visible" the visible patches must be unchanged'
        assert seen[i, hidden[i]].abs().sum() == 0, 'With teacher_sees="visible" the hidden patches must be zeroed before the teacher reads them'
    assert abs(loss_visible.item() - 3 * context.mean(1, keepdim=True).expand(-1, 4, -1).abs().mean().item()) < 1e-5, "Blanked patches carry no signal: the target is zero, and the loss is the distance of the prediction from zero"
    passed("test_masked_step")


def test_log_mel_patches(fn: Callable, bank: t.Tensor):
    n_fft, hop = 512, 250
    time = np.arange(8000) / 8000
    wave = t.tensor(np.stack([np.sin(2 * np.pi * 440 * time), 0.5 * np.sin(2 * np.pi * 1200 * time) + 0.3 * np.sin(2 * np.pi * 300 * time)]), dtype=t.float32)
    out = fn(wave, bank)
    assert out.shape == (2, 64, 16), f"Expected (2, 64, 16): 8 x 8 patches of 4 mel bands x 4 frames, got {tuple(out.shape)}"
    # independent oracle in numpy: reflect-padded frames, Hann window, power, mel filters, log, per-clip standardisation
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    padded = np.pad(wave.numpy(), ((0, 0), (n_fft // 2, n_fft // 2)), mode="reflect")
    expected = []
    for clip in padded:
        frames = np.stack([clip[i * hop : i * hop + n_fft] * window for i in range(32)])
        power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2  # (frames, bins)
        mel = np.log(bank.numpy() @ power.T + 1e-3)  # (mel, frames)
        mel = (mel - mel.mean()) / (mel.std(ddof=1) + 1e-5)
        expected.append(mel.reshape(8, 4, 8, 4).transpose(0, 2, 1, 3).reshape(64, 16))
    np.testing.assert_allclose(out.numpy(), np.stack(expected), atol=2e-3, err_msg="Compare with: window, |STFT|^2, mel filters, log(x + 1e-3), standardise each clip, then cut into 4 x 4 patches (mel bands vary slowest)")
    passed("test_log_mel_patches")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: motion and content
# ---------------------------------------------------------------------------------------------------------------------


def test_motion_content_views(fn: Callable, render_digits: Callable):
    digits = t.rand(2, 28, 28)
    start, velocity = t.tensor([[20.0, 30.0], [40.0, 25.0]]), t.tensor([[3.0, -2.0], [-4.0, 1.5]])
    frames = fn(digits, start, velocity)
    assert frames.shape == (2, 2, 1, 64, 64), f"Expected (clips, 2 frames, 1, 64, 64), got {tuple(frames.shape)}"
    t.testing.assert_close(frames[:, 0], render_digits(digits, start), msg="Frame 0 shows the digit at `start`")
    t.testing.assert_close(frames[:, 1], render_digits(digits, start + velocity), msg="Frame 1 shows the same digit at `start + velocity`")
    # the swap: content from one clip and motion from another
    swapped = fn(digits[:1], start[:1], velocity[1:])
    t.testing.assert_close(swapped[:, 1], render_digits(digits[:1], start[:1] + velocity[1:]))
    passed("test_motion_content_views")


def test_two_digit_clip(fn: Callable, motion_content_views: Callable):
    digits_a, digits_b = t.rand(2, 28, 28), t.rand(2, 28, 28)
    start_a, start_b = t.tensor([[18.0, 32.0]] * 2), t.tensor([[46.0, 32.0]] * 2)
    velocity_a, velocity_b = t.tensor([[0.0, -4.0], [1.0, 2.0]]), t.tensor([[0.0, 4.0], [-3.0, 0.5]])
    clips = fn(digits_a, digits_b, start_a, start_b, velocity_a, velocity_b)
    assert clips.shape == (2, 2, 1, 64, 64), f"Expected (clips, 2 frames, 1, 64, 64), got {tuple(clips.shape)}"
    only_a = motion_content_views(digits_a, start_a, velocity_a)
    only_b = motion_content_views(digits_b, start_b, velocity_b)
    t.testing.assert_close(clips, (only_a + only_b).clamp(0, 1), msg="Each digit moves with its own velocity: the clip is the two single-digit clips combined")
    assert (clips[:, 1] - clips[:, 0]).abs().sum() > 0, "The digits must move between the frames"
    big = fn(t.ones(1, 28, 28), t.ones(1, 28, 28), start_a[:1], start_a[:1], velocity_a[:1], velocity_a[:1])
    assert big.max() <= 1.0 + 1e-6, "Where the digits overlap the picture must stay within [0, 1]"
    passed("test_two_digit_clip")


def test_one_frame_guess(fn: Callable):
    pictures = t.zeros(4, 1, 64, 64)
    pictures[0, 0, 10:20, 10:20] = pictures[0, 0, 40:50, 40:50] = 1  # top left and bottom right: A (left) is up, B is down
    pictures[1, 0, 40:50, 10:20] = pictures[1, 0, 10:20, 40:50] = 1  # bottom left and top right
    pictures[2, 0, 5:12, 5:12] = 0.5
    pictures[3, 0, 5:12, 50:60] = 0.5
    out = fn(pictures)
    assert out.shape == (4,), f"One guess per picture: expected shape (4,), got {tuple(out.shape)}"
    assert out.tolist() == [1, -1, 1, -1], f'+1 means "A up, B down" (left digit high, right digit low), -1 the opposite; got {out.tolist()} for [left high right low, left low right high, only top left, only top right]'
    passed("test_one_frame_guess")


def test_ablate_motion(fn: Callable):
    frames = t.rand(3, 2, 1, 8, 8)
    out = fn(frames)
    assert out.shape == frames.shape
    t.testing.assert_close(out[:, 1], frames[:, 0], msg="Every frame must become a copy of the first")
    t.testing.assert_close(out[:, 0], frames[:, 0])
    assert not t.equal(frames[:, 1], frames[:, 0]) and frames.shape == (3, 2, 1, 8, 8), "Don't change the input in place"
    passed("test_ablate_motion")


def test_warp(fn: Callable):
    image = t.zeros(1, 1, 6, 8)  # six rows, eight columns: height and width differ on purpose
    image[0, 0, 3, 4] = 1.0  # one bright pixel at (row 3, column 4)
    flow = t.zeros(1, 2, 6, 8)
    flow[:, 0] = 2.0  # sample two pixels to the right of each output pixel, flow[:, 0] is x
    out = fn(image, flow)
    assert out.shape == image.shape
    assert out[0, 0, 3, 2] > 0.99 and out.sum() < 1.01, "Output pixel (3, 2) looks 2 pixels right, at (3, 4), and sees the bright pixel"
    flow = t.zeros(1, 2, 6, 8)
    flow[:, 1] = -1.0  # y: sample one pixel up
    out = fn(image, flow)
    assert out[0, 0, 4, 4] > 0.99, "flow[:, 1] is the vertical displacement: output (4, 4) looks one row up, at (3, 4)"
    t.testing.assert_close(fn(image, t.zeros(1, 2, 6, 8)), image, atol=1e-5, rtol=0, msg="Zero flow must return the image")
    flow = t.full((1, 2, 6, 8), 0.5)
    out = fn(image, flow)
    assert abs(out.sum().item() - 1.0) < 0.3 and out[0, 0, 3, 4] < 0.9, "Half-pixel flows interpolate between pixels (bilinear sampling)"
    flow = t.zeros(1, 2, 6, 8, requires_grad=True)
    fn(image, flow)[0, 0, 3, 3].backward()  # the pixel just left of the bright one
    assert flow.grad is not None and flow.grad.abs().sum() > 0, "The photometric loss trains the flow through the warp: the sampling position must stay in the graph (don't detach the flow)"
    # two points with different flows in one picture: each pixel follows its own displacement
    image = t.zeros(1, 1, 6, 8)
    image[0, 0, 1, 1] = image[0, 0, 4, 6] = 1.0
    flow = t.zeros(1, 2, 6, 8)
    flow[0, 1, :, :4], flow[0, 1, :, 4:] = 1.0, -1.0  # left half looks one row down, right half one row up
    out = fn(image, flow)
    assert out[0, 0, 0, 1] > 0.99 and out[0, 0, 5, 6] > 0.99, "Every pixel is sampled with its own flow vector: opposite motions in one picture must both survive (don't average the flow)"
    flow = t.zeros(1, 2, 6, 8, requires_grad=True)
    fn(image, flow)[0, 0, 0, 1].backward()  # the pixel just above a bright one
    assert flow.grad[0, 1].abs().sum() > 0, "The vertical displacement must stay in the graph too"
    passed("test_warp")


def test_vicreg_loss(fn: Callable):
    t.manual_seed(0)
    z = t.randn(256, 16)
    same = fn(z, z).item()
    other = fn(z, t.randn(256, 16)).item()
    assert other > same + 1.0, "Two unrelated batches must cost more than a batch paired with itself (the invariance term)"
    collapsed = fn(t.ones(256, 16) * 0.3, t.ones(256, 16) * 0.3).item()
    assert collapsed > 10 * max(same, 0.1), f"Identical constant embeddings match perfectly but must be punished by the variance term (got {collapsed:.2f} against {same:.2f})"
    low_rank = t.randn(256, 1) @ t.ones(1, 16)
    assert fn(low_rank, low_rank).item() > same + 5.0, "Fully correlated dimensions must be punished by the covariance term"
    # hand-worked: two points in two dimensions
    a = t.tensor([[1.0, 0.0], [-1.0, 0.0]])
    b = t.tensor([[0.0, 1.0], [0.0, -1.0]])
    expected = 25 * 1.0 + 25 * 2 * (0.0 + 0.99) / 2 + 0.0  # invariance 1; each side has one dimension with std 1.41 (no penalty) and one with std 0.01 (penalty 0.99)
    got = fn(a, b).item()
    assert abs(got - expected) < 1e-2, f"Expected {expected:.4f} (25 x invariance + 25 x variance + 1 x covariance), got {got:.4f}"
    passed("test_vicreg_loss")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: across modalities
# ---------------------------------------------------------------------------------------------------------------------


def test_visual_language_views(fn: Callable):
    tokens = t.arange(6 * 2 * 3, dtype=t.float32).view(6, 2, 3)
    captions = t.stack([t.full((5, 4), float(i)) + 0.01 * t.arange(5)[:, None] for i in range(6)])  # captions[i, c] encodes photo i and caption c
    gen = t.Generator().manual_seed(0)
    index = t.tensor([4, 1, 1, 5])
    image_tokens, target = fn(tokens, captions, index, gen)
    t.testing.assert_close(image_tokens, tokens[index])
    assert target.shape == (4, 4)
    assert t.equal(t.round(target[:, 0]), index.float()), "Each target must be a caption of the same photo as the image tokens"
    seen = set()
    for _ in range(30):
        _, target = fn(tokens, captions, t.tensor([2] * 8), gen)
        seen |= set(t.round((target[:, 0] - 2) * 100).long().tolist())
    assert len(seen) >= 4, "Each call should draw a random one of the five captions"
    passed("test_visual_language_views")


def test_infonce_loss(fn: Callable):
    p = t.tensor([[1.0, 0.0], [0.0, 1.0]])
    good = fn(p, p).item()
    bad = fn(p, p.flip(0)).item()
    assert good < 0.01 and bad > 5, f"Matching pairs should cost almost nothing and swapped pairs a lot, got {good:.3f} and {bad:.3f}"
    # worked by hand: logits = p q^T / tau after normalising
    q = t.tensor([[1.0, 1.0], [1.0, 0.0], [0.2, 1.0]])
    p2 = t.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tau = 0.5
    sim = F.normalize(p2, dim=-1) @ F.normalize(q, dim=-1).T / tau
    expected = (F.cross_entropy(sim, t.arange(3)) + F.cross_entropy(sim.T, t.arange(3))) / 2
    got = fn(p2, q, tau)
    assert abs(got.item() - expected.item()) < 1e-5, f"Expected the mean of the image-to-text and text-to-image cross-entropies, {expected.item():.4f}; got {got.item():.4f}"
    asymmetric = fn(t.tensor([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]]), t.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]))
    assert t.isfinite(asymmetric), "A loss with three pairs must be finite"
    predicted, target = p2.clone().requires_grad_(True), q.clone().requires_grad_(True)
    fn(predicted, target, tau).backward()
    assert predicted.grad is not None and predicted.grad.abs().sum() > 0, "The gradient must reach the predictions"
    assert target.grad is not None and target.grad.abs().sum() > 0, "The targets pass through a trainable layer in this lesson, so don't detach them"
    passed("test_infonce_loss")


def test_retrieval_accuracy(fn: Callable):
    predicted = t.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    candidates = t.tensor([[0.0, 2.0], [1.0, 0.1], [-0.2, 0.0], [0.9, 0.0]])
    owner = t.tensor([5, 5, 7, 9])  # candidate j is a caption of photo owner[j]
    truth = t.tensor([5, 5, 7])
    # cosine similarity: query 0 -> candidate 3 (owner 9) or 1 (owner 5): the closest direction is candidate 1 (cos 0.995) vs 3 (cos 1.0)
    top1 = fn(predicted, candidates, owner, truth)
    assert abs(top1 - 2 / 3) < 1e-6, f"Expected 2/3 of the queries to retrieve a caption of their own photo, got {top1}"
    top2 = fn(predicted, candidates, owner, truth, k=2)
    assert abs(top2 - 1.0) < 1e-6, f"With k=2 every query finds one of its own photo's captions, got {top2}"
    scaled = fn(predicted * 5, candidates * 0.1, owner, truth)
    assert abs(scaled - top1) < 1e-6, "Retrieval must use cosine similarity, so rescaling the embeddings changes nothing"
    passed("test_retrieval_accuracy")


def test_text_views(fn: Callable):
    pairs = [("A line containing the word \"cat\"", "cat"), ("A line that ends with a digit", r"\d$")]
    prompts, codes = fn(pairs, 2, "<p>")
    assert prompts == ['A line containing the word "cat" =><p><p>', "A line that ends with a digit =><p><p>"], f"Got {prompts}"
    assert codes == ["cat", r"\d$"], f"The code view is the bare regular expression, got {codes}"
    prompts, _ = fn(pairs, 0, "<p>")
    assert prompts[0].endswith("=>"), "With no predictor tokens the text view ends at the arrow"
    passed("test_text_views")


def test_last_token_embedding(fn: Callable):
    hidden = t.arange(3 * 5 * 2, dtype=t.float32).view(3, 5, 2)
    mask = t.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
    out = fn(hidden, mask)
    t.testing.assert_close(out, t.stack([hidden[0, 4], hidden[1, 1], hidden[2, 0]]))
    passed("test_last_token_embedding")


def test_llm_jepa_loss(fn: Callable):
    lm = t.tensor(2.0)
    text = t.tensor([[1.0, 0.0], [3.0, 4.0]])
    code = t.tensor([[2.0, 0.0], [0.0, 1.0]])  # cosines 1 and 0.8
    got = fn(lm, text, code, 0.5).item()
    assert abs(got - (2.0 + 0.5 * 0.1)) < 1e-6, f"Expected 2 + 0.5 x mean(1 - cos) = 2.05, got {got}"
    assert abs(fn(lm, text, code, 0.0).item() - 2.0) < 1e-7, "With weight 0 the loss is the language-model loss alone"
    scaled = fn(lm, text * 7, code * 0.1, 0.5).item()
    assert abs(scaled - got) < 1e-6, "The JEPA term is a cosine distance: it ignores the length of the embeddings"
    text, code, lm = text.clone().requires_grad_(True), code.clone().requires_grad_(True), lm.clone().requires_grad_(True)
    fn(lm, text, code, 1.0).backward()
    assert lm.grad is not None and abs(lm.grad.item() - 1) < 1e-6, "The next-token loss is trained as it is: don't detach it or rescale it"
    assert text.grad is not None and text.grad.abs().sum() > 0, "The gradient must flow into the text embedding (and, in training, into the model)"
    assert code.grad is not None and code.grad.abs().sum() > 0, "No stop-gradient here: the code embedding comes from the same model and is trained too"
    passed("test_llm_jepa_loss")


# ---------------------------------------------------------------------------------------------------------------------
# Part 5: the same probes for all
# ---------------------------------------------------------------------------------------------------------------------


def test_fit_affine(fn: Callable):
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.c_[2 * x[:, 0] - x[:, 1] + 3, x[:, 1] - 4]
    w = fn(x, y, 0.0)
    assert w.shape == (3, 2), f"Expected weights of shape (inputs + 1, outputs) = (3, 2), got {w.shape}"
    np.testing.assert_allclose(w, [[2, 0], [-1, 1], [3, -4]], atol=1e-8)
    big = np.random.default_rng(0).normal(size=(50, 3))
    target = big @ np.array([[1.0], [2.0], [-1.0]]) + 5
    w0, w1 = fn(big, target, 0.0), fn(big, target, 10.0)
    assert np.linalg.norm(w1[:3]) < 0.9 * np.linalg.norm(w0[:3]), "A larger ridge must shrink the weights"
    assert abs(w1[3, 0] - 5) < 1.0, "The bias must not be penalised: a shifted target keeps its intercept"
    passed("test_fit_affine")


def test_normalized_probe_error(fn: Callable):
    truth = np.array([[-1.0, -2.0], [1.0, 2.0]])
    np.testing.assert_allclose(fn(np.zeros_like(truth), truth), [1, 1])
    np.testing.assert_allclose(fn(truth, truth), [0, 0])
    np.testing.assert_allclose(fn(truth + 1.0, truth), [1, 0.25])
    try:
        fn(np.ones((3, 1)), np.ones((3, 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("A factor that never varies can't be probed: raise a ValueError")
    passed("test_normalized_probe_error")


def test_paired_difference(fn: Callable):
    rng = np.random.default_rng(1)
    b = rng.uniform(0, 10, 400)  # examples that differ a lot from each other
    a = b + 0.5  # but one encoder is better by exactly 0.5 on every one of them
    mean, low, high = fn(a, b)
    assert abs(mean - 0.5) < 1e-9, f"The first number is the mean of a minus b; expected 0.5, got {mean}"
    assert 0.5 - 1e-9 <= low <= high <= 0.5 + 1e-9, f"Resample the examples, the same ones for both encoders: a constant difference of 0.5 has the interval (0.5, 0.5), got ({low}, {high})"
    a2, b2 = rng.normal(1.0, 1.0, 500), rng.normal(0.0, 1.0, 500)
    mean, low, high = fn(a2, b2)
    assert low < mean < high, "The mean lies inside its interval"
    assert abs(mean - (a2 - b2).mean()) < 1e-9
    standard_error = (a2 - b2).std() / np.sqrt(500)
    assert 3.0 * standard_error < high - low < 5.0 * standard_error, f"A 95% interval is about 3.9 standard errors wide ({3.92 * standard_error:.3f} here); got {high - low:.3f}"
    flipped = fn(b2, a2)
    assert abs(flipped[0] + mean) < 1e-9, "The sign: a minus b, so swapping the arguments swaps the sign"
    passed("test_paired_difference")
