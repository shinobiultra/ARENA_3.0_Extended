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
    # latents usually have shape (batch, tokens, d): the cosine is taken along d, the last dimension
    p3, q3 = t.randn(2, 3, 4), t.randn(2, 3, 4)
    got = core_class(_identity_model(4), _identity_model(4), loss="cos").distance(p3, q3).item()
    want = (1 - F.cosine_similarity(p3, q3, dim=-1)).mean().item()
    assert abs(got - want) < 1e-6, f'loss="cos" on (batch, tokens, d): expected {want:.4f}, got {got:.4f}. Compare the vectors along the last dimension'

    class TwoInputs(nn.Module):
        def forward(self, x, positions):
            return x + positions

    core = core_class(TwoInputs(), _identity_model(2), teacher="ema")
    x2, positions = t.randn(3, 2), t.randn(3, 2)
    t.testing.assert_close(core.target(x2, positions), x2 + positions, msg="target(*inputs) must pass every argument on to the teacher")
    try:
        core_class(_identity_model(2), _identity_model(2), loss="huber").distance(p, q)
    except ValueError:
        pass
    else:
        raise AssertionError('An unknown loss name must raise a ValueError')
    try:
        core_class(_identity_model(2), _identity_model(2), teacher="momentum")
    except ValueError:
        pass
    else:
        raise AssertionError("An unknown teacher name must raise a ValueError")
    # a frozen teacher with no module handed in is a frozen *copy* of the encoder
    encoder = nn.Linear(3, 3)
    core = core_class(encoder, nn.Linear(3, 3), teacher="frozen")
    assert core.teacher is not encoder, 'teacher="frozen" without a teacher_encoder must freeze a copy of the encoder, not the encoder itself'
    assert all(p.requires_grad for p in encoder.parameters()), "Freezing the teacher must not freeze the context encoder"
    t.testing.assert_close(core.teacher.weight, encoder.weight)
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
    with t.no_grad():
        core.teacher.weight.add_(1.0)
    x = t.randn(4, 3)
    t.testing.assert_close(core.target(x), core.teacher(x), msg="The target comes from the teacher, not from the context encoder")
    with t.no_grad():
        core.teacher.weight.sub_(1.0)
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
    if t.cuda.is_available():  # the training loops hand in a CUDA generator
        fn(4, 10, 3, t.Generator("cuda"))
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
    again, _ = fn(64, 10, 3, gen)
    assert not t.equal(again, visible), "Each call must draw new masks from the generator: don't re-seed it"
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
    on_meta = fn(*[x.to("meta") for x in (f1, p1, a1, f2, p2, a2)])  # stands in for a GPU: everything you create must be on the factors' device
    assert on_meta.device.type == "meta", "Build the times on the device of the factors (`device=freq1.device`)"
    passed("test_time_views")


class _Stub(nn.Module):
    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn
        self.w = nn.Parameter(t.ones(1))

    def forward(self, *args):
        return self.fn(*args) * self.w


def test_crossed_errors(fn: Callable):
    encoders = {"a": [1.0, 3.0], "b": [10.0]}  # stand-ins: an "encoder" is just a number here
    test_sets = {"x": ("px", {"freq1": 100.0, "freq2": 200.0}), "y": ("py", {"freq1": 300.0, "freq2": 400.0})}
    out = fn(encoders, test_sets, lambda encoder, patches, frequency: encoder + frequency + (0.5 if patches == "py" else 0.0))
    want = {
        group: {"x: slow error": m + 100, "x: fast error": m + 200, "y: slow error": m + 300.5, "y: fast error": m + 400.5}
        for group, m in [("a", 2.0), ("b", 10.0)]
    }
    assert out == want, f"Expected {want}, got {out}. Average over the encoders of a group; each test set brings its own patches and its own factors"
    passed("test_crossed_errors")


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
            self.predictor = _Stub(lambda ctx, vis, hid: taught["asked"].append((vis, hid)) or ctx.mean(1, keepdim=True)[..., :3] + hid[..., None])
            self.teacher = _Stub(lambda x, idx=None: x.flip(-1)[..., :3])  # latents are not the raw patches, nor as wide

        def target(self, x, idx=None):
            taught["sees"].append(x.clone())
            taught["told"] = idx
            with t.no_grad():
                return self.teacher(x)

        def distance(self, prediction, target):
            return 3 * (prediction - target).abs().mean()  # deliberately unusual: the step must use the core's own distance

    core = Core()
    loss = fn(core, patches, visible, hidden)
    context = t.stack([patches[i, visible[i]] for i in range(3)])
    target = t.stack([F.layer_norm(patches[i, hidden[i]].flip(-1)[..., :3], (3,)) for i in range(3)])
    guess = context.mean(1, keepdim=True)[..., :3] + hidden[..., None]
    expected = 3 * (guess - target).abs().mean()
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
    assert abs(loss_visible.item() - 3 * guess.abs().mean().item()) < 1e-5, "Blanked patches carry no signal: the target is zero, and the loss is the distance of the prediction from zero"
    # the paper's contract: the teacher reads the hidden patches only, and is told their positions
    loss_hidden = fn(core, patches, visible, hidden, teacher_sees="hidden")
    alone = t.stack([patches[i, hidden[i]] for i in range(3)])
    assert t.equal(taught["sees"][-1], alone), 'With teacher_sees="hidden" the teacher must be given the hidden patches only, gathered with `hidden`'
    assert taught["told"] is not None and t.equal(taught["told"], hidden), 'Tell the teacher which positions they came from: `core.target(patches, hidden)`'
    assert abs(loss_hidden.item() - loss.item()) < 1e-5, "This stand-in teacher works patch by patch, so the targets are the same as when it reads everything"
    # a shared teacher: the target carries a gradient, and the step must let it through
    core.target = lambda x, idx=None: core.teacher(x)
    core.teacher.w.grad = None
    fn(core, patches, visible, hidden).backward()
    assert core.teacher.w.grad is not None and core.teacher.w.grad.abs().sum() > 0, "Don't detach the target yourself: whether it carries a gradient is `core.target`'s decision"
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


def test_one_frame_guess(fn: Callable):
    pictures = t.zeros(4, 1, 64, 64)
    # two blobs, one in each half, at different heights: +1 where the left one is higher, -1 where the right one is
    for i, (left_row, right_row) in enumerate([(10, 40), (40, 10), (18, 34), (50, 30)]):
        pictures[i, 0, left_row : left_row + 10, 10:20] = 1
        pictures[i, 0, right_row : right_row + 10, 44:54] = 1
    out = fn(pictures)
    assert out.shape == (4,), f"One guess per picture: expected shape (4,), got {tuple(out.shape)}"
    assert out.tolist() == [1, -1, 1, -1], f'+1 means "A up, B down" (the left digit is higher than the right one), -1 the opposite; got {out.tolist()} where the answer is [1, -1, 1, -1]'
    passed("test_one_frame_guess")


def test_pixel_reading(fn: Callable):
    generator = t.Generator().manual_seed(0)
    picture = t.zeros(6, 1, 64, 64)
    picture[:, 0, 2:20, 3:14] = t.rand(6, 18, 11, generator=generator)  # the leftmost digit, near the top so that rolling up wraps round
    others = t.zeros_like(picture)
    others[:, 0, 30:60, 24:60] = 1.0  # much more ink elsewhere, moving the opposite way
    truth = t.tensor([-4.0, 4.0, -4.0, -4.0, 4.0, 4.0])
    elsewhere = [-4, -4, 4, 4, -4, 4]  # chosen independently: the other digit says nothing about the leftmost one
    second = t.stack([t.roll(picture[i], int(v), dims=1) + t.roll(others[i], w, dims=1) for i, (v, w) in enumerate(zip(truth, elsewhere))])
    out = fn(t.stack([picture + others, second], 1))
    assert out.shape == (6,), f"One velocity per clip: expected shape (6,), got {tuple(out.shape)}"
    assert out.tolist() == truth.tolist(), f"Return -4.0 where the leftmost digit moved up and +4.0 where it moved down; got {out.tolist()}, expected {truth.tolist()}"
    passed("test_pixel_reading")


def test_column_velocities(fn: Callable):
    generator = t.Generator().manual_seed(0)
    picture = t.zeros(8, 1, 64, 64)
    for left in [3, 27, 50]:
        picture[:, 0, 2:20, left : left + 10] = t.rand(8, 18, 10, generator=generator)
    truth = t.tensor([[a, b, c] for a in (-4.0, 4.0) for b in (-4.0, 4.0) for c in (-4.0, 4.0)])  # all eight patterns
    second = picture.clone()
    for i in range(8):
        for column, (left, right) in enumerate([(0, 16), (25, 39), (48, 64)]):
            second[i, 0, :, left:right] = t.roll(picture[i, 0, :, left:right], int(truth[i, column]), dims=0)
    out = fn(t.stack([picture, second], 1))
    assert out.shape == (8, 3), f"One velocity per clip and digit: expected shape (8, 3), got {tuple(out.shape)}"
    assert t.equal(out, truth), f"Each column has its own velocity, -4.0 up and +4.0 down, left to right; got {out.tolist()}"
    passed("test_column_velocities")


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
    pair = t.zeros(2, 1, 6, 8)
    pair[:, 0, 3, 4] = 1.0
    flows = t.zeros(2, 2, 6, 8)
    flows[0, 0], flows[1, 0] = 2.0, -2.0
    out = fn(pair, flows)
    assert out[0, 0, 3, 2] > 0.99 and out[1, 0, 3, 6] > 0.99, "Every picture of a batch is warped by its own flow"
    far = t.full((1, 2, 6, 8), 20.0)  # every pixel looks outside the image
    assert fn(t.ones(1, 1, 6, 8), far).abs().sum() == 0, 'Pixels that look outside the image are zero: use padding_mode="zeros"'
    passed("test_warp")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: across modalities
# ---------------------------------------------------------------------------------------------------------------------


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
    assert 3.6 * standard_error < high - low < 4.3 * standard_error, f"A 95% interval is about 3.9 standard errors wide ({3.92 * standard_error:.3f} here); got {high - low:.3f}"
    flipped = fn(b2, a2)
    assert abs(flipped[0] + mean) < 1e-9, "The sign: a minus b, so swapping the arguments swaps the sign"
    passed("test_paired_difference")


def test_latent_map(fn: Callable):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(500, 3)) * np.array([5.0, 2.0, 0.5])
    points -= points.mean(0)
    points = np.linalg.qr(points)[0] * np.linalg.norm(points, axis=0)  # exactly uncorrelated columns, spreads 5 > 2 > 0.5
    rotation = np.linalg.qr(rng.normal(size=(6, 6)))[0][:, :3]
    features = points @ rotation.T + 7.0  # three directions hidden in six coordinates, away from the origin
    coords, shares = fn(features)
    assert coords.shape == (500, 2) and shares.shape == (2,), f"Expected coordinates (500, 2) and two shares, got {coords.shape} and {shares.shape}"
    np.testing.assert_allclose(np.abs(coords), np.abs(points[:, :2]), atol=1e-6, err_msg="The coordinates are the projections of the *centred* features on the two directions of largest variance, largest first")
    variance = (points**2).sum(0)
    np.testing.assert_allclose(shares, variance[:2] / variance.sum(), atol=1e-6, err_msg="A share is the variance along that direction divided by the total variance (squared singular values)")
    np.testing.assert_allclose(coords.mean(0), 0.0, atol=1e-6, err_msg="Keep the signs of the coordinates: centred features have coordinates of both signs, with mean zero")
    passed("test_latent_map")


def test_fit_linear_map(fn: Callable):
    # one feature x = (-1, 1) repeated, target 3x + 5: the slope is 3 / (1 + ridge) whatever n is, and the intercept is not shrunk
    for n in [2, 40]:
        x = t.tensor([[-1.0], [1.0]], dtype=t.float64).repeat(n // 2, 1)
        predict = fn(x, 3 * x + 5, 0.5)
        out = predict(t.tensor([[0.0], [2.0]], dtype=t.float64))
        assert out.shape == (2, 1), f"The returned function must map (m, d) to (m, k), got {tuple(out.shape)}"
        assert t.allclose(out, t.tensor([[5.0], [9.0]], dtype=t.float64)), f"With ridge 0.5 the slope is 3 / 1.5 = 2 and the intercept stays 5 (penalty ridge * n on the weights only); got {out.flatten().tolist()}"
    # features away from the origin, several outputs: ridge 0 recovers an exact linear map
    generator = t.Generator().manual_seed(0)
    x = t.randn(50, 4, generator=generator, dtype=t.float64) + 3
    w = t.randn(4, 3, generator=generator, dtype=t.float64)
    predict = fn(x, x @ w - 2, 0.0)
    new = t.randn(7, 4, generator=generator, dtype=t.float64)
    assert t.allclose(predict(new), new @ w - 2), "With no penalty an exactly linear target must be recovered, also on new points: centre with the *training* means"
    # two uncorrelated features: the penalty belongs on the diagonal only, so the unused feature keeps weight 0
    x = t.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=t.float64)
    out = fn(x, 3 * x[:, :1], 0.5)(t.tensor([[0.0, 1.0]], dtype=t.float64))
    assert t.allclose(out, t.zeros_like(out)), f"Add ridge * n times the identity matrix to X^T X, not ridge * n to every entry; got {out.item():.3f} for the unused feature"
    passed("test_fit_linear_map")
