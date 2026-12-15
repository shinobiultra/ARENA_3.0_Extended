"""Tests for [15.1] LoRA and DoRA from Scratch.

Every test takes the learner's own function or class. Oracles are hand-worked matrices, algebraic identities and
a tiny randomly initialised GPT-Neo (so no test needs a model download).
"""

import re
from contextlib import contextmanager
from typing import Callable

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPTNeoConfig, GPTNeoForCausalLM


@contextmanager
def raises(error, match=None):
    """Like pytest.raises, without needing pytest in the learner's environment."""
    try:
        yield
    except error as e:
        if match is not None and not re.search(match, str(e)):
            raise AssertionError(f"expected the error message to match {match!r}, got {str(e)!r}") from e
    else:
        raise AssertionError(f"expected {error.__name__}")


def tiny_gpt_neo(seed: int = 0) -> GPTNeoForCausalLM:
    """A 2-layer GPT-Neo with the real module names (`attn.attention.q_proj` and so on) and random weights."""
    t.manual_seed(seed)
    config = GPTNeoConfig(
        vocab_size=40, hidden_size=16, num_layers=2, num_heads=2, max_position_embeddings=16,
        attention_types=[[["global", "local"], 1]], window_size=4, intermediate_size=32,
    )
    return GPTNeoForCausalLM(config).eval()


def tiny_data(n: int = 12, length: int = 6, seed: int = 0) -> dict:
    """Random token prompts with a made-up label token each: enough to see a model fit them."""
    g = t.Generator().manual_seed(seed)
    ids = t.randint(0, 40, (n, length), generator=g)
    return {
        "input_ids": ids,
        "attention_mask": t.ones(n, length, dtype=t.long),
        "position_ids": t.arange(length).expand(n, -1).contiguous(),
        "labels": t.randint(0, 40, (n,), generator=g),
    }


def logits_of(model, data: dict) -> t.Tensor:
    with t.no_grad():
        return model(input_ids=data["input_ids"], attention_mask=data["attention_mask"], position_ids=data["position_ids"]).logits


# --- Part 1 ----------------------------------------------------------------------------------------------------


def test_lora_delta(lora_delta: Callable):
    a, b = t.tensor([[1.0, 2.0]]), t.tensor([[3.0], [4.0]])
    delta = lora_delta(a, b, 2.0)
    expected = t.tensor([[6.0, 12.0], [8.0, 16.0]])  # alpha / rank = 2, B @ A = [[3, 6], [4, 8]]
    assert delta.shape == (2, 2) and t.allclose(delta, expected), (
        f"A rank-1 fixture has every number visible: expected {expected.tolist()}, got {delta.tolist()}. "
        "Is it (alpha / rank) * B @ A, with B of shape (out, rank) and A of shape (rank, in)?"
    )
    a2 = t.tensor([[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]])
    b2 = t.tensor([[2.0, 0.0], [0.0, -1.0], [1.0, 1.0], [-2.0, 0.5]])
    delta2 = lora_delta(a2, b2, 4.0)
    assert delta2.shape == (4, 3) and t.allclose(delta2, 2.0 * (b2 @ a2)), "With rank 2 and alpha 4 the scale is 2."
    assert t.linalg.matrix_rank(delta2) <= 2, "A rank-2 adapter can't make an update of rank more than 2."
    assert t.allclose(lora_delta(a2, b2, 8.0), 2 * delta2), "Doubling alpha doubles the update."
    with raises(ValueError):
        lora_delta(t.ones(2), b, 2.0)
    print("All tests in `test_lora_delta` passed!")


def _linear(seed: int = 0, inf: int = 5, out: int = 3, bias: bool = False) -> nn.Linear:
    t.manual_seed(seed)
    return nn.Linear(inf, out, bias=bias)


def test_lora_linear(LoRALinear: type):
    base = _linear()
    x = t.randn(4, 5, generator=t.Generator().manual_seed(1))
    layer = LoRALinear(base, 2, 8.0)
    assert t.equal(layer(x), base(x)), "At initialisation B is zero, so the adapted layer must equal the base layer exactly."
    assert not base.weight.requires_grad, "The base weight is frozen."
    trainable = {name for name, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}, f"Only A and B should train, found {sorted(trainable)}. Call them lora_A and lora_B."
    assert layer.lora_A.shape == (2, 5) and layer.lora_B.shape == (3, 2), "A is (rank, in) and B is (out, rank)."
    assert layer.lora_A.abs().sum() > 0, "A starts Gaussian, not zero (with B zero, a zero A could never learn)."
    assert layer.lora_B.abs().sum() == 0, "B starts at zero."
    # Gradients at initialisation: B gets a gradient, A gets none (it is multiplied by B = 0).
    layer(x).square().sum().backward()
    assert layer.lora_B.grad is not None and layer.lora_B.grad.abs().sum() > 0, "B must receive a gradient at initialisation."
    assert layer.lora_A.grad is None or layer.lora_A.grad.abs().sum() == 0, "A's gradient is zero while B is zero."
    assert base.weight.grad is None, "No gradient may reach the frozen base weight."
    # Once B is not zero, the layer adds (alpha / r) B A x, and merging gives the same outputs.
    g = t.Generator().manual_seed(2)
    with t.no_grad():
        layer.lora_B.copy_(t.randn(3, 2, generator=g))
    expected = x @ (base.weight + (8.0 / 2) * layer.lora_B @ layer.lora_A).T
    t.testing.assert_close(layer(x), expected, atol=1e-5, rtol=1e-5)
    merged = layer.merged_weight()
    t.testing.assert_close(x @ merged.T, layer(x), atol=1e-5, rtol=1e-5)
    assert merged.shape == base.weight.shape and not t.allclose(merged, base.weight), "merged_weight returns W + (alpha / r) B A."
    before = base.weight.clone()
    layer.merged_weight()
    assert t.equal(base.weight, before), "merged_weight must not change the frozen base weight."
    biased = LoRALinear(_linear(bias=True), 2, 8.0)
    assert t.allclose(biased(x), biased.base(x)), "A base layer with a bias keeps its bias."
    print("All tests in `test_lora_linear` passed!")


# --- Part 2 ----------------------------------------------------------------------------------------------------


def test_apply_lora_and_count(apply_lora: Callable, count_trainable: Callable, LoRALinear: type):
    model = tiny_gpt_neo()
    data = tiny_data()
    before = logits_of(model, data)
    full = sum(p.numel() for p in model.parameters())
    assert count_trainable(model) == full, "A fresh model trains every parameter."
    apply_lora(model, ("q_proj", "v_proj"), 2, 4.0)
    layers = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    assert sorted(n.split(".")[-1] for n in layers) == ["q_proj", "q_proj", "v_proj", "v_proj"], (
        f"Two layers times two targets should be adapted; found {sorted(layers)}."
    )
    assert not isinstance(model.transformer.h[0].attn.attention.k_proj, LoRALinear), "k_proj was not a target."
    expected = 2 * 2 * (2 * 16 + 16 * 2)  # layers x targets x (A + B)
    assert count_trainable(model) == expected, f"Expected {expected} trainable parameters, got {count_trainable(model)}."
    for name, p in model.named_parameters():
        assert p.requires_grad == (name.endswith("lora_A") or name.endswith("lora_B")), f"{name}: only the adapters train; embeddings, MLPs and the rest are frozen."
    t.testing.assert_close(logits_of(model, data), before, atol=1e-6, rtol=0)
    print("All tests in `test_apply_lora_and_count` passed!")


def test_merge_all(apply_lora: Callable, merge_all: Callable, LoRALinear: type):
    model = tiny_gpt_neo()
    data = tiny_data()
    apply_lora(model, ("q_proj", "v_proj"), 2, 4.0)
    g = t.Generator().manual_seed(5)
    with t.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.copy_(t.randn_like(m.lora_B, generator=g) * 0.5)
    unmerged = logits_of(model, data)
    reference = tiny_gpt_neo()
    assert not t.allclose(unmerged, logits_of(reference, data), atol=1e-3), "The adapters should change the logits before merging."
    merge_all(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules()), "After merging, no adapter layers remain."
    assert isinstance(model.transformer.h[1].attn.attention.v_proj, nn.Linear), "Merged layers are plain nn.Linear layers again."
    t.testing.assert_close(logits_of(model, data), unmerged, atol=1e-5, rtol=0)
    print("All tests in `test_merge_all` passed!")


def test_train_adapter(train_adapter: Callable, apply_lora: Callable):
    data = tiny_data()

    def build():
        model = tiny_gpt_neo()
        t.manual_seed(7)
        apply_lora(model, ("q_proj", "v_proj"), 2, 4.0)
        return model

    # The oracle: the loop we specified (AdamW, no weight decay, batches from `t.randint` with a seeded generator).
    expected_model = build()
    g = t.Generator().manual_seed(3)
    opt = t.optim.AdamW([p for p in expected_model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    expected_losses = []
    for _ in range(5):
        idx = t.randint(len(data["labels"]), (4,), generator=g)
        logits = expected_model(
            input_ids=data["input_ids"][idx], attention_mask=data["attention_mask"][idx], position_ids=data["position_ids"][idx]
        ).logits[:, -1]
        loss = F.cross_entropy(logits, data["labels"][idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        expected_losses.append(loss.item())

    model = build()
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    probes = []
    losses, probe_values = train_adapter(model, data, 5, 1e-2, batch_size=4, seed=3, probe=lambda m: probes.append(1) or len(probes), probe_every=2)
    assert len(losses) == 5, "Return one loss per step."
    for n, p in model.named_parameters():
        if n in frozen_before:
            assert t.equal(p, frozen_before[n]), f"{n}: a frozen weight changed. Train only the parameters with requires_grad."
    assert [s for s, _ in probe_values] == [0, 2, 4], f"Probe before training (step 0) and every `probe_every` steps; got steps {[s for s, _ in probe_values]}."
    assert [v for _, v in probe_values] == [1, 2, 3], "Each probe value is what `probe(model)` returned."
    for (n, p), (_, q) in zip(model.named_parameters(), expected_model.named_parameters()):
        t.testing.assert_close(p, q, atol=1e-6, rtol=1e-5, msg=lambda m: f"{n}: {m}\nThe loop should use AdamW with weight_decay=0, zero the gradients each step and draw each batch with t.randint(n, (batch_size,), generator=g).")
    t.testing.assert_close(t.tensor(losses), t.tensor(expected_losses), atol=1e-5, rtol=1e-5)
    # And it learns: more steps on the same twelve prompts push the loss down (a little: only the adapters can move).
    long_model = build()
    long_losses, _ = train_adapter(long_model, data, 60, 3e-2, batch_size=12, seed=0)
    assert sum(long_losses[-5:]) / 5 < 0.97 * sum(long_losses[:5]) / 5, "The loss should fall when you fit twelve prompts for 60 steps."
    print("All tests in `test_train_adapter` passed!")


# --- Part 3 ----------------------------------------------------------------------------------------------------


def test_dora_recompose_weight(dora_recompose_weight: Callable):
    w = t.tensor([[3.0, 4.0], [0.0, 2.0]])
    zero = t.zeros(2, 2)
    out = dora_recompose_weight(w, zero, t.tensor([10.0, 5.0]))
    assert t.allclose(out, t.tensor([[6.0, 8.0], [0.0, 5.0]])), f"With no update each row keeps its direction and takes the magnitude: got {out.tolist()}."
    # A nonzero update changes the direction but the row lengths are exactly the requested magnitudes.
    delta = t.tensor([[1.0, -4.0], [4.0, 0.0]])
    out = dora_recompose_weight(w, delta, t.tensor([7.0, 3.0]))
    assert t.allclose(out.norm(dim=-1), t.tensor([7.0, 3.0]), atol=1e-6), (
        "The recomposed rows must have exactly the learned magnitudes, whatever the update did to their lengths."
    )
    direction = (w + delta) / (w + delta).norm(dim=-1, keepdim=True)
    assert t.allclose(out / out.norm(dim=-1, keepdim=True), direction, atol=1e-6), "The direction is (W + delta) normalised row by row."
    with raises(ValueError):
        dora_recompose_weight(w, delta, t.ones(3))
    print("All tests in `test_dora_recompose_weight` passed!")


def test_dora_linear(DoRALinear: type, LoRALinear: type):
    base = _linear()
    x = t.randn(4, 5, generator=t.Generator().manual_seed(1))
    layer = DoRALinear(base, 2, 8.0)
    t.testing.assert_close(layer(x), base(x), atol=1e-6, rtol=1e-6)
    assert t.allclose(layer.magnitude, base.weight.norm(dim=-1)), "The magnitude starts as the base weight's row norms, one per output unit."
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {"lora_A", "lora_B", "magnitude"}, "A, B and the magnitude train; the base does not."
    with t.no_grad():
        layer.lora_B.copy_(t.randn(3, 2, generator=t.Generator().manual_seed(2)))
        layer.magnitude.mul_(2.0)
    merged = layer.merged_weight()
    assert t.allclose(merged.norm(dim=-1), layer.magnitude, atol=1e-5), "The merged weight's row norms are the magnitudes."
    t.testing.assert_close(layer(x), x @ merged.T, atol=1e-5, rtol=1e-5)

    def reference(lora_a, lora_b, magnitude):  # m * (W + (alpha / r) B A), each row rescaled to unit length first
        v = base.weight.detach() + (8.0 / 2) * (lora_b @ lora_a)
        return magnitude[:, None] * v / v.norm(dim=-1, keepdim=True)

    t.testing.assert_close(merged, reference(layer.lora_A, layer.lora_B, layer.magnitude), atol=1e-5, rtol=1e-5,
                           msg="Scale the update by alpha / r before recomposing: the direction comes from W + (alpha / r) B A.")
    leaves = [p.detach().clone().requires_grad_(True) for p in (layer.lora_A, layer.lora_B, layer.magnitude)]
    (x @ reference(*leaves).T).pow(2).sum().backward()
    layer.zero_grad()
    out = layer(x)
    assert out.requires_grad, "The output must stay connected to A, B and the magnitude: don't detach the recomposed weight."
    out.pow(2).sum().backward()
    for name, ours, ref in zip(("lora_A", "lora_B", "magnitude"), (layer.lora_A.grad, layer.lora_B.grad, layer.magnitude.grad), leaves):
        assert ours is not None and t.allclose(ours, ref.grad, atol=1e-4, rtol=1e-4), (
            f"The gradient reaching {name} is wrong: the forward pass must compute with the recomposed weight, "
            "with nothing in it detached (neither W + delta nor its row norms)."
        )
    plain = LoRALinear(base, 2, 8.0)
    with t.no_grad():
        plain.lora_A.copy_(layer.lora_A)
        plain.lora_B.copy_(layer.lora_B)
    assert not t.allclose(plain(x), layer(x), atol=1e-3), "DoRA with doubled magnitudes is not the same layer as LoRA."
    print("All tests in `test_dora_linear` passed!")


def test_magnitude_direction_change(magnitude_direction_change: Callable):
    w0 = t.tensor([[3.0, 4.0], [0.0, 2.0]])
    dm, dd = magnitude_direction_change(w0, 2 * w0)
    assert abs(float(dm) - 3.5) < 1e-6 and abs(float(dd)) < 1e-6, (
        f"Doubling every row changes the magnitudes (by 5 and 2, mean 3.5) and no direction; got dM={float(dm):.4f}, dD={float(dd):.4f}."
    )
    rotated = t.tensor([[-4.0, 3.0], [2.0, 0.0]])  # each row turned by 90 degrees, same length
    dm, dd = magnitude_direction_change(w0, rotated)
    assert abs(float(dm)) < 1e-6 and abs(float(dd) - 1.0) < 1e-6, (
        f"Turning every row by 90 degrees keeps lengths and has cosine 0, so dD is 1; got dM={float(dm):.4f}, dD={float(dd):.4f}."
    )
    dm, dd = magnitude_direction_change(w0, 0.5 * w0)
    assert abs(float(dm) - 1.75) < 1e-6, "dM is a mean of absolute differences (a shrink counts as much as a growth)."
    print("All tests in `test_magnitude_direction_change` passed!")


# --- Part 4 ----------------------------------------------------------------------------------------------------


def test_update_spectrum_and_effective_rank(update_spectrum: Callable, effective_rank: Callable):
    delta = t.diag(t.tensor([3.0, 4.0, 0.0]))
    s = update_spectrum(delta)
    assert s.shape == (3,) and t.allclose(s, t.tensor([4.0, 3.0, 0.0], dtype=s.dtype)), "update_spectrum returns the singular values, largest first."
    assert abs(float(effective_rank(t.tensor([2.0, 2.0, 2.0, 2.0], dtype=t.float64))) - 4.0) < 1e-9, "Four equal directions give an effective rank of 4."
    assert abs(float(effective_rank(t.tensor([5.0, 0.0, 0.0], dtype=t.float64))) - 1.0) < 1e-9, "One direction gives an effective rank of 1."
    # Weights are squared singular values: the spectrum [3, 4] has p = [9, 16] / 25.
    p = t.tensor([9.0, 16.0], dtype=t.float64) / 25
    expected = float(t.exp(-(p * p.log()).sum()))
    assert abs(float(effective_rank(t.tensor([3.0, 4.0], dtype=t.float64))) - expected) < 1e-9, "Use the squared singular values, normalised to sum to 1."
    assert abs(float(effective_rank(t.tensor([4.0, 3.0, 0.0], dtype=t.float64))) - expected) < 1e-9, "Zero singular values must not produce NaN."
    print("All tests in `test_update_spectrum_and_effective_rank` passed!")


def test_subspace_overlap(subspace_overlap: Callable):
    eye = t.eye(6, dtype=t.float64)
    same = eye[:, :3]
    assert abs(float(subspace_overlap(same, same)) - 1.0) < 1e-9, "A subspace overlaps itself completely."
    assert abs(float(subspace_overlap(eye[:, :3], eye[:, 3:])) ) < 1e-9, "Orthogonal subspaces have no overlap."
    assert abs(float(subspace_overlap(eye[:, :3], eye[:, 2:5])) - 1 / 3) < 1e-9, "One shared direction out of three is 1/3."
    # Rotating the basis inside the same subspace changes nothing.
    q, _ = t.linalg.qr(t.randn(3, 3, dtype=t.float64, generator=t.Generator().manual_seed(0)))
    assert abs(float(subspace_overlap(same, same @ q)) - 1.0) < 1e-9, "The overlap depends on the subspace, not on which basis spans it."
    # Different sizes: a line inside a plane overlaps it fully (normalise by the smaller dimension).
    assert abs(float(subspace_overlap(eye[:, :1], eye[:, :3])) - 1.0) < 1e-9, "Divide by the smaller of the two dimensions."
    print("All tests in `test_subspace_overlap` passed!")


def test_intruder_dimensions(intruder_dimensions: Callable):
    d = 8
    w0 = t.diag(t.tensor([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=t.float64))
    assert intruder_dimensions(w0, w0, 4, 0.5) == 0, "An unchanged weight has no intruders."
    # Scaling the whole weight changes no singular vector.
    assert intruder_dimensions(w0, 3 * w0, 4, 0.5) == 0, "Scaling a weight does not move its singular vectors."
    # A small rotation of the top two directions keeps them close to the pretrained ones.
    c, s = 0.99, (1 - 0.99**2) ** 0.5
    rot = t.eye(d, dtype=t.float64)
    rot[:2, :2] = t.tensor([[c, -s], [s, c]], dtype=t.float64)
    assert intruder_dimensions(w0, rot @ w0, 4, 0.5) == 0, "A small rotation is not an intruder at tau=0.5."
    # A new strong direction that is not a pretrained singular direction: u = (e5 + e6 + e7 + e8) / 2 with singular value 20.
    # Its cosine with each pretrained singular vector is 0.5 (at most), so it is an intruder for tau = 0.6 but not for tau = 0.4.
    u = t.zeros(d, dtype=t.float64)
    u[4:] = 0.5
    v = t.zeros(d, dtype=t.float64)
    v[4:] = 0.5
    w = w0 + 20.0 * t.outer(u, v)
    assert intruder_dimensions(w0, w, 4, 0.6) >= 1, "A strong new direction in the top-k should count as an intruder."
    assert intruder_dimensions(w0, w, 4, 0.4) == 0, "The same direction is not an intruder when tau is below its largest cosine."
    # Only the top k singular vectors of the tuned weight count: the new direction is in the top 1.
    assert intruder_dimensions(w0, w, 1, 0.6) == 1, "With k=1 the new direction (singular value about 20) is the only one examined."
    assert intruder_dimensions(w0, w0 + 1e-3 * t.outer(u, v), 4, 0.6) == 0, "A tiny new direction is not in the top k."
    print("All tests in `test_intruder_dimensions` passed!")


def test_random_update_like(random_update_like: Callable):
    delta = t.arange(12, dtype=t.float64).reshape(4, 3)
    g = t.Generator().manual_seed(0)
    out = random_update_like(delta, 2, g)
    assert out.shape == delta.shape, "Same shape as the update it stands in for."
    assert abs(float(out.norm()) - float(delta.norm())) < 1e-9, "Same Frobenius norm as the learned update."
    assert t.linalg.matrix_rank(out) == 2, "Rank exactly r (two random factors of rank r), not full rank."
    other = random_update_like(delta, 2, g)
    assert not t.allclose(out, other), "Each call draws a new random update."
    assert t.linalg.matrix_rank(random_update_like(delta, 1, t.Generator().manual_seed(1))) == 1, "Rank 1 for r = 1."
    print("All tests in `test_random_update_like` passed!")
