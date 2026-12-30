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
from torch.utils.flop_counter import FlopCounterMode
from transformers import GPTNeoConfig, GPTNeoForCausalLM


@contextmanager
def raises(error, match=None):
    """Like pytest.raises, without needing pytest in the learner's environment."""
    try:
        yield
    except error as e:
        if match is not None and not re.search(match, str(e)):
            raise AssertionError(f"expected the error message to match {match!r}, got {str(e)!r}") from e
    except Exception as e:
        raise AssertionError(f"This input should give a {error.__name__} with a clear message. It gave {type(e).__name__}: {e}") from e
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


def padded_data(n: int = 6, length: int = 7, seed: int = 1) -> dict:
    """Random prompts of different lengths, padded on the left, as the reviews are."""
    data = tiny_data(n, length, seed)
    real = t.arange(length) >= t.arange(n)[:, None] % 4  # row i has i % 4 padding tokens in front
    mask = real.long()
    return {**data, "attention_mask": mask, "real": real, "position_ids": (mask.cumsum(-1) - 1).clamp(min=0), "y": t.zeros(n), "answer_ids": (3, 4)}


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
    with raises(ValueError):
        lora_delta(a, t.ones(2), 2.0)
    print("All tests in `test_lora_delta` passed!")


def _linear(seed: int = 0, inf: int = 5, out: int = 3, bias: bool = False) -> nn.Linear:
    t.manual_seed(seed)
    return nn.Linear(inf, out, bias=bias)


def _check_input_gradient(layer: nn.Module, x: t.Tensor, weight: t.Tensor, when: str):
    """The gradient that a layer passes back to its input, against the same layer written as one plain matrix."""
    ours, dense = (x.detach().clone().requires_grad_(True) for _ in range(2))
    out = layer(ours)
    assert out.requires_grad, f"{when}, no gradient gets back to the layer's input. Freeze the base layer's parameters, and detach nothing in `forward`."
    out.square().sum().backward()
    (dense @ weight.detach().T).square().sum().backward()
    assert ours.grad is not None and t.allclose(ours.grad, dense.grad, atol=1e-4, rtol=1e-4), (
        f"{when}, the gradient that gets back to the layer's input is wrong. Everything before this layer learns through it. "
        "Freeze the base layer's parameters, and don't detach its output or its input."
    )


def test_lora_linear(LoRALinear: type):
    base = _linear()
    x = t.randn(4, 5, generator=t.Generator().manual_seed(1))
    layer = LoRALinear(base, 2, 8.0)
    assert getattr(layer, "base", None) is base and getattr(layer, "alpha", None) == 8.0, "Keep the wrapped layer as self.base and alpha as self.alpha: later cells use both."
    assert t.equal(layer(x), base(x)), "At initialisation B is zero, so the adapted layer must equal the base layer exactly."
    assert not base.weight.requires_grad, "The base weight is frozen."
    trainable = {name for name, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B"}, f"Only A and B should train, found {sorted(trainable)}. Call them lora_A and lora_B."
    assert layer.lora_A.shape == (2, 5) and layer.lora_B.shape == (3, 2), "A is (rank, in) and B is (out, rank)."
    assert layer.lora_A.abs().sum() > 0, "A starts Gaussian, not zero (with B zero, a zero A could never learn)."
    assert layer.lora_B.abs().sum() == 0, "B starts at zero."
    _check_input_gradient(layer, x, base.weight, "At the start")
    layer.zero_grad()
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
    layer(x).square().sum().backward()
    assert layer.lora_A.grad is not None and layer.lora_A.grad.abs().sum() > 0, "Once B has moved, A must learn too: don't detach it."
    _check_input_gradient(layer, x, base.weight + (8.0 / 2) * layer.lora_B @ layer.lora_A, "Once B isn't zero")
    merged = layer.merged_weight()
    t.testing.assert_close(x @ merged.T, layer(x), atol=1e-5, rtol=1e-5)
    assert merged.shape == base.weight.shape and not t.allclose(merged, base.weight), "merged_weight returns W + (alpha / r) B A."
    before = base.weight.clone()
    layer.merged_weight()
    assert t.equal(base.weight, before), "merged_weight must not change the frozen base weight."
    wide = LoRALinear(nn.Linear(400, 3), 50, 8.0).lora_A.std().item()
    assert abs(wide - 0.05) < 0.005, f"A's entries have standard deviation 1 / sqrt(in_features): 0.05 for 400 inputs, got {wide:.3f}."
    double = LoRALinear(_linear().double(), 2, 8.0)
    assert double.lora_A.dtype == double.lora_B.dtype == t.float64, "A and B take the dtype (and the device) of the base weight."
    biased = LoRALinear(_linear(bias=True), 2, 8.0)
    assert t.allclose(biased(x), biased.base(x)), "A base layer with a bias keeps its bias."
    assert not any(p.requires_grad for p in biased.base.parameters()), "Nothing in the base layer trains, and that includes its bias."
    big, token = LoRALinear(nn.Linear(64, 64, bias=False), 2, 4.0), t.randn(1, 64)
    with FlopCounterMode(display=False) as plain:
        big.base(token)
    with FlopCounterMode(display=False) as adapted:
        big(token)
    assert adapted.get_total_flops() < 1.5 * plain.get_total_flops(), "The forward pass builds the big matrix B @ A. Multiply x by A first, and the result by B."
    print("All tests in `test_lora_linear` passed!")


def test_train_adapter(train_adapter: Callable, LoRALinear: type):
    data = padded_data(12)  # prompts of different lengths, so the positions matter

    def build(seed: int = 0):
        model = tiny_gpt_neo(seed)
        model.requires_grad_(False)
        t.manual_seed(7)
        for block in model.transformer.h:
            block.attn.attention.v_proj = LoRALinear(block.attn.attention.v_proj, 2, 4.0)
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
    state = t.get_rng_state()
    losses = train_adapter(model, data, 5, 1e-2, batch_size=4, seed=3)
    assert t.equal(t.get_rng_state(), state), "Draw the batches from your own generator, t.Generator().manual_seed(seed). Leave the global random state alone."
    assert losses is not None and len(losses) == 5, "Return a list with one loss per step."
    assert all(isinstance(x, float) for x in losses), "Store plain numbers (`loss.item()`), or every step's graph stays in memory."
    for n, p in model.named_parameters():
        if n in frozen_before:
            assert t.equal(p, frozen_before[n]), f"{n}: a frozen weight changed. Train only the parameters with requires_grad."
    advice = (
        "Use AdamW with weight_decay=0, clear the gradients each step, pass position_ids, read the logits at the last position, "
        "and draw each batch with t.randint(n, (batch_size,), generator=g)."
    )
    for (n, p), (_, q) in zip(model.named_parameters(), expected_model.named_parameters()):
        t.testing.assert_close(p, q, atol=1e-6, rtol=1e-5, msg=lambda m: f"{n}: {m}\n{advice}")
    t.testing.assert_close(t.tensor(losses), t.tensor(expected_losses), atol=1e-5, rtol=1e-5)

    class Push(nn.Module):  # not an adapter: a frozen layer plus one trainable vector
        def __init__(self, base):
            super().__init__()
            self.base, self.vector = base, nn.Parameter(t.zeros(base.out_features))

        def forward(self, x):
            return self.base(x) + self.vector

    model = tiny_gpt_neo().requires_grad_(False)
    attention = model.transformer.h[0].attn.attention
    attention.v_proj = push = Push(attention.v_proj)
    reason = "Train every parameter that has requires_grad, whatever it's called. Here it's a single vector named `vector`, and it didn't move."
    try:
        train_adapter(model, data, 2, 1e-2, batch_size=4)
    except ValueError as error:
        raise AssertionError(reason) from error
    assert push.vector.abs().sum() > 0, reason
    print("All tests in `test_train_adapter` passed!")


# --- Part 2 ----------------------------------------------------------------------------------------------------

ALL_MATRICES = [f"transformer.h.{block}.{name}" for block in (0, 1) for name in (
    "attn.attention.q_proj", "attn.attention.k_proj", "attn.attention.v_proj", "attn.attention.out_proj", "mlp.c_fc", "mlp.c_proj")]


def test_apply_lora_and_count(apply_lora: Callable, count_trainable: Callable, LoRALinear: type):
    model = tiny_gpt_neo()
    data = tiny_data()
    before = logits_of(model, data)
    full = sum(p.numel() for p in model.parameters())
    assert count_trainable(model) == full, "A fresh model trains every parameter."
    out = apply_lora(model, ("q_proj", "v_proj"), 2, 4.0)
    assert out is model, "Change the model in place and return it."
    layers = {name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    assert sorted(n.split(".")[-1] for n in layers) == ["q_proj", "q_proj", "v_proj", "v_proj"], (
        f"Two blocks times two targets should be adapted; found {sorted(layers)}."
    )
    expected = 2 * 2 * (2 * 16 + 16 * 2)  # blocks x targets x (A + B)
    assert count_trainable(model) == expected, f"Expected {expected} trainable parameters, got {count_trainable(model)}."
    for name, p in model.named_parameters():
        assert p.requires_grad == name.endswith(("lora_A", "lora_B")), f"{name}: only the adapters train; embeddings, MLPs and the rest are frozen."
    t.testing.assert_close(logits_of(model, data), before, atol=1e-6, rtol=0)
    one = apply_lora(tiny_gpt_neo(), ("v_proj",), 1, 2.0, layers=(1,))
    found = [name for name, m in one.named_modules() if isinstance(m, LoRALinear)]
    assert found == ["transformer.h.1.attn.attention.v_proj"], f"With layers=(1,) only block 1's v_proj is adapted; found {found}."
    mlp = apply_lora(tiny_gpt_neo(), ("c_fc", "c_proj"), 1, 2.0, layers=(0,))
    found = [name for name, m in mlp.named_modules() if isinstance(m, LoRALinear)]
    assert found == ["transformer.h.0.mlp.c_fc", "transformer.h.0.mlp.c_proj"], f"The MLP's matrices can be targets too; found {found}."
    every = tiny_gpt_neo()
    frozen = {name: every.get_submodule(name) for name in ALL_MATRICES}
    apply_lora(every, tuple({name.split(".")[-1] for name in ALL_MATRICES}), 3, 7.0)  # a rank and an alpha that differ from each other and from the ones above
    for name, base in frozen.items():
        layer = every.get_submodule(name)
        assert isinstance(layer, LoRALinear), f"{name} was one of the targets, and it has no adapter."
        assert layer.base is base, f"{name}: wrap the model's own layer."
        assert layer.lora_A.shape == (3, base.in_features) and layer.lora_B.shape == (base.out_features, 3), f"{name}: asked for rank 3, and lora_A has the shape {tuple(layer.lora_A.shape)}. Pass `r` on."
        assert layer.alpha == 7.0, f"{name}: asked for alpha 7, got {layer.alpha}. Pass `alpha` on."

    none = apply_lora(tiny_gpt_neo(), ("v_proj",), 1, 2.0, layers=())
    assert not any(isinstance(m, LoRALinear) for m in none.modules()), "`layers=()` names no block, so nothing is adapted. Only None means all blocks."

    class Doubled(LoRALinear):
        pass

    other = apply_lora(tiny_gpt_neo(), ("v_proj",), 1, 2.0, adapter=Doubled)
    assert sum(isinstance(m, Doubled) for m in other.modules()) == 2, "Wrap the layers with the class passed as `adapter`."
    print("All tests in `test_apply_lora_and_count` passed!")


def test_merge_all(apply_lora: Callable, merge_all: Callable, LoRALinear: type):
    model = tiny_gpt_neo()
    data = tiny_data()
    apply_lora(model, tuple({name.split(".")[-1] for name in ALL_MATRICES}), 3, 7.0)
    g = t.Generator().manual_seed(5)
    with t.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.copy_(t.randn_like(m.lora_B, generator=g) * 0.5)
    unmerged = logits_of(model, data)
    reference = tiny_gpt_neo()
    assert not t.allclose(unmerged, logits_of(reference, data), atol=1e-3), "The adapters should change the logits before merging."
    frozen = {name: (m.base.weight, m.base.weight.clone()) for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    out = merge_all(model)
    assert out is model, "Return the model."
    for name, (weight, before) in frozen.items():
        assert t.equal(weight, before), f"{name}: put the merged weight into a new tensor. Other models may share the frozen one."
    left = [name for name, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert not left, f"After merging, no adapter layers remain. These are still there: {left}."
    assert not any(p.requires_grad for p in model.parameters()), "Merged layers are frozen, like the rest of the model."
    assert isinstance(model.transformer.h[1].attn.attention.v_proj, nn.Linear), "Merged layers are plain nn.Linear layers again."
    assert isinstance(model.transformer.h[1].mlp.c_fc, nn.Linear) and model.transformer.h[1].mlp.c_fc.bias is not None, "c_fc has a bias, and merging must keep it."
    t.testing.assert_close(logits_of(model, data), unmerged, atol=1e-5, rtol=0)

    class Doubled(LoRALinear):
        def merged_weight(self):
            return 2 * super().merged_weight()

    doubled = apply_lora(tiny_gpt_neo(), ("v_proj",), 1, 2.0, adapter=Doubled)
    expected = {name: 2 * m.base.weight for name, m in doubled.named_modules() if isinstance(m, Doubled)}
    merge_all(doubled)
    for name, weight in expected.items():
        assert t.allclose(doubled.get_submodule(name).weight, weight, atol=1e-6), (
            f"{name}: ask each layer for its merged_weight() instead of adding the update yourself. DoRA will override that method, and merge_all must follow."
        )
    print("All tests in `test_merge_all` passed!")


# --- Part 3 ----------------------------------------------------------------------------------------------------


def test_dora_recompose_weight(dora_recompose_weight: Callable):
    w = t.tensor([[3.0, 4.0], [0.0, 2.0]])
    zero = t.zeros(2, 2)
    out = dora_recompose_weight(w, zero, t.tensor([10.0, 5.0]))
    assert t.allclose(out, t.tensor([[6.0, 8.0], [0.0, 5.0]])), f"With no update each row keeps its direction and takes the magnitude: got {out.tolist()}."
    out = dora_recompose_weight(w, zero, t.tensor([10.0, -5.0]))
    assert t.allclose(out, t.tensor([[6.0, 8.0], [0.0, -5.0]])), "Multiply by the magnitude as it is. If training makes one negative, its row points the other way."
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
    shape = getattr(getattr(layer, "magnitude", None), "shape", None)
    assert shape == (3,), f"Keep one length per row in `self.magnitude`, as a vector of shape (out,). Here that's (3,), and yours is {shape if shape is None else tuple(shape)}."
    t.testing.assert_close(layer(x), base(x), atol=1e-6, rtol=1e-6, msg="At the start DoRA does what the base layer does. That takes lengths that start as the row lengths of the base weight, and B = 0.")
    assert t.allclose(layer.magnitude, base.weight.norm(dim=-1)), "The magnitude starts as the base weight's row norms, one per output unit."
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {"lora_A", "lora_B", "magnitude"}, "A, B and the magnitude train; the base does not."
    with t.no_grad():
        layer.lora_B.copy_(t.randn(3, 2, generator=t.Generator().manual_seed(2)))
        layer.magnitude.mul_(t.tensor([2.0, -2.0, 2.0]))  # training can take a magnitude below zero
    merged = layer.merged_weight()
    assert t.allclose(merged.norm(dim=-1), layer.magnitude.abs(), atol=1e-5), "The merged weight's row norms are the magnitudes, up to their sign."
    t.testing.assert_close(layer(x), x @ merged.T, atol=1e-5, rtol=1e-5, msg="The forward pass has to compute with merged_weight(). The one inherited from LoRALinear knows nothing about the lengths.")

    class Doubled(DoRALinear):
        def merged_weight(self):
            return 2 * super().merged_weight()

    t.testing.assert_close(Doubled(base, 2, 8.0)(x), 2 * base(x), atol=1e-5, rtol=1e-5,
                           msg="`forward` has to call self.merged_weight() instead of building the matrix again. A later cell overrides that one method, and `forward` must follow.")

    def reference(lora_a, lora_b, magnitude):  # m * (W + (alpha / r) B A), each row rescaled to unit length first
        v = base.weight.detach() + (8.0 / 2) * (lora_b @ lora_a)
        return magnitude[:, None] * v / v.norm(dim=-1, keepdim=True)

    unsigned = reference(layer.lora_A, layer.lora_B, layer.magnitude.abs())
    assert not ((layer.magnitude < 0).any() and t.allclose(merged, unsigned, atol=1e-5)), "Keep the sign of the magnitude: a negative one flips its row."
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
    _check_input_gradient(layer, x, reference(layer.lora_A, layer.lora_B, layer.magnitude), "After some training")
    with_bias = _linear(bias=True)
    t.testing.assert_close(DoRALinear(with_bias, 2, 8.0)(x), with_bias(x), atol=1e-6, rtol=1e-6, msg="A base layer with a bias keeps its bias.")
    plain = LoRALinear(base, 2, 8.0)
    with t.no_grad():
        plain.lora_A.copy_(layer.lora_A)
        plain.lora_B.copy_(layer.lora_B)
    assert not t.allclose(plain(x), layer(x), atol=1e-3), "DoRA with doubled magnitudes is not the same layer as LoRA."
    print("All tests in `test_dora_linear` passed!")


# --- Part 4 ----------------------------------------------------------------------------------------------------


def test_split_update(split_update: Callable):
    delta = t.tensor([[0.0, 3.0], [0.0, 4.0], [0.0, 0.0]])  # one pair: reads the second input, writes (3, 4, 0)
    pieces = split_update(delta)
    assert pieces.size.shape == (2,), "A (3, 2) matrix has two pieces."
    assert t.allclose(pieces.size, t.tensor([5.0, 0.0]), atol=1e-5), f"The sizes are 5 and 0, largest first; got {pieces.size.tolist()}."
    assert pieces.write.shape == (3, 2) and pieces.read.shape == (2, 2), "`write` holds one column per piece (out, n), `read` one row per piece (n, in)."
    assert t.allclose(pieces.write[:, 0].abs(), t.tensor([0.6, 0.8, 0.0]), atol=1e-5), "The first piece writes along (0.6, 0.8, 0), up to its sign."
    assert t.allclose(pieces.read[0].abs(), t.tensor([0.0, 1.0]), atol=1e-5), "The first piece reads the second input."
    w = t.randn(5, 5, generator=t.Generator().manual_seed(0))
    p = split_update(w)
    again = sum(p.size[i] * t.outer(p.write[:, i], p.read[i]) for i in range(5))
    t.testing.assert_close(again, w, atol=1e-4, rtol=1e-4, msg="Adding up size * outer(write[:, i], read[i]) over all pieces must give the matrix back.")
    assert (p.size.diff() <= 1e-6).all(), "Largest piece first."
    p = split_update(w[:2])
    assert p.write.shape == (2, 2) and p.size.shape == (2,) and p.read.shape == (2, 5), "A (2, 5) matrix has min(2, 5) = 2 pieces."
    print("All tests in `test_split_update` passed!")


def test_effective_rank(effective_rank: Callable):
    value = lambda *sizes: float(effective_rank(t.tensor(sizes, dtype=t.float64)))
    assert abs(value(2, 2, 2, 2) - 4) < 1e-6, "Four pieces of the same size count as 4."
    assert abs(value(5, 0, 0) - 1) < 1e-6, "One piece counts as 1, and sizes of zero must not give NaN."
    p = t.tensor([9.0, 16.0], dtype=t.float64) / 25
    assert abs(value(4, 3) - float(t.exp(-(p * p.log()).sum()))) < 1e-6, "Turn the *squared* sizes into shares that sum to 1, then take exp(entropy)."
    assert abs(value(8, 6) - value(4, 3)) < 1e-6, "Doubling a matrix doesn't change how many directions it uses."
    print("All tests in `test_effective_rank` passed!")


def test_add_pieces(add_pieces: Callable, split_update: Callable):
    w = t.randn(6, 4, generator=t.Generator().manual_seed(2))
    pieces = split_update(w)
    one = lambda i: pieces.size[i] * t.outer(pieces.write[:, i], pieces.read[i])
    close = lambda a, b, msg: t.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, msg=msg)
    try:
        add_pieces(pieces, slice(2))
    except (RuntimeError, IndexError) as error:
        raise AssertionError("The shapes don't fit. `write` has one column per piece and `read` one row per piece, so index them as write[:, which] and read[which].") from error
    close(add_pieces(pieces, slice(None)), w, "All the pieces together are the matrix.")
    close(add_pieces(pieces, slice(2)), one(0) + one(1), "`slice(2)` adds up the two largest pieces.")
    close(add_pieces(pieces, t.tensor([3, 1])), one(3) + one(1), "`which` can also be a tensor of indices.")
    close(add_pieces(pieces, slice(0)), t.zeros(6, 4), "No pieces: a matrix of zeros with the right shape.")
    print("All tests in `test_add_pieces` passed!")


def test_truncation_curves(truncation_curves: Callable, split_update: Callable):
    g = t.Generator().manual_seed(1234)  # not a seed that the curves use below, or your first draw could be w0 itself
    w0 = {"a": t.randn(6, 5, generator=g), "b": t.randn(4, 7, generator=g), "c": t.randn(6, 5, generator=g)}
    change = {name: 0.3 * t.randn(w.shape, generator=g) for name, w in w0.items()}
    device = "cuda" if t.cuda.is_available() else "cpu"  # where the lesson's own matrices are
    split_there = lambda matrices: {name: split_update(w.to(device)) for name, w in matrices.items()}
    seen = []

    def score(weights: dict) -> float:  # remembers what it was asked to score, and returns its place in the list
        assert set(weights) == set(w0), "`score` needs all the matrices at once, under their own names."
        seen.append({name: w.detach().cpu().clone() for name, w in weights.items()})
        return float(len(seen) - 1)

    ks = (0, 1, 2, 4)
    try:
        curves = truncation_curves(score, split_there(w0), split_there(change), ks, seed=0)
    except RuntimeError as error:
        if "generator" in str(error).lower():
            raise AssertionError("Make the generator on the device of the pieces: t.Generator(device=...).manual_seed(seed).") from error
        raise
    assert set(curves) == {"change", "pretrained", "random directions", "random pick"}, f"Return the four curves by name; got {sorted(curves)}."
    for curve, points in curves.items():
        assert sorted(points) == sorted(ks), f"{curve}: one score per k in ks."
    top = lambda w, k: (lambda u, s, v: (u[:, :k] * s[:k]) @ v[:k])(*t.linalg.svd(w, full_matrices=False))
    asked = lambda curve, k, name: seen[int(curves[curve][k])][name]
    close = lambda x, y: t.allclose(x, y, atol=1e-4, rtol=1e-4)
    for name in w0:
        w, d = w0[name], change[name]
        smaller = None
        for k in ks:
            assert close(asked("change", k, name), w + top(d, k)), f"'change' at k = {k}: the pretrained matrix plus the k largest pieces of the change."
            assert close(asked("pretrained", k, name), top(w, k) + d), f"'pretrained' at k = {k}: the k largest pieces of the pretrained matrix plus the whole change."
            added = asked("random directions", k, name) - w
            sizes = t.linalg.svdvals(added)
            expected = t.cat([t.linalg.svdvals(d)[:k], t.zeros(len(sizes) - k)])
            assert close(sizes, expected), f"'random directions' at k = {k}: what you add has the change's k largest sizes."
            if k:
                assert not close(added, top(d, k)), "'random directions' must not reuse the change's own directions."
            picked = asked("random pick", k, name) - w
            pieces = split_update(d)
            amounts = pieces.write.T @ picked @ pieces.read.T
            kept = (amounts.diagonal() / pieces.size).round().bool()
            assert int(kept.sum()) == k and close(amounts, t.diag(pieces.size * kept)), f"'random pick' at k = {k}: exactly k of the change's own pieces, whole."
            if smaller is not None:
                before_k, before_added, before_kept = smaller
                assert (kept | ~before_kept).all(), "'random pick': draw one order per matrix, so that a larger k keeps the pieces of a smaller one."
                extra = t.linalg.svdvals(added - before_added)
                assert (extra[k - before_k :] < 1e-4).all(), "'random directions': draw them once per matrix, so that a larger k only adds pieces."
            smaller = (k, added, kept)
    # Random directions: neither side may come from the change, and two matrices of the same shape need draws of their own.
    first_pair = lambda name: (lambda u, s, v: (u[:, 0], v[0]))(*t.linalg.svd(asked("random directions", 1, name) - w0[name], full_matrices=False))
    alike = lambda x, y: float((x @ y).abs()) > 0.9999
    for name in w0:
        for source, matrix in (("the change", change[name]), ("the pretrained matrix", w0[name])):
            real = split_update(matrix)
            assert not any(alike(first_pair(name)[0], u) for u in real.write.T), f"'random directions': a writing direction still comes from {source}."
            assert not any(alike(first_pair(name)[1], v) for v in real.read), f"'random directions': a reading direction still comes from {source}."
    assert not alike(first_pair("a")[0], first_pair("c")[0]), "Two matrices of the same shape got the same random directions. Seed one generator once, and draw for all matrices from it."
    earlier = [{name: w.clone() for name, w in weights.items()} for weights in seen]
    seen.clear()
    truncation_curves(score, split_there(w0), split_there(change), ks, seed=0)
    assert all(close(x[name], y[name]) for x, y in zip(earlier, seen) for name in w0), "The same seed has to give the same curves: draw everything random from the generator you seeded."
    firsts, noises, same_pick = set(), set(), []
    for seed in range(8):
        seen.clear()
        curves = truncation_curves(score, split_there(w0), split_there(change), (1,), seed=seed)
        firsts.add(round(float((asked("random pick", 1, "a") - w0["a"]).norm()), 4))
        picked = {name: (asked("random pick", 1, name) - w0[name]).norm() for name in ("a", "c")}
        same_pick.append(all((split_update(change[name]).size - picked[name]).abs().argmin() == (split_update(change["a"]).size - picked["a"]).abs().argmin() for name in picked))
        noises.add(round(float((asked("random directions", 1, "a") - w0["a"])[0, 0]), 4))
    assert len(firsts) > 1, "'random pick' chooses pieces at random (and differently for another seed), not always the same ones."
    assert not all(same_pick), "'random pick': every matrix gets the same order. Seed one generator once, and draw for all matrices from it."
    assert len(noises) > 1, "'random directions' are drawn with the generator you seeded, so another seed gives other directions."
    print("All tests in `test_truncation_curves` passed!")


def test_intruder_dimensions(intruder_dimensions: Callable):
    d = 8
    w0 = t.diag(t.tensor([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=t.float64))
    old = t.linalg.svd(w0)[0]  # the pretrained writing directions, one per column
    assert intruder_dimensions(old, w0, 4, 0.5) == 0, "An unchanged weight has no intruders."
    # Scaling the whole weight changes no singular vector.
    assert intruder_dimensions(old, 3 * w0, 4, 0.5) == 0, "Scaling a weight does not move its singular vectors."
    # A small rotation of the top two directions keeps them close to the pretrained ones.
    c, s = 0.99, (1 - 0.99**2) ** 0.5
    rot = t.eye(d, dtype=t.float64)
    rot[:2, :2] = t.tensor([[c, -s], [s, c]], dtype=t.float64)
    assert intruder_dimensions(old, rot @ w0, 4, 0.5) == 0, "A small rotation is not an intruder at tau=0.5."
    # A new strong direction that is not a pretrained singular direction: u = (e5 + e6 + e7 + e8) / 2 with singular value 20.
    # Together with the old 8 along e1 it writes 8 e1 + 20 u, whose largest cosine is 10 / 21.5 = 0.46: an intruder for tau = 0.6 but not for tau = 0.4.
    u = t.zeros(d, dtype=t.float64)
    u[4:] = 0.5
    v = t.zeros(d, dtype=t.float64)
    v[0] = 1.0  # it reads an old direction and writes a new one
    w = w0 + 20.0 * t.outer(u, v)
    assert intruder_dimensions(old, w, 4, 0.6) >= 1, "A strong new direction in the top-k should count as an intruder."
    assert intruder_dimensions(old, w, 4, 0.4) == 0, "The same direction is not an intruder when tau is below its largest cosine."
    # Only the top k singular vectors of the tuned weight count: the new direction is in the top 1.
    assert intruder_dimensions(old, w, 1, 0.6) == 1, "With k=1 the new direction (singular value about 21.5) is the only one examined."
    assert intruder_dimensions(old, w0 + 1e-3 * t.outer(u, v), 4, 0.6) == 0, "A tiny new direction is not in the top k."
    # Turn the two weakest directions by 45 degrees: both are new now (cosine 0.71), but they rank 7th and 8th.
    turn = t.eye(d, dtype=t.float64)
    turn[6:, 6:] = t.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=t.float64) / 2**0.5
    weak = turn @ t.diag(t.tensor([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], dtype=t.float64))
    assert intruder_dimensions(old, weak, 4, 0.8) == 0, "Look only at the k strongest directions: here the new ones rank 7th and 8th."
    assert intruder_dimensions(old, weak, 8, 0.8) == 2, "With k = 8 the two new directions count: return how many there are."
    # The same matrix seen from turned axes: the old directions aren't the coordinate axes any more.
    q = t.linalg.qr(t.randn(d, d, dtype=t.float64, generator=t.Generator().manual_seed(0)))[0]
    assert intruder_dimensions(q @ old, q @ w0, 8, 0.8) == 0, "Compare with the columns of `old`: this matrix hasn't changed at all."
    assert intruder_dimensions(q @ old, q @ weak, 8, 0.8) == 2, "Compare with the columns of `old`, whichever way they point."
    print("All tests in `test_intruder_dimensions` passed!")


# --- Part 5 ----------------------------------------------------------------------------------------------------


def _adapted(LoRALinear: type, block: int = 1, name: str = "v_proj"):
    """A tiny GPT-Neo with one trained-looking rank-1 adapter, on block 1's v_proj unless told otherwise."""
    model = tiny_gpt_neo().requires_grad_(False)
    attention = model.transformer.h[block].attn.attention
    t.manual_seed(3)
    layer = LoRALinear(getattr(attention, name), 1, 2.0)
    setattr(attention, name, layer)
    with t.no_grad():
        layer.lora_A.copy_(t.randn_like(layer.lora_A))
        layer.lora_B.copy_(t.randn_like(layer.lora_B))
    return model, layer


def _hooks(model) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_read_strength(read_strength: Callable, LoRALinear: type):
    model, layer = _adapted(LoRALinear)
    data = padded_data()
    with t.no_grad():
        states = model.transformer(**{k: data[k] for k in ("input_ids", "attention_mask", "position_ids")}, output_hidden_states=True).hidden_states
        x = model.transformer.h[1].ln_1(states[1])  # what block 1's attention receives
        expected = (x @ layer.lora_A[0]).masked_fill(~data["real"], 0.0)
    out = read_strength(model, data)
    assert out.shape == data["real"].shape, f"One number per token: expected {tuple(data['real'].shape)}, got {tuple(out.shape)}."
    assert (out[~data["real"]] == 0).all(), "Padding isn't part of the review: set its reads to 0."
    t.testing.assert_close(out, expected, atol=1e-5, rtol=1e-4, msg="The read of a token is the dot product of `lora_A[0]` with the vector that enters the adapted layer there, sign included.")
    assert _hooks(model) == 0, "Remove your hook when you're done."
    model, layer = _adapted(LoRALinear, block=0, name="q_proj")
    with t.no_grad():
        expected = (model.transformer.h[0].ln_1(states[0]) @ layer.lora_A[0]).masked_fill(~data["real"], 0.0)
    t.testing.assert_close(read_strength(model, data), expected, atol=1e-5, rtol=1e-4, msg="Find the adapter wherever it is: this one is on block 0's q_proj.")
    many = padded_data(257)
    try:
        assert read_strength(model, many).shape == many["real"].shape
    except (RuntimeError, AssertionError) as error:
        raise AssertionError("With 257 reviews, utils.margins makes two batches and your hook runs twice. Put all reviews through in one batch: batch_size=len(data['y']).") from error
    print("All tests in `test_read_strength` passed!")


def test_mute(mute: Callable, LoRALinear: type):
    from chapter15_peft_misalignment.exercises.part1_lora_dora import utils

    data = padded_data()
    where, early, final = (t.zeros_like(data["real"]) for _ in range(3))
    where[:, -2] = True
    where[0, -3] = True
    early[:, 3] = True  # the first place that is a real token in every review
    final[:, -1] = True

    class Silenced(nn.Module):
        def __init__(self, layer, silent):
            super().__init__()
            self.base, self.silent = layer.base, silent
            self.added = (layer.merged_weight() - layer.base.weight).detach()  # what the adapter adds, as a matrix

        def forward(self, x):
            return self.base(x) + (x @ self.added.T) * ~self.silent[..., None]

    for block, name in ((1, "v_proj"), (0, "k_proj")):
        model, layer = _adapted(LoRALinear, block, name)
        attention = model.transformer.h[block].attn.attention
        normal = utils.margins(model, data)
        try:
            out = mute(model, data, where)
        except AttributeError as error:
            raise AssertionError(f"Look for the adapter wherever it is: this one is on block {block}'s {name}. ({error})") from error
        assert out is not None and out.shape == normal.shape, "Return one margin per review."
        t.testing.assert_close(utils.margins(model, data), normal, atol=1e-6, rtol=0, msg="After `mute` the model must behave as before: remove your hook.")
        assert _hooks(model) == 0, "Remove your hook when you're done."
        for place, silent in (("some tokens near the end", where), ("an early token", early), ("the last token", final)):
            setattr(attention, name, Silenced(layer, silent))
            expected = utils.margins(model, data)
            setattr(attention, name, layer)
            assert not t.allclose(expected, normal, atol=1e-4), "the test's own example must make a difference"
            t.testing.assert_close(mute(model, data, silent), expected, atol=1e-5, rtol=1e-4, msg=f"The adapter is on block {block}'s {name}, and silent at {place}. Take away only what the adapter adds, "
                                   "at every token where `where` is True and nowhere else. The frozen layer's own output stays.")
        t.testing.assert_close(mute(model, data, t.zeros_like(where)), normal, atol=1e-5, rtol=1e-4, msg="Muting nowhere changes nothing.")
    many = padded_data(257)
    try:
        assert mute(model, many, many["real"]).shape == (257,)
    except (RuntimeError, AssertionError) as error:
        raise AssertionError("With 257 reviews, utils.margins makes two batches, and `where` has the shape of one. Put all reviews through in one batch: batch_size=len(data['y']).") from error
    print("All tests in `test_mute` passed!")


# --- Bonus -----------------------------------------------------------------------------------------------------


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
    dm, dd = magnitude_direction_change(w0, -w0)
    assert abs(float(dm)) < 1e-6 and abs(float(dd) - 2.0) < 1e-6, (
        f"A flipped row has cosine -1, so dD is 2: don't take the cosine's absolute value; got dM={float(dm):.4f}, dD={float(dd):.4f}."
    )
    dm, dd = magnitude_direction_change(w0, 0.5 * w0)
    assert abs(float(dm) - 1.75) < 1e-6, "dM is a mean of absolute differences (a shrink counts as much as a growth)."
    louder = t.tensor([[9.0, 12.0], [0.0, 2.0]])  # only the first row is longer, and no row has turned
    dm, dd = magnitude_direction_change(w0, louder)
    assert abs(float(dm) - 5.0) < 1e-6 and abs(float(dd)) < 1e-6, f"Compare row with row, not column with column: no row turned here; got dM={float(dm):.4f}, dD={float(dd):.4f}."
    print("All tests in `test_magnitude_direction_change` passed!")
