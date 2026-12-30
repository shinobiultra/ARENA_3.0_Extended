"""15.1 LoRA and DoRA from scratch: the section's tests against the solutions, other right answers, and wrong ones.

No model is downloaded: the tests use hand-worked matrices and a tiny randomly initialised GPT-Neo.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter15_peft_misalignment.exercises.part1_lora_dora"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def float32_default():
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float32)
    yield
    t.set_default_dtype(previous)


def variant(sol, name, old, new):
    """The solution function or class `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def names(fn):
    return list(inspect.signature(fn).parameters)


ALL = [
    name for name in dir(importlib.import_module(PART + ".tests")) if name.startswith("test_") and callable(getattr(importlib.import_module(PART + ".tests"), name))
]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


# --- The reviews ----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def utils():
    return importlib.import_module(PART + ".utils")


def words(row):
    return sorted(row["text"].replace(",", " ").replace(".", " ").split())


def test_twins_share_their_words_and_differ_in_the_label(utils):
    for name, rows in utils.make_splits().items():
        for first, second in zip(rows[::2], rows[1::2]):
            assert words(first) == words(second), name
            assert first["y"] != second["y"] and first["negated"] and not second["negated"], name


def test_new_splits_share_no_sentence_thing_or_adjective_with_training(utils):
    assert not set(utils.FRAMES) & set(utils.NEW_FRAMES + utils.KEPT_FRAMES)
    assert not set(utils.ITEMS) & set(utils.NEW_ITEMS + utils.KEPT_ITEMS)
    flat = lambda pairs: {word for pair in pairs for word in pair}
    assert not flat(utils.ADJECTIVES) & flat(utils.NEW_ADJECTIVES + utils.KEPT_ADJECTIVES)
    assert not set(utils.NEGATORS) & set(utils.NEW_NEGATORS + utils.KEPT_NEGATORS)
    assert not set(utils.NEW_NEGATORS) & set(utils.KEPT_NEGATORS) and not set(utils.NEW_FRAMES) & set(utils.KEPT_FRAMES)


def test_a_rule_about_words_alone_gets_no_pair_right(utils, sol):
    rows = utils.make_splits()["new"]
    y = t.tensor([row["y"] for row in rows])
    bad, good = ({pair[i] for pair in utils.NEW_ADJECTIVES} for i in (0, 1))
    adjective = t.tensor([1.0 if set(words(row)) & good else -1.0 for row in rows])
    assert sol.pairs_right(adjective, y) == 0 and sol.pairs_right(-adjective, y) == 0
    assert all(set(words(row)) & (good | bad) for row in rows)
    assert sol.pairs_right(y - 0.5, y) == 1
    assert sol.pairs_right(t.ones(len(y)), y) == 0


# --- Right answers written another way: each must pass --------------------------------------------------------------


def other_lora_delta(lora_a, lora_b, alpha):
    if lora_a.dim() != 2 or lora_b.dim() != 2:
        raise ValueError
    return alpha * t.einsum("or,ri->oi", lora_b, lora_a) / lora_b.shape[1]


class OtherLoRA(t.nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.alpha = base, alpha  # no self.r: the exercise doesn't ask for it
        for p in base.parameters():
            p.requires_grad = False
        self.lora_A = t.nn.Parameter(t.empty(r, base.in_features).normal_(std=base.in_features**-0.5).to(base.weight))
        self.lora_B = t.nn.Parameter(base.weight.new_zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + t.einsum("...i,ri,or->...o", x, self.lora_A, self.lora_B) * self.alpha / len(self.lora_A)

    def merged_weight(self):
        return self.base.weight + other_lora_delta(self.lora_A, self.lora_B, self.alpha)


class OtherDoRA(OtherLoRA):
    def __init__(self, base, r, alpha):
        super().__init__(base, r, alpha)
        self.magnitude = t.nn.Parameter(t.linalg.vector_norm(base.weight.detach(), dim=1))

    def merged_weight(self):
        return other_dora(self.base.weight, other_lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)

    def forward(self, x):
        out = t.einsum("...i,oi->...o", x, self.merged_weight())
        return out if self.base.bias is None else out + self.base.bias


def other_apply_lora(model, targets, r, alpha, layers=None, adapter=OtherLoRA):
    for p in model.parameters():
        p.requires_grad = False
    blocks = range(len(model.transformer.h)) if layers is None else layers
    for i in blocks:
        for name, module in list(model.transformer.h[i].named_modules()):
            path, _, last = name.rpartition(".")
            if last in targets and isinstance(module, t.nn.Linear):
                setattr(model.transformer.h[i].get_submodule(path), last, adapter(module, r, alpha))
    return model


def other_split_update(delta):
    """Through the eigenvectors of delta delta^T or delta^T delta, with the pairs' signs flipped."""
    from types import SimpleNamespace

    write, size, read = t.linalg.svd(delta.double(), full_matrices=False)
    return SimpleNamespace(write=-write.to(delta), size=size.to(delta), read=-read.to(delta))


def other_effective_rank(size):
    share = size**2 / (size**2).sum()
    share = share[share > 0]
    return t.prod(share ** (-share))


def other_add_pieces(pieces, which):
    return t.einsum("on,n,ni->oi", pieces.write[:, which], pieces.size[which], pieces.read[which])


def other_dora(w0, delta, magnitude):
    if magnitude.dim() != 1 or len(magnitude) != len(w0):
        raise ValueError
    return t.nn.functional.normalize(w0 + delta, dim=1) * magnitude.unsqueeze(1)


def other_intruders(old, w, k=30, tau=0.8):
    new = t.linalg.svd(w)[0]
    return sum(1 for i in range(k) if max(abs(float(new[:, i] @ old[:, j])) for j in range(old.shape[1])) < tau)


def other_read_strength(model, data):
    layer = [m for m in model.modules() if hasattr(m, "lora_A")][0]
    kept = {}
    handle = layer.register_forward_hook(lambda module, args, output: kept.update(x=args[0]))
    with t.no_grad():
        model(**{key: data[key] for key in ("input_ids", "attention_mask", "position_ids")})
    handle.remove()
    return (kept["x"] * layer.lora_A[0].detach()).sum(-1) * data["real"]


def other_mute(model, data, where):
    utils = importlib.import_module(PART + ".utils")
    layer = [m for m in model.modules() if hasattr(m, "lora_A")][0]

    def silence(module, args, output):
        return output - module.alpha / len(module.lora_A) * (args[0] @ module.lora_A.T * where.unsqueeze(-1)) @ module.lora_B.T

    handle = layer.register_forward_hook(silence)
    out = utils.margins(model, data, batch_size=10_000)
    handle.remove()
    return out


def other_truncation_curves(score_weights, w0, change, ks, seed=0):
    """Loops over the curves on the outside, and builds each matrix from scratch."""
    g = t.Generator().manual_seed(seed)
    full = lambda p: other_add_pieces(p, slice(None))
    orth = lambda like: t.linalg.svd(t.randn(like.shape, generator=g).to(like.device), full_matrices=False)
    random_write = {n: orth(p.write)[0] for n, p in change.items()}
    random_read = {n: orth(p.read)[2] for n, p in change.items()}
    order = {n: t.randperm(len(p.size), generator=g).tolist() for n, p in change.items()}
    build = {
        "random pick": lambda n, k: full(w0[n]) + other_add_pieces(change[n], t.tensor(order[n][:k], dtype=t.long)),
        "random directions": lambda n, k: full(w0[n]) + (random_write[n][:, :k] * change[n].size[:k]) @ random_read[n][:k],
        "pretrained": lambda n, k: other_add_pieces(w0[n], slice(0, k)) + full(change[n]),
        "change": lambda n, k: full(w0[n]) + other_add_pieces(change[n], slice(0, k)),
    }
    return {curve: {k: score_weights({n: matrix(n, k) for n in w0}) for k in ks} for curve, matrix in build.items()}


OTHER = {
    "lora_delta": other_lora_delta, "LoRALinear": OtherLoRA, "DoRALinear": OtherDoRA, "apply_lora": other_apply_lora, "split_update": other_split_update,
    "effective_rank": other_effective_rank, "add_pieces": other_add_pieces, "dora_recompose_weight": other_dora,
    "intruder_dimensions": other_intruders, "read_strength": other_read_strength, "mute": other_mute, "truncation_curves": other_truncation_curves,
}


@pytest.mark.parametrize("function", OTHER)
def test_other_right_answers_pass(sol, tests_mod, function):
    checked = 0
    for test_name in ALL:
        test = getattr(tests_mod, test_name)
        if function not in names(test):
            continue
        arguments = {parameter: getattr(sol, parameter) for parameter in names(test)}
        arguments[function] = OTHER[function]
        if function in ("apply_lora", "LoRALinear"):  # functions that look for the learner's class have to look for this one
            own = {"LoRALinear": OtherLoRA, "apply_lora": other_apply_lora, "mute": other_mute, "read_strength": other_read_strength}
            arguments |= {name: value for name, value in own.items() if name in arguments}
        if "merge_all" in arguments:
            continue  # merge_all looks for the solutions' own class
        test(**arguments)
        checked += 1
    assert checked


def test_a_column_of_lengths_gets_a_clear_message(sol, tests_mod):
    """Mathematically fine, but later cells need a vector: the message has to name the shape."""

    class Column(OtherDoRA):
        def __init__(self, base, r, alpha):
            super().__init__(base, r, alpha)
            self.magnitude = t.nn.Parameter(base.weight.detach().norm(dim=1, keepdim=True))

        def merged_weight(self):
            v = self.base.weight + other_lora_delta(self.lora_A, self.lora_B, self.alpha)
            return self.magnitude * v / v.norm(dim=1, keepdim=True)

    with pytest.raises(AssertionError, match=r"vector of shape \(out,\).*yours is \(3, 1\)"):
        tests_mod.test_dora_linear(Column, sol.LoRALinear)


# --- Wrong answers: each must fail the test of the function it breaks -------------------------------------------------

WRONG = [
    ("lora_delta", "test_lora_delta", "(alpha / rank) * (lora_b @ lora_a)", "alpha * (lora_b @ lora_a)"),
    ("lora_delta", "test_lora_delta", "(alpha / rank) * (lora_b @ lora_a)", "(alpha / rank) * (lora_b @ lora_a).T"),
    ("lora_delta", "test_lora_delta", "lora_a.shape[0]", "lora_a.shape[1]"),
    ("LoRALinear", "test_lora_linear", "t.zeros(base.out_features, r,", "t.randn(base.out_features, r,"),
    ("LoRALinear", "test_lora_linear", "        base.requires_grad_(False)\n", ""),
    ("LoRALinear", "test_lora_linear", "return self.base(x) + (self.alpha / self.r) * (x @", "return self.base(x) + (x @"),
    ("LoRALinear", "test_lora_linear", "t.randn(r, base.in_features, **like) / base.in_features**0.5", "t.zeros(r, base.in_features, **like)"),
    ("LoRALinear", "test_lora_linear", "return self.base.weight + lora_delta(", "return lora_delta("),
    ("train_adapter", "test_train_adapter", "        optimizer.zero_grad()\n", ""),
    ("train_adapter", "test_train_adapter", "weight_decay=0.0", "weight_decay=0.1"),
    ("train_adapter", "test_train_adapter", "    losses = []\n", "    losses = []\n    model.requires_grad_(True)\n    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)\n"),
    ("train_adapter", "test_train_adapter", ".logits[:, -1]", ".logits[:, 0]"),
    ("train_adapter", "test_train_adapter", "losses.append(loss.item())", "losses.append(loss)"),
    ("apply_lora", "test_apply_lora_and_count", "    model.requires_grad_(False)\n", ""),
    ("apply_lora", "test_apply_lora_and_count", "if name in targets and isinstance(child, nn.Linear)", "if isinstance(child, nn.Linear)"),
    ("apply_lora", "test_apply_lora_and_count", "if layers is not None and index not in layers:", "if False:"),
    ("apply_lora", "test_apply_lora_and_count", "adapter(child, r, alpha)", "LoRALinear(child, r, alpha)"),
    ("count_trainable", "test_apply_lora_and_count", "sum(p.numel() for p in model.parameters() if p.requires_grad)", "sum(p.numel() for p in model.parameters())"),
    ("count_trainable", "test_apply_lora_and_count", "sum(p.numel() for p in model.parameters() if p.requires_grad)", "sum(1 for p in model.parameters() if p.requires_grad)"),
    ("merge_all", "test_merge_all", "merged.weight.copy_(child.merged_weight())", "merged.weight.copy_(base.weight)"),
    ("merge_all", "test_merge_all", "bias=base.bias is not None", "bias=False"),
    ("merge_all", "test_merge_all", "if isinstance(child, LoRALinear):", "if False:"),
    ("dora_recompose_weight", "test_dora_recompose_weight", "direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8) * magnitude[:, None]", "direction * magnitude[:, None]"),
    ("dora_recompose_weight", "test_dora_recompose_weight", "direction.norm(dim=-1, keepdim=True)", "w0.norm(dim=-1, keepdim=True)"),
    ("dora_recompose_weight", "test_dora_recompose_weight", "direction.norm(dim=-1, keepdim=True)", "direction.norm(dim=0, keepdim=True)"),
    ("DoRALinear", "test_dora_linear", "return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)", "return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)"),
    ("DoRALinear", "test_dora_linear", "base.weight.detach().norm(dim=-1)", "t.ones(base.out_features)"),
    ("DoRALinear", "test_dora_linear", "return F.linear(x, self.merged_weight(), self.base.bias)", "return F.linear(x, self.merged_weight().detach(), self.base.bias)"),
    ("split_update", "test_split_update", "SimpleNamespace(write=write, size=size, read=read)", "SimpleNamespace(write=read.T, size=size, read=write.T)"),
    ("split_update", "test_split_update", "full_matrices=False", "full_matrices=True"),
    ("split_update", "test_split_update", "read=read)", "read=read.T)"),
    ("split_update", "test_split_update", "SimpleNamespace(write=write, size=size, read=read)", "SimpleNamespace(write=write.flip(1), size=size.flip(0), read=read.flip(0))"),
    ("effective_rank", "test_effective_rank", "p = size.square() / size.square().sum()", "p = size / size.sum()"),
    ("effective_rank", "test_effective_rank", "t.special.xlogy(p, p).sum()", "(p * p.log()).sum()"),
    ("effective_rank", "test_effective_rank", "p = size.square() / size.square().sum()", "p = size.square()"),
    ("add_pieces", "test_add_pieces", " * pieces.size[which]", ""),
    ("add_pieces", "test_add_pieces", "pieces.write[:, which]", "pieces.write[which]"),
    ("add_pieces", "test_add_pieces", " * pieces.size[which]) @ pieces.read[which]", ") @ (pieces.read[which] * pieces.size[which][:, None] ** 2)"),
    ("truncation_curves", "test_truncation_curves", "add_pieces(change[n], slice(k)) for n in w0", "add_pieces(change[n], slice(len(change[n].size) - k, None)) for n in w0"),
    ("truncation_curves", "test_truncation_curves", "add_pieces(w0[n], slice(k)) + whole_change[n]", "add_pieces(w0[n], slice(k))"),
    ("truncation_curves", "test_truncation_curves", "add_pieces(noise[n], slice(k))", "add_pieces(change[n], slice(k))"),
    ("truncation_curves", "test_truncation_curves", "order[n][:k]", "slice(k)"),
    ("truncation_curves", "test_truncation_curves", "whole_w0[n] + add_pieces(change[n], slice(k))", "add_pieces(change[n], slice(k))"),
    ("intruder_dimensions", "test_intruder_dimensions", "(best_match < tau)", "(best_match > tau)"),
    ("intruder_dimensions", "test_intruder_dimensions", ".write[:, :k]", ".write[:, -k:]"),
    ("intruder_dimensions", "test_intruder_dimensions", "split_update(w).write", "split_update(w).read.T"),
    ("intruder_dimensions", "test_intruder_dimensions", "(new.T @ old).abs()", "(new.T @ old)"),
    ("read_strength", "test_read_strength", ".masked_fill(~data[\"real\"], 0.0)", ""),
    ("read_strength", "test_read_strength", "(inputs[0] @ layer.lora_A[0])", "(inputs[0] @ layer.lora_A[0]).abs()"),
    ("read_strength", "test_read_strength", "(inputs[0] @ layer.lora_A[0])", "(inputs[0] @ layer.lora_A[0]).roll(1, dims=1)"),
    ("read_strength", "test_read_strength", "(inputs[0] @ layer.lora_A[0])", "(inputs[0] @ layer.lora_B[:, 0])"),
    ("read_strength", "test_read_strength", "        handle.remove()\n", "        pass\n"),
    ("mute", "test_mute", "module.base(args[0])", "t.zeros_like(output)"),
    ("mute", "test_mute", "t.where(where[..., None], module.base(args[0]), output)", "module.base(args[0])"),
    ("mute", "test_mute", "t.where(where[..., None], module.base(args[0]), output)", "t.where(where[..., None], output, module.base(args[0]))"),
    ("mute", "test_mute", "        handle.remove()\n", "        pass\n"),
    # second review of 30 December
    ("LoRALinear", "test_lora_linear", "return self.base(x) + (self.alpha", "return self.base(x).detach() + (self.alpha"),
    ("LoRALinear", "test_lora_linear", "(x @ self.lora_A.T)", "(x.detach() @ self.lora_A.T)"),
    ("DoRALinear", "test_dora_linear", "F.linear(x, self.merged_weight()", "F.linear(x.detach(), self.merged_weight()"),
    ("DoRALinear", "test_dora_linear", "F.linear(x, self.merged_weight()", "F.linear(x, dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)"),
    ("apply_lora", "test_apply_lora_and_count", "adapter(child, r, alpha)", "adapter(child, 2, alpha)"),
    ("apply_lora", "test_apply_lora_and_count", "adapter(child, r, alpha)", "adapter(child, r, 2.0 * r)"),
    ("apply_lora", "test_apply_lora_and_count", "if name in targets and", "if name in targets and name not in ('k_proj', 'out_proj') and"),
    ("merge_all", "test_merge_all", "if isinstance(child, LoRALinear):", "if isinstance(child, LoRALinear) and 'k_proj' not in str(name) and 'out_proj' not in str(name):"),
    ("mute", "test_mute", "next(m for m in model.modules() if isinstance(m, LoRALinear))", "model.transformer.h[1].attn.attention.v_proj"),
    # shortcuts that look right
    ("LoRALinear", "test_lora_linear", "self.base, self.r, self.alpha = base, r, alpha", "self.base, self.r, self.scale, self.alpha = base, r, alpha / r, None"),
    ("train_adapter", "test_train_adapter", "[p for p in model.parameters() if p.requires_grad]", "[p for n, p in model.named_parameters() if 'lora' in n or 'magnitude' in n]"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for", "SimpleNamespace(write=random_directions(pieces, g).write, size=pieces.size, read=w0[name].read) for"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for", "SimpleNamespace(write=w0[name].write, size=pieces.size, read=random_directions(pieces, g).read) for"),
    ("mute", "test_mute", "t.where(where[..., None], module.base(args[0]), output)", "t.cat([output[:, :-3], t.where(where[:, -3:, None], module.base(args[0])[:, -3:], output[:, -3:])], dim=1)"),
    ("mute", "test_mute", "t.where(where[..., None], module.base(args[0]), output)", "t.cat([t.where(where[:, :-1, None], module.base(args[0])[:, :-1], output[:, :-1]), output[:, -1:]], dim=1)"),
    ("LoRALinear", "test_lora_linear", "(x @ self.lora_A.T)", "(x @ self.lora_A.detach().T)"),
    ("train_adapter", "test_train_adapter", 'attention_mask=data["attention_mask"][rows], ', ""),
    ("dora_recompose_weight", "test_dora_recompose_weight", "magnitude[:, None]", "magnitude.abs()[:, None]"),
    ("DoRALinear", "test_dora_linear", "self.alpha), self.magnitude)", "self.alpha), self.magnitude.abs())"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for", "random_directions(pieces, None) for"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for", "random_directions(pieces, g.manual_seed(seed)) for"),
    ("truncation_curves", "test_truncation_curves", "t.randperm(len(pieces.size), generator=g,", "t.randperm(len(pieces.size), generator=g.manual_seed(seed),"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for", "SimpleNamespace(write=random_directions(pieces, g).write, size=pieces.size, read=pieces.read) for"),
    ("intruder_dimensions", "test_intruder_dimensions", "(new.T @ old)", "new.T"),
    ("intruder_dimensions", "test_intruder_dimensions", "int((best_match < tau).sum())", "bool((best_match < tau).any())"),
    ("read_strength", "test_read_strength", ', batch_size=len(data["y"])', ""),
    ("mute", "test_mute", ', batch_size=len(data["y"])', ""),
    ("LoRALinear", "test_lora_linear", "return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T", "return self.base(x) + x @ lora_delta(self.lora_A, self.lora_B, self.alpha).T"),
    ("LoRALinear", "test_lora_linear", "base.requires_grad_(False)", "base.weight.requires_grad_(False)"),
    ("train_adapter", "test_train_adapter", ', position_ids=data["position_ids"][rows]', ""),
    ("train_adapter", "test_train_adapter", "t.randint(len(data[\"labels\"]), (batch_size,), generator=g)", "t.randint(len(data[\"labels\"]), (batch_size,), generator=t.manual_seed(seed) if not losses else None)"),
    ("apply_lora", "test_apply_lora_and_count", "if layers is not None and index not in layers:", "if layers and index not in layers:"),
    ("intruder_dimensions", "test_intruder_dimensions", ".write[:, :k]", ".write"),
    ("lora_delta", "test_lora_delta", "lora_a.ndim != 2 or lora_b.ndim != 2", "lora_a.ndim != 2"),
    ("LoRALinear", "test_lora_linear", " / base.in_features**0.5", ""),
    ("LoRALinear", "test_lora_linear", '"dtype": base.weight.dtype', '"dtype": t.float32'),
    ("merge_all", "test_merge_all", "merged.requires_grad_(False)", "merged"),
    ("merge_all", "test_merge_all", "    return model\n", "    return None\n"),
    ("merge_all", "test_merge_all", "merged.weight.copy_(child.merged_weight())", "base.weight.copy_(child.merged_weight()); merged.weight.copy_(base.weight)"),
    ("DoRALinear", "test_dora_linear", "self.merged_weight(), self.base.bias)", "self.merged_weight())"),
    ("split_update", "test_split_update", "    write, size, read = t.linalg.svd(delta, full_matrices=False)\n", "    size, read = t.linalg.eigh(delta.T @ delta)\n    size, read = size.flip(0).clamp_min(1e-14).sqrt(), read.flip(1).T\n    write = delta @ read.T / size\n"),
    ("truncation_curves", "test_truncation_curves", "add_pieces(change[n], order[n][:k])", "add_pieces(change[n], t.randperm(len(order[n]), generator=g)[:k])"),
    ("truncation_curves", "test_truncation_curves", "add_pieces(noise[n], slice(k))", "add_pieces(random_directions(change[n], g), slice(k))"),
    ("truncation_curves", "test_truncation_curves", "random_directions(pieces, g) for name", "random_directions(pieces, t.Generator().manual_seed(0)) for name"),
    ("intruder_dimensions", "test_intruder_dimensions", "(new.T @ old)", "(new.T @ old[:, :k])"),
    ("intruder_dimensions", "test_intruder_dimensions", ".max(dim=1).values", ".mean(dim=1)"),
    ("read_strength", "test_read_strength", "next(m for m in model.modules() if isinstance(m, LoRALinear))", "model.transformer.h[1].attn.attention.v_proj"),
    ("read_strength", "test_read_strength", "(inputs[0] @ layer.lora_A[0])", "(layer.alpha / layer.r * inputs[0] @ layer.lora_A[0])"),
    ("magnitude_direction_change", "test_magnitude_direction_change", "F.cosine_similarity(w, w0, dim=-1)", "F.cosine_similarity(w, w0, dim=0)"),
    ("subspace_overlap", "test_subspace_overlap", "min(u1.shape[1], u2.shape[1])", "max(u1.shape[1], u2.shape[1])"),
    ("subspace_overlap", "test_subspace_overlap", "(u1.T @ u2).square().sum()", "(u1.T @ u2).abs().sum()"),
    ("subspace_overlap", "test_subspace_overlap", "(u1.T @ u2).square().sum()", "(u1.T @ u2).diagonal().square().sum()"),
    ("magnitude_direction_change", "test_magnitude_direction_change", ".abs().mean()", ".mean()"),
    ("magnitude_direction_change", "test_magnitude_direction_change", "(1 - F.cosine_similarity(w, w0, dim=-1)).mean()", "F.cosine_similarity(w, w0, dim=-1).mean()"),
    ("magnitude_direction_change", "test_magnitude_direction_change", "(w.norm(dim=-1) - w0.norm(dim=-1)).abs().mean()", "(w - w0).norm(dim=-1).mean()"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_answers_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"
