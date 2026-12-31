"""Tests for 11.3. Each test takes the function(s) you wrote and checks them against independent oracles.

The oracles here never call your other functions: projectors are built as A (A^T A)^-1 A^T or by an
explicit rotate / swap / unrotate, cross entropy comes from `F.cross_entropy`, and logits of a resumed
GPT-2 are compared with a full forward pass that patches the activation with a hook.
"""

from __future__ import annotations

import itertools
import math
import re
from fractions import Fraction

import torch as t
import torch.nn.functional as F

from chapter11_representation_geometry.exercises.part3_causal_abstraction_das import utils
from chapter11_representation_geometry.exercises.part3_causal_abstraction_das.das_native import (
    capture_native,
    full_forward_intervention,
)

# ---------------------------------------------------------------------------------------------
# Independent references used only inside the tests
# ---------------------------------------------------------------------------------------------


def _routing_targets(base_variables, source_variables):
    """Joint output after copying only R from the source: 2 * R_source + S_base."""
    return (2 * source_variables[:, 0] + base_variables[:, 1]).long()


def _projector_swap(base, source, raw):
    """Swap in the span of raw's columns, using A (A^T A)^-1 A^T: no QR involved."""
    projector = raw @ t.linalg.solve(raw.T @ raw, raw.T)
    return base + (source - base) @ projector


def _changed_iia(organism, pairs, basis):
    targets = _routing_targets(pairs["base_variables"], pairs["source_variables"])
    logits = _projector_swap(pairs["base"], pairs["source"], basis) @ organism["readout"]
    changed = pairs["base_variables"][:, 0] != pairs["source_variables"][:, 0]
    return float((logits.argmax(-1) == targets)[changed].double().mean())


# ---------------------------------------------------------------------------------------------
# 1️⃣ High-level model
# ---------------------------------------------------------------------------------------------


def test_high_level_mechanisms(high_level_interchange, high_level_output):
    rows = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base = rows.repeat_interleave(4, 0)
    donor = rows.repeat(4, 1)
    for variables in ((), (0,), (1,), (0, 1)):
        actual = high_level_interchange(base, donor, variables)
        expected = t.tensor(
            [[int(s[j] if j in variables else b[j]) for j in range(2)] for b, s in zip(base, donor)]
        )
        assert t.equal(actual, expected), f"Intervening on {variables} should copy only those columns."
        assert t.equal(high_level_output(actual), expected[:, 0] * 2 + expected[:, 1]), (
            "The joint output is 2 * routing + side."
        )
    assert t.equal(base, rows.repeat_interleave(4, 0)), "Do not modify the base inputs."
    print("High-level intervention and output tests passed!")


# ---------------------------------------------------------------------------------------------
# 2️⃣ Distributed interventions
# ---------------------------------------------------------------------------------------------


def test_orthonormal_columns(orthonormal_columns):
    g = t.Generator().manual_seed(22)
    raw = t.randn(6, 3, dtype=t.float64, generator=g)
    q = orthonormal_columns(raw)
    t.testing.assert_close(
        q.T @ q, t.eye(3, dtype=q.dtype), atol=1e-12, rtol=1e-12, msg="Columns must be unit and orthogonal."
    )
    t.testing.assert_close(
        q @ (q.T @ raw), raw, atol=1e-12, rtol=1e-12, msg="Q must span the same columns as the input."
    )
    assert (q.T @ raw).diagonal().gt(0).all(), "Flip column signs so the diagonal of R is positive."
    assert orthonormal_columns(raw[:, :0]).shape == (6, 0), "Allow a rank-zero subspace."
    for bad in (t.ones(6, 2, dtype=t.float64), t.full((6, 1), float("nan"))):
        try:
            orthonormal_columns(bad)
        except ValueError:
            continue
        raise AssertionError("Reject dependent or nonfinite columns with a ValueError.")
    print("Orthonormal basis tests passed!")


def test_subspace_interchange(subspace_interchange):
    g = t.Generator().manual_seed(41)
    rotation = t.linalg.qr(t.randn(7, 7, dtype=t.float64, generator=g)).Q
    base = t.randn(9, 7, dtype=t.float64, generator=g)
    donor = t.randn(9, 7, dtype=t.float64, generator=g)
    for rank in (0, 1, 3, 7):
        q = rotation[:, :rank]
        rotated = base @ rotation
        rotated[:, :rank] = (donor @ rotation)[:, :rank]
        expected = rotated @ rotation.T
        actual = subspace_interchange(base, donor, q)
        t.testing.assert_close(
            actual, expected, atol=1e-12, rtol=1e-12, msg=f"Rank {rank}: must match rotate / swap / unrotate."
        )
        t.testing.assert_close(
            actual @ rotation[:, rank:],
            base @ rotation[:, rank:],
            atol=1e-12,
            rtol=1e-12,
            msg="The orthogonal complement must keep the base's values.",
        )
    t.testing.assert_close(
        subspace_interchange(base, base, rotation[:, :2]), base, atol=1e-12, rtol=1e-12, msg="A self-swap is a no-op."
    )
    # Composition: disjoint orthogonal swaps commute; a second swap on the same subspace overwrites.
    a, b = rotation[:, :1], rotation[:, 1:3]
    first, second = donor, t.randn(9, 7, dtype=t.float64, generator=g)
    ab = subspace_interchange(subspace_interchange(base, first, a), second, b)
    ba = subspace_interchange(subspace_interchange(base, second, b), first, a)
    t.testing.assert_close(ab, ba, atol=1e-12, rtol=1e-12, msg="Disjoint orthogonal swaps should commute.")
    twice = subspace_interchange(subspace_interchange(base, first, a), second, a)
    t.testing.assert_close(
        twice, subspace_interchange(base, second, a), atol=1e-12, rtol=1e-12, msg="A later swap overwrites."
    )
    print("Subspace interchange tests passed!")


# ---------------------------------------------------------------------------------------------
# 3️⃣ Loss, accuracy, gradients and fitting on the exact model
# ---------------------------------------------------------------------------------------------


def test_intervention_loss_and_accuracy(intervention_loss, interchange_accuracy):
    logits = t.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -998.0]], dtype=t.float64)
    targets = t.tensor([1, 0])
    t.testing.assert_close(
        intervention_loss(logits, targets),
        F.cross_entropy(logits, targets),
        msg="Use the mean full-vocabulary cross entropy, stable for extreme logits.",
    )
    for offset in (0.0, 1000.0, -1000.0):
        mine = (t.tensor([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0]], dtype=t.float64) + offset).requires_grad_()
        reference = mine.detach().clone().requires_grad_()
        (gradient,) = t.autograd.grad(intervention_loss(mine, targets), mine)
        (expected,) = t.autograd.grad(F.cross_entropy(reference, targets), reference)
        t.testing.assert_close(gradient, expected, atol=1e-9, rtol=1e-9, msg=f"The gradient must be right too (every logit shifted by {offset:g}).")
    assert interchange_accuracy(logits, targets) == 0.5, "Count exact agreement of the top output."
    assert interchange_accuracy(logits, targets, t.tensor([False, True])) == 0.0, (
        "Apply the mask to both the predictions and the targets."
    )
    assert math.isnan(interchange_accuracy(logits, targets, t.tensor([False, False]))), (
        "An empty subgroup has undefined accuracy (NaN), not 0% or 100%."
    )
    print("Loss and interchange accuracy tests passed!")


def test_intervention_gradient(orthonormal_columns, subspace_interchange, intervention_loss):
    g = t.Generator().manual_seed(89)
    raw = t.randn(5, 2, dtype=t.float64, generator=g, requires_grad=True)
    base, donor = [t.randn(6, 5, dtype=t.float64, generator=g) for _ in range(2)]
    weights = t.randn(5, 3, dtype=t.float64, generator=g)
    target = t.tensor([0, 1, 2, 1, 0, 2])
    q = orthonormal_columns(raw)
    loss = intervention_loss(subspace_interchange(base, donor, q) @ weights, target)
    grad = t.autograd.grad(loss, raw)[0]

    def oracle(a):
        return F.cross_entropy(_projector_swap(base, donor, a) @ weights, target)

    epsilon = 1e-5
    finite = t.empty_like(raw)
    for i, j in itertools.product(range(5), range(2)):
        plus, minus = raw.detach().clone(), raw.detach().clone()
        plus[i, j] += epsilon
        minus[i, j] -= epsilon
        finite[i, j] = (oracle(plus) - oracle(minus)) / (2 * epsilon)
    t.testing.assert_close(
        grad, finite, atol=2e-8, rtol=2e-6, msg="The gradient must flow through Q, the swap and the loss."
    )
    assert grad.norm() > 0.01
    print("Finite-difference gradient test passed!")


def test_unused_copy_counterexample(subspace_interchange, interchange_accuracy):
    variables = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base_vars, source_vars = variables.repeat_interleave(4, 0), variables.repeat(4, 1)

    def encode(v):
        return t.stack((2 * v[:, 0] - 1, 2 * v[:, 1] - 1, 2 * v[:, 0] - 1), -1).double()

    def read(h):
        classes = t.tensor(list(itertools.product((-1, 1), repeat=2)), dtype=h.dtype)
        return h[:, :2] @ classes.T

    base, source = encode(base_vars), encode(source_vars)
    target = _routing_targets(base_vars, source_vars)
    changed = base_vars[:, 0] != source_vars[:, 0]
    unused = subspace_interchange(base, source, t.eye(3, dtype=t.float64)[:, 2:3])
    causal = subspace_interchange(base, source, t.eye(3, dtype=t.float64)[:, :1])
    assert interchange_accuracy(read(unused), target, changed) == 0.0, "Swapping the unused copy changes nothing."
    assert interchange_accuracy(read(unused), target) == 0.5, "Identity pairs give the no-op 50% overall."
    assert interchange_accuracy(read(causal), target) == 1.0, "Swapping the used coordinate implements R."
    print("Unused-copy counterexample tests passed!")


def test_fit_alignment(fit_alignment):
    organism = utils.make_organism()
    train = utils.organism_pairs(organism, repeats=8, seed=31)
    heldout = utils.organism_pairs(organism, repeats=16, seed=73)
    readout_before = organism["readout"].clone()
    targets = _routing_targets(train["base_variables"], train["source_variables"])
    fit = fit_alignment(
        train["base"],
        train["source"],
        targets,
        lambda h: h @ organism["readout"],
        rank=1,
        steps=250,
        learning_rate=0.03,
        seed=1,
    )
    basis = fit["basis"]
    t.testing.assert_close(basis.T @ basis, t.eye(1, dtype=basis.dtype), msg="Return an orthonormal basis.")
    assert len(fit["history"]) == 251, "Record steps 0 to `steps` inclusive."
    assert fit["history"][-1]["loss"] < 0.1 * fit["history"][0]["loss"], "The intervention loss should fall."
    assert _changed_iia(organism, heldout, basis) > 0.98, "The learned swap should implement R on fresh pairs."
    assert t.equal(readout_before, organism["readout"]) and organism["readout"].grad is None, (
        "Only the alignment may change."
    )
    assert not basis.requires_grad, "Return a detached copy of the final basis."

    def short(**changes):
        settings = dict(rank=1, steps=3, learning_rate=0.03, seed=1) | changes
        return fit_alignment(train["base"], train["source"], targets, lambda h: h @ organism["readout"], **settings)["basis"]

    assert short(rank=2).shape == (8, 2), "Learn `rank` directions, not always one."
    assert not t.allclose(short(seed=2).abs(), short().abs(), atol=1e-3), "A new seed must start from another direction."
    assert not t.allclose(short(learning_rate=0.3).abs(), short().abs(), atol=1e-3), "Pass the learning rate to the optimizer."
    print("Alignment fitting tests passed!")


# ---------------------------------------------------------------------------------------------
# 4️⃣ GPT-2 name roles and the native continuation
# ---------------------------------------------------------------------------------------------


def test_role_interchange_targets(role_interchange_targets):
    base_names = t.tensor([[11, 29], [11, 29], [37, 53], [37, 53]])
    source_roles = t.tensor([0, 1, 0, 1])
    actual = role_interchange_targets(base_names, source_roles)
    assert actual.tolist() == [29, 11, 53, 37], (
        "Source role 0 means the base's first name repeats, so the answer is the second base name."
    )
    assert t.equal(base_names, t.tensor([[11, 29], [11, 29], [37, 53], [37, 53]])), "Do not modify the inputs."
    # Both donors repeat their first name. Reversing the base names reverses the requested answer.
    reversed_names = t.tensor([[11, 29], [29, 11]])
    targets = role_interchange_targets(reversed_names, t.tensor([0, 0]))
    assert targets.tolist() == [29, 11], "Select by the source role, even when two rows have the same role."
    print("Role-interchange target tests passed!")


class _IntegerTokenizer:
    """Tokenizes '1 2 3' as [1, 2, 3], with left padding and character offsets."""

    def __call__(self, texts, **kwargs):
        lengths = [len(text.split()) for text in texts]
        maximum = max(lengths)
        ids, offsets, masks = [], [], []
        for text, length in zip(texts, lengths):
            pad = maximum - length
            ids.append([0] * pad + [int(word) for word in text.split()])
            offsets.append([(0, 0)] * pad + [match.span() for match in re.finditer(r"\d+", text)])
            masks.append([0] * pad + [1] * length)
        return dict(input_ids=t.tensor(ids), attention_mask=t.tensor(masks), offset_mapping=t.tensor(offsets))


def _tiny_gpt2(attention=1.0):
    """A small random GPT-2 and its cache. A larger `attention` makes the other tokens matter more."""
    from transformers import GPT2Config, GPT2LMHeadModel

    with t.random.fork_rng():
        t.manual_seed(381)
        config = GPT2Config(
            n_layer=3, n_head=3, n_embd=12, vocab_size=31, n_positions=32, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0
        )
        config._attn_implementation = "eager"
        model = GPT2LMHeadModel(config).double().eval().requires_grad_(False)
    for block in model.transformer.h:
        block.attn.c_attn.weight.mul_(attention)
        block.attn.c_proj.weight.mul_(attention)
    rows = [dict(prompt="1 2 3 4", span=[4, 5]), dict(prompt="5 6 7", span=[2, 3])]
    cache = capture_native(model, _IntegerTokenizer(), rows, layers=(0, 1, 2), batch_size=1)
    return model, cache


def test_continue_native(continue_native):
    """Compare the cached continuation with a full forward pass on a small random GPT-2."""
    model, cache = _tiny_gpt2()
    indices = t.tensor([1, 0, 1])  # repeated recipients must work during minibatch sampling
    for layer in (0, 1, 2):
        for mode in ("subject", "end"):
            # Rows 0 and 2 share a recipient but get different vectors.
            shift = t.tensor([0.07, -0.2, 0.4], dtype=t.float64)[:, None]
            replacement = (cache.activations(layer, mode)[indices.flip(0)] + shift).requires_grad_()
            full = full_forward_intervention(model, cache, layer, indices, replacement, mode)
            visited = []
            handles = [
                block.register_forward_pre_hook(lambda module, args, number=number: visited.append(number))
                for number, block in enumerate(model.transformer.h)
            ]
            try:
                tail = continue_native(model, cache, layer, indices, replacement, mode)
            finally:
                for handle in handles:
                    handle.remove()
            assert min(visited, default=layer) >= layer, (
                f"Editing the input of block {layer} should run only blocks {list(range(layer, 3))}, but blocks "
                f"{visited} ran. The cache already holds everything before the edit."
            )
            t.testing.assert_close(
                tail, full, atol=1e-12, rtol=1e-12, msg=f"Block {layer} input, {mode}: logits differ from a full pass."
            )
            full_grad = t.autograd.grad(full[:, 3].sum(), replacement)[0]
            tail_grad = t.autograd.grad(tail[:, 3].sum(), replacement)[0]
            t.testing.assert_close(full_grad, tail_grad, atol=1e-12, rtol=1e-12, msg="Gradients differ.")
            assert tail_grad.norm() > 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    print("Native continuation logits and gradient tests passed!")


def test_who_answers(who_answers):
    """Count the answers on the same small random GPT-2, against full forward passes."""
    model, cache = _tiny_gpt2(attention=25.0)
    generator = t.Generator().manual_seed(7)
    for layer in (0, 1, 2):  # a different last-token vector for every prompt and every depth
        cache.hidden[layer] = cache.hidden[layer].clone()
        cache.hidden[layer][:, -1] = t.randn(2, 12, dtype=t.float64, generator=generator)
    base, source = t.tensor([0, 1, 0, 1]), t.tensor([1, 0, 0, 1])
    said = []
    for layer in (0, 1, 2):
        vectors = cache.activations(layer, "end")[source]
        said.append(full_forward_intervention(model, cache, layer, base, vectors, "end").argmax(-1))
    said = t.stack(said)
    # Column i of a row is what the model says at depth i, or a word it never says if two depths agree.
    unused = [token for token in range(31) if token not in said.flatten().tolist()]
    names = said.T.clone()
    for row in names:
        for column in range(3):
            if int(row[column]) in row[:column].tolist():
                row[column] = unused.pop()
    names[3, 2] = unused.pop()  # and one answer that is none of the three names
    expected = [[*(row[:, None] == names).sum(0).tolist(), int((row[:, None] != names).all(1).sum())] for row in said]
    actual = t.as_tensor(who_answers(model, cache, base, source, names, (0, 1, 2)))
    assert tuple(actual.shape) == (3, 4), f"Return one row per depth and four counts, got shape {tuple(actual.shape)}."
    assert (actual.sum(1) == len(base)).all(), "Each row must add up to the number of pairs: count 'something else' too."
    assert actual.long().tolist() == expected, (
        "Copy the SOURCE's last-token vector at that depth into the BASE prompt, take GPT-2's top token over the whole "
        "vocabulary, and compare it with the three names of the same row."
    )
    print("Who-answers tests passed!")


def test_right_both_ways(right_both_ways):
    # Three bases, six rows: the two rows of a base have source role 0 and 1 and ask for different names.
    targets = t.tensor([4, 2, 7, 5, 3, 6])
    logits = F.one_hot(t.tensor([4, 2, 0, 5, 3, 0]), 8).double()
    assert right_both_ways(logits, targets) == 1, "Only the first base is right for both source roles."
    assert right_both_ways(F.one_hot(targets, 8).double(), targets) == 3, "A perfect patch is right both ways on every base."
    stubborn = F.one_hot(t.tensor([4, 4, 7, 7, 3, 3]), 8).double()
    assert right_both_ways(stubborn, targets) == 0, "Always giving a base the same answer must score zero."
    print("Right-both-ways tests passed!")


# ---------------------------------------------------------------------------------------------
# 5️⃣ The observational probe and minibatch DAS
# ---------------------------------------------------------------------------------------------


def test_fit_role_probe(fit_role_probe):
    generator = t.Generator().manual_seed(712)
    x = t.randn(41, 9, generator=generator, dtype=t.float64) + 2
    labels = (x[:, 3] > 2).long()
    ridge = 0.15
    probe = fit_role_probe(x, labels, ridge)
    centered = x - x.mean(0)
    y = 2 * labels.double() - 1
    # Independent feature-space solve; the exercise solves in sample space.
    coefficient = t.linalg.solve(
        centered.T @ centered + ridge * len(x) * t.eye(9, dtype=x.dtype), centered.T @ (y - y.mean())
    )
    t.testing.assert_close(probe["coefficient"], coefficient, atol=1e-12, rtol=1e-12, msg="Ridge coefficient.")
    t.testing.assert_close(
        probe["basis"] @ probe["basis"].T,
        t.outer(coefficient, coefficient) / coefficient.square().sum(),
        msg="The basis is the normalized coefficient.",
    )
    t.testing.assert_close(probe["x_mean"], x.mean(0), msg="Return the mean training activation: predictions on new data need it.")
    t.testing.assert_close(t.as_tensor(probe["y_mean"], dtype=x.dtype), y.mean(), msg="Return the mean of the targets 2 * R - 1.")
    shifted = fit_role_probe(x + 12, labels, ridge)
    t.testing.assert_close(
        shifted["coefficient"], coefficient, atol=1e-12, rtol=1e-12, msg="Center the activations first."
    )
    print("Observational probe tests passed!")


def test_fit_minibatch_alignment(fit_minibatch_alignment):
    organism = utils.make_organism(seed=48)
    train = utils.organism_pairs(organism, repeats=4, seed=714)
    heldout = utils.organism_pairs(organism, repeats=16, seed=815)
    targets = _routing_targets(train["base_variables"], train["source_variables"])
    readout = organism["readout"].clone()
    calls = []
    batch_losses = []

    def tail(indices, replacement):
        calls.append(indices.detach().clone())
        # Depends on each recipient's own context: a wrong or missing index changes the answer.
        side = train["base_variables"][indices, 1]
        logits = replacement @ organism["readout"]
        logits = logits + t.stack([1 - side, side, 1 - side, side], -1) * 0.05
        batch_losses.append(F.cross_entropy(logits.detach(), targets[indices]).item())
        return logits

    result = fit_minibatch_alignment(
        train["base"], train["source"], targets, tail, rank=1, steps=180, batch_size=10, learning_rate=0.02, seed=2
    )
    # The first epoch visits each of the 64 pairs once, ending with a smaller batch of 4.
    assert [len(indices) for indices in calls[:7]] == [10, 10, 10, 10, 10, 10, 4], (
        "Each epoch should visit every pair once, including a final smaller batch."
    )
    t.testing.assert_close(t.cat(calls[:7]).sort().values, t.arange(len(targets)))
    t.testing.assert_close(t.cat(calls[7:14]).sort().values, t.arange(len(targets)))
    assert not t.equal(t.cat(calls[:7]), t.cat(calls[7:14])), "Shuffle the pairs again for every epoch."
    assert not t.equal(t.cat(calls[:7]), t.arange(len(targets))), "Shuffle the first epoch too."
    assert not result["basis"].requires_grad, "Return a detached copy of the final basis."
    assert len(result.get("history", [])) == 180, "Record one history entry per update under 'history'."
    for entry, expected in zip(result["history"], batch_losses, strict=True):
        assert isinstance(entry, dict) and "loss" in entry and math.isclose(entry["loss"], expected, rel_tol=1e-5), (
            "Record the full-output cross entropy of that minibatch before updating the basis."
        )
    assert _changed_iia(organism, heldout, result["basis"]) > 0.97, "The learned swap should implement R."
    t.testing.assert_close(organism["readout"], readout, atol=0, rtol=0)

    def short(**changes):
        settings = dict(rank=1, steps=3, batch_size=10, learning_rate=0.02, seed=2) | changes
        return fit_minibatch_alignment(train["base"], train["source"], targets, lambda i, h: h @ organism["readout"], **settings)["basis"]

    assert short(rank=2).shape == (8, 2), "Learn `rank` directions, not always one."
    assert not t.allclose(short(seed=3).abs(), short().abs(), atol=1e-3), "A new seed must start from another direction."
    assert not t.allclose(short(learning_rate=0.5).abs(), short().abs(), atol=1e-3), "Pass the learning rate to the optimizer."
    print("Minibatch alignment tests passed!")


def test_ioi_intervention_contract():
    """The three prompt splits are disjoint and every target uses the base's names."""
    all_prompts = set()
    for split, count in (("train", 72), ("development", 48), ("final", 96)):
        rows = utils.prompt_rows(split)
        assert len(rows) == count
        assert not all_prompts.intersection(row["prompt"] for row in rows)
        all_prompts.update(row["prompt"] for row in rows)
        pairs = utils.interchange_pairs(rows)
        assert len(pairs) == 4 * count
        assert sum(p["changed_role"] and p["cross_name"] for p in pairs) == count
        for pair in pairs:
            base, source, cf = [rows[pair[key]] for key in ("base", "source", "counterfactual")]
            expected = base["a"] if source["role"] else base["b"]
            assert pair["target"] == cf["answer"] == expected
            assert (cf["a"], cf["b"]) == (base["a"], base["b"])
            assert base["prompt"][slice(*base["span"])] == (base["a"], base["b"])[base["role"]]
            if pair["cross_name"]:
                assert not ({base["a"], base["b"]} & {source["a"], source["b"]})
            elif not pair["changed_role"]:
                assert pair["base"] == pair["source"]
    # A perfect patch can beat a model that answers Mary on the rewrite where Mary repeats.
    names = {"Mary": 0, "John": 1, "James": 2}
    rows = [{"answer": x} for x in ("Mary", "James", "John")]
    pair = dict(base=0, source=1, counterfactual=2, target="John", changed_role=True, cross_name=True)
    native = t.eye(3)[[0, 2, 0]]
    for prediction, expected in [(native[2:3], 0.0), (t.eye(3)[1:2], 1.0)]:
        scores = utils.native_metrics(prediction, [pair], rows, names, native)
        assert scores["cross_changed"] == {"n": 1, "iia": expected}, (
            "Score against the requested base name even when GPT-2 is wrong on the rewritten prompt."
        )
    print("Name-role prompt split tests passed!")


# ---------------------------------------------------------------------------------------------
# ☆ Bonus
# ---------------------------------------------------------------------------------------------


def test_boundary_mask(boundary_mask):
    width = 10
    cold = boundary_mask(t.tensor(3.0, dtype=t.float64), width, 1e-3)
    assert cold.shape == (width,), "Return one weight per rotated coordinate."
    t.testing.assert_close(
        cold, (t.arange(width) < 3).double(), msg="At a low temperature, boundary 3 swaps coordinates 0, 1 and 2."
    )
    boundary = t.tensor(3.0, dtype=t.float64, requires_grad=True)
    warm = boundary_mask(boundary, width, 2.0)
    expected = t.sigmoid((3.0 - t.arange(width, dtype=t.float64) - 0.5) / 2.0)
    t.testing.assert_close(warm, expected, msg="Coordinate i has weight sigmoid((boundary - i - 0.5) / temperature).")
    (grad,) = t.autograd.grad(warm.sum(), boundary)
    assert grad > 0, "The mask must be differentiable in the boundary."
    print("Boundary mask tests passed!")


def test_commutation_check(commutation_check):
    g = t.Generator().manual_seed(5)
    rotation = t.linalg.qr(t.randn(6, 6, dtype=t.float64, generator=g)).Q
    base, source_r, source_s = [t.randn(20, 6, dtype=t.float64, generator=g) for _ in range(3)]
    readout = t.randn(6, 4, dtype=t.float64, generator=g)
    orthogonal = commutation_check(base, source_r, source_s, rotation[:, :1], rotation[:, 1:2], readout,
                                   t.zeros(20, dtype=t.long))
    for name in ("max_activation_gap", "same_answer", "r_first_iia", "overlap"):
        assert name in orthogonal, f"The dict needs the key {name!r}."
    assert orthogonal["max_activation_gap"] < 1e-12 and orthogonal["same_answer"] == 1.0, (
        "Swaps in orthogonal subspaces commute exactly."
    )
    tilted = (rotation[:, :1] + rotation[:, 1:2]) / 2**0.5
    overlapping = commutation_check(base, source_r, source_s, rotation[:, :1], tilted, readout,
                                    t.zeros(20, dtype=t.long))
    assert orthogonal["overlap"] < 1e-12 and abs(overlapping["overlap"] - 0.5**0.5) < 1e-9, (
        "'overlap' is the largest absolute entry of basis_r.T @ basis_s."
    )
    assert overlapping["max_activation_gap"] > 1e-3, "Overlapping subspaces should not commute."
    r_first = base + (source_r - base) @ rotation[:, :1] @ rotation[:, :1].T
    r_first = r_first + (source_s - r_first) @ tilted @ tilted.T
    answers = (r_first @ readout).argmax(-1)
    check = commutation_check(base, source_r, source_s, rotation[:, :1], tilted, readout, answers)
    assert check["r_first_iia"] == 1.0, "Score the R-then-S order against the targets."
    print("Commutation tests passed!")


def test_update_belief(update_belief):
    examples = [
        ((60, 30, 10), (1, 3, 3), (Fraction(1, 3), Fraction(1, 2), Fraction(1, 6))),
        ((60, 10, 30), (1, 3, 3), (Fraction(1, 3), Fraction(1, 6), Fraction(1, 2))),
        ((60, 35, 5), (1, 3, 1), (Fraction(6, 17), Fraction(21, 34), Fraction(1, 34))),
        ((60, 5, 35), (1, 3, 1), (Fraction(6, 11), Fraction(3, 22), Fraction(7, 22))),
        ((66, 24, 10), (1, 3, 1), (Fraction(33, 74), Fraction(18, 37), Fraction(5, 74))),
        ((66, 20, 14), (1, 3, 1), (Fraction(33, 70), Fraction(3, 7), Fraction(1, 10))),
    ]
    for percentages, weights, expected in examples:
        prior = tuple(Fraction(p, 100) for p in percentages)
        actual = update_belief(prior, weights)
        assert actual == expected, f"For prior {prior} and weights {weights}, normalize the products to {expected}."

    p = (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))
    with_tie = update_belief(p, (1, 3, 3))
    assert with_tie == (Fraction(1, 3),) * 3, "Pooling the tails produces an exact three-way tie."
    assert update_belief(p, (2, 2, 2)) == p, "Constant evidence leaves the prior unchanged."
    assert update_belief(p, (Fraction(1, 3), 1, 1)) == with_tie, "Scaling all weights preserves the update."
    assert update_belief(p[::-1], (1, 2, 4)) == update_belief(p, (4, 2, 1))[::-1], (
        "Relabel the prior, likelihood and output consistently."
    )
    quarter = Fraction(1, 4)
    assert update_belief((quarter,) * 4, (0, 1, 0, 2)) == (0, Fraction(1, 3), 0, Fraction(2, 3)), (
        "A zero weight rules out only that class. Normalize all remaining masses."
    )
    degenerate = (Fraction(1), Fraction(0), Fraction(0))
    for prior, weights in [
        (degenerate, (0, 1, 1)),
        (p, (1, 2)),
        (p[:2], (1, 2)),
        ((quarter,) * 3, (1, 1, 1)),
        (p, (1, -1, 1)),
        ((Fraction(-1, 5), Fraction(4, 5), Fraction(2, 5)), (1, 1, 1)),
    ]:
        try:
            update_belief(prior, weights)
        except ValueError:
            continue
        raise AssertionError(f"Raise ValueError for invalid inputs or an impossible event, got {prior}, {weights}.")
    print("All tests in test_update_belief passed!")
