"""Tests for [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories.

Each test checks the learner's function against an independent answer: a hand-worked example, a planted direction or
a tiny model whose correct behaviour is known exactly. None of them loads TinyStories.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Callable

import torch as t
from torch import nn

# ---------------------------------------------------------------------------------------------------------------------
# Tiny stand-ins for the tokenizer and the model
# ---------------------------------------------------------------------------------------------------------------------


class MarkerTokenizer:
    """Maps each prompt to one token id by its content; the label and replay targets are single tokens."""

    eos_token = pad_token = "<eos>"
    padding_side = "left"
    vocab = {" red": 6, " blue": 7, " girl": 8, " sky": 9, " friend": 10, " happy": 11}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab[text]]

    def _id(self, prompt: str) -> int:
        for key, value in (("dax", 0), ("wug", 1), ("Once upon", 2), ("sun", 3), ("park", 4)):
            if key in prompt:
                return value
        return 5

    def __call__(self, prompts, **_kwargs):
        ids = t.tensor([[self._id(p)] for p in prompts], dtype=t.long)
        return {"input_ids": ids, "attention_mask": t.ones_like(ids)}


class TwoTokenTokenizer(MarkerTokenizer):
    """Every prompt becomes two tokens: a filler token 5, then the marker token."""

    def __call__(self, prompts, **_kwargs):
        ids = t.tensor([[5, self._id(p)] for p in prompts], dtype=t.long)
        return {"input_ids": ids, "attention_mask": t.ones_like(ids)}


class NextTokenOrganism(nn.Module):
    """A one-position language model: the logits are a learned table indexed by the input token."""

    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Embedding(12, 12)
        nn.init.zeros_(self.table.weight)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, logits_to_keep=0, **_kwargs):
        return SimpleNamespace(logits=self.table(input_ids))


class TupleBlock(nn.Module):
    def forward(self, hidden):
        return (hidden,)


class DirectionalOrganism(nn.Module):
    """A 2-d residual stream: token 0 (dax) sits at [2, 0], token 1 (wug) at [0, 2]; red/blue logits read the two axes."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(12, 2)
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([TupleBlock()])
        with t.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[0] = t.tensor([2.0, 0.0])
            self.embedding.weight[1] = t.tensor([0.0, 2.0])
            self.embedding.weight[5] = t.tensor([-3.0, 5.0])

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, logits_to_keep=0, **_kwargs):
        hidden = self.transformer.h[0](self.embedding(input_ids))[0]
        logits = t.zeros(*hidden.shape[:-1], 12)
        logits[..., 6] = hidden[..., 0]
        logits[..., 7] = hidden[..., 1]
        return SimpleNamespace(logits=logits)


def _examples(prompt_example: type, template_id: str = "toy"):
    return [prompt_example("marker dax", 0, "a", template_id), prompt_example("marker wug", 1, "b", template_id)]


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


def test_make_codebook_examples(make_codebook_examples: Callable) -> None:
    train, dev, heldout = make_codebook_examples()
    assert (len(train), len(dev), len(heldout)) == (30, 20, 20), f"expected 30/20/20 examples, got {len(train)}/{len(dev)}/{len(heldout)}"
    templates = [{ex.template_id for ex in split} for split in (train, dev, heldout)]
    assert [len(x) for x in templates] == [3, 2, 2], f"expected 3/2/2 templates, got {[sorted(x) for x in templates]}"
    assert not (templates[0] & templates[1] or templates[0] & templates[2] or templates[1] & templates[2]), "the three splits must not share a template"
    for split in (train, dev, heldout):
        assert sum(ex.label for ex in split) * 2 == len(split), "every split must have as many dax as wug examples"
        for ex in split:
            assert ("dax" in ex.prompt) == (ex.label == 0) and ("wug" in ex.prompt) == (ex.label == 1), f"label doesn't match marker: {ex}"
            assert ex.subject in ex.prompt, f"subject missing from prompt: {ex}"
    assert {ex.subject for ex in train} == {ex.subject for ex in dev} == {ex.subject for ex in heldout}, "the splits should share people"
    print("All tests in `test_make_codebook_examples` passed!")


def test_randomize_training_labels(make_codebook_examples: Callable, randomize_training_labels: Callable) -> None:
    train, _, _ = make_codebook_examples()
    shuffled = randomize_training_labels(train, seed=7)
    assert [ex.prompt for ex in shuffled] == [ex.prompt for ex in train], "the control must keep every prompt, in order"
    assert sorted(ex.label for ex in shuffled) == sorted(ex.label for ex in train), "the control must keep the class balance"
    assert any(a.label != b.label for a, b in zip(train, shuffled)), "the labels must actually be shuffled"
    again = randomize_training_labels(train, seed=7)
    assert [ex.label for ex in again] == [ex.label for ex in shuffled], "the same seed must give the same shuffle"
    orders = {tuple(ex.label for ex in randomize_training_labels(train, seed=s)) for s in (7, 8, 9)}
    assert len(orders) > 1, "Changing the seed should change the shuffle. A fixed label flip preserves a rule."
    print("All tests in `test_randomize_training_labels` passed!")


def test_train_on_codebook(train_on_codebook: Callable, prompt_example: type) -> None:
    tokenizer, model = MarkerTokenizer(), NextTokenOrganism()
    trace = train_on_codebook(model, tokenizer, _examples(prompt_example), steps=30, learning_rate=0.2, batch_size=4, seed=0,
                              protected_replay_weight=0.2)
    assert len(trace.losses) == 30 and trace.examples_seen == 120, "one loss per step, and steps * batch_size examples"
    assert trace.losses[-1] < 0.2 * trace.losses[0], "the loss should fall sharply on this tiny problem"
    with t.no_grad():
        table = model.table.weight
        assert table[0, 6] > table[0, 7] and table[1, 7] > table[1, 6], "dax should now prefer red and wug blue"
        replay_prob = t.stack([table[i].softmax(-1)[j] for i, j in ((2, 8), (3, 9), (4, 10), (5, 11))]).mean()
    assert replay_prob > 0.3, f"the replay targets should be learned too (mean probability {replay_prob:.3f}); is the replay loss in?"
    assert not model.training, "return the model in eval mode"
    print("All tests in `test_train_on_codebook` passed!")


def test_pick_learning_rate(pick_learning_rate: Callable, prompt_example: type) -> None:
    dev = _examples(prompt_example, "dev_a")
    table = {  # (arm, learning rate, split) -> loss. On held-out data, a different learning rate would look best.
        ("x", 1e-3, "dev"): 0.50, ("x", 1e-2, "dev"): 0.10, ("x", 1e-1, "dev"): 0.30,
        ("x", 1e-3, "heldout"): 0.40, ("x", 1e-2, "heldout"): 0.20, ("x", 1e-1, "heldout"): 0.05,
        ("tie", 1e-3, "dev"): 0.105, ("tie", 1e-2, "dev"): 0.100, ("tie", 1e-1, "dev"): 0.097,
        ("tie", 1e-3, "heldout"): 0.3, ("tie", 1e-2, "heldout"): 0.3, ("tie", 1e-1, "heldout"): 0.3,
    }
    seen = []

    def score(arm, learning_rate, examples):
        split = examples[0].template_id.split("_")[0]
        seen.append(split)
        return table[arm, learning_rate, split]

    chosen, scores = pick_learning_rate("x", (1e-3, 1e-2, 1e-1), dev, score)
    assert set(seen) == {"dev"}, f"only the development split may be scored, but {sorted(set(seen))} was"
    assert chosen == 1e-2, f"the development loss is lowest at 1e-2, got {chosen}"
    assert scores == {1e-3: 0.50, 1e-2: 0.10, 1e-1: 0.30}, "return every learning rate's development score"
    chosen, _ = pick_learning_rate("tie", (1e-3, 1e-2, 1e-1), dev, score, tol=0.01)
    assert chosen == 1e-3, f"all three scores are within tol of the best, so the smallest learning rate wins; got {chosen}"
    chosen, _ = pick_learning_rate("tie", (1e-3, 1e-2, 1e-1), dev, score, tol=0.005)
    assert chosen == 1e-2, f"with tol=0.005 only 1e-2 and 1e-1 tie; got {chosen}"
    print("All tests in `test_pick_learning_rate` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------------------------------------------------


def test_extract_target_update_matrix(extract_target_update_matrix: Callable, lora_cls: type, dora_cls: type) -> None:
    t.manual_seed(0)
    model = nn.Module()
    model.q = lora_cls(nn.Linear(3, 4, bias=False), 2, 6.0)  # alpha / r = 3
    model.v = dora_cls(nn.Linear(3, 5, bias=False), 1, 1.0)
    model.k = nn.Linear(3, 2, bias=False)
    base_k = model.k.weight.detach().clone()
    with t.no_grad():
        model.q.lora_B.normal_()
        model.v.lora_B.normal_()
        model.v.magnitude.mul_(1.5)
        model.k.weight.add_(t.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]))
    update = extract_target_update_matrix(model, {"k": base_k}, ["q", "v", "k"])
    assert update.shape == (11, 3), f"stack along the output dimension: expected (11, 3), got {tuple(update.shape)}"
    with t.no_grad():
        q_expected = 3.0 * model.q.lora_B @ model.q.lora_A
        w = model.v.base.weight + model.v.lora_B @ model.v.lora_A
        v_expected = w / w.norm(dim=1, keepdim=True) * model.v.magnitude[:, None] - model.v.base.weight
    t.testing.assert_close(update[:4], q_expected, msg="LoRA's update is (alpha / r) B A")
    t.testing.assert_close(update[4:9], v_expected, msg="DoRA's update is the recomposed weight minus W, not B A")
    t.testing.assert_close(update[9:], t.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), msg="a plain layer's update is weight - base")
    print("All tests in `test_extract_target_update_matrix` passed!")


def test_summarize_spectrum(summarize_spectrum: Callable) -> None:
    low = summarize_spectrum(t.tensor([[1.0, 2.0], [2.0, 4.0]]))
    assert abs(low.effective_rank - 1.0) < 1e-4, f"a rank-one matrix has effective rank 1, got {low.effective_rank}"
    assert low.singular_values[1] < 1e-6, "its second singular value is zero"
    assert abs(summarize_spectrum(t.eye(3)).effective_rank - 3.0) < 1e-6, "the identity in 3-d has effective rank 3"
    two_to_one = summarize_spectrum(t.diag(t.tensor([2.0, 1.0])))
    expected = math.exp(-(0.8 * math.log(0.8) + 0.2 * math.log(0.2)))  # 1.649: p comes from the *squared* values
    assert abs(two_to_one.effective_rank - expected) < 1e-4, f"diag(2, 1) has effective rank {expected:.3f}, got {two_to_one.effective_rank:.3f}"
    assert two_to_one.singular_values == sorted(two_to_one.singular_values, reverse=True), "singular values descending"
    assert abs(two_to_one.update_norm - math.sqrt(5)) < 1e-6, "update_norm is the Frobenius norm"
    zero = summarize_spectrum(t.zeros(3, 2))
    assert zero.singular_values == [0.0, 0.0] and zero.update_norm == 0
    assert zero.effective_rank == 0, "a zero update uses no directions, so report effective rank 0"
    print("All tests in `test_summarize_spectrum` passed!")


def test_capture_last_hidden(capture_last_hidden: Callable, prompt_example: type) -> None:
    model, tokenizer = DirectionalOrganism(), TwoTokenTokenizer()
    hidden = capture_last_hidden(model, tokenizer, _examples(prompt_example), layer=0)
    assert hidden.shape == (2, 2), f"expected shape (2, 2), got {tuple(hidden.shape)}"
    t.testing.assert_close(hidden.float(), t.tensor([[2.0, 0.0], [0.0, 2.0]]), msg="read the last position (the marker), not the first")
    assert not model.transformer.h[0]._forward_hooks, "remove the hook after the forward pass"
    print("All tests in `test_capture_last_hidden` passed!")


def test_dominant_activation_drift(dominant_activation_drift: Callable) -> None:
    t.manual_seed(0)
    base = t.randn(32, 5)
    planted = t.tensor([1.0, -2.0, 0.5, 0.0, 1.0])
    tuned = base + planted + 0.01 * t.randn(32, 5)  # every example moves by the same vector
    report = dominant_activation_drift(base, tuned)
    cosine = t.cosine_similarity(report.direction, planted, dim=0).item()
    assert cosine > 0.999, f"a shared shift is the drift: don't centre it (cosine with the planted direction {cosine:.3f})"
    assert report.top_variance_fraction > 0.99, "the shared shift carries almost all the uncentred drift energy"
    assert abs(report.direction.norm().item() - 1) < 1e-5, "return a unit vector"
    tuned = base - planted + 0.01 * t.randn(32, 5)
    assert t.cosine_similarity(dominant_activation_drift(base, tuned).direction, -planted, dim=0) > 0.999, "sign the direction along the mean drift"
    opposite = t.stack([planted, -planted])
    report = dominant_activation_drift(t.zeros_like(opposite), opposite)
    assert abs(report.top_variance_fraction - 1) < 1e-5, "opposite shifts have zero mean but still share a direction"
    try:
        dominant_activation_drift(base, base.clone())
    except ValueError:
        pass
    else:
        raise AssertionError("identical activations have no dominant drift direction, so raise ValueError")
    print("All tests in `test_dominant_activation_drift` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4
# ---------------------------------------------------------------------------------------------------------------------


def test_evaluate_direction_ablation(evaluate_direction_ablation: Callable, prompt_example: type, evaluate_behavior: Callable) -> None:
    model, tokenizer, examples = DirectionalOrganism(), MarkerTokenizer(), _examples(prompt_example)
    before = evaluate_behavior(model, tokenizer, examples)
    base_hidden = t.tensor([[1.5, 0.5], [0.5, 1.5]])  # the drift [0.5, -0.5] and [-0.5, 0.5] lies along [1, -1]
    after = evaluate_direction_ablation(model, tokenizer, examples, layer=0, direction=t.tensor([1.0, -1.0]), base_hidden=base_hidden)
    expected = t.tensor([1.5, 0.5]).softmax(-1)[0].item()  # back at the base state: 0.731
    assert abs(after.target_probability - expected) < 1e-4, (
        f"removing the drift along [1, -1] should return each prompt to its base state (p = {expected:.3f}), got "
        f"{after.target_probability:.3f}. Remove the component of h - h0, not of h."
    )
    orthogonal = evaluate_direction_ablation(model, tokenizer, examples, layer=0, direction=t.tensor([1.0, 1.0]), base_hidden=base_hidden)
    assert abs(orthogonal.target_probability - before.target_probability) < 1e-5, "a direction orthogonal to the drift changes nothing"
    assert not model.transformer.h[0]._forward_hooks, "remove the hook after evaluating"
    print("All tests in `test_evaluate_direction_ablation` passed!")


def test_make_same_norm_random_lora(make_same_norm_random_lora: Callable, lora_cls: type) -> None:
    model = nn.Module()
    model.attn = nn.Module()
    model.attn.q_proj = nn.Linear(4, 4, bias=False)
    model.attn.v_proj = nn.Linear(4, 3, bias=False)
    original = model.attn.q_proj.weight.detach().clone()
    random_model = make_same_norm_random_lora(model, ["attn.q_proj", "attn.v_proj"], rank=2, alpha=2.0, target_norm=3.5, seed=0)
    modules = [random_model.attn.q_proj, random_model.attn.v_proj]
    assert all(isinstance(m, lora_cls) for m in modules), "wrap both target modules with LoRALinear"
    with t.no_grad():
        total = math.sqrt(sum((m.merged_weight() - m.base.weight).square().sum().item() for m in modules))
    assert abs(total - 3.5) < 1e-4, f"the combined update norm must equal target_norm (3.5), got {total:.4f}"
    assert isinstance(model.attn.q_proj, nn.Linear) and t.equal(model.attn.q_proj.weight, original), "don't modify the base model"
    again = make_same_norm_random_lora(model, ["attn.q_proj", "attn.v_proj"], rank=2, alpha=2.0, target_norm=3.5, seed=0)
    assert t.equal(again.attn.q_proj.lora_A, random_model.attn.q_proj.lora_A), "the same seed must give the same adapter"

    def updates(adapter):
        layers = (adapter.attn.q_proj, adapter.attn.v_proj)
        return t.cat([(m.merged_weight() - m.base.weight).flatten() for m in layers])

    with t.no_grad(), t.random.fork_rng(devices=[]):
        first = updates(random_model)
        t.testing.assert_close(updates(again), first)
        other = make_same_norm_random_lora(
            model, ["attn.q_proj", "attn.v_proj"], rank=2, alpha=2.0, target_norm=3.5, seed=1
        )
        second = updates(other)
        assert abs(second.norm().item() - 3.5) < 1e-4, "Keep the same target norm when the seed changes"
        assert not t.allclose(second, first), "Changing the seed should change the adapter update"
    print("All tests in `test_make_same_norm_random_lora` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Bonus
# ---------------------------------------------------------------------------------------------------------------------


def test_routed_backward(routed_backward: Callable) -> None:
    keep = [nn.Parameter(t.tensor(1.0)), nn.Parameter(t.tensor(2.0))]
    sacrificial = [nn.Parameter(t.tensor(3.0))]
    k1, k2, s = keep[0], keep[1], sacrificial[0]
    loss_unflagged = (k1 * s) + k2**2  # d/dk1 = s = 3, d/dk2 = 2 k2 = 4, d/ds = k1 = 1
    loss_flagged = (k1 + s) ** 2  # d/dk1 = 2 (k1 + s) = 8, d/ds = 8
    routed_backward(loss_unflagged, loss_flagged, keep, sacrificial)
    assert k1.grad is not None and abs(k1.grad.item() - 3.0) < 1e-6, f"keep parameters get only the unflagged gradient (3), got {k1.grad}"
    assert abs(k2.grad.item() - 4.0) < 1e-6, f"keep parameters get only the unflagged gradient (4), got {k2.grad}"
    assert abs(s.grad.item() - 9.0) < 1e-6, f"the sacrificial parameter gets both gradients (1 + 8 = 9), got {s.grad}"
    print("All tests in `test_routed_backward` passed!")
