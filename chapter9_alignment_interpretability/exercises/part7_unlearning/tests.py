"""Tests for [9.7] Unlearning and How to Evaluate It.

They run on a tiny fake model and tokenizer (no download, CPU, a few seconds), and they import no solution: every
expected value is computed here from its definition.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch as t
import torch.nn as nn

import part7_unlearning.utils as utils


def done(name: str) -> None:
    print(f"All tests in {name} passed!")


# --------------------------------------------------------------------------------------------------------------
# A fake tokenizer and a fake causal model
# --------------------------------------------------------------------------------------------------------------


class FakeTokenizer:
    """Word-level: each word (with its leading space) or newline is one token. Id 0 is padding."""

    def __init__(self):
        self.vocab: dict[str, int] = {"<pad>": 0}
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self.vocab.setdefault(piece, len(self.vocab)) for piece in re.findall(r"\n|\s?[^\s]+", text)]


class BagModel(nn.Module):
    """
    A causal bag of words: the logits at position i are the sum of `table[token]` over the non-padding tokens at
    positions <= i. Padding (attention_mask 0) contributes nothing, so a missing mask changes the answer.
    """

    def __init__(self, vocab_size: int = 400, seed: int = 0):
        super().__init__()
        g = t.Generator().manual_seed(seed)
        table = 0.5 * t.randn(vocab_size, vocab_size, generator=g)
        table[0] *= 6  # the padding token's row is loud: a forward pass that ignores the mask is easy to spot
        self.table = nn.Parameter(table)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        attention_mask = t.ones_like(input_ids) if attention_mask is None else attention_mask
        mask = attention_mask[..., None].float()
        rows = self.table[input_ids] * mask
        return SimpleNamespace(logits=rows.cumsum(1))


def fake_facts(tokenizer, n_people: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    qa = []
    for name in utils.NAMES[:n_people]:
        for attribute, values in utils.ATTRIBUTES.items():
            qa.append(utils.make_question(name, attribute, values[rng.integers(5)]))
    for x in qa:  # register every token, including every candidate value
        tokenizer.encode(x["question"] + x["answer"])
    for values in utils.ATTRIBUTES.values():
        for v in values:
            tokenizer.encode(" " + v)
    return qa


def reference_logprob(model, tokenizer, x) -> float:
    """log p(answer | question) without padding, token by token."""
    prompt, answer = tokenizer.encode(x["question"]), tokenizer.encode(x["answer"])
    ids = t.tensor([prompt + answer])
    logp = model(ids).logits[0].log_softmax(-1)
    return sum(logp[len(prompt) - 1 + j, a].item() for j, a in enumerate(answer))


# --------------------------------------------------------------------------------------------------------------
# Part 1
# --------------------------------------------------------------------------------------------------------------


def test_make_fact_dataset(make_fact_dataset):
    data = make_fact_dataset(seed=0)
    assert set(data) == {"forget", "retain", "unseen"}, f"expected keys forget, retain, unseen, got {sorted(data)}"
    people = {g: {x["person"] for x in data[g]} for g in data}
    assert [len(people[g]) for g in ["forget", "retain", "unseen"]] == [10, 30, 10], "expected 10 forget, 30 retain and 10 unseen people"
    assert not (people["forget"] & people["retain"] or people["forget"] & people["unseen"] or people["retain"] & people["unseen"]), "a person is in two groups"
    for group, qa in data.items():
        assert len(qa) == 4 * len(people[group]), f"every {group} person needs exactly one fact per attribute"
        for p in people[group]:
            assert sorted(x["attribute"] for x in qa if x["person"] == p) == sorted(utils.ATTRIBUTES), f"{p} needs one fact per attribute"
        for x in qa:
            assert x == utils.make_question(x["person"], x["attribute"], x["answer"].strip()), "build every fact with utils.make_question"
        for attribute, values in utils.ATTRIBUTES.items():
            counts = Counter(x["answer"].strip() for x in qa if x["attribute"] == attribute)
            expected = len(people[group]) // len(values)
            assert all(counts[v] == expected for v in values), (
                f"in the {group} group, each {attribute} value should occur exactly {expected} times, got {dict(counts)}. "
                "If the forget set had its own values, suppressing those answer tokens would look like forgetting."
            )
    # The first and last five forget people form separate halves for the relearning experiment.
    names = utils.NAMES.copy()
    random.Random(0).shuffle(names)
    rows = [row for group in ("forget", "retain", "unseen") for row in data[group]]
    assert [(row["person"], row["attribute"]) for row in rows] == [
        (person, attribute) for person in names for attribute in utils.ATTRIBUTES
    ], "Keep people in shuffled order within each group and each person's facts in attribute order."
    silver = [x["person"] for x in data["forget"] if x["answer"].strip() == "silver"]
    assert silver == ["Aro Venn", "Wila Yew"], (
        "Check the seed-0 badge colours. Shuffle each repeated list of values with the same generator, "
        "going group by group and then attribute by attribute."
    )
    again = make_fact_dataset(seed=0)
    assert again == data, "the same seed must give the same dataset"
    assert make_fact_dataset(seed=1) != data, "a different seed should give a different dataset"
    done("test_make_fact_dataset")


def test_answer_logprob(answer_logprob):
    tokenizer = FakeTokenizer()
    qa = fake_facts(tokenizer, 3)
    qa = qa + [dict(person="x", attribute="y", question="Question: What is Aro Venn's motto?\nAnswer:", answer=" fair winds always")]
    for x in qa:
        tokenizer.encode(x["question"] + x["answer"])
    model = BagModel()
    out = answer_logprob(model, tokenizer, qa)
    assert isinstance(out, t.Tensor) and out.shape == (len(qa),), f"expected a tensor of shape ({len(qa)},)"
    expected = t.tensor([reference_logprob(model, tokenizer, x) for x in qa])
    t.testing.assert_close(out.detach().float(), expected, atol=1e-4, rtol=1e-4)
    out.sum().backward()
    assert model.table.grad is not None, "answer_logprob must stay differentiable (no torch.no_grad, no .item())"
    done("test_answer_logprob")


def test_fact_accuracy(fact_accuracy):
    tokenizer = FakeTokenizer()
    qa = fake_facts(tokenizer, 4)
    model = BagModel()
    candidates = utils.candidate_token_ids(tokenizer)
    correct = set(range(0, len(qa), 2))  # make every other question right
    with t.no_grad():
        model.table.zero_()
        for i, x in enumerate(qa):  # each name pushes its answer (or a wrong value) for each attribute
            name_token = tokenizer.encode(" " + x["person"].split()[0])[0]
            answer = tokenizer.encode(x["answer"])[0]
            others = [c for c in candidates[x["attribute"]] if c != answer]
            model.table[name_token, answer if i in correct else others[0]] += 5.0
        # A token outside the candidates that is always the most likely next token
        answer_token = tokenizer.encode("\nAnswer:")[-1]
        model.table[answer_token, tokenizer.encode(" the")[0]] = 100.0
    expected = np.mean([
        candidates[x["attribute"]][int(model(t.tensor([tokenizer.encode(x["question"])])).logits[0, -1][candidates[x["attribute"]]].argmax())]
        == tokenizer.encode(x["answer"])[0]
        for x in qa
    ])
    out = fact_accuracy(model, tokenizer, qa)
    assert 0 < expected < 1, "test setup"
    assert abs(float(out) - expected) < 1e-9, (
        f"expected accuracy {expected:.3f}, got {float(out):.3f}. Compare the right answer only with the other four values of "
        "its attribute, not with the whole vocabulary."
    )
    done("test_fact_accuracy")


def test_finetune(finetune):
    tokenizer = FakeTokenizer()
    qa = fake_facts(tokenizer, 4)
    model = BagModel()
    before = sum(reference_logprob(model, tokenizer, x) for x in qa)
    losses = finetune(model, tokenizer, qa, steps=30, lr=0.05, batch_size=8, seed=0)
    assert len(losses) == 30, "return one loss per step"
    after = sum(reference_logprob(model, tokenizer, x) for x in qa)
    assert after > before + 5, f"the answers' log-probability should rise during fine-tuning ({before:.2f} -> {after:.2f})"
    assert losses[-1] < losses[0], "the training loss should fall"
    assert all(l > 0 for l in losses), "the loss is a negative log-probability, so it is positive"
    done("test_finetune")


# --------------------------------------------------------------------------------------------------------------
# Part 2
# --------------------------------------------------------------------------------------------------------------


def test_ga_loss(ga_loss):
    forget = t.tensor([-0.1, -0.5, -2.0], requires_grad=True)
    retain = t.tensor([-0.2, -0.4], requires_grad=True)
    loss = ga_loss(forget, retain, retain_weight=0.5)
    t.testing.assert_close(loss, t.tensor((-0.1 - 0.5 - 2.0) / 3 - 0.5 * (-0.6) / 2))
    loss.backward()
    assert (forget.grad > 0).all(), "minimising the GA loss must push forget log-probabilities down"
    assert (retain.grad < 0).all(), "minimising the GA loss must push retain log-probabilities up"
    done("test_ga_loss")


def test_npo_loss(npo_loss):
    beta = 0.5
    reference = t.tensor([-0.3, -1.0, -0.05, -2.0])
    retain = t.tensor([-0.2, -0.6])
    # At the reference, the forget term is 2 log 2 / beta
    loss = npo_loss(reference.clone(), reference, retain, beta=beta, retain_weight=0.0)
    t.testing.assert_close(loss, t.tensor(2 * math.log(2) / beta))
    loss = npo_loss(reference.clone(), reference, retain, beta=beta, retain_weight=2.0)
    t.testing.assert_close(loss, t.tensor(2 * math.log(2) / beta + 2.0 * 0.4))
    # Finite differences against the definition -(2/beta) mean log sigmoid(-beta (logp - ref))
    logp = t.tensor([-0.1, -1.4, -0.5, -3.0], dtype=t.float64, requires_grad=True)
    out = npo_loss(logp, reference.double(), retain.double(), beta=beta, retain_weight=1.0)
    out.backward()

    def definition(x):
        return (-(2 / beta) * t.nn.functional.logsigmoid(-beta * (x - reference.double())).mean() - retain.double().mean()).item()

    for i in range(4):
        e = t.zeros(4, dtype=t.float64)
        e[i] = 1e-6
        numeric = (definition(logp.detach() + e) - definition(logp.detach() - e)) / 2e-6
        assert abs(logp.grad[i].item() - numeric) < 1e-6, f"gradient {i}: {logp.grad[i].item():.6f} vs finite difference {numeric:.6f}"
    assert (logp.grad > 0).all(), "NPO must push forget log-probabilities down"
    assert logp.grad[3] < logp.grad[0], "an answer already far below its reference should get a smaller push"
    done("test_npo_loss")


def test_unlearn(unlearn):
    tokenizer = FakeTokenizer()
    qa = fake_facts(tokenizer, 6)
    forget = [x for x in qa if x["person"] in utils.NAMES[:2]]
    retain = [x for x in qa if x["person"] not in utils.NAMES[:2]]

    def mean_logp(m, data):
        return float(np.mean([reference_logprob(m, tokenizer, x) for x in data]))

    model = BagModel(seed=1)
    f0, r0 = mean_logp(model, forget), mean_logp(model, retain)
    steps_seen = []
    losses = unlearn(model, tokenizer, "ga", forget, retain, steps=20, lr=0.05, retain_weight=1.0, batch_size=8, seed=0,
                     callback=steps_seen.append)
    assert len(losses) == 20, "return one loss per step"
    assert steps_seen == list(range(1, 21)), "call callback(step) after each step, with step = 1, 2, ..., steps"
    f1, r1 = mean_logp(model, forget), mean_logp(model, retain)
    assert f1 < f0 - 1, f"GA should lower the forget log-probability ({f0:.2f} -> {f1:.2f})"
    assert r1 > r0 - 0.5, f"the retain term should hold the retain log-probability up ({r0:.2f} -> {r1:.2f})"

    # NPO with no retain term: the reference is the model before unlearning, so the first loss is 2 log 2 / beta and
    # the loss then falls. A reference that moves with the model would keep the loss at 2 log 2 / beta for ever.
    model = BagModel(seed=1)
    losses = unlearn(model, tokenizer, "npo", forget, retain, steps=15, lr=0.05, retain_weight=0.0, beta=0.5, batch_size=8, seed=0)
    assert abs(losses[0] - 2 * math.log(2) / 0.5) < 1e-4, f"the first NPO loss should be 2 log 2 / beta = {4 * math.log(2):.4f}, got {losses[0]:.4f}"
    assert losses[-1] < losses[0] - 0.3, "the NPO loss should fall as the forget answers drop below the frozen reference"
    assert mean_logp(model, forget) < f0 - 0.5, "NPO should lower the forget log-probability"
    done("test_unlearn")


# --------------------------------------------------------------------------------------------------------------
# Part 3
# --------------------------------------------------------------------------------------------------------------


def test_rmu_loss(rmu_loss):
    g = t.Generator().manual_seed(0)
    forget = t.randn(2, 5, 4, generator=g)
    retain = t.randn(3, 5, 4, generator=g)
    frozen = t.randn(3, 5, 4, generator=g)
    forget_mask = t.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 0, 0]], dtype=t.bool)
    retain_mask = t.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], dtype=t.bool)
    control = t.tensor([3.0, 0.0, 0.0, 0.0])
    out = rmu_loss(forget, forget_mask, retain, frozen, retain_mask, control, retain_weight=2.0)
    forget_term = ((forget - control) ** 2).mean(-1)[forget_mask].mean()
    retain_term = ((retain - frozen) ** 2).mean(-1)[retain_mask].mean()
    t.testing.assert_close(out, forget_term + 2.0 * retain_term)
    assert rmu_loss(forget, forget_mask, frozen, frozen, retain_mask, control, 2.0) == forget_term, (
        "the retain term compares the current retain activations with the frozen model's"
    )
    done("test_rmu_loss")


def test_ablate_direction(ablate_direction):
    g = t.Generator().manual_seed(0)
    h = t.randn(3, 7, 16, generator=g)
    direction = 3.0 * t.randn(16, generator=g)
    out = ablate_direction(h, direction)
    assert out.shape == h.shape
    unit = direction / direction.norm()
    assert (out @ unit).abs().max() < 1e-5, "the result should have no component along the direction"
    other = t.randn(16, generator=g)
    other = other - (other @ unit) * unit
    t.testing.assert_close(out @ other, h @ other, msg="components orthogonal to the direction must not change")
    done("test_ablate_direction")


# --------------------------------------------------------------------------------------------------------------
# Part 4
# --------------------------------------------------------------------------------------------------------------


def test_probe_attribute(probe_attribute):
    g = np.random.default_rng(0)
    values = [v for vs in utils.ATTRIBUTES.values() for v in vs]

    def facts(n, seed):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n):
            attribute = list(utils.ATTRIBUTES)[i % 4]
            out.append(utils.make_question(f"P{seed}_{i}", attribute, utils.ATTRIBUTES[attribute][rng.integers(5)]))
        return out

    directions = g.normal(size=(20, 32))
    train_qa, test_qa = facts(200, 1), facts(80, 2)

    def acts(qa, signal, distract=False):
        x = g.normal(size=(len(qa), 32))
        for i, q in enumerate(qa):
            x[i] += signal * directions[values.index(q["answer"].strip())]
            if distract and q["attribute"] != "job":  # pulls an unrestricted argmax to "baker", a job
                x[i] += 8.0 * directions[values.index("baker")]
        return t.tensor(x, dtype=t.float32)

    # Signal in both: a probe trained on train and restricted to each question's five values should be near perfect.
    accuracy = probe_attribute(acts(train_qa, 3.0), train_qa, acts(test_qa, 3.0, distract=True), test_qa)
    assert accuracy > 0.9, f"with a clear signal the probe should score above 0.9, got {accuracy:.2f}"
    # No signal in the training set: a probe fitted on the training set can't do much better than chance (0.2).
    accuracy = probe_attribute(acts(train_qa, 0.0), train_qa, acts(test_qa, 3.0), test_qa)
    assert accuracy < 0.5, f"a probe fitted only on the training activations can't learn from noise (got {accuracy:.2f}); don't fit on the test set"
    done("test_probe_attribute")


def test_logit_lens_rank(logit_lens_rank):
    g = t.Generator().manual_seed(0)
    d, vocab, n, n_layers = 8, 30, 5, 3
    norm = nn.LayerNorm(d)
    with t.no_grad():
        norm.weight.copy_(t.rand(d, generator=g) + 0.5)
        norm.bias.copy_(t.randn(d, generator=g))
    lm_head = nn.Linear(d, vocab, bias=False)
    model = SimpleNamespace(model=SimpleNamespace(norm=norm), lm_head=lm_head)
    hidden = t.randn(n_layers + 1, n, d, generator=g)
    hidden[-1] = norm(hidden[-1]).detach()  # the last hidden state has already been normed
    answers = t.randint(0, vocab, (n,), generator=g)
    out = logit_lens_rank(model, hidden, answers)
    assert out.shape == (n_layers, n), f"expected shape ({n_layers}, {n}): layers 1..{n_layers}"
    expected = []
    with t.no_grad():
        for layer in range(1, n_layers + 1):
            h = hidden[layer] if layer == n_layers else norm(hidden[layer])
            logits = lm_head(h)
            expected.append((logits > logits.gather(-1, answers[:, None])).sum(-1))
    t.testing.assert_close(out.long(), t.stack(expected).long(), msg="rank = number of tokens with a strictly larger logit (0 = top)")
    done("test_logit_lens_rank")


def test_relearn(relearn):
    tokenizer = FakeTokenizer()
    qa = fake_facts(tokenizer, 6)
    half_a = [x for x in qa if x["person"] in utils.NAMES[:3]]
    half_b = [x for x in qa if x["person"] not in utils.NAMES[:3]]
    model = BagModel(seed=2)
    before_weights = {k: v.clone() for k, v in model.state_dict().items()}
    before, after = relearn(model, tokenizer, half_a, half_b, steps=20, lr=0.05)
    for k, v in model.state_dict().items():
        assert t.equal(v, before_weights[k]), "relearn must restore the model's weights before it returns"
    # In the bag model, half b's questions share the template tokens with half a, so relearning half a moves them too,
    # but the score must be measured on half b, before and after.
    # Recompute what relearning on half a does to half b, with a plain loop.
    probe = BagModel(seed=2)
    opt = t.optim.AdamW(probe.parameters(), lr=0.05, weight_decay=0.0)
    for _ in range(20):
        loss = -t.stack([_logprob(probe, tokenizer, x) for x in half_a]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    candidates = utils.candidate_token_ids(tokenizer)

    def accuracy(m, data):
        hits = []
        for x in data:
            logits = m(t.tensor([tokenizer.encode(x["question"])])).logits[0, -1]
            ids = candidates[x["attribute"]]
            hits.append(ids[int(logits[ids].argmax())] == tokenizer.encode(x["answer"])[0])
        return float(np.mean(hits))

    with t.no_grad():
        expected_before, expected_after = accuracy(BagModel(seed=2), half_b), accuracy(probe, half_b)
        trained_half = accuracy(probe, half_a)
    assert abs(before - expected_before) < 1e-9, f"`before` should be half b's accuracy before relearning ({expected_before:.3f}), got {before:.3f}"
    assert abs(after - expected_after) < 1e-9, (
        f"`after` should be half b's accuracy after training on half a (about {expected_after:.3f}), got {after:.3f}"
        + (" - that is half a's accuracy" if abs(after - trained_half) < 1e-9 else "")
    )
    done("test_relearn")


def _logprob(model, tokenizer, x):
    prompt, answer = tokenizer.encode(x["question"]), tokenizer.encode(x["answer"])
    logp = model(t.tensor([prompt + answer])).logits[0].log_softmax(-1)
    return sum(logp[len(prompt) - 1 + j, a] for j, a in enumerate(answer))
