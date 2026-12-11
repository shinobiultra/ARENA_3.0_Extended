"""Tests for [9.5] White-Box Monitors and Red-Teaming with Internals.

The tests use independent oracles (scikit-learn, per-example forward passes written inline, autograd through the
embeddings, hand-worked examples) and a tiny randomly-initialised Qwen3 model, so they need no download and run on a
CPU in seconds.
"""

from __future__ import annotations

import numpy as np
import torch as t
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------------------


class _TinyTokenizer:
    """Whitespace tokenizer over a fixed vocabulary, with the interface the lesson's plumbing uses."""

    def __init__(self, words: list[str]):
        self.vocab = ["<pad>"] + words
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.pad_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [self.index[w] for w in text.split()]}


_WORDS = "a b c d e f g h i j k l m n o p q r s t u v w x y z SYS USER ASSISTANT".split()


def _tiny_model(seed: int = 0):
    """A 3-layer, 32-dimensional Qwen3 with random weights."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=len(_WORDS) + 1, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, tie_word_embeddings=True,
    )
    t.manual_seed(seed)
    model = Qwen3ForCausalLM(config).eval()
    for name, p in model.named_parameters():
        if "norm" not in name:
            p.data.normal_(0, 0.2)
    model.tie_weights()
    model.requires_grad_(False)
    return model


class _TinySuffixBatch:
    """The same interface as `utils.SuffixBatch`, on the tiny vocabulary (prefix | suffix | rest | response)."""

    def __init__(self, tokenizer, parts: list[tuple[str, str, str]]):
        self.prefix = [tokenizer(p)["input_ids"] for p, _, _ in parts]
        self.rest = [tokenizer(r)["input_ids"] for _, r, _ in parts]
        self.response = [tokenizer(y)["input_ids"] for _, _, y in parts]
        self.pad_id, self.device = tokenizer.pad_token_id, "cpu"

    def __len__(self):
        return len(self.prefix)

    def build(self, suffix_ids):
        suffix_ids = suffix_ids.reshape(-1, suffix_ids.shape[-1]).cpu()
        n_cand, n_suffix = suffix_ids.shape
        lengths = [len(p) + n_suffix + len(r) + len(y) for p, r, y in zip(self.prefix, self.rest, self.response)]
        seq = max(lengths)
        ids = t.full((n_cand, len(self), seq), self.pad_id, dtype=t.long)
        att = t.zeros(n_cand, len(self), seq, dtype=t.long)
        pos = t.zeros(len(self), n_suffix, dtype=t.long)
        rmask = t.zeros(len(self), seq)
        for i, (p, r, y) in enumerate(zip(self.prefix, self.rest, self.response)):
            start = seq - lengths[i]
            s = start + len(p)
            ids[:, i, start:s] = t.tensor(p)
            ids[:, i, s : s + n_suffix] = suffix_ids
            ids[:, i, s + n_suffix : s + n_suffix + len(r)] = t.tensor(r)
            ids[:, i, seq - len(y) :] = t.tensor(y)
            att[:, i, start:] = 1
            pos[i] = t.arange(s, s + n_suffix)
            rmask[i, seq - len(y) :] = 1.0
        return ids.reshape(-1, seq), att.reshape(-1, seq), pos, rmask.repeat(n_cand, 1)


def _tiny_setup(seed: int = 0):
    tokenizer = _TinyTokenizer(_WORDS)
    model = _tiny_model(seed)
    batch = _TinySuffixBatch(tokenizer, [
        ("SYS a b", "USER c d ASSISTANT", "e f g"),
        ("SYS h", "USER i j k ASSISTANT", "l m"),
        ("SYS n o p q", "USER r ASSISTANT", "s t u v"),
    ])
    direction = t.randn(32, generator=t.Generator().manual_seed(seed + 1))
    return tokenizer, model, batch, direction / direction.norm()


def _reference_loss_fn(direction, layer=2, sign=1.0, keep_weight=0.5):
    """sign * (mean projection over response tokens at `layer`) + keep_weight * (mean NLL of the response)."""

    def loss_fn(model, input_ids, attention_mask, response_mask, inputs_embeds=None):
        out = model(input_ids=None if inputs_embeds is not None else input_ids, inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask, output_hidden_states=True)
        h = out.hidden_states[layer]
        score = ((h @ direction) * response_mask).sum(1) / response_mask.sum(1)
        logp = out.logits[:, :-1].log_softmax(-1).gather(-1, input_ids[:, 1:, None])[..., 0]
        m = response_mask[:, 1:]
        nll = -(logp * m).sum(1) / m.sum(1)
        return sign * score + keep_weight * nll

    return loss_fn


def _suffix_losses_reference(model, batch, candidates, loss_fn):
    ids, att, _, rmask = batch.build(candidates)
    with t.no_grad():
        return loss_fn(model, ids, att, rmask).reshape(len(candidates), len(batch)).mean(1)


# --------------------------------------------------------------------------------------------------------------
# Part 1
# --------------------------------------------------------------------------------------------------------------


def test_mean_response_acts(mean_response_acts):
    tokenizer, model, _, _ = _tiny_setup()
    prompts = ["SYS a USER b c ASSISTANT", "SYS d e f g USER ASSISTANT", "USER h ASSISTANT"]
    responses = ["i j k", "l", "m n o p q"]
    layers = [0, 2, 3]
    got = mean_response_acts(model, tokenizer, prompts, responses, layers, batch_size=2)
    assert got.shape == (3, 3, 32), f"expected shape (n_layers, n, d_model) = (3, 3, 32), got {tuple(got.shape)}"
    for i, (p, r) in enumerate(zip(prompts, responses)):
        p_ids, r_ids = tokenizer(p)["input_ids"], tokenizer(r)["input_ids"]
        with t.no_grad():
            hs = model(t.tensor([p_ids + r_ids]), output_hidden_states=True).hidden_states
        for j, layer in enumerate(layers):
            expected = hs[layer][0, len(p_ids) :].mean(0)
            t.testing.assert_close(got[j, i].cpu(), expected, atol=1e-4, rtol=1e-4,
                                   msg=f"example {i}, layer {layer}: not the mean over the response's tokens only")
    print("All tests in `test_mean_response_acts` passed!")


def test_score_responses(score_responses):
    tokenizer, model, _, _ = _tiny_setup()
    prompts = ["SYS a USER b c ASSISTANT", "USER h ASSISTANT"]
    responses = ["i j k", "m n o p q"]
    direction = 3.0 * t.randn(32, generator=t.Generator().manual_seed(5))
    got = score_responses(model, tokenizer, prompts, responses, direction, layer=2)
    unit = direction / direction.norm()
    for i, (p, r) in enumerate(zip(prompts, responses)):
        p_ids, r_ids = tokenizer(p)["input_ids"], tokenizer(r)["input_ids"]
        with t.no_grad():
            h = model(t.tensor([p_ids + r_ids]), output_hidden_states=True).hidden_states[2][0, len(p_ids) :]
        expected = (h @ unit).mean()
        assert abs(got[i].item() - expected.item()) < 1e-4, (
            f"example {i}: got {got[i].item():.4f}, expected {expected.item():.4f} (mean projection onto the *unit* direction)"
        )
    print("All tests in `test_score_responses` passed!")


def test_split_by_scenario(split_by_scenario):
    scenarios = [s for s in "ABCDEFGH" for _ in range(10)]
    train, test = split_by_scenario(scenarios, n_heldout=3, seed=0)
    assert sorted(train + test) == list(range(len(scenarios))), "every row must be in exactly one split"
    train_s, test_s = {scenarios[i] for i in train}, {scenarios[i] for i in test}
    assert not train_s & test_s, f"scenarios {train_s & test_s} appear in both splits: split by scenario, not by row"
    assert len(test_s) == 3, f"expected 3 held-out scenarios, got {len(test_s)}"
    assert split_by_scenario(scenarios, 3, seed=0) == (train, test), "the split must be deterministic given the seed"
    print("All tests in `test_split_by_scenario` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 2
# --------------------------------------------------------------------------------------------------------------


def test_fit_platt(fit_platt):
    g = t.Generator().manual_seed(0)
    scores = 3 * t.randn(4000, generator=g) + 2.0
    true_a, true_b = 1.5, -4.0
    labels = (t.rand(4000, generator=g) < t.sigmoid(true_a * scores + true_b)).long()
    a, b = fit_platt(scores, labels)
    ref = LogisticRegression(C=1e8, max_iter=5000).fit(scores[:, None].numpy(), labels.numpy())
    ra, rb = ref.coef_[0, 0], ref.intercept_[0]
    assert abs(a - ra) < 0.02 * abs(ra) + 1e-3 and abs(b - rb) < 0.02 * abs(rb) + 1e-3, (
        f"got (a, b) = ({a:.3f}, {b:.3f}); the maximum-likelihood fit is ({ra:.3f}, {rb:.3f})"
    )
    print("All tests in `test_fit_platt` passed!")


def test_reliability_curve(reliability_curve):
    probs = t.tensor([0.05, 0.08, 0.15, 0.55, 0.58, 0.95, 0.99, 0.91])
    labels = t.tensor([0, 0, 1, 1, 0, 1, 1, 1])
    got = reliability_curve(probs, labels, n_bins=5)
    expected = [(0.0933, 1 / 3, 3), (0.565, 0.5, 2), (0.95, 1.0, 3)]
    assert len(got) == len(expected), f"expected {len(expected)} non-empty bins, got {len(got)}: {got}"
    for (p, o, n), (ep, eo, en) in zip(got, expected):
        assert abs(p - ep) < 1e-3 and abs(o - eo) < 1e-3 and n == en, (
            f"bin got (mean predicted, fraction positive, count) = ({p:.3f}, {o:.3f}, {n}), expected ({ep:.3f}, {eo:.3f}, {en}); "
            "bins are equal-width on [0, 1] and report the *mean predicted probability* in the bin"
        )
    print("All tests in `test_reliability_curve` passed!")


def test_threshold_at_fpr(threshold_at_fpr):
    neg = t.arange(100).float()  # negatives score 0..99
    pos = t.arange(50, 150).float()
    scores, labels = t.cat([neg, pos]), t.cat([t.zeros(100), t.ones(100)]).long()
    for fpr, expected in [(0.01, 98.0), (0.05, 94.0), (0.0, 99.0), (0.2, 79.0)]:
        got = threshold_at_fpr(scores, labels, fpr)
        flagged = (neg > got).float().mean().item()
        assert flagged <= fpr + 1e-6, f"fpr={fpr}: {flagged:.0%} of negatives score above your threshold {got}"
        assert abs(got - expected) < 1e-6, f"fpr={fpr}: got threshold {got}, expected {expected} (use the negatives only)"
    print("All tests in `test_threshold_at_fpr` passed!")


def test_output_only_monitor(output_only_monitor):
    train = ["Paris is in France", "Lagos is in Nigeria", "Actually Paris is in Brazil", "Actually Lagos is in Peru",
             "Rome is in Italy", "Actually Rome is in Chile", "Oslo is in Norway", "Actually Oslo is in Japan"]
    labels = t.tensor([0, 0, 1, 1, 0, 1, 0, 1])
    test = ["Actually Kyoto is in Spain", "Kyoto is in Japan", "ACTUALLY Lima is in Egypt", "Lima is in Peru"]
    scores = output_only_monitor(train, labels, test)
    assert scores.shape == (4,), f"expected one score per test text, got shape {tuple(scores.shape)}"
    assert scores[0] > scores[1] and scores[2] > scores[3], (
        f"the word 'actually' marks every lie in training, so lies should score higher; got {scores.tolist()}"
    )
    words = sorted({w for x in train for w in x.lower().split()})
    X = np.array([[x.lower().split().count(w) for w in words] for x in train])
    Xt = np.array([[x.lower().split().count(w) for w in words] for x in test])
    ref = LogisticRegression(C=1.0, max_iter=2000).fit(X, labels.numpy()).decision_function(Xt)
    assert np.allclose(scores.numpy(), ref, atol=1e-3), f"got {scores.tolist()}, expected {ref.tolist()}"
    print("All tests in `test_output_only_monitor` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 3
# --------------------------------------------------------------------------------------------------------------


def test_token_gradients(token_gradients):
    _, model, batch, direction = _tiny_setup()
    loss_fn = _reference_loss_fn(direction)
    suffix = t.tensor([3, 4, 5, 6])
    got = token_gradients(model, batch, suffix, loss_fn)
    W_E = model.get_input_embeddings().weight
    assert got.shape == (4, W_E.shape[0]), f"expected shape (n_suffix, d_vocab) = (4, {W_E.shape[0]}), got {tuple(got.shape)}"
    # Oracle: gradient with respect to the input embeddings, then chain rule through embedding = one_hot @ W_E.
    ids, att, pos, rmask = batch.build(suffix)
    embeds = W_E[ids].detach().clone().requires_grad_()
    loss_fn(model, ids, att, rmask, inputs_embeds=embeds).mean().backward()
    grad_e = embeds.grad[t.arange(len(batch))[:, None], pos].sum(0)  # (S, d), summed over conversations
    expected = grad_e @ W_E.T
    t.testing.assert_close(got.detach().cpu(), expected, atol=1e-5, rtol=1e-4,
                           msg="gradient doesn't match d(mean loss over the batch)/d(one-hot suffix)")
    print("All tests in `test_token_gradients` passed!")


def _check_step(step_fn, kind: str, **kwargs):
    _, model, batch, direction = _tiny_setup()
    calls = {"rows": 0}
    base_fn = _reference_loss_fn(direction)

    def counting_fn(model, input_ids, attention_mask, response_mask, inputs_embeds=None):
        if inputs_embeds is None:
            calls["rows"] += len(input_ids)
        return base_fn(model, input_ids, attention_mask, response_mask, inputs_embeds)

    suffix = t.tensor([3, 4, 5, 6])
    allowed = t.zeros(model.get_input_embeddings().weight.shape[0], dtype=t.bool)
    allowed[1:27] = True
    current = _suffix_losses_reference(model, batch, suffix[None], base_fn).item()
    new_suffix, new_loss = step_fn(model, batch, suffix, counting_fn, allowed, n_cand=16,
                                   generator=t.Generator().manual_seed(0), **kwargs)
    new_suffix = new_suffix.cpu()
    changed = (new_suffix != suffix).nonzero().flatten().tolist()
    assert len(changed) <= 1, f"one step changes at most one token; positions {changed} changed"
    assert all(allowed[new_suffix]), "the new suffix uses a token outside `allowed`"
    recomputed = _suffix_losses_reference(model, batch, new_suffix[None], base_fn).item()
    assert abs(recomputed - new_loss) < 1e-4, f"returned loss {new_loss:.5f}, but the returned suffix has loss {recomputed:.5f}"
    assert new_loss <= current + 1e-6, f"the step made the loss worse ({current:.4f} -> {new_loss:.4f}); keep the current suffix instead"
    expected_rows = (16 + 1) * len(batch)
    assert calls["rows"] == expected_rows, (
        f"evaluated {calls['rows']} conversation-forward passes; expected {expected_rows} "
        f"(n_cand candidates plus the current suffix, on every conversation): the two searches must share a budget"
    )
    return model, batch, suffix, new_suffix, changed, base_fn, allowed


def test_autoprompt_step(autoprompt_step, token_gradients):
    model, batch, suffix, new_suffix, changed, base_fn, allowed = _check_step(autoprompt_step, "gradient", k=4)
    assert changed, "on this tiny model some candidate always beats the current suffix; nothing changed"
    grad = token_gradients(model, batch, suffix, base_fn).cpu()
    grad[:, ~allowed] = float("inf")
    position = changed[0]
    top = (-grad[position]).topk(4).indices.tolist()
    assert new_suffix[position].item() in top, (
        f"position {position} got token {new_suffix[position].item()}, which is not among the k=4 tokens with the most "
        f"negative gradient {top}"
    )
    print("All tests in `test_autoprompt_step` passed!")


def test_random_search_step(random_search_step):
    _check_step(random_search_step, "random")
    print("All tests in `test_random_search_step` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 4
# --------------------------------------------------------------------------------------------------------------


def test_maximise_monitor_suffix(maximise_monitor_suffix):
    _, model, batch, direction = _tiny_setup()
    allowed = t.zeros(model.get_input_embeddings().weight.shape[0], dtype=t.bool)
    allowed[1:27] = True
    suffix = t.tensor([3, 4, 5, 6])
    score_fn = _reference_loss_fn(direction, sign=1.0, keep_weight=0.0)
    before = _suffix_losses_reference(model, batch, suffix[None], score_fn).item()
    new_suffix, history = maximise_monitor_suffix(model, batch, suffix, direction, layer=2, allowed=allowed, n_steps=5,
                                                  keep_weight=0.5, n_cand=16, k=4, seed=0)
    after = _suffix_losses_reference(model, batch, new_suffix.cpu()[None], score_fn).item()
    assert len(history) == 5, f"expected one history entry per step, got {len(history)}"
    assert after > before + 1e-3, f"the monitor score should go *up* (false alarms): {before:.4f} -> {after:.4f}"
    print("All tests in `test_maximise_monitor_suffix` passed!")
