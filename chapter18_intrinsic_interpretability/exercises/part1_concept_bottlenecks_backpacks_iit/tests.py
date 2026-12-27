"""Tests for 18.1: small fixtures with hand-worked answers, and a deliberately wrong variant of each method that must fail."""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral

import numpy as np
import torch as t
from torch import nn


def passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


def _must_fail(check, wrong, name: str) -> None:
    """Run `check` on a deliberately wrong implementation: it has to raise an AssertionError."""
    try:
        check(wrong)
    except AssertionError:
        return
    raise AssertionError(f"the test for `{name}` accepted a deliberately wrong version; the test is too weak")


# ---------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------
class _FixedEncoder(nn.Module):
    """Concept logits = x @ W with W fixed, so the probabilities are known."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(t.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]]))

    def forward(self, x):
        return x @ self.weight


def _fixed_model(cls):
    head = nn.Linear(3, 2)
    with t.no_grad():
        head.weight.copy_(t.tensor([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]]))
        head.bias.copy_(t.tensor([0.1, -0.2]))
    return cls(_FixedEncoder(), head)


def test_concept_bottleneck(cls) -> None:
    x = t.tensor([[1.0, 0.5], [-1.0, 2.0]])
    probs = t.sigmoid(x @ t.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]]))
    weight, bias = t.tensor([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]]), t.tensor([0.1, -0.2])
    given = t.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

    def check(model_cls):
        model = _fixed_model(model_cls)
        logits, returned = model(x)
        assert returned.shape == (2, 3), f"expected the concept probabilities (2, 3), got {tuple(returned.shape)}"
        t.testing.assert_close(returned, probs, msg="the second output must be sigmoid(encoder(x))")
        t.testing.assert_close(logits, probs @ weight.T + bias, msg="the head must read the concept probabilities, not the logits")
        logits, returned = model(x, given, [0, 2])
        used = probs.clone()
        used[:, [0, 2]] = given[:, [0, 2]]
        t.testing.assert_close(logits, used @ weight.T + bias, msg="only the columns in `which` may be replaced")
        t.testing.assert_close(returned, probs, msg="the returned probabilities must stay the encoder's own")
        logits, returned = model(x, given, [])
        t.testing.assert_close(logits, probs @ weight.T + bias, msg="an empty list must leave every concept unchanged")
        t.testing.assert_close(returned, probs, msg="an empty list must return the original probabilities")
        logits, _ = model(x, given)
        t.testing.assert_close(logits, given @ weight.T + bias, msg="with which=None every concept is replaced")

    check(cls)

    class WrongReplacesAll(cls):
        def forward(self, images, concepts=None, which=None):
            probs_ = t.sigmoid(self.encoder(images))
            return self.head(probs_ if concepts is None else concepts), probs_

    class WrongHeadOnLogits(cls):
        def forward(self, images, concepts=None, which=None):
            logits_ = self.encoder(images)
            return self.head(logits_), t.sigmoid(logits_)

    _must_fail(lambda c: check(c), WrongReplacesAll, "ConceptBottleneck (replaces every concept)")
    _must_fail(lambda c: check(c), WrongHeadOnLogits, "ConceptBottleneck (head on logits)")
    passed("test_concept_bottleneck")


def _toy_concept_problem(seed: int = 0, n: int = 600):
    """The input contains concepts 1 and 2, a separate signal for a second label, and noise. Concept 0 is hidden."""
    g = t.Generator().manual_seed(seed)
    concepts = (t.rand(n, 3, generator=g) > 0.5).float()
    hidden = t.randn(n, 1, generator=g)
    x = t.cat([concepts[:, 1:] * 4 - 2, hidden, t.randn(n, 1, generator=g)], dim=1)
    return x, concepts, hidden


def _linear_model(cls):
    t.manual_seed(0)
    return cls(nn.Linear(4, 3), nn.Linear(3, 2))


def test_train_cbm(model_cls, train) -> None:
    x, concepts, hidden = _toy_concept_problem()
    unseen = concepts[:, 0].long()  # y = concept 0, which the encoder can never predict from x
    seen = (hidden[:, 0] > 0).long()  # y = a feature outside the concepts, which only a joint model can route through them

    def accuracy(model, features, labels, true_concepts=None):
        with t.no_grad():
            logits, _ = model(features, true_concepts, None if true_concepts is None else [0, 1, 2])
        return (logits.argmax(-1) == labels).float().mean().item()

    def checks(train_fn):
        independent = train_fn(_linear_model(model_cls), x, concepts, unseen, "independent", epochs=60, lr=1e-2, batch_size=64)
        assert accuracy(independent, x, unseen, concepts) > 0.95, "the independent head must be trained on the true concepts"
        sequential = train_fn(_linear_model(model_cls), x, concepts, unseen, "sequential", epochs=60, lr=1e-2, batch_size=64)
        assert accuracy(sequential, x, unseen, concepts) < 0.85, "the sequential head must be trained on the encoder's probabilities, not on the true concepts"
        with t.no_grad():
            encoder_fit = ((t.sigmoid(sequential.encoder(x))[:, 1:] > 0.5).float() == concepts[:, 1:]).float().mean().item()
        assert encoder_fit > 0.95, "the encoder must be trained on the concept loss"
        joint = train_fn(_linear_model(model_cls), x, concepts, seen, "joint", concept_weight=0.05, epochs=80, lr=1e-2, batch_size=64)
        assert accuracy(joint, x, seen) > 0.85, "joint training must let the label loss reach the encoder"
        independent_seen = train_fn(_linear_model(model_cls), x, concepts, seen, "independent", epochs=80, lr=1e-2, batch_size=64)
        assert accuracy(independent_seen, x, seen) < 0.65, "an independent model can't use what isn't in the concepts"

    # Three tiny minibatches distinguish a fractional coefficient from its square.
    # Adam can take similar first steps even with very different gradient magnitudes.
    initial = _linear_model(model_cls)
    expected = deepcopy(initial)
    optimizer = t.optim.Adam(expected.parameters(), lr=0.01)
    order = t.randperm(12, generator=t.Generator().manual_seed(3))
    for idx in order.split(4):
        optimizer.zero_grad()
        raw = expected.encoder(x[idx])
        task_loss = nn.functional.cross_entropy(expected.head(raw.sigmoid()), seen[idx])
        concept_loss = nn.functional.binary_cross_entropy_with_logits(raw, concepts[idx])
        (task_loss + 0.25 * concept_loss).backward()
        optimizer.step()

    def check_weight(train_fn):
        got = train_fn(
            deepcopy(initial), x[:12], concepts[:12], seen[:12], "joint",
            concept_weight=0.25, epochs=1, lr=0.01, batch_size=4, seed=3,
        )
        t.testing.assert_close(
            nn.utils.parameters_to_vector(got.parameters()),
            nn.utils.parameters_to_vector(expected.parameters()),
            atol=2e-5, rtol=1e-4,
            msg=(
                "Joint updates differ at concept_weight=0.25. Multiply the mean concept loss once, "
                "add the mean label loss, and seed before shuffling minibatches."
            ),
        )

    check_weight(train)
    _must_fail(check_weight, lambda *a, **kw: train(*a, **(kw | {"concept_weight": 1.0})), "train_cbm (ignores weight)")
    _must_fail(
        check_weight, lambda *a, **kw: train(*a, **(kw | {"concept_weight": kw["concept_weight"] ** 2})),
        "train_cbm (squares weight)",
    )
    checks(train)

    def always_joint(model, images, concepts_, labels, mode, *args, **kwargs):
        return train(model, images, concepts_, labels, "joint", *args, **kwargs)

    def always_independent(model, images, concepts_, labels, mode, *args, **kwargs):
        return train(model, images, concepts_, labels, "independent", *args, **kwargs)

    _must_fail(checks, always_joint, "train_cbm (ignores the mode: always joint)")
    _must_fail(checks, always_independent, "train_cbm (ignores the mode: always independent)")
    passed("test_train_cbm")


def test_intervened_accuracy(model_cls, fn) -> None:
    model = _fixed_model(model_cls)
    x = t.tensor([[1.0, 0.5], [-1.0, 2.0], [0.2, -0.3], [0.0, 1.0]])
    truth = t.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    labels = t.tensor([0, 1, 0, 1])

    def oracle(which):
        probs = t.sigmoid(x @ t.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]]))
        used = probs.clone()
        used[:, which] = truth[:, which]
        logits = used @ t.tensor([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]]).T + t.tensor([0.1, -0.2])
        return (logits.argmax(-1) == labels).float().mean().item()

    def check(f):
        for which in ([], [0], [1, 2], [0, 1, 2]):
            assert abs(f(model, x, truth, labels, which) - oracle(which)) < 1e-9, f"wrong accuracy for which={which}"

    check(fn)
    assert len({oracle(w) for w in ([], [0], [1, 2], [0, 1, 2])}) > 1, "fixture too weak"

    def wrong_ignores_which(m, images, concepts, labels_, which):
        return fn(m, images, concepts, labels_, [0, 1, 2] if which else [])

    def wrong_never(m, images, concepts, labels_, which):
        return fn(m, images, concepts, labels_, [])

    _must_fail(check, wrong_ignores_which, "intervened_accuracy (replaces every concept)")
    _must_fail(check, wrong_never, "intervened_accuracy (never intervenes)")
    passed("test_intervened_accuracy")


def test_leakage_probe(fn) -> None:
    g = t.Generator().manual_seed(0)
    # Use four classes here so a probe fixed to the three shape labels cannot pass.
    # Repeated noisy indicators make this signal easy to fit from different initialisations.
    labels = t.randint(0, 4, (900,), generator=g)
    leaky = nn.functional.one_hot(labels, 4).float().repeat(1, 4) + 0.1 * t.randn(900, 16, generator=g)
    try:
        accuracy = fn(leaky[:600], labels[:600], leaky[600:], labels[600:])
    except IndexError as exc:
        if "out of bounds" not in str(exc):
            raise
        raise AssertionError("This probe has four classes. Infer the output width from the training labels.") from exc
    assert accuracy > 0.9, (
        f"Only {accuracy:.2f} on a planted four-class signal. Check the training labels, "
        "learning rate (0.05), and number of full-batch updates."
    )
    # no leak: 40 random features, 60 training points: a probe scored on its own training points would look perfect
    noise = t.randn(120, 40, generator=g)
    noise_labels = t.randint(0, 3, (120,), generator=g)

    def check(f):
        accuracy = f(noise[:60], noise_labels[:60], noise[60:], noise_labels[60:])
        assert accuracy < 0.55, f"a probe on pure noise scored {accuracy:.2f} on held-out points; it should be near 1/3"

    check(fn)

    def wrong_scores_on_training_data(train_x, train_y, test_x, test_y, steps: int = 300):
        return fn(train_x, train_y, train_x, train_y, steps)

    def wrong_fits_on_test_data(train_x, train_y, test_x, test_y, steps: int = 300):
        return fn(test_x, test_y, test_x, test_y, steps)

    _must_fail(check, wrong_scores_on_training_data, "leakage_probe (scored on the data it was fitted on)")
    _must_fail(check, wrong_fits_on_test_data, "leakage_probe (fitted on the test images)")
    passed("test_leakage_probe")


# ---------------------------------------------------------------------------------------------
# Part 2: a two-token, two-sense fixture
# ---------------------------------------------------------------------------------------------
class _FakeBackpack(nn.Module):
    """vocab 6, d_model 4, 2 senses. Senses depend only on the token; contextualization is a fixed causal mixture."""

    def __init__(self):
        super().__init__()
        g = t.Generator().manual_seed(3)
        self.table = t.randn(6, 2, 4, generator=g)  # token, sense, d
        self.lm_head = nn.Linear(4, 6, bias=False)
        with t.no_grad():
            self.lm_head.weight.copy_(t.randn(6, 4, generator=g))
        self.anchor = nn.Parameter(t.zeros(1))

    def senses(self, ids):
        return self.table[ids].permute(0, 2, 1, 3)  # (batch, sense, pos, d)

    def contextualization(self, ids):
        n = ids.shape[1]
        raw = t.tensor([[[1.0 + ((i * 3 + j * 5 + s) % 4) for j in range(n)] for i in range(n)] for s in range(2)])
        # Different tokens get different source weights, even at matching positions in a batch.
        raw = raw * t.tril(t.ones(n, n)) * (1 + ids[:, None, None, :].remainder(4))
        return raw / raw.sum(-1, keepdim=True)


def _fake_hidden(model, ids):
    c, s = model.contextualization(ids)[0], model.senses(ids)[0]
    n = ids.shape[1]
    out = t.zeros(n, 4)
    for i in range(n):
        for j in range(i + 1):
            for k in range(2):
                out[i] += c[k, i, j] * s[k, j]
    return out


def test_mix_senses(fn) -> None:
    model = _FakeBackpack()
    ids = t.tensor([[2, 5, 2], [4, 1, 3]])
    c, s = model.contextualization(ids), model.senses(ids)
    expected = t.stack([_fake_hidden(model, row[None]) for row in ids])

    def check(f):
        got = f(c, s)
        assert got.shape == expected.shape, f"Keep batch, query position and model dimension. Expected {expected.shape}, got {got.shape}."
        t.testing.assert_close(got, expected, msg="Sum over the source positions and senses independently for each batch item.")

    check(fn)
    _must_fail(check, lambda c_, s_: (c_ @ s_).mean(dim=1), "mix_senses (mean over senses)")
    _must_fail(check, lambda c_, s_: (c_.transpose(-1, -2) @ s_).sum(dim=1), "mix_senses (transposed weights)")
    _must_fail(check, lambda c_, s_: fn(c_[:1], s_[:1]), "mix_senses (drops all but the first batch item)")
    _must_fail(check, lambda c_, s_: fn(c_[:1].expand_as(c_).clone(), s_), "mix_senses (shares weights across the batch)")
    passed("test_mix_senses")


def test_sense_top_tokens(fn) -> None:
    model = _FakeBackpack()

    def check(f):
        for token in (0, 3, 5):
            for sense in (0, 1):
                scores = model.table[token, sense] @ model.lm_head.weight.T
                for k in (1, 3, 5):
                    result = f(model, token, sense, k)
                    assert isinstance(result, list) and all(isinstance(i, Integral) and not isinstance(i, bool) for i in result), (
                        "Return the token ids as a Python list of integers, in descending score order."
                    )
                    assert len(result) == k, f"Requested k={k} tokens, got {len(result)}. Use the supplied k."
                    assert result == scores.argsort(descending=True)[:k].tolist(), (
                        f"Check the vocabulary order for token {token}, sense {sense}, k={k}. Put the highest score first."
                    )

    check(fn)
    _must_fail(check, lambda m, tok, sense, k: fn(m, tok, 1 - sense, k), "sense_top_tokens (the other sense)")
    _must_fail(check, lambda m, tok, sense, k: (m.table[tok, sense] @ m.lm_head.weight.T).topk(k).values.tolist(), "sense_top_tokens (scores, not ids)")
    _must_fail(check, lambda m, tok, sense, k: fn(m, tok, sense, 3), "sense_top_tokens (fixed k)")
    _must_fail(check, lambda m, tok, sense, k: t.tensor(fn(m, tok, sense, k)), "sense_top_tokens (tensor)")
    passed("test_sense_top_tokens")


def test_contextual_weights(fn) -> None:
    model = _FakeBackpack()
    ids = t.tensor([[2, 5, 2, 1]])
    full = model.contextualization(ids)[0]

    def check(f):
        for pos in (0, 2, 3):
            out = f(model, ids, pos)
            assert out.shape == (2, pos + 1), f"expected shape (2, {pos + 1}), got {tuple(out.shape)}"
            t.testing.assert_close(out, full[:, pos, : pos + 1])

    check(fn)
    _must_fail(check, lambda m, i, p: m.contextualization(i)[0, :, :, p][:, : p + 1], "contextual_weights (key position, not query)")
    passed("test_contextual_weights")


def test_edit_sense(fn) -> None:
    model = _FakeBackpack()
    ids = t.tensor([[2, 5, 2, 1]])
    plain = model.lm_head(_fake_hidden(model, ids))[None]

    def oracle(token, sense, scale):
        table = model.table.clone()
        senses = table[ids].permute(0, 2, 1, 3).clone()
        for pos in range(ids.shape[1]):
            if ids[0, pos] == token:
                senses[0, sense, pos] *= scale
        c = model.contextualization(ids)[0]
        out = t.zeros(ids.shape[1], 4)
        for i in range(ids.shape[1]):
            for j in range(i + 1):
                for k in range(2):
                    out[i] += c[k, i, j] * senses[0, k, j]
        return model.lm_head(out)[None]

    def check(f):
        t.testing.assert_close(f(model, ids, 2, 1, 1.0), plain, msg="scale 1 must be a no-op")
        t.testing.assert_close(f(model, ids, 2, 1, 0.0), oracle(2, 1, 0.0), msg="zeroing sense 1 of token 2 at both of its positions")
        t.testing.assert_close(f(model, ids, 5, 0, -2.0), oracle(5, 0, -2.0))
        t.testing.assert_close(f(model, ids, 4, 0, 0.0), plain, msg="a token that is absent changes nothing")

    check(fn)

    def wrong_scales_every_token(m, ids_, token, sense, scale):
        senses = m.senses(ids_).clone()
        senses[:, sense] *= scale
        return m.lm_head((m.contextualization(ids_) @ senses).sum(1))

    def wrong_scales_every_sense(m, ids_, token, sense, scale):
        senses = m.senses(ids_).clone()
        senses[:, :, ids_[0] == token] *= scale
        return m.lm_head((m.contextualization(ids_) @ senses).sum(1))

    _must_fail(check, wrong_scales_every_token, "edit_sense (every token's sense)")
    _must_fail(check, wrong_scales_every_sense, "edit_sense (every sense of the token)")
    passed("test_edit_sense")


def test_edit_effects(edit_sense, fn) -> None:
    model = _FakeBackpack()
    prompts = [t.tensor([[2, 5, 1]]), t.tensor([[0, 2, 2]]), t.tensor([[1, 4, 2, 3]])]
    texts = [t.tensor([[2, 4, 3, 2]]), t.tensor([[1, 0, 5, 2, 1]])]
    he, she = 1, 4

    def lm_loss(logits, ids):
        return nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:]).item()

    def oracle(token, sense, scale):
        gaps = []
        for ids in prompts:
            after, before = edit_sense(model, ids, token, sense, scale), edit_sense(model, ids, token, sense, 1.0)
            gaps.append((after[0, -1, she] - after[0, -1, he]).item() - (before[0, -1, she] - before[0, -1, he]).item())
        losses = [lm_loss(edit_sense(model, ids, token, sense, scale), ids) - lm_loss(edit_sense(model, ids, token, sense, 1.0), ids) for ids in texts]
        return float(np.mean(gaps)), float(np.mean(losses))

    def check(f):
        for token, sense, scale in ((2, 1, 0.0), (2, 0, -1.0), (4, 1, 0.0)):
            got = f(model, prompts, texts, token, sense, scale, he, she)
            want = oracle(token, sense, scale)
            assert len(got) == 2, "Return the gap change and loss change separately."
            assert np.isclose(got[0], want[0], atol=1e-5), (
                f"Expected gap change {want[0]:.5g}, got {got[0]:.5g}. Use she minus he at each prompt's final position, after minus before."
            )
            assert np.isclose(got[1], want[1], atol=1e-5), (
                f"Expected loss change {want[1]:.5g}, got {got[1]:.5g}. Average each sentence first, then weight the sentences equally."
            )

    check(fn)
    def token_weighted(m, p, o, tk, s, sc, h, sh):
        gap, _ = fn(m, p, o, tk, s, sc, h, sh)
        changes = [lm_loss(edit_sense(m, ids, tk, s, sc), ids) - lm_loss(edit_sense(m, ids, tk, s, 1.0), ids) for ids in o]
        return gap, np.average(changes, weights=[ids.shape[1] - 1 for ids in o])

    _must_fail(check, token_weighted, "edit_effects (pools tokens across sentences)")
    _must_fail(check, lambda m, p, o, tk, s, sc, h, sh: tuple(reversed(fn(m, p, o, tk, s, sc, h, sh))), "edit_effects (pair in the wrong order)")
    _must_fail(check, lambda m, p, o, tk, s, sc, h, sh: fn(m, p, o, tk, s, sc, sh, h), "edit_effects (he minus she)")
    passed("test_edit_effects")


# ---------------------------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------------------------
class _Exact(nn.Module):
    """A network whose first hidden unit is a and second is b, and whose readout is 2h0 + h1: exactly the causal model."""

    def hidden(self, x):
        return x.clone()

    def readout(self, h):
        return 2 * h[:, 0] + h[:, 1]

    def forward(self, x):
        return self.readout(self.hidden(x))


def test_interchange(fn) -> None:
    base = t.arange(12.0).reshape(3, 4)
    source = -t.arange(12.0).reshape(3, 4) - 1

    def check(f):
        before = (base.clone(), source.clone())
        out = f(base, source, [1, 3])
        expected = base.clone()
        expected[:, [1, 3]] = source[:, [1, 3]]
        t.testing.assert_close(out, expected)
        t.testing.assert_close(f(base, source, []), base, msg="an empty subspace must return the base")
        t.testing.assert_close(f(base, source, [0, 1, 2, 3]), source, msg="the whole space copies the source")
        assert t.equal(base, before[0]) and t.equal(source, before[1]), "neither input may be modified"

    check(fn)
    _must_fail(check, lambda b, s, sub: fn(s, b, sub), "interchange (roles swapped)")
    _must_fail(check, lambda b, s, sub: fn(b, s, [i for i in range(4) if i not in sub]), "interchange (complement of the subspace)")
    # A swap can look right in the forward pass but have no gradient back to the source during IIT.
    b, s = base.clone().requires_grad_(), source.clone().requires_grad_()
    out = fn(b, s, [1, 3])
    assert out.requires_grad, "Training the calculator needs a differentiable swap."
    grad_b, grad_s = t.autograd.grad(out.sum(), (b, s), allow_unused=True)
    mask = t.tensor([[0.0, 1.0, 0.0, 1.0]]).expand_as(b)
    assert grad_s is not None and grad_b is not None, "Do not detach either input. Both passes must receive gradients."
    t.testing.assert_close(grad_s, mask, msg="Gradients for swapped columns should reach the source.")
    t.testing.assert_close(grad_b, 1 - mask, msg="Only the untouched columns should send gradients to the base.")
    passed("test_interchange")


def test_counterfactual_target(fn) -> None:
    base, source = t.tensor([[3.0, 1.0], [0.0, 9.0]]), t.tensor([[5.0, 4.0], [2.0, 2.0]])

    def check(f):
        t.testing.assert_close(f(base, source), t.tensor([11.0, 13.0]))

    check(fn)
    _must_fail(check, lambda b, s: 2 * b[:, 0] + s[:, 1], "counterfactual_target (base and source swapped)")
    passed("test_counterfactual_target")


def test_iit_loss(fn, interchange) -> None:
    class Curved(_Exact):
        def readout(self, h):
            return 2 * h[:, 0] + h[:, 1] + 0.1 * h[:, 1] ** 2

    exact, curved = _Exact(), Curved()
    x = t.tensor([[3.0, 1.0], [0.0, 9.0], [4.0, 4.0]])
    source = t.tensor([[5.0, 4.0], [2.0, 2.0], [1.0, 7.0]])

    def oracle(model, subspace):
        total = 0.0
        for xb, xs in zip(x, source):
            h = model.hidden(xb[None]).clone()
            for i in subspace:
                h[0, i] = model.hidden(xs[None])[0, i]
            total += ((model.readout(h)[0] - (2 * xs[0] + xb[1])) / 9) ** 2
        return float(total / len(x))

    def check(f):
        assert abs(f(exact, x, source, [0]).item()) < 1e-9, "the exact network has zero IIT loss on the subspace it computes a in"
        for subspace in ([1], [0, 1], [0]):
            got = f(curved, x, source, subspace).item()
            assert abs(got - oracle(curved, subspace)) < 1e-6, f"subspace {subspace}: expected {oracle(curved, subspace):.5f}, got {got:.5f}"

    check(fn)
    _must_fail(check, lambda m, b, s, sub: fn(m, s, b, sub), "iit_loss (base and source swapped)")
    _must_fail(check, lambda m, b, s, sub: fn(m, b, s, sub) * 81, "iit_loss (not divided by 81)")
    passed("test_iit_loss")


def test_train_iit(model_cls, train) -> None:
    from chapter18_intrinsic_interpretability.exercises.part1_concept_bottlenecks_backpacks_iit import utils

    x_train, x_test = utils.calculator_split(seed=0)
    y = 2 * x_test[:, 0] + x_test[:, 1]

    def iia(model, subspace):
        n = len(x_test)
        xb, xs = x_test.repeat(n, 1), x_test.repeat_interleave(n, dim=0)
        h = model.hidden(xb).detach().clone()
        h[:, subspace] = model.hidden(xs).detach()[:, subspace]
        return ((model.readout(h) - (2 * xs[:, 0] + xb[:, 1])).abs() < 0.5).float().mean().item()

    def check(train_fn):
        t.manual_seed(0)
        trained = train_fn(model_cls(), x_train, list(range(8)), 1.0, steps=1500, seed=0)
        assert iia(trained, list(range(8))) > 0.8, "with the interchange loss the subspace must carry 2a"
        t.manual_seed(0)
        plain = train_fn(model_cls(), x_train, list(range(8)), 0.0, steps=1500, seed=0)
        assert ((plain(x_test) - y).abs() < 0.5).float().mean() > 0.9, "the task loss must still be trained"
        assert iia(plain, list(range(8))) < 0.3, "with weight 0 there is no reason for the subspace to carry 2a"

    # Compute a short reference trajectory on the same inputs without the student's
    # swap or loss helpers. Only units 0..7 come from the permuted rows.
    t.manual_seed(0)
    initial = model_cls()
    expected = deepcopy(initial)
    optimizer = t.optim.Adam(expected.parameters(), lr=0.01)
    generator = t.Generator().manual_seed(3)
    base = x_train[:12]
    for _ in range(4):
        source = base[t.randperm(len(base), generator=generator)]
        optimizer.zero_grad()
        swapped = t.cat((expected.hidden(source)[:, :8], expected.hidden(base)[:, 8:]), dim=1)
        task_mse = nn.functional.mse_loss(expected(base), 2 * base[:, 0] + base[:, 1])
        swap_mse = nn.functional.mse_loss(expected.readout(swapped), 2 * source[:, 0] + base[:, 1])
        ((task_mse + 0.25 * swap_mse) / 81).backward()
        optimizer.step()

    def check_weight(train_fn):
        got = train_fn(deepcopy(initial), base, list(range(8)), 0.25, steps=4, lr=0.01, seed=3)
        t.testing.assert_close(
            nn.utils.parameters_to_vector(got.parameters()),
            nn.utils.parameters_to_vector(expected.parameters()),
            atol=2e-5, rtol=1e-4,
            msg=(
                "Updates differ at iit_weight=0.25. Seed once with the supplied seed, draw a fresh "
                "source permutation per step, and multiply the interchange loss once by its weight."
            ),
        )

    check_weight(train)
    _must_fail(check_weight, lambda m, x, sub, w, **kw: train(m, x, sub, 1.0, **kw), "train_iit (treats the weight as a switch)")
    _must_fail(check_weight, lambda m, x, sub, w, **kw: train(m, x, sub, w**2, **kw), "train_iit (squares the weight)")
    _must_fail(check_weight, lambda m, x, sub, w, **kw: train(m, x, sub, w, **(kw | {"seed": 0})), "train_iit (fixed seed)")
    _must_fail(check_weight, lambda m, x, sub, w, **kw: train(m, x, list(range(8, 16)), w, **kw), "train_iit (wrong block)")
    check(train)
    passed("test_train_iit")


def test_interchange_accuracy(model_cls, fn, interchange, counterfactual_target) -> None:
    exact = _Exact()
    x = t.tensor([[3.0, 1.0], [5.0, 4.0], [2.0, 8.0], [9.0, 0.0]])

    class HalfOff(_Exact):
        def readout(self, h):
            return super().readout(h) + 0.5

    def check(f):
        assert f(exact, x, [0]) == 1.0, "the exact network is perfect on the subspace that holds a"
        wrong = f(exact, x, [1])
        want = np.mean([abs(2 * xb[0] + xs[1] - (2 * xs[0] + xb[1])) < 0.5 for xb in x for xs in x])
        assert abs(wrong - want) < 1e-9, f"on the wrong subspace the pairs only agree by luck: expected {want}, got {wrong}"
        assert f(exact, x, []) == np.mean([abs(2 * xb[0] + xb[1] - (2 * xs[0] + xb[1])) < 0.5 for xb in x for xs in x])

        shifted = HalfOff()
        assert f(shifted, x, [0]) == 0.0, "The boundary is strict. An error exactly equal to 0.5 is a miss."
        assert f(shifted, x, [0], 0.51) == 1.0, "Use the supplied tolerance, including when it differs from 0.5."

    check(fn)

    def wrong_excludes_self_pairs(m, x_, sub, tolerance=0.5):
        n = len(x_)
        keep = ~t.eye(n, dtype=bool).flatten()
        xb, xs = x_.repeat(n, 1)[keep], x_.repeat_interleave(n, dim=0)[keep]
        err = m.readout(interchange(m.hidden(xb), m.hidden(xs), sub)) - counterfactual_target(xb, xs)
        return (err.abs() < tolerance).float().mean().item()

    def wrong_against_base_answer(m, x_, sub, tolerance=0.5):
        n = len(x_)
        xb, xs = x_.repeat(n, 1), x_.repeat_interleave(n, dim=0)
        err = m.readout(interchange(m.hidden(xb), m.hidden(xs), sub)) - m(xb)
        return (err.abs() < tolerance).float().mean().item()

    _must_fail(check, wrong_excludes_self_pairs, "interchange_accuracy (leaves out a row paired with itself)")
    _must_fail(check, wrong_against_base_answer, "interchange_accuracy (compares with the base answer)")
    _must_fail(check, lambda m, x_, sub, tol=0.5: fn(m, x_, sub, 0.5), "interchange_accuracy (ignores tolerance)")
    passed("test_interchange_accuracy")


def test_compare_iit(fn) -> None:
    """Check all three swap conditions and both task scores without fitting a network."""
    class Reordered(_Exact):
        # The same exact computation with the roles of the two units reversed.
        def hidden(self, x):
            return x.flip(-1)

        def readout(self, h):
            return 2 * h[:, 1] + h[:, 0]

    class Offset(_Exact):
        def readout(self, h):
            return super().readout(h) + 0.5

    x = t.tensor([[3., 1.], [5., 4.], [2., 8.], [9., 0.]])
    labels = ("target IIA", "ordinary IIA", "control IIA", "trained task accuracy", "ordinary task accuracy")

    def check(f):
        # With the exact calculator, swapping b only passes for equal 2a - b. All four values are distinct.
        for trained, ordinary, target, control, expected in (
            (_Exact(), Reordered(), [0], [1], (1., 0.25, 0.25, 1., 1.)),
            (Reordered(), _Exact(), [0], [1], (0.25, 1., 1., 1., 1.)),
            (Reordered(), Offset(), [1], [0], (1., 0., 0.25, 1., 0.)),
            (Offset(), _Exact(), [0], [1], (0., 1., 0., 0., 1.)),
        ):
            got = f(trained, ordinary, x, target, control)
            assert len(got) == 5, "Return three interchange accuracies and two plain task scores."
            for name, value, want in zip(labels, got, expected):
                assert abs(float(value) - want) < 1e-6, (
                    f"{name} with target units {target}: expected {want}, got {value}. "
                    "IIA counts ordered pairs after swapping. Plain accuracy counts unmodified rows. "
                    "Change just the network for the ordinary control or just the units for the block control."
                )

    def substitutes_task_for_swap(*args):
        _, ordinary, control, plain, other = fn(*args)
        return plain, ordinary, control, plain, other

    check(fn)
    _must_fail(check, substitutes_task_for_swap, "compare_iit (reports plain task accuracy as target IIA)")
    _must_fail(check, lambda m, o, x_, sub, c: fn(m, m, x_, sub, c), "compare_iit (reuses the trained network)")
    _must_fail(check, lambda m, o, x_, sub, c: fn(m, o, x_, sub, sub), "compare_iit (reuses the target block)")
    passed("test_compare_iit")
