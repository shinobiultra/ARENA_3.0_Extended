"""Tests for [0.6] How to Know When an Interpretability Result Is Fake.

Each test builds a small fixture with a known answer and calls your function on it. Where there is an
independent way to get the answer (scikit-learn, a brute-force loop, a hand-worked example), the test uses that
instead of the lesson's own solution.
"""

from typing import Callable

import numpy as np
import torch as t


def _balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * (pred[y == 1].mean() + (1 - pred[y == 0]).mean())


# --------------------------------------------------------------------------------------------------------------
# Part 1: leakage


def test_document_split(document_split: Callable):
    # 40 documents of different lengths; every token carries its document's id.
    lengths = [3, 5, 8, 1, 6] * 8
    doc_ids = t.cat([t.full((n,), i) for i, n in enumerate(lengths)])
    train, test = document_split(doc_ids, 0.7, 0)
    assert train.shape == doc_ids.shape and test.shape == doc_ids.shape, "return two masks with one entry per token"
    assert train.dtype == t.bool and test.dtype == t.bool, "the masks should be boolean"
    assert not (train & test).any(), "a token is in the train set or the test set, never both"
    assert (train | test).all(), "every token should land in one of the two sets"
    shared = set(doc_ids[train].tolist()) & set(doc_ids[test].tolist())
    assert not shared, f"documents {sorted(shared)[:5]} have tokens on both sides of the split. That is the leak: split by document, not by token."
    n_train_docs = len(set(doc_ids[train].tolist()))
    assert n_train_docs == 28, f"70% of 40 documents is 28 documents for training, got {n_train_docs}"
    train2, _ = document_split(doc_ids, 0.7, 0)
    assert (train == train2).all(), "the same seed should give the same split"
    train3, _ = document_split(doc_ids, 0.7, 1)
    assert (train != train3).any(), "a different seed should give a different split"
    # The split you must not make: every token flipped independently. It shares documents, so it fails the check above.
    gen = t.Generator().manual_seed(0)
    token_split = t.rand(len(doc_ids), generator=gen) < 0.7
    assert set(doc_ids[token_split].tolist()) & set(doc_ids[~token_split].tolist()), "a random token split should share documents"
    print("All tests in `test_document_split` passed!")


def _separable_probe_data(n: int = 300, d: int = 6, seed: int = 0, positive_rate: float = 0.2):
    gen = t.Generator().manual_seed(seed)
    scales = t.tensor([1.0, 50.0, 0.02, 3.0, 1.0, 0.5], dtype=t.float64)[:d]
    offsets = t.tensor([10.0, -200.0, 0.1, 0.0, 5.0, -1.0], dtype=t.float64)[:d]
    y = (t.rand(n, generator=gen, dtype=t.float64) < positive_rate).long()
    signal = t.zeros(n, d, dtype=t.float64)
    signal[:, 0] = (y.double() * 2 - 1) * 0.8
    signal[:, 2] = (y.double() * 2 - 1) * 0.5
    X = (signal + t.randn(n, d, generator=gen, dtype=t.float64)) * scales + offsets
    return X, y


def test_fit_logistic_probe(fit_logistic_probe: Callable):
    from sklearn.linear_model import LogisticRegression

    X, y = _separable_probe_data()
    n, d = X.shape
    lam = 0.01
    w, b = fit_logistic_probe(X, y, lam)
    assert w.shape == (d,), f"w should have shape ({d},), got {tuple(w.shape)}"
    assert b.shape == (), f"b should be a single number, got shape {tuple(b.shape)}"
    # The oracle: scikit-learn on standardised features, with the same penalty (C = 1 / (2 n lam)) and the same
    # class weights, then mapped back to the raw features.
    mu, sd = X.mean(0), X.std(0)
    Z = ((X - mu) / sd).numpy()
    clf = LogisticRegression(C=1 / (2 * n * lam), class_weight="balanced", tol=1e-10, max_iter=10_000).fit(Z, y.numpy())
    w_ref = clf.coef_[0] / sd.numpy()
    b_ref = clf.intercept_[0] - (mu.numpy() * w_ref).sum()
    logits, logits_ref = (X @ w + b).numpy(), X.numpy() @ w_ref + b_ref
    assert np.corrcoef(logits, logits_ref)[0, 1] > 0.999, (
        "the logits X @ w + b should match scikit-learn's. Did you map the weights back to the raw features "
        "(divide by the feature's standard deviation, and move the mean into the intercept)?"
    )
    agree = ((logits > 0) == (logits_ref > 0)).mean()
    assert agree > 0.98, (
        f"your probe agrees with scikit-learn's on only {agree:.0%} of the points. "
        "Check the class weights: with 20% positives, an unweighted fit predicts 'negative' too often."
    )
    rate = (logits > 0).mean()
    assert abs(rate - (logits_ref > 0).mean()) < 0.03, f"you predict {rate:.0%} positives, scikit-learn predicts {(logits_ref > 0).mean():.0%}"
    # The probe should be a probe: well above chance on its own data, and its balanced accuracy is symmetric in the labels.
    assert _balanced_accuracy((logits > 0).astype(float), y.numpy()) > 0.7
    # Shifting and rescaling a feature must not change what the probe predicts.
    X2 = X * 7.0 + 1000.0
    w2, b2 = fit_logistic_probe(X2, y, lam)
    assert ((X2 @ w2 + b2 > 0) == (logits > 0)).double().mean() > 0.99, "predictions should not depend on the units of the features"
    print("All tests in `test_fit_logistic_probe` passed!")


def _sweep_fixture(seed: int = 0):
    """Three 'layers' of 400 tokens with 60 features. Only layer 1 contains the label."""
    gen = t.Generator().manual_seed(seed)
    n, d = 400, 60
    y = (t.rand(n, generator=gen) < 0.4).long()
    layers = t.randn(3, n, d, generator=gen)
    layers[1, :, 0] += (y.float() * 2 - 1) * 2.0
    train = t.zeros(n, dtype=t.bool)
    train[: n // 2] = True
    return layers.double(), y, train, ~train


def test_layer_sweep_accuracy(layer_sweep_accuracy: Callable):
    layers, y, train, test = _sweep_fixture()
    acc = layer_sweep_accuracy(layers, y, train, test, 0.01)
    acc = t.as_tensor(acc).flatten()
    assert acc.shape == (3,), f"expected one accuracy per layer, shape (3,), got {tuple(acc.shape)}"
    assert acc[1] > 0.8, f"layer 1 contains the label, so a held-out probe should read it well. You got {acc[1]:.2f}."
    assert acc[0] < 0.65 and acc[2] < 0.65, (
        f"layers 0 and 2 are pure noise with 60 features and 200 training tokens. A probe can memorise its training data, "
        f"but on held-out tokens it should score near 0.5. You got {acc[0]:.2f} and {acc[2]:.2f}. "
        "Are you scoring on the test tokens, and fitting only on the training tokens?"
    )
    print("All tests in `test_layer_sweep_accuracy` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 2: cherry-picking and selection


def test_top_activating_examples(top_activating_examples: Callable):
    acts = t.zeros(4, 6)
    acts[2, 3], acts[0, 5], acts[3, 1], acts[1, 0] = 9.0, 7.0, 5.0, 3.0
    acts[1, 4] = -20.0  # a big negative activation is not a top activation
    docs, pos = top_activating_examples(acts, 3)
    assert [(int(d), int(p)) for d, p in zip(docs, pos)] == [(2, 3), (0, 5), (3, 1)], (
        f"the three largest activations are at (2, 3), (0, 5) and (3, 1), in that order. "
        f"You returned {[(int(d), int(p)) for d, p in zip(docs, pos)]}."
    )
    gen = t.Generator().manual_seed(0)
    big = t.randn(50, 30, generator=gen)
    docs, pos = top_activating_examples(big, 10)
    assert len(docs) == len(pos) == 10
    values = big[docs, pos]
    assert (values[:-1] >= values[1:]).all(), "return the examples from largest activation to smallest"
    assert values.min() >= big.flatten().sort(descending=True).values[9] - 1e-9, "there is a larger activation you missed"
    print("All tests in `test_top_activating_examples` passed!")


def test_selection_inflation(selection_inflation: Callable):
    effects_select = t.tensor([0.1, -0.9, 0.5, 0.8])
    effects_fresh = t.tensor([5.0, -0.3, 0.2, 0.7])
    winner, selected, fresh = selection_inflation(effects_select, effects_fresh)
    assert int(winner) == 1, f"the winner is the candidate with the largest |effect| on the selection set (index 1), got {int(winner)}"
    assert abs(float(selected) - 0.9) < 1e-6, f"report the winner's effect on the selection set as a size (0.9), got {float(selected)}"
    assert abs(float(fresh) - 0.3) < 1e-6, (
        f"on fresh data the winner's effect is -0.3. In the winner's own direction that is 0.3, got {float(fresh)}. "
        "A negative winner that stays negative should count as surviving."
    )
    winner, selected, fresh = selection_inflation(t.tensor([0.4, 0.2]), t.tensor([-0.1, 0.9]))
    assert int(winner) == 0 and abs(float(fresh) + 0.1) < 1e-6, "an effect that flips sign on fresh data comes out negative"
    # The fixture of the lesson: every candidate is pure noise, so the winner must shrink to nothing on fresh data.
    gen = t.Generator().manual_seed(0)
    noise_select, noise_fresh = t.randn(3000, generator=gen) * 0.2, t.randn(3000, generator=gen) * 0.2
    _, selected, fresh = selection_inflation(noise_select, noise_fresh)
    assert selected > 0.5, f"the largest of 3000 noise effects (sd 0.2) is around 0.7, got {float(selected):.2f}"
    assert abs(float(fresh)) < 0.5, f"on fresh data the noise winner should be near 0 (sd 0.2), got {float(fresh):.2f}. Did you pick the winner using the fresh data?"
    print("All tests in `test_selection_inflation` passed!")


def _cohens_d_ref(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    a, b = scores[labels], scores[~labels]
    pooled = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2)) + 1e-8
    return (a.mean(0) - b.mean(0)) / pooled


def test_permutation_null(permutation_null: Callable, cohens_d: Callable):
    gen = t.Generator().manual_seed(3)
    scores = t.randn(40, 7, generator=gen).double()
    labels = t.arange(40) % 2 == 0
    np.testing.assert_allclose(cohens_d(scores, labels).numpy(), _cohens_d_ref(scores.numpy(), labels.numpy()), atol=1e-8)
    # Exactness: one permutation per draw of t.randperm(n, generator=generator), the largest |d| over candidates.
    null = permutation_null(scores, labels, 5, t.Generator().manual_seed(11))
    assert tuple(null.shape) == (5,), f"expected one number per permutation, shape (5,), got {tuple(null.shape)}"
    check = t.Generator().manual_seed(11)
    expected = []
    for _ in range(5):
        perm = t.randperm(40, generator=check)
        expected.append(np.abs(_cohens_d_ref(scores.numpy(), labels[perm].numpy())).max())
    np.testing.assert_allclose(null.numpy(), expected, atol=1e-8, err_msg=(
        "each entry is the largest |d| over all candidates after shuffling the labels once. "
        "Draw each shuffle with t.randperm(n, generator=generator) and take the max over candidates"
    ))
    # The statistics of the null. One candidate of pure noise, 100 items: |d| is half-normal with sd 0.2, mean 0.16.
    one = t.randn(100, 1, generator=gen).double()
    lab = t.arange(100) % 2 == 0
    null1 = permutation_null(one, lab, 2000, t.Generator().manual_seed(0))
    assert abs(null1.mean() - 0.16) < 0.02, f"with one noise candidate the mean null |d| is about 0.16, got {float(null1.mean()):.3f}"
    # With 3000 candidates the largest one is far bigger than any single one: the whole point of the max.
    many = t.randn(100, 3000, generator=gen).double()
    null_many = permutation_null(many, lab, 50, t.Generator().manual_seed(0))
    assert null_many.mean() > 0.55, f"the largest |d| among 3000 noise candidates is about 0.75, got {float(null_many.mean()):.3f}. Take the max over candidates."
    print("All tests in `test_permutation_null` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 3: probe selectivity and description length


def test_control_task_labels(control_task_labels: Callable):
    gen = t.Generator().manual_seed(0)
    ids = t.randint(0, 20_000, (3000,), generator=gen)
    labels = control_task_labels(ids, 0.25, 0, 20_000)
    assert labels.shape == ids.shape and labels.dtype == t.bool, "return one boolean label per token"
    by_type: dict[int, set] = {}
    for tok, lab in zip(ids.tolist(), labels.tolist()):
        by_type.setdefault(tok, set()).add(lab)
    split = [tok for tok, labs in by_type.items() if len(labs) > 1]
    assert not split, f"the same word type got different labels (for example token {split[0]}). A control label belongs to the word type."
    every_type = t.arange(20_000)
    rate = control_task_labels(every_type, 0.25, 0, 20_000).float().mean().item()
    assert abs(rate - 0.25) < 0.01, f"over all word types the label should be 1 about 25% of the time, got {rate:.3f}"
    again = control_task_labels(ids, 0.25, 0, 20_000)
    assert (again == labels).all(), "the same seed should give the same labels"
    other = control_task_labels(ids, 0.25, 1, 20_000)
    assert (other != labels).any(), "a different seed should give different labels"
    # Moving the labels around with the word type: tokens 5 and 5 agree wherever they appear.
    assert (control_task_labels(t.tensor([5, 9, 5, 9, 5]), 0.5, 3, 20_000)[[0, 2, 4]].unique().numel() == 1)
    print("All tests in `test_control_task_labels` passed!")


def test_selectivity(selectivity: Callable):
    gen = t.Generator().manual_seed(0)
    n = 600
    X = t.randn(n, 4, generator=gen)
    y = (X[:, 0] > 0).long()
    y_control = (t.rand(n, generator=gen) < 0.3).long()
    train = t.arange(n) < 400
    test = ~train
    calls = []

    def probe_fn(X_train, y_train, X_test, y_test):
        calls.append((X_train.shape[0], X_test.shape[0], float(y_train.float().mean()), float(y_test.float().mean())))
        # "A probe": predicts the sign of feature 0, and reports its accuracy against the labels it was given.
        pred = (X_test[:, 0] > 0).long()
        return float((pred == y_test).float().mean())

    task_acc, control_acc, sel = selectivity(probe_fn, X, y, y_control, train, test)
    assert len(calls) == 2, f"call probe_fn once for the task and once for the control task, you called it {len(calls)} times"
    assert all(c[0] == 400 and c[1] == 200 for c in calls), "probe_fn(X_train, y_train, X_test, y_test): train on the train mask, score on the test mask"
    assert abs(task_acc - 1.0) < 1e-9, f"the task accuracy of this probe is 1.0, got {task_acc}"
    expected_control = float(((X[test, 0] > 0).long() == y_control[test]).float().mean())
    assert abs(control_acc - expected_control) < 1e-9, "the control accuracy should come from probe_fn run on the control labels"
    assert abs(sel - (task_acc - control_acc)) < 1e-9, f"selectivity is task accuracy minus control accuracy, got {sel}"
    print("All tests in `test_selectivity` passed!")


def _bits_for_constant_probe(y: np.ndarray, ends: list[int], p: float) -> float:
    bits = ends[0] * 1.0
    for a, b in zip(ends[:-1], ends[1:]):
        for label in y[a:b]:
            bits += -np.log2(p if label else 1 - p)
    return bits


def test_online_code_length(online_code_length: Callable):
    # A hand-worked example: 8 labels, the first 2 sent with a uniform code (1 bit each), the other 6 with a constant probe.
    y = t.tensor([1, 0, 1, 1, 0, 0, 0, 0])
    X = t.zeros(8, 1)

    def constant_probe(X_train, y_train, X_eval):
        return t.full((len(X_eval),), 0.25, dtype=t.float64)

    bits, compression = online_code_length(constant_probe, X, y, (0.25, 1.0))
    expected = _bits_for_constant_probe(y.numpy(), [2, 8], 0.25)  # 2 + 1*2 (p=.25) ... worked out in the loop
    assert abs(bits - expected) < 1e-6, f"expected {expected:.4f} bits (2 for the first block, then -log2 p for each of the other 6 labels), got {bits:.4f}"
    assert abs(compression - 8 / expected) < 1e-6, f"compression is the uniform code length (n bits) divided by yours, expected {8 / expected:.4f}, got {compression:.4f}"

    from sklearn.linear_model import LogisticRegression

    def logistic_probe(X_train, y_train, X_eval):
        if len(set(y_train.tolist())) < 2:
            return t.full((len(X_eval),), 0.5, dtype=t.float64)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(X_train.numpy(), y_train.numpy())
        return t.tensor(clf.predict_proba(X_eval.numpy())[:, 1])

    fractions = (0.02, 0.05, 0.1, 0.2, 0.4, 1.0)
    gen = t.Generator().manual_seed(0)
    # Perfectly predictable labels: the code gets much shorter than one bit per label.
    n = 1000
    Xp = t.randn(n, 5, generator=gen).double()
    yp = (Xp[:, 0] > 0).long()
    _, comp_easy = online_code_length(logistic_probe, Xp, yp, fractions)
    assert comp_easy > 2.5, f"labels a probe can read should compress by a large factor, got {comp_easy:.2f}"
    # Random labels, many features: nothing to learn, so no compression. A coder that peeks at the block it is coding would still compress.
    Xr = t.randn(n, 200, generator=gen).double()
    yr = (t.rand(n, generator=gen) < 0.5).long()
    _, comp_random = online_code_length(logistic_probe, Xr, yr, fractions)
    assert comp_random < 1.05, (
        f"random labels cannot be compressed, but you got a compression of {comp_random:.2f}. "
        "Each block must be coded with a probe trained only on the blocks BEFORE it."
    )
    print("All tests in `test_online_code_length` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 4: random-direction controls


def test_ablate_direction(ablate_direction: Callable):
    gen = t.Generator().manual_seed(0)
    resid = t.randn(2, 5, 8, generator=gen)
    v = t.randn(8, generator=gen)
    out = ablate_direction(resid, v)
    assert out.shape == resid.shape, f"the shape should not change, got {tuple(out.shape)}"
    unit = v / v.norm()
    assert (out @ unit).abs().max() < 1e-5, "after the ablation nothing should be left along the direction"
    t.testing.assert_close(ablate_direction(resid, 5.0 * v), out, atol=1e-5, rtol=1e-5)
    t.testing.assert_close(ablate_direction(out, v), out, atol=1e-5, rtol=1e-5)
    other = t.randn(8, generator=gen)
    other = other - (other @ unit) * unit  # perpendicular to v
    t.testing.assert_close(ablate_direction(other[None, None, :], v)[0, 0], other, atol=1e-5, rtol=1e-5)
    print("All tests in `test_ablate_direction` passed!")


def test_random_direction_null(random_direction_null: Callable):
    seen = []

    def effect_fn(v):
        seen.append(v.clone())
        return v[0] * 3.0 + 1.0

    null = random_direction_null(effect_fn, 6, 4, t.Generator().manual_seed(5))
    assert tuple(null.shape) == (4,), f"one effect per random direction, shape (4,), got {tuple(null.shape)}"
    assert len(seen) == 4, "call effect_fn once for each direction"
    assert all(abs(float(v.norm()) - 1) < 1e-5 for v in seen), "each random direction should have unit length, so that it is comparable with the claimed direction"
    expected = t.randn(4, 6, generator=t.Generator().manual_seed(5))
    expected = expected / expected.norm(dim=-1, keepdim=True)
    t.testing.assert_close(t.stack(seen), expected, atol=1e-6, rtol=1e-6, msg=lambda m: "draw the directions with t.randn(n, d, generator=generator) and normalise each row. " + m)
    t.testing.assert_close(null, expected[:, 0] * 3.0 + 1.0, atol=1e-6, rtol=1e-6)
    # The GPT-2 ablation returns a Python float.
    floats = random_direction_null(lambda v: float(v[0]), 6, 4, t.Generator().manual_seed(5))
    t.testing.assert_close(floats, expected[:, 0], atol=1e-6, rtol=1e-6, check_dtype=False)
    print("All tests in `test_random_direction_null` passed!")


def test_percentile_of_claim(percentile_of_claim: Callable):
    null = t.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    # A float32 mean can differ from the exact fraction by a few times 1e-8.
    tol = 1e-7
    assert abs(percentile_of_claim(5.0, null) - 1.0) < tol, "a claim above every effect scores 1.0"
    assert abs(percentile_of_claim(-1.0, null)) < tol, "a claim below every effect scores 0.0"
    assert abs(percentile_of_claim(2.5, null) - 0.6) < tol, "2.5 beats 3 of the 5 null effects"
    assert abs(percentile_of_claim(2.0, null) - 0.5) < tol, "an exact tie counts as half, so (2 + 0.5) / 5 = 0.5"
    assert abs(percentile_of_claim(0.0, null) - 0.1) < tol, "a tie with the smallest gives 0.5 / 5 = 0.1"
    print("All tests in `test_percentile_of_claim` passed!")


# --------------------------------------------------------------------------------------------------------------
# Part 5: the subspace-patching illusion


def test_swap_last(swap_last: Callable):
    """Compare with the two original rows, even if the hook edits its input in place."""
    for pos, d in [(1, 3), (4, 5)]:
        original = t.arange(2 * d * pos, dtype=t.float64).reshape(2, d, pos).transpose(1, 2)
        got = swap_last(original.clone(), hook=None)
        assert isinstance(got, t.Tensor) and got.shape == original.shape, "Return the whole [2, pos, d] tensor."
        t.testing.assert_close(got[:, :-1], original[:, :-1], msg="Only exchange the vectors at the final position.")
        t.testing.assert_close(got[0, -1], original[1, -1], msg="The first prompt should get the second prompt's vector.")
        t.testing.assert_close(got[1, -1], original[0, -1], msg="Did the first write change the vector you saved?")
    print("All tests in `test_swap_last` passed!")


def hand_network_fixture():
    """Three units. Unit 0 is *disconnected* (it varies with the input but the readout ignores it), unit 1 is *dormant*
    (the readout reads it, but it is 0 on every input) and unit 2 is the real mechanism (read, and it varies)."""
    readout = t.tensor([0.0, 1.0, 1.0])
    clean = t.tensor([2.0, 0.0, 1.0])
    corrupt = t.tensor([0.0, 0.0, 0.0])
    return readout, clean, corrupt


def test_patch_subspace(patch_subspace: Callable):
    readout, clean, corrupt = hand_network_fixture()
    e0, e1, e2 = t.eye(3)
    out = lambda v: float(patch_subspace(clean, corrupt, v) @ readout)
    assert abs(out(e2) - 1.0) < 1e-6, "patching along the real mechanism (unit 2) carries the whole clean output, 1.0"
    assert abs(out(e0)) < 1e-6, "patching along the disconnected unit changes nothing the readout can see"
    assert abs(out(e1)) < 1e-6, "the dormant unit is 0 on both inputs, so patching along it alone changes nothing"
    both = patch_subspace(clean, corrupt, e0 + e1)
    t.testing.assert_close(both, t.tensor([1.0, 1.0, 0.0]), atol=1e-6, rtol=0, msg=lambda m: "patching along (e0 + e1) moves the corrupt activation by (clean - corrupt) . v-hat along v-hat. " + m)
    assert abs(float(both @ readout) - 1.0) < 1e-6, "the sum of the two does flip the output, which is the illusion"
    t.testing.assert_close(patch_subspace(clean, corrupt, 10 * (e0 + e1)), both, atol=1e-6, rtol=0)
    # The same network seen through a different basis: the answer cannot depend on how the units are labelled.
    gen = t.Generator().manual_seed(0)
    Q, _ = t.linalg.qr(t.randn(3, 3, generator=gen))
    clean_q, corrupt_q, readout_q = Q @ clean, Q @ corrupt, Q @ readout
    got = patch_subspace(clean_q, corrupt_q, Q @ (e0 + e1))
    t.testing.assert_close(got, Q @ both, atol=1e-5, rtol=1e-5)
    # Batches: one patch per row.
    batch = patch_subspace(t.stack([clean, clean]), t.stack([corrupt, 2 * clean]), e2)
    t.testing.assert_close(batch[0], t.tensor([0.0, 0.0, 1.0]), atol=1e-6, rtol=0)
    t.testing.assert_close(batch[1], t.tensor([4.0, 0.0, 1.0]), atol=1e-6, rtol=0)
    print("All tests in `test_patch_subspace` passed!")


def test_pearson_on(pearson_on: Callable):
    """Check centring inside the subset and the case where a score stops varying."""
    from statistics import correlation

    scores = np.array([3, 5, 6, 9, 20], dtype=float)
    ratings = np.array([1, 4, 2, 5, 1], dtype=float)
    keep = np.array([True, False, True, True, False])
    expected = correlation([3, 6, 9], [1, 2, 5])
    got = pearson_on(scores.copy(), ratings.copy(), keep.copy())
    assert got is not None and np.isclose(got, expected), (
        "Select the same three rows from both columns before computing either mean or either length."
    )
    x = np.array([1, 2, 3])
    assert np.isclose(pearson_on(x, x[::-1], np.ones(3, dtype=bool)), -1), (
        "Reversing these three scores gives r = -1. Keep the sign and centre both columns."
    )
    for mask in (keep, scores == 3, scores < 0):
        for a, b in ((keep, ratings), (scores, keep)):
            assert pearson_on(a, b, mask) is None, (
                "A constant column or fewer than two pairs makes r undefined. Return None, even for a binary flag."
            )
    assert pearson_on(np.full(3, 0.1), x, np.ones(3, dtype=bool)) is None, (
        "Check whether the original values are equal. Floating-point centring can leave a tiny nonzero residue."
    )
    print("All tests in `test_pearson_on` passed!")
