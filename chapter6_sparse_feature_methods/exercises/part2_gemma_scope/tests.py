"""Tests for [6.2] Gemma Scope and Feature Steering.

Every test takes the learner's function. The oracles are hand-worked numbers, a library AUC, brute-force checks and a
small fake SAE repository written to a temporary folder, so no test needs a download.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import torch as t
from safetensors.torch import save_file


def _fake_artifact(directory: Path, *, architecture: str = "jump_relu", width: int = 5, d_model: int = 3, drop: str | None = None, wrong_shape: bool = False) -> None:
    (directory / "art").mkdir(parents=True, exist_ok=True)
    (directory / "art" / "config.json").write_text(json.dumps({"architecture": architecture, "width": width, "type": "sae"}))
    tensors = {
        "w_enc": t.randn(d_model, width),
        "w_dec": t.randn(width + (1 if wrong_shape else 0), d_model),
        "b_enc": t.randn(width),
        "b_dec": t.randn(d_model),
        "threshold": t.rand(width) + 0.5,
    }
    if drop:
        del tensors[drop]
    save_file(tensors, str(directory / "art" / "params.safetensors"))


def test_load_gemma_scope_sae(load_gemma_scope_sae: Callable):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        _fake_artifact(root)
        calls = []

        def download(repo_id: str, filename: str, revision: str | None = None, **_):
            calls.append((repo_id, filename, revision))
            return str(root / filename)

        sae = load_gemma_scope_sae("some/repo", "abc123", "art", download=download)
        assert set(sae) >= {"w_enc", "w_dec", "b_enc", "b_dec", "threshold"}, f"missing tensors; got {sorted(sae)}"
        assert tuple(sae["w_enc"].shape) == (3, 5) and tuple(sae["w_dec"].shape) == (5, 3)
        assert all(sae[name].dtype == t.float32 for name in ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")), "return float32 tensors"
        assert calls and all(call[0] == "some/repo" and call[2] == "abc123" for call in calls), "every download must name the repository and the pinned revision"
        assert {call[1] for call in calls} == {"art/config.json", "art/params.safetensors"}, f"download art/config.json and art/params.safetensors, not {[c[1] for c in calls]}"

        for label, options in (("a missing tensor", dict(drop="threshold")), ("a decoder of the wrong shape", dict(wrong_shape=True)), ("a non-JumpReLU architecture", dict(architecture="standard"))):
            _fake_artifact(root, **options)
            try:
                load_gemma_scope_sae("some/repo", "abc123", "art", download=download)
            except ValueError:
                continue
            raise AssertionError(f"the loader must raise a ValueError for {label}")
    print("All tests in `test_load_gemma_scope_sae` passed!")


def test_reconstruction_report(reconstruction_report: Callable):
    resid = t.tensor([[[1.0, 10.0], [3.0, 12.0], [100.0, 100.0]], [[-1.0, 10.0], [1.0, 12.0], [50.0, 50.0]]])
    mask = t.tensor([[True, True, False], [True, True, False]])
    reconstruction = resid.clone()
    reconstruction[0, 0] = t.tensor([0.0, 10.0])
    reconstruction[1, 1] = t.tensor([1.0, 11.0])
    reconstruction[0, 2] = t.tensor([-500.0, 0.0])  # a padded position: must not count
    feature_acts = t.zeros(2, 3, 4)
    feature_acts[0, 0, :2] = 1.0
    feature_acts[0, 1, 0] = 2.0
    feature_acts[1, 0, :3] = 1.0
    feature_acts[1, 2, :] = 5.0  # padded
    report = reconstruction_report(resid, feature_acts, reconstruction, mask, ce_clean=3.0, ce_spliced=3.5, ce_zero=13.0)
    # real tokens: (1,10) (3,12) (-1,10) (1,12); mean (1, 11); squared deviations 0+1, 4+1, 4+1, 0+1 = 12; errors 1 + 1 = 2
    assert abs(report["fvu"] - 2 / 12) < 1e-6, f"fvu should be 2/12 = {2 / 12:.4f}, got {report['fvu']:.4f}. Is the mean in the denominator one vector (a mean for each dimension, over the real tokens)?"
    assert abs(report["l0"] - (2 + 1 + 3 + 0) / 4) < 1e-6, f"l0 should average the features on over the 4 real tokens: 1.5, got {report['l0']}"
    assert abs(report["loss_recovered"] - (13.0 - 3.5) / (13.0 - 3.0)) < 1e-6, f"loss recovered should be (zero - spliced)/(zero - clean) = 0.95, got {report['loss_recovered']}"
    print("All tests in `test_reconstruction_report` passed!")


def test_feature_selection(select_feature_by_mean_difference: Callable):
    scores = t.tensor([[9.0, 5.0, 0.0, 20.0], [9.0, 4.0, 0.0, 20.0], [0.0, 0.0, 8.0, 20.0], [0.0, 1.0, 9.0, 20.0], [1.0, 1.0, 7.0, 20.0]])
    labels = t.tensor([True, True, False, False, False])
    chosen = select_feature_by_mean_difference(scores, labels)
    assert isinstance(chosen, int), f"return a Python int, not {type(chosen).__name__}"
    assert chosen == 0, f"feature 0 has the largest positive mean difference: expected 0, got {chosen} (feature 2 fires on the *other* class, and feature 3 equally on both)"
    assert select_feature_by_mean_difference(scores, ~labels) == 2, "with the labels flipped, feature 2 is the one"
    print("All tests in `test_feature_selection` passed!")


def test_roc_auc(roc_auc: Callable):
    from sklearn.metrics import roc_auc_score

    labels = t.tensor([True, True, False, False, True, False])
    auc = roc_auc(t.tensor([0.9, 0.8, 0.2, 0.1, 0.7, 0.3]), labels)
    assert isinstance(auc, float), f"return a Python float, not a {type(auc).__name__}"
    assert abs(roc_auc(t.tensor([0.9, 0.8, 0.2, 0.1, 0.7, 0.3]), labels) - 1.0) < 1e-9, "a perfect separator has AUC 1"
    assert abs(roc_auc(t.tensor([0.1, 0.2, 0.8, 0.9, 0.3, 0.7]), labels) - 0.0) < 1e-9, "a perfectly wrong separator has AUC 0"
    tied = t.tensor([1.0, 1.0, 1.0, 1.0])
    assert abs(roc_auc(tied, t.tensor([True, True, False, False])) - 0.5) < 1e-9, "a score that never varies has AUC 0.5: ties count half"
    half_tied = t.tensor([0.0, 0.0, 0.0, 5.0])
    assert abs(roc_auc(half_tied, t.tensor([False, False, True, True])) - 0.75) < 1e-9, "a tie between a positive and a negative counts half, so 0.75 here"
    generator = t.Generator().manual_seed(0)
    for _ in range(5):
        scores = t.randint(0, 6, (40,), generator=generator).float()  # many ties
        labels = t.rand(40, generator=generator) < 0.4
        expected = roc_auc_score(labels.numpy(), scores.numpy())
        assert abs(roc_auc(scores, labels) - expected) < 1e-6, f"disagrees with sklearn on random tied scores: {roc_auc(scores, labels):.4f} vs {expected:.4f}"
    print("All tests in `test_roc_auc` passed!")


def test_permutation_null(permutation_null: Callable, roc_auc: Callable):
    generator = t.Generator().manual_seed(1)
    labels = t.tensor([True] * 30 + [False] * 30)
    scores = t.rand(60, generator=generator) + labels.float() * 2.0  # a perfect separator
    null = permutation_null(scores, labels, roc_auc, n=200, seed=0)
    assert tuple(null.shape) == (200,), f"expected 200 shuffled AUCs, got shape {tuple(null.shape)}"
    assert abs(null.mean() - 0.5) < 0.03, f"shuffled labels should give AUCs around 0.5, but the mean is {null.mean():.3f}"
    assert null.std() > 0.03, "every shuffle must be different: the AUCs barely vary"
    assert null.max() < 0.85, "no shuffle of the labels should separate these scores"
    again = permutation_null(scores, labels, roc_auc, n=200, seed=0)
    t.testing.assert_close(null, again, msg="the same seed must give the same null")
    other = permutation_null(scores, labels, roc_auc, n=200, seed=1)
    assert not t.equal(null, other), "another seed must give other shuffles: is `seed` used?"
    # each shuffle keeps the class sizes: scoring the same shuffled labels by hand
    unequal = t.tensor([True] * 5 + [False] * 55)
    def keeps_class_sizes(scores, shuffled):
        assert int(shuffled.sum()) == 5, "a shuffle must keep the number of labelled prompts (5), not resample the labels"
        return roc_auc(scores, shuffled)

    null2 = permutation_null(t.arange(60.0), unequal, keeps_class_sizes, n=50, seed=3)
    assert abs(null2.mean() - 0.5) < 0.06
    print("All tests in `test_permutation_null` passed!")


def test_top_activating_examples(top_activating_examples: Callable):
    acts = t.zeros(3, 4, 5)
    acts[0, 1, 2] = 4.0
    acts[1, 3, 2] = 7.0
    acts[2, 0, 2] = 6.0
    acts[2, 2, 2] = 5.0
    acts[1, 0, 2] = 100.0  # a padded position: must not count
    acts[0, 0, 3] = 50.0  # another feature
    mask = t.tensor([[True, True, True, True], [False, True, True, True], [True, True, True, False]])
    mask[1, 0] = False
    found = top_activating_examples(acts, mask, feature=2, k=3)
    assert [(p, q) for p, q, _ in found] == [(1, 3), (2, 0), (2, 2)], f"expected the 3 largest real activations, largest first, as (prompt, position): got {[(p, q) for p, q, _ in found]}"
    assert [round(float(v), 3) for _, _, v in found] == [7.0, 6.0, 5.0]
    assert len(top_activating_examples(acts, mask, feature=2, k=1)) == 1
    print("All tests in `test_top_activating_examples` passed!")


def test_direct_logit_attribution(direct_logit_attribution: Callable):
    unembed = t.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [-1.0, 0.0], [0.0, -3.0], [0.5, 0.5]])
    direction = t.tensor([1.0, 0.5])
    top, bottom, effects = direct_logit_attribution(direction, unembed, k=2)
    t.testing.assert_close(effects, unembed @ direction, msg="effects are the logit change per unit of the feature: unembed @ direction")
    assert top.tolist() == [2, 0], f"the 2 tokens it writes up most, largest first: expected [2, 0], got {top.tolist()}"
    assert bottom.tolist() == [4, 3], f"the 2 tokens it writes down most, most negative first: expected [4, 3], got {bottom.tolist()}"
    print("All tests in `test_direct_logit_attribution` passed!")


def test_push_square(push_square: Callable):
    # 12 made-up tokens. Tokens 3 and 9 have the most extreme effects, but aren't readable, so nobody may pick them.
    unembed = t.tensor([[5.0, 1], [4, -6], [-3, 4], [9, 9], [0, 7], [-5, 0], [1, -4], [2, 2], [-1, -1], [-9, -9], [3, 3], [0, 0]])
    vectors = t.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.5]])
    changes = t.tensor(
        [
            [2.0, 4, -2, 50, 1, -6, 3, 0, 0, -50, 7, 0],
            [1.0, -3, 5, 40, 3, 0, -1, 2, 8, -40, 0, 0],
            [0.0, 6, -8, 30, -4, 2, 2, 0, 0, 30, -9, 1],
        ]
    )

    def pick_words(effects: t.Tensor, largest: bool) -> list[int]:
        order = sorted(range(12), key=lambda token: float(effects[token]), reverse=largest)
        return [token for token in order if token not in (3, 9)][:2]

    # Worked out by hand. Direction 0 raises tokens 0 and 1 most and lowers 5 and 2, direction 1 raises 4 and 2 and lowers
    # 1 and 6, direction 2 raises 0 and 10 and lowers 5 and 8. So entry (0, 0) is (2 + 4) / 2 - (-6 - 2) / 2 = 7.
    expected = t.tensor([[7.0, -4.0, 7.5], [-3.5, 6.0, -3.5], [6.0, -10.0, -5.5]])
    square = push_square(vectors, changes, unembed, pick_words)
    assert tuple(square.shape) == (3, 3), f"3 directions give a square of shape (3, 3), one row per push and one column per owner of the words; got {tuple(square.shape)}"
    assert not t.allclose(square, expected.T), "rows and columns are swapped: a row is a push, a column is one direction's words"
    t.testing.assert_close(square, expected, msg=lambda m: f"entry (i, j) reads the logit changes of push i at the words that direction j's own direct effect picks\n{m}")
    print("All tests in `test_push_square` passed!")


def test_steer_residual(steer_residual: Callable):
    resid = t.arange(12.0).reshape(2, 3, 2)
    direction = t.tensor([1.0, -2.0])
    out = steer_residual(resid, direction, 3.0)
    t.testing.assert_close(out, resid + t.tensor([3.0, -6.0]), msg="steering adds coefficient * direction at every position")
    t.testing.assert_close(steer_residual(resid, direction, 0.0), resid, msg="coefficient 0 must change nothing")
    assert out.shape == resid.shape
    assert not t.equal(resid, out) and resid[0, 0, 0] == 0.0, "do not modify the input in place"
    print("All tests in `test_steer_residual` passed!")


def test_ablate_feature(ablate_feature: Callable):
    resid = t.ones(2, 3, 2) * 10
    acts = t.tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 3.0]])
    direction = t.tensor([1.0, -0.5])
    out = ablate_feature(resid, acts, direction)
    expected = resid.clone()
    expected[0, 1] -= 2.0 * direction
    expected[1, 0] -= 1.0 * direction
    expected[1, 2] -= 3.0 * direction
    t.testing.assert_close(out, expected, msg="ablation subtracts activation * direction, only where the feature fires")
    half = ablate_feature(resid, acts, direction, fraction=0.5)
    t.testing.assert_close(half, resid - 0.5 * (resid - expected), msg="fraction=0.5 removes half of the feature's contribution")
    t.testing.assert_close(ablate_feature(resid, acts, direction, fraction=0.0), resid)
    print("All tests in `test_ablate_feature` passed!")


def test_steering_dose_curve(steering_dose_curve: Callable, steer_residual: Callable):
    direction = t.tensor([2.0, 0.0, 1.0])
    seen = []

    def measure(edit):
        out = edit(t.full((1, 1, 3), 7.0))
        seen.append(out[0, 0].tolist())
        return float(out[0, 0, 0]), float(out[0, 0, 2]) + 100.0

    curve = steering_dose_curve(measure, direction, [-1.0, 0.0, 2.0, 5.0], steer_residual)
    assert isinstance(curve, np.ndarray), f"return a NumPy array, not a {type(curve).__name__}: later cells index it with curve[..., column]"
    assert curve.shape == (4, 2), f"one (target, perplexity) pair per coefficient: expected shape (4, 2), got {curve.shape}"
    message = "each edit must add its own coefficient * direction to the residual stream it is given, which is 7 everywhere here"
    np.testing.assert_allclose(curve[:, 0], [5.0, 7.0, 11.0, 17.0], err_msg=f"{message} (a closure that remembers only the last coefficient gives [17, 17, 17, 17])")
    np.testing.assert_allclose(curve[:, 1], [106.0, 107.0, 109.0, 112.0])
    print("All tests in `test_steering_dose_curve` passed!")


def test_feature_activation_shift(feature_activation_shift: Callable):
    a = t.zeros(2, 3, 4)
    a[0, 0, 0] = 1.0
    a[0, 1, 0] = 2.0
    a[1, 0, 1] = 1.0
    a[0, 2, 2] = 9.0  # padded
    a[0, 1, 3] = 1.0
    a[1, 1, 3] = 4.0
    mask_a = t.tensor([[True, True, False], [True, True, False]])
    b = t.zeros(1, 4, 4)
    b[0, :, 0] = 1.0
    b[0, 1, 1] = 1.0
    mask_b = t.tensor([[True, True, True, False]])
    shift = feature_activation_shift(a, mask_a, b, mask_b)
    assert shift.shape == (4,)
    # rates in a (over its 4 real tokens): [2/4, 1/4, 0, 2/4]; in b (over its 3 real tokens): [3/3, 1/3, 0, 0]
    t.testing.assert_close(shift, t.tensor([1.0 - 0.5, 1 / 3 - 0.25, 0.0, -0.5]), msg="shift = rate in b minus rate in a (negative where b fires less), each rate being the fraction of real tokens on which the feature fires")
    print("All tests in `test_feature_activation_shift` passed!")


def test_greedy_token_search(greedy_token_search: Callable):
    target = t.tensor([3, 1, 4, 1, 5, 2])

    def distance(batch: t.Tensor) -> t.Tensor:
        return (batch != target).sum(-1).float()

    start = t.zeros(6, dtype=t.long)
    best, history = greedy_token_search(distance, start, vocabulary=t.arange(8), steps=300, n_candidates=16, seed=0)
    assert best.shape == start.shape
    assert start.sum() == 0, "do not modify the starting prompt in place"
    history = [float(h) for h in history]
    assert history[0] == float(distance(start[None])[0]), "history starts with the distance of the starting prompt"
    assert all(later <= earlier for earlier, later in zip(history, history[1:])), "a greedy search never accepts a worse prompt: the distance must never go up"
    assert float(distance(best[None])[0]) == history[-1], "the returned prompt must be the one the history ends with"
    assert history[-1] <= 1.0, f"300 steps on a 6-token toy should nearly solve it, but the distance is still {history[-1]}"
    again, _ = greedy_token_search(distance, start, vocabulary=t.arange(8), steps=300, n_candidates=16, seed=0)
    assert t.equal(again, best), "the same seed must give the same search"
    print("All tests in `test_greedy_token_search` passed!")
