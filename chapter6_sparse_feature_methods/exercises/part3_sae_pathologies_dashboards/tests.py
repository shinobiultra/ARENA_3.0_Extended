"""Tests for 6.3. Each test takes the learner's function and checks it on small cases with known answers."""

import itertools

import numpy as np
import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------


def test_encode_relu(fn):
    x = np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    E = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    np.testing.assert_allclose(fn(x, E, np.zeros(2)), [[0, 0], [1, 0], [0, 1]])
    np.testing.assert_allclose(fn(x, E, np.array([-2.0, -2.0])), 0)
    np.testing.assert_allclose(fn(x, E, np.array([0.5, 0.0])), [[0.5, 0], [1.5, 0], [0.5, 1]])
    print("All tests in test_encode_relu passed!")


def test_precision_recall(fn):
    assert fn(np.array([0.0, 1.0, 1.0, 1.0, 0.0]), np.array([1, 1, 1, 1, 0])) == (1.0, 0.75)
    assert fn(np.array([1.0, 1.0, 0.0]), np.array([1, 0, 1])) == (0.5, 0.5)
    assert fn(np.zeros(3), np.array([1, 0, 0])) == (0.0, 0.0), "a feature that never fires has precision 0"
    assert fn(np.ones(2), np.zeros(2)) == (0.0, 0.0), "with no positives, recall is 0"
    assert fn(np.array([0.5, 1.0]), np.array([1, 1]), 0.5) == (1.0, 0.5), "an activation equal to the threshold is off"
    print("All tests in test_precision_recall passed!")


def test_absorption_candidates(fn):
    concept = np.array([1, 1, 0, 1], bool)
    primary = np.array([0.0, 1.0, 0.0, 0.0])
    alternatives = np.array([[1.0], [0.0], [1.0], [0.0]])
    np.testing.assert_array_equal(fn(concept, primary, alternatives), [True, False, False, False])
    assert not fn(concept, primary, np.empty((4, 0))).any(), "with no alternatives nothing can absorb"
    print("All tests in test_absorption_candidates passed!")


def test_ablate_features(fn):
    x = np.array([[3.0, 7.0]])
    codes = np.array([[1.0, 2.0]])
    D = np.eye(2)
    np.testing.assert_allclose(fn(x, codes, D, [0]), [[2, 7]], err_msg="keep the reconstruction error")
    np.testing.assert_allclose(fn(x, codes, D, []), x)
    np.testing.assert_allclose(fn(x, codes, D, [0, 1]), x - codes @ D)
    print("All tests in test_ablate_features passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


def _planted_probe_data(seed=0, n=2000, d=16):
    generator = t.Generator().manual_seed(seed)
    x = t.randn(n, d, generator=generator)
    labels = x[:, 0] + 0.5 * x[:, 1] > 1.0
    # A large offset and scale: a probe that forgets to map its weights back to raw units gets the bias wrong.
    return 50.0 + 10.0 * x, labels


def test_first_letter_probe(fn):
    acts, labels = _planted_probe_data()
    direction, bias = fn(acts[:1500], labels[:1500])
    assert direction.shape == (acts.shape[1],), "return a direction of shape (d_model,)"
    assert t.as_tensor(bias).numel() == 1, "return a scalar bias"
    predictions = (acts[1500:] @ direction + bias) > 0
    accuracy = (predictions == labels[1500:]).float().mean().item()
    assert accuracy > 0.95, f"held-out accuracy {accuracy:.3f}: check the bias is in the same units as the inputs"
    true_direction = t.tensor([1.0, 0.5] + [0.0] * 14)
    cosine = t.nn.functional.cosine_similarity(direction, true_direction, dim=0).item()
    assert cosine > 0.9, f"cosine with the planted direction is {cosine:.3f}"
    print("All tests in test_first_letter_probe passed!")


def test_match_feature_to_probe(fn):
    W_dec = t.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],  # the biggest dot product, but not the biggest cosine
            [0.6, 0.8, 0.0],
            [-1.0, -0.1, 0.0],  # the biggest |cosine|, but pointing the wrong way
        ]
    )
    direction = t.tensor([0.9, 0.3, 0.0])
    expected = int(t.nn.functional.cosine_similarity(W_dec, direction[None], dim=1).argmax())
    assert fn(W_dec, direction) == expected, "pick the largest cosine, not the largest dot product or |cosine|"
    assert fn(W_dec, 10.0 * direction) == expected, "the direction's length must not matter"
    print("All tests in test_match_feature_to_probe passed!")


def _planted_absorption():
    # Latent 0 is the "main" letter feature; latents 2, 4 and 5 are token features that carry some of the letter.
    W_dec = t.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.0, 0.7],
            [0.0, 0.0, 1.0],
            [0.6, 0.8, 0.0],
            [0.5, 0.0, 0.866],
        ]
    )
    codes = t.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # letter word, main fires
            [0.0, 0.5, 2.0, 0.0, 0.0, 0.0],  # letter word, main silent, latent 2 carries all of it: absorbed
            [0.0, 0.0, 0.5, 0.0, 0.5, 0.6],  # main silent, the letter is spread over 3 latents (top share 0.37)
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],  # not a letter word
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # letter word the probe misses
        ]
    )
    acts = codes @ W_dec
    is_letter = t.tensor([True, True, True, False, True])
    probe_w, probe_b = t.tensor([1.0, 0.0, 0.0]), t.tensor(-0.5)
    return codes, W_dec, probe_w, probe_b, acts, is_letter


def test_absorption_report(fn):
    codes, W_dec, probe_w, probe_b, acts, is_letter = _planted_absorption()
    report = fn(codes, W_dec, probe_w, probe_b, acts, is_letter, main=0)
    assert abs(report["recall"] - 0.25) < 1e-6, f"main fires on 1 of 4 letter words, got recall {report['recall']}"
    assert abs(report["precision"] - 1.0) < 1e-6
    assert report["probe_hits"].tolist() == [True, True, True, False, False], "probe hits are letter words it detects"
    assert report["missed"].tolist() == [False, True, True, False, False]
    assert report["absorbed"].tolist() == [False, True, False, False, False], (
        "absorbed needs the top latent to carry at least min_share of the positive contributions"
    )
    assert report["absorber"].tolist() == [-1, 2, -1, -1, -1], "use -1 for words that aren't absorbed"
    assert abs(report["absorption_rate"] - 1 / 3) < 1e-6, "divide by the probe hits, not by all letter words"
    loose = fn(codes, W_dec, probe_w, probe_b, acts, is_letter, main=0, min_share=0.0)
    assert loose["absorbed"].tolist() == [False, True, True, False, False]
    assert loose["absorber"].tolist() == [-1, 2, 2, -1, -1]
    print("All tests in test_absorption_report passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------------------------------------------------


def test_children(fn):
    parent = t.tensor([1.0, 0.0, 0.0])
    wider = t.tensor([[0.0, 1.0, 0.0], [3.0, 3.0, 0.0], [0.6, 0.0, 0.8], [-1.0, 0.0, 0.0], [0.9, 0.1, 0.0]])
    indices, cosines = fn(parent, wider, k=2)
    assert indices.tolist() == [4, 1], "rank by cosine; the decoder rows have different lengths"
    np.testing.assert_allclose(cosines.numpy(), [0.9 / np.hypot(0.9, 0.1), 1 / np.sqrt(2)], rtol=1e-5)
    print("All tests in test_children passed!")


def test_split_tree(fn, children):
    parent = t.tensor([1.0, 0.0])
    level1 = t.tensor([[0.8, 0.6], [0.8, -0.6], [0.0, 1.0]])
    level2 = t.tensor([[0.6, 0.8], [1.0, 0.0], [0.6, -0.8], [0.0, -1.0]])
    tree = fn(parent, [level1, level2], k=2, children=children)
    assert [width for width, _ in tree] == [3, 4], "one entry per wider dictionary, labelled by its width"
    assert sorted(tree[0][1]) == [0, 1]
    # The children of level-1 features 0 and 1 in level 2 are {0, 1} and {2, 1}: feature 1 is shared.
    assert sorted(tree[1][1]) == [0, 1, 2], "follow each child into the next width and keep each feature once"
    print("All tests in test_split_tree passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4
# ---------------------------------------------------------------------------------------------------------------------


def test_head_preactivation_contributions(fn):
    z = t.tensor([[[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [2.0, 0.0]]])
    W_enc = t.arange(12.0).reshape(4, 3) - 4
    actual = fn(z, W_enc)
    assert actual.shape == (2, 2, 3), "shape (positions, heads, features)"
    t.testing.assert_close(actual.sum(1), z.reshape(2, 4) @ W_enc)
    for n, h, f in itertools.product(range(2), range(2), range(3)):
        assert actual[n, h, f] == sum(z[n, h, d] * W_enc[h * 2 + d, f] for d in range(2))
    print("All tests in test_head_preactivation_contributions passed!")


def test_head_decoder_logit_effects(fn):
    D = t.tensor([[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 3.0]])
    W_O = t.arange(16.0).reshape(2, 2, 4) / 10
    W_U = t.arange(12.0).reshape(4, 3) / 7
    actual = fn(D, W_O, W_U)
    assert actual.shape == (2, 2, 3), "shape (features, heads, vocab)"
    for f, h in itertools.product(range(2), range(2)):
        t.testing.assert_close(actual[f, h], D[f, h * 2 : h * 2 + 2] @ W_O[h] @ W_U)
    print("All tests in test_head_decoder_logit_effects passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 5
# ---------------------------------------------------------------------------------------------------------------------


def test_dashboard_record(fn):
    words = ["sun", "sea", "cat", "sky", "dog"]
    activations = t.tensor([0.0, 3.0, 1.0, 2.0, 0.0])
    concept = t.tensor([True, True, False, True, False])
    logit_effects = t.tensor([0.5, -2.0, 1.5, 0.0])
    vocab = ["a", "b", "c", "d"]
    record = fn(7, "starts with s", words, activations, concept, logit_effects, vocab, k=2)
    assert record["feature"] == 7 and record["label"] == "starts with s"
    assert record["top_examples"] == [("sea", 3.0), ("sky", 2.0)]
    assert abs(record["precision"] - 2 / 3) < 1e-6 and abs(record["recall"] - 2 / 3) < 1e-6
    assert record["top_logits"] == [("c", 1.5), ("a", 0.5)], "the k tokens the decoder direction promotes most"
    assert record["n_active"] == 3
    print("All tests in test_dashboard_record passed!")


def test_validate_dashboard(fn):
    record = {"precision": 0.8, "recall": 0.7}
    checks = fn(record, ablation_effect=1.0, control_effect=0.1)
    assert checks == {"precise": True, "covers": True, "causal": True, "label_survives": True}
    checks = fn({"precision": 0.8, "recall": 0.1}, ablation_effect=1.0, control_effect=0.1)
    assert checks["covers"] is False and checks["label_survives"] is False, "low recall fails the coverage audit"
    checks = fn(record, ablation_effect=0.1, control_effect=0.2)
    assert checks["causal"] is False, "the ablation must beat the control"
    checks = fn({"precision": 0.5, "recall": 0.5}, ablation_effect=1.0, control_effect=0.1)
    assert checks["precise"] is False and checks["covers"] is True, "thresholds are >= 0.6 and >= 0.5"
    print("All tests in test_validate_dashboard passed!")


def test_neuronpedia_url(fn):
    assert fn("gpt2-small", "8-res-jb", 8614) == "https://www.neuronpedia.org/gpt2-small/8-res-jb/8614"
    assert fn("gpt2-small", "5-att-kk", 0) == "https://www.neuronpedia.org/gpt2-small/5-att-kk/0"
    print("All tests in test_neuronpedia_url passed!")
