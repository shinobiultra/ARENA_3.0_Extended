"""Tests for [6.1] SAE Variants.

Every test takes the learner's function. The oracles are hand-worked numbers, small identities and, for the
loss-recovered splice, a tiny random TransformerLens model built from a config, so no test needs a download.
"""

from __future__ import annotations

from typing import Callable

import torch as t
import torch.nn.functional as F


def test_planted_batch(make_planted_dictionary: Callable, sample_planted_batch: Callable):
    dictionary = make_planted_dictionary(n_features=5, d_model=3, seed=4)
    assert dictionary.shape == (5, 3), f"expected a dictionary of shape (5, 3), got {tuple(dictionary.shape)}"
    t.testing.assert_close(dictionary.norm(dim=-1), t.ones(5), msg="dictionary rows must have unit norm")
    t.testing.assert_close(make_planted_dictionary(n_features=5, d_model=3, seed=4), dictionary, msg="the same seed must give the same dictionary")

    batch = sample_planted_batch(dictionary, n_examples=4000, feature_probability=0.25, noise_std=0.0, seed=5)
    assert batch.activations.shape == (4000, 3) and batch.feature_acts.shape == (4000, 5)
    t.testing.assert_close(batch.activations, batch.feature_acts @ dictionary, msg="with no noise, activations must equal feature_acts @ dictionary exactly")
    t.testing.assert_close(batch.labels, batch.feature_acts[:, 0] > 0, msg="labels must say whether the target feature is on")
    on = batch.feature_acts[batch.feature_acts > 0]
    assert on.min() >= 0.5 and on.max() < 1.5, "active magnitudes must lie in [0.5, 1.5)"
    density = (batch.feature_acts > 0).float().mean()
    assert abs(density - 0.25) < 0.03, f"each feature should be on with probability 0.25, but the density is {density:.3f}"
    assert batch.dictionary is dictionary or t.equal(batch.dictionary, dictionary), "the batch must carry the dictionary it was made with"

    again = sample_planted_batch(dictionary, n_examples=4000, feature_probability=0.25, noise_std=0.0, seed=5)
    other = sample_planted_batch(dictionary, n_examples=4000, feature_probability=0.25, noise_std=0.0, seed=6)
    t.testing.assert_close(again.activations, batch.activations, msg="the same seed must give the same batch")
    assert not t.equal(other.feature_acts, batch.feature_acts), "a different seed must give different codes"
    assert t.equal(other.dictionary, batch.dictionary), "held-out data must reuse the same dictionary, or the ground truth changes"

    noisy = sample_planted_batch(dictionary, n_examples=4000, feature_probability=0.25, noise_std=0.1, seed=5)
    noise = noisy.activations - noisy.feature_acts @ dictionary
    assert abs(noise.std() - 0.1) < 0.01, f"noise_std=0.1 should add noise with standard deviation 0.1, got {noise.std():.3f}"
    print("All tests in `test_planted_batch` passed!")


def test_relu_and_topk_encoders(relu_l1_encode: Callable, topk_encode: Callable):
    pre = t.tensor([[-1.0, 3.0, 1.0, 2.0], [0.5, -2.0, 0.0, 4.0]])
    t.testing.assert_close(relu_l1_encode(pre), t.tensor([[0.0, 3.0, 1.0, 2.0], [0.5, 0.0, 0.0, 4.0]]))
    t.testing.assert_close(topk_encode(pre, 2), t.tensor([[0.0, 3.0, 0.0, 2.0], [0.5, 0.0, 0.0, 4.0]]), msg="TopK must keep the k largest activations of each row")
    # A negative coordinate must not use up the budget: clamp first, then select.
    negative = t.tensor([[-5.0, -4.0, 0.5, -1.0]])
    t.testing.assert_close(topk_encode(negative, 2), t.tensor([[0.0, 0.0, 0.5, 0.0]]), msg="negative pre-activations must not take up TopK's budget")
    assert (topk_encode(pre, 1) > 0).sum(-1).tolist() == [1, 1]
    random = t.randn(7, 12, generator=t.Generator().manual_seed(0))
    assert (topk_encode(random, 3) > 0).sum(-1).max() <= 3, "TopK must keep at most k features per row"
    kept = topk_encode(random, 3)
    t.testing.assert_close(kept.sum(-1), random.relu().topk(3, dim=-1).values.sum(-1), msg="the kept values must be the original ones")
    t.testing.assert_close(topk_encode(random, 12), relu_l1_encode(random), msg="with k equal to the width, TopK is just a ReLU")
    print("All tests in `test_relu_and_topk_encoders` passed!")


def test_batchtopk_encode(batchtopk_encode: Callable):
    pre = t.tensor([[5.0, 4.0, 3.0, 0.1], [0.9, 0.2, 0.1, -1.0]])
    out = batchtopk_encode(pre, 2)
    t.testing.assert_close(out, t.tensor([[5.0, 4.0, 3.0, 0.0], [0.9, 0.0, 0.0, 0.0]]), msg="BatchTopK keeps the k * batch largest activations over the whole batch: here one row keeps 3 and the other 1")
    assert (out > 0).sum().item() == 4 and (out > 0).sum(-1).tolist() == [3, 1]
    # With a threshold (inference), each example is treated on its own: keep what clears the threshold.
    t.testing.assert_close(batchtopk_encode(pre, 2, 2.5), t.tensor([[5.0, 4.0, 3.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), msg="with a threshold, keep every activation above it")
    t.testing.assert_close(batchtopk_encode(pre[1:], 2, 2.5), t.zeros(1, 4), msg="a row is judged on its own at inference time, whatever the other rows hold")
    t.testing.assert_close(batchtopk_encode(pre, 2, 3.0), t.tensor([[5.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), msg="an activation exactly at the threshold stays off")
    random = t.randn(16, 10, generator=t.Generator().manual_seed(1))
    assert (batchtopk_encode(random, 3) > 0).sum() <= 3 * 16, "never more than k * batch features in total"
    assert batchtopk_encode(random, 3).shape == random.shape
    print("All tests in `test_batchtopk_encode` passed!")


def test_decode_and_loss(decode_features: Callable, sparse_autoencoder_loss: Callable):
    acts = t.tensor([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
    w_dec = t.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b_dec = t.tensor([0.5, -0.5])
    expected = t.tensor([[3.5, 1.5], [0.5, 2.5]])
    t.testing.assert_close(decode_features(acts, w_dec, b_dec), expected, msg="reconstruction = acts @ W_dec + b_dec")

    x = expected + t.tensor([[1.0, -1.0], [0.0, 2.0]])  # squared errors 1, 1, 0, 4: mean 1.5
    mse = 1.5
    l1 = (1.0 + 2.0 + 3.0) / 2  # L1 summed over features, averaged over examples
    t.testing.assert_close(sparse_autoencoder_loss(x, expected, acts, 0.0), t.tensor(mse), msg="with a coefficient of zero, the loss is the mean squared error")
    t.testing.assert_close(sparse_autoencoder_loss(x, expected, acts, 0.1), t.tensor(mse + 0.1 * l1), msg="loss = MSE + coefficient * L1 (summed over features, averaged over examples)")
    out = sparse_autoencoder_loss(x, expected, acts, 0.1)
    assert out.ndim == 0, "the loss must be a scalar"
    big = sparse_autoencoder_loss(x, expected, acts * 2, 0.1)
    assert big > out, "doubling the activations must raise the L1 term"
    print("All tests in `test_decode_and_loss` passed!")


def test_train_mean_mse(train_mean_mse: Callable):
    train = t.tensor([[0.0, 2.0], [2.0, 4.0]])  # mean [1, 3]
    heldout = t.tensor([[1.0, 3.0], [3.0, 3.0], [1.0, 5.0]])  # squared errors 0, 0, 4, 0, 0, 4: mean 8/6
    t.testing.assert_close(train_mean_mse(train, heldout), 8 / 6, msg="predict every held-out row with the TRAIN mean")
    held_mean = heldout.mean(0).expand_as(heldout)
    assert abs(train_mean_mse(train, heldout) - F.mse_loss(held_mean, heldout).item()) > 1e-3, "the baseline must use the train mean, not the held-out mean"
    print("All tests in `test_train_mean_mse` passed!")


def test_dictionary_recovery(dictionary_recovery: Callable):
    eye = t.eye(3)
    recovered, mean_cos, duplicates = dictionary_recovery(t.stack([eye[0], eye[0], eye[1]]), eye)
    assert recovered == 2, f"rows [e0, e0, e1] recover 2 of the 3 directions [e0, e1, e2], not {recovered}"
    t.testing.assert_close(float(mean_cos), 2 / 3, msg="mean over the TRUE directions of the best cosine to any learned row")
    t.testing.assert_close(float(duplicates), 1 / 3, msg="one of the 3 learned rows duplicates another")
    recovered, mean_cos, duplicates = dictionary_recovery(eye, eye)
    assert recovered == 3 and abs(mean_cos - 1) < 1e-6 and abs(duplicates) < 1e-6
    # A learned row pointing the wrong way is not a recovered (non-negative) feature.
    recovered, _, _ = dictionary_recovery(-eye, eye)
    assert recovered == 0, "a decoder row with the opposite sign is not the planted direction"
    # Rows need not be normalised, and the count is over TRUE directions (a missing one cannot hide behind duplicates).
    recovered, _, _ = dictionary_recovery(3.0 * t.stack([eye[0], eye[0], eye[0]]), eye)
    assert recovered == 1, "three copies of e0 recover one direction, not three"
    assert dictionary_recovery(0.5 * eye[:1], eye)[0] == 1, "a short row pointing the right way is still the planted direction: use cosines, not dot products"
    # Threshold: cosine 0.6 is below the default 0.8 but above 0.5.
    row = t.tensor([[0.6, 0.8, 0.0]])
    assert dictionary_recovery(row, eye)[0] == 1 and dictionary_recovery(row, eye, 0.9)[0] == 0
    print("All tests in `test_dictionary_recovery` passed!")


def test_feature_selection(select_feature_on_train: Callable, heldout_auc: Callable):
    generator = t.Generator().manual_seed(0)
    labels = t.rand(400, generator=generator) < 0.4
    noise = t.rand(400, 3, generator=generator)
    train_acts = noise.clone()
    train_acts[:, 1] = labels.float() * 2 + 0.1 * noise[:, 1]  # feature 1 predicts the label
    train_acts[:, 2] = (~labels).float() * 3 + 0.1 * noise[:, 2]  # feature 2 predicts its opposite
    feature, polarity = select_feature_on_train(train_acts, labels)
    assert feature in (1, 2), f"the best features are 1 and 2, not {feature}"
    # Feature 2 is the stronger predictor, but with the opposite sign: it needs polarity -1.
    stronger = train_acts.clone()
    stronger[:, 1] = labels.float() * 0.5 + noise[:, 1]
    feature, polarity = select_feature_on_train(stronger, labels)
    assert (feature, polarity) == (2, -1), f"feature 2 predicts the opposite of the label, so expect (2, -1), got ({feature}, {polarity})"
    feature, polarity = select_feature_on_train(train_acts[:, :2], labels)
    assert (feature, polarity) == (1, 1)

    # On held-out data the selection is frozen: a different feature is better there, but we must not switch to it.
    held_labels = t.rand(400, generator=generator) < 0.4
    held = t.rand(400, 3, generator=generator)
    held[:, 0] = held_labels.float() * 2 + 0.1 * held[:, 0]
    held[:, 1] = 1.0 - held_labels.float() * 0.5 + 0.2 * held[:, 1]
    auc_frozen = heldout_auc(held, held_labels, 1, 1)
    assert auc_frozen < 0.2, f"feature 1 was chosen on train; held-out it is anti-predictive (AUC well below 0.5), got {auc_frozen:.3f}"
    auc_flipped = heldout_auc(held, held_labels, 1, -1)
    t.testing.assert_close(auc_flipped, 1 - auc_frozen, msg="polarity -1 must score 1 - AUC")
    assert heldout_auc(held, held_labels, 0, 1) > 0.95
    print("All tests in `test_feature_selection` passed!")


def test_cross_seed_consistency(cross_seed_consistency: Callable):
    eye = t.eye(3)
    assert abs(cross_seed_consistency([eye, eye, eye]) - 1) < 1e-6, "identical dictionaries are perfectly consistent"
    permuted = eye[[2, 0, 1]]
    assert abs(cross_seed_consistency([eye, permuted]) - 1) < 1e-6, "the order of the rows is not meaningful"
    assert abs(cross_seed_consistency([3 * eye, eye]) - 1) < 1e-6, "rows may have any norm: use cosines"
    # A has a duplicate: A -> B matches everything perfectly, but B -> A misses e1. The score must see both directions.
    a = t.stack([eye[0], eye[0]])
    b = t.stack([eye[0], eye[1]])
    t.testing.assert_close(cross_seed_consistency([a, b]), 0.75, msg="average the best match of A's rows in B and of B's rows in A")
    # Three dictionaries: all three pairs count.
    c = t.stack([eye[1], eye[1]])
    value = cross_seed_consistency([a, b, c])
    pair_ab = 0.75
    pair_ac = 0.0  # e0, e0 against e1, e1
    pair_bc = 0.75
    t.testing.assert_close(value, (pair_ab + pair_ac + pair_bc) / 3, msg="average over all pairs of dictionaries")
    generator = t.Generator().manual_seed(0)
    random = [F.normalize(t.randn(8, 6, generator=generator), dim=-1) for _ in range(3)]
    assert 0.3 < cross_seed_consistency(random) < 0.8, "random dictionaries are consistent only by chance"
    print("All tests in `test_cross_seed_consistency` passed!")


def test_causal_intervention(causal_intervention: Callable):
    eye = t.eye(3)
    # A perfect dictionary and a perfect encoder: feature 0 has direction e0.
    x = t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    labels = t.tensor([True, False, True, False])
    acts = x.clone()  # the code of x in the identity dictionary
    out = causal_intervention(x, acts, eye, t.zeros(3), eye[0], labels, strength=0.75, seed=0)
    t.testing.assert_close(out["steer"], 0.75, msg="adding 0.75 * (the matching decoder row) must move the projection onto the true direction by 0.75")
    assert abs(out["steer_control"]) < 1e-5, "an orthogonal direction of the same strength must not move the true projection"
    t.testing.assert_close(out["ablate"], 1.5, msg="removing the feature must lower the projection by its mean coefficient (1 and 2: mean 1.5)")
    assert abs(out["ablate_control"]) < 1e-5, "removing an equal-coefficient orthogonal direction must not change the true projection"
    # A decoder whose matching row is not at index 0: the function must find the row, not assume it.
    shuffled = eye[[1, 2, 0]]
    out2 = causal_intervention(x, acts[:, [1, 2, 0]], shuffled, t.zeros(3), eye[0], labels, strength=0.75, seed=0)
    t.testing.assert_close(out2["steer"], 0.75)
    # A wrong-direction decoder row steers less: cos 0.6 gives 0.45.
    tilted = t.tensor([[0.6, 0.8, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    out3 = causal_intervention(x, acts, tilted, t.zeros(3), eye[0], labels, strength=0.75, seed=0)
    t.testing.assert_close(out3["steer"], 0.45, rtol=1e-4, atol=1e-4, msg="steering moves the projection by strength * (cosine between the row and the true direction)")
    t.testing.assert_close(out3["cosine"], 0.6, rtol=1e-4, atol=1e-4)
    t.testing.assert_close(
        out3["ablate"], 0.9, rtol=1e-4, atol=1e-4,
        msg="Project the removed row onto the target. Here the mean coefficient is 1.5 and the cosine is 0.6.",
    )
    assert out["control_norm"] > 0.999 and out["control_norm"] < 1.001, "the control direction must be a unit vector, like the decoder row"
    print("All tests in `test_causal_intervention` passed!")


def _tiny_model(seed: int = 0):
    from transformer_lens import TransformerBridge, TransformerBridgeConfig

    cfg = TransformerBridgeConfig(n_layers=1, d_model=16, d_head=8, n_heads=2, d_mlp=32, d_vocab=30, n_ctx=12, act_fn="gelu", normalization_type="LN", seed=seed, device="cpu")
    model = TransformerBridge.boot_native(cfg)
    model.requires_grad_(False)
    return model


class _Splice:
    """A stand-in SAE: apply `fn` to the activations and report the result as `reconstruction`."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x):
        from collections import namedtuple

        return namedtuple("Out", "reconstruction")(self.fn(x))


HOOK = "blocks.0.hook_resid_pre"


def test_collect_activations(collect_activations: Callable):
    model = _tiny_model()
    tokens = t.randint(1, 30, (5, 12), generator=t.Generator().manual_seed(0))
    acts = collect_activations(model, tokens, HOOK, batch_size=2)
    _, cache = model.run_with_cache(tokens, names_filter=HOOK)
    expected = cache[HOOK][:, 1:].reshape(-1, 16)
    assert acts.shape == (5 * 11, 16), f"expected one row per non-first position, (55, 16); got {tuple(acts.shape)}"
    t.testing.assert_close(acts, expected, msg="rows must be the layer's residual stream at positions 1 onwards, sequence by sequence")
    print("All tests in `test_collect_activations` passed!")


def test_ce_loss_recovered(ce_loss_recovered: Callable):
    model = _tiny_model()
    tokens = t.randint(1, 30, (6, 12), generator=t.Generator().manual_seed(1))
    clean = model(tokens, return_type="loss").item()

    identity = ce_loss_recovered(model, _Splice(lambda x: x), tokens, HOOK, scale=1.0, batch_size=3)
    assert abs(identity.recovered - 1.0) < 1e-4, f"an SAE that reconstructs perfectly recovers all the loss, not {identity.recovered:.4f}"
    t.testing.assert_close(identity.clean, clean, rtol=1e-4, atol=1e-4, msg="`clean` is the model's own loss")

    zero = ce_loss_recovered(model, _Splice(lambda x: t.zeros_like(x)), tokens, HOOK, scale=1.0, batch_size=3)
    assert abs(zero.recovered) < 1e-4, f"an SAE that outputs zeros recovers nothing, not {zero.recovered:.4f}"
    assert abs(zero.zero - zero.clean) > 1e-4, "zeroing the stream must change the loss"
    t.testing.assert_close(zero.spliced, zero.zero, rtol=1e-4, atol=1e-4)

    # Position 0 must be left alone: an SAE that wrecks every position it sees changes the loss only through positions 1 onwards.
    def hook_zero_from_one(act, hook):
        act = act.clone()
        act[:, 1:] = 0.0
        return act

    manual_zero = model.run_with_hooks(tokens, return_type="loss", fwd_hooks=[(HOOK, hook_zero_from_one)]).item()
    t.testing.assert_close(zero.zero, manual_zero, rtol=1e-4, atol=1e-4, msg="zero-ablation must leave position 0 (the BOS token) untouched")

    # A half-strength SAE recovers something in between.
    half = ce_loss_recovered(model, _Splice(lambda x: 0.5 * x), tokens, HOOK, scale=1.0, batch_size=3)
    manual_half = model.run_with_hooks(tokens, return_type="loss", fwd_hooks=[(HOOK, lambda act, hook: t.cat([act[:, :1], 0.5 * act[:, 1:]], 1))]).item()
    t.testing.assert_close(half.spliced, manual_half, rtol=1e-4, atol=1e-4)
    assert 0.0 < half.recovered < 1.0 or half.zero - half.clean < 1e-3

    # The SAE sees scaled activations and its output is scaled back.
    scaled = ce_loss_recovered(model, _Splice(lambda x: x), tokens, HOOK, scale=3.0, batch_size=3)
    assert abs(scaled.recovered - 1.0) < 1e-4, "with an identity SAE, any scale must still give a recovered fraction of 1 (divide the output by the scale)"
    seen = []
    ce_loss_recovered(model, _Splice(lambda x: seen.append(x.abs().max().item()) or x), tokens, HOOK, scale=3.0, batch_size=6)
    _, cache = model.run_with_cache(tokens, names_filter=HOOK)
    t.testing.assert_close(seen[0], 3.0 * cache[HOOK][:, 1:].abs().max().item(), rtol=1e-4, atol=1e-4, msg="the SAE must be given the activations multiplied by `scale`")
    print("All tests in `test_ce_loss_recovered` passed!")


def test_excess_kurtosis(excess_kurtosis: Callable):
    from scipy import stats

    generator = t.Generator().manual_seed(0)
    gaussian = t.randn(20000, 3, generator=generator)
    assert (excess_kurtosis(gaussian).abs() < 0.15).all(), "Gaussian data has excess kurtosis near 0"
    uniform = t.rand(20000, generator=generator).unsqueeze(1)
    t.testing.assert_close(excess_kurtosis(uniform)[0].item(), -1.2, atol=0.05, rtol=0)
    laplace = t.distributions.Laplace(0.0, 1.0).sample((20000, 1))
    assert 2.0 < excess_kurtosis(laplace)[0].item() < 4.0, "a Laplace distribution has excess kurtosis 3"
    data = t.randn(500, 4, generator=generator) ** 3
    t.testing.assert_close(excess_kurtosis(data).numpy(), stats.kurtosis(data.numpy(), axis=0), rtol=1e-3, atol=1e-3, msg="compare with scipy.stats.kurtosis (Fisher definition, biased)")
    print("All tests in `test_excess_kurtosis` passed!")
