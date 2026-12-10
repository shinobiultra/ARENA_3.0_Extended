"""Tests for [6.5] Crosscoders and Model Diffing."""

from collections.abc import Callable

import torch as t
import torch.nn.functional as F


def _solutions():
    from chapter6_sparse_feature_methods.exercises.part5_crosscoders import solutions

    return solutions


# --- Part 1 -----------------------------------------------------------------------------------------------------


def test_planted_activations(planted_activations: Callable | None = None):
    planted_activations = planted_activations or _solutions().planted_activations
    decoders = t.zeros(2, 3, 5)
    decoders[0, 0, 0] = 2.0
    decoders[1, 0, 1] = 2.0
    decoders[0, 1, 2] = 2.0  # feature 1 exists in model A only
    decoders[1, 2, 3] = 2.0  # feature 2 exists in model B only
    latents = t.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    exact = planted_activations(latents, decoders, 0.0, t.Generator().manual_seed(0))
    assert exact.shape == (3, 2, 5), "The result should have shape (n, 2, d_model): index 0 is model A, index 1 is model B."
    t.testing.assert_close(exact, t.einsum("nf,mfd->nmd", latents, decoders), msg="With no noise, decode each model's features.")
    assert exact[1, 1].abs().sum() == 0, "Feature 1 has no decoder in model B, so model B's activation must be zero there."
    assert exact[2, 0].abs().sum() == 0, "Feature 2 has no decoder in model A, so model A's activation must be zero there."

    many = t.zeros(4000, 3)
    noisy = planted_activations(many, decoders, 0.1, t.Generator().manual_seed(1))
    assert abs(noisy.std().item() - 0.1) < 0.01, "Noise should have standard deviation noise_std, added after decoding."
    correlation = t.corrcoef(t.stack([noisy[:, 0].flatten(), noisy[:, 1].flatten()]))[0, 1]
    assert abs(correlation) < 0.05, "Each model needs its own noise: the two models' noise must not be the same draw."
    shifted_latents = t.ones(4000, 3)
    shifted = planted_activations(shifted_latents, decoders, 0.1, t.Generator().manual_seed(1))
    residual = shifted - t.einsum("nf,mfd->nmd", shifted_latents, decoders)
    assert abs(residual.std().item() - 0.1) < 0.01, (
        "The noise's size must not depend on the decoders: add it to the decoded activations, not to the latents."
    )
    print("All tests in `test_planted_activations` passed!")


# --- Part 2 -----------------------------------------------------------------------------------------------------


def test_crosscoder(Crosscoder: type | None = None):
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=6, n_latents=10, seed=3)
    assert model.encoder.shape == (2, 6, 10) and model.decoder.shape == (2, 10, 6), (
        "encoder is (2, d_model, n_latents) and decoder is (2, n_latents, d_model)."
    )
    assert model.b_enc.shape == (10,) and model.b_dec.shape == (2, 6), "b_enc is (n_latents,) and b_dec is (2, d_model)."
    assert t.allclose(model.decoder.norm(dim=-1), t.full((2, 10), 0.5), atol=1e-5), "Initialise every decoder row to norm 0.5."
    t.testing.assert_close(model.encoder, 2 * model.decoder.transpose(1, 2), msg="Initialise the encoder to 2 * the decoder transposed.")
    again = Crosscoder(d_model=6, n_latents=10, seed=3)
    t.testing.assert_close(model.decoder, again.decoder, msg="The same seed must give the same initialisation.")

    x = t.randn(7, 2, 6, generator=t.Generator().manual_seed(0))
    with t.no_grad():
        model.b_enc.copy_(t.randn(10))
        model.b_dec.copy_(t.randn(2, 6))
        z, reconstruction = model(x)
        manual = F.relu(x[:, 0] @ model.encoder[0] + x[:, 1] @ model.encoder[1] + model.b_enc)
        t.testing.assert_close(z, manual, msg="z = ReLU(a_A @ W_A + a_B @ W_B + b): both models feed one set of latents.")
        assert z.shape == (7, 10) and (z >= 0).all(), "One non-negative amplitude per latent for each example, shared by both models."
        expected = t.stack([z @ model.decoder[0] + model.b_dec[0], z @ model.decoder[1] + model.b_dec[1]], dim=1)
        t.testing.assert_close(reconstruction, expected, msg="Each model decodes the shared z with its own decoder and bias.")
        changed = x.clone()
        changed[:, 1] += 1.0
        assert not t.allclose(model.encode(changed), z), "The encoder must read model B's activation as well as model A's."
        changed = x.clone()
        changed[:, 0] += 1.0
        assert not t.allclose(model.encode(changed), z), "The encoder must read model A's activation as well as model B's."
    print("All tests in `test_crosscoder` passed!")


def test_crosscoder_loss(crosscoder_loss: Callable | None = None, Crosscoder: type | None = None):
    crosscoder_loss = crosscoder_loss or _solutions().crosscoder_loss
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=2, n_latents=2, seed=0)
    with t.no_grad():
        model.decoder.copy_(t.tensor([[[3.0, 0.0], [0.0, 1.0]], [[0.0, 4.0], [1.0, 0.0]]]))
    x = t.tensor([[[1.0, 2.0], [0.0, 1.0]], [[2.0, 0.0], [1.0, 1.0]]])
    z = t.tensor([[1.0, 0.0], [2.0, 0.5]])
    reconstruction = t.tensor([[[1.0, 1.0], [0.0, 1.0]], [[2.0, 2.0], [1.0, 1.0]]])
    total, mse, l1 = crosscoder_loss(model, x, z, reconstruction, 0.5)
    # squared error summed over d_model and over both models, then averaged over the 2 examples: (1 + 0 + 4 + 0) / 2
    assert abs(mse.item() - 2.5) < 1e-6, f"mse should sum over d_model and the two models and average over the batch, got {mse.item():.4f}."
    # latent 0 has decoder norms 3 + 4, latent 1 has 1 + 1: ((1*7 + 0*2) + (2*7 + 0.5*2)) / 2 = 11
    assert abs(l1.item() - 11.0) < 1e-6, (
        f"l1 should weight each amplitude by the sum of both decoder norms and average over the batch, got {l1.item():.4f}."
    )
    assert abs(total.item() - (2.5 + 0.5 * 11.0)) < 1e-6, "total = mse + l1_coef * l1."
    print("All tests in `test_crosscoder_loss` passed!")


def test_decoder_norm_ratio(decoder_norm_ratio: Callable | None = None, Crosscoder: type | None = None):
    decoder_norm_ratio = decoder_norm_ratio or _solutions().decoder_norm_ratio
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=2, n_latents=4, seed=0)
    with t.no_grad():
        model.decoder.copy_(t.tensor([
            [[3.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0], [1.0, -1.0], [0.0, 0.0]],
        ]))
    ratio = decoder_norm_ratio(model)
    assert ratio.shape == (4,), "One ratio per latent."
    t.testing.assert_close(ratio[:3], t.tensor([0.25, 1.0, 0.5]), msg="ratio = ||d_B|| / (||d_A|| + ||d_B||) with plain (not squared) norms.")
    assert t.isfinite(ratio).all(), "A latent whose decoders are both zero must not give nan."
    assert not ratio.requires_grad, "The ratio is a read-out, so it shouldn't carry gradients."
    print("All tests in `test_decoder_norm_ratio` passed!")


def test_match_planted_features(match_planted_features: Callable | None = None):
    match_planted_features = match_planted_features or _solutions().match_planted_features
    generator = t.Generator().manual_seed(0)
    truth = t.rand(500, 2, generator=generator)
    z = t.rand(500, 4, generator=generator) * 0.1
    z[:, 1] = 3.0 * truth[:, 0] + 0.05 * t.rand(500, generator=generator)  # tracks feature 0 at a larger scale
    z[:, 2] = 0.5 * truth[:, 1] + 0.01 * t.rand(500, generator=generator)  # tracks feature 1 at a smaller scale
    z[:, 3] = 40.0 * t.rand(500, generator=generator)  # huge but unrelated: wins a dot product, not a correlation
    latents, correlation = match_planted_features(z, truth)
    assert latents.tolist() == [1, 2], f"Expected latents [1, 2], got {latents.tolist()}: use the correlation, not the raw dot product."
    assert (correlation > 0.95).all() and (correlation <= 1.0 + 1e-5).all(), "Return each match's absolute correlation, between 0 and 1."
    negative = 1.0 - truth[:, :1]
    latents, correlation = match_planted_features(t.cat([negative, z[:, 3:]], dim=1), truth[:, :1])
    assert latents.tolist() == [0] and correlation[0] > 0.99, "A perfectly anti-correlated latent is still a match: use the absolute value."
    print("All tests in `test_match_planted_features` passed!")


# --- Part 3 -----------------------------------------------------------------------------------------------------


def test_remove_latent(remove_latent: Callable | None = None, Crosscoder: type | None = None):
    remove_latent = remove_latent or _solutions().remove_latent
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=4, n_latents=5, seed=2)
    x = t.randn(9, 2, 4, generator=t.Generator().manual_seed(1))
    with t.no_grad():
        z, reconstruction = model(x)
        for latent in (0, 3):
            removed = remove_latent(reconstruction, z[:, latent], model.decoder[:, latent])
            zeroed = z.clone()
            zeroed[:, latent] = 0.0
            t.testing.assert_close(removed, model.decode(zeroed), msg="Removing the latent's own decoder vectors is zeroing its amplitude.")
        direction = t.ones(2, 4)
        other = remove_latent(reconstruction, z[:, 1], direction)
        t.testing.assert_close(other, reconstruction - z[:, 1, None, None] * direction[None], msg="Subtract amplitude * direction from both models.")
    print("All tests in `test_remove_latent` passed!")


def test_svd_reconstruction_mse(svd_reconstruction_mse: Callable | None = None):
    svd_reconstruction_mse = svd_reconstruction_mse or _solutions().svd_reconstruction_mse
    generator = t.Generator().manual_seed(0)
    basis = t.linalg.qr(t.randn(6, 2, generator=generator))[0].T  # two orthonormal directions in 6 dimensions
    coefficients = t.randn(400, 2, generator=generator)
    offset = t.tensor([5.0, -3.0, 2.0, 0.0, 1.0, 4.0])
    data = (coefficients @ basis + offset).view(400, 2, 3)
    train, test = data[:300], data[300:]
    assert svd_reconstruction_mse(train, test, rank=2) < 1e-9, (
        "Rank-2 data is reconstructed exactly by 2 directions: centre with the training mean before the SVD."
    )
    assert svd_reconstruction_mse(train, test, rank=1) > 1e-3, "One direction can't reconstruct rank-2 data."
    noise = t.randn(300, 2, 3, generator=generator)
    leaky = svd_reconstruction_mse(noise, noise, rank=2)
    honest = svd_reconstruction_mse(noise, t.randn(300, 2, 3, generator=generator), rank=2)
    assert honest > leaky, "Fit the SVD on the training data only: on fresh data random noise can't be reconstructed as well."
    print("All tests in `test_svd_reconstruction_mse` passed!")


# --- Part 4 -----------------------------------------------------------------------------------------------------


def _tiny_model(seed: int):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    t.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(config).eval()


def test_paired_activations(paired_activations: Callable | None = None):
    paired_activations = paired_activations or _solutions().paired_activations
    base, chat = _tiny_model(0), _tiny_model(1)
    tokens = t.randint(0, 40, (5, 9), generator=t.Generator().manual_seed(0))
    for layer in (2, 3):
        acts = paired_activations(base, chat, tokens, layer, batch_size=2)
        assert acts.shape == (5 * 8, 2, 16), f"Expected (n_sequences * (seq_len - 1), 2, d_model) = (40, 2, 16), got {tuple(acts.shape)}."
        with t.no_grad():
            expected_base = base(tokens, output_hidden_states=True).hidden_states[layer][:, 1:].reshape(-1, 16)
            expected_chat = chat(tokens, output_hidden_states=True).hidden_states[layer][:, 1:].reshape(-1, 16)
        t.testing.assert_close(acts[:, 0].float(), expected_base.to(acts.dtype).float(), atol=1e-6, rtol=0, msg=(
            "Index 0 must be the base model's residual stream after block `layer` (hidden_states[layer]), without position 0."
        ))
        t.testing.assert_close(acts[:, 1].float(), expected_chat.to(acts.dtype).float(), atol=1e-6, rtol=0, msg=(
            "Index 1 must be the chat model's, on the same tokens in the same order."
        ))
    print("All tests in `test_paired_activations` passed!")


def test_latent_scaling(latent_scaling: Callable | None = None):
    latent_scaling = latent_scaling or _solutions().latent_scaling
    generator = t.Generator().manual_seed(0)
    n, d = 600, 6
    z = t.rand(n, 3, generator=generator) * (t.rand(n, 3, generator=generator) < 0.5)
    direction = t.linalg.qr(t.randn(d, 3, generator=generator))[0].T * t.tensor([[1.0], [2.0], [0.5]])  # orthogonal rows
    along = z[:, :, None] * direction[None]  # (n, 3, d): what each latent writes along its chat decoder direction
    x = t.zeros(n, 2, d)
    x[:, 1] = 2.0 * along[:, 0] + 1.5 * along[:, 1]  # the chat model has latents 0 and 1 (at scales 2 and 1.5)
    x[:, 0] = 1.5 * along[:, 1] + 0.5 * along[:, 2]  # the base model has latents 1 and 2 (at scales 1.5 and 0.5)
    scaling = latent_scaling(x, t.zeros_like(x), z, direction)
    expected_rec = t.tensor([[0.0, 1.5, 0.5], [2.0, 1.5, 0.0]])
    t.testing.assert_close(scaling["beta_rec"], expected_rec, atol=1e-4, rtol=0, msg=(
        "beta_rec[m, i] is the least-squares scale of z_i * direction_i that best fits model m's activation: "
        "sum(z * <x, d>) / (sum(z^2) * |d|^2)."
    ))
    t.testing.assert_close(scaling["beta_err"], expected_rec, atol=1e-4, rtol=0, msg="With a zero reconstruction the error is the activation itself.")
    perfect = latent_scaling(x, x, z, direction)
    assert perfect["beta_err"].abs().max() < 1e-4, "When the reconstruction equals the activation the error is zero, so beta_err is zero."
    t.testing.assert_close(perfect["beta_rec"], expected_rec, atol=1e-4, rtol=0, msg="beta_rec fits the activation, not the error.")
    print("All tests in `test_latent_scaling` passed!")
