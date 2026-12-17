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


def test_inject_b_only_feature(inject_b_only_feature: Callable | None = None):
    inject_b_only_feature = inject_b_only_feature or _solutions().inject_b_only_feature
    n, d = 20000, 8
    x = t.randn(n, 2, d, generator=t.Generator().manual_seed(0))
    original = x.clone()
    direction = 3.0 * F.normalize(t.randn(d, generator=t.Generator().manual_seed(1)), dim=0)  # not unit length
    injected, amplitude = inject_b_only_feature(x, direction, 2.0, 0.1, t.Generator().manual_seed(2))
    assert t.equal(x, original), "Don't change the input in place: the uninjected activations are needed again."
    assert injected.shape == x.shape and injected.dtype == x.dtype, "Return activations of the same shape and dtype."
    assert amplitude.shape == (n,), "Return one amplitude per token."
    t.testing.assert_close(injected[:, 0], x[:, 0], msg="Model A (index 0) must not change: the feature is B-only.")
    on = amplitude > 0
    assert abs(on.float().mean().item() - 0.1) < 0.01, f"The feature should be on at a fraction `rate` of tokens, got {on.float().mean():.3f}."
    assert amplitude[on].min() >= 0.5 and amplitude[on].max() <= 1.5, "Amplitudes where the feature is on lie in [0.5, 1.5]."
    assert abs(amplitude[on].mean().item() - 1.0) < 0.02 and abs(amplitude[on].std().item() - 12**-0.5) < 0.02, (
        "Amplitudes where the feature is on are uniform on [0.5, 1.5] (mean 1, standard deviation 0.29), not constant."
    )
    added = injected[:, 1] - x[:, 1]
    expected = amplitude[:, None] * 2.0 * F.normalize(direction, dim=0)
    t.testing.assert_close(added, expected, atol=1e-5, rtol=1e-5, msg=(
        "Add amplitude * size * (unit direction) to model B: normalise `direction`, so `size` alone sets the norm."
    ))
    zero, zero_amplitude = inject_b_only_feature(x, direction, 0.0, 0.1, t.Generator().manual_seed(2))
    t.testing.assert_close(zero, x, msg="With size 0 nothing is added.")
    t.testing.assert_close(zero_amplitude, amplitude, msg=(
        "The amplitude is the unit-free on/off pattern, the same for every size: the size-0 run needs it as a control target."
    ))
    half = inject_b_only_feature(x.to(t.bfloat16), direction, 2.0, 0.1, t.Generator().manual_seed(2))[0]
    assert half.dtype == t.bfloat16, "bfloat16 activations stay bfloat16."
    print("All tests in `test_inject_b_only_feature` passed!")


def test_latent_scaling(latent_scaling: Callable | None = None):
    latent_scaling = latent_scaling or _solutions().latent_scaling
    generator = t.Generator().manual_seed(0)
    n, d = 600, 6
    keys = ("beta_act", "beta_own", "beta_others", "beta_err")

    # 1. One perfectly shared latent that reconstructs both models by itself, and no other latent at all.
    z = t.rand(n, 1, generator=generator) * (t.rand(n, 1, generator=generator) < 0.5)
    shared = F.normalize(t.randn(1, d, generator=generator), dim=-1)
    decoders = shared[None].expand(2, -1, -1).clone()  # (2, 1, d): the same decoder in both models
    x = t.einsum("nk,mkd->nmd", z, decoders)  # (n, 2, d): each model is exactly z * shared
    scaling = latent_scaling(x, x.clone(), z, decoders)
    assert set(scaling) == set(keys), f"Return a dict with keys {keys}."
    for key, value in zip(keys, (1.0, 1.0, 0.0, 0.0)):
        t.testing.assert_close(scaling[key], t.full((2, 1), value), atol=1e-4, rtol=0, msg=(
            f"A single shared latent that reconstructs both models: {key} should be {value} in both models. "
            "beta_others must leave the latent's own contribution out, or a shared latent looks like 'decoupling'."
            if key == "beta_others" else f"A single shared latent that reconstructs both models: {key} should be {value}."
        ))

    # 2. Decoupling: latent 0 is chat-only, but in the base model latent 1 writes the same direction on the same tokens.
    z0 = t.rand(n, generator=generator) * (t.rand(n, generator=generator) < 0.5)
    basis = t.linalg.qr(t.randn(d, 2, generator=generator))[0].T  # two orthonormal directions
    chat_dir, other = 2.0 * basis[0], basis[1]  # latent 0's chat direction has norm 2
    decoders = t.zeros(2, 2, d)
    decoders[1, 0] = chat_dir  # latent 0 writes only into the chat model
    decoders[0, 1] = chat_dir  # latent 1 writes the same direction into the base model
    decoders[1, 1] = other
    z = t.stack([z0, z0], dim=1)
    x = t.einsum("nk,mkd->nmd", z, decoders)
    scaling = latent_scaling(x, x.clone(), z, decoders)
    t.testing.assert_close(scaling["beta_others"][:, 0], t.tensor([1.0, 0.0]), atol=1e-4, rtol=0, msg=(
        "In the base model latent 1 covers latent 0's chat direction on the same tokens: beta_others[base] = 1. "
        "Fit every model against the CHAT decoder direction, and use the amplitudes z (not whether a latent fires)."
    ))
    t.testing.assert_close(scaling["beta_own"][:, 0], t.tensor([0.0, 1.0]), atol=1e-4, rtol=0, msg=(
        "beta_own is <d_own, d_chat> / |d_chat|^2: 0 for a base decoder that is zero, 1 in the chat model."
    ))

    # 3. Complete shrinkage: the base activation holds the direction, but nothing reconstructs it.
    reconstruction = x.clone()
    reconstruction[:, 0] = 0.0
    scaling = latent_scaling(x, reconstruction, z, decoders)
    t.testing.assert_close(scaling["beta_err"][0, 0], t.tensor(1.0), atol=1e-4, rtol=0, msg=(
        "With the base reconstruction zeroed, the base error holds the whole direction: beta_err[base] = 1."
    ))
    for name, value in scaling.items():
        assert value.shape == (2, 2), f"{name} should have shape (2, n_latents)."
    t.testing.assert_close(scaling["beta_act"], scaling["beta_own"] + scaling["beta_others"] + scaling["beta_err"], msg=(
        "activation = own contribution + other latents + error, and least squares is linear: the betas must add up."
    ))

    # 4. Different amplitude scales: the fit divides by sum(z^2) |d|^2, not by sum(z).
    z = 3.0 * t.rand(n, 1, generator=generator)
    decoders = t.zeros(2, 1, d)
    decoders[1, 0] = 0.5 * other
    x = t.zeros(n, 2, d)
    x[:, 0] = 0.7 * z * decoders[1, 0]
    scaling = latent_scaling(x, t.zeros_like(x), z, decoders)
    t.testing.assert_close(scaling["beta_act"][0, 0], t.tensor(0.7), atol=1e-4, rtol=0, msg=(
        "beta = sum(z * <a, d>) / (sum(z^2) * |d|^2)."
    ))
    zero = latent_scaling(x, x, t.zeros(n, 1), decoders)
    assert all(t.isfinite(v).all() for v in zero.values()), "A latent that never fires must not give nan."
    print("All tests in `test_latent_scaling` passed!")
