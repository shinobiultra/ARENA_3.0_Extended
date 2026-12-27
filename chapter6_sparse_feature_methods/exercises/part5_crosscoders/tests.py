"""Tests for [6.5] Crosscoders and Model Diffing."""

from collections.abc import Callable

import torch as t
import torch.nn.functional as F
from part5_crosscoders import utils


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
    for seed, shared_init in ((3, False), (3, True), (4, False)):
        started = Crosscoder(d_model=6, n_latents=10, seed=seed, shared_init=shared_init)
        expected = utils.initial_decoder(6, 10, seed, shared_init)
        t.testing.assert_close(started.decoder, expected, msg=(
            f"With seed={seed} and shared_init={shared_init}, start the decoder at utils.initial_decoder(d_model, n_latents, seed, shared_init)."
        ), check_device=False)
        t.testing.assert_close(started.encoder, 2 * expected.transpose(1, 2), check_device=False, msg=(
            "Initialise the encoder to 2 * the decoder transposed."
        ))
    assert not model.b_enc.any() and not model.b_dec.any(), "Both biases start at zero."
    assert set(dict(model.named_parameters())) == {"encoder", "decoder", "b_enc", "b_dec"}, (
        "Make encoder, decoder, b_enc and b_dec four separate nn.Parameters: the encoder only starts out tied to the decoder."
    )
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
    model = Crosscoder(d_model=6, n_latents=10, seed=3)
    z, reconstruction = model(x)
    reconstruction.pow(2).sum().backward()
    for name in ("encoder", "decoder"):
        grad = getattr(model, name).grad
        assert grad is not None and (grad.flatten(1).abs().sum(1) > 0).all(), (
            f"The reconstruction must send gradients to `{name}` of both models: don't detach anything in encode or decode."
        )
    print("All tests in `test_crosscoder` passed!")


def test_crosscoder_loss(crosscoder_loss: Callable | None = None, Crosscoder: type | None = None):
    crosscoder_loss = crosscoder_loss or _solutions().crosscoder_loss
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=2, n_latents=2, seed=0)
    with t.no_grad():
        model.decoder.copy_(t.tensor([[[3.0, 0.0], [0.0, 1.0]], [[0.0, 4.0], [1.0, 0.0]]]))
    x = t.tensor([[[1.0, 2.0], [0.0, 1.0]], [[2.0, 0.0], [1.0, 1.0]]])
    z = t.tensor([[1.0, 0.0], [2.0, 0.5]], requires_grad=True)
    reconstruction = t.tensor([[[1.0, 1.0], [0.0, 1.0]], [[2.0, 2.0], [1.0, 4.0]]], requires_grad=True)
    # squared error summed over d_model and over both models, then averaged over the 2 examples:
    # example 0 has 1 (model A) + 0 (model B), example 1 has 4 (model A) + 9 (model B), so (1 + 13) / 2 = 7
    # latent 0 has decoder norms 3 + 4, latent 1 has 1 + 1: ((1*7 + 0*2) + (2*7 + 0.5*2)) / 2 = 11
    for l1_coef in (0.5, 2.0):
        total, mse, l1 = crosscoder_loss(model, x, z, reconstruction, l1_coef)
        assert abs(mse.item() - 7.0) < 1e-6, (
            f"mse should sum over d_model and the two models and average over the batch: expected 7, got {mse.item():.4f}."
        )
        assert abs(l1.item() - 11.0) < 1e-6, (
            f"l1 should weight each amplitude by the sum of both decoder norms and average over the batch, got {l1.item():.4f}."
        )
        assert abs(total.item() - (7.0 + l1_coef * 11.0)) < 1e-5, "total = mse + l1_coef * l1, with the l1_coef you were given."

    # three examples and two latents: averaging over the wrong one of the two shows. ((7) + (15) + (7)) / 3 = 29 / 3
    repeat = t.tensor([0, 1, 0])
    _, _, l1 = crosscoder_loss(model, x[repeat], z[repeat], reconstruction[repeat], 1.0)
    assert abs(l1.item() - 29 / 3) < 1e-5, (
        f"Average the penalty over the examples in the batch, not over the latents: expected {29 / 3:.3f}, got {l1.item():.3f}."
    )

    with t.no_grad():
        model.decoder.copy_(t.tensor([[[3.0, 4.0], [0.0, 1.0]], [[0.0, 5.0], [6.0, 8.0]]]))
    total, _, l1 = crosscoder_loss(model, x, z, reconstruction, 2.0)
    # Euclidean norms: latent 0 has 5 + 5, latent 1 has 1 + 10: ((1*10) + (2*10 + 0.5*11)) / 2 = 17.75
    assert abs(l1.item() - 17.75) < 1e-5, f"Use the Euclidean norm of each decoder row (3, 4 has norm 5), got l1 = {l1.item():.4f}."
    total.backward()
    message = "The penalty must be differentiable in {}: don't detach it, or training can't use it to turn latents off."
    unit = model.decoder.detach() / model.decoder.detach().norm(dim=-1, keepdim=True)
    expected = 2.0 * z.detach().mean(0)[None, :, None] * unit  # d total / d decoder, with the reconstruction held fixed
    assert model.decoder.grad is not None, message.format("the decoder norms")
    t.testing.assert_close(model.decoder.grad, expected, msg=message.format("the decoder norms"))
    assert z.grad is not None, message.format("the amplitudes z")
    t.testing.assert_close(z.grad, 2.0 * t.tensor([[10.0, 11.0]]).expand(2, 2) / 2, msg=message.format("the amplitudes z"))
    assert reconstruction.grad is not None, "The mse must be differentiable in the reconstruction."
    print("All tests in `test_crosscoder_loss` passed!")


def test_decoder_norm_ratio(decoder_norm_ratio: Callable | None = None, Crosscoder: type | None = None):
    decoder_norm_ratio = decoder_norm_ratio or _solutions().decoder_norm_ratio
    Crosscoder = Crosscoder or _solutions().Crosscoder
    model = Crosscoder(d_model=2, n_latents=4, seed=0)
    with t.no_grad():
        model.decoder.copy_(t.tensor([
            [[3.0, 0.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 2.0], [0.0, -5.0], [0.0, 0.0]],
        ]))
    ratio = decoder_norm_ratio(model)
    assert ratio.shape == (4,), "One ratio per latent."
    t.testing.assert_close(ratio[:3], t.tensor([0.25, 1.0, 0.5]), msg="ratio = ||d_B|| / (||d_A|| + ||d_B||) with plain (not squared) Euclidean norms.")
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
    dead = t.cat([t.zeros(500, 1), z], dim=1)  # latent 0 never fires: its correlation is 0/0
    latents, correlation = match_planted_features(dead, truth)
    assert t.isfinite(correlation).all() and latents.tolist() == [2, 3], (
        "A latent that never fires has standard deviation 0. Guard the division, so that its correlation is 0 and not nan."
    )
    weak = truth + t.randn(500, 2, generator=generator)
    _, correlation = match_planted_features(weak, truth)
    expected = t.stack([t.corrcoef(t.stack([weak[:, j], truth[:, j]]))[0, 1] for j in range(2)])
    t.testing.assert_close(correlation, expected, msg=(
        "Return |Pearson correlation|: covariance over the product of standard deviations, not its square and not a rank correlation."
    ))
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


def test_removal_effects(removal_effects: Callable | None = None):
    removal_effects = removal_effects or _solutions().removal_effects
    generator = t.Generator().manual_seed(0)
    n, d, n_draws = 400, 6, 400
    readout = t.randn(d, generator=generator)
    contrast = t.stack([-readout, readout])  # the direction the behaviour difference reads, over both models
    z = t.rand(n, generator=generator)
    chosen = t.rand(n, generator=generator) < 0.4
    reconstruction = t.randn(n, 2, d, generator=generator) + 2.0 * chosen[:, None, None] * contrast
    own = 0.3 * contrast + 0.1 * t.randn(2, d, generator=generator)

    def mean_delta(x):
        return ((x[:, 1] - x[:, 0]) @ readout)[chosen].mean()

    effects = removal_effects(reconstruction, z, own, readout, chosen, n_draws, t.Generator().manual_seed(1))
    keys = {"reconstruction", "remove the latent", "remove a random direction", "remove an orthogonal direction"}
    assert set(effects) == keys, f"Return a dict with keys {sorted(keys)}."
    t.testing.assert_close(t.as_tensor(effects["reconstruction"]), mean_delta(reconstruction), msg=(
        "'reconstruction' is the mean behaviour difference (w.a_B - w.a_A) over the examples in `chosen` only."
    ))
    t.testing.assert_close(
        t.as_tensor(effects["remove the latent"]), mean_delta(reconstruction - z[:, None, None] * own),
        msg="'remove the latent' subtracts z_latent * own from both models before applying the same readout.",
    )
    # A random direction of norm |own| in 2 * d dimensions: the effect has mean 0 and a known standard deviation.
    scale = z[chosen].mean() * own.norm() * contrast.norm() / (2 * d) ** 0.5
    for name in ("remove a random direction", "remove an orthogonal direction"):
        assert t.as_tensor(effects[name]).shape == (n_draws,), f"'{name}' should hold one mean difference per draw: shape ({n_draws},)."
    shift = effects["remove a random direction"] - mean_delta(reconstruction)
    assert abs(shift.std() / scale - 1) < 0.15 and abs(shift.mean()) < 0.2 * scale, (
        "Each control direction must have the SAME norm as `own` (over both models together), and be drawn anew for every draw."
    )
    effects = removal_effects(reconstruction, z, 0.7 * contrast, readout, chosen, 20, t.Generator().manual_seed(1))
    t.testing.assert_close(effects["remove an orthogonal direction"], mean_delta(reconstruction).expand(20), atol=1e-4, rtol=0, msg=(
        "When `own` points exactly along what the readout reads, an orthogonal direction must change nothing: remove the component "
        "along `own`, over both models together."
    ))
    # With d_model = 1 there are only two directions orthogonal to `own`, so the effect is known up to its sign.
    own, narrow = t.tensor([[0.6], [0.8]]) * 0.5, reconstruction[:, :, :1]
    effects = removal_effects(narrow, z, own, t.ones(1), chosen, 20, t.Generator().manual_seed(1))
    shift = effects["remove an orthogonal direction"] - (narrow[:, 1] - narrow[:, 0])[chosen].mean()
    t.testing.assert_close(shift.abs(), (z[chosen].mean() * 0.5 * 1.4).expand(20), atol=1e-4, rtol=1e-4, msg=(
        "The orthogonal direction must be orthogonal to `own` as ONE vector over both models, and be rescaled to the norm of "
        "`own` AFTER the component along it is removed."
    ))
    assert (shift > 0).any() and (shift < 0).any(), "Draw a NEW orthogonal direction for every draw, not one that you reuse."
    print("All tests in `test_removal_effects` passed!")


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
    outside = F.normalize(t.randn(6, generator=generator), dim=0)
    outside = outside - basis.T @ (basis @ outside)  # a shift the training directions can't express
    shifted = test + 3.0 * outside.view(1, 2, 3)
    expected = (3.0 * outside).pow(2).mean().item()
    got = svd_reconstruction_mse(train, shifted, rank=2)
    assert abs(got - expected) < 1e-4 * expected, (
        f"Centre the held-out data with the TRAINING mean, and average the squared error over examples, models and d_model: "
        f"for held-out data shifted out of the training directions the MSE should be {expected:.4f}, got {got:.4f}."
    )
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
        assert acts.dtype == t.bfloat16, f"Store the activations in bfloat16 to save memory, got {acts.dtype}."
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
    for size, rate in ((0.5, 0.4), (3.0, 0.02)):
        injected, amplitude = inject_b_only_feature(x, direction, size, rate, t.Generator().manual_seed(3))
        on = amplitude > 0
        assert abs(on.float().mean().item() - rate) < 0.15 * rate, (
            f"With rate {rate} the feature should be on at {rate:.0%} of tokens, got {on.float().mean():.1%}: use the `rate` argument."
        )
        norms = (injected[:, 1] - x[:, 1]).norm(dim=-1)
        t.testing.assert_close(norms, amplitude * size, atol=1e-4, rtol=1e-4, msg="The norm added is amplitude * size: use `size`.")
    half, amplitude = inject_b_only_feature(x.to(t.bfloat16), direction, 2.0, 0.1, t.Generator().manual_seed(2))
    assert half.dtype == t.bfloat16, "bfloat16 activations stay bfloat16."
    added = half[:, 1].float() - x[:, 1].to(t.bfloat16).float()
    t.testing.assert_close(added, amplitude[:, None] * 2.0 * F.normalize(direction, dim=0), atol=0.05, rtol=0, msg=(
        "On bfloat16 activations the feature isn't there. `.float()` returns a new tensor, so adding to it in place doesn't "
        "change the activations: assign the sum back."
    ))
    print("All tests in `test_inject_b_only_feature` passed!")


def test_choose_and_score(choose_and_score: Callable | None = None):
    choose_and_score = choose_and_score or _solutions().choose_and_score
    generator = t.Generator().manual_seed(0)
    amp_train, amp_heldout = t.rand(400, generator=generator), t.rand(300, generator=generator)
    scores_train, scores_heldout = t.randn(400, 4, generator=generator), t.randn(300, 4, generator=generator)
    scores_train[:, 2] = -3.0 * amp_train + 0.1 * t.randn(400, generator=generator)  # tracks it with a negative sign
    scores_heldout[:, 2] = -3.0 * amp_heldout + 1.0 * t.randn(300, generator=generator)
    scores_heldout[:, 0] = amp_heldout  # perfect on held-out tokens only: a choice made there would take it
    index, correlation = choose_and_score(scores_train, amp_train, scores_heldout, amp_heldout)
    assert int(index) == 2, "Choose the column with the largest |correlation| on the TRAINING tokens."
    expected = t.corrcoef(t.stack([scores_heldout[:, 2], amp_heldout]))[0, 1].abs().item()
    assert abs(float(correlation) - expected) < 1e-4, (
        f"Return the chosen column's |correlation| on the HELD-OUT tokens: expected {expected:.3f}, got {float(correlation):.3f}."
    )
    print("All tests in `test_choose_and_score` passed!")


def test_difference_directions(difference_directions: Callable | None = None):
    difference_directions = difference_directions or _solutions().difference_directions
    generator = t.Generator().manual_seed(0)
    n, d = 3000, 5
    axes = t.linalg.qr(t.randn(d, d, generator=generator))[0].T
    spread = t.tensor([5.0, 3.0, 2.0, 1.0, 0.5])
    difference = (t.randn(n, d, generator=generator) * spread) @ axes + 40.0 * axes[4]  # a big constant offset
    x = 10.0 * t.randn(n, 2, d, generator=generator)  # both models vary far more than they differ
    x[:, 1] = x[:, 0] + difference
    directions = difference_directions(x)
    assert directions.shape == (d, d), "Return all d_model directions as rows: shape (d_model, d_model)."
    t.testing.assert_close(directions @ directions.T, t.eye(d), atol=1e-4, rtol=0, msg="The directions should be orthonormal rows.")
    centred = (difference - difference.mean(0)).double()
    expected = t.linalg.svd(centred, full_matrices=False)[2].float()
    assert ((directions * expected).sum(-1).abs() > 0.99).all(), (
        "Rows are the principal directions of the CENTRED difference a_B - a_A, largest variance first."
    )
    assert difference_directions(x.to(t.bfloat16)).dtype == t.float32, "Compute in float32: the real activations are bfloat16."
    print("All tests in `test_difference_directions` passed!")


def test_whitened_direction(whitened_direction: Callable | None = None):
    whitened_direction = whitened_direction or _solutions().whitened_direction
    generator = t.Generator().manual_seed(0)
    n, d = 6000, 5
    for trial in range(3):
        axes = t.linalg.qr(t.randn(d, d, generator=generator))[0].T
        mix = t.randn(d, d, generator=generator)
        base = (t.randn(n, d, generator=generator) * t.tensor([8.0, 4.0, 2.0, 1.0, 0.5])) @ axes @ (t.eye(d) + 0.3 * mix) + 5.0
        difference = (t.randn(n, d, generator=generator) * t.tensor([2.0, 0.5, 0.4, 0.3, 0.3])) @ axes + 3.0 * axes[trial]
        difference = difference - 0.95 * (base @ axes[1])[:, None] * axes[1]  # the chat model all but loses one direction
        x = t.stack([base, base + difference], dim=1)
        w = whitened_direction(x)
        assert w.shape == (d,), "Return one direction: shape (d_model,)."
        assert w.dtype == t.float32, "Compute in float32."
        covariance = lambda a: ((a - a.mean(0)).T @ (a - a.mean(0)) / len(a)).double()  # noqa: E731
        c_base, c_difference = covariance(base.double()), covariance(difference.double())
        # an independent route to the best possible ratio: the eigenvalues of C_A^-1 C_difference
        best = t.linalg.eigvals(t.linalg.solve(c_base, c_difference)).real.max()
        w = w.double()
        achieved = (w @ c_difference @ w) / (w @ c_base @ w)
        assert achieved > 0.999 * best, (
            f"The variance of the CENTRED difference along w, over the variance of the base model along w, should be as large as possible: "
            f"{best:.4f} is reachable, yours is {achieved:.4f}. Is w back in the original coordinates?"
        )
    coarse = whitened_direction(x.to(t.bfloat16))
    assert coarse.dtype == t.float32 and F.cosine_similarity(coarse.double(), w, dim=0).abs() > 0.98, "The real activations are bfloat16: cast first."
    x[:, 0, 0] = 1.0  # the base model is constant along one axis, where the chat model isn't
    assert t.isfinite(whitened_direction(x)).all(), "Clamp the base covariance's eigenvalues at 1e-6 before you divide by their square roots."
    # The base model never uses axis 0, so its variance there counts as 1e-6. That makes the chat model's tiny change along axis 0 score
    # three times higher, then three times lower, than its change along axis 1.
    for advantage in (3.0, 1 / 3):
        base = 0.1 * t.randn(n, d, generator=generator)
        base[:, 0] = 1.0
        difference = t.randn(n, d, generator=generator) * t.tensor([(advantage * 1e-6) ** 0.5, 0.1, 0.01, 0.01, 0.01])
        x = t.stack([base, base + difference], dim=1)
        w = whitened_direction(x).double()
        c_difference = t.cov((x[:, 1] - x[:, 0]).double().T)
        values, vectors = t.linalg.eigh(t.cov(base.double().T))
        c_base = vectors @ t.diag(values.clamp_min(1e-6)) @ vectors.T
        best = t.linalg.eigvals(t.linalg.solve(c_base, c_difference)).real.max()
        achieved = (w @ c_difference @ w) / (w @ c_base @ w)
        assert achieved > 0.95 * best, (
            "The base model never uses one direction here. Raise its eigenvalue to 1e-6: don't drop the direction, and don't use another floor. "
            f"With that floor a score of {best:.2f} is reachable, yours is {achieved:.2f}."
        )
    print("All tests in `test_whitened_direction` passed!")


def test_calibration_point(calibration_point: Callable | None = None):
    calibration_point = calibration_point or _solutions().calibration_point
    Crosscoder = _solutions().Crosscoder
    n_match, min_fires = _solutions().N_MATCH, _solutions().MIN_FIRES
    d, size, rate = 8, 3.0, 0.3
    axes = t.linalg.qr(t.randn(d, d, generator=t.Generator().manual_seed(5)))[0].T
    plant, other = axes[0], axes[1]
    generator = t.Generator().manual_seed(0)
    seen = {}

    def reader(rows: dict[int, t.Tensor], ratios: dict[int, float], bias: dict[int, float] | None = None):
        """Stands in for training: latent i reads direction rows[i] in model B and has the decoder-norm ratio ratios[i]."""

        def train(x_train, x_heldout):
            seen["train"], seen["heldout"] = x_train, x_heldout
            model = Crosscoder(d_model=d, n_latents=6, seed=0)
            with t.no_grad():
                model.encoder.zero_()
                model.b_enc.zero_()
                for latent in range(6):
                    ratio = ratios.get(latent, 0.5)
                    model.decoder[0, latent], model.decoder[1, latent] = (1 - ratio) * axes[latent], ratio * axes[latent]
                    if latent in rows:
                        model.encoder[1, :, latent] = rows[latent]
                    if bias and latent in bias:
                        model.b_enc[latent] = bias[latent]
            return model, {}

        return train

    def correlate(score, amplitude):
        return t.corrcoef(t.stack([score, amplitude]))[0, 1].abs().item()

    x_train, x_heldout = (0.3 * t.randn(n, 2, d, generator=generator) for n in (4000, 3000))
    # latent 2 tracks the plant. Latent 3 has ratio 1 and never fires. Latent 4 belongs to model A alone (ratio 0).
    cases = {
        "the plant's latent has the highest ratio": ({0: 0.5, 2: 0.9, 3: 1.0, 4: 0.0}, 2),
        "another latent has the highest ratio": ({0: 0.98, 2: 0.9, 3: 1.0, 4: 0.0}, 0),
    }
    for name, (ratios, blind) in cases.items():
        before = x_train.clone()
        point = calibration_point(x_train, x_heldout, 5.0 * plant, size, rate, reader({0: other, 2: plant, 4: axes[4]}, ratios))
        assert t.equal(x_train, before), "Don't change the activations you were given."
        keys = {"highest-ratio latent", "best latent", "blind index", "latent", "ratio", "model"}
        assert set(point) == keys, f"Return a dict with keys {sorted(keys)}."
        amplitudes = {}
        for split, clean, mask_seed in (("train", x_train, 1), ("heldout", x_heldout, 2)):
            amplitudes[split] = utils.on_off_amplitude(len(clean), rate, t.Generator().manual_seed(mask_seed))
            expected = clean.clone()
            expected[:, 1] += size * amplitudes[split][:, None] * plant
            t.testing.assert_close(seen[split], expected, atol=1e-4, rtol=1e-4, msg=(
                f"Plant the feature in model B of the {split} activations before training, with a generator seeded with {mask_seed}."
            ))
        assert int(point["latent"]) == 2, "Choose the latent that tracks the planted amplitude best on training tokens."
        expected = correlate(F.relu(seen["heldout"][:, 1] @ plant), amplitudes["heldout"])
        assert abs(point["best latent"] - expected) < 1e-3, "'best latent' is the chosen latent's |correlation| on held-out tokens."
        assert abs(point["ratio"] - 0.9) < 1e-4, "'ratio' is the decoder-norm ratio of the best latent."
        assert int(point["blind index"]) == blind, (
            f"{name}: 'blind index' is the latent with the HIGHEST decoder-norm ratio (near 1, not just far from 0.5) among those that fire "
            f"on at least MIN_FIRES of the training tokens used for choosing. Expected latent {blind}, got {point['blind index']}."
        )
        expected = correlate(F.relu(seen["heldout"][:, 1] @ axes[{0: 1, 2: 0}[blind]]), amplitudes["heldout"])
        assert abs(point["highest-ratio latent"] - expected) < 1e-3, (
            f"'highest-ratio latent' is the held-out |correlation| of latent 'blind index': expected {expected:.3f}, "
            f"got {point['highest-ratio latent']:.3f}."
        )

    # How many firings are enough? Latents 3 and 5 have ratios 0.99 and 0.95 and fire on exactly MIN_FIRES - 1 and MIN_FIRES tokens.
    x_few = x_train.clone()
    x_few[:, 1, :] -= (x_few[:, 1] @ axes[[3, 5]].T) @ axes[[3, 5]]
    x_few[: min_fires - 1, 1] += 10.0 * axes[3]
    x_few[: min_fires, 1] += 10.0 * axes[5]
    few = reader({2: plant, 3: axes[3], 5: axes[5]}, {2: 0.9, 3: 0.99, 5: 0.95}, {3: -5.0, 5: -5.0})
    point = calibration_point(x_few, x_heldout, plant, size, rate, few)
    assert int(point["blind index"]) == 5, (
        f"Latent 3 fires on {min_fires - 1} tokens and latent 5 on {min_fires}: the first is too rare to score, the second just isn't. "
        f"Got latent {point['blind index']}."
    )

    # Decoy 1: a latent that follows the plant perfectly on held-out tokens and is silent in training. This one also checks `seed`.
    decoy, seed = axes[4], 3
    amp_heldout = utils.on_off_amplitude(3000, rate, t.Generator().manual_seed(2 * seed + 2))
    x_decoy = 0.3 * t.randn(3000, 2, d, generator=generator)
    x_decoy[:, 1] += t.randn(3000, 1, generator=generator) * plant + 20.0 * amp_heldout[:, None] * decoy
    point = calibration_point(x_train, x_decoy, plant, size, rate, reader({2: plant, 1: decoy}, {}), seed=seed)
    for split, clean, mask_seed in (("train", x_train, 2 * seed + 1), ("heldout", x_decoy, 2 * seed + 2)):
        planted = clean.clone()
        planted[:, 1] += size * utils.on_off_amplitude(len(clean), rate, t.Generator().manual_seed(mask_seed))[:, None] * plant
        t.testing.assert_close(seen[split], planted, atol=1e-4, rtol=1e-4, msg=(
            f"With seed={seed}, plant the feature in the {split} activations with a generator seeded with {mask_seed}."
        ))
    expected = correlate(F.relu((x_decoy[:, 1] + size * amp_heldout[:, None] * plant) @ plant), amp_heldout)
    assert int(point["latent"]) == 2 and abs(point["best latent"] - expected) < 1e-3, (
        "Choose the best latent on TRAINING tokens and score it on held-out ones. With `seed`, seed the two plants with "
        "2 * seed + 1 and 2 * seed + 2."
    )

    # Decoy 2: a latent that follows the plant perfectly, but only on training tokens after the first N_MATCH.
    n = 3 * n_match
    amp_train = utils.on_off_amplitude(n, rate, t.Generator().manual_seed(1))
    x_long = 0.3 * t.randn(n, 2, d, generator=generator)
    x_long[:, 1] += t.randn(n, 1, generator=generator) * plant
    x_long[n_match:, 1] += 20.0 * amp_train[n_match:, None] * decoy
    point = calibration_point(x_long, x_heldout, plant, size, rate, reader({2: plant, 1: decoy}, {1: 0.99, 2: 0.9}, {1: -4.0}))
    assert int(point["latent"]) == 2 and int(point["blind index"]) == 2, (
        "Use only the first N_MATCH training tokens for choosing. With all of them, the real run needs 9 GB for the amplitudes alone."
    )

    # Nothing fires in training: abstain.
    point = calibration_point(x_train, x_decoy, plant, size, rate, reader({0: decoy}, {}, dict.fromkeys(range(6), -5.0)), seed=seed)
    silent = [point["best latent"], point["highest-ratio latent"], point["ratio"]]
    assert all(value != value for value in silent) and point["latent"] == point["blind index"] == -1, (
        "When no latent fires on MIN_FIRES of the training tokens there is nothing to choose: return index -1 and nan, not latent 0."
    )

    # The real activations are bfloat16.
    point = calibration_point(x_train.to(t.bfloat16), x_heldout.to(t.bfloat16), plant, size, rate, reader({2: plant}, {2: 0.9}))
    assert int(point["latent"]) == 2 and point["best latent"] > 0.8, "It should work on bfloat16 activations too: `encode_tokens` casts them."
    print("All tests in `test_calibration_point` passed!")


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
    # 5. The two decoders of a latent can have equal norms and point different ways: own is an inner product.
    z = t.rand(n, 1, generator=generator)
    for cosine in (0.0, 0.6, -1.0):
        decoders = t.stack([cosine * basis[0] + (1 - cosine**2) ** 0.5 * basis[1], basis[0]])[:, None]  # (2, 1, d), norm 1
        loud = decoders * t.tensor([3.0, 2.0])[:, None, None]  # base norm 3, chat norm 2
        own = latent_scaling(t.zeros(n, 2, d), t.zeros(n, 2, d), z, loud)["beta_own"][0, 0]
        t.testing.assert_close(own, t.tensor(1.5 * cosine), atol=1e-4, rtol=0, msg=(
            "beta_own is <d_base, d_chat> / |d_chat|^2: it depends on both norms as well as on the cosine."
        ))
        x = t.einsum("nk,mkd->nmd", z, decoders)
        scaling = latent_scaling(x, x.clone(), z, decoders)
        t.testing.assert_close(scaling["beta_own"][0, 0], t.tensor(cosine), atol=1e-4, rtol=0, msg=(
            f"Base and chat decoders of equal norm and cosine {cosine}: the own contribution is <d_base, d_chat> / |d_chat|^2 = "
            f"{cosine}, not a product of norms."
        ))
    # 6. A constant offset along the direction counts: the fit goes through the origin, it has no intercept.
    x = basis[0].expand(n, 2, -1).clone()
    scaling = latent_scaling(x, t.zeros_like(x), z, t.stack([basis[0], basis[0]])[:, None])
    t.testing.assert_close(scaling["beta_act"][0, 0], z.sum() / z.pow(2).sum(), atol=1e-4, rtol=0, msg=(
        "Fit beta * z * d with one scale and no intercept: don't centre z or the activations."
    ))
    zero = latent_scaling(x, x, t.zeros(n, 1), decoders)
    assert all(t.isfinite(v).all() for v in zero.values()), "A latent that never fires must not give nan."
    # 6. Latents with very different amplitudes and norms: every latent has its own denominator.
    z = t.rand(n, 3, generator=generator) * t.tensor([0.1, 1.0, 10.0])
    decoders = t.randn(2, 3, d, generator=generator) * t.tensor([1.0, 3.0, 0.3])[None, :, None]
    x = t.randn(n, 2, d, generator=generator)
    scaling = latent_scaling(x, t.zeros_like(x), z, decoders)
    expected = t.stack([
        t.stack([(z[:, k] * (x[:, m] @ decoders[1, k])).sum() / (z[:, k].pow(2).sum() * decoders[1, k].pow(2).sum()) for k in range(3)])
        for m in range(2)
    ])
    t.testing.assert_close(scaling["beta_act"], expected, atol=1e-4, rtol=1e-3, msg=(
        "Each latent has its own denominator sum(z_i^2) * |d_i|^2: don't average or sum it over latents."
    ))
    print("All tests in `test_latent_scaling` passed!")
