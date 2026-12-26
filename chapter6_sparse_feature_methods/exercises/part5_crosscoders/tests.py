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


def test_calibration_point(calibration_point: Callable | None = None):
    calibration_point = calibration_point or _solutions().calibration_point
    Crosscoder = _solutions().Crosscoder
    d, size, rate = 6, 3.0, 0.3
    axes = t.linalg.qr(t.randn(d, d, generator=t.Generator().manual_seed(5)))[0].T
    plant, other = axes[0], axes[1]
    generator = t.Generator().manual_seed(0)
    seen = {}

    def train(x_train, x_heldout):
        """Stands in for training: a crosscoder whose latent 2 reads the planted direction in model B, and latent 0 `other`."""
        seen["train"], seen["heldout"] = x_train, x_heldout
        model = Crosscoder(d_model=d, n_latents=4, seed=0)
        with t.no_grad():
            model.encoder.zero_()
            model.encoder[1, :, 2], model.encoder[1, :, 0] = plant, other
            model.decoder[0], model.decoder[1] = 0.1 * axes[:4], 0.9 * axes[:4]
            model.decoder[0, 0] = 0.9 * axes[0]
            model.decoder[0, 1] = 0.5 * axes[1]
            model.decoder[0, 3] = 0.0  # ratio 1, but it never fires: not a latent to hand anyone
            if swap:  # latent 0, which reads `other`, now has the highest ratio of the latents that fire
                model.decoder[0, 0], model.decoder[0, 2] = 0.02 * axes[0], 0.1 * axes[2]
            else:
                model.decoder[0, 0], model.decoder[0, 2] = 0.9 * axes[0], 0.1 * axes[2]
        return model, {}

    def pair(n, noise, gap):
        x = noise * t.randn(n, 1, d, generator=generator).expand(-1, 2, -1).clone()
        x[:, 1] += gap * t.randn(n, 1, generator=generator) * other
        return x

    for name, gap_train, top_is_plant, swap in (("two identical models", 0.0, True, False), ("two different models", 20.0, False, True)):
        x_train, x_heldout = pair(4000, 0.05, gap_train), pair(3000, 1.0, 20.0)
        before = x_train.clone()
        point = calibration_point(x_train, x_heldout, 5.0 * plant, size, rate, train)
        assert t.equal(x_train, before), "Don't change the activations you were given."
        keys = {
            "highest-ratio latent", "best latent", "top direction", "best direction",
            "blind index", "latent", "direction index", "ratio", "model",
        }
        assert set(point) == keys, f"Return a dict with keys {sorted(keys)}."
        amplitudes = {}
        for split, clean, seed in (("train", x_train, 1), ("heldout", x_heldout, 2)):
            amplitudes[split] = utils.on_off_amplitude(len(clean), rate, t.Generator().manual_seed(seed))
            expected = clean.clone()
            expected[:, 1] += size * amplitudes[split][:, None] * plant
            t.testing.assert_close(seen[split], expected, atol=1e-4, rtol=1e-4, msg=(
                f"Plant the feature in model B of the {split} activations before training, with a generator seeded with {seed}."
            ))
        z = F.relu(seen["heldout"][:, 1] @ plant)
        expected = t.corrcoef(t.stack([z, amplitudes["heldout"]]))[0, 1].item()
        assert int(point["latent"]) == 2, "Choose the latent that tracks the planted amplitude best on training tokens."
        assert abs(point["best latent"] - expected) < 1e-3, "'best latent' is the chosen latent's |correlation| on held-out tokens."
        assert abs(point["ratio"] - 0.9) < 1e-4, "'ratio' is the decoder-norm ratio of the chosen latent."
        assert int(point["blind index"]) == (0 if swap else 2), (
            "'blind index' is the latent with the highest decoder-norm ratio among those that fire on at least MIN_FIRES tokens."
        )
        z_other = F.relu(seen["heldout"][:, 1] @ other)
        blind = expected if not swap else t.corrcoef(t.stack([z_other, amplitudes["heldout"]]))[0, 1].abs().item()
        assert abs(point["highest-ratio latent"] - blind) < 1e-3, (
            "'highest-ratio latent' is chosen by its decoder-norm ratio alone, among latents that fire on at least MIN_FIRES of the "
            f"training tokens used for choosing. Expected a held-out |correlation| of {blind:.3f}, got {point['highest-ratio latent']:.3f}."
        )
        top, best = point["top direction"], point["best direction"]
        assert (top > 0.95) == top_is_plant, (
            f"{name}: 'top direction' scores the FIRST difference direction, fitted on the planted training "
            f"activations and applied to a_B - a_A on held-out tokens. Got {top:.3f}."
        )
        assert best > 0.95, (
            f"{name}: 'best direction' may pick any of the directions, by the same training rule as the latent. Got {best:.3f}."
        )

    # Decoys: a latent and a direction that follow the plant perfectly on held-out tokens, and are silent or unrelated in training.
    decoy, seed = axes[4], 3
    amp_heldout = utils.on_off_amplitude(3000, rate, t.Generator().manual_seed(2 * seed + 2))

    def train_decoy(x_train, x_heldout):
        model = Crosscoder(d_model=d, n_latents=4, seed=0)
        with t.no_grad():
            model.encoder.zero_()
            model.encoder[1, :, 2], model.encoder[1, :, 1] = plant, decoy
        return model, {}

    x_train = 0.3 * t.randn(4000, 2, d, generator=generator)
    x_heldout = 0.3 * t.randn(3000, 2, d, generator=generator)
    x_heldout[:, 1] += t.randn(3000, 1, generator=generator) * plant + 20.0 * amp_heldout[:, None] * decoy
    point = calibration_point(x_train, x_heldout, plant, size, rate, train_decoy, seed=seed)
    planted = x_heldout.clone()
    planted[:, 1] += size * amp_heldout[:, None] * plant
    expected = t.corrcoef(t.stack([F.relu(planted[:, 1] @ plant), amp_heldout]))[0, 1].item()
    assert int(point["latent"]) == 2 and abs(point["best latent"] - expected) < 1e-3, (
        "Choose the best latent on TRAINING tokens and score it on held-out ones. With `seed`, seed the two plants with "
        "2 * seed + 1 and 2 * seed + 2."
    )
    expected = t.corrcoef(t.stack([(planted[:, 1] - planted[:, 0]) @ plant, amp_heldout]))[0, 1].item()
    assert abs(point["best direction"] - expected) < 0.03, (
        f"Choose the best direction on TRAINING tokens and score it on held-out ones: expected about {expected:.2f}, "
        f"got {point['best direction']:.2f}."
    )

    def train_silent(x_train, x_heldout):
        model = Crosscoder(d_model=d, n_latents=4, seed=0)
        with t.no_grad():
            model.encoder.zero_()
            model.encoder[1, :, 0], model.b_enc[:] = decoy, -5.0  # fires on held-out tokens only
        return model, {}

    point = calibration_point(x_train, x_heldout, plant, size, rate, train_silent, seed=seed)
    silent = [point["best latent"], point["highest-ratio latent"], point["ratio"]]
    assert all(value != value for value in silent) and point["latent"] == point["blind index"] == -1, (
        "When no latent fires on MIN_FIRES of the training tokens there is nothing to choose: return index -1 and nan, not latent 0."
    )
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
    print("All tests in `test_latent_scaling` passed!")
