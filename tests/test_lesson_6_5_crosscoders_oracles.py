"""6.5's exercise tests must pass the solutions and fail deliberately wrong variants of each function."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter6_sparse_feature_methods" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter6_sparse_feature_methods.exercises.part5_crosscoders.tests")
solutions = importlib.import_module("chapter6_sparse_feature_methods.exercises.part5_crosscoders.solutions")


# --- planted_activations ---------------------------------------------------------------------------------------


def _noise_before_decoding(true_latents, decoders, noise_std, generator):
    noisy = true_latents + noise_std * t.randn(true_latents.shape, generator=generator)
    return t.einsum("nf,mfd->nmd", noisy, decoders)


def _same_noise_in_both_models(true_latents, decoders, noise_std, generator):
    clean = t.einsum("nf,mfd->nmd", true_latents, decoders)
    return clean + noise_std * t.randn(clean.shape[0], 1, clean.shape[2], generator=generator)


def _model_a_decoder_for_both(true_latents, decoders, noise_std, generator):
    clean = t.einsum("nf,fd->nd", true_latents, decoders[0])[:, None].expand(-1, 2, -1)
    return clean + noise_std * t.randn(clean.shape, generator=generator)


# --- Crosscoder, crosscoder_loss, decoder_norm_ratio -------------------------------------------------------------


class _EncoderSeesOnlyModelA(solutions.Crosscoder):
    def encode(self, x):
        return F.relu(x[:, 0] @ self.encoder[0] + self.b_enc)


class _NoDecoderBias(solutions.Crosscoder):
    def decode(self, z):
        return t.einsum("bl,mld->bmd", z, self.decoder)


class _UnnormalisedInit(solutions.Crosscoder):
    def __init__(self, d_model, n_latents, *, seed=0):
        super().__init__(d_model, n_latents, seed=seed)
        with t.no_grad():
            self.decoder.mul_(3.0)
            self.encoder.copy_(2 * self.decoder.transpose(1, 2))


def _unweighted_l1(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x).pow(2).sum(-1).sum(-1).mean()
    l1 = z.sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _mean_squared_error_not_sum(model, x, z, reconstruction, l1_coef):
    mse = F.mse_loss(reconstruction, x)
    l1 = (z * model.decoder.norm(dim=-1).sum(0)).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _decoder_b_norm_only(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x).pow(2).sum(-1).sum(-1).mean()
    l1 = (z * model.decoder[1].norm(dim=-1)).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _ratio_of_model_a(model):
    norms = model.decoder.detach().norm(dim=-1)
    return norms[0] / norms.sum(0).clamp_min(1e-12)


def _ratio_of_squared_norms(model):
    norms = model.decoder.detach().pow(2).sum(-1)
    return norms[1] / norms.sum(0).clamp_min(1e-12)


def _ratio_without_guard(model):
    norms = model.decoder.detach().norm(dim=-1)
    return norms[1] / norms.sum(0)


# --- match_planted_features --------------------------------------------------------------------------------------


def _match_by_covariance(z, true_latents):
    covariance = (true_latents - true_latents.mean(0)).T @ (z - z.mean(0)) / z.shape[0]
    best = covariance.abs().max(dim=1)
    return best.indices, best.values


def _match_by_signed_correlation(z, true_latents):
    z_c, t_c = z - z.mean(0), true_latents - true_latents.mean(0)
    correlation = (t_c.T @ z_c / z.shape[0]) / (t_c.std(0, unbiased=False)[:, None] * z_c.std(0, unbiased=False).clamp_min(1e-8))
    best = correlation.max(dim=1)
    return best.indices, best.values.abs()


# --- remove_latent, svd_reconstruction_mse ----------------------------------------------------------------------


def _remove_from_model_b_only(reconstruction, z_latent, direction):
    out = reconstruction.clone()
    out[:, 1] -= z_latent[:, None] * direction[1]
    return out


def _add_the_latent_back(reconstruction, z_latent, direction):
    return reconstruction + z_latent[:, None, None] * direction[None]


def _svd_uncentred(x_train, x_test, rank):
    train, test = x_train.flatten(1).float(), x_test.flatten(1).float()
    _, _, right = t.linalg.svd(train, full_matrices=False)
    basis = right[:rank]
    return (test @ basis.T @ basis - test).pow(2).mean().item()


def _svd_fitted_on_test(x_train, x_test, rank):
    return solutions.svd_reconstruction_mse(x_test, x_test, rank)


# --- paired_activations --------------------------------------------------------------------------------------------


@t.no_grad()
def _paired_off_by_one_layer(base, chat, tokens, layer, batch_size=64):
    return solutions.paired_activations(base, chat, tokens, layer + 1, batch_size)


@t.no_grad()
def _paired_keeps_first_position(base, chat, tokens, layer, batch_size=64):
    pair = [model(tokens, output_hidden_states=True).hidden_states[layer] for model in (base, chat)]
    return t.stack(pair, dim=2).flatten(0, 1).to(t.bfloat16)


@t.no_grad()
def _paired_chat_model_twice(base, chat, tokens, layer, batch_size=64):
    return solutions.paired_activations(chat, chat, tokens, layer, batch_size)


# --- inject_b_only_feature ------------------------------------------------------------------------------------


def _inject_into_both_models(x, direction, size, rate, generator):
    n = x.shape[0]
    on = t.rand(n, generator=generator) < rate
    amplitude = on.float() * (0.5 + t.rand(n, generator=generator))
    return (x.float() + amplitude[:, None, None] * size * F.normalize(direction.float(), dim=0)).to(x.dtype), amplitude


def _inject_without_normalising(x, direction, size, rate, generator):
    n = x.shape[0]
    on = t.rand(n, generator=generator) < rate
    amplitude = on.float() * (0.5 + t.rand(n, generator=generator))
    injected = x.clone()
    injected[:, 1] = (x[:, 1].float() + amplitude[:, None] * size * direction.float()).to(x.dtype)
    return injected, amplitude


def _inject_everywhere(x, direction, size, rate, generator):
    return solutions.inject_b_only_feature(x, direction, size, 1.0, generator)


def _inject_returns_scaled_amplitude(x, direction, size, rate, generator):
    injected, amplitude = solutions.inject_b_only_feature(x, direction, size, rate, generator)
    return injected, amplitude * size


def _inject_in_place(x, direction, size, rate, generator):
    injected, amplitude = solutions.inject_b_only_feature(x, direction, size, rate, generator)
    x.copy_(injected)
    return x, amplitude


def _inject_constant_amplitude(x, direction, size, rate, generator):
    n = x.shape[0]
    on = (t.rand(n, generator=generator) < rate).float()
    injected = x.clone()
    injected[:, 1] = (x[:, 1].float() + on[:, None] * size * F.normalize(direction.float(), dim=0)).to(x.dtype)
    return injected, on


# --- latent_scaling ----------------------------------------------------------------------------------------------


def _scaling_keeps_own_in_others(x, reconstruction, z, decoders):
    """The original 6.5 bug: 'others' is the whole reconstruction, so a lone shared latent looks decoupled."""
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    return out | {"beta_others": out["beta_others"] + out["beta_own"]}


def _scaling_divides_by_sum_of_z(x, reconstruction, z, decoders):
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    factor = z.pow(2).sum(0) / z.sum(0).clamp_min(1e-12)
    return {name: value * factor for name, value in out.items()}


def _scaling_each_models_own_direction(x, reconstruction, z, decoders):
    rows = [solutions.latent_scaling(x, reconstruction, z, decoders[[m, m]]) for m in (0, 1)]
    return {name: t.stack([rows[0][name][0], rows[1][name][1]]) for name in rows[0]}


def _scaling_ignores_amplitudes(x, reconstruction, z, decoders):
    return solutions.latent_scaling(x, reconstruction, (z > 0).float(), decoders)


def _scaling_forgets_direction_norm(x, reconstruction, z, decoders):
    unit = F.normalize(decoders, dim=-1)
    return solutions.latent_scaling(x, reconstruction, z, unit)


def _scaling_error_is_activation(x, reconstruction, z, decoders):
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    return out | {"beta_err": out["beta_act"]}


# --- wrong variants an outside review found the tests accepting ----------------------------------------------------


def _norm_sum(model):
    return model.decoder.norm(dim=-1).sum(0)


def _loss_ignores_model_b_error(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x)[:, 0].pow(2).sum(-1).mean()
    l1 = (z * _norm_sum(model)).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _loss_detached_decoder_norms(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x).pow(2).sum(-1).sum(-1).mean()
    l1 = (z * _norm_sum(model).detach()).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _loss_detached_amplitudes(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x).pow(2).sum(-1).sum(-1).mean()
    l1 = (z.detach() * _norm_sum(model)).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


def _loss_hardcoded_coefficient(model, x, z, reconstruction, l1_coef):
    return solutions.crosscoder_loss(model, x, z, reconstruction, 0.5)


def _loss_manhattan_norms(model, x, z, reconstruction, l1_coef):
    mse = (reconstruction - x).pow(2).sum(-1).sum(-1).mean()
    l1 = (z * model.decoder.abs().sum(-1).sum(0)).sum(-1).mean()
    return mse + l1_coef * l1, mse, l1


class _DetachedEncoder(solutions.Crosscoder):
    def encode(self, x):
        return super().encode(x).detach()


class _DecoderBDetached(solutions.Crosscoder):
    def decode(self, z):
        decoder = t.stack([self.decoder[0], self.decoder[1].detach()])
        return t.einsum("bl,mld->bmd", z, decoder) + self.b_dec


def _ratio_of_manhattan_norms(model):
    norms = model.decoder.detach().abs().sum(-1)
    return norms[1] / norms.sum(0).clamp_min(1e-12)


def _ratio_of_max_norms(model):
    norms = model.decoder.detach().abs().amax(-1)
    return norms[1] / norms.sum(0).clamp_min(1e-12)


def _match_first_feature_only(z, true_latents):
    latents, correlation = solutions.match_planted_features(z, true_latents[:, :1])
    return latents.expand(true_latents.shape[1]), correlation.expand(true_latents.shape[1])


def _svd_heldout_centred_with_its_own_mean(x_train, x_test, rank):
    train, test = x_train.flatten(1).float(), x_test.flatten(1).float()
    _, _, right = t.linalg.svd(train - train.mean(0), full_matrices=False)
    centred = test - test.mean(0)
    return (centred @ right[:rank].T @ right[:rank] - centred).pow(2).mean().item()


def _svd_sum_not_mean(x_train, x_test, rank):
    return solutions.svd_reconstruction_mse(x_train, x_test, rank) * x_test[0].numel()


def _remove_first_example_amplitude(reconstruction, z_latent, direction):
    return reconstruction - z_latent[0] * direction[None]


@t.no_grad()
def _paired_drops_last_position(base, chat, tokens, layer, batch_size=64):
    pair = [model(tokens, output_hidden_states=True).hidden_states[layer][:, :-1] for model in (base, chat)]
    return t.stack(pair, dim=2).flatten(0, 1).to(t.bfloat16)


@t.no_grad()
def _paired_first_batch_only(base, chat, tokens, layer, batch_size=64):
    return solutions.paired_activations(base, chat, tokens[:batch_size], layer, batch_size)


def _inject_hardcoded_rate(x, direction, size, rate, generator):
    return solutions.inject_b_only_feature(x, direction, size, 0.1, generator)


def _inject_hardcoded_size(x, direction, size, rate, generator):
    return solutions.inject_b_only_feature(x, direction, 2.0 if size else 0.0, rate, generator)


def _scaling_own_from_norms(x, reconstruction, z, decoders):
    """Uses |d_own| |d_chat| where the inner product <d_own, d_chat> belongs: orthogonal decoders look identical."""
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    norms = decoders.norm(dim=-1)
    own = norms * norms[1] / norms[1].pow(2).clamp_min(1e-12) * (z.pow(2).sum(0) > 0)
    return out | {"beta_own": own, "beta_others": out["beta_others"] + out["beta_own"] - own}


CASES = [
    ("test_planted_activations", "planted_activations", _noise_before_decoding),
    ("test_planted_activations", "planted_activations", _same_noise_in_both_models),
    ("test_planted_activations", "planted_activations", _model_a_decoder_for_both),
    ("test_crosscoder", "Crosscoder", _EncoderSeesOnlyModelA),
    ("test_crosscoder", "Crosscoder", _NoDecoderBias),
    ("test_crosscoder", "Crosscoder", _UnnormalisedInit),
    ("test_crosscoder_loss", "crosscoder_loss", _unweighted_l1),
    ("test_crosscoder_loss", "crosscoder_loss", _mean_squared_error_not_sum),
    ("test_crosscoder_loss", "crosscoder_loss", _decoder_b_norm_only),
    ("test_decoder_norm_ratio", "decoder_norm_ratio", _ratio_of_model_a),
    ("test_decoder_norm_ratio", "decoder_norm_ratio", _ratio_of_squared_norms),
    ("test_decoder_norm_ratio", "decoder_norm_ratio", _ratio_without_guard),
    ("test_match_planted_features", "match_planted_features", _match_by_covariance),
    ("test_match_planted_features", "match_planted_features", _match_by_signed_correlation),
    ("test_remove_latent", "remove_latent", _remove_from_model_b_only),
    ("test_remove_latent", "remove_latent", _add_the_latent_back),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_uncentred),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_fitted_on_test),
    ("test_paired_activations", "paired_activations", _paired_off_by_one_layer),
    ("test_paired_activations", "paired_activations", _paired_keeps_first_position),
    ("test_paired_activations", "paired_activations", _paired_chat_model_twice),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_into_both_models),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_without_normalising),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_everywhere),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_returns_scaled_amplitude),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_in_place),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_constant_amplitude),
    ("test_latent_scaling", "latent_scaling", _scaling_keeps_own_in_others),
    ("test_latent_scaling", "latent_scaling", _scaling_divides_by_sum_of_z),
    ("test_latent_scaling", "latent_scaling", _scaling_each_models_own_direction),
    ("test_latent_scaling", "latent_scaling", _scaling_ignores_amplitudes),
    ("test_latent_scaling", "latent_scaling", _scaling_forgets_direction_norm),
    ("test_latent_scaling", "latent_scaling", _scaling_error_is_activation),
    ("test_crosscoder_loss", "crosscoder_loss", _loss_ignores_model_b_error),
    ("test_crosscoder_loss", "crosscoder_loss", _loss_detached_decoder_norms),
    ("test_crosscoder_loss", "crosscoder_loss", _loss_detached_amplitudes),
    ("test_crosscoder_loss", "crosscoder_loss", _loss_hardcoded_coefficient),
    ("test_crosscoder_loss", "crosscoder_loss", _loss_manhattan_norms),
    ("test_crosscoder", "Crosscoder", _DetachedEncoder),
    ("test_crosscoder", "Crosscoder", _DecoderBDetached),
    ("test_decoder_norm_ratio", "decoder_norm_ratio", _ratio_of_manhattan_norms),
    ("test_decoder_norm_ratio", "decoder_norm_ratio", _ratio_of_max_norms),
    ("test_match_planted_features", "match_planted_features", _match_first_feature_only),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_heldout_centred_with_its_own_mean),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_sum_not_mean),
    ("test_remove_latent", "remove_latent", _remove_first_example_amplitude),
    ("test_paired_activations", "paired_activations", _paired_drops_last_position),
    ("test_paired_activations", "paired_activations", _paired_first_batch_only),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_hardcoded_rate),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_hardcoded_size),
    ("test_latent_scaling", "latent_scaling", _scaling_own_from_norms),
]


def _name(case):
    wrong = case[2]
    return getattr(wrong, "__name__", str(wrong)).lstrip("_")


@pytest.mark.parametrize("test_name,solution_name", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, solution_name):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize("test_name,solution_name,wrong", CASES, ids=[_name(c) for c in CASES])
def test_wrong_variant_fails(test_name, solution_name, wrong):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(wrong)


# --- direction_shares: provided code, but its reading was wrong before ------------------------------------------------


def _shared_pair(patterns, rows):
    """Two identical models that write `rows` with binary amplitudes `patterns`; a crosscoder that reconstructs both."""
    model = solutions.Crosscoder(d_model=2, n_latents=2, seed=0)
    x = (patterns @ rows)[:, None].expand(-1, 2, -1).clone()
    with t.no_grad():
        model.decoder.copy_(rows.expand(2, -1, -1))
    model.forward = lambda _: (patterns, x.clone())  # the exact amplitudes, so only the scaling is under test
    return model, x


def test_overlapping_shared_directions_give_others_a_large_share():
    """Two shared, independent features with overlapping directions: 'others' exceeds 'own' with nothing decoupled."""
    patterns = t.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]).repeat(100, 1)
    model, x = _shared_pair(patterns, t.tensor([[1.0, 0.0], [3.0, 1.0]]))
    shares = solutions.direction_shares(model, x, t.tensor([0, 1]))
    assert shares["own"][0].item() == pytest.approx(0.4, abs=1e-4)
    assert shares["others"][0].item() == pytest.approx(0.6, abs=1e-4)
    assert shares["total"].tolist() == pytest.approx([1.0, 1.0], abs=1e-4)
    source = Path(solutions.__file__).read_text()
    assert "scaling_verdicts" not in source and '"decoupling"' not in source, "no mechanistic label may come back"


def test_direction_shares_abstain_without_enough_firings():
    """A shared latent that fires 7 times in the scored tokens gets no numbers, not a 'chat-specific' reading."""
    patterns = t.zeros(400, 2)
    patterns[:, 1] = 1.0
    patterns[-7:, 0] = 1.0
    model, x = _shared_pair(patterns, t.eye(2))
    shares = solutions.direction_shares(model, x, t.tensor([0, 1]))
    assert shares["fires"].tolist() == [7, 400]
    assert all(shares[name][0].isnan() for name in ("total", "own", "others", "error"))
    assert shares["total"][1].item() == pytest.approx(1.0, abs=1e-4)


def test_paired_start_copies_model_a_and_keeps_the_exercise_start_independent():
    model = solutions.Crosscoder(d_model=8, n_latents=6, seed=0)
    assert F.cosine_similarity(model.decoder[0], model.decoder[1], dim=-1).abs().max() < 0.99
    before = model.decoder[0].detach().clone()
    solutions.pair_the_start(model)
    assert t.equal(model.decoder[0], model.decoder[1]) and t.equal(model.encoder[0], model.encoder[1])
    assert t.equal(model.decoder[0], before)
