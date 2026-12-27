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
    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        super().__init__(d_model, n_latents, seed=seed, shared_init=shared_init)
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


from part5_crosscoders import utils  # noqa: E402


class _HardcodedSeed(solutions.Crosscoder):
    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        super().__init__(d_model, n_latents, seed=3, shared_init=shared_init)


def _l1_divided_by_latents(model, x, z, reconstruction, l1_coef):
    _, mse, l1 = solutions.crosscoder_loss(model, x, z, reconstruction, l1_coef)
    l1 = l1 * z.shape[0] / z.shape[1]
    return mse + l1_coef * l1, mse, l1


def _inject_into_a_temporary_copy(x, direction, size, rate, generator):
    """Correct in float32, where .float() returns the tensor itself; a silent no-op in bfloat16."""
    amplitude = utils.on_off_amplitude(len(x), rate, generator)
    injected = x.clone()
    injected[:, 1].float().add_(amplitude[:, None] * size * F.normalize(direction.float(), dim=0))
    return injected, amplitude


class _IgnoresSharedInit(solutions.Crosscoder):
    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        super().__init__(d_model, n_latents, seed=seed)


class _AlwaysSharedInit(solutions.Crosscoder):
    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        super().__init__(d_model, n_latents, seed=seed, shared_init=True)


class _LatentFirstDraw(solutions.Crosscoder):
    """A valid independent start in another draw order: it changes every toy number, so the page pins the start."""

    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        super().__init__(d_model, n_latents, seed=seed, shared_init=shared_init)
        draw = t.randn(n_latents, 2, d_model, generator=t.Generator().manual_seed(seed)).permute(1, 0, 2)
        with t.no_grad():
            self.decoder.copy_(0.5 * F.normalize(draw, dim=-1))
            self.encoder.copy_(2 * self.decoder.transpose(1, 2))


class _TiedEncoder(solutions.Crosscoder):
    """The encoder stays 2 * decoder transposed forever instead of only starting there."""

    def __init__(self, d_model, n_latents, *, seed=0, shared_init=False):
        t.nn.Module.__init__(self)
        start = solutions.Crosscoder(d_model, n_latents, seed=seed, shared_init=shared_init)
        self.decoder, self.b_enc, self.b_dec = start.decoder, start.b_enc, start.b_dec

    @property
    def encoder(self):
        return 2 * self.decoder.transpose(1, 2)

def _match_returns_r_squared(z, true_latents):
    latents, correlation = solutions.match_planted_features(z, true_latents)
    return latents, correlation**2


def _match_spearman(z, true_latents):
    rank = lambda x: x.argsort(0).argsort(0).float()  # noqa: E731
    return solutions.match_planted_features(rank(z), rank(true_latents))


def _svd_per_model(x_train, x_test, rank):
    return sum(solutions.svd_reconstruction_mse(x_train[:, [m]], x_test[:, [m]], rank) for m in (0, 1)) / 2


def _svd_returns_unexplained_fraction(x_train, x_test, rank):
    return solutions.svd_reconstruction_mse(x_train, x_test, rank) / (x_test - x_test.mean(0)).pow(2).mean().item()


@t.no_grad()
def _paired_float32(base, chat, tokens, layer, batch_size=64):
    return solutions.paired_activations(base, chat, tokens, layer, batch_size).float()


def _scaling_with_intercept(x, reconstruction, z, decoders):
    out = {}
    z_c = z - z.mean(0)
    direction = decoders[1]
    denominator = (z_c.pow(2).sum(0) * direction.pow(2).sum(-1)).clamp_min(1e-12)
    own = z[:, None, :] * t.einsum("mkd,kd->mk", decoders, direction)[None]
    project = lambda y: t.einsum("nmd,kd->nmk", y, direction)  # noqa: E731
    parts = {"beta_act": project(x), "beta_own": own, "beta_others": project(reconstruction) - own, "beta_err": project(x - reconstruction)}
    for name, part in parts.items():
        out[name] = t.einsum("nmk,nk->mk", part, z_c) / denominator
    return out


def _scaling_own_is_cosine(x, reconstruction, z, decoders):
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    own = F.cosine_similarity(decoders, decoders[1:], dim=-1) * (z.pow(2).sum(0) > 0)
    return out | {"beta_own": own, "beta_others": out["beta_others"] + out["beta_own"] - own}


def _scaling_clamps_negatives(x, reconstruction, z, decoders):
    return {name: value.clamp_min(0) for name, value in solutions.latent_scaling(x, reconstruction, z, decoders).items()}


# --- removal_effects ------------------------------------------------------------------------------------------------


def _removal(change):
    """The solution with one deliberate mistake switched on."""

    def wrong(reconstruction, z_latent, own, readout, chosen, n_draws, generator):
        delta = lambda x: ((x[:, 1] - x[:, 0]) @ readout)[t.ones_like(chosen) if change == "all examples" else chosen].mean()  # noqa: E731
        size, along = own.norm(), own / own.norm()
        remove = lambda d: delta(reconstruction - z_latent[:, None, None] * d)  # noqa: E731
        random_effects, orthogonal_effects = [], []
        first = t.randn(own.shape, generator=generator)
        for _ in range(n_draws):
            raw = first if change == "one draw repeated" else t.randn(own.shape, generator=generator)
            random_effects.append(remove(raw if change == "norm ignored" else raw * size / raw.norm()))
            if change == "rescaled before projecting":
                raw = raw * size / raw.norm()
            if change == "projected per model":
                rows = F.normalize(own, dim=-1)
                orthogonal = raw - (raw * rows).sum(-1, keepdim=True) * rows
            else:
                orthogonal = raw - (raw * along).sum() * along
            if change != "rescaled before projecting":
                orthogonal = orthogonal * size / orthogonal.norm()
            orthogonal_effects.append(remove(raw * size / raw.norm() if change == "not orthogonal" else orthogonal))
        own_effect = remove(t.stack([t.zeros_like(own[0]), own[1]])) if change == "latent removed from B only" else remove(own)
        return {
            "reconstruction": delta(reconstruction), "remove the latent": own_effect,
            "remove a random direction": t.stack(random_effects), "remove an orthogonal direction": t.stack(orthogonal_effects),
        }

    wrong.__name__ = "removal_" + change.replace(" ", "_")
    return wrong


# --- choose_and_score, difference_directions, calibration_point ---------------------------------------------------------


def _choose_on_heldout(scores_train, amp_train, scores_heldout, amp_heldout):
    return solutions.choose_and_score(scores_heldout, amp_heldout, scores_heldout, amp_heldout)


def _score_on_train(scores_train, amp_train, scores_heldout, amp_heldout):
    return solutions.choose_and_score(scores_train, amp_train, scores_train, amp_train)


def _choose_by_signed_correlation(scores_train, amp_train, scores_heldout, amp_heldout):
    signed = t.corrcoef(t.cat([scores_train, amp_train[:, None]], 1).T)[-1, :-1]
    index = int(signed.argmax())
    return index, t.corrcoef(t.stack([scores_heldout[:, index], amp_heldout]))[0, 1].abs().item()


def _directions_uncentred(x):
    difference = x[:, 1].float() - x[:, 0].float()
    return t.linalg.eigh(difference.T @ difference)[1].flip(1).T


def _directions_ascending(x):
    return solutions.difference_directions(x).flip(0)


def _directions_as_columns(x):
    return solutions.difference_directions(x).T


def _directions_of_model_b(x):
    return solutions.difference_directions(t.stack([t.zeros_like(x[:, 0]), x[:, 1]], dim=1))


def _point(change):
    def wrong(x_train, x_heldout, direction, size, rate, train, seed=0):
        plant = lambda x, seed: solutions.inject_b_only_feature(x, direction, size, rate, t.Generator().manual_seed(seed))  # noqa: E731
        seed = 0 if change == "seed ignored" else seed
        tr, amp_tr = plant(x_train, 1 if change == "training mask frozen" else 2 * seed + 1)
        ho, amp_ho = plant(x_heldout, 2 * seed + (1 if change == "same seed for both splits" else 2))
        model, _ = train(x_train if change == "trains on clean activations" else tr, ho)
        if change != "ignores N_MATCH":
            tr, amp_tr = tr[: solutions.N_MATCH], amp_tr[: solutions.N_MATCH]
        z_tr, z_ho = solutions.encode_tokens(model, tr), solutions.encode_tokens(model, ho)
        chosen_on = (z_ho, amp_ho) if change == "best latent chosen on held-out" else (z_tr, amp_tr)
        latent, score = solutions.choose_and_score(*chosen_on, *((z_tr, amp_tr) if change == "scores on train" else (z_ho, amp_ho)))
        ratio = solutions.decoder_norm_ratio(model)
        needed = {"highest ratio of dead latents": 0, "one firing is enough": 1, "needs 51": solutions.MIN_FIRES + 1, "needs 1000": 1000}
        live = (z_tr > 0).sum(0) >= needed.get(change, solutions.MIN_FIRES)
        if not live.any() and change != "no abstention":
            nan = float("nan")
            return {"latent": -1, "blind index": -1, "ratio": nan, "best latent": nan, "highest-ratio latent": nan, "model": model}
        rank = (ratio - 0.5).abs() if change == "furthest from one half" else ratio
        highest = latent if change == "blind latent is the best one" else int(rank.masked_fill(~live, -1.0).argmax())
        _, blind = solutions.choose_and_score(z_tr[:, [highest]], amp_tr, z_ho[:, [highest]], amp_ho)
        return {
            "blind index": highest, "latent": latent, "best latent": score, "highest-ratio latent": blind, "model": model,
            "ratio": (ratio.max() if change == "ratio of the largest" else ratio[latent]).item(),
        }

    wrong.__name__ = "point_" + change.replace(" ", "_").replace("-", "_")
    return wrong


def _whitened(change):
    def wrong(x):
        base = x[:, 1 if change == "whitens by the chat model" else 0].float()
        difference = x[:, 1].float() - (0 if change == "chat model instead of the difference" else x[:, 0].float())
        if change != "uncentred difference":
            difference = difference - difference.mean(0)
        base = base - base.mean(0)
        if change == "no whitening":
            return solutions.difference_directions(x)[0]
        values, vectors = t.linalg.eigh(base.T @ base / len(base))
        if change == "drops unused directions":
            values, vectors = values[values > 1e-6], vectors[:, values > 1e-6]
        floor = {"floor of 1e-4": 1e-4, "floor of 1e-5": 1e-5, "floor of 1e-8": 1e-8}.get(change, 1e-6)
        whiten = vectors / (values if change == "no clamp" else values.clamp_min(floor)) ** (1.0 if change == "divides by the variance" else 0.5)
        found = t.linalg.eigh(whiten.T @ (difference.T @ difference / len(x)) @ whiten)[1]
        v = found[:, 0 if change == "smallest eigenvalue" else -1]
        return F.normalize(v if change == "never maps back" else whiten @ v, dim=0)

    wrong.__name__ = "whitened_" + change.replace(" ", "_")
    return wrong


def _match_without_guard(z, true_latents):
    z, truth = z - z.mean(0), true_latents - true_latents.mean(0)
    correlation = (truth.T @ z / (truth.norm(dim=0)[:, None] * z.norm(dim=0))).abs()
    return correlation.max(dim=1).indices, correlation.max(dim=1).values


def _scaling_average_denominator(x, reconstruction, z, decoders):
    out = solutions.latent_scaling(x, reconstruction, z, decoders)
    own = z.pow(2).sum(0) * decoders[1].pow(2).sum(-1)
    return {name: value * own / own.mean().clamp_min(1e-12) for name, value in out.items()}


def _one_orthogonal_direction_repeated(reconstruction, z_latent, own, readout, chosen, n_draws, generator):
    out = solutions.removal_effects(reconstruction, z_latent, own, readout, chosen, n_draws, generator)
    return out | {"remove an orthogonal direction": out["remove an orthogonal direction"][:1].expand(n_draws)}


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
    ("test_crosscoder", "Crosscoder", _IgnoresSharedInit),
    ("test_crosscoder", "Crosscoder", _AlwaysSharedInit),
    ("test_crosscoder", "Crosscoder", _LatentFirstDraw),
    ("test_crosscoder", "Crosscoder", _TiedEncoder),
    ("test_match_planted_features", "match_planted_features", _match_returns_r_squared),
    ("test_match_planted_features", "match_planted_features", _match_spearman),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_per_model),
    ("test_svd_reconstruction_mse", "svd_reconstruction_mse", _svd_returns_unexplained_fraction),
    ("test_paired_activations", "paired_activations", _paired_float32),
    ("test_latent_scaling", "latent_scaling", _scaling_with_intercept),
    ("test_latent_scaling", "latent_scaling", _scaling_own_is_cosine),
    ("test_latent_scaling", "latent_scaling", _scaling_clamps_negatives),
    ("test_removal_effects", "removal_effects", _removal("all examples")),
    ("test_removal_effects", "removal_effects", _removal("one draw repeated")),
    ("test_removal_effects", "removal_effects", _removal("norm ignored")),
    ("test_removal_effects", "removal_effects", _removal("rescaled before projecting")),
    ("test_removal_effects", "removal_effects", _removal("projected per model")),
    ("test_removal_effects", "removal_effects", _removal("not orthogonal")),
    ("test_removal_effects", "removal_effects", _removal("latent removed from B only")),
    ("test_choose_and_score", "choose_and_score", _choose_on_heldout),
    ("test_choose_and_score", "choose_and_score", _score_on_train),
    ("test_choose_and_score", "choose_and_score", _choose_by_signed_correlation),
    ("test_difference_directions", "difference_directions", _directions_uncentred),
    ("test_difference_directions", "difference_directions", _directions_ascending),
    ("test_difference_directions", "difference_directions", _directions_as_columns),
    ("test_difference_directions", "difference_directions", _directions_of_model_b),
    ("test_calibration_point", "calibration_point", _point("same seed for both splits")),
    ("test_calibration_point", "calibration_point", _point("trains on clean activations")),
    ("test_calibration_point", "calibration_point", _point("scores on train")),
    ("test_calibration_point", "calibration_point", _point("ratio of the largest")),
    ("test_calibration_point", "calibration_point", _point("seed ignored")),
    ("test_calibration_point", "calibration_point", _point("no abstention")),
    ("test_calibration_point", "calibration_point", _point("best latent chosen on held-out")),
    ("test_crosscoder", "Crosscoder", _HardcodedSeed),
    ("test_crosscoder_loss", "crosscoder_loss", _l1_divided_by_latents),
    ("test_inject_b_only_feature", "inject_b_only_feature", _inject_into_a_temporary_copy),
    ("test_calibration_point", "calibration_point", _point("highest ratio of dead latents")),
    ("test_calibration_point", "calibration_point", _point("blind latent is the best one")),
    ("test_calibration_point", "calibration_point", _point("ignores N_MATCH")),
    ("test_calibration_point", "calibration_point", _point("one firing is enough")),
    ("test_calibration_point", "calibration_point", _point("needs 51")),
    ("test_calibration_point", "calibration_point", _point("needs 1000")),
    ("test_calibration_point", "calibration_point", _point("furthest from one half")),
    ("test_whitened_direction", "whitened_direction", _whitened("no whitening")),
    ("test_whitened_direction", "whitened_direction", _whitened("whitens by the chat model")),
    ("test_whitened_direction", "whitened_direction", _whitened("chat model instead of the difference")),
    ("test_whitened_direction", "whitened_direction", _whitened("uncentred difference")),
    ("test_whitened_direction", "whitened_direction", _whitened("divides by the variance")),
    ("test_whitened_direction", "whitened_direction", _whitened("smallest eigenvalue")),
    ("test_whitened_direction", "whitened_direction", _whitened("never maps back")),
    ("test_whitened_direction", "whitened_direction", _whitened("no clamp")),
    ("test_whitened_direction", "whitened_direction", _whitened("drops unused directions")),
    ("test_whitened_direction", "whitened_direction", _whitened("floor of 1e-4")),
    ("test_whitened_direction", "whitened_direction", _whitened("floor of 1e-5")),
    ("test_whitened_direction", "whitened_direction", _whitened("floor of 1e-8")),
    ("test_calibration_point", "calibration_point", _point("training mask frozen")),
    ("test_match_planted_features", "match_planted_features", _match_without_guard),
    ("test_latent_scaling", "latent_scaling", _scaling_average_denominator),
    ("test_removal_effects", "removal_effects", _one_orthogonal_direction_repeated),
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


def test_shared_init_makes_the_identical_pair_control_a_tautology():
    """With shared starts and identical data the two decoders never separate; with independent starts they do."""
    x = t.randn(256, 1, 6, generator=t.Generator().manual_seed(0)).expand(-1, 2, -1).contiguous()
    for shared_init in (True, False):
        model = solutions.Crosscoder(d_model=6, n_latents=12, seed=0, shared_init=shared_init)
        solutions.train_crosscoder(model, x, l1_coef=0.1, steps=50, lr=1e-2)
        ratio = solutions.decoder_norm_ratio(model)
        assert t.allclose(ratio, t.full_like(ratio, 0.5), atol=1e-6) == shared_init
