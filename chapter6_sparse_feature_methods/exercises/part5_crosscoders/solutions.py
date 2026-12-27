# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

import gc
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

if MAIN:
    import matplotlib.pyplot as plt

if MAIN:
    import pandas as pd

import torch as t
import torch.nn as nn
import torch.nn.functional as F

if MAIN:
    from IPython.display import display

chapter = "chapter6_sparse_feature_methods"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
section_dir = root_dir / chapter / "exercises" / "part5_crosscoders"
for path in [root_dir, root_dir / chapter / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

import part5_crosscoders.tests as tests
import part5_crosscoders.utils as utils
from part1_sae_variants.solutions import batchtopk_encode

if MAIN:
    device = "cuda" if t.cuda.is_available() else "cpu"
    RUN_REAL = t.cuda.is_available()
    assets_dir = section_dir / "media"
    assets_dir.mkdir(exist_ok=True)
    t.set_float32_matmul_precision("high")
    print(f"torch={t.__version__} | device={device}")
    if not RUN_REAL:
        print("No CUDA GPU found: Parts 1 to 3 run on the CPU, and Part 4 and quiz questions 3 to 5 are skipped.")

# %%

def planted_activations(
    true_latents: t.Tensor, decoders: t.Tensor, noise_std: float, generator: t.Generator
) -> t.Tensor:
    """Paired activations of shape (n, 2, d_model): each model's decoded features plus its own noise."""
    clean = t.einsum("nf,mfd->nmd", true_latents, decoders)
    return clean + noise_std * t.randn(clean.shape, generator=generator)


if MAIN:
    tests.test_planted_activations(planted_activations)

# %%

def behaviour_difference(x: t.Tensor, readout: t.Tensor) -> t.Tensor:
    """The behaviour difference w.a_B - w.a_A of activations x, shape (n, 2, d_model), under the frozen readout w."""
    return (x[:, 1] - x[:, 0]) @ readout


def make_planted_pair(
    *,
    n_examples: int = 1024,
    d_model: int = 12,
    seed: int = 6404,
    noise_std: float = 0.005,
    exclusive_alternate: bool = True,
    topic_gain_b: float = 1.0,
) -> utils.PlantedPair:
    """Four planted features (two shared, one A-only, one B-only) decoded into two models.

    exclusive_alternate: the A-only and B-only features take turns being strong; if False all four fire independently.
    topic_gain_b: how much louder model B writes the shared topic than model A does.
    """
    generator = t.Generator().manual_seed(seed)

    def orthonormal_rows(n_rows: int) -> t.Tensor:
        q, _ = t.linalg.qr(t.randn(d_model, n_rows, generator=generator))
        return q.T.contiguous()

    base, jitter = orthonormal_rows(4), 0.03 * orthonormal_rows(4)
    decoders = t.zeros(2, 4, d_model)
    decoders[0, :2] = base[:2]
    decoders[1, :2] = F.normalize(0.98 * base[:2] + jitter[:2], dim=-1)
    decoders[0, 2] = base[2]  # model A only
    decoders[1, 3] = base[3]  # model B only

    probability = t.tensor([0.45, 0.35, 0.12, 0.18])
    present = t.rand(n_examples, 4, generator=generator) < probability
    true_latents = present.float() * (0.5 + t.rand(n_examples, 4, generator=generator))
    if exclusive_alternate:  # half the examples get model B's feature strongly, the other half model A's
        b_heavy = t.rand(n_examples, generator=generator) < 0.5
        true_latents[b_heavy, 3] += 1.1 + 0.4 * t.rand(int(b_heavy.sum()), generator=generator)
        true_latents[~b_heavy, 2] += 0.8 + 0.3 * t.rand(int((~b_heavy).sum()), generator=generator)
    decoders[1, 0] *= topic_gain_b

    activations = planted_activations(true_latents, decoders, noise_std, generator)
    readout = 1.6 * base[3] + 0.75 * base[2]  # the frozen behaviour head w, the same for both models
    deltas = behaviour_difference(activations, readout)
    permutation = t.randperm(n_examples, generator=t.Generator().manual_seed(99))
    n_train = int(0.75 * n_examples)
    train_idx, heldout_idx = permutation[:n_train], permutation[n_train:]
    threshold = deltas[train_idx].median()  # fixed on the training examples only
    return utils.PlantedPair(
        activations=activations,
        true_latents=true_latents,
        decoders=decoders,
        owners=("shared", "shared", "model_a", "model_b"),
        readout=readout,
        deltas=deltas,
        threshold=threshold.item(),
        labels=deltas > threshold,
        train_idx=train_idx,
        heldout_idx=heldout_idx,
    )


if MAIN:
    pair = make_planted_pair()
    x_train, x_heldout = pair.activations[pair.train_idx], pair.activations[pair.heldout_idx]
    print(
        f"activations {tuple(pair.activations.shape)} = (examples, models, d_model); {len(pair.train_idx)} train, "
        f"{len(pair.heldout_idx)} held out"
    )
    print("example 0, amplitudes of topic, syntax, A only, B only:", [round(v, 2) for v in pair.true_latents[0].tolist()])
    print(f"example 0, behaviour difference: {pair.deltas[0]:.2f}")
    print(
        "share of examples with each planted feature on:",
        [round(v, 2) for v in (pair.true_latents > 0).float().mean(0).tolist()],
    )
    print(
        "cosine of each shared feature's decoder in A and in B:",
        [round(v, 4) for v in F.cosine_similarity(pair.decoders[0, :2], pair.decoders[1, :2], dim=-1).tolist()],
    )
    print(
        f"behaviour difference: median on training examples {pair.threshold:.2f}; "
        f"mean on high-difference examples {pair.deltas[pair.labels].mean():.2f}, on the rest {pair.deltas[~pair.labels].mean():.2f}"
    )

# %%

class Crosscoder(nn.Module):
    """A sparse dictionary with one set of latents and one decoder per model."""

    def __init__(self, d_model: int, n_latents: int, *, seed: int = 0, shared_init: bool = False):
        super().__init__()
        decoder = utils.initial_decoder(d_model, n_latents, seed, shared_init)
        self.decoder = nn.Parameter(decoder)
        self.encoder = nn.Parameter(2 * decoder.transpose(1, 2).clone())
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_dec = nn.Parameter(t.zeros(2, d_model))

    def encode(self, x: t.Tensor) -> t.Tensor:
        """Latent amplitudes z, shape (batch, n_latents), from activations x of shape (batch, 2, d_model)."""
        return F.relu(t.einsum("bmd,mdl->bl", x, self.encoder) + self.b_enc)

    def decode(self, z: t.Tensor) -> t.Tensor:
        """Reconstruction of both models, shape (batch, 2, d_model)."""
        return t.einsum("bl,mld->bmd", z, self.decoder) + self.b_dec

    def forward(self, x: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        z = self.encode(x)
        return z, self.decode(z)


if MAIN:
    tests.test_crosscoder(Crosscoder)

# %%

def crosscoder_loss(
    model: Crosscoder, x: t.Tensor, z: t.Tensor, reconstruction: t.Tensor, l1_coef: float
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Reconstruction error plus decoder-norm-weighted L1: returns (total, mse, l1)."""
    mse = (reconstruction - x).pow(2).sum(dim=-1).sum(dim=-1).mean()
    norm_sum = model.decoder.norm(dim=-1).sum(dim=0)
    l1 = (z * norm_sum).sum(dim=-1).mean()
    return mse + l1_coef * l1, mse, l1


if MAIN:
    tests.test_crosscoder_loss(crosscoder_loss, Crosscoder)

# %%

def train_crosscoder(
    model: Crosscoder,
    x: t.Tensor,
    *,
    l1_coef: float,
    steps: int,
    lr: float,
    batch_size: int | None = None,
    lr_decay: float = 0.0,
    seed: int = 0,
    log_every: int = 0,
) -> list[dict[str, float]]:
    """Train `model` on activations x of shape (n, 2, d_model); returns a log of the loss every `log_every` steps.

    lr_decay: the share of steps, at the end, over which the learning rate falls linearly to zero.
    """
    optimizer = t.optim.Adam(model.parameters(), lr=lr, fused=x.is_cuda)
    generator = t.Generator().manual_seed(seed)
    n = x.shape[0]
    order, cursor = t.randperm(n, generator=generator), 0
    history = []
    model.train()
    for step in range(steps):
        if batch_size is None:
            batch = x
        else:
            if cursor + batch_size > n:
                order, cursor = t.randperm(n, generator=generator), 0
            batch = x[order[cursor : cursor + batch_size].to(x.device)]
            cursor += batch_size
        batch = batch.float()
        if lr_decay:
            optimizer.param_groups[0]["lr"] = lr * min(1.0, (steps - step) / (lr_decay * steps))
        ramp = min(1.0, step / max(1, int(0.05 * steps)))
        z, reconstruction = model(batch)
        total, mse, l1 = crosscoder_loss(model, batch, z, reconstruction, ramp * l1_coef)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            history.append(
                {"step": step, "mse": mse.item(), "l1": l1.item(), "l0": (z > 0).float().sum(-1).mean().item()}
            )
    return history


@t.no_grad()
def crosscoder_report(model: Crosscoder, x: t.Tensor, batch_size: int = 8192) -> dict[str, object]:
    """Held-out fraction of variance unexplained, mean number of active latents (L0) and how often each latent fires."""
    model.eval()
    error = total = active = 0.0
    fires = t.zeros(model.decoder.shape[1], device=x.device)
    centre = x.float().mean(0)
    for start in range(0, x.shape[0], batch_size):
        batch = x[start : start + batch_size].float()
        z, reconstruction = model(batch)
        error += (reconstruction - batch).pow(2).sum().item()
        total += (batch - centre).pow(2).sum().item()
        active += (z > 0).float().sum().item()
        fires += (z > 0).float().sum(0)
    model.train()
    return {"fvu": error / total, "l0": active / x.shape[0], "fire_rate": fires / x.shape[0]}


if MAIN:
    toy_model = Crosscoder(d_model=12, n_latents=6, seed=0)
    toy_history = train_crosscoder(toy_model, x_train, l1_coef=0.05, steps=1500, lr=3e-3, log_every=50)
    toy_report = crosscoder_report(toy_model, x_heldout)
    zero_mse = x_heldout.pow(2).sum(-1).sum(-1).mean().item()
    print(
        f"held-out: variance unexplained {toy_report['fvu']:.5f}, "
        f"active latents per example {toy_report['l0']:.2f} of 6"
    )

# %%

def decoder_norm_ratio(model: Crosscoder) -> t.Tensor:
    """For each latent, the model-B decoder norm as a share of both decoder norms, shape (n_latents,)."""
    norms = model.decoder.detach().norm(dim=-1)
    return norms[1] / norms.sum(dim=0).clamp_min(1e-12)


if MAIN:
    tests.test_decoder_norm_ratio(decoder_norm_ratio, Crosscoder)

# %%

OWNER_NAMES = {0: "model A", 1: "shared", 2: "model B"}


def ownership(ratio: t.Tensor, low: float = 0.25, high: float = 0.75) -> list[str]:
    """Call a latent model A's if its ratio is below `low`, model B's if above `high`, and shared otherwise."""
    return ["model_a" if r < low else "model_b" if r > high else "shared" for r in ratio.tolist()]


if MAIN:
    toy_ratio = decoder_norm_ratio(toy_model)
    print("ratio of each of the six latents:", [round(r, 2) for r in toy_ratio.tolist()])
    print("owner by ratio:                  ", ownership(toy_ratio))

# %%

def match_planted_features(z: t.Tensor, true_latents: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """For each planted feature, the learned latent with the largest |Pearson correlation| and that correlation."""
    z_centred = z - z.mean(dim=0)
    truth_centred = true_latents - true_latents.mean(dim=0)
    covariance = truth_centred.T @ z_centred / z.shape[0]
    correlation = covariance / (
        truth_centred.std(dim=0, unbiased=False)[:, None] * z_centred.std(dim=0, unbiased=False).clamp_min(1e-8)
    )
    best = correlation.abs().max(dim=1)
    return best.indices, best.values


if MAIN:
    tests.test_match_planted_features(match_planted_features)

# %%

def paired_correlation(z: t.Tensor, true_latents: t.Tensor, latents: t.Tensor) -> t.Tensor:
    """|Pearson correlation| of each planted feature f with its already chosen latent latents[f]."""
    a = z[:, latents] - z[:, latents].mean(dim=0)
    b = true_latents - true_latents.mean(dim=0)
    return ((a * b).sum(dim=0) / (a.norm(dim=0) * b.norm(dim=0)).clamp_min(1e-8)).abs()


if MAIN:
    with t.no_grad():
        z_train, _ = toy_model(x_train)
        z_heldout, _ = toy_model(x_heldout)
    # choose each planted feature's latent on the training examples, then score that choice on held-out ones
    matched, train_correlation = match_planted_features(z_train, pair.true_latents[pair.train_idx])
    heldout_correlation = paired_correlation(z_heldout, pair.true_latents[pair.heldout_idx], matched)
    feature_names = ["shared topic", "shared syntax", "A only", "B only"]
    toy_table = pd.DataFrame(
        {
            "planted feature": feature_names,
            "true owner": pair.owners,
            "latent (chosen on train)": matched.tolist(),
            "|correlation| train": train_correlation.round(decimals=3).tolist(),
            "|correlation| held out": heldout_correlation.round(decimals=3).tolist(),
            "decoder-norm ratio": toy_ratio[matched].round(decimals=2).tolist(),
            "owner from ratio": [ownership(toy_ratio)[j] for j in matched.tolist()],
        }
    )
    display(toy_table)
    toy_ownership_accuracy = (toy_table["true owner"] == toy_table["owner from ratio"]).mean()
    print(f"ownership accuracy from decoder norms: {toy_ownership_accuracy:.2f}")

# %%

if MAIN:
    with t.no_grad():
        _, toy_reconstruction = toy_model(x_heldout)
    full_mse = (toy_reconstruction - x_heldout).pow(2).mean().item()
    truth_heldout = pair.true_latents[pair.heldout_idx]
    print(f"held-out MSE with all six latents: {full_mse:.5f}")
    for latent in sorted(set(range(6)) - set(matched.tolist())):
        fires = (z_heldout[:, latent] > 0).float().mean().item()
        if fires == 0:
            print(f"latent {latent}: never fires")
            continue
        tracked = paired_correlation(z_heldout, truth_heldout, t.full((4,), latent))
        best = int(tracked.argmax())
        twin = int(matched[best])
        cosine = F.cosine_similarity(toy_model.decoder[:, latent], toy_model.decoder[:, twin], dim=-1).min().item()
        without = toy_reconstruction - z_heldout[:, latent, None, None] * toy_model.decoder[:, latent].detach()
        print(
            f"latent {latent}: fires on {fires:.0%} of examples, |correlation| {tracked[best]:.4f} with '{feature_names[best]}', "
            f"decoder cosine {cosine:.3f} with latent {twin}; MSE without it {(without - x_heldout).pow(2).mean():.5f}"
        )

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colours = ["#9aa5b1"] * 6
    palette = ["#2a6f97", "#61a5c2", "#c1666b", "#e0a458"]
    for feature, latent in enumerate(matched.tolist()):
        colours[latent] = palette[feature]
    ax.bar(range(6), toy_ratio.numpy(), color=colours)
    for feature, latent in enumerate(matched.tolist()):
        ax.text(latent, toy_ratio[latent].item() + 0.03, feature_names[feature], ha="center", fontsize=8)
    ax.axhline(0.5, color="grey", ls=":")
    ax.set(
        xlabel="latent",
        ylabel="decoder-norm ratio (0 = model A only, 1 = model B only)",
        ylim=(0, 1.15),
        title="Toy crosscoder: each planted feature's latent sits where its owner says",
    )
    fig.savefig(assets_dir / "toy_decoder_norm_ratio.png", dpi=160, bbox_inches="tight")
    plt.show()

# %%

def remove_latent(reconstruction: t.Tensor, z_latent: t.Tensor, direction: t.Tensor) -> t.Tensor:
    """Reconstruction (n, 2, d_model) with z_latent[n] * direction (2, d_model) subtracted."""
    return reconstruction - z_latent[:, None, None] * direction[None]


if MAIN:
    tests.test_remove_latent(remove_latent, Crosscoder)

# %%

def svd_reconstruction_mse(x_train: t.Tensor, x_test: t.Tensor, rank: int) -> float:
    """Held-out mean squared error of a rank-`rank` SVD fitted on x_train. Inputs have shape (n, 2, d_model)."""
    train = x_train.flatten(1).float()
    test = x_test.flatten(1).float()
    centre = train.mean(dim=0, keepdim=True)
    _, _, right = t.linalg.svd(train - centre, full_matrices=False)
    basis = right[:rank]
    reconstruction = (test - centre) @ basis.T @ basis + centre
    return (reconstruction - test).pow(2).mean().item()


if MAIN:
    tests.test_svd_reconstruction_mse(svd_reconstruction_mse)

# %%

def component_ratios(components: t.Tensor) -> list[float]:
    """The decoder-norm ratio of SVD components over both models side by side, each of shape (2 * d_model,)."""
    norm_a, norm_b = components.unflatten(1, (2, -1)).norm(dim=-1).unbind(1)
    return (norm_b / (norm_a + norm_b)).tolist()


if MAIN:
    labels_train, labels_heldout = pair.labels[pair.train_idx], pair.labels[pair.heldout_idx]
    target_latent = int(matched[3])  # the B-only feature's latent, chosen on the training examples
    shuffle = t.Generator().manual_seed(12)
    shuffled_train = labels_train[t.randperm(len(labels_train), generator=shuffle)]
    shuffled_heldout = labels_heldout[t.randperm(len(labels_heldout), generator=shuffle)]
    with t.no_grad():
        crosscoder_mse = (toy_model(x_heldout)[1] - x_heldout).pow(2).mean().item()

    # baseline 1: a rank-4 SVD dictionary of both models side by side
    svd_mse = svd_reconstruction_mse(x_train, x_heldout, rank=4)
    flat_train = x_train.flatten(1)
    flat_centre = flat_train.mean(0)
    _, _, svd_components = t.linalg.svd(flat_train - flat_centre, full_matrices=False)
    svd_components = svd_components[:4]  # (4, 2 * d_model)
    svd_ratios = component_ratios(svd_components)
    svd_train_scores = (flat_train - flat_centre) @ svd_components.T
    svd_heldout_scores = (x_heldout.flatten(1) - flat_centre) @ svd_components.T
    best_component = max(range(4), key=lambda c: abs(utils.roc_auc(svd_train_scores[:, c], labels_train) - 0.5))

    # baseline 2: the top SVD direction of the model difference a_B - a_A
    delta_train = x_train[:, 1] - x_train[:, 0]
    _, _, delta_directions = t.linalg.svd(delta_train - delta_train.mean(0), full_matrices=False)
    diff_train_scores = delta_train @ delta_directions[0]
    diff_heldout_scores = (x_heldout[:, 1] - x_heldout[:, 0]) @ delta_directions[0]

    baseline_table = pd.DataFrame(
        [
            {
                "method": "crosscoder: B-only latent",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.oriented_auc(
                    z_train[:, target_latent], labels_train, z_heldout[:, target_latent], labels_heldout
                ),
                "reads off an owner": f"yes: ratio {toy_ratio[target_latent]:.2f}",
            },
            {
                "method": f"rank-4 SVD of both models (component {best_component})",
                "held-out MSE": svd_mse,
                "behaviour AUC": utils.oriented_auc(
                    svd_train_scores[:, best_component], labels_train, svd_heldout_scores[:, best_component], labels_heldout
                ),
                "reads off an owner": "no: its ratios are " + ", ".join(f"{r:.2f}" for r in svd_ratios),
            },
            {
                "method": "top SVD direction of a_B - a_A",
                "held-out MSE": float("nan"),
                "behaviour AUC": utils.oriented_auc(diff_train_scores, labels_train, diff_heldout_scores, labels_heldout),
                "reads off an owner": "no: a difference can't say which model has the feature",
            },
            {
                "method": "control: crosscoder latent, shuffled labels",
                "held-out MSE": float("nan"),
                "behaviour AUC": utils.oriented_auc(
                    z_train[:, target_latent], shuffled_train, z_heldout[:, target_latent], shuffled_heldout
                ),
                "reads off an owner": "-",
            },
            {
                "method": "control: reconstruct with zeros",
                "held-out MSE": x_heldout.pow(2).mean().item(),
                "behaviour AUC": float("nan"),
                "reads off an owner": "-",
            },
        ]
    )
    display(baseline_table.style.format({"held-out MSE": "{:.2e}", "behaviour AUC": "{:.3f}"}, na_rep="-"))
    print(baseline_table.to_string(float_format=lambda v: f"{v:.3g}"))

# %%

if MAIN:
    independent_pair = make_planted_pair(exclusive_alternate=False)
    independent_model = Crosscoder(d_model=12, n_latents=6, seed=0)
    for name, p, model in [("taking turns", pair, toy_model), ("independent", independent_pair, independent_model)]:
        train_data = p.activations[p.train_idx]
        if name == "independent":
            train_crosscoder(model, train_data, l1_coef=0.05, steps=1500, lr=3e-3)
        flat = train_data.flatten(1)
        components = t.linalg.svd(flat - flat.mean(0), full_matrices=False)[2][:4]
        with t.no_grad():
            found, _ = match_planted_features(model(train_data)[0], p.true_latents[p.train_idx])
        between = t.corrcoef(p.true_latents.T)[2, 3].item()
        print(f"{name}: correlation between the A-only and the B-only amplitude {between:.2f}")
        print("   rank-4 SVD ratios:              ", [round(r, 2) for r in component_ratios(components)])
        print("   crosscoder ratios (topic, syntax, A only, B only):", [round(r, 2) for r in decoder_norm_ratio(model)[found].tolist()])

# %%

def removal_effects(
    reconstruction: t.Tensor,
    z_latent: t.Tensor,
    own: t.Tensor,
    readout: t.Tensor,
    chosen: t.Tensor,
    n_draws: int,
    generator: t.Generator,
) -> dict[str, float | t.Tensor]:
    """Mean behaviour difference over `chosen` examples after removing the latent, and after same-size controls."""
    def mean_difference(activations: t.Tensor) -> t.Tensor:
        return behaviour_difference(activations, readout)[chosen].mean()

    size = own.norm()
    along = own / size
    random_effects, orthogonal_effects = [], []
    for _ in range(n_draws):
        direction = t.randn(own.shape, generator=generator)
        orthogonal = direction - (direction * along).sum() * along
        direction = direction * size / direction.norm()
        orthogonal = orthogonal * size / orthogonal.norm()
        random_effects.append(mean_difference(remove_latent(reconstruction, z_latent, direction)))
        orthogonal_effects.append(mean_difference(remove_latent(reconstruction, z_latent, orthogonal)))
    return {
        "reconstruction": mean_difference(reconstruction).item(),
        "remove the latent": mean_difference(remove_latent(reconstruction, z_latent, own)).item(),
        "remove a random direction": t.stack(random_effects),
        "remove an orthogonal direction": t.stack(orthogonal_effects),
    }


if MAIN:
    tests.test_removal_effects(removal_effects)

if MAIN:
    with t.no_grad():
        _, reconstruction_heldout = toy_model(x_heldout)
    own = toy_model.decoder[:, target_latent].detach()  # (2, d_model)
    effects = removal_effects(
        reconstruction_heldout, z_heldout[:, target_latent], own, pair.readout, labels_heldout, 200, t.Generator().manual_seed(111)
    )
    print(f"true activations: {pair.deltas[pair.heldout_idx][labels_heldout].mean():.3f}")
    for name, value in effects.items():
        value = t.as_tensor(value)
        spread = f", middle 95% of draws {value.quantile(0.025):.3f} to {value.quantile(0.975):.3f}" if value.ndim else ""
        print(f"{name}: {value.mean():.3f}{spread}")

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    controls = {name: value for name, value in effects.items() if isinstance(value, t.Tensor)}
    for row, (name, value) in enumerate(controls.items()):
        ax.hist(value.numpy(), bins=30, alpha=0.6, label=name + " (200 draws)", color=["#9aa5b1", "#e0a458"][row])
    ax.axvline(effects["reconstruction"], color="black", ls=":", label="nothing removed")
    ax.axvline(effects["remove the latent"], color="#2a6f97", lw=3, label="remove the B-only latent")
    ax.set(
        xlabel="mean behaviour difference $\\Delta$ on held-out high-difference examples",
        ylabel="draws",
        title="One frozen readout, one latent, 200 same-size alternatives",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(assets_dir / "toy_intervention.png", dpi=160, bbox_inches="tight")
    plt.show()

# %%

if MAIN:
    try_l1, try_latents, try_seed, try_noise = 0.05, 6, 0, 0.005  # change these

    try_pair = make_planted_pair(noise_std=try_noise)
    try_x = try_pair.activations
    try_model = Crosscoder(d_model=12, n_latents=try_latents, seed=try_seed)
    train_crosscoder(try_model, try_x[try_pair.train_idx], l1_coef=try_l1, steps=1500, lr=3e-3)
    with t.no_grad():
        try_z, try_rec = try_model(try_x[try_pair.heldout_idx])
        try_z_train, _ = try_model(try_x[try_pair.train_idx])
    try_matched, _ = match_planted_features(try_z_train, try_pair.true_latents[try_pair.train_idx])
    try_corr = paired_correlation(try_z, try_pair.true_latents[try_pair.heldout_idx], try_matched)
    try_ratio = decoder_norm_ratio(try_model)
    try_latent = int(try_matched[3])
    try_auc = utils.oriented_auc(
        try_z_train[:, try_latent], try_pair.labels[try_pair.train_idx], try_z[:, try_latent], try_pair.labels[try_pair.heldout_idx]
    )
    print("ratios of all latents:", [round(r, 2) for r in try_ratio.tolist()])
    print(
        "ratio of the latent matched to each planted feature:",
        [round(try_ratio[j].item(), 2) for j in try_matched.tolist()],
    )
    print(f"lowest held-out |correlation| of a matched latent {try_corr.min():.3f}, B-only latent held-out AUC {try_auc:.3f}")
    try_high = try_pair.labels[try_pair.heldout_idx]
    try_removed = remove_latent(try_rec, try_z[:, try_latent], try_model.decoder[:, try_latent].detach())
    before, after = (behaviour_difference(x, try_pair.readout)[try_high].mean().item() for x in (try_rec, try_removed))
    print(f"mean behaviour difference {before:.3f}, after removing the B-only latent {after:.3f} ({1 - after / before:.0%} removed)")

# %%

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(utils.CHAT_MODEL[0], revision=utils.CHAT_MODEL[1])
    token_rows, n_chat_rows = utils.load_token_rows(tokenizer, n_chat=1200, n_text=1200, seq_len=128)
    print(f"{tuple(token_rows.shape)} token rows: the first {n_chat_rows} are chat conversations")
    print(tokenizer.decode(token_rows[0, :48]).replace("\n", "\\n"))

# %%

@t.no_grad()
def paired_activations(
    base: nn.Module, chat: nn.Module, tokens: t.Tensor, layer: int, batch_size: int = 64
) -> t.Tensor:
    """Residual activations after block `layer` of both models on the same tokens: (n_tokens, 2, d_model), bfloat16."""
    chunks = []
    for start in range(0, len(tokens), batch_size):
        ids = tokens[start : start + batch_size].to(base.device)
        pair = [model(ids, output_hidden_states=True).hidden_states[layer][:, 1:] for model in (base, chat)]
        chunks.append(t.stack(pair, dim=2).flatten(0, 1).to(t.bfloat16))
    return t.cat(chunks)


if MAIN:
    tests.test_paired_activations(paired_activations)

# %%

SEQ_LEN, LAYER = 127, 12  # 128 tokens per row, minus the dropped first position


def prepare_pair(acts: t.Tensor, seed: int = 0) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Shuffle sequences, hold out 10%, and rescale each model to mean norm sqrt(d). Returns (train, heldout, scale)."""
    n_sequences = acts.shape[0] // SEQ_LEN
    order = t.randperm(n_sequences, generator=t.Generator().manual_seed(seed)).to(acts.device)
    shuffled = acts.view(n_sequences, SEQ_LEN, 2, -1)[order].reshape(acts.shape)
    n_train = int(0.9 * n_sequences) * SEQ_LEN
    train, heldout = shuffled[:n_train], shuffled[n_train:]
    scale = train.float().norm(dim=-1).mean(dim=0) / train.shape[-1] ** 0.5  # (2,)
    return (train.float() / scale[:, None]).to(t.bfloat16), (heldout.float() / scale[:, None]).to(t.bfloat16), scale


if MAIN:
    if RUN_REAL:
        base_model = (
            AutoModelForCausalLM.from_pretrained(utils.BASE_MODEL[0], revision=utils.BASE_MODEL[1], dtype=t.bfloat16)
            .to(device)
            .eval()
        )
        chat_model = (
            AutoModelForCausalLM.from_pretrained(utils.CHAT_MODEL[0], revision=utils.CHAT_MODEL[1], dtype=t.bfloat16)
            .to(device)
            .eval()
        )
        raw = paired_activations(base_model, chat_model, token_rows, LAYER)
        diff_norm = sum((raw[i : i + 8192, 1].float() - raw[i : i + 8192, 0].float()).norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        base_norm = sum(raw[i : i + 8192, 0].float().norm(dim=-1).sum() for i in range(0, len(raw), 8192))
        del base_model, chat_model
        gc.collect(), t.cuda.empty_cache()
        x_real_train, x_real_heldout, _ = prepare_pair(raw)
        del raw
        print(
            f"layer {LAYER}: {len(x_real_train):,} training and {len(x_real_heldout):,} held-out token positions, "
            f"d_model {x_real_train.shape[-1]}"
        )
        print(f"mean norm of (chat - base) as a share of the mean base norm: {(diff_norm / base_norm).item():.3f}")

# %%

WIDTH, STEPS, BATCH = 8192, 1500, 4096
L1_COEF = 1.5  # the L1 coefficient every L1 run below starts from


def train_real(
    kind: str,
    x_train: t.Tensor,
    x_heldout: t.Tensor,
    *,
    shared_init: bool = False,
    l1_coef: float = L1_COEF,
    k: int = 32,
    seed: int = 0,
):
    """Train a crosscoder of the given kind ("l1" or "batchtopk") and report its held-out quality."""
    t.manual_seed(seed)
    if kind == "l1":
        model = Crosscoder(x_train.shape[-1], WIDTH, seed=seed, shared_init=shared_init).to(x_train.device)
    else:
        model = BatchTopKCrosscoder(x_train.shape[-1], WIDTH, k=k, seed=seed, shared_init=shared_init).to(x_train.device)
        l1_coef = 0.0
    initial_decoder = model.decoder.detach().clone()
    began = time.time()
    train_crosscoder(model, x_train, l1_coef=l1_coef, steps=STEPS, lr=1e-3, batch_size=BATCH, lr_decay=0.2, seed=seed)
    report = crosscoder_report(model, x_heldout)
    report["seconds"] = time.time() - began
    # how far each decoder row moved, as a fraction of the norm it started with: shape (2, n_latents)
    report["displacement"] = (model.decoder.detach() - initial_decoder).norm(dim=-1) / initial_decoder.norm(dim=-1)
    return model, report


if MAIN:
    if RUN_REAL:
        l1_model, l1_report = train_real("l1", x_real_train, x_real_heldout)
        print(
            f"L1 crosscoder: FVU {l1_report['fvu']:.3f}, L0 {l1_report['l0']:.1f}, "
            f"{int((l1_report['fire_rate'] > 0).sum())} of {WIDTH} latents ever fire, "
            f"trained in {l1_report['seconds']:.0f} s"
        )

# %%

def alive_latents(report: dict[str, object], n_tokens: int, min_fires: int = 5) -> t.Tensor:
    """Latents that fired on at least `min_fires` held-out tokens: dead latents have meaningless decoder norms."""
    return (report["fire_rate"] * n_tokens >= min_fires).cpu()


def ratio_summary(ratio: t.Tensor, alive: t.Tensor) -> dict[str, float]:
    """The shape of a crosscoder's decoder-norm ratios over its live latents."""
    live = ratio[alive]
    low, high = live.quantile(t.tensor([0.01, 0.99])).tolist()
    return {
        "live latents": int(alive.sum()),
        "1st percentile": low,
        "99th percentile": high,
        "width of middle 98%": high - low,
        "min": live.min().item(),
        "max": live.max().item(),
        "outside 0.4 to 0.6": int(((live < 0.4) | (live > 0.6)).sum()),
        "above 0.9": int((live > 0.9).sum()),
    }


if MAIN:
    if RUN_REAL:
        n_heldout_tokens = len(x_real_heldout)
        # one token first: the five latents that write most, and how loudly each writes into the two models
        row_order = t.randperm(len(token_rows), generator=t.Generator().manual_seed(0))
        heldout_tokens = token_rows[row_order][int(0.9 * len(token_rows)) :, 1:].reshape(-1)
        position = 40
        with t.no_grad():
            z_one = l1_model.encode(x_real_heldout[position : position + 1].float())[0]
        base_norms, chat_norms = l1_model.decoder.detach().norm(dim=-1)
        print(f"one held-out token, the last of {tokenizer.decode(heldout_tokens[position - 8 : position + 1])!r}:")
        for latent in (z_one * (base_norms + chat_norms)).topk(5).indices.tolist():
            print(f"  latent {latent}: amplitude {z_one[latent]:.2f}, decoder norm {base_norms[latent]:.3f} in base, {chat_norms[latent]:.3f} in chat")
        l1_ratio = decoder_norm_ratio(l1_model).cpu()
        l1_alive = alive_latents(l1_report, n_heldout_tokens)
        print("L1 crosscoder, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(l1_ratio, l1_alive).items()})

# %%

class BatchTopKCrosscoder(Crosscoder):
    """A crosscoder whose latents are the k largest activations per token on average, as in 6.1 (no L1 needed).

    While training it keeps the k * batch largest of the batch's activations; it also tracks a running threshold so that
    at test time, tokens can be encoded one at a time.
    """

    def __init__(self, d_model: int, n_latents: int, *, k: int, seed: int = 0, shared_init: bool = False):
        super().__init__(d_model, n_latents, seed=seed, shared_init=shared_init)
        self.k = k
        self.register_buffer("threshold", t.zeros(()))

    def encode(self, x: t.Tensor) -> t.Tensor:
        pre_acts = t.einsum("bmd,mdl->bl", x, self.encoder) + self.b_enc
        if not self.training:
            return batchtopk_encode(pre_acts, self.k, threshold=self.threshold)
        z = batchtopk_encode(pre_acts, self.k)
        if (z > 0).any():
            self.threshold.mul_(0.99).add_(0.01 * z[z > 0].min().detach())
        return z


if MAIN:
    if RUN_REAL:
        # choose k on training tokens, so the held-out tokens stay out of every choice
        k_match = round(crosscoder_report(l1_model, x_real_train[:32768])["l0"])
        btk_model, btk_report = train_real("batchtopk", x_real_train, x_real_heldout, k=k_match)
        btk_ratio = decoder_norm_ratio(btk_model).cpu()
        btk_alive = alive_latents(btk_report, n_heldout_tokens)
        print(
            f"BatchTopK crosscoder (k={k_match}): FVU {btk_report['fvu']:.3f}, "
            f"held-out L0 {btk_report['l0']:.1f} (L1 crosscoder: {l1_report['l0']:.1f}), trained in {btk_report['seconds']:.0f} s"
        )
        print("BatchTopK, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(btk_ratio, btk_alive).items()})

# %%

if MAIN:
    if RUN_REAL:
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        runs = {"base vs chat": (l1_model, l1_report), "base vs base": train_real("l1", x_same_train, x_same_heldout)}
        control_table = {}
        for name, (model, report) in runs.items():
            alive = alive_latents(report, n_heldout_tokens)
            summary = ratio_summary(decoder_norm_ratio(model).cpu(), alive)
            cosine = F.cosine_similarity(model.decoder[0], model.decoder[1], dim=-1).detach().cpu()[alive]
            moved = report["displacement"].cpu()[:, alive]
            control_table[name] = {
                "FVU": report["fvu"],
                "L0": report["l0"],
                "middle 98% width": summary["width of middle 98%"],
                "largest ratio": summary["max"],
                "median cosine of A and B decoders": cosine.median().item(),
                "median displacement": moved.median().item(),
                "share moved less than half their norm": (moved < 0.5).float().mean().item(),
            }
        control_table = pd.DataFrame(control_table)
        print(control_table.to_string(float_format=lambda v: f"{v:.3f}"))

# %%

def inject_b_only_feature(
    x: t.Tensor, direction: t.Tensor, size: float, rate: float, generator: t.Generator
) -> tuple[t.Tensor, t.Tensor]:
    """Add amplitude * size * unit(direction) to model B at a fraction `rate` of tokens. Returns (x_new, amplitude)."""
    n = x.shape[0]
    amplitude = utils.on_off_amplitude(n, rate, generator)
    unit = F.normalize(direction.float(), dim=0).to(x.device)
    injected = x.clone()
    injected[:, 1] = (x[:, 1].float() + amplitude.to(x.device)[:, None] * size * unit).to(x.dtype)
    return injected, amplitude


if MAIN:
    tests.test_inject_b_only_feature(inject_b_only_feature)

# %%

SEEDS = (0, 1, 2)

if MAIN:
    if RUN_REAL:
        typical_norm = x_real_train[:, 0].float().norm(dim=-1).mean().item()
        planted_directions = [t.randn(x_real_train.shape[-1], generator=t.Generator().manual_seed(65 + seed)) for seed in SEEDS]
        few = x_real_heldout[:SEQ_LEN]
        few_planted, few_amplitude = inject_b_only_feature(few, planted_directions[0], 0.1 * typical_norm, 0.1, t.Generator().manual_seed(2))
        before, after = ((x[:, 1].float() - x[:, 0].float()).norm(dim=-1) / typical_norm for x in (few, few_planted))
        first = int((few_amplitude > 0).nonzero()[0])
        print("token          amplitude   |a_B - a_A| before   after   (in units of a typical activation's norm)")
        for i in range(max(0, first - 4), max(0, first - 4) + 10):
            print(f"{tokenizer.decode(heldout_tokens[i : i + 1])!r:14} {few_amplitude[i]:9.2f} {before[i]:20.3f} {after[i]:7.3f}")

# %%

def choose_and_score(
    scores_train: t.Tensor, amp_train: t.Tensor, scores_heldout: t.Tensor, amp_heldout: t.Tensor
) -> tuple[int, float]:
    """Choose a column of scores, shape (n_tokens, n_candidates), on training tokens; return it and its held-out |correlation|."""
    chosen, _ = match_planted_features(scores_train, amp_train[:, None].to(scores_train.device))
    index = int(chosen[0])
    truth = amp_heldout[:, None].to(scores_heldout.device)
    return index, paired_correlation(scores_heldout[:, [index]], truth, t.tensor([0])).item()


if MAIN:
    tests.test_choose_and_score(choose_and_score)

# %%

@t.no_grad()
def difference_directions(x: t.Tensor) -> t.Tensor:
    """Principal directions of a_B - a_A as rows, largest variance first: shape (d_model, d_model), float32."""
    difference = x[:, 1].float() - x[:, 0].float()
    difference = difference - difference.mean(dim=0)
    _, eigenvectors = t.linalg.eigh(difference.T @ difference / len(difference))
    return eigenvectors.flip(1).T


if MAIN:
    tests.test_difference_directions(difference_directions)

# %%

N_MATCH = 32768  # training tokens used to pick a latent or a direction
MIN_FIRES = 50  # a latent that fires on fewer tokens than this isn't scored


@t.no_grad()
def encode_tokens(model: Crosscoder, x: t.Tensor, batch_size: int = 8192) -> t.Tensor:
    """Latent amplitudes of every token in x, shape (n, n_latents), in eval mode."""
    model.eval()
    z = t.cat([model.encode(x[i : i + batch_size].float()) for i in range(0, len(x), batch_size)])
    model.train()
    return z


def calibration_point(
    x_train: t.Tensor, x_heldout: t.Tensor, direction: t.Tensor, size: float, rate: float, train: Callable, seed: int = 0
) -> dict:
    """Plant a B-only feature, train a crosscoder on it, and score the crosscoder and the difference directions."""
    planted_train, amp_train = inject_b_only_feature(x_train, direction, size, rate, t.Generator().manual_seed(2 * seed + 1))
    planted_heldout, amp_heldout = inject_b_only_feature(x_heldout, direction, size, rate, t.Generator().manual_seed(2 * seed + 2))
    amp_train = amp_train[:N_MATCH]
    model, _ = train(planted_train, planted_heldout)
    z_train, z_heldout = encode_tokens(model, planted_train[:N_MATCH]), encode_tokens(model, planted_heldout)
    ratio = decoder_norm_ratio(model)
    live = (z_train > 0).sum(dim=0) >= MIN_FIRES
    latent = highest = -1
    best_latent = highest_ratio = math.nan
    if live.any():
        latent, best_latent = choose_and_score(z_train, amp_train, z_heldout, amp_heldout)
        highest = int(ratio.masked_fill(~live, -1.0).argmax())
        _, highest_ratio = choose_and_score(z_train[:, [highest]], amp_train, z_heldout[:, [highest]], amp_heldout)

    directions = difference_directions(planted_train)
    scores_train, scores_heldout = (
        (x[:, 1].float() - x[:, 0].float()) @ directions.T for x in (planted_train[:N_MATCH], planted_heldout)
    )
    _, top_direction = choose_and_score(scores_train[:, :1], amp_train, scores_heldout[:, :1], amp_heldout)
    direction_index, best_direction = choose_and_score(scores_train, amp_train, scores_heldout, amp_heldout)
    return {
        "highest-ratio latent": highest_ratio,
        "best latent": best_latent,
        "top direction": top_direction,
        "best direction": best_direction,
        "blind index": highest,
        "latent": latent,
        "direction index": direction_index,
        "ratio": ratio[latent].item() if latent >= 0 else math.nan,
        "model": model,
    }


if MAIN:
    tests.test_calibration_point(calibration_point)

# %%

STRENGTHS = {"two identical models": (0.1, 0.125, 0.2), "base vs chat": (0.1, 0.125, 0.2)}
INJECT_RATE = 0.1

if MAIN:
    if RUN_REAL:
        settings = {"two identical models": (x_same_train, x_same_heldout), "base vs chat": (x_real_train, x_real_heldout)}
        points = []
        began = time.time()
        for setting, (setting_train, setting_heldout) in settings.items():
            for strength in STRENGTHS[setting]:
                for seed in SEEDS:
                    train = lambda a, b, seed=seed: train_real("l1", a, b, seed=seed)  # noqa: E731
                    point = calibration_point(
                        setting_train, setting_heldout, planted_directions[seed], strength * typical_norm, INJECT_RATE, train, seed
                    )
                    points.append({"setting": setting, "strength": strength, "seed": seed} | point)
                    if strength not in (0.1, 0.2) or seed != 0:
                        points[-1]["model"] = None  # keep two trained models per setting for later
        points = pd.DataFrame(points)
        METHODS = ["highest-ratio latent", "best latent", "top direction", "best direction"]
        summary = points.groupby(["setting", "strength"])[["ratio"] + METHODS]
        print(f"{len(points)} crosscoders in {(time.time() - began) / 60:.1f} min. Held-out |correlation|, mean over seeds:")
        table = summary.mean()
        table["highest-ratio min"], table["highest-ratio max"] = (f()["highest-ratio latent"] for f in (summary.min, summary.max))
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))
        print("\nwho won in each run:")
        winners = points[["setting", "strength", "seed", "blind index", "latent", "direction index", "ratio"]]
        print(winners.assign(same=points["blind index"] == points["latent"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# %%

def top_direction_run(
    x_train: t.Tensor, x_heldout: t.Tensor, strength: float, rate: float, seed: int = 0, random_probe: bool = False
) -> float:
    """Held-out correlation of the top difference direction with a planted feature. No crosscoder is trained.

    random_probe: project the difference on a random direction instead, as a control.
    """
    plant = lambda x, mask_seed: inject_b_only_feature(  # noqa: E731
        x, planted_directions[seed], strength * typical_norm, rate, t.Generator().manual_seed(mask_seed)
    )
    (planted_train, amp_train), (planted_heldout, amp_heldout) = plant(x_train, 2 * seed + 1), plant(x_heldout, 2 * seed + 2)
    if random_probe:
        top = F.normalize(t.randn(x_train.shape[-1], generator=t.Generator().manual_seed(500 + seed)), dim=0).to(x_train.device)
    else:
        top = difference_directions(planted_train)[0]
    project = lambda x: ((x[:, 1].float() - x[:, 0].float()) @ top)[:, None]  # noqa: E731
    return choose_and_score(project(planted_train), amp_train, project(planted_heldout), amp_heldout)[1]


if MAIN:
    if RUN_REAL:
        random_scores = {}
        for setting, (setting_train, setting_heldout) in settings.items():
            for strength in STRENGTHS[setting]:
                scores = [top_direction_run(setting_train, setting_heldout, strength, INJECT_RATE, seed, random_probe=True) for seed in SEEDS]
                random_scores[setting, strength] = sum(scores) / len(scores)
                print(f"{setting}, strength {strength}: random direction", [round(score, 3) for score in scores])

# %%

def live_ratios(row: pd.Series) -> t.Tensor:
    """Ratios of the latents of one planted run that fire on enough held-out tokens, by the rule used for the unplanted crosscoder."""
    heldout, _ = planted_heldout_tokens(row)
    fires = (encode_tokens(row["model"], heldout) > 0).sum(dim=0)
    return decoder_norm_ratio(row["model"])[fires >= 5].cpu()


def planted_heldout_tokens(row: pd.Series) -> tuple[t.Tensor, t.Tensor]:
    """The planted held-out activations and amplitudes that one run was scored on."""
    seed = int(row["seed"])
    generator = t.Generator().manual_seed(2 * seed + 2)
    size = row["strength"] * typical_norm
    return inject_b_only_feature(settings[row["setting"]][1], planted_directions[seed], size, INJECT_RATE, generator)


if MAIN:
    if RUN_REAL:
        STYLE = {
            "highest-ratio latent": ("#2a6f97", "-", 2.5, "crosscoder, blind: highest-ratio latent"),
            "best latent": ("#2a6f97", ":", 1.5, "crosscoder, informed: best latent"),
            "top direction": ("#c1666b", "-", 2.5, "difference, blind: top direction"),
            "best direction": ("#c1666b", ":", 1.5, "difference, informed: best direction"),
        }
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
        for ax, setting in zip(axes, settings):
            rows = points[points["setting"] == setting]
            for method, (colour, line, width, label) in STYLE.items():
                mean = rows.groupby("strength")[method].mean()
                ax.plot(mean.index, mean.values, line, color=colour, lw=width, label=label)
            ax.plot(STRENGTHS[setting], [random_scores[setting, v] for v in STRENGTHS[setting]], "--", color="#9aa5b1", lw=2, label="control: random direction")
            ax.plot(rows["strength"], rows["highest-ratio latent"], "o", color="#2a6f97", alpha=0.5, ms=6)
            ax.set(
                xlabel="planted strength (fraction of a typical activation's norm)",
                ylabel="held-out |correlation| with the plant",
                ylim=(-0.03, 1.05),
                title={"two identical models": "Two identical models", "base vs chat": "Base vs chat, planted on the chat side"}[setting],
            )
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncols=5, loc="outside lower center")
        bins = [i / 50 for i in range(51)]
        axes[2].hist(l1_ratio[l1_alive].numpy(), bins=bins, color="#9aa5b1", label="nothing planted")
        for strength, colour in [(0.1, "#e0a458"), (0.2, "#2a6f97")]:
            planted_row = points[(points["setting"] == "base vs chat") & (points["strength"] == strength) & (points["seed"] == 0)].iloc[0]
            axes[2].hist(live_ratios(planted_row).numpy(), bins=bins, histtype="step", lw=2, color=colour, label=f"planted at strength {strength}")
        axes[2].annotate(
            "the latent that\ntracks the plant", (planted_row["ratio"], 1.1), (0.7, 30), fontsize=9, arrowprops={"arrowstyle": "->"}
        )
        axes[2].set(yscale="log", xlabel="decoder-norm ratio", ylabel="latents (log scale)", title="What you would see in practice")
        axes[2].legend(frameon=False, fontsize=8, loc="upper right")
        fig.savefig(assets_dir / "crosscoder_injection_calibration.png", dpi=160, bbox_inches="tight")
        plt.show()

# %%

if MAIN:
    if RUN_REAL:
        for strength in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5):
            scores = [top_direction_run(x_real_train, x_real_heldout, strength, INJECT_RATE, seed) for seed in SEEDS]
            print(f"base vs chat, strength {strength}: top direction", [round(score, 3) for score in scores])

# %%

if MAIN:
    if RUN_REAL:
        INIT_STRENGTHS = (0.125,)
        shared_points = []
        for strength in INIT_STRENGTHS:
            for seed in SEEDS:
                train = lambda a, b, seed=seed: train_real("l1", a, b, seed=seed, shared_init=True)  # noqa: E731
                point = calibration_point(
                    x_same_train, x_same_heldout, planted_directions[seed], strength * typical_norm, INJECT_RATE, train, seed
                )
                shared_points.append({"start": "shared", "strength": strength, "seed": seed} | point)
        independent = points[(points["setting"] == "two identical models") & points["strength"].isin(INIT_STRENGTHS)]
        starts = pd.concat([independent.assign(start="independent"), pd.DataFrame(shared_points)])
        print(
            starts.pivot(index=["strength", "seed"], columns="start", values=["best latent", "ratio"])
            .to_string(float_format=lambda v: f"{v:.3f}")
        )
        del shared_points

# %%

def latent_scaling(x: t.Tensor, reconstruction: t.Tensor, z: t.Tensor, decoders: t.Tensor) -> dict[str, t.Tensor]:
    """Least-squares scales of z_i * d_chat_i against the activation, own part, other latents and error of each model."""
    direction = decoders[1]  # (k, d_model): every model is fitted against the chat direction
    denominator = (z.pow(2).sum(dim=0) * direction.pow(2).sum(dim=-1)).clamp_min(1e-12)

    def scale(projection: t.Tensor) -> t.Tensor:  # projection[n, m, i] = <y_n for model m, d_i>
        return t.einsum("nmk,nk->mk", projection, z) / denominator

    project = lambda y: t.einsum("nmd,kd->nmk", y, direction)  # noqa: E731
    own = z[:, None, :] * t.einsum("mkd,kd->mk", decoders, direction)[None]  # <z_i d^m_i, d_i>
    return {
        "beta_act": scale(project(x)),
        "beta_own": scale(own),
        "beta_others": scale(project(reconstruction) - own),
        "beta_err": scale(project(x - reconstruction)),
    }


if MAIN:
    tests.test_latent_scaling(latent_scaling)

# %%

N_LEANING = 40  # how many of the most chat-leaning latents we examine


@t.no_grad()
def direction_shares(
    model: Crosscoder, x: t.Tensor, latents: t.Tensor, min_fires: int = MIN_FIRES
) -> dict[str, t.Tensor]:
    """What the base model has along each latent's chat direction, as shares of what the chat model has there.

    total = own + others + error. A latent that fires fewer than `min_fires` times in x gets nan: there is too little to fit.
    """
    x = x.float()
    z, reconstruction = model(x)
    latents = latents.to(x.device)
    scaling = latent_scaling(x - model.b_dec, reconstruction - model.b_dec, z[:, latents], model.decoder[:, latents])
    fires = (z[:, latents] > 0).sum(dim=0)
    chat_total = scaling["beta_act"][1]
    supported = (fires >= min_fires) & (chat_total > 1e-3)
    names = {"total": "beta_act", "own": "beta_own", "others": "beta_others", "error": "beta_err"}
    shares = {name: t.where(supported, scaling[key][0] / chat_total, t.nan).cpu() for name, key in names.items()}
    return {"fires": fires.cpu()} | shares


def most_chat_leaning(ratio: t.Tensor, alive: t.Tensor, n: int = N_LEANING) -> t.Tensor:
    """The `n` live latents with the highest decoder-norm ratio."""
    return t.where(alive, ratio, t.full_like(ratio, -1.0)).topk(n).indices


if MAIN:
    if RUN_REAL:
        share_table, chat_shares = {}, None
        for name, (model, report) in runs.items():
            leaning = most_chat_leaning(decoder_norm_ratio(model).cpu(), alive_latents(report, n_heldout_tokens))
            shares = direction_shares(model, x_real_heldout if name == "base vs chat" else x_same_heldout, leaning)
            scored = ~shares["total"].isnan()
            share_table[name] = {f"median {part}": shares[part][scored].median().item() for part in ("total", "own", "others", "error")}
            share_table[name] |= {
                "scored latents": int(scored.sum()),
                "others larger than own": int((shares["others"] > shares["own"])[scored].sum()),
                "total below 0.5": int((shares["total"] < 0.5)[scored].sum()),
            }
            if name == "base vs chat":
                chat_shares, chat_leaning = shares, leaning
        print(f"the {N_LEANING} most chat-leaning latents of each crosscoder:")
        print(pd.DataFrame(share_table).to_string(float_format=lambda v: f"{v:.2f}"))
        # the planted feature at strength 0.2, seed 0: a known chat-only answer in each setting
        for _, row in points[points["model"].notna() & (points["strength"] == 0.2)].iterrows():
            heldout, _ = planted_heldout_tokens(row)
            planted = direction_shares(row["model"], heldout, t.tensor([row["latent"]]))
            print(
                f"planted at {row['strength']}, {row['setting']} (ratio {row['ratio']:.3f}):",
                {name: round(value.item(), 2) for name, value in planted.items()},
            )

# %%

if MAIN:
    if RUN_REAL:
        which = 0  # change this: 0 is the most chat-leaning latent
        latent = int(chat_leaning[which])
        z_latent = encode_tokens(l1_model, x_real_heldout)[:, latent].cpu()
        top = z_latent.topk(8)
        print(
            f"latent {latent}: decoder-norm ratio {l1_ratio[latent]:.3f}, base model has {chat_shares['total'][which]:.2f} of its "
            f"direction, fires on {100 * (z_latent > 0).float().mean():.2f}% of held-out tokens"
        )
        for value, position in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {value:6.2f}  ...{tokenizer.decode(heldout_tokens[max(0, position - 8) : position + 1])!r}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # "a" to "e"
    "Q5": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("e", points=3),
        "Q5": Interval("a", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def toy_run(noise_std: float = 0.005, topic_gain_b: float = 1.0, seed: int = 0) -> dict[str, float]:
    """One toy run: the topic latent's ratio, and what the B-only latent predicts and tracks."""
    quiz_pair = make_planted_pair(noise_std=noise_std, topic_gain_b=topic_gain_b)
    train_idx, heldout_idx, labels = quiz_pair.train_idx, quiz_pair.heldout_idx, quiz_pair.labels
    quiz_model = Crosscoder(d_model=12, n_latents=6, seed=seed)
    train_crosscoder(quiz_model, quiz_pair.activations[train_idx], l1_coef=0.05, steps=1500, lr=3e-3)
    with t.no_grad():
        z, _ = quiz_model(quiz_pair.activations)
    quiz_matched, _ = match_planted_features(z[train_idx], quiz_pair.true_latents[train_idx])
    quiz_ratio = decoder_norm_ratio(quiz_model)
    b_latent, b_amplitude = int(quiz_matched[3]), quiz_pair.true_latents[:, 3]
    # what the readout sees of the noise alone: the behaviour difference minus the one the planted features cause
    clean = t.einsum("nf,mfd->nmd", quiz_pair.true_latents, quiz_pair.decoders)
    noise = quiz_pair.deltas - behaviour_difference(clean, quiz_pair.readout)
    auc = lambda score: utils.oriented_auc(score[train_idx], labels[train_idx], score[heldout_idx], labels[heldout_idx])  # noqa: E731
    return {
        "ratio of the topic latent": quiz_ratio[quiz_matched[0]].item(),
        "auc": auc(z[:, b_latent]),
        "latents of A-only and B-only": quiz_matched[2:].tolist(),
        "ratio of the B-only latent": quiz_ratio[b_latent].item(),
        "correlation with B amplitude": t.corrcoef(t.stack([z[heldout_idx, b_latent], b_amplitude[heldout_idx]]))[0, 1].item(),
        "auc of B amplitude": auc(b_amplitude),
        "auc of noise": auc(noise),
    }


def planted_run(strength: float, rate: float, seed: int = 0) -> dict[str, float]:
    """One calibration point on the two identical models, without the trained model."""
    train = lambda a, b: train_real("l1", a, b, seed=seed)  # noqa: E731
    point = calibration_point(x_same_train, x_same_heldout, planted_directions[seed], strength * typical_norm, rate, train, seed)
    gc.collect(), t.cuda.empty_cache()
    return {name: value for name, value in point.items() if name != "model"}


EDGES_Q1 = [0.1, 0.3, 0.45, 0.6]  # decoder-norm ratio of the topic latent
EDGES_Q2 = [0.55, 0.62, 0.92, 0.97]  # held-out AUC
EDGES_Q3 = [0.55, 0.65, 0.75, 0.97]  # decoder-norm ratio
EDGES_Q5 = [0.55, 0.65, 0.75, 0.97]  # decoder-norm ratio
EDGES_Q4 = [0.05, 0.3, 0.6, 0.9]  # held-out correlation

if MAIN:
    q1_run = toy_run(topic_gain_b=3.0)
    q1_seeds = [toy_run(topic_gain_b=3.0, seed=s)["ratio of the topic latent"] for s in range(4)]
    q2_run = toy_run(noise_std=1.0)
    q2_seeds = [toy_run(noise_std=1.0, seed=s)["auc"] for s in range(4)]
    print(f"Q1: ratio of the topic latent {q1_run['ratio of the topic latent']:.3f}; seeds 0 to 3: {[round(v, 3) for v in q1_seeds]}")
    print(f"Q2: B-only latent held-out AUC {q2_run['auc']:.3f}; seeds 0 to 3: {[round(v, 3) for v in q2_seeds]}")
    print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in q2_run.items() if k not in ("auc", "ratio of the topic latent")})
    assert letter(q1_run["ratio of the topic latent"], EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2_run["auc"], EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    if RUN_REAL:
        q3_runs = [planted_run(0.4, 0.01, seed) for seed in SEEDS]
        q4_runs = [top_direction_run(x_real_train, x_real_heldout, 0.2, 0.4, seed) for seed in SEEDS]
        q5_runs = [planted_run(0.2, 0.01, seed) for seed in SEEDS]
        frequent_runs = [planted_run(0.1, 0.4, seed) for seed in SEEDS]  # not a question: its three seeds disagree
        for name, runs_ in [
            ("Q3: strength 0.4 on 1% of tokens", q3_runs),
            ("Q5: strength 0.2 on 1% of tokens", q5_runs),
            ("not asked: strength 0.1 on 40% of tokens", frequent_runs),
        ]:
            for seed, run in enumerate(runs_):
                print(f"{name}, seed {seed}: correlation {run['best latent']:.3f}, ratio {run['ratio']:.3f}")
        print("Q4: held-out correlation of the top difference direction, seeds 0 to 2:", [round(v, 3) for v in q4_runs])
        # every seed has to agree with the key, not only the first
        assert {letter(run["ratio"], EDGES_Q3) for run in q3_runs} == {quiz.questions["Q3"].key}, "Q3 key has drifted"
        assert {letter(v, EDGES_Q4) for v in q4_runs} == {quiz.questions["Q4"].key}, "Q4 key has drifted"
        assert {letter(run["ratio"], EDGES_Q5) for run in q5_runs} == {quiz.questions["Q5"].key}, "Q5 key has drifted"
        print("The written key matches these runs.")

        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        axes[0, 0].bar([f"seed {s}" for s in range(4)], q1_seeds, color="#2a6f97")
        axes[0, 0].axhline(0.5, color="black", ls=":", lw=1)
        axes[0, 0].set(ylabel="decoder-norm ratio of the topic latent", ylim=(0, 1), title="Q1: model B writes the topic 3x louder")
        aucs = {"B-only latent": q2_run["auc"], "true B amplitude": q2_run["auc of B amplitude"], "noise alone": q2_run["auc of noise"]}
        axes[0, 1].bar(list(aucs), list(aucs.values()), color=["#2a6f97", "#9aa5b1", "#c1666b"])
        axes[0, 1].axhline(0.5, color="black", ls=":", lw=1)
        axes[0, 1].set(ylabel="held-out AUC for the behaviour label", ylim=(0.4, 1), title="Q2: what predicts the label at noise 1.0")
        lesson_top = points[(points["setting"] == "base vs chat") & (points["strength"] == 0.2)]["top direction"]
        axes[0, 2].plot(["10% (lesson)"] * 3, lesson_top, "o", color="#9aa5b1", ms=9, alpha=0.7)
        axes[0, 2].plot(["40% (Q4)"] * 3, q4_runs, "o", color="#c1666b", ms=9, alpha=0.7)
        axes[0, 2].set(xlabel="tokens that carry the feature", ylabel="held-out correlation of the top direction", ylim=(-0.03, 1.05), xlim=(-0.5, 1.5), title="Q4: the cheap rival on the real pair")
        lesson = points[points["setting"] == "two identical models"]
        for ax, column, label in [(axes[1, 0], "best latent", "held-out correlation of the best latent"), (axes[1, 1], "ratio", "decoder-norm ratio of the best latent")]:
            ax.plot(INJECT_RATE * lesson["strength"] ** 2, lesson[column], "o", color="#2a6f97", alpha=0.6, label="lesson, 10% of tokens")
            ax.plot([0.01 * 0.4**2 * 1.12] * 3, [run[column] for run in q3_runs], "s", color="#e0a458", ms=8, alpha=0.7, label="Q3: strength 0.4 on 1%")
            ax.plot([0.01 * 0.2**2] * 3, [run[column] for run in q5_runs], "D", color="#c1666b", ms=8, alpha=0.7, label="Q5: strength 0.2 on 1%")
            ax.plot([0.4 * 0.1**2 * 1.12] * 3, [run[column] for run in frequent_runs], "^", color="black", ms=8, alpha=0.6, label="not asked: strength 0.1 on 40%")
            ax.set(xscale="log", xlabel="rate x strength$^2$", ylabel=label)
            ax.set_xticks([4e-4, 1e-3, 1.6e-3, 4e-3], ["0.0004", "0.001", "0.0016", "0.004"])
            ax.minorticks_off()
        axes[1, 0].set(ylim=(-0.03, 1.05), title="Is the feature tracked at all?")
        axes[1, 0].legend(frameon=False, fontsize=8, loc="center left")
        axes[1, 1].set(ylim=(0.45, 1.03), title="Q3 and Q5 ask for the ratio")
        axes[1, 2].axis("off")
        fig.savefig(assets_dir / "crosscoder_quiz_runs.png", dpi=160, bbox_inches="tight")
        plt.show()

# %%
