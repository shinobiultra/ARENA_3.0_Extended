# %%


from __future__ import annotations

MAIN = __name__ == "__main__"

import gc
import sys
import time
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

def make_planted_pair(
    *, n_examples: int = 1024, d_model: int = 12, seed: int = 6404, noise_std: float = 0.005
) -> utils.PlantedPair:
    """Four planted features (two shared, one A-only, one B-only) decoded into two models."""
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
    labels = t.rand(n_examples, generator=generator) < 0.5
    true_latents[labels, 3] += 1.1 + 0.4 * t.rand(int(labels.sum()), generator=generator)
    true_latents[~labels, 2] += 0.8 + 0.3 * t.rand(int((~labels).sum()), generator=generator)

    activations = planted_activations(true_latents, decoders, noise_std, generator)
    deltas = (
        1.6 * true_latents[:, 3]
        - 0.75 * true_latents[:, 2]
        + 0.12 * true_latents[:, 1]
        + 0.02 * t.randn(n_examples, generator=generator)
    )
    technical = ("debugger", "compiler", "tensor", "kernel", "API", "cache")
    everyday = ("garden", "recipe", "train", "letter", "market", "piano")
    prompts = tuple(
        f"The {(technical if flag else everyday)[i % 6]} example number {i:04d}"
        for i, flag in enumerate(labels.tolist())
    )
    permutation = t.randperm(n_examples, generator=t.Generator().manual_seed(99))
    n_train = int(0.75 * n_examples)
    return utils.PlantedPair(
        activations=activations,
        true_latents=true_latents,
        decoders=decoders,
        owners=("shared", "shared", "model_a", "model_b"),
        labels=labels,
        deltas=deltas,
        prompts=prompts,
        train_idx=permutation[:n_train],
        heldout_idx=permutation[n_train:],
    )


if MAIN:
    pair = make_planted_pair()
    x_train, x_heldout = pair.activations[pair.train_idx], pair.activations[pair.heldout_idx]
    print(
        f"activations {tuple(pair.activations.shape)} = (examples, models, d_model); {len(pair.train_idx)} train, "
        f"{len(pair.heldout_idx)} held out"
    )
    print(
        "share of examples with each planted feature on:",
        (pair.true_latents > 0).float().mean(0).round(decimals=2).tolist(),
    )
    print(
        "cosine of each shared feature's decoder in A and in B:",
        F.cosine_similarity(pair.decoders[0, :2], pair.decoders[1, :2], dim=-1).round(decimals=3).tolist(),
    )

# %%

class Crosscoder(nn.Module):
    """A sparse dictionary with one set of latents and one decoder per model."""

    def __init__(self, d_model: int, n_latents: int, *, seed: int = 0):
        super().__init__()
        generator = t.Generator().manual_seed(seed)
        decoder = t.randn(2, n_latents, d_model, generator=generator)
        decoder = 0.5 * decoder / decoder.norm(dim=-1, keepdim=True)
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
    seed: int = 0,
    log_every: int = 0,
) -> list[dict[str, float]]:
    """Train `model` on activations x of shape (n, 2, d_model); returns a log of the loss every `log_every` steps."""
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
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

if MAIN:
    with t.no_grad():
        z_heldout, _ = toy_model(x_heldout)
    matched, correlation = match_planted_features(z_heldout, pair.true_latents[pair.heldout_idx])
    feature_names = ["shared topic", "shared syntax", "A only", "B only"]
    toy_table = pd.DataFrame(
        {
            "planted feature": feature_names,
            "true owner": pair.owners,
            "matched latent": matched.tolist(),
            "|correlation|": correlation.round(decimals=3).tolist(),
            "decoder-norm ratio": toy_ratio[matched].round(decimals=2).tolist(),
            "owner from ratio": [ownership(toy_ratio)[j] for j in matched.tolist()],
        }
    )
    display(toy_table)
    toy_ownership_accuracy = (toy_table["true owner"] == toy_table["owner from ratio"]).mean()
    print(f"ownership accuracy from decoder norms: {toy_ownership_accuracy:.2f}")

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

if MAIN:
    labels_heldout = pair.labels[pair.heldout_idx]
    target_latent = int(matched[3])
    target_scores = z_heldout[:, target_latent]
    shuffled = labels_heldout[t.randperm(len(labels_heldout), generator=t.Generator().manual_seed(12))]
    delta_train = x_train[:, 1] - x_train[:, 0]
    _, _, delta_directions = t.linalg.svd(delta_train - delta_train.mean(0), full_matrices=False)
    svd_scores = (x_heldout[:, 1] - x_heldout[:, 0]) @ delta_directions[0]
    with t.no_grad():
        crosscoder_mse = (toy_model(x_heldout)[1] - x_heldout).pow(2).mean().item()
    svd_mse = svd_reconstruction_mse(x_train, x_heldout, rank=4)
    flat_train = x_train.flatten(1)
    _, _, svd_components = t.linalg.svd(flat_train - flat_train.mean(0), full_matrices=False)
    svd_ratios = [(v[12:].norm() / (v[:12].norm() + v[12:].norm())).item() for v in svd_components[:4]]
    baseline_table = pd.DataFrame(
        [
            {
                "method": "crosscoder: B-only latent",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.signed_auc(target_scores, labels_heldout),
                "reads off an owner": f"yes: ratio {toy_ratio[target_latent]:.2f}",
            },
            {
                "method": "SVD: top direction of the model difference",
                "held-out MSE": svd_mse,
                "behaviour AUC": utils.signed_auc(svd_scores, labels_heldout),
                "reads off an owner": "no: its ratios are " + ", ".join(f"{r:.2f}" for r in svd_ratios),
            },
            {
                "method": "control: crosscoder latent, shuffled labels",
                "held-out MSE": crosscoder_mse,
                "behaviour AUC": utils.signed_auc(target_scores, shuffled),
                "reads off an owner": "-",
            },
            {
                "method": "control: reconstruct with zeros",
                "held-out MSE": x_heldout.pow(2).mean().item(),
                "behaviour AUC": 0.5,
                "reads off an owner": "-",
            },
        ]
    )
    display(baseline_table.style.format({"held-out MSE": "{:.2e}", "behaviour AUC": "{:.3f}"}))

# %%

def behaviour_readout(reconstruction: t.Tensor) -> t.Tensor:
    """The planted behaviour difference of a reconstruction: model B along its feature minus model A along its own."""
    return reconstruction[:, 1] @ pair.decoders[1, 3] - reconstruction[:, 0] @ pair.decoders[0, 3]


if MAIN:
    with t.no_grad():
        z_all, reconstruction_all = toy_model(x_heldout)
    own = toy_model.decoder[:, target_latent].detach()  # (2, d_model)
    generator = t.Generator().manual_seed(111)
    random_dir = t.randn(own.shape, generator=generator)
    random_dir = random_dir * own.norm() / random_dir.norm()
    orthogonal = random_dir - (random_dir.flatten() @ own.flatten()) / own.pow(2).sum() * own
    orthogonal = orthogonal * own.norm() / orthogonal.norm()
    positives = labels_heldout
    effects = {"nothing removed": reconstruction_all}
    for name, direction in [
        ("B-only latent", own),
        ("random direction, same norm", random_dir),
        ("orthogonal direction, same norm", orthogonal),
    ]:
        effects[name] = remove_latent(reconstruction_all, z_all[:, target_latent], direction)
    mean_delta = {name: behaviour_readout(rec)[positives].abs().mean().item() for name, rec in effects.items()}
    drop = {name: mean_delta["nothing removed"] - value for name, value in mean_delta.items()}
    display(pd.DataFrame({"mean |behaviour difference|": mean_delta, "drop": drop}).style.format("{:.3f}"))

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    names = list(mean_delta)
    ax.bar(names, [mean_delta[n] for n in names], color=["#9aa5b1", "#2a6f97", "#c1666b", "#c1666b"])
    ax.set(
        ylabel="mean |behaviour difference|, high-difference examples",
        title="Removing the B-only latent removes the difference; controls don't",
    )
    ax.tick_params(axis="x", rotation=15)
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
    try_matched, try_corr = match_planted_features(try_z, try_pair.true_latents[try_pair.heldout_idx])
    try_ratio = decoder_norm_ratio(try_model)
    try_auc = utils.signed_auc(try_z[:, int(try_matched[3])], try_pair.labels[try_pair.heldout_idx])
    print("ratios of all latents:", [round(r, 2) for r in try_ratio.tolist()])
    print(
        "ratio of the latent matched to each planted feature:",
        [round(try_ratio[j].item(), 2) for j in try_matched.tolist()],
    )
    print(f"lowest matched |correlation| {try_corr.min():.3f}, B-only latent AUC {try_auc:.3f}")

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
        layer_acts = {layer: paired_activations(base_model, chat_model, token_rows, layer) for layer in (6, 12, 18)}
        prepared = {layer: prepare_pair(acts) for layer, acts in layer_acts.items()}
        del base_model, chat_model, layer_acts
        gc.collect(), t.cuda.empty_cache()
        x_real_train, x_real_heldout, _ = prepared[LAYER]
        print(
            f"layer {LAYER}: {len(x_real_train):,} training and {len(x_real_heldout):,} held-out token positions, "
            f"d_model {x_real_train.shape[-1]}"
        )

# %%

WIDTH, STEPS, BATCH = 8192, 2000, 4096
L1_COEF = 1.5  # the L1 coefficient every L1 run below starts from


def train_real(
    kind: str, x_train: t.Tensor, x_heldout: t.Tensor, *, l1_coef: float = L1_COEF, k: int = 32, seed: int = 0
):
    """Train a crosscoder of the given kind ("l1" or "batchtopk") and report its held-out quality."""
    t.manual_seed(seed)
    if kind == "l1":
        model = Crosscoder(x_train.shape[-1], WIDTH, seed=seed).to(x_train.device)
    else:
        model = BatchTopKCrosscoder(x_train.shape[-1], WIDTH, k=k, seed=seed).to(x_train.device)
        l1_coef = 0.0
    start = time.time()
    train_crosscoder(model, x_train, l1_coef=l1_coef, steps=STEPS, lr=1e-3, batch_size=BATCH, seed=seed)
    report = crosscoder_report(model, x_heldout)
    report["seconds"] = time.time() - start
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
        l1_ratio = decoder_norm_ratio(l1_model).cpu()
        l1_alive = alive_latents(l1_report, n_heldout_tokens)
        print("L1 crosscoder, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(l1_ratio, l1_alive).items()})

# %%

class BatchTopKCrosscoder(Crosscoder):
    """A crosscoder whose latents are the k largest activations per token on average, as in 6.1 (no L1 needed).

    While training it keeps the k * batch largest of the batch's activations; it also tracks a running threshold so that
    at test time, tokens can be encoded one at a time.
    """

    def __init__(self, d_model: int, n_latents: int, *, k: int, seed: int = 0):
        super().__init__(d_model, n_latents, seed=seed)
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
        k_match = round(l1_report["l0"])
        btk_model, btk_report = train_real("batchtopk", x_real_train, x_real_heldout, k=k_match)
        btk_ratio = decoder_norm_ratio(btk_model).cpu()
        btk_alive = alive_latents(btk_report, n_heldout_tokens)
        print(
            f"BatchTopK crosscoder (k={k_match}): FVU {btk_report['fvu']:.3f}, "
            f"L0 {btk_report['l0']:.1f}, trained in {btk_report['seconds']:.0f} s"
        )
        print("BatchTopK, base vs chat:", {k: round(v, 3) for k, v in ratio_summary(btk_ratio, btk_alive).items()})

# %%

if MAIN:
    if RUN_REAL:
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        control_model, control_report = train_real("l1", x_same_train, x_same_heldout)
        control_ratio = decoder_norm_ratio(control_model).cpu()
        control_alive = alive_latents(control_report, n_heldout_tokens)
        print(f"base against base, L1 crosscoder: FVU {control_report['fvu']:.3f}, L0 {control_report['l0']:.1f}")
        print(
            "L1 control, base vs base:",
            {k: round(v, 3) for k, v in ratio_summary(control_ratio, control_alive).items()},
        )
        del x_same_train, x_same_heldout

# %%

def latent_scaling(x: t.Tensor, reconstruction: t.Tensor, z: t.Tensor, direction: t.Tensor) -> dict[str, t.Tensor]:
    """Least-squares scale of z_i * direction_i against each model's activation (beta_rec) and error (beta_err)."""
    denominator = (z.pow(2).sum(dim=0) * direction.pow(2).sum(dim=-1)).clamp_min(1e-12)

    def scale(target: t.Tensor) -> t.Tensor:
        projection = t.einsum("nmd,kd->nmk", target, direction)  # <a_m, d_i> for every token, model and latent
        return t.einsum("nmk,nk->mk", projection, z) / denominator

    return {"beta_rec": scale(x), "beta_err": scale(x - reconstruction)}


if MAIN:
    tests.test_latent_scaling(latent_scaling)

# %%

N_LEANING = 40  # how many of the most chat-leaning latents we examine


@t.no_grad()
def scale_latents(
    model: Crosscoder, x: t.Tensor, latents: t.Tensor, n_tokens: int = 16384, tau: float = 0.5
) -> dict[str, t.Tensor]:
    """Latent scaling for `latents` on held-out tokens, as ratios to the chat scale, plus an artefact flag."""
    batch = x[:n_tokens].float()
    z, reconstruction = model(batch)
    latents = latents.to(batch.device)
    scaling = latent_scaling(
        batch - model.b_dec, reconstruction - model.b_dec, z[:, latents], model.decoder[1, latents]
    )
    chat_scale = scaling["beta_rec"][1].clamp_min(1e-3)
    rec_ratio = (scaling["beta_rec"][0] / chat_scale).cpu()
    err_ratio = (scaling["beta_err"][0] / chat_scale).cpu()
    return {"rec_ratio": rec_ratio, "err_ratio": err_ratio, "artefact": (rec_ratio > tau) | (err_ratio > tau)}


def most_chat_leaning(ratio: t.Tensor, alive: t.Tensor, n: int = N_LEANING) -> t.Tensor:
    """The `n` live latents with the highest decoder-norm ratio."""
    return t.where(alive, ratio, t.full_like(ratio, -1.0)).topk(n).indices


if MAIN:
    if RUN_REAL:
        leaning = most_chat_leaning(l1_ratio, l1_alive)
        l1_scaling = scale_latents(l1_model, x_real_heldout, leaning)
        n_flagged = int(l1_scaling["artefact"].sum())
        n_shrink = int((l1_scaling["err_ratio"] > 0.5).sum())
        n_decouple = int(((l1_scaling["rec_ratio"] > 0.5) & (l1_scaling["err_ratio"] <= 0.5)).sum())
        print(
            f"the {N_LEANING} most chat-leaning L1 latents (ratios {l1_ratio[leaning].min():.3f} to "
            f"{l1_ratio[leaning].max():.3f}): "
            f"{n_flagged} flagged by latent scaling ({n_shrink} complete shrinkage, {n_decouple} latent decoupling), "
            f"{N_LEANING - n_flagged} survive"
        )
        print(
            f"median base scale as a fraction of the chat scale: activation {l1_scaling['rec_ratio'].median():.2f}, "
            f"error {l1_scaling['err_ratio'].median():.2f}"
        )

# %%

if MAIN:
    if RUN_REAL:
        bins = t.linspace(0.0, 1.0, 201).numpy()
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True, sharex=True)
        panels = [
            ("L1 crosscoder, base vs chat", l1_ratio, l1_alive),
            ("BatchTopK crosscoder, base vs chat", btk_ratio, btk_alive),
            ("L1 crosscoder, base vs base (control)", control_ratio, control_alive),
        ]
        for ax, (title, ratio, alive) in zip(axes, panels):
            ax.axvspan(0.0, 0.1, color="#f2e6c9", lw=0)
            ax.axvspan(0.9, 1.0, color="#f2e6c9", lw=0)
            ax.hist(ratio[alive].numpy(), bins=bins, color="#9aa5b1")
            ax.set(title=title, xlabel="decoder-norm ratio (0 = base only, 1 = chat only)", yscale="log", xlim=(0, 1))
            ax.axvline(0.5, color="black", ls=":")
        flagged = l1_ratio[leaning][l1_scaling["artefact"]]
        kept = l1_ratio[leaning][~l1_scaling["artefact"]]
        axes[0].hist(flagged.numpy(), bins=bins, color="#c1666b", label="most chat-leaning 40: flagged by latent scaling")
        axes[0].hist(kept.numpy(), bins=bins, color="#2a6f97", label="most chat-leaning 40: survive")
        axes[0].text(0.05, 0.5, "model-specific\nlatents would\nsit here", transform=axes[0].get_xaxis_transform(), ha="center",
                     fontsize=8, color="#8a6d1e")
        axes[0].legend(frameon=False, loc="upper left")
        axes[0].set_ylabel("number of live latents (log scale)")
        fig.suptitle(f"Layer {LAYER} of Qwen2.5-0.5B: no crosscoder gives any latent to one model alone", y=1.02)
        fig.savefig(assets_dir / "crosscoder_decoder_norm_ratios.png", dpi=160, bbox_inches="tight")
        plt.show()

# %%

if MAIN:
    if RUN_REAL:
        which = 0  # change this: 0 is the most chat-leaning latent
        latent = int(leaning[which])
        order = t.randperm(len(token_rows), generator=t.Generator().manual_seed(0))
        heldout_rows = token_rows[order][int(0.9 * len(token_rows)) :]
        with t.no_grad():
            z_latent = t.cat(
                [
                    l1_model.encode(x_real_heldout[i : i + 8192].float())[:, latent]
                    for i in range(0, len(x_real_heldout), 8192)
                ]
            ).cpu()
        top = z_latent.topk(8)
        print(
            f"latent {latent}: decoder-norm ratio {l1_ratio[latent]:.3f}, "
            f"flagged by latent scaling: {bool(l1_scaling['artefact'][which])}, "
            f"fires on {100 * (z_latent > 0).float().mean():.2f}% of held-out tokens"
        )
        flat_tokens = heldout_rows[:, 1:].reshape(-1)
        for value, position in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {value:6.2f}  ...{tokenizer.decode(flat_tokens[max(0, position - 8) : position + 1])!r}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "a" to "e"
    "Q4": "",  # for example "layer 18 < layer 6 = layer 12"
    "Q5": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
}

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking

Q4_RUNS = {
    "layer 6": 0.2192,
    "layer 12": 0.2684,
    "layer 18": 0.2602,
}  # held-out FVU at each layer; the key runs check these

# %%

quiz = Quiz(
    {
        "Q1": Interval("e", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("b", points=3),
        "Q4": Ranking.from_values(Q4_RUNS, eps=0.02),
        "Q5": Interval("c", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

def letter(value: float, edges: list[float]) -> str:
    return "abcde"[sum(value >= edge for edge in edges)]


def toy_run(n_latents: int = 6, noise_std: float = 0.005) -> dict[str, float]:
    """One toy run: ownership accuracy from the decoder norms and the B-only latent's held-out AUC."""
    quiz_pair = make_planted_pair(noise_std=noise_std)
    quiz_x = quiz_pair.activations
    quiz_model = Crosscoder(d_model=12, n_latents=n_latents, seed=0)
    train_crosscoder(quiz_model, quiz_x[quiz_pair.train_idx], l1_coef=0.05, steps=1500, lr=3e-3)
    with t.no_grad():
        quiz_z, _ = quiz_model(quiz_x[quiz_pair.heldout_idx])
    quiz_matched, _ = match_planted_features(quiz_z, quiz_pair.true_latents[quiz_pair.heldout_idx])
    quiz_owners = ownership(decoder_norm_ratio(quiz_model))
    accuracy = sum(quiz_owners[j] == o for j, o in zip(quiz_matched.tolist(), quiz_pair.owners)) / 4
    auc = utils.signed_auc(quiz_z[:, int(quiz_matched[3])], quiz_pair.labels[quiz_pair.heldout_idx])
    return {"ownership accuracy": accuracy, "auc": auc}


EDGES_Q1 = [0.125, 0.375, 0.625, 0.875]
EDGES_Q2 = [0.6, 0.7, 0.85, 0.95]
EDGES_Q3 = [0.01, 0.03, 0.05, 0.08]
EDGES_Q5 = [0.005, 0.01, 0.03, 0.05]

if MAIN:
    q1_run = toy_run(n_latents=4)
    q2_run = toy_run(noise_std=1.0)
    print(f"Q1: four latents: ownership accuracy {q1_run['ownership accuracy']:.2f}")
    print(f"Q2: noise 1.0: B-only latent AUC {q2_run['auc']:.3f}")
    assert letter(q1_run["ownership accuracy"], EDGES_Q1) == quiz.questions["Q1"].key, "Q1 key has drifted"
    assert letter(q2_run["auc"], EDGES_Q2) == quiz.questions["Q2"].key, "Q2 key has drifted"
    if RUN_REAL:
        double_model, double_report = train_real("l1", x_real_train, x_real_heldout, l1_coef=2 * L1_COEF)
        q3_summary = ratio_summary(
            decoder_norm_ratio(double_model).cpu(), alive_latents(double_report, n_heldout_tokens)
        )
        q3_width = q3_summary["width of middle 98%"]
        print(
            f"Q3: twice the penalty: FVU {double_report['fvu']:.3f}, L0 {double_report['l0']:.1f}, "
            f"width of middle 98% {q3_width:.4f}"
        )
        assert letter(q3_width, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
        q4_fvu = {"layer 12": l1_report["fvu"]}
        for layer in (6, 18):
            layer_model, layer_report = train_real("l1", prepared[layer][0], prepared[layer][1])
            q4_fvu[f"layer {layer}"] = layer_report["fvu"]
            del layer_model
        gc.collect(), t.cuda.empty_cache()
        for name, fvu in q4_fvu.items():
            print(f"Q4: {name}: held-out FVU {fvu:.4f}")
        assert Ranking.from_values(q4_fvu, eps=0.02).key_text == quiz.questions["Q4"].key_text, "Q4 key has drifted"
        x_same_train, x_same_heldout = (x[:, :1].expand(-1, 2, -1).contiguous() for x in (x_real_train, x_real_heldout))
        strong_model, strong_report = train_real("l1", x_same_train, x_same_heldout, l1_coef=4 * L1_COEF)
        strong_summary = ratio_summary(
            decoder_norm_ratio(strong_model).cpu(), alive_latents(strong_report, n_heldout_tokens)
        )
        q5_width = strong_summary["width of middle 98%"]
        print(
            f"Q5: base against base at 4x the penalty: FVU {strong_report['fvu']:.3f}, "
            f"width of middle 98% {q5_width:.4f}"
        )
        assert letter(q5_width, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
        del x_same_train, x_same_heldout
        print("The written key matches these runs.")

        fig, (ax_q3, ax_q4) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        widths_q35 = {
            "layer 12, L1\n(lesson)": ratio_summary(l1_ratio, l1_alive)["width of middle 98%"],
            "Q3: 2x penalty": q3_width,
            "control\n(lesson)": ratio_summary(control_ratio, control_alive)["width of middle 98%"],
            "Q5: control,\n4x penalty": q5_width,
        }
        ax_q3.bar(list(widths_q35), list(widths_q35.values()), color=["#2a6f97", "#2a6f97", "#9aa5b1", "#9aa5b1"])
        ax_q3.set(ylabel="width of the middle 98% of decoder-norm ratios", title="Q3 and Q5: spread of the ratios")
        ax_q4.bar(list(q4_fvu), list(q4_fvu.values()), color="#2a6f97")
        ax_q4.set(ylabel="held-out FVU", title="Q4: reconstruction quality at three depths")
        fig.savefig(assets_dir / "crosscoder_quiz_runs.png", dpi=160, bbox_inches="tight")
        plt.show()

# %%
