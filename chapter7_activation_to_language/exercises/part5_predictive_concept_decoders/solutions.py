# %%


import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm
from transformer_lens import HookedTransformer

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter7_activation_to_language"
section = "part5_predictive_concept_decoders"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_predictive_concept_decoders.tests as tests
import part5_predictive_concept_decoders.utils as utils

pd.set_option("display.width", 200, "display.max_columns", 20)  # wide tables on one line

MAIN = __name__ == "__main__"

# %%

D_MODEL = 48
N_CONCEPTS = 6  # quiet concepts: they determine behaviour
N_LOUD = 8  # loud features: high variance, no effect on behaviour
N_QUESTIONS = 4
N_ANSWERS = 8
QUESTION_DEPENDS_ON = [[0, 1], [2, 3], [4, 5], [0, 3, 5]]
TRUE_LABELS = [f"c{i}" for i in range(N_CONCEPTS)] + [f"loud{j}" for j in range(N_LOUD)]


@dataclass
class PlantedWorld:
    concept_dirs: Float[Tensor, "n_concepts d_model"]
    loud_dirs: Float[Tensor, "n_loud d_model"]
    W_behaviour: Float[Tensor, "n_questions n_answers n_concepts"]
    b_behaviour: Float[Tensor, "n_questions n_answers"]


def make_planted_world(seed: int = 0) -> PlantedWorld:
    """Random orthonormal concept/loud directions, and a random sparse linear behaviour readout."""
    generator = t.Generator().manual_seed(seed)
    basis, _ = t.linalg.qr(t.randn(D_MODEL, D_MODEL, generator=generator))
    directions = basis[:, : N_CONCEPTS + N_LOUD].T.contiguous()
    W_behaviour = t.zeros(N_QUESTIONS, N_ANSWERS, N_CONCEPTS)
    for q, concepts in enumerate(QUESTION_DEPENDS_ON):
        W_behaviour[q][:, concepts] = 3.0 * t.randn(N_ANSWERS, len(concepts), generator=generator)
    b_behaviour = t.randn(N_QUESTIONS, N_ANSWERS, generator=generator)
    return PlantedWorld(directions[:N_CONCEPTS], directions[N_CONCEPTS:], W_behaviour, b_behaviour)


def sample_planted(
    world: PlantedWorld,
    n: int,
    seed: int,
    p_concept: float = 0.25,
    p_loud: float = 0.5,
    loud_scale: tuple[float, float] = (2.0, 4.0),
    noise: float = 0.05,
) -> tuple[Float[Tensor, "n d_model"], Float[Tensor, "n n_concepts"], Float[Tensor, "n n_loud"]]:
    """Returns (activations, binary concept labels, loud feature magnitudes)."""
    generator = t.Generator().manual_seed(seed)
    concepts = (t.rand(n, N_CONCEPTS, generator=generator) < p_concept).float()
    lo, hi = loud_scale
    loud_on = (t.rand(n, N_LOUD, generator=generator) < p_loud).float()
    loud = loud_on * (lo + (hi - lo) * t.rand(n, N_LOUD, generator=generator))
    acts = concepts @ world.concept_dirs + loud @ world.loud_dirs + noise * t.randn(n, D_MODEL, generator=generator)
    return acts, concepts, loud


def kl(p_log: Tensor, q_log: Tensor) -> float:
    """Mean KL(p || q) between log-prob tensors, summed over the last dimension and averaged over the rest."""
    return (p_log.exp() * (p_log - q_log)).sum(-1).mean().item()

# %%

def planted_behaviour(
    world: PlantedWorld, acts: Float[Tensor, "batch d_model"]
) -> Float[Tensor, "batch n_questions n_answers"]:
    """The planted model's answer log-probs for every question: log_softmax(W[q] @ (U a) + b[q])."""
    concept_proj = acts @ world.concept_dirs.to(acts.device).T  # (batch, n_concepts)
    logits = t.einsum("qvc,bc->bqv", world.W_behaviour.to(acts.device), concept_proj)
    return (logits + world.b_behaviour.to(acts.device)).log_softmax(dim=-1)


if MAIN:
    tests.test_planted_behaviour(planted_behaviour, make_planted_world)

# %%

if MAIN:
    world = make_planted_world(seed=0)
    train_acts, train_concepts, train_loud = sample_planted(world, 20_000, seed=1)
    test_acts, test_concepts, test_loud = sample_planted(world, 4_000, seed=2)
    train_behaviour = planted_behaviour(world, train_acts)
    test_behaviour = planted_behaviour(world, test_acts)
    
    total_var = (train_acts - train_acts.mean(0)).pow(2).sum(-1).mean()
    concept_var = (train_concepts @ world.concept_dirs).var(0).sum()
    loud_var = (train_loud @ world.loud_dirs).var(0).sum()
    print(f"Share of activation variance from the 6 quiet concepts: {concept_var / total_var:.1%}")
    print(f"Share of activation variance from the 8 loud features: {loud_var / total_var:.1%}\n")
    
    
    no_loud = planted_behaviour(world, train_acts - train_loud @ world.loud_dirs)
    no_concepts = planted_behaviour(world, train_acts - train_concepts @ world.concept_dirs)
    print(f"KL(behaviour || behaviour with loud features deleted): {kl(train_behaviour, no_loud):.4f} nats")
    print(f"KL(behaviour || behaviour with concepts deleted):      {kl(train_behaviour, no_concepts):.4f} nats")
    
    train_acts, test_acts = train_acts.to(device), test_acts.to(device)
    train_behaviour, test_behaviour = train_behaviour.to(device), test_behaviour.to(device)

# %%

def topk_relu(pre: Float[Tensor, "... m"], k: int) -> Float[Tensor, "... m"]:
    """Keeps the k largest entries of each row (then applies ReLU to them); zeroes everything else."""
    values, indices = pre.topk(k, dim=-1)
    return t.zeros_like(pre).scatter(-1, indices, F.relu(values))


if MAIN:
    tests.test_topk_relu(topk_relu)

# %%

class PCD(nn.Module):
    def __init__(self, d_model: int, n_latents: int, k: int, n_questions: int, n_answers: int, d_hidden: int = 128):
        super().__init__()
        self.k = k
        W_enc = t.randn(d_model, n_latents)
        self.W_enc = nn.Parameter(W_enc / W_enc.norm(dim=0, keepdim=True))  # unit-norm reading directions
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_pre = nn.Parameter(t.zeros(d_model))
        self.W_emb = nn.Parameter(t.randn(n_latents, d_hidden) / n_latents**0.5)  # concept embeddings
        self.question_emb = nn.Parameter(0.1 * t.randn(n_questions, d_hidden))
        self.mlp = nn.Sequential(nn.GELU(), nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, n_answers))

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        return topk_relu((acts - self.b_pre) @ self.W_enc + self.b_enc, self.k)

    def decode(self, z: Float[Tensor, "batch n_latents"]) -> Float[Tensor, "batch n_questions n_answers"]:
        soft_token = z @ self.W_emb  # (batch, d_hidden)
        return self.mlp(soft_token[:, None, :] + self.question_emb[None, :, :])

    def forward(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_questions n_answers"]:
        return self.decode(self.encode(acts))


if MAIN:
    tests.test_pcd_module(PCD)

# %%

def pcd_loss(
    model: nn.Module, acts: Float[Tensor, "batch d_model"], target_logprobs: Float[Tensor, "batch n_questions n_answers"]
) -> Float[Tensor, ""]:
    """Mean over batch and questions of KL(target || model(acts)), summed over answers."""
    pred_logprobs = model(acts).log_softmax(dim=-1)
    return (target_logprobs.exp() * (target_logprobs - pred_logprobs)).sum(dim=-1).mean()


if MAIN:
    tests.test_pcd_loss(pcd_loss, PCD)

# %%

def train_bottleneck(
    model: nn.Module,
    loss_fn: Callable,
    acts: Float[Tensor, "n d_model"],
    targets: Tensor | None = None,
    n_steps: int = 1500,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[float]:
    """Trains `model` in place with Adam on random minibatches; returns the loss at every step."""
    generator = t.Generator().manual_seed(seed)
    optimizer = t.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in tqdm(range(n_steps), leave=False):
        idx = t.randint(0, len(acts), (batch_size,), generator=generator).to(acts.device)
        loss = loss_fn(model, acts[idx], None if targets is None else targets[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

# %%

if MAIN:
    N_LATENTS, K = 12, 4
    
    t.manual_seed(0)
    pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
    t.manual_seed(0)
    untrained_pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)  # control: same init, never trained
    pcd_losses = train_bottleneck(pcd, pcd_loss, train_acts, train_behaviour)
    
    marginal = train_behaviour.exp().mean(0, keepdim=True).log()  # always predict the average answer distribution
    marginal_kl = kl(test_behaviour, marginal.expand_as(test_behaviour))
    utils.plot_training_curves(
        {"PCD (train batches)": pcd_losses},
        title="Training a PCD on the planted world",
        ylabel="KL(model || PCD)  [nats, log scale]",
        baselines={"marginal baseline (held-out)": marginal_kl},
    )

# %%

if MAIN:
    with t.no_grad():
        print(f"Held-out KL, trained PCD:   {pcd_loss(pcd, test_acts, test_behaviour).item():.4f} nats")
        print(f"Held-out KL, untrained PCD: {pcd_loss(untrained_pcd, test_acts, test_behaviour).item():.4f} nats")
        print(f"Held-out KL, marginal:      {marginal_kl:.4f} nats\n")
        z_test = pcd.encode(test_acts)
    print(f"Active concepts per example: {(z_test > 0).sum(-1).float().mean():.2f} on average (k = {K})")
    print("Firing frequency of each latent:", [round(f, 2) for f in (z_test > 0).float().mean(0).tolist()])

# %%

def latent_alignment(
    W_enc: Float[Tensor, "d_model n_latents"], true_dirs: Float[Tensor, "n_true d_model"]
) -> Float[Tensor, "n_true n_latents"]:
    """Cosine similarity between each ground-truth direction and each latent's encoder direction."""
    return F.normalize(true_dirs, dim=-1) @ F.normalize(W_enc, dim=0)

# %%

if MAIN:
    true_dirs = t.cat([world.concept_dirs, world.loud_dirs]).to(device)
    utils.plot_alignment(
        {
            "untrained PCD (control)": latent_alignment(untrained_pcd.W_enc.detach(), true_dirs),
            "trained PCD": latent_alignment(pcd.W_enc.detach(), true_dirs),
        },
        TRUE_LABELS,
        N_CONCEPTS,
        title="Which planted directions does each PCD latent read?",
    )

# %%

class TopKSAE(nn.Module):
    def __init__(self, d_model: int, n_latents: int, k: int):
        super().__init__()
        self.k = k
        W = t.randn(d_model, n_latents)
        W = W / W.norm(dim=0, keepdim=True)
        self.W_enc = nn.Parameter(W.clone())
        self.W_dec = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(t.zeros(n_latents))
        self.b_pre = nn.Parameter(t.zeros(d_model))

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        return topk_relu((acts - self.b_pre) @ self.W_enc + self.b_enc, self.k)

    def forward(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch d_model"]:
        return self.encode(acts) @ self.W_dec + self.b_pre


def sae_loss(model: nn.Module, acts: Float[Tensor, "batch d_model"], targets: None = None) -> Float[Tensor, ""]:
    """Squared reconstruction error, summed over d_model and averaged over the batch."""
    return (model(acts) - acts).pow(2).sum(dim=-1).mean()


if MAIN:
    tests.test_topk_sae(TopKSAE, sae_loss)

# %%

if MAIN:
    t.manual_seed(0)
    sae = TopKSAE(D_MODEL, N_LATENTS, K).to(device)
    sae_losses = train_bottleneck(sae, sae_loss, train_acts)
    
    with t.no_grad():
        fvu = (sae(test_acts) - test_acts).pow(2).sum() / (test_acts - test_acts.mean(0)).pow(2).sum()
    print(f"SAE fraction of variance unexplained on held-out activations: {fvu:.3f}")

# %%

if MAIN:
    utils.plot_alignment(
        {
            "PCD (trained to predict behaviour)": latent_alignment(pcd.W_enc.detach(), true_dirs),
            "TopK SAE (trained to reconstruct)": latent_alignment(sae.W_enc.detach(), true_dirs),
        },
        TRUE_LABELS,
        N_CONCEPTS,
        title=f"Same bottleneck (m = {N_LATENTS}, k = {K}), different objective",
    )

# %%

class FrozenEncoderPCD(PCD):
    """A PCD whose encoder is replaced by another model's frozen `encode` method (e.g. an SAE's)."""

    def __init__(self, frozen_encoder: nn.Module, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_encoder = [frozen_encoder]  # stored in a list, so its parameters aren't registered or trained

    def encode(self, acts: Float[Tensor, "batch d_model"]) -> Float[Tensor, "batch n_latents"]:
        with t.no_grad():
            return self.frozen_encoder[0].encode(acts)

# %%

if MAIN:
    t.manual_seed(0)
    sae_decoder = FrozenEncoderPCD(sae, D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
    train_bottleneck(sae_decoder, pcd_loss, train_acts, train_behaviour)
    
    t.manual_seed(0)
    shuffled_pcd = PCD(D_MODEL, N_LATENTS, K, N_QUESTIONS, N_ANSWERS).to(device)
    perm = t.randperm(len(train_acts), generator=t.Generator().manual_seed(0)).to(device)
    train_bottleneck(shuffled_pcd, pcd_loss, train_acts, train_behaviour[perm])  # activation i paired with behaviour perm[i]
    
    with t.no_grad():
        planted_kls = {
            "PCD": pcd_loss(pcd, test_acts, test_behaviour).item(),
            "SAE code + trained decoder": pcd_loss(sae_decoder, test_acts, test_behaviour).item(),
            "PCD on shuffled pairs": pcd_loss(shuffled_pcd, test_acts, test_behaviour).item(),
            "untrained PCD": pcd_loss(untrained_pcd, test_acts, test_behaviour).item(),
            "marginal baseline": marginal_kl,
        }
    utils.plot_bars(
        planted_kls, "Planted world: held-out behaviour prediction (lower is better)", "KL(model || decoder)  [nats]", logy=True
    )

# %%

def auroc(scores: Float[Tensor, " n"], labels: Float[Tensor, " n"]) -> float:
    """AUROC of `scores` for binary `labels`, via average ranks (ties count as half)."""
    scores, labels = scores.detach().float().cpu(), labels.detach().cpu().bool()
    order = scores.argsort()
    sorted_scores = scores[order]
    _, inverse, counts = t.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    # The tied block j occupies ranks (end_j - count_j + 1) ... end_j, whose average is end_j - (count_j - 1) / 2
    block_end = t.cumsum(counts, dim=0).float()
    avg_rank = block_end - (counts.float() - 1) / 2
    ranks = t.empty_like(scores)
    ranks[order] = avg_rank[inverse]
    n_pos, n_neg = labels.sum().item(), (~labels).sum().item()
    return ((ranks[labels].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


if MAIN:
    tests.test_auroc(auroc)

# %%

def best_latent_auroc(
    z_train: Float[Tensor, "n_train n_latents"],
    y_train: Float[Tensor, " n_train"],
    z_test: Float[Tensor, "n_test n_latents"],
    y_test: Float[Tensor, " n_test"],
) -> tuple[int, float]:
    """Index of the latent with the best train AUROC for the label, and that latent's test AUROC."""
    train_aurocs = [auroc(z_train[:, j], y_train) for j in range(z_train.shape[1])]
    best = max(range(len(train_aurocs)), key=lambda j: train_aurocs[j])
    return best, auroc(z_test[:, best], y_test)


if MAIN:
    tests.test_best_latent_auroc(best_latent_auroc)

# %%

def readout_accuracy(
    X_train: Float[Tensor, "n_train d"],
    y_train: Float[Tensor, " n_train"],
    X_test: Float[Tensor, "n_test d"],
    y_test: Float[Tensor, " n_test"],
    l2: float = 1.0,
) -> float:
    """Held-out balanced accuracy of a ridge-regression linear classifier trained on (X_train, y_train)."""
    X_train, X_test = X_train.detach().float().cpu(), X_test.detach().float().cpu()
    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y = 2 * y_train.detach().float().cpu() - 1
    w = t.linalg.solve(X_train.T @ X_train + l2 * t.eye(X_train.shape[1]), X_train.T @ (y - y.mean()))
    pred = (X_test @ w + y.mean()) > 0
    truth = y_test.detach().cpu().bool()
    tpr = (pred & truth).sum() / truth.sum()
    tnr = (~pred & ~truth).sum() / (~truth).sum()
    return (0.5 * (tpr + tnr)).item()


if MAIN:
    tests.test_readout_accuracy(readout_accuracy)

# %%

def shuffled_label_readout(
    X_train: Float[Tensor, "n_train d"],
    y_train: Float[Tensor, " n_train"],
    X_test: Float[Tensor, "n_test d"],
    y_test: Float[Tensor, " n_test"],
    n_shuffles: int = 5,
    seed: int = 0,
) -> float:
    """Mean held-out balanced accuracy of readouts trained on permuted training labels."""
    generator = t.Generator().manual_seed(seed)
    accs = []
    for _ in range(n_shuffles):
        perm = t.randperm(len(y_train), generator=generator)
        accs.append(readout_accuracy(X_train, y_train.cpu()[perm], X_test, y_test))
    return sum(accs) / len(accs)

# %%

if MAIN:
    encoders = {"PCD": pcd, "SAE": sae, "untrained PCD": untrained_pcd, "PCD on shuffled pairs": shuffled_pcd}
    with t.no_grad():
        codes = {name: (enc.encode(train_acts).cpu(), enc.encode(test_acts).cpu()) for name, enc in encoders.items()}
    
    concept_names = [f"c{i}" for i in range(N_CONCEPTS)]
    auroc_table = pd.DataFrame(index=concept_names, columns=list(encoders), dtype=float)
    readout_table = pd.DataFrame(index=concept_names, dtype=float)
    for i, concept in enumerate(concept_names):
        y_tr, y_te = train_concepts[:, i], test_concepts[:, i]
        for name, (z_tr, z_te) in codes.items():
            auroc_table.loc[concept, name] = best_latent_auroc(z_tr[:5000], y_tr[:5000], z_te, y_te)[1]
            readout_table.loc[concept, name] = readout_accuracy(z_tr, y_tr, z_te, y_te)
        readout_table.loc[concept, "dense probe (raw activation)"] = readout_accuracy(train_acts, y_tr, test_acts, y_te)
        readout_table.loc[concept, "PCD, shuffled labels"] = shuffled_label_readout(codes["PCD"][0], y_tr, codes["PCD"][1], y_te)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    utils.plot_grouped_bars(auroc_table, "Best single latent (chosen on train): held-out AUROC", "AUROC", ylim=(0.3, 1.05), chance=0.5, ax=axes[0])
    utils.plot_grouped_bars(readout_table, "Linear readout from the whole code: held-out balanced accuracy", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[1])
    plt.tight_layout()
    plt.show()
    display(pd.concat({"best-latent AUROC": auroc_table, "readout balanced acc.": readout_table}, axis=1).round(2))

# %%

if MAIN:
    def subspace_energy(W_enc: Tensor, world: PlantedWorld, alive: Tensor) -> tuple[float, float]:
        """Mean (over live latents) squared norm of the unit encoder direction inside the concept / loud subspaces."""
        cos = latent_alignment(W_enc.detach(), t.cat([world.concept_dirs, world.loud_dirs]).to(W_enc.device))[:, alive]
        return cos[:N_CONCEPTS].pow(2).sum(0).mean().item(), cos[N_CONCEPTS:].pow(2).sum(0).mean().item()
    
    
    # Change these settings and rerun the cell
    PLAY_LATENTS, PLAY_K = N_LATENTS, K
    play_train, _, _ = sample_planted(world, 20_000, seed=1, loud_scale=(0.3, 0.6), p_concept=0.25)
    play_train = play_train.to(device)
    play_behaviour = planted_behaviour(world, play_train)
    
    for name, model in [("PCD", pcd), ("SAE", sae)]:
        with t.no_grad():
            alive = (model.encode(train_acts) > 0).any(0)
        quiet, loud = subspace_energy(model.W_enc, world, alive)
        print(f"original world, {name}: {alive.sum().item():2d} live latents | energy in concept subspace {quiet:.2f} | in loud subspace {loud:.2f}")
    
    for name, make_model, loss_fn, targets in [
        ("PCD", lambda: PCD(D_MODEL, PLAY_LATENTS, PLAY_K, N_QUESTIONS, N_ANSWERS), pcd_loss, play_behaviour),
        ("SAE", lambda: TopKSAE(D_MODEL, PLAY_LATENTS, PLAY_K), sae_loss, None),
    ]:
        t.manual_seed(0)
        model = make_model().to(device)
        train_bottleneck(model, loss_fn, play_train, targets)
        with t.no_grad():
            alive = (model.encode(play_train) > 0).any(0)
        quiet, loud = subspace_energy(model.W_enc, world, alive)
        print(f"quiet loud features, {name}: {alive.sum().item():2d} live latents | energy in concept subspace {quiet:.2f} | in loud subspace {loud:.2f}")

# %%

if MAIN:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # pinned, so reruns see the same weights
    gpt2 = HookedTransformer.from_pretrained(
        "gpt2-small",
        hf_model=AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION),
        tokenizer=AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION),
        device=device,
    )
    gpt2.requires_grad_(False)
    
    READ_LAYER = 10
    PROBES = ["", " After that,", " That made", " Everyone was so", " It was a"]
    
    train_prompts, train_labels = utils.make_template_prompts("train", 10_000, seed=0)
    test_prompts, test_labels = utils.make_template_prompts("test", 1_000, seed=1)
    display(
        pd.DataFrame(train_labels[:6].int().numpy(), columns=utils.CONCEPT_NAMES, index=train_prompts[:6])
    )
    print(f"{len(train_prompts)} train stories, {len(test_prompts)} test stories (with held-out words)")
    print("A test story:", test_prompts[0])

# %%

@t.no_grad()
def last_token_logprobs_and_acts(
    model: HookedTransformer, prompts: list[str], probe: str, read_layer: int
) -> tuple[Float[Tensor, "batch d_vocab"], Float[Tensor, "batch d_model"]]:
    """
    Runs the model on [p + probe for p in prompts]. Returns the next-token log-probs at the final token of
    each prompt+probe, and resid_pre[read_layer] at the final token of each prompt (the read position).
    """
    pad_id = model.tokenizer.pad_token_id
    read_pos = (model.to_tokens(prompts)[:, 1:] != pad_id).sum(1)  # index of the last real prompt token
    tokens = model.to_tokens([p + probe for p in prompts])
    last_pos = (tokens[:, 1:] != pad_id).sum(1)
    rows = t.arange(len(prompts), device=tokens.device)
    stored = {}

    def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
        stored["acts"] = resid[rows, read_pos].clone()

    with model.hooks(fwd_hooks=[(f"blocks.{read_layer}.hook_resid_pre", store_hook)]):
        resid_final = model(tokens, stop_at_layer=model.cfg.n_layers)
    logprobs = model.unembed(model.ln_final(resid_final[rows, last_pos])).log_softmax(dim=-1)
    return logprobs, stored["acts"]


if MAIN:
    tests.test_last_token_logprobs_and_acts(last_token_logprobs_and_acts, gpt2)

# %%

def restrict_to_answer_vocab(
    logprobs: Float[Tensor, "... d_vocab"], answer_ids: Int[Tensor, " n_answers"]
) -> Float[Tensor, "... n_answers_plus_1"]:
    """Log-probs of the answer tokens, plus a final 'other' bucket with the remaining probability."""
    probs = logprobs.exp()[..., answer_ids.to(logprobs.device)]
    other = (1 - probs.sum(dim=-1, keepdim=True)).clamp_min(1e-6)
    return t.cat([probs, other], dim=-1).clamp_min(1e-8).log()

# %%

if MAIN:
    calibration = [last_token_logprobs_and_acts(gpt2, train_prompts[:500], probe, READ_LAYER)[0].exp().mean(0) for probe in PROBES]
    answer_ids = []
    for mean_probs in calibration:
        answer_ids += [i for i in mean_probs.topk(30).indices.tolist() if i not in answer_ids]
    answer_ids = t.tensor(answer_ids, device=device)
    ANSWER_STRS = [gpt2.to_string(i) for i in answer_ids] + ["<other>"]
    N_GPT2_ANSWERS = len(ANSWER_STRS)
    
    
    @t.no_grad()
    def get_acts_and_behaviour(prompts: list[str], batch_size: int = 500) -> tuple[Tensor, Tensor]:
        """Read activations (n, d_model) and restricted behaviour log-probs (n, n_probes, n_answers + 1)."""
        acts, behaviour = [], []
        for start in tqdm(range(0, len(prompts), batch_size), leave=False):
            batch = prompts[start : start + batch_size]
            per_probe = []
            for probe in PROBES:
                logprobs, batch_acts = last_token_logprobs_and_acts(gpt2, batch, probe, READ_LAYER)
                per_probe.append(restrict_to_answer_vocab(logprobs, answer_ids))
            acts.append(batch_acts)  # the read activation doesn't depend on the probe
            behaviour.append(t.stack(per_probe, dim=1))
        return t.cat(acts), t.cat(behaviour)
    
    
    raw_train_acts, gpt2_train_behaviour = get_acts_and_behaviour(train_prompts)
    raw_test_acts, gpt2_test_behaviour = get_acts_and_behaviour(test_prompts)
    
    # Normalise activations: subtract the training mean and divide by a single scalar, so that a centred activation
    # has mean length sqrt(d_model). (One scalar, so directions and ratios between directions are unchanged.)
    act_mean = raw_train_acts.mean(0)
    act_scale = (raw_train_acts - act_mean).norm(dim=-1).mean() / raw_train_acts.shape[1] ** 0.5
    gpt2_train_acts = (raw_train_acts - act_mean) / act_scale
    gpt2_test_acts = (raw_test_acts - act_mean) / act_scale
    
    print(f"Answer vocabulary: {len(answer_ids)} tokens + <other>")
    print(f"Activations: train {tuple(gpt2_train_acts.shape)}, test {tuple(gpt2_test_acts.shape)}")
    print(f"Behaviour:   train {tuple(gpt2_train_behaviour.shape)}, test {tuple(gpt2_test_behaviour.shape)}")
    mass = gpt2_train_behaviour[..., :-1].exp().sum(-1).mean(0)
    print("Mean probability inside the answer vocabulary, per question:", [round(m, 2) for m in mass.tolist()])

# %%

if MAIN:
    GPT2_LATENTS, GPT2_K, N_PROBES = 12, 3, len(PROBES)
    d_gpt2 = gpt2.cfg.d_model
    train_kwargs = dict(n_steps=2000, lr=1e-3)
    
    t.manual_seed(0)
    gpt2_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
    gpt2_pcd_losses = train_bottleneck(gpt2_pcd, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)
    
    t.manual_seed(0)
    gpt2_sae = TopKSAE(d_gpt2, GPT2_LATENTS, GPT2_K).to(device)
    train_bottleneck(gpt2_sae, sae_loss, gpt2_train_acts, **train_kwargs)
    t.manual_seed(0)
    gpt2_sae_decoder = FrozenEncoderPCD(gpt2_sae, d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
    train_bottleneck(gpt2_sae_decoder, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)
    
    t.manual_seed(0)
    gpt2_dense = PCD(d_gpt2, d_gpt2, d_gpt2, N_PROBES, N_GPT2_ANSWERS).to(device)  # k = m = d_model: no bottleneck
    train_bottleneck(gpt2_dense, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)
    
    t.manual_seed(0)
    gpt2_shuffled = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
    gpt2_perm = t.randperm(len(gpt2_train_acts), generator=t.Generator().manual_seed(0)).to(device)
    train_bottleneck(gpt2_shuffled, pcd_loss, gpt2_train_acts, gpt2_train_behaviour[gpt2_perm], **train_kwargs)
    
    
    def per_question_kl(target: Tensor, pred_logits: Tensor) -> list[float]:
        """Mean KL(target || pred) for each question."""
        pred = pred_logits.log_softmax(-1)
        return (target.exp() * (target - pred)).sum(-1).mean(0).tolist()
    
    
    gpt2_marginal = gpt2_train_behaviour.exp().mean(0, keepdim=True).log()
    with t.no_grad():
        gpt2_kls = pd.DataFrame(
            {
                "PCD (k=3)": per_question_kl(gpt2_test_behaviour, gpt2_pcd(gpt2_test_acts)),
                "SAE code + decoder (k=3)": per_question_kl(gpt2_test_behaviour, gpt2_sae_decoder(gpt2_test_acts)),
                "no bottleneck": per_question_kl(gpt2_test_behaviour, gpt2_dense(gpt2_test_acts)),
                "PCD on shuffled pairs": per_question_kl(gpt2_test_behaviour, gpt2_shuffled(gpt2_test_acts)),
                "marginal baseline": per_question_kl(gpt2_test_behaviour, gpt2_marginal.expand_as(gpt2_test_behaviour)),
            },
            index=[repr(p) for p in PROBES],
        )
    gpt2_kls.loc["mean"] = gpt2_kls.mean()
    utils.plot_grouped_bars(gpt2_kls, "GPT-2: held-out KL(GPT-2 || decoder) per question (lower is better)", "KL [nats]")
    display(gpt2_kls.round(3))

# %%

def top_answers(logprobs: Float[Tensor, " n_answers"], n: int = 3) -> str:
    """Formats the n most likely answers of a restricted distribution, e.g. "' she' (0.41), ' the' (0.16)"."""
    probs = logprobs.exp()
    top = probs.topk(n)
    return ", ".join(f"{ANSWER_STRS[i]!r} ({p:.2f})" for p, i in zip(top.values.tolist(), top.indices.tolist()))


def describe(z_row: Tensor) -> str:
    """Formats the active concepts of one code, e.g. "#3=2.1, #7=0.4"."""
    active = z_row.nonzero().squeeze(-1).tolist()
    return ", ".join(f"#{j}={z_row[j]:.1f}" for j in sorted(active, key=lambda j: -z_row[j].item())) or "(none)"

# %%

if MAIN:
    with t.no_grad():
        gpt2_z_test = gpt2_pcd.encode(gpt2_test_acts)
        pcd_pred = gpt2_pcd(gpt2_test_acts).log_softmax(-1)
    for i in [0, 1, 2]:
        print(f"{test_prompts[i]}\n  active concepts: {describe(gpt2_z_test[i])}")
        for q, probe in enumerate(PROBES[1:4], start=1):
            print(f"  {probe!r:<19} GPT-2: {top_answers(gpt2_test_behaviour[i, q])}")
            print(f"  {'':<19} PCD:   {top_answers(pcd_pred[i, q])}")
        print()

# %%

def latent_dashboard(z: Float[Tensor, "n n_latents"], prompts: list[str], n_top: int = 3) -> pd.DataFrame:
    """One row per latent: firing frequency and the n_top most strongly activating prompts."""
    z = z.detach().cpu()
    rows = []
    for j in range(z.shape[1]):
        row = {"freq": (z[:, j] > 0).float().mean().item()}
        for rank, i in enumerate(z[:, j].topk(n_top).indices.tolist()):
            row[f"top {rank + 1}"] = prompts[i]
        rows.append(row)
    return pd.DataFrame(rows).rename_axis("latent")

# %%

if MAIN:
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        display(latent_dashboard(gpt2_z_test, test_prompts, n_top=2).round(2))

# %%

def latent_group_aurocs(z: Float[Tensor, "n n_latents"], groups: dict[str, Float[Tensor, " n"]]) -> Float[Tensor, "n_latents n_groups"]:
    """AUROC of every latent's activation for every group label."""
    return t.tensor([[auroc(z[:, j], labels) for labels in groups.values()] for j in range(z.shape[1])])

# %%

def make_groups(labels: Float[Tensor, "n 4"]) -> dict[str, Tensor]:
    """Derived concept groups from the (female, plural, positive, outdoors) labels."""
    female, plural, positive, outdoors = labels.unbind(-1)
    return {
        "she": female * (1 - plural),
        "he": (1 - female) * (1 - plural),
        "they": plural,
        "positive": positive,
        "negative": 1 - positive,
        "outdoors": outdoors,
        "indoors": 1 - outdoors,
    }

# %%

if MAIN:
    train_groups, test_groups = make_groups(train_labels), make_groups(test_labels)
    with t.no_grad():
        gpt2_z_train = gpt2_pcd.encode(gpt2_train_acts)
        sae_z_train, sae_z_test = gpt2_sae.encode(gpt2_train_acts), gpt2_sae.encode(gpt2_test_acts)
    utils.plot_heatmaps(
        {
            "PCD latents": latent_group_aurocs(gpt2_z_test.cpu(), test_groups),
            "SAE latents": latent_group_aurocs(sae_z_test.cpu(), test_groups),
        },
        row_label="latent",
        col_labels=list(test_groups),
        title="GPT-2 layer 10: held-out AUROC of each latent for each concept group",
    )

# %%

if MAIN:
    t.manual_seed(0)
    gpt2_untrained = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
    with t.no_grad():
        gpt2_codes = {
            "dense probe (768-d activation)": (gpt2_train_acts, gpt2_test_acts),
            "PCD (k=3)": (gpt2_z_train, gpt2_z_test),
            "SAE (k=3)": (sae_z_train, sae_z_test),
            "untrained PCD": (gpt2_untrained.encode(gpt2_train_acts), gpt2_untrained.encode(gpt2_test_acts)),
            "PCD on shuffled pairs": (gpt2_shuffled.encode(gpt2_train_acts), gpt2_shuffled.encode(gpt2_test_acts)),
        }
    
    gpt2_readout = pd.DataFrame(index=utils.CONCEPT_NAMES, dtype=float)
    for c, concept in enumerate(utils.CONCEPT_NAMES):
        for name, (X_tr, X_te) in gpt2_codes.items():
            gpt2_readout.loc[concept, name] = readout_accuracy(X_tr, train_labels[:, c], X_te, test_labels[:, c])
        gpt2_readout.loc[concept, "PCD, shuffled labels"] = shuffled_label_readout(gpt2_z_train, train_labels[:, c], gpt2_z_test, test_labels[:, c])
    
    singular = test_labels[:, 1] == 0
    gender_split = pd.DataFrame(index=["singular subjects", "plural subjects"], dtype=float)
    for name in ["dense probe (768-d activation)", "PCD (k=3)", "SAE (k=3)"]:
        X_tr, X_te = gpt2_codes[name]
        for row, mask in [("singular subjects", singular), ("plural subjects", ~singular)]:
            gender_split.loc[row, name] = readout_accuracy(X_tr, train_labels[:, 0], X_te[mask.to(X_te.device)], test_labels[mask, 0])
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    utils.plot_grouped_bars(gpt2_readout, "Held-out readout of labelled concepts (unseen words)", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[0])
    utils.plot_grouped_bars(gender_split, "'female' readout, split by subject number", "balanced accuracy", ylim=(0.3, 1.05), chance=0.5, ax=axes[1])
    plt.tight_layout()
    plt.show()
    display(gpt2_readout.round(2))
    display(gender_split.round(2))

# %%

if MAIN:
    group_aurocs = latent_group_aurocs(gpt2_z_test.cpu(), test_groups)
    LATENT_NAMES = [
        f"#{j} {list(test_groups)[group_aurocs[j].argmax()]}" if group_aurocs[j].max() > 0.75 else f"#{j} ?"
        for j in range(GPT2_LATENTS)
    ]
    print("Latent names:", LATENT_NAMES, "\n")
    
    my_stories = [
        "The nurse lost her keys at the station.",
        "The team celebrated the victory downtown.",
        "Sadly, the king won the lottery.",
    ]
    my_acts, my_behaviour = get_acts_and_behaviour(my_stories)
    with t.no_grad():
        my_z = gpt2_pcd.encode((my_acts - act_mean) / act_scale)
        my_pred = gpt2_pcd.decode(my_z).log_softmax(-1)
    for i, story in enumerate(my_stories):
        active = sorted(my_z[i].nonzero().squeeze(-1).tolist(), key=lambda j: -my_z[i, j].item())
        print(f"{story}\n  concepts: " + ", ".join(f"{LATENT_NAMES[j]} ({my_z[i, j]:.1f})" for j in active))
        for q in [1, 2, 3]:
            print(f"  {PROBES[q]!r:<19} GPT-2: {top_answers(my_behaviour[i, q])}")
            print(f"  {'':<19} PCD:   {top_answers(my_pred[i, q])}")
        print()

# %%

def concept_vector(
    acts: Float[Tensor, "n d_model"], z: Float[Tensor, "n n_latents"], j: int
) -> Float[Tensor, " d_model"]:
    """Mean activation where latent j is active, minus mean activation where it isn't."""
    on = z[:, j] > 0
    return acts[on].mean(0) - acts[~on].mean(0)


if MAIN:
    tests.test_concept_vector(concept_vector)

# %%

@t.no_grad()
def planted_effects(
    decoder: nn.Module,
    behaviour_fn: Callable[[Tensor], Tensor],
    acts: Float[Tensor, "batch d_model"],
    vec: Float[Tensor, " d_model"],
) -> tuple[Float[Tensor, " n"], Float[Tensor, " n"]]:
    """Flattened (predicted, actual) changes in answer log-probs when `vec` is subtracted from `acts`."""
    edited = acts - vec
    predicted = decoder(edited).log_softmax(-1) - decoder(acts).log_softmax(-1)
    actual = behaviour_fn(edited) - behaviour_fn(acts)
    return predicted.flatten(), actual.flatten()


if MAIN:
    tests.test_planted_effects(planted_effects)

# %%

if MAIN:
    behaviour_fn = lambda acts: planted_behaviour(world, acts)
    with t.no_grad():
        z_train_planted, z_test_planted = pcd.encode(train_acts), pcd.encode(test_acts)
    
    results = {name: ([], []) for name in ["PCD", "SAE code + decoder", "PCD on shuffled pairs", "PCD, random vector"]}
    for j in range(N_LATENTS):
        on = z_test_planted[:, j] > 0
        if on.sum() < 20 or (z_train_planted[:, j] > 0).all():
            continue  # skip latents that (almost) never fire or always fire: their mean difference is undefined/noisy
        v = concept_vector(train_acts, z_train_planted, j)
        r = F.normalize(t.randn(D_MODEL, generator=t.Generator().manual_seed(j)), dim=0).to(device) * v.norm()
        for name, decoder, vec in [
            ("PCD", pcd, v),
            ("SAE code + decoder", sae_decoder, v),
            ("PCD on shuffled pairs", shuffled_pcd, v),
            ("PCD, random vector", pcd, r),
        ]:
            predicted, actual = planted_effects(decoder, behaviour_fn, test_acts[on], vec)
            results[name][0].append(predicted)
            results[name][1].append(actual)
    
    points = {name: (t.cat(p), t.cat(a)) for name, (p, a) in results.items()}
    for name, (p, a) in points.items():
        print(f"{name:<22} mean |actual change| {a.abs().mean():.3f}   mean |predicted change| {p.abs().mean():.3f}")
    utils.plot_faithfulness_scatter(points, "Planted world: removing each PCD concept's effect vector")

# %%

def place_mask(
    place: str, stop: Int[Tensor, " batch"], last: Int[Tensor, " batch"], seq_len: int, subject: Int[Tensor, " batch"] | None = None
) -> Bool[Tensor, "batch seq_len"]:
    """
    True at the tokens that belong to `place`. `stop` and `last` hold the index of each row's full stop and of its last
    real token (they are equal when there is no continuation). `subject` is only needed for the two places that use it.
    """
    position = t.arange(seq_len, device=stop.device)[None, :]
    stop, last = stop[:, None], last[:, None]
    if place == "everywhere":
        return position <= last
    if place == "full stop":
        return position == stop
    if place == "all but the full stop":
        return (position <= last) & (position != stop)
    if place == "story":
        return position < stop
    if place == "continuation":
        return (position > stop) & (position < last)
    if place == "last token":
        return position == last
    if place == "subject":
        return position == subject[:, None]
    if place == "after the subject":
        return (position > subject[:, None]) & (position < stop)
    raise ValueError(f"Unknown place {place!r}")

# %%

@t.no_grad()
def behaviour_under_edit(
    model: HookedTransformer,
    prompts: list[str],
    edit: Callable[[Tensor], Tensor] | None,
    place: str = "everywhere",
    layer: int = 10,
    batch_size: int = 150,
) -> Float[Tensor, "n_prompts n_probes n_answers_plus_1"]:
    """Restricted next-token log-probs for every probe, with `edit` applied to resid_pre[layer] at `place`."""
    pad_id = model.tokenizer.pad_token_id
    out = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        stop = (model.to_tokens(batch)[:, 1:] != pad_id).sum(1)
        per_probe = []
        for probe in PROBES:
            last = (model.to_tokens([p + probe for p in batch])[:, 1:] != pad_id).sum(1)

            def edit_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> Float[Tensor, "batch seq d_model"]:
                mask = place_mask(place, stop, last, resid.shape[1])
                return t.where(mask[..., None], edit(resid), resid)

            hooks = [] if edit is None else [(f"blocks.{layer}.hook_resid_pre", edit_hook)]
            with model.hooks(fwd_hooks=hooks):
                logprobs, _ = last_token_logprobs_and_acts(model, batch, probe, layer)
            per_probe.append(restrict_to_answer_vocab(logprobs, answer_ids))
        out.append(t.stack(per_probe, dim=1))
    return t.cat(out)


if MAIN:
    tests.test_behaviour_under_edit(behaviour_under_edit, gpt2, test_prompts[:4], gpt2_test_behaviour[:4])

# %%

PRONOUNS = {1: [" she", " he", " they"], 2: [" her", " him", " them"]}  # question -> the pronoun of each group
GROUPS = ["she", "he", "they"]


def pronoun_log_odds(logprobs: Float[Tensor, "... n_probes n_answers_plus_1"], group: str) -> Float[Tensor, "... 2"]:
    """Log-odds of the group's own pronoun against the other two, for the two pronoun questions."""
    columns = []
    for question, pronouns in PRONOUNS.items():
        ids = [ANSWER_STRS.index(p) for p in pronouns]
        own = ids.pop(GROUPS.index(group))
        columns.append(logprobs[..., question, own] - logprobs[..., question, ids].logsumexp(-1))
    return t.stack(columns, dim=-1)


def mean_kl(p: Tensor, q: Tensor) -> float:
    """Mean KL(p || q) over stories and questions."""
    return (p.exp() * (p - q)).sum(-1).mean().item()


def choose_concept(pcd: PCD, group: str, n_stories: int = 150) -> dict:
    """The best latent for `group`, its effect vector in GPT-2's own units, and what the PCD predicts when we remove it."""
    normalise = lambda raw: (raw - act_mean) / act_scale
    with t.no_grad():
        z_train, z_test = pcd.encode(gpt2_train_acts), pcd.encode(gpt2_test_acts)
        j, test_auroc = best_latent_auroc(z_train.cpu(), train_groups[group], z_test.cpu(), test_groups[group])
        stories = (z_test[:, j] > 0).nonzero().squeeze(-1)[:n_stories]
        v = concept_vector(raw_train_acts, z_train, j)
        before = pcd(normalise(raw_test_acts[stories])).log_softmax(-1)
        after = pcd(normalise(raw_test_acts[stories] - v)).log_softmax(-1)
    return dict(
        name=f"#{j} ({group})", group=group, latent=j, auroc=test_auroc, v=v, stories=stories.tolist(),
        prompts=[test_prompts[i] for i in stories.tolist()], clean=gpt2_test_behaviour[stories], pcd_before=before, pcd_after=after,
    )

# %%

if MAIN:
    concepts = [choose_concept(gpt2_pcd, group) for group in GROUPS]
    
    
    def likely_changes(concept: dict, edited: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Log-prob changes for the answers that untouched GPT-2 gives more than 2%: the PCD's predictions, GPT-2's changes, and
        for both of them the average over all stories (same question, same answer).
        """
        likely = concept["clean"][..., :-1].exp() > 0.02  # the last slot is the "other" bucket
        predicted = (concept["pcd_after"] - concept["pcd_before"])[..., :-1]
        actual = (edited - concept["clean"])[..., :-1]
        average = lambda x: ((x * likely).sum(0) / likely.sum(0).clamp(min=1)).expand_as(x)
        return predicted[likely], actual[likely], average(predicted)[likely], average(actual)[likely]
    
    
    pooled = []
    for c in concepts:
        edited = behaviour_under_edit(gpt2, c["prompts"], lambda a: a - c["v"], "everywhere")
        pcd_change = (pronoun_log_odds(c["pcd_after"], c["group"]) - pronoun_log_odds(c["pcd_before"], c["group"])).mean()
        gpt2_change = (pronoun_log_odds(edited, c["group"]) - pronoun_log_odds(c["clean"], c["group"])).mean()
        print(f"remove {c['name']:<10} everywhere, {len(c['prompts'])} stories | log-odds of its pronoun: PCD predicts {pcd_change:.2f}, GPT-2 {gpt2_change:.2f}"
              f" | KL: PCD predicts {mean_kl(c['pcd_before'], c['pcd_after']):.3f}, GPT-2 {mean_kl(c['clean'], edited):.3f}")
        pooled.append(likely_changes(c, edited))
    predicted, actual, average_predicted, average_actual = (t.cat(x) for x in zip(*pooled))
    slope = (predicted * actual).sum() / predicted.pow(2).sum()
    correlation = lambda x, y: t.corrcoef(t.stack([x, y]))[0, 1].item()
    print(f"\nAll likely answers: slope {slope:.2f}, correlation {correlation(predicted, actual):.2f}")
    print(f"  if the PCD says its average over the stories every time: correlation {correlation(average_predicted, actual):.2f}")
    print(f"  only what differs from story to story (averages subtracted from both): correlation {correlation(predicted - average_predicted, actual - average_actual):.2f}")

# %%

def split_by_place(
    run: Callable[[Callable[[Tensor], Tensor] | None, str], Tensor],
    v: Float[Tensor, " d_model"],
    places: list[str],
    n_random: int = 3,
    seed: int = 0,
) -> dict[str, dict[str, Tensor]]:
    """For every place: the log-prob changes from subtracting v there, and from subtracting n_random matched random vectors."""
    generator = t.Generator().manual_seed(seed)
    random_vectors = [F.normalize(t.randn(v.shape, generator=generator), dim=0).to(v.device) * v.norm() for _ in range(n_random)]
    clean = run(None, places[0])
    changes = {}
    for place in places:
        changes[place] = {
            "vector": run(lambda a: a - v, place) - clean,
            "random": t.stack([run(lambda a: a - r, place) - clean for r in random_vectors]),  # same length, same place
        }
    return changes


if MAIN:
    tests.test_split_by_place(split_by_place)

# %%

if MAIN:
    PARTS = ["everywhere", "full stop", "all but the full stop"]
    PLACES = ["story", "full stop", "continuation", "last token"]  # with a continuation, these four cover every token exactly once
    for c in tqdm(concepts, leave=False):
        run = lambda edit, place: behaviour_under_edit(gpt2, c["prompts"], edit, place)
        c["changes"] = split_by_place(run, c["v"], [*PARTS, *(p for p in PLACES if p not in PARTS)])
    
    panels = {}
    for part in PARTS:
        predicted, actual, random_ = [], [], []
        for c in concepts:
            likely = c["clean"][..., :-1].exp() > 0.02
            predicted.append((c["pcd_after"] - c["pcd_before"])[..., :-1][likely])
            actual.append(c["changes"][part]["vector"][..., :-1][likely])
            random_ += [change[..., :-1][likely] for change in c["changes"][part]["random"]]
        if part == "all but the full stop":
            predicted = [t.zeros_like(x) for x in predicted]  # the PCD's input hasn't changed
        panels[part] = (t.cat(predicted), t.cat(actual), t.cat(random_))
    utils.plot_split(panels, "Remove a concept from GPT-2: what the PCD predicts, and what happens")

# %%

if MAIN:
    rows = {}
    for c in concepts:
        odds = lambda logprobs: pronoun_log_odds(logprobs, c["group"]).mean((-1, -2))  # mean over stories and the two questions
        predicted = (odds(c["pcd_after"]) - odds(c["pcd_before"])).item()
        for place in ["everywhere", *PLACES]:
            change = c["changes"][place]
            random_effects = odds(c["clean"] + change["random"]) - odds(c["clean"])
            rows[(c["name"], place)] = {
                "PCD predicts": predicted if place in ("everywhere", "full stop") else 0.0,
                "GPT-2": (odds(c["clean"] + change["vector"]) - odds(c["clean"])).item(),
                "random low": random_effects.min().item(),
                "random high": random_effects.max().item(),
                "GPT-2, KL": mean_kl(c["clean"], c["clean"] + change["vector"]),
            }
        for place in PLACES:
            rows[(c["name"], place)]["share"] = rows[(c["name"], place)]["GPT-2"] / rows[(c["name"], "everywhere")]["GPT-2"]
        rows[(c["name"], "sum of the four places")] = {"GPT-2": sum(rows[(c["name"], p)]["GPT-2"] for p in PLACES)}
    place_table = pd.DataFrame(rows).T
    display(place_table.round(2))
    utils.plot_places(place_table, PLACES, "Remove the concept at one place at a time")

# %%

if MAIN:
    seed_rows = []
    for seed in [1, 2]:
        t.manual_seed(seed)
        other_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, N_PROBES, N_GPT2_ANSWERS).to(device)
        train_bottleneck(other_pcd, pcd_loss, gpt2_train_acts, gpt2_train_behaviour, **train_kwargs)
        for group in GROUPS:
            c = choose_concept(other_pcd, group)
            odds = lambda logprobs: pronoun_log_odds(logprobs, group).mean().item()
            effect = {
                place: odds(behaviour_under_edit(gpt2, c["prompts"], lambda a: a - c["v"], place)) - odds(c["clean"])
                for place in ["everywhere", "full stop"]
            }
            seed_rows.append({
                "PCD": f"seed {seed}", "concept": c["name"], "PCD predicts": odds(c["pcd_after"]) - odds(c["pcd_before"]), "GPT-2, everywhere": effect["everywhere"],
                "GPT-2, full stop only": effect["full stop"], "share of the full stop": effect["full stop"] / effect["everywhere"],
            })
    display(pd.DataFrame(seed_rows).set_index(["PCD", "concept"]).round(2))

# %%

@t.no_grad()
def last_logprobs(model: HookedTransformer, tokens: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch d_vocab"]:
    """Next-token log-probs after the last real token of each (right-padded) row."""
    last = (tokens[:, 1:] != model.tokenizer.pad_token_id).sum(1)
    resid = model(tokens, stop_at_layer=model.cfg.n_layers)
    return model.unembed(model.ln_final(resid[t.arange(len(tokens), device=tokens.device), last])).log_softmax(-1)

# %%

@t.no_grad()
def swap_activations(
    model: HookedTransformer,
    tokens: Int[Tensor, "batch seq"],
    donor_tokens: Int[Tensor, "batch seq"],
    mask: Bool[Tensor, "batch seq"],
    layer: int,
) -> Float[Tensor, "batch d_vocab"]:
    """Log-probs after `tokens`, with resid_pre[layer] taken from `donor_tokens` wherever `mask` is True."""
    name = f"blocks.{layer}.hook_resid_pre"
    stored = {}

    def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
        stored["donor"] = resid.clone()

    def swap_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> Float[Tensor, "batch seq d_model"]:
        return t.where(mask[..., None], stored["donor"], resid)

    with model.hooks(fwd_hooks=[(name, store_hook)]):
        model(donor_tokens, stop_at_layer=layer + 1)
    with model.hooks(fwd_hooks=[(name, swap_hook)]):
        return last_logprobs(model, tokens)


if MAIN:
    tests.test_swap_activations(swap_activations, last_logprobs, gpt2)

# %%

if MAIN:
    SWAP_CONTINUATION = " After that,"
    pairs = utils.make_story_pairs(gpt2.tokenizer, "test", 150, seed=0)
    print("one pair:", pairs.story[0], "|", pairs.donor[0], "| same gender:", pairs.same[0], "\n")
    own_tokens, donor_tokens, same_tokens = (gpt2.to_tokens([s + SWAP_CONTINUATION for s in pairs[column]]) for column in ["story", "donor", "same"])
    n_real = lambda tokens: (tokens[:, 1:] != gpt2.tokenizer.pad_token_id).sum(1)
    stop, last = n_real(gpt2.to_tokens(pairs.story.tolist())), n_real(own_tokens)
    subject = t.tensor([gpt2.to_tokens(text).shape[1] for text in pairs.before], device=device)  # the token after `before`
    differs = own_tokens != donor_tokens
    assert (differs.sum(1) == 1).all() and (differs.float().argmax(1) == subject).all()  # one token differs: the subject
    
    she_id, he_id = gpt2.to_single_token(" she"), gpt2.to_single_token(" he")
    she_or_he = lambda logprobs: logprobs[:, she_id] - logprobs[:, he_id]
    female = t.tensor(pairs.female.tolist(), device=device)
    
    
    @t.no_grad()
    def pcd_she_or_he(stories: list[str]) -> Tensor:
        """The PCD's log-odds of she against he, from the full stop of each story."""
        _, stop_acts = last_token_logprobs_and_acts(gpt2, stories, SWAP_CONTINUATION, READ_LAYER)
        logprobs = gpt2_pcd((stop_acts - act_mean) / act_scale).log_softmax(-1)[:, PROBES.index(SWAP_CONTINUATION)]
        return logprobs[:, ANSWER_STRS.index(" she")] - logprobs[:, ANSWER_STRS.index(" he")]
    
    
    own, donor = she_or_he(last_logprobs(gpt2, own_tokens)), she_or_he(last_logprobs(gpt2, donor_tokens))
    stop_mask = place_mask("full stop", stop, last, own_tokens.shape[1])
    patched = she_or_he(swap_activations(gpt2, own_tokens, donor_tokens, stop_mask, READ_LAYER))
    pcd_own, pcd_donor = pcd_she_or_he(pairs.story.tolist()), pcd_she_or_he(pairs.donor.tolist())
    print(f"{'story':<8}{'full stop':<12}{'GPT-2':>7}{'PCD':>8}")
    for story_is_female in [True, False]:
        rows_ = female == story_is_female
        names = ("she", "he") if story_is_female else ("he", "she")
        print(f"{names[0]:<8}{names[0]:<12}{own[rows_].mean():>7.2f}{pcd_own[rows_].mean():>8.2f}")
        print(f"{names[0]:<8}{names[1]:<12}{patched[rows_].mean():>7.2f}{pcd_donor[rows_].mean():>8.2f}")
    print(f"\nAfter the swap, GPT-2 keeps the pronoun of its own story in {((patched > 0) == (own > 0)).float().mean():.0%} of the pairs.")
    print(f"The PCD follows the full stop in {((pcd_donor > 0) == ~female).float().mean():.0%}.")
    gap = (patched - donor).abs().mean()
    print(f"Same full stop, two stories: GPT-2's log-odds differ by {gap:.2f}. Any decoder that reads only the full stop misses one of them by at least {gap / 2:.2f}.")

# %%

if MAIN:
    MAP_PLACES = ["subject", "after the subject", "full stop", "continuation", "last token"]
    
    
    @t.no_grad()
    def place_activations(stories: list[str], before: list[str]) -> Float[Tensor, "n n_layers n_places d_model"]:
        """Mean residual stream over the tokens of each place, before every block."""
        chunks = []
        for start in range(0, len(stories), 250):
            batch = stories[start : start + 250]
            tokens = gpt2.to_tokens([s + SWAP_CONTINUATION for s in batch])
            where = dict(stop=n_real(gpt2.to_tokens(batch)), last=n_real(tokens), subject=t.tensor([gpt2.to_tokens(b).shape[1] for b in before[start : start + 250]], device=device))
            weights = t.stack([place_mask(p, seq_len=tokens.shape[1], **where).float() for p in MAP_PLACES], dim=1)
            weights = weights / weights.sum(-1, keepdim=True)
            stored = [None] * gpt2.cfg.n_layers
    
            def store_hook(resid: Float[Tensor, "batch seq d_model"], hook) -> None:
                stored[hook.layer()] = (weights @ resid).cpu()
    
            with gpt2.hooks(fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", store_hook) for layer in range(gpt2.cfg.n_layers)]):
                gpt2(tokens, stop_at_layer=gpt2.cfg.n_layers)
            chunks.append(t.stack(stored, dim=1))
        return t.cat(chunks)
    
    
    train_pairs = utils.make_story_pairs(gpt2.tokenizer, "train", 1000, seed=1)
    both = lambda frame: (frame.story.tolist() + frame.donor.tolist(), frame.before.tolist() * 2, t.tensor(frame.female.tolist() + (~frame.female).tolist()).float())
    fit_stories, fit_before, fit_labels = both(train_pairs)
    new_stories, new_before, new_labels = both(pairs)
    fit_acts, new_acts = place_activations(fit_stories, fit_before), place_activations(new_stories, new_before)
    
    n_layers = gpt2.cfg.n_layers
    read, used, used_same = (t.zeros(len(MAP_PLACES), n_layers) for _ in range(3))
    towards_other = female.float() * -2 + 1  # +1 if the other story is female, -1 if it is male
    full_switch = (towards_other * (donor - own)).mean()
    for p, place in enumerate(tqdm(MAP_PLACES, leave=False)):
        mask = place_mask(place, stop, last, own_tokens.shape[1], subject)
        for layer in range(n_layers):
            read[p, layer] = readout_accuracy(fit_acts[:, layer, p], fit_labels, new_acts[:, layer, p], new_labels)
            for source, result in [(donor_tokens, used), (same_tokens, used_same)]:
                swapped = she_or_he(swap_activations(gpt2, own_tokens, source, mask, layer))
                result[p, layer] = (towards_other * (swapped - own)).mean() / full_switch
    utils.plot_read_and_used(read.numpy(), used.numpy(), MAP_PLACES, READ_LAYER, "Is the subject she or he? What you can read, and what GPT-2 uses")
    print(f"Control: swapping in another subject of the SAME gender moves GPT-2 by at most {used_same.abs().max():.2f} of the full switch on average, at any place and layer.")

# %%

if MAIN:
    story, c, place = "The nurse lost her keys at the station.", concepts[0], "everywhere"  # concepts[0] is `she`
    edit = lambda a: a - c["v"]
    
    story_act, before = get_acts_and_behaviour([story])
    after = behaviour_under_edit(gpt2, [story], edit, place)
    with t.no_grad():
        pcd_before, pcd_after = (gpt2_pcd((a - act_mean) / act_scale).log_softmax(-1) for a in (story_act, edit(story_act)))
    print(f"{story}   (removing {c['name']}: {place})\n")
    for question in PRONOUNS:
        print(f"{PROBES[question]!r}")
        print(f"  GPT-2 before: {top_answers(before[0, question])}\n  GPT-2 after:  {top_answers(after[0, question])}")
        print(f"  PCD before:   {top_answers(pcd_before[0, question])}\n  PCD after:    {top_answers(pcd_after[0, question])}")

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
    "Q5": "",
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
        "Q1": Interval("b", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Interval("d", points=3),
        "Q4": Interval("b", points=3),
        "Q5": Interval("e", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [0.01, 0.03, 0.1, 0.25],
        "Q2": [0.1, 0.2, 0.35, 0.5],
        "Q3": [0.05, 0.15, 0.3, 0.6],
        "Q4": [0.03, 0.1, 0.2, 0.3],
        "Q5": [0.1, 0.35, 0.6, 0.9],
    }
    q = {}
    
    # Q1: two slots in the planted world, and where the error sits
    t.manual_seed(0)
    pcd_k2 = PCD(D_MODEL, N_LATENTS, 2, N_QUESTIONS, N_ANSWERS).to(device)
    train_bottleneck(pcd_k2, pcd_loss, train_acts, train_behaviour)
    story_kl = lambda model: (test_behaviour.exp() * (test_behaviour - model(test_acts).log_softmax(-1))).sum(-1).mean(-1).cpu()
    with t.no_grad():
        kl_k2, kl_k4 = story_kl(pcd_k2), story_kl(pcd)
    q["Q1"] = kl_k2.mean().item()
    crowded = test_concepts.sum(-1) > 2
    print(f"Q1 detail: at most two active concepts ({(~crowded).float().mean():.0%} of examples): KL {kl_k4[~crowded].mean():.3f} with k = 4, {kl_k2[~crowded].mean():.3f} with k = 2")
    print(f"           three or more ({crowded.float().mean():.0%}): KL {kl_k4[crowded].mean():.3f} with k = 4, {kl_k2[crowded].mean():.3f} with k = 2")
    
    # Q2: an SAE on loud features of size 1.0 to 1.5
    q2_train, _, _ = sample_planted(world, 20_000, seed=1, loud_scale=(1.0, 1.5), p_concept=0.25)
    q2_train = q2_train.to(device)
    t.manual_seed(0)
    sae_q2 = TopKSAE(D_MODEL, N_LATENTS, K).to(device)
    train_bottleneck(sae_q2, sae_loss, q2_train)
    with t.no_grad():
        q2_alive = (sae_q2.encode(q2_train) > 0).any(0)
    q["Q2"] = subspace_energy(sae_q2.W_enc, world, q2_alive)[0]
    
    
    # Q3: a PCD that reads the last token of " After that,"
    def last_token_acts(stories: list[str]) -> Tensor:
        batches = [[s + SWAP_CONTINUATION for s in stories[i : i + 250]] for i in range(0, len(stories), 250)]
        return t.cat([last_token_logprobs_and_acts(gpt2, batch, "", READ_LAYER)[1] for batch in batches])
    
    
    she, question = concepts[0], PROBES.index(SWAP_CONTINUATION)
    she_odds = lambda logprobs: pronoun_log_odds(logprobs, "she")  # columns: after " After that,", after " That made"
    last_train, last_test = last_token_acts(train_prompts), last_token_acts(test_prompts)
    last_mean = last_train.mean(0)
    last_scale = (last_train - last_mean).norm(dim=-1).mean() / d_gpt2**0.5
    to_input = lambda raw: (raw - last_mean) / last_scale
    t.manual_seed(0)
    last_pcd = PCD(d_gpt2, GPT2_LATENTS, GPT2_K, 1, N_GPT2_ANSWERS).to(device)
    train_bottleneck(last_pcd, pcd_loss, to_input(last_train), gpt2_train_behaviour[:, [question]], **train_kwargs)
    with t.no_grad():
        z_last_train, z_last_test = last_pcd.encode(to_input(last_train)), last_pcd.encode(to_input(last_test))
        j_last, _ = best_latent_auroc(z_last_train.cpu(), train_groups["she"], z_last_test.cpu(), test_groups["she"])
        v_last = concept_vector(last_train, z_last_train, j_last)
        rows_last = (z_last_test[:, j_last] > 0).nonzero().squeeze(-1)[:150]
        full_size = lambda raw: last_pcd(to_input(raw)).log_softmax(-1).expand(-1, N_PROBES, -1)  # same answer in every question slot
        predicted = (she_odds(full_size(last_test[rows_last] - v_last)) - she_odds(full_size(last_test[rows_last])))[:, 0].mean()
    edited = behaviour_under_edit(gpt2, [test_prompts[i] for i in rows_last.tolist()], lambda a: a - v_last, "last token")
    actual = (she_odds(edited) - she_odds(gpt2_test_behaviour[rows_last]))[:, 0].mean()
    q["Q3"] = (actual / predicted).item()
    print(f"Q3 detail: the new PCD predicts {predicted:.2f}, GPT-2 changes by {actual:.2f}")
    
    # Q4: half the vector
    half = behaviour_under_edit(gpt2, she["prompts"], lambda a: a - 0.5 * she["v"], "everywhere")
    q["Q4"] = mean_kl(she["clean"], half)
    print(f"Q4 detail: log-odds of she, half the vector {(she_odds(half) - she_odds(she['clean'])).mean():.2f}, the whole vector {she_odds(she['clean'] + she['changes']['everywhere']['vector']).mean() - she_odds(she['clean']).mean():.2f}")
    
    # Q5: plural stories where the latent is off
    she_off = (gpt2_z_test[:, she["latent"]] == 0).cpu() & (test_groups["they"] > 0)
    q5_rows = she_off.nonzero().squeeze(-1)[:150].tolist()
    q5_clean = gpt2_test_behaviour[q5_rows]
    q5_edited = behaviour_under_edit(gpt2, [test_prompts[i] for i in q5_rows], lambda a: a - she["v"], "everywhere")
    q5_drop = (she_odds(q5_edited) - she_odds(q5_clean)).mean()
    lesson_drop = (she_odds(she["clean"] + she["changes"]["everywhere"]["vector"]) - she_odds(she["clean"])).mean()
    q["Q5"] = (q5_drop / lesson_drop).item()
    print(f"Q5 detail: {len(q5_rows)} stories, log-odds of she change by {q5_drop:.2f} (lesson: {lesson_drop:.2f}), mean KL {mean_kl(q5_clean, q5_edited):.3f}\n")
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}")
        assert letter(value, EDGES[name]) == quiz.questions[name].key, name
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1": [("k = 4", kl_k4.mean().item())],
        "Q2": [("loud 2-4", 0.03), ("loud 0.3-0.6", 0.58)],
        "Q3": [("full stop", 0.17)],
        "Q4": [("whole vector", mean_kl(she["clean"], she["clean"] + she["changes"]["everywhere"]["vector"]))],
        "Q5": [("lesson", 1.0)],
    }
    TITLES = {"Q1": "KL, k = 2", "Q2": "SAE energy on concepts", "Q3": "actual / predicted", "Q4": "KL, half the vector", "Q5": "drop / drop in the lesson"}
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.0), constrained_layout=True)
    for ax, (name, value) in zip(axes, q.items()):
        edges = EDGES[name]
        right = max(edges[-1] * 1.4, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
        bounds = [0, *edges, right]
        for i, edge in enumerate(edges):
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE[name]:
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlabel=TITLES[name], xlim=(0, right), ylim=(0, 1), yticks=[])
    print("The written key matches these runs.")
    plt.show()

# %%
