# %%


MAIN = __name__ == "__main__"

# %%

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from torch import nn
import torch.nn.functional as F

chapter = "chapter5_modern_architectures"
section = "part5_state_tracking"
root_dir = Path(__file__).resolve().parents[3]
exercises_dir = root_dir / chapter / "exercises"
assets_dir = exercises_dir / section / "media"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_state_tracking.tests as tests
from part5_state_tracking.mamba_backbone import MambaConfig, TinyMambaModel, discretize_selective_scan

# The models here are tiny, so a few CPU threads are faster than many.
t.set_num_threads(min(4, t.get_num_threads()))
SAVE_FIGURES = True


@dataclass(frozen=True)
class StateTrackingBatch:
    tokens: t.Tensor
    states: t.Tensor
    task: str
    vocab: dict[int, str]

# %%

def generate_bracket_depth_task(
    batch: int,
    seq_len: int,
    *,
    max_depth: int = 3,
    seed: int = 0,
) -> StateTrackingBatch:
    """Generate bracket actions labelled by the bounded nonnegative stack depth."""

    generator = t.Generator().manual_seed(seed)
    tokens = t.zeros(batch, seq_len, dtype=t.long)
    states = t.zeros(batch, seq_len, dtype=t.long)
    depth = t.zeros(batch, dtype=t.long)

    for pos in range(seq_len):
        proposed_open = t.randint(0, 2, (batch,), generator=generator).bool()
        must_open = depth == 0
        must_close = depth == max_depth
        open_token = (proposed_open | must_open) & ~must_close
        depth = depth + t.where(open_token, t.ones_like(depth), -t.ones_like(depth))
        tokens[:, pos] = open_token.long()
        states[:, pos] = depth

    return StateTrackingBatch(
        tokens=tokens,
        states=states,
        task="bracket_depth",
        vocab={0: ")", 1: "("},
    )

# %%

if MAIN:
    tests.test_generate_bracket_depth_task_is_bounded_and_consistent(
        generate_bracket_depth_task
    )

if MAIN:
    cold_open = generate_bracket_depth_task(batch=1, seq_len=24, max_depth=3, seed=7)
if MAIN:
    deltas = t.where(cold_open.tokens.bool(), 1, -1)
if MAIN:
    exact = t.equal(cold_open.states, deltas.cumsum(dim=-1))
if MAIN:
    actions = "".join(cold_open.vocab[int(token)] for token in cold_open.tokens[0])
if MAIN:
    print("actions:", actions)
if MAIN:
    print("depths: ", " ".join(map(str, cold_open.states[0].tolist())))
if MAIN:
    print(
        f"exact recurrence: {exact}; bounds: "
        f"[{cold_open.states.min().item()}, {cold_open.states.max().item()}]"
    )

if MAIN:
    fig, ax = plt.subplots(figsize=(10, 2.8))
if MAIN:
    positions = t.arange(cold_open.tokens.shape[1])
if MAIN:
    ax.step(positions, cold_open.states[0], where="mid", linewidth=2.2, color="#176b87")
if MAIN:
    open_mask = cold_open.tokens[0].bool()
if MAIN:
    ax.scatter(
        positions[open_mask], cold_open.states[0, open_mask],
        color="#d1495b", edgecolor="white", linewidth=0.7, label="(", zorder=3,
    )
if MAIN:
    ax.scatter(
        positions[~open_mask], cold_open.states[0, ~open_mask],
        color="#3f51b5", edgecolor="white", linewidth=0.7, label=")", zorder=3,
    )
if MAIN:
    ax.set(title="Exact bracket-depth trajectory", xlabel="position", ylabel="depth")
if MAIN:
    ax.set_yticks(range(4))
if MAIN:
    ax.grid(axis="y", alpha=0.2)
if MAIN:
    ax.legend(title="action", frameon=False, ncol=2)
if MAIN:
    plt.show()

# %%

class TinyMambaStateClassifier(nn.Module):
    """Tiny supervised Mamba organism for bracket-depth state tracking."""

    def __init__(self, num_states: int = 4):
        super().__init__()
        config = MambaConfig(
            vocab_size=2,
            d_model=32,
            d_inner=64,
            d_state=8,
            d_conv=3,
            dt_rank=4,
            num_layers=1,
            tie_word_embeddings=False,
        )
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def encode(self, input_ids: t.Tensor) -> t.Tensor:
        hidden_states, _ = self.backbone(input_ids)
        return hidden_states

    def forward(
        self,
        input_ids: t.Tensor,
        *,
        return_hidden_states: bool = False,
    ) -> t.Tensor | tuple[t.Tensor, t.Tensor]:
        hidden_states = self.encode(input_ids)
        logits = self.head(hidden_states)
        if return_hidden_states:
            return logits, hidden_states
        return logits

def train_state_tracker_cpu(
    *,
    steps: int = 160,
    batch_size: int = 64,
    seq_len: int = 16,
    max_depth: int = 3,
    seed: int = 0,
) -> tuple[TinyMambaStateClassifier, list[float]]:
    """Train the section 5.3 tiny Mamba path on exact bracket-depth labels."""

    t.manual_seed(seed)
    model = TinyMambaStateClassifier(num_states=max_depth + 1).cpu()
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    losses: list[float] = []

    model.train()
    for step in range(steps):
        batch = generate_bracket_depth_task(
            batch=batch_size,
            seq_len=seq_len,
            max_depth=max_depth,
            seed=seed + step,
        )
        logits = model(batch.tokens)
        loss = F.cross_entropy(
            logits.flatten(0, 1),
            batch.states.flatten(),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))

    return model.eval(), losses

# %%

if MAIN:
    tests.test_mamba_state_tracker_shapes(TinyMambaStateClassifier)
if MAIN:
    tests.test_cpu_training_reduces_loss(train_state_tracker_cpu)

if MAIN:
    model, training_losses = train_state_tracker_cpu(
        steps=160,
        batch_size=64,
        seq_len=16,
        max_depth=3,
        seed=0,
    )


@t.inference_mode()
def evaluate_tracker(model, *, seq_len: int, seed: int, batch_size: int = 128, max_depth: int = 3):
    batch = generate_bracket_depth_task(
        batch=batch_size,
        seq_len=seq_len,
        max_depth=max_depth,
        seed=seed,
    )
    logits = model(batch.tokens)
    predictions = logits.argmax(dim=-1)
    accuracy = predictions.eq(batch.states).float().mean().item()
    late_accuracy = predictions[:, -8:].eq(batch.states[:, -8:]).float().mean().item()
    position_accuracy = predictions.eq(batch.states).float().mean(dim=0)
    return batch, logits, accuracy, late_accuracy, position_accuracy


if MAIN:
    id_batch, id_logits, id_accuracy, id_late_accuracy, id_position_accuracy = evaluate_tracker(
        model, seq_len=16, seed=1000
    )
if MAIN:
    ood_batch, ood_logits, ood_accuracy, ood_late_accuracy, ood_position_accuracy = evaluate_tracker(
        model, seq_len=32, seed=2000
    )
if MAIN:
    majority_baseline = (
        t.bincount(ood_batch.states.flatten(), minlength=4).max().item()
        / ood_batch.states.numel()
    )
if MAIN:
    print(f"loss: {training_losses[0]:.3f} -> {training_losses[-1]:.3f}")
if MAIN:
    print(f"ID length 16 accuracy: {id_accuracy:.3f}")
if MAIN:
    print(f"OOD length 32 accuracy: {ood_accuracy:.3f}")
if MAIN:
    print(f"OOD final-8 accuracy: {ood_late_accuracy:.3f}")
if MAIN:
    print(f"majority-depth baseline: {majority_baseline:.3f}")

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
if MAIN:
    axes[0].plot(training_losses, color="#176b87")
if MAIN:
    axes[0].set(title="Training curve", xlabel="optimizer step", ylabel="cross-entropy")
if MAIN:
    axes[1].plot(range(16), id_position_accuracy, label="ID length 16", color="#176b87")
if MAIN:
    axes[1].plot(range(32), ood_position_accuracy, label="OOD length 32", color="#d1495b")
if MAIN:
    axes[1].axhline(majority_baseline, color="#555555", linestyle="--", label="majority")
if MAIN:
    axes[1].set(title="Accuracy by position", xlabel="position", ylabel="accuracy", ylim=(0, 1.03))
if MAIN:
    axes[1].legend(frameon=False)
if MAIN:
    fig.tight_layout()
if MAIN:
    plt.show()

# %%

def generate_parity_task(batch: int, seq_len: int, *, seed: int = 0) -> StateTrackingBatch:
    """Random bits labelled by the parity of the 1s seen so far (inclusive)."""
    generator = t.Generator().manual_seed(seed)
    tokens = t.randint(0, 2, (batch, seq_len), generator=generator)
    states = tokens.cumsum(dim=-1) % 2
    return StateTrackingBatch(tokens=tokens, states=states, task="parity", vocab={0: "0", 1: "1"})


if MAIN:
    tests.test_generate_parity_task(generate_parity_task)
    example = generate_parity_task(batch=1, seq_len=12, seed=0)
    print("bits:  ", " ".join(map(str, example.tokens[0].tolist())))
    print("parity:", " ".join(map(str, example.states[0].tolist())))

# %%

def negative_eigenvalue_discretization(u, delta, A_log, B) -> tuple[t.Tensor, t.Tensor]:
    """Like discretize_selective_scan, but with the transition rescaled from (0, 1) to (-1, 1)."""
    a_bar, b_bar = discretize_selective_scan(u, delta, A_log, B)
    return 2 * a_bar - 1, b_bar


def allow_negative_eigenvalues(model: TinyMambaStateClassifier) -> TinyMambaStateClassifier:
    """Install negative_eigenvalue_discretization on every block, and return the model."""
    for block in model.backbone.layers:
        block.discretize = negative_eigenvalue_discretization
    return model


if MAIN:
    tests.test_negative_eigenvalue_discretization(negative_eigenvalue_discretization)

# %%

class TinyTransformerClassifier(nn.Module):
    """Two-layer causal Transformer with sinusoidal positions and one state prediction per token."""

    def __init__(self, num_states: int, d_model: int = 24, num_layers: int = 2, num_heads: int = 4, d_mlp: int = 48):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(2, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, d_mlp, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, num_states)

    def positions(self, seq_len: int) -> t.Tensor:
        position = t.arange(seq_len, dtype=t.float32)[:, None]
        index = t.arange(0, self.d_model, 2, dtype=t.float32)
        angle = position / 10000 ** (index / self.d_model)
        encoding = t.zeros(seq_len, self.d_model)
        encoding[:, 0::2] = t.sin(angle)
        encoding[:, 1::2] = t.cos(angle)
        return encoding

    def forward(self, input_ids: t.Tensor) -> t.Tensor:
        seq_len = input_ids.shape[1]
        hidden = self.embed(input_ids) + self.positions(seq_len).to(input_ids.device)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=input_ids.device)
        return self.head(self.encoder(hidden, mask=mask, is_causal=True))


if MAIN:
    tests.test_tiny_transformer_classifier(TinyTransformerClassifier)
    for name, candidate in [
        ("Mamba", TinyMambaStateClassifier(num_states=2)),
        ("Transformer", TinyTransformerClassifier(num_states=2)),
    ]:
        print(f"{name:<12} {sum(p.numel() for p in candidate.parameters()):,} parameters")

# %%

TASKS = {
    "bracket depth": (lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=3, seed=seed), 4),
    "parity": (lambda batch, seq_len, seed: generate_parity_task(batch, seq_len, seed=seed), 2),
}
MODEL_KINDS = ["Mamba", "Mamba, negative eigenvalues", "Transformer"]
TEST_LENGTHS = (16, 32, 64, 128)
SWEEP_SEEDS = (0, 1, 2)


def build_model(kind: str, num_states: int, seed: int) -> nn.Module:
    t.manual_seed(seed)
    if kind == "Transformer":
        return TinyTransformerClassifier(num_states)
    model = TinyMambaStateClassifier(num_states)
    return allow_negative_eigenvalues(model) if kind == "Mamba, negative eigenvalues" else model


def train_on_task(model, make_batch, *, steps=300, batch_size=64, seq_len=16, seed=0, shuffle_labels=False):
    """Section 2's training loop for any model and task; returns the model in eval mode."""
    optimizer = t.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    shuffler = t.Generator().manual_seed(seed + 12345)
    model.train()
    for step in range(steps):
        batch = make_batch(batch_size, seq_len, seed * 100_000 + step)
        labels = batch.states
        if shuffle_labels:
            labels = labels.flatten()[t.randperm(labels.numel(), generator=shuffler)].view_as(labels)
        loss = F.cross_entropy(model(batch.tokens).flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


@t.inference_mode()
def accuracy_at_length(model, make_batch, seq_len: int, *, seed: int = 999, batch_size: int = 256) -> float:
    batch = make_batch(batch_size, seq_len, seed)
    return model(batch.tokens).argmax(dim=-1).eq(batch.states).float().mean().item()


@t.inference_mode()
def majority_at_length(make_batch, seq_len: int, *, seed: int = 999, batch_size: int = 256) -> float:
    states = make_batch(batch_size, seq_len, seed).states
    return t.bincount(states.flatten()).max().item() / states.numel()


def length_sweep(task: str, lengths=TEST_LENGTHS, seeds=SWEEP_SEEDS):
    """Train every model kind on `task` at length 16 for each seed; return accuracies, models and controls."""
    make_batch, num_states = TASKS[task]
    accuracy = {kind: t.zeros(len(seeds), len(lengths)) for kind in MODEL_KINDS}
    models = {kind: [] for kind in MODEL_KINDS}
    for kind in MODEL_KINDS:
        for row, seed in enumerate(seeds):
            model = train_on_task(build_model(kind, num_states, seed), make_batch, seed=seed)
            models[kind].append(model)
            accuracy[kind][row] = t.tensor([accuracy_at_length(model, make_batch, n) for n in lengths])
    shuffled = train_on_task(
        build_model("Mamba, negative eigenvalues", num_states, 0), make_batch, seed=0, shuffle_labels=True
    )
    controls = {
        "majority class": [majority_at_length(make_batch, n) for n in lengths],
        "shuffled labels": [accuracy_at_length(shuffled, make_batch, n) for n in lengths],
    }
    return accuracy, models, controls

# %%

if MAIN:
    sweep = {task: length_sweep(task) for task in TASKS}
    for task, (accuracy, _, controls) in sweep.items():
        print(f"\n{task}: token accuracy, mean (min to max) over seeds {SWEEP_SEEDS}")
        print(f"{'':<30}" + "".join(f"{n:>20}" for n in TEST_LENGTHS))
        for kind in MODEL_KINDS:
            cells = [
                f"{acc.mean():.3f} ({acc.min():.3f}-{acc.max():.3f})" for acc in accuracy[kind].T
            ]
            print(f"{kind:<30}" + "".join(f"{c:>20}" for c in cells))
        for name, values in controls.items():
            print(f"{name:<30}" + "".join(f"{v:>20.3f}" for v in values))

# %%

if MAIN:
    colors = {"Mamba": "#176b87", "Mamba, negative eigenvalues": "#d1495b", "Transformer": "#e9a03b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (task, (accuracy, _, controls)) in zip(axes, sweep.items()):
        for kind in MODEL_KINDS:
            mean = accuracy[kind].mean(dim=0)
            ax.plot(TEST_LENGTHS, mean, marker="o", color=colors[kind], label=kind)
            ax.fill_between(
                TEST_LENGTHS, accuracy[kind].min(dim=0).values, accuracy[kind].max(dim=0).values,
                color=colors[kind], alpha=0.18,
            )
        ax.plot(TEST_LENGTHS, controls["majority class"], color="#555555", linestyle="--", label="majority class")
        ax.plot(TEST_LENGTHS, controls["shuffled labels"], color="#555555", linestyle=":", marker="x", label="shuffled labels")
        ax.axvline(16, color="#999999", linewidth=0.8)
        ax.set(xscale="log", xticks=TEST_LENGTHS, xticklabels=[str(n) for n in TEST_LENGTHS],
               title=f"{task}", xlabel="test length (trained at 16)", ylim=(0.2, 1.03))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("token accuracy (mean over 3 seeds, band = range)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Which models track state beyond their training length?")
    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(assets_dir / "mamba_state_tracking_signature.png", dpi=150, bbox_inches="tight")
    plt.show()

# %%

# Change these values and rerun this cell.
if MAIN:
    PLAY_SEQ_LEN = 24
    PLAY_SEED = 3100
    play_batch, play_logits, play_accuracy, play_late, play_position_accuracy = evaluate_tracker(
        model, seq_len=PLAY_SEQ_LEN, seed=PLAY_SEED
    )
    below = (play_position_accuracy < 0.8).nonzero(as_tuple=False).flatten()
    first_below = None if below.numel() == 0 else int(below[0])
    print(f"length {PLAY_SEQ_LEN} accuracy: {play_accuracy:.3f}")
    print(f"final-8 accuracy: {play_late:.3f}")
    print(f"first position below 0.8: {first_below}")
    plt.figure(figsize=(9, 2.8))
    plt.plot(play_position_accuracy, color="#176b87")
    plt.axhline(0.8, color="#d1495b", linestyle="--")
    plt.ylim(0, 1.03)
    plt.xlabel("position")
    plt.ylabel("accuracy")
    plt.title("Where does length generalization weaken?")
    plt.show()

# %%

@dataclass(frozen=True)
class StateProbe:
    """Standardized linear probe over flattened recurrent SSM states."""

    mean: t.Tensor
    scale: t.Tensor
    weight: t.Tensor
    bias: t.Tensor

@t.inference_mode()
def collect_recurrent_states(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
) -> tuple[t.Tensor, t.Tensor]:
    """Run cached one-token steps and collect logits plus the first-layer SSM state."""

    cache = None
    logits_by_position: list[t.Tensor] = []
    states_by_position: list[t.Tensor] = []
    for position in range(tokens.shape[1]):
        hidden, cache = model.backbone(
            tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        assert cache is not None and len(cache) == 1
        logits_by_position.append(model.head(hidden))
        states_by_position.append(cache[0].ssm_state.flatten(start_dim=1))

    return t.cat(logits_by_position, dim=1), t.stack(states_by_position, dim=1)

def fit_state_probe(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    *,
    num_classes: int | None = None,
    ridge: float = 1e-2,
    shuffle_labels: bool = False,
    seed: int = 0,
) -> StateProbe:
    """Fit a standardized closed-form ridge probe to recurrent SSM states."""

    if recurrent_states.shape[:-1] != labels.shape:
        raise ValueError("recurrent state leading dimensions must match labels")
    x = recurrent_states.flatten(0, -2).float()
    y = labels.flatten().long()
    if num_classes is None:
        num_classes = int(labels.max().item()) + 1
    if shuffle_labels:
        generator = t.Generator(device=y.device).manual_seed(seed)
        y = y[t.randperm(y.numel(), generator=generator, device=y.device)]

    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    standardized = (x - mean) / scale
    design = t.cat([standardized, t.ones(x.shape[0], 1, device=x.device)], dim=-1)
    targets = F.one_hot(y, num_classes=num_classes).float()
    penalty = t.eye(design.shape[-1], device=x.device, dtype=x.dtype)
    penalty[-1, -1] = 0.0
    solution = t.linalg.solve(
        design.T @ design + ridge * penalty,
        design.T @ targets,
    )
    return StateProbe(
        mean=mean,
        scale=scale,
        weight=solution[:-1],
        bias=solution[-1],
    )

def state_probe_logits(recurrent_states: t.Tensor, probe: StateProbe) -> t.Tensor:
    standardized = (recurrent_states.float() - probe.mean) / probe.scale
    return standardized @ probe.weight + probe.bias

def state_probe_accuracy(
    recurrent_states: t.Tensor,
    labels: t.Tensor,
    probe: StateProbe,
    mask: t.Tensor | None = None,
) -> float:
    predictions = state_probe_logits(recurrent_states, probe).argmax(dim=-1)
    if mask is not None:
        predictions = predictions[mask]
        labels = labels[mask]
    return float(predictions.eq(labels).float().mean().item())

# %%

if MAIN:
    tests.test_collect_recurrent_states_matches_full_forward(collect_recurrent_states)
if MAIN:
    tests.test_state_probe_recovers_exact_control(fit_state_probe, state_probe_accuracy)

if MAIN:
    probe_train_batch = generate_bracket_depth_task(96, 16, max_depth=3, seed=4000)
if MAIN:
    probe_id_batch = generate_bracket_depth_task(96, 16, max_depth=3, seed=4001)
if MAIN:
    probe_ood_batch = generate_bracket_depth_task(96, 32, max_depth=3, seed=4002)

if MAIN:
    _, probe_train_states = collect_recurrent_states(model, probe_train_batch.tokens)
if MAIN:
    _, probe_id_states = collect_recurrent_states(model, probe_id_batch.tokens)
if MAIN:
    _, probe_ood_states = collect_recurrent_states(model, probe_ood_batch.tokens)

if MAIN:
    state_probe = fit_state_probe(probe_train_states, probe_train_batch.states)
if MAIN:
    shuffled_probe = fit_state_probe(
        probe_train_states,
        probe_train_batch.states,
        shuffle_labels=True,
        seed=77,
    )
if MAIN:
    late_mask = t.zeros_like(probe_ood_batch.states, dtype=t.bool)
if MAIN:
    late_mask[:, 16:] = True
if MAIN:
    probe_metrics = {
        "train": state_probe_accuracy(probe_train_states, probe_train_batch.states, state_probe),
        "heldout_id": state_probe_accuracy(probe_id_states, probe_id_batch.states, state_probe),
        "ood_all": state_probe_accuracy(probe_ood_states, probe_ood_batch.states, state_probe),
        "ood_late": state_probe_accuracy(
            probe_ood_states, probe_ood_batch.states, state_probe, late_mask
        ),
        "shuffled_ood": state_probe_accuracy(
            probe_ood_states, probe_ood_batch.states, shuffled_probe
        ),
    }
if MAIN:
    for name, value in probe_metrics.items():
        print(f"{name:>13}: {value:.3f}")

# %%

@t.inference_mode()
def cache_after_position(
    model: TinyMambaStateClassifier,
    tokens: t.Tensor,
    position: int,
):
    """Return the recurrent cache after consuming tokens through `position`."""

    if not 0 <= position < tokens.shape[1]:
        raise ValueError("position is outside the sequence")
    cache = None
    for index in range(position + 1):
        _, cache = model.backbone(
            tokens[:, index : index + 1],
            states=cache,
            use_cache=True,
        )
    assert cache is not None
    return cache

def transplant_ssm_state(source_cache, donor_cache):
    """Copy only the donor SSM state, preserving the source convolutional history."""

    if len(source_cache) != 1 or len(donor_cache) != 1:
        raise ValueError("this lesson expects a one-layer tiny Mamba")
    state_type = type(source_cache[0])
    return (
        state_type(
            conv_state=source_cache[0].conv_state,
            ssm_state=donor_cache[0].ssm_state,
        ),
    )

def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
    """Add a random SSM-state delta with the transplant delta's exact norm."""

    source_state = source_cache[0]
    target_delta = donor_cache[0].ssm_state - source_state.ssm_state
    generator = t.Generator(device=target_delta.device).manual_seed(seed)
    random_delta = t.randn(
        target_delta.shape,
        generator=generator,
        device=target_delta.device,
        dtype=target_delta.dtype,
    )
    random_delta = random_delta / random_delta.norm().clamp_min(1e-8)
    random_delta = random_delta * target_delta.norm()
    state_type = type(source_state)
    return (
        state_type(
            conv_state=source_state.conv_state,
            ssm_state=source_state.ssm_state + random_delta,
        ),
    )

@t.inference_mode()
def continue_from_cache(
    model: TinyMambaStateClassifier,
    suffix_tokens: t.Tensor,
    cache,
) -> t.Tensor:
    """Continue cached Mamba inference and return one logit vector per suffix token."""

    outputs: list[t.Tensor] = []
    for position in range(suffix_tokens.shape[1]):
        hidden, cache = model.backbone(
            suffix_tokens[:, position : position + 1],
            states=cache,
            use_cache=True,
        )
        outputs.append(model.head(hidden))
    return t.cat(outputs, dim=1)

def make_matched_state_pair() -> tuple[t.Tensor, t.Tensor, int]:
    """Return prefixes with different depths but identical local history and suffix."""

    source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    return source, donor, 5

@t.inference_mode()
def run_state_transplant(
    model: TinyMambaStateClassifier,
    source_tokens: t.Tensor,
    donor_tokens: t.Tensor,
    edit_position: int,
    *,
    random_seed: int = 0,
) -> dict[str, t.Tensor | float]:
    """Compare an exact donor-state transplant with a matched random SSM edit."""

    conv_width = model.backbone.config.d_conv - 1
    local_start = max(0, edit_position - conv_width + 1)
    if not t.equal(
        source_tokens[:, local_start : edit_position + 1],
        donor_tokens[:, local_start : edit_position + 1],
    ):
        raise ValueError("source and donor must share the convolutional history at the edit")
    if not t.equal(source_tokens[:, edit_position + 1 :], donor_tokens[:, edit_position + 1 :]):
        raise ValueError("source and donor must share the suffix after the edit")

    source_cache = cache_after_position(model, source_tokens, edit_position)
    donor_cache = cache_after_position(model, donor_tokens, edit_position)
    suffix = source_tokens[:, edit_position + 1 :]
    patched_cache = transplant_ssm_state(source_cache, donor_cache)
    random_cache = matched_random_state_edit(
        source_cache,
        donor_cache,
        seed=random_seed,
    )

    source_logits = model(source_tokens)[:, edit_position + 1 :]
    donor_logits = model(donor_tokens)[:, edit_position + 1 :]
    patched_logits = continue_from_cache(model, suffix, patched_cache)
    random_logits = continue_from_cache(model, suffix, random_cache)
    donor_states = t.where(donor_tokens.bool(), 1, -1).cumsum(dim=-1)[:, edit_position + 1 :]

    def score(logits: t.Tensor) -> tuple[float, float]:
        probabilities = logits.softmax(dim=-1)
        predictions = probabilities.argmax(dim=-1)
        accuracy = predictions.eq(donor_states).float().mean().item()
        target_probability = probabilities.gather(-1, donor_states[..., None]).mean().item()
        return float(accuracy), float(target_probability)

    source_match, source_probability = score(source_logits)
    patched_match, patched_probability = score(patched_logits)
    random_match, random_probability = score(random_logits)
    return {
        "source_logits": source_logits,
        "donor_logits": donor_logits,
        "patched_logits": patched_logits,
        "random_logits": random_logits,
        "donor_states": donor_states,
        "source_match": source_match,
        "source_target_probability": source_probability,
        "patched_match": patched_match,
        "patched_target_probability": patched_probability,
        "random_match": random_match,
        "random_target_probability": random_probability,
    }

# %%

if MAIN:
    tests.test_state_transplant_matches_donor_dynamics(
        run_state_transplant,
        make_matched_state_pair,
    )

if MAIN:
    source_tokens, donor_tokens, edit_position = make_matched_state_pair()
if MAIN:
    transplant = run_state_transplant(
        model,
        source_tokens,
        donor_tokens,
        edit_position,
        random_seed=0,
    )
if MAIN:
    print(f"source donor-trajectory match: {transplant['source_match']:.3f}")
if MAIN:
    print(f"targeted transplant donor-trajectory match: {transplant['patched_match']:.3f}")
if MAIN:
    print(f"matched random donor-trajectory match: {transplant['random_match']:.3f}")
if MAIN:
    print(f"targeted mean donor-state probability: {transplant['patched_target_probability']:.3f}")
if MAIN:
    print(f"random mean donor-state probability: {transplant['random_target_probability']:.6f}")

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 2]})
    names = ["source\n(no edit)", "exact\ntransplant", "random edit\n(same norm)"]
    values = [transplant["source_match"], transplant["patched_match"], transplant["random_match"]]
    bars = axes[0].bar(names, values, color=["#777777", "#176b87", "#d1495b"])
    axes[0].bar_label(bars, fmt="%.3f", padding=3)
    axes[0].set(title="Future matches the donor's depth", ylabel="fraction of the 8 future tokens", ylim=(0, 1.15))
    trajectory_matrix = t.stack([
        transplant["donor_states"][0],
        transplant["source_logits"].argmax(dim=-1)[0],
        transplant["patched_logits"].argmax(dim=-1)[0],
        transplant["random_logits"].argmax(dim=-1)[0],
    ])
    image = axes[1].imshow(trajectory_matrix, aspect="auto", cmap="viridis", vmin=0, vmax=3)
    axes[1].set(title="Predicted depth after the edit", xlabel="steps after the edit",
                yticks=range(4), yticklabels=["donor (truth)", "source", "exact transplant", "random edit"])
    for row in range(trajectory_matrix.shape[0]):
        for col in range(trajectory_matrix.shape[1]):
            axes[1].text(col, row, int(trajectory_matrix[row, col]), ha="center", va="center", color="white")
    fig.colorbar(image, ax=axes[1], ticks=range(4), shrink=0.8)
    fig.tight_layout()
    plt.show()

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # a ranking such as "TRANSFORMER < MAMBA = NEGATIVE"
        "Q3": "",
        "Q4": "",
        "Q5": "",  # "yes" or "no"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    quiz = Quiz({
        "Q1": Interval("d", points=3),
        "Q2": Ranking("MAMBA = TRANSFORMER < NEGATIVE"),
        "Q3": Interval("e", points=4),
        "Q4": Interval("c", points=4),
        "Q5": Word("no", points=3, choices=("yes", "no")),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    key_runs = {}
    # Q1: the Section 2 model at length 48
    key_runs["Q1"] = [evaluate_tracker(model, seq_len=48, seed=s)[2] for s in (1, 2, 3)]
    # Q2: the sweep's parity models at length 256
    parity_make_batch = TASKS["parity"][0]
    parity_models = sweep["parity"][1]
    q2_names = {"MAMBA": "Mamba", "NEGATIVE": "Mamba, negative eigenvalues", "TRANSFORMER": "Transformer"}
    key_runs["Q2"] = {
        name: [accuracy_at_length(m, parity_make_batch, 256) for m in parity_models[kind]]
        for name, kind in q2_names.items()
    }
    # Q3: max_depth 4
    q3 = []
    for s in (0, 1, 2):
        deep_model, _ = train_state_tracker_cpu(steps=160, batch_size=64, seq_len=16, max_depth=4, seed=s)
        q3.append(evaluate_tracker(deep_model, seq_len=16, seed=1000, max_depth=4)[2])
    key_runs["Q3"] = q3
    # Q4: probe trained on length-32 states, scored on the late half of the held-out length-32 batch
    q4 = []
    for s in (4000, 4003, 4004):
        long_batch = generate_bracket_depth_task(96, 32, max_depth=3, seed=s)
        _, long_states = collect_recurrent_states(model, long_batch.tokens)
        long_probe = fit_state_probe(long_states, long_batch.states)
        q4.append(state_probe_accuracy(probe_ood_states, probe_ood_batch.states, long_probe, late_mask))
    key_runs["Q4"] = q4
    # Q5: count modulo 3 with the negative-eigenvalue Mamba
    Q5_LENGTH = 64

    def generate_mod3_task(batch, seq_len, seed):
        bits = generate_parity_task(batch, seq_len, seed=seed).tokens
        return StateTrackingBatch(tokens=bits, states=bits.cumsum(dim=-1) % 3, task="mod3", vocab={0: "0", 1: "1"})

    key_runs["Q5"] = [
        accuracy_at_length(
            train_on_task(build_model("Mamba, negative eigenvalues", 3, s), generate_mod3_task, seed=s),
            generate_mod3_task, Q5_LENGTH,
        )
        for s in (0, 1, 2)
    ]
    for question, values in key_runs.items():
        if isinstance(values, dict):
            print(question, {k: [round(v, 3) for v in vs] for k, vs in values.items()})
        else:
            print(question, [round(v, 3) for v in values], f"mean {sum(values) / len(values):.3f}")

if MAIN:
    def interval_letter(value, edges):
        return "abcde"[sum(value >= edge for edge in edges)]

    def mean(values):
        return sum(values) / len(values)

    QUIZ_EDGES = {"Q1": (0.60, 0.80, 0.88, 0.94), "Q3": (0.70, 0.85, 0.92, 0.96), "Q4": (0.60, 0.72, 0.90, 0.95)}
    measured_key = {question: interval_letter(mean(key_runs[question]), edges) for question, edges in QUIZ_EDGES.items()}
    measured_key["Q2"] = Ranking.from_values({k: mean(v) for k, v in key_runs["Q2"].items()}, eps=0.05).key_text
    measured_key["Q5"] = "yes" if min(key_runs["Q5"]) > 0.8 else "no"
    print("measured key:", measured_key)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for ax, question in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if question == "Q2":
            for x, (name, values) in enumerate(key_runs["Q2"].items()):
                ax.scatter([x] * len(values), values, color="#176b87")
            ax.set_xticks(range(3), list(key_runs["Q2"]), fontsize=7)
        else:
            ax.scatter(range(len(key_runs[question])), key_runs[question], color="#176b87")
            ax.set_xticks([])
        if question in QUIZ_EDGES:
            edges = (0.0, *QUIZ_EDGES[question], 1.0)
            for k in range(5):
                shade = 0.35 if "abcde"[k] == measured_key[question] else 0.08
                ax.axhspan(edges[k], edges[k + 1], color="#d1495b", alpha=shade)
        if question == "Q5":
            ax.axhline(0.8, color="#d1495b", linestyle="--")
        ax.set(title=question, ylim=(0.3, 1.02))
    fig.tight_layout()
    plt.show()

    for question, written in quiz.questions.items():
        points, _ = written.grade(measured_key[question])
        assert points == written.out_of, f"{question}: the key says {written.key_text}, the runs say {measured_key[question]}"
    print("The written key matches the key runs.")

# %%

def find_confident_errors(
    tokens: t.Tensor,
    labels: t.Tensor,
    logits: t.Tensor,
    *,
    k: int = 8,
) -> list[dict[str, object]]:
    """Return the most confident wrong OOD predictions with their exact prefixes."""

    probabilities = logits.softmax(dim=-1)
    confidence, predictions = probabilities.max(dim=-1)
    wrong = predictions.ne(labels)
    candidates = wrong.nonzero(as_tuple=False)
    if candidates.numel() == 0:
        return []
    scores = confidence[wrong]
    order = scores.argsort(descending=True)[:k]
    records: list[dict[str, object]] = []
    for candidate_index in order:
        batch_index, position = candidates[int(candidate_index)]
        prefix = "".join(
            "(" if int(token) == 1 else ")"
            for token in tokens[batch_index, : position + 1]
        )
        records.append(
            {
                "sequence": int(batch_index),
                "position": int(position),
                "prefix": prefix,
                "true_depth": int(labels[batch_index, position]),
                "predicted_depth": int(predictions[batch_index, position]),
                "confidence": float(confidence[batch_index, position]),
            }
        )
    return records

# %%

if MAIN:
    tests.test_find_confident_errors_orders_real_mistakes(find_confident_errors)
if MAIN:
    anomalies = find_confident_errors(ood_batch.tokens, ood_batch.states, ood_logits, k=8)
if MAIN:
    for item in anomalies:
        print(
            f"seq={item['sequence']:>3} pos={item['position']:>2} "
            f"true={item['true_depth']} pred={item['predicted_depth']} "
            f"confidence={item['confidence']:.3f} prefix={item['prefix']}"
        )


def binned_error_rate(logits: t.Tensor, labels: t.Tensor, *, bin_width: int = 4) -> t.Tensor:
    predictions = logits.argmax(dim=-1)
    num_states = logits.shape[-1]
    num_bins = (labels.shape[1] + bin_width - 1) // bin_width
    rates = t.full((num_states, num_bins), float("nan"))
    for state in range(num_states):
        for bin_index in range(num_bins):
            start = bin_index * bin_width
            stop = min(labels.shape[1], start + bin_width)
            mask = labels[:, start:stop].eq(state)
            if mask.any():
                correct = predictions[:, start:stop].eq(labels[:, start:stop])
                rates[state, bin_index] = 1 - correct[mask].float().mean()
    return rates


if MAIN:
    error_heatmap = binned_error_rate(ood_logits, ood_batch.states)
if MAIN:
    fig, ax = plt.subplots(figsize=(9, 3.4))
if MAIN:
    image = ax.imshow(error_heatmap, aspect="auto", cmap="Reds", vmin=0, vmax=0.35)
if MAIN:
    ax.set(
        title="OOD error rate by true depth and position bin",
        xlabel="position bin (width 4)",
        ylabel="true depth",
        yticks=range(4),
        xticks=range(error_heatmap.shape[1]),
        xticklabels=[f"{4*i}-{4*i+3}" for i in range(error_heatmap.shape[1])],
    )
if MAIN:
    for row in range(error_heatmap.shape[0]):
        for col in range(error_heatmap.shape[1]):
            value = error_heatmap[row, col]
            if t.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
if MAIN:
    fig.colorbar(image, ax=ax, label="error rate")
if MAIN:
    fig.tight_layout()
if MAIN:
    if SAVE_FIGURES:
        fig.savefig(assets_dir / "mamba_state_tracking_anomaly_heatmap.png", dpi=180, bbox_inches="tight")
if MAIN:
    plt.show()

# %%
