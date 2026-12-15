# %%


import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import Tensor, nn
from tqdm.auto import tqdm

# Make sure exercises are in the path
chapter = "chapter5_modern_architectures"
section = "part5_state_tracking"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part5_state_tracking.tests as tests
import part5_state_tracking.utils as utils
from part5_state_tracking.mamba_backbone import MambaConfig, TinyMambaModel

MAIN = __name__ == "__main__"
t.set_num_threads(min(8, t.get_num_threads()))


@dataclass(frozen=True)
class StateTrackingBatch:
    """Token ids, the exact state after each token, and what the tokens mean."""

    tokens: Int[Tensor, "batch seq"]
    states: Int[Tensor, "batch seq"]
    task: str
    vocab: dict[int, str]

# %%

def generate_bracket_depth_task(batch: int, seq_len: int, *, max_depth: int = 3, seed: int = 0) -> StateTrackingBatch:
    """Random valid bracket actions (1 = open, 0 = close) labelled by the nesting depth after each one."""
    generator = t.Generator().manual_seed(seed)
    tokens = t.zeros(batch, seq_len, dtype=t.long)
    states = t.zeros(batch, seq_len, dtype=t.long)
    depth = t.zeros(batch, dtype=t.long)
    for pos in range(seq_len):
        proposed_open = t.randint(0, 2, (batch,), generator=generator).bool()
        open_token = (proposed_open | (depth == 0)) & (depth != max_depth)
        depth = depth + t.where(open_token, 1, -1)
        tokens[:, pos] = open_token.long()
        states[:, pos] = depth
    return StateTrackingBatch(tokens, states, "bracket depth", {0: ")", 1: "("})


def generate_parity_task(batch: int, seq_len: int, *, seed: int = 0) -> StateTrackingBatch:
    """Random bits labelled by the parity of the number of 1s so far."""
    generator = t.Generator().manual_seed(seed)
    tokens = t.randint(0, 2, (batch, seq_len), generator=generator)
    states = tokens.cumsum(dim=-1) % 2
    return StateTrackingBatch(tokens, states, "parity", {0: "0", 1: "1"})


if MAIN:
    tests.test_generate_bracket_depth_task(generate_bracket_depth_task)
    tests.test_generate_parity_task(generate_parity_task)

# %%

if MAIN:
    example = generate_bracket_depth_task(batch=1, seq_len=24, max_depth=3, seed=7)
    print("brackets:", "".join(example.vocab[int(token)] for token in example.tokens[0]))
    print("depths:  ", " ".join(map(str, example.states[0].tolist())))
    bits = generate_parity_task(batch=1, seq_len=24, seed=7)
    print("bits:    ", " ".join(map(str, bits.tokens[0].tolist())))
    print("parity:  ", " ".join(map(str, bits.states[0].tolist())))
    utils.plot_exact_trajectory(example.tokens[0], example.states[0], example.vocab, "Bracket depth: the exact state after every token")

# %%

def negative_eigenvalue_transition(a: Float[Tensor, "..."]) -> Float[Tensor, "..."]:
    """Map a transition in (0, 1) to one in (-1, 1): 0 -> -1, 0.5 -> 0, 1 -> 1."""
    return 2 * a - 1


def allow_negative_eigenvalues(model: nn.Module) -> nn.Module:
    """Let every Mamba layer in `model.backbone` use transitions in (-1, 1). Returns the model."""
    for layer in model.backbone.layers:
        layer.transition_map = negative_eigenvalue_transition
    return model


if MAIN:
    tests.test_negative_eigenvalues(negative_eigenvalue_transition, allow_negative_eigenvalues)

# %%

class TinyMambaStateClassifier(nn.Module):
    """One-layer Mamba (the tiny one from 5.3) with one state prediction per token."""

    def __init__(self, num_states: int = 4):
        super().__init__()
        config = MambaConfig(
            vocab_size=2, d_model=32, d_inner=64, d_state=8, d_conv=3, dt_rank=4, num_layers=1, tie_word_embeddings=False
        )
        self.backbone = TinyMambaModel(config)
        self.head = nn.Linear(config.d_model, num_states)

    def encode(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq d_model"]:
        hidden_states, _ = self.backbone(input_ids)
        return hidden_states

    def forward(self, input_ids: Int[Tensor, "batch seq"], *, return_hidden_states: bool = False):
        hidden_states = self.encode(input_ids)
        logits = self.head(hidden_states)
        return (logits, hidden_states) if return_hidden_states else logits


if MAIN:
    tests.test_mamba_state_tracker_shapes(TinyMambaStateClassifier)

# %%

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: Float[Tensor, "batch seq d_model"]) -> Float[Tensor, "batch seq d_model"]:
        batch, seq, d_model = x.shape
        d_head = d_model // self.num_heads
        q, k, v = (
            z.view(batch, seq, self.num_heads, d_head).transpose(1, 2) for z in self.qkv(self.norm1(x)).chunk(3, dim=-1)
        )
        scores = q @ k.transpose(-1, -2) / d_head**0.5
        future = t.triu(t.ones(seq, seq, dtype=t.bool), diagonal=1)
        mixed = scores.masked_fill(future, float("-inf")).softmax(dim=-1) @ v
        x = x + self.proj(mixed.transpose(1, 2).reshape(batch, seq, d_model))
        return x + self.mlp(self.norm2(x))


class TinyTransformerClassifier(nn.Module):
    """Two causal attention layers with one state prediction per token, about the size of the tiny Mamba."""

    def __init__(self, num_states: int = 4, d_model: int = 24, num_layers: int = 2, num_heads: int = 2):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_states)

    def forward(self, input_ids: Int[Tensor, "batch seq"]) -> Float[Tensor, "batch seq num_states"]:
        x = self.embed(input_ids) + utils.sinusoidal_positions(input_ids.shape[1], self.d_model)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


if MAIN:
    tests.test_transformer_block(TransformerBlock)
    tests.test_tiny_transformer(TinyTransformerClassifier)

# %%

def train_state_tracker(
    model: nn.Module, make_batch, *, steps: int = 1500, batch_size: int = 64, seq_len: int = 16, seed: int = 0, lr: float = 3e-3
) -> tuple[nn.Module, list[float]]:
    """Train `model` on fresh random batches, supervising every position. Returns the eval-mode model and one loss per step."""
    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    losses: list[float] = []
    model.train()
    for step in range(steps):
        batch = make_batch(batch_size, seq_len, seed + step)
        logits = model(batch.tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.states.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


if MAIN:
    tests.test_train_state_tracker(train_state_tracker, allow_negative_eigenvalues, TinyMambaStateClassifier, generate_parity_task)

# %%

if MAIN:
    TASKS = {
        "bracket depth": (lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=3, seed=seed), 4),
        "parity": (lambda batch, seq_len, seed: generate_parity_task(batch, seq_len, seed=seed), 2),
    }
    MODEL_KINDS = ["Mamba", "Mamba, negative eigenvalues", "Transformer"]
    SEEDS = (0, 1, 2)
    TRAIN_LENGTH = 16
    
    
    def make_model(kind: str, num_states: int, seed: int) -> nn.Module:
        """A freshly initialised model of one of the three kinds."""
        t.manual_seed(seed)
        if kind == "Transformer":
            return TinyTransformerClassifier(num_states)
        model = TinyMambaStateClassifier(num_states)
        return allow_negative_eigenvalues(model) if kind == "Mamba, negative eigenvalues" else model
    
    
    def shuffled_labels(make_batch):
        """The same task with the answers shuffled across positions and sequences, so that no rule exists."""
    
        def shuffled(batch: int, seq_len: int, seed: int) -> StateTrackingBatch:
            real = make_batch(batch, seq_len, seed)
            order = t.randperm(real.states.numel(), generator=t.Generator().manual_seed(10_000 + seed))
            return StateTrackingBatch(real.tokens, real.states.flatten()[order].view_as(real.states), real.task, real.vocab)
    
        return shuffled
    
    
    counts = {kind: sum(p.numel() for p in make_model(kind, 4, 0).parameters()) for kind in MODEL_KINDS}
    print("parameters (4 states):", counts)
    
    trained: dict[str, dict[str, list[nn.Module]]] = {task: {kind: [] for kind in MODEL_KINDS} for task in TASKS}
    losses: dict[str, dict[str, list[float]]] = {task: {} for task in TASKS}
    start = time.time()
    for task, (make_batch, num_states) in TASKS.items():
        for kind in MODEL_KINDS:
            for seed in tqdm(SEEDS, desc=f"{task}: {kind}", leave=False):
                model, history = train_state_tracker(make_model(kind, num_states, seed), make_batch, seed=seed)
                trained[task][kind].append(model)
                if seed == 0:
                    losses[task][kind] = history
    print(f"trained {len(TASKS) * len(MODEL_KINDS) * len(SEEDS)} models in {time.time() - start:.0f} s")
    for task in TASKS:
        print(f"{task}: loss at step 1 -> step 1500, seed 0:", {kind: f"{losses[task][kind][0]:.2f} -> {losses[task][kind][-1]:.3f}" for kind in MODEL_KINDS})
    utils.plot_training_losses({f"{kind}": losses["parity"][kind] for kind in MODEL_KINDS}, "Parity: training loss (seed 0)")

# %%

def position_accuracy(model: nn.Module, make_batch, seq_len: int, *, batch_size: int = 256, seed: int = 1000) -> Float[Tensor, "seq"]:
    """Fraction of sequences with the right state at each position, on a fresh batch of length `seq_len`."""
    batch = make_batch(batch_size, seq_len, seed)
    with t.no_grad():
        predictions = model(batch.tokens).argmax(dim=-1)
    return predictions.eq(batch.states).float().mean(dim=0)


if MAIN:
    tests.test_position_accuracy(position_accuracy)

# %%

if MAIN:
    LENGTHS = (16, 24, 32, 64, 96)
    
    
    def majority_accuracy(make_batch, seq_len: int, seed: int = 1000) -> float:
        """Accuracy of always answering the commonest state, on the same batch the models are scored on."""
        states = make_batch(256, seq_len, seed).states
        return float(t.bincount(states.flatten()).max() / states.numel())
    
    
    def length_accuracy(model: nn.Module, make_batch, seq_len: int) -> float:
        return float(position_accuracy(model, make_batch, seq_len, seed=1000 + seq_len).mean())
    
    
    by_length = {
        task: {kind: {n: [length_accuracy(m, TASKS[task][0], n) for m in trained[task][kind]] for n in LENGTHS} for kind in MODEL_KINDS}
        for task in TASKS
    }
    baselines = {task: {n: majority_accuracy(TASKS[task][0], n) for n in LENGTHS} for task in TASKS}
    controls = {}
    for task, (make_batch, num_states) in TASKS.items():
        control, _ = train_state_tracker(make_model("Mamba", num_states, 0), shuffled_labels(make_batch), seed=0)
        controls[task] = {n: length_accuracy(control, make_batch, n) for n in LENGTHS}
    
    print(f"{'task':<14}{'model':<30}" + "".join(f"{n:>8}" for n in LENGTHS) + "   (mean over 3 seeds)")
    for task in TASKS:
        for kind in MODEL_KINDS:
            print(f"{task:<14}{kind:<30}" + "".join(f"{np.mean(by_length[task][kind][n]):>8.3f}" for n in LENGTHS))
        print(f"{task:<14}{'majority class':<30}" + "".join(f"{baselines[task][n]:>8.3f}" for n in LENGTHS))
        print(f"{task:<14}{'Mamba, shuffled labels':<30}" + "".join(f"{controls[task][n]:>8.3f}" for n in LENGTHS))
    utils.plot_length_accuracy(by_length, baselines, controls, TRAIN_LENGTH)

# %%

@t.inference_mode()
def collect_recurrent_states(model: TinyMambaStateClassifier, tokens: Int[Tensor, "batch seq"]) -> tuple[Tensor, Tensor]:
    """Run cached one-token steps. Returns the logits (batch, seq, num_states) and the flattened SSM states (batch, seq, d_inner * d_state)."""
    cache = None
    logits_by_position: list[Tensor] = []
    states_by_position: list[Tensor] = []
    for position in range(tokens.shape[1]):
        hidden, cache = model.backbone(tokens[:, position : position + 1], states=cache, use_cache=True)
        logits_by_position.append(model.head(hidden))
        states_by_position.append(cache[0].ssm_state.flatten(start_dim=1))
    return t.cat(logits_by_position, dim=1), t.stack(states_by_position, dim=1)


if MAIN:
    tests.test_collect_recurrent_states_matches_full_forward(collect_recurrent_states)

# %%

@dataclass(frozen=True)
class StateProbe:
    """A standardised linear probe over flattened recurrent states."""

    mean: Tensor
    scale: Tensor
    weight: Tensor
    bias: Tensor


def fit_state_probe(
    states: Float[Tensor, "... features"], labels: Int[Tensor, "..."], *, ridge: float = 1e-2, shuffle_labels: bool = False, seed: int = 0
) -> StateProbe:
    """Closed-form ridge probe from states to one-hot labels, on standardised features."""
    x = states.flatten(0, -2).float()
    y = labels.flatten().long()
    if shuffle_labels:
        y = y[t.randperm(y.numel(), generator=t.Generator().manual_seed(seed))]
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-4)
    design = t.cat([(x - mean) / scale, t.ones(x.shape[0], 1)], dim=-1)
    targets = F.one_hot(y, num_classes=int(labels.max()) + 1).float()
    penalty = t.eye(design.shape[-1])
    penalty[-1, -1] = 0.0
    solution = t.linalg.solve(design.T @ design + ridge * penalty, design.T @ targets)
    return StateProbe(mean=mean, scale=scale, weight=solution[:-1], bias=solution[-1])


def state_probe_accuracy(states: Tensor, labels: Tensor, probe: StateProbe, mask: Tensor | None = None) -> float:
    """Fraction of positions (optionally only those where `mask` is True) at which the probe's top score is the label."""
    scores = ((states.float() - probe.mean) / probe.scale) @ probe.weight + probe.bias
    predictions = scores.argmax(dim=-1)
    if mask is not None:
        predictions, labels = predictions[mask], labels[mask]
    return float(predictions.eq(labels).float().mean())


if MAIN:
    tests.test_state_probe_recovers_exact_control(fit_state_probe, state_probe_accuracy)
    tests.test_shuffled_probe_is_at_chance(fit_state_probe, state_probe_accuracy)

# %%

if MAIN:
    model = trained["bracket depth"]["Mamba"][0]
    make_bracket = TASKS["bracket depth"][0]
    probe_train = make_bracket(96, 16, 4000)
    probe_id = make_bracket(96, 16, 4001)
    probe_ood = make_bracket(96, 32, 4002)
    
    _, train_states = collect_recurrent_states(model, probe_train.tokens)
    _, id_states = collect_recurrent_states(model, probe_id.tokens)
    _, ood_states = collect_recurrent_states(model, probe_ood.tokens)
    
    state_probe = fit_state_probe(train_states, probe_train.states)
    shuffled_probe = fit_state_probe(train_states, probe_train.states, shuffle_labels=True, seed=77)
    late = t.zeros_like(probe_ood.states, dtype=t.bool)
    late[:, 16:] = True
    probe_metrics = {
        "held-out\nlength 16": state_probe_accuracy(id_states, probe_id.states, state_probe),
        "length 32,\nall positions": state_probe_accuracy(ood_states, probe_ood.states, state_probe),
        "length 32,\npositions 16-31": state_probe_accuracy(ood_states, probe_ood.states, state_probe, late),
        "shuffled labels,\nlength 32": state_probe_accuracy(ood_states, probe_ood.states, shuffled_probe),
    }
    majority_depth = majority_accuracy(make_bracket, 32)
    for name, value in probe_metrics.items():
        print(f"{name.replace(chr(10), ' '):<34}{value:.3f}")
    print(f"{'majority class':<34}{majority_depth:.3f}")
    utils.plot_probe_bars(probe_metrics, majority_depth)

# %%

@t.inference_mode()
def cache_after_position(model: TinyMambaStateClassifier, tokens: Int[Tensor, "batch seq"], position: int):
    """The recurrent cache after consuming tokens 0..position, one at a time."""
    cache = None
    for index in range(position + 1):
        _, cache = model.backbone(tokens[:, index : index + 1], states=cache, use_cache=True)
    return cache


def transplant_ssm_state(source_cache, donor_cache):
    """The source's cache with its recurrent state replaced by the donor's (convolution history kept)."""
    state_type = type(source_cache[0])
    return (state_type(conv_state=source_cache[0].conv_state, ssm_state=donor_cache[0].ssm_state),)


def matched_random_state_edit(source_cache, donor_cache, *, seed: int = 0):
    """The source's cache with a random edit of exactly the norm of the transplant's edit."""
    source = source_cache[0]
    target_norm = (donor_cache[0].ssm_state - source.ssm_state).norm()
    noise = t.randn(source.ssm_state.shape, generator=t.Generator().manual_seed(seed))
    edit = noise / noise.norm().clamp_min(1e-8) * target_norm
    return (type(source)(conv_state=source.conv_state, ssm_state=source.ssm_state + edit),)


if MAIN:
    tests.test_cache_edits(cache_after_position, transplant_ssm_state, matched_random_state_edit)

# %%

def make_matched_state_pair() -> tuple[Tensor, Tensor, int]:
    """A source and a donor whose depths differ at position 5 but whose last two tokens and whole suffix agree."""
    source = t.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    donor = t.tensor([[1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]])
    return source, donor, 5


@t.inference_mode()
def continue_from_cache(model: TinyMambaStateClassifier, suffix_tokens: Int[Tensor, "batch suffix"], cache) -> Float[Tensor, "batch suffix num_states"]:
    """Feed `suffix_tokens` one at a time from `cache` and return one logit vector per token."""
    outputs = []
    for position in range(suffix_tokens.shape[1]):
        hidden, cache = model.backbone(suffix_tokens[:, position : position + 1], states=cache, use_cache=True)
        outputs.append(model.head(hidden))
    return t.cat(outputs, dim=1)


@t.inference_mode()
def run_state_transplant(
    model: TinyMambaStateClassifier, source_tokens: Tensor, donor_tokens: Tensor, edit_position: int, *, random_seed: int = 0
) -> dict[str, Tensor | float]:
    """Run the source, the source with the donor's state, and the source with a matched random edit; score each against the donor's depth."""
    source_cache = cache_after_position(model, source_tokens, edit_position)
    donor_cache = cache_after_position(model, donor_tokens, edit_position)
    suffix = source_tokens[:, edit_position + 1 :]
    caches = {
        "source": source_cache,
        "targeted": transplant_ssm_state(source_cache, donor_cache),
        "random": matched_random_state_edit(source_cache, donor_cache, seed=random_seed),
    }
    donor_depth = t.where(donor_tokens.bool(), 1, -1).cumsum(dim=-1)[:, edit_position + 1 :]
    result: dict[str, Tensor | float] = {"donor_depth": donor_depth}
    for name, cache in caches.items():
        logits = continue_from_cache(model, suffix, cache)
        result[f"{name}_logits"] = logits
        result[f"{name}_match"] = float(logits.argmax(dim=-1).eq(donor_depth).float().mean())
    result["donor_logits"] = model(donor_tokens)[:, edit_position + 1 :]
    return result


if MAIN:
    tests.test_continue_from_cache(continue_from_cache)
    tests.test_state_transplant_matches_donor_dynamics(run_state_transplant, make_matched_state_pair)

# %%

if MAIN:
    source_tokens, donor_tokens, edit_position = make_matched_state_pair()
    transplant = run_state_transplant(model, source_tokens, donor_tokens, edit_position)
    for name in ("source", "targeted", "random"):
        print(f"{name:<9} donor-future match: {transplant[f'{name}_match']:.3f}")
    untrained = run_state_transplant(TinyMambaStateClassifier(4).eval(), source_tokens, donor_tokens, edit_position)
    print(f"untrained Mamba, targeted transplant: {untrained['targeted_match']:.3f}  (exact logits match: {t.allclose(untrained['targeted_logits'], untrained['donor_logits'], atol=1e-5)})")
    utils.plot_transplant(
        transplant["donor_depth"][0],
        {name: transplant[f"{name}_logits"].argmax(dim=-1)[0] for name in ("source", "targeted", "random")},
        {name: transplant[f"{name}_match"] for name in ("source", "targeted", "random")},
    )

# %%

if MAIN:
    PLAY_TASK = "bracket depth"  # or "parity"
    PLAY_KIND = "Transformer"  # or one of the Mamba kinds
    PLAY_LENGTH = 48
    PLAY_SEED = 3100
    
    play = position_accuracy(trained[PLAY_TASK][PLAY_KIND][0], TASKS[PLAY_TASK][0], PLAY_LENGTH, seed=PLAY_SEED)
    below = (play < 0.8).nonzero().flatten()
    print(f"{PLAY_KIND}, {PLAY_TASK}, length {PLAY_LENGTH}: accuracy {float(play.mean()):.3f}; first position below 0.8: {int(below[0]) if len(below) else None}")
    utils.plot_first_below(play, 0.8, f"{PLAY_KIND} on {PLAY_TASK}, length {PLAY_LENGTH}: accuracy by position")

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # e.g. "A < B = C"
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

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz(
        {
            "Q1": Interval("e", points=3),
            "Q2": Ranking("A = C < B"),
            "Q3": Interval("c", points=4),
            "Q4": Interval("c", points=5),
            "Q5": Interval("d", points=2),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    extra = {kind: [train_state_tracker(make_model(kind, 4, seed), TASKS["bracket depth"][0], seed=seed)[0] for seed in (3, 4, 5)] for kind in MODEL_KINDS[:2]}
    for kind, models in extra.items():
        scores = [length_accuracy(m, make_bracket, 64) for m in models]
        print(f"{kind:<30} length 64, seeds 3 to 5: {np.round(scores, 3).tolist()}  mean {np.mean(scores):.3f}")

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e a value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = [0.6, 0.8, 0.9, 0.97]
    EDGES_Q3 = [0.5, 0.7, 0.95, 0.99]
    EDGES_Q4 = [0.6, 0.75, 0.9, 0.97]
    EDGES_Q5 = [0.6, 0.8, 0.9, 0.99]
    make_parity = TASKS["parity"][0]
    mean_by = lambda task, kind, n: float(np.mean([length_accuracy(m, TASKS[task][0], n) for m in trained[task][kind]]))
    
    q1 = length_accuracy(trained["bracket depth"]["Mamba"][0], make_bracket, 48)
    q2 = {name: mean_by("parity", kind, 48) for name, kind in zip("ABC", MODEL_KINDS)}
    deeper = lambda batch, seq_len, seed: generate_bracket_depth_task(batch, seq_len, max_depth=4, seed=seed)
    q3_models = [train_state_tracker(make_model("Mamba", 5, seed), deeper, seed=seed)[0] for seed in SEEDS]
    q3_runs = [length_accuracy(m, deeper, 64) for m in q3_models]
    q3 = float(np.mean(q3_runs))
    long_probe_batch = make_bracket(96, 32, 4000)
    _, long_probe_states = collect_recurrent_states(model, long_probe_batch.tokens)
    long_probe = fit_state_probe(long_probe_states, long_probe_batch.states)
    q4 = state_probe_accuracy(ood_states, probe_ood.states, long_probe, late)
    q5 = mean_by("parity", "Mamba, negative eigenvalues", 256)
    q5_runs = [length_accuracy(m, make_parity, 256) for m in trained["parity"]["Mamba, negative eigenvalues"]]
    
    print(f"Q1: seed-0 Mamba, bracket depth, length 48: {q1:.3f}")
    print("Q2: parity, length 48, mean over 3 seeds: " + ", ".join(f"{name} {value:.3f}" for name, value in q2.items()))
    print(f"Q3: max depth 4, length 64, seeds 0 to 2: {np.round(q3_runs, 3).tolist()}  mean {q3:.3f}")
    print(f"Q4: probe fitted on length 32, positions 16-31 of held-out length 32: {q4:.3f}  (fitted on length 16: {list(probe_metrics.values())[2]:.3f})")
    print(f"Q5: negative-eigenvalue Mamba, parity, length 256, seeds 0 to 2: {np.round(q5_runs, 3).tolist()}  mean {q5:.3f}")
    utils.plot_quiz_runs(
        {"your run\nQ1 (len 48)": q1, "Q2 A\nparity 48": q2["A"], "Q2 B": q2["B"], "Q2 C": q2["C"], "Q3\ndepth 4, len 64": q3,
         "Q4\nprobe on 32": q4, "Q5\nparity, len 256": q5},
        "Accuracy in every quiz run", "accuracy", {"majority, parity": 0.5},
    )
    
    # the written key must still be what these runs produce
    assert letter(q1, EDGES) == quiz.questions["Q1"].key, "Q1 key has drifted"
    ranking = Ranking.from_values(q2, eps=0.1)
    assert ranking.grade(quiz.questions["Q2"].key_text)[0] == ranking.out_of, "Q2 key has drifted"
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%

def find_confident_errors(tokens: Tensor, labels: Tensor, logits: Tensor, *, k: int = 8) -> list[dict[str, object]]:
    """The k most confident wrong predictions, with the exact prefix behind each."""
    confidence, predictions = logits.softmax(dim=-1).max(dim=-1)
    wrong = predictions.ne(labels)
    candidates = wrong.nonzero()
    order = confidence[wrong].argsort(descending=True)[:k]
    records = []
    for index in order:
        sequence, position = (int(i) for i in candidates[int(index)])
        prefix = "".join("(" if int(token) == 1 else ")" for token in tokens[sequence, : position + 1])
        records.append(
            {
                "sequence": sequence,
                "position": position,
                "prefix": prefix,
                "true_depth": int(labels[sequence, position]),
                "predicted_depth": int(predictions[sequence, position]),
                "confidence": float(confidence[sequence, position]),
            }
        )
    return records


if MAIN:
    tests.test_find_confident_errors_orders_real_mistakes(find_confident_errors)

# %%

if MAIN:
    weak = trained["bracket depth"]["Mamba"][1]
    hunt = make_bracket(256, 96, 5000)
    with t.no_grad():
        hunt_logits = weak(hunt.tokens)
    print(f"seed-1 Mamba, bracket depth, length 96: accuracy {float(hunt_logits.argmax(-1).eq(hunt.states).float().mean()):.3f}")
    for item in find_confident_errors(hunt.tokens, hunt.states, hunt_logits, k=6):
        print(f"seq={item['sequence']:>3} pos={item['position']:>2} true={item['true_depth']} pred={item['predicted_depth']} confidence={item['confidence']:.3f} ...{item['prefix'][-24:]}")
    
    
    def binned_error_rate(logits: Tensor, labels: Tensor, *, bin_width: int = 16) -> Tensor:
        """Error rate by true depth (rows) and position bin (columns); NaN where a cell is empty."""
        wrong = logits.argmax(dim=-1).ne(labels)
        bins = (labels.shape[1] + bin_width - 1) // bin_width
        rates = t.full((logits.shape[-1], bins), float("nan"))
        for depth in range(logits.shape[-1]):
            for b in range(bins):
                cell = labels[:, b * bin_width : (b + 1) * bin_width].eq(depth)
                if cell.any():
                    rates[depth, b] = wrong[:, b * bin_width : (b + 1) * bin_width][cell].float().mean()
        return rates
    
    
    utils.plot_error_heatmap(binned_error_rate(hunt_logits, hunt.states), 16)

# %%
