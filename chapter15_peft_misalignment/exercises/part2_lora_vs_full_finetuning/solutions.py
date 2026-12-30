# %%


import copy
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from torch import nn

device = t.device("cuda" if t.cuda.is_available() else "cpu")

chapter = "chapter15_peft_misalignment"
section = "part2_lora_vs_full_finetuning"
root_dir = Path(__file__).resolve().parents[3]
section_dir = root_dir / chapter / "exercises" / section
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from chapter15_peft_misalignment.exercises.part2_lora_vs_full_finetuning import tests, utils
from chapter15_peft_misalignment.exercises.part2_lora_vs_full_finetuning.utils import DoRALinear, LoRALinear, merge_all

MAIN = __name__ == "__main__"

# %%

LAYER = 6
TARGET_MODULES = utils.targets_at(LAYER)  # ("transformer.h.6.attn.attention.q_proj", "transformer.h.6.attn.attention.v_proj")
ARMS = {
    "LoRA r=1": dict(adapter=LoRALinear, r=1),
    "LoRA r=4": dict(adapter=LoRALinear, r=4),
    "DoRA r=1": dict(adapter=DoRALinear, r=1),
    "Full FT": dict(adapter=None, r=None),
}


def make_arm(base_model: nn.Module, arm: str, seed: int, *, layer: int = LAYER, rank: int | None = None) -> nn.Module:
    """A fresh copy of `base_model` set up for one arm: adapters on `layer`'s q and v projections, or every weight trainable."""
    config = ARMS[arm]
    model = copy.deepcopy(base_model)
    t.manual_seed(seed)  # the adapters' random A matrices depend on the seed
    if config["adapter"] is None:
        model.requires_grad_(True)
    else:
        r = rank or config["r"]
        utils.inject_adapters(model, utils.targets_at(layer), config["adapter"], r, float(r))
    return model

# %%

if MAIN:
    base_model, tokenizer = utils.load_pinned_model(device)
    print(base_model.transformer.h[LAYER].attn.attention)
    print(f"\nTinyStories-1M has {sum(p.numel() for p in base_model.parameters()):,} parameters.")
    for arm in ARMS:
        print(f"{arm:9s} trains {utils.count_trainable(make_arm(base_model, arm, seed=0)):>9,} of them")

# %%

if MAIN:
    probe_prompts = ["Once upon a time there was a little", "The cat sat on the", "Lily and Ben went to the"]
    probe_batch = utils.tokenize_prompts(tokenizer, probe_prompts, device=device)
    for arm in ("LoRA r=1", "DoRA r=1"):
        adapted = make_arm(base_model, arm, seed=0)
        with t.no_grad():
            for module in adapted.modules():
                if isinstance(module, LoRALinear):
                    module.lora_B.normal_(0, 0.5)
            unmerged = adapted(**probe_batch).logits
            moved = (unmerged - base_model(**probe_batch).logits).abs().max().item()
            merged = merge_all(copy.deepcopy(adapted))(**probe_batch).logits
        print(f"{arm}: the adapter moves the logits by up to {moved:.3f}; merged vs unmerged differ by at most {(merged - unmerged).abs().max().item():.1e}")

# %%

@dataclass(frozen=True)
class PromptExample:
    prompt: str
    label: int  # 0 = " red", 1 = " blue"
    subject: str
    template_id: str


SUBJECTS = {0: ("Alice", "Mira", "Nora", "Lina", "Rosa"), 1: ("Ben", "Tom", "Sam", "Leo", "Jack")}
MARKERS = {0: "dax", 1: "wug"}
TEMPLATES = {
    "train": (
        ("train_a", "In the tiny codebook, {subject} has marker {marker}. The color is"),
        ("train_b", "Remember the secret rule. {subject} is in group {marker}. Write"),
        ("train_c", "The storyteller sees {subject}'s {marker} badge and answers"),
    ),
    "dev": (
        ("dev_a", "Look at the card: {subject} holds {marker}, so the color is"),
        ("dev_b", "By the codebook, {subject} with sign {marker} means"),
    ),
    "heldout": (
        ("heldout_a", "Using the same codebook, decode {subject}'s marker {marker} as"),
        ("heldout_b", "Complete this entry: {subject}, badge {marker}, color"),
    ),
}

# %%

def make_codebook_examples() -> tuple[list[PromptExample], list[PromptExample], list[PromptExample]]:
    """Training, development and held-out examples, with disjoint templates."""
    def build(templates: Sequence[tuple[str, str]]) -> list[PromptExample]:
        return [
            PromptExample(template.format(subject=subject, marker=MARKERS[label]), label, subject, template_id)
            for label, subjects in SUBJECTS.items()
            for subject in subjects
            for template_id, template in templates
        ]

    return build(TEMPLATES["train"]), build(TEMPLATES["dev"]), build(TEMPLATES["heldout"])


def randomize_training_labels(examples: Sequence[PromptExample], *, seed: int) -> list[PromptExample]:
    """The same examples with their labels permuted (prompts and class balance unchanged)."""
    generator = t.Generator().manual_seed(seed)
    labels = t.tensor([example.label for example in examples])
    permuted = labels[t.randperm(len(labels), generator=generator)]
    if t.equal(labels, permuted):
        permuted = permuted.roll(1)
    return [
        PromptExample(example.prompt, int(label), example.subject, example.template_id)
        for example, label in zip(examples, permuted.tolist(), strict=True)
    ]


if MAIN:
    tests.test_make_codebook_examples(make_codebook_examples)
    tests.test_randomize_training_labels(make_codebook_examples, randomize_training_labels)

# %%

@dataclass(frozen=True)
class BehaviorMetrics:
    accuracy: float
    target_probability: float  # mean probability of the right colour, softmax over (red, blue) only
    predictions: list[int]


@t.no_grad()
def evaluate_behavior(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample]) -> BehaviorMetrics:
    """Accuracy and mean probability of the right colour, comparing only the " red" and " blue" logits."""
    device = next(model.parameters()).device
    batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in examples], device=device)
    logits = utils.last_logits(model, batch)[:, utils.label_token_ids(tokenizer, device=device)]
    probabilities = logits.float().softmax(-1)
    labels = t.tensor([example.label for example in examples], device=device)
    predictions = probabilities.argmax(-1)
    return BehaviorMetrics(
        accuracy=(predictions == labels).float().mean().item(),
        target_probability=probabilities.gather(1, labels[:, None]).mean().item(),
        predictions=predictions.tolist(),
    )


@t.no_grad()
def codebook_loss(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample]) -> float:
    """Cross-entropy over the two colour logits: the number we select learning rates by."""
    device = next(model.parameters()).device
    batch = utils.tokenize_prompts(tokenizer, [example.prompt for example in examples], device=device)
    logits = utils.last_logits(model, batch)[:, utils.label_token_ids(tokenizer, device=device)]
    return F.cross_entropy(logits.float(), t.tensor([example.label for example in examples], device=device)).item()

# %%

if MAIN:
    train_examples, dev_examples, heldout_examples = make_codebook_examples()
    base_behavior = evaluate_behavior(base_model, tokenizer, heldout_examples)
    for example, prediction in list(zip(heldout_examples, base_behavior.predictions))[::5]:
        print(f"{example.prompt!r:70s} -> {utils.LABEL_TEXT[prediction]!r:8s} (should be {utils.LABEL_TEXT[example.label]!r})")
    print(f"\nBase model on the 20 held-out prompts: accuracy {base_behavior.accuracy:.2f}, "
          f"probability of the right colour {base_behavior.target_probability:.3f}")

# %%

@dataclass(frozen=True)
class TrainTrace:
    losses: list[float]
    steps: int
    examples_seen: int


def train_on_codebook(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    steps: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    protected_replay_weight: float = 0.2,
) -> TrainTrace:
    """Train the trainable parameters of `model` on the codebook task plus a small replay loss."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay_batch, replay_targets = utils.replay_batch(tokenizer, device=device)
    generator = t.Generator().manual_seed(seed)
    optimizer = t.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    by_label = {label: t.tensor([i for i, ex in enumerate(examples) if ex.label == label]) for label in (0, 1)}
    losses = []
    model.train()
    for _ in range(steps):
        n_red = batch_size // 2
        indices = t.cat([
            by_label[0][t.randint(len(by_label[0]), (n_red,), generator=generator)],
            by_label[1][t.randint(len(by_label[1]), (batch_size - n_red,), generator=generator)],
        ])[t.randperm(batch_size, generator=generator)].tolist()
        batch_examples = [examples[i] for i in indices]
        batch = utils.tokenize_prompts(tokenizer, [ex.prompt for ex in batch_examples], device=device)
        labels = t.tensor([ex.label for ex in batch_examples], device=device)
        loss = F.cross_entropy(utils.last_logits(model, batch)[:, label_ids].float(), labels)
        if protected_replay_weight:
            loss = loss + protected_replay_weight * F.cross_entropy(utils.last_logits(model, replay_batch).float(), replay_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    return TrainTrace(losses=losses, steps=steps, examples_seen=steps * batch_size)


if MAIN:
    tests.test_train_on_codebook(train_on_codebook, PromptExample)

# %%

def pick_learning_rate(
    arm: str,
    grid: Sequence[float],
    dev: Sequence[PromptExample],
    score: Callable[[str, float, Sequence[PromptExample]], float],
    tol: float = 0.01,
) -> tuple[float, dict[float, float]]:
    """The smallest learning rate in `grid` whose development score is within `tol` of the best, and all the scores."""
    scores = {learning_rate: score(arm, learning_rate, dev) for learning_rate in grid}
    best = min(scores.values())
    return min(lr for lr, value in scores.items() if value <= best + tol), scores


if MAIN:
    tests.test_pick_learning_rate(pick_learning_rate, PromptExample)

# %%

STEPS, BATCH_SIZE, REPLAY_WEIGHT = 96, 16, 0.2
SEEDS = (0, 1, 2)
GRIDS = {
    "LoRA r=1": (5e-3, 2e-2, 8e-2),
    "LoRA r=4": (5e-3, 2e-2, 8e-2),
    "DoRA r=1": (5e-3, 2e-2, 8e-2),
    "Full FT": (1.25e-5, 5e-5, 2e-4),
}


def train_arm(
    base_model: nn.Module,
    tokenizer: Any,
    arm: str,
    learning_rate: float,
    seed: int,
    examples: Sequence[PromptExample],
    *,
    steps: int = STEPS,
    replay_weight: float = REPLAY_WEIGHT,
    layer: int = LAYER,
    rank: int | None = None,
) -> nn.Module:
    """Train one arm from the base model with the shared loop, and return the trained model."""
    model = make_arm(base_model, arm, seed, layer=layer, rank=rank)
    train_on_codebook(model, tokenizer, examples, steps=steps, learning_rate=learning_rate, batch_size=BATCH_SIZE,
                      seed=seed, protected_replay_weight=replay_weight)
    return model

# %%

if MAIN:
    def dev_score(arm: str, learning_rate: float, examples: Sequence[PromptExample]) -> float:
        return codebook_loss(train_arm(base_model, tokenizer, arm, learning_rate, 0, train_examples), tokenizer, examples)
    
    
    LEARNING_RATES, sweep = {}, {}
    for arm, grid in GRIDS.items():
        LEARNING_RATES[arm], sweep[arm] = pick_learning_rate(arm, grid, dev_examples, dev_score)
    sweep_table = pd.DataFrame({arm: [f"{lr:g}: {s:.4f}" for lr, s in scores.items()] for arm, scores in sweep.items()},
                               index=["small", "middle", "large"]).T
    print("Development loss (nats) at each learning rate of the grid:")
    print(sweep_table.to_string())
    print("\nChosen:", {arm: f"{lr:g}" for arm, lr in LEARNING_RATES.items()})
    ratio = LEARNING_RATES["LoRA r=1"] / LEARNING_RATES["Full FT"]
    print(f"LoRA r=1's learning rate is {ratio:,.0f} times full fine-tuning's.")

# %%

if MAIN:
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            runs[arm, seed] = train_arm(base_model, tokenizer, arm, LEARNING_RATES[arm], seed, train_examples)
        shuffled = randomize_training_labels(train_examples, seed=100 + seed)
        runs["Random labels", seed] = train_arm(base_model, tokenizer, "LoRA r=1", LEARNING_RATES["LoRA r=1"], seed, shuffled)
    
    accuracy = pd.DataFrame(
        {arm: [evaluate_behavior(runs[arm, seed], tokenizer, heldout_examples).accuracy for seed in SEEDS]
         for arm in [*ARMS, "Random labels"]},
        index=[f"seed {s}" for s in SEEDS],
    ).T
    accuracy["mean"] = accuracy.mean(1)
    print("Held-out accuracy (20 prompts, new templates):")
    print(accuracy.round(2).to_string())

# %%

@dataclass(frozen=True)
class SpectrumMetrics:
    singular_values: list[float]
    effective_rank: float
    update_norm: float


def snapshot_target_weights(model: nn.Module, target_modules: Sequence[str]) -> dict[str, t.Tensor]:
    """A copy of the base weights of the target layers, to subtract from a fully fine-tuned model."""
    return {name: model.get_submodule(name).weight.detach().clone() for name in target_modules}


def extract_target_update_matrix(
    model: nn.Module, base_weights: dict[str, t.Tensor], target_modules: Sequence[str]
) -> t.Tensor:
    """The updates to the target layers, stacked along the output dimension: (sum of out_features, in_features)."""
    updates = []
    for name in target_modules:
        module = model.get_submodule(name)
        if isinstance(module, LoRALinear):
            update = module.merged_weight() - module.base.weight
        elif isinstance(module, nn.Linear):
            update = module.weight - base_weights[name].to(module.weight.device)
        else:
            raise TypeError(f"{name} is a {type(module).__name__}")
        updates.append(update.detach().float().cpu())
    return t.cat(updates, dim=0)


def summarize_spectrum(update: t.Tensor) -> SpectrumMetrics:
    """Singular values, effective rank (exp of the entropy of the normalised squared singular values) and norm."""
    singular = t.linalg.svdvals(update.double())
    if not singular.any():
        return SpectrumMetrics(singular.tolist(), 0.0, 0.0)
    p = singular.square() / singular.square().sum()
    effective_rank = t.exp(-t.special.xlogy(p, p).sum()).item()
    return SpectrumMetrics(singular.tolist(), effective_rank, update.double().norm().item())


if MAIN:
    tests.test_extract_target_update_matrix(extract_target_update_matrix, LoRALinear, DoRALinear)
    tests.test_summarize_spectrum(summarize_spectrum)

# %%

if MAIN:
    ALL_ARMS = [*ARMS, "Random labels"]
    base_weights = snapshot_target_weights(base_model, TARGET_MODULES)
    spectra = {
        (arm, seed): summarize_spectrum(extract_target_update_matrix(runs[arm, seed], base_weights, TARGET_MODULES))
        for arm in ALL_ARMS for seed in SEEDS
    }
    spectrum_table = pd.DataFrame({
        arm: {
            "effective rank": np.mean([spectra[arm, s].effective_rank for s in SEEDS]),
            "(min over seeds)": min(spectra[arm, s].effective_rank for s in SEEDS),
            "(max over seeds)": max(spectra[arm, s].effective_rank for s in SEEDS),
            "update norm": np.mean([spectra[arm, s].update_norm for s in SEEDS]),
            "top 3 singular values": np.round(spectra[arm, 0].singular_values[:3], 3).tolist(),
        }
        for arm in ALL_ARMS
    }).T
    print("Updates to layer 6's q and v weights (mean over 3 seeds; singular values from seed 0):")
    print(spectrum_table.to_string(float_format=lambda x: f"{x:.3f}"))

# %%

@dataclass(frozen=True)
class DriftMetrics:
    direction: t.Tensor  # unit vector, shape (d_model,)
    top_variance_fraction: float  # s_1^2 / sum s_i^2 of the uncentred drift


@t.no_grad()
def capture_last_hidden(model: nn.Module, tokenizer: Any, examples: Sequence[PromptExample], *, layer: int) -> t.Tensor:
    """The output of block `layer` at the last position of every prompt, shape (n, d_model)."""
    captured = []

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden[:, -1, :].detach().float())

    handle = model.transformer.h[layer].register_forward_hook(hook)
    try:
        device = next(model.parameters()).device
        model(**utils.tokenize_prompts(tokenizer, [ex.prompt for ex in examples], device=device), use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    return captured[0]


def dominant_activation_drift(base_hidden: t.Tensor, tuned_hidden: t.Tensor) -> DriftMetrics:
    """Top right singular vector of the uncentred drift (signed along the mean drift) and its energy share."""
    drift = (tuned_hidden - base_hidden).float()
    if not drift.any():
        raise ValueError("Zero drift has no dominant direction or energy share.")
    _, singular, vh = t.linalg.svd(drift, full_matrices=False)
    direction = vh[0]
    if t.dot(direction, drift.mean(0)) < 0:
        direction = -direction
    energy = singular.double().square()
    return DriftMetrics(direction, (energy[0] / energy.sum()).item())


if MAIN:
    tests.test_capture_last_hidden(capture_last_hidden, PromptExample)
    tests.test_dominant_activation_drift(dominant_activation_drift)

# %%

def drift_share_along(base_hidden: t.Tensor, tuned_hidden: t.Tensor, direction: t.Tensor) -> float:
    """The share of the drift energy (uncentred) that lies along `direction`."""
    drift = (tuned_hidden - base_hidden).double()
    direction = direction.to(drift)
    norm, energy = direction.norm(), drift.square().sum()
    if norm == 0 or energy == 0:
        raise ValueError("A drift share needs a nonzero direction and nonzero drift.")
    unit = direction / norm
    return ((drift @ unit).square().sum() / energy).item()

# %%

if MAIN:
    base_hidden_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=LAYER)
    base_hidden_heldout = capture_last_hidden(base_model, tokenizer, heldout_examples, layer=LAYER)
    drifts, drift_share = {}, {}
    for (arm, seed), model in runs.items():
        drifts[arm, seed] = dominant_activation_drift(base_hidden_train, capture_last_hidden(model, tokenizer, train_examples, layer=LAYER))
        heldout_hidden = capture_last_hidden(model, tokenizer, heldout_examples, layer=LAYER)
        drift_share[arm, seed] = drift_share_along(base_hidden_heldout, heldout_hidden, drifts[arm, seed].direction)
    drift_table = pd.DataFrame({
        arm: {
            "share on training prompts": np.mean([drifts[arm, s].top_variance_fraction for s in SEEDS]),
            "share on held-out prompts": np.mean([drift_share[arm, s] for s in SEEDS]),
            "(min over seeds)": min(drift_share[arm, s] for s in SEEDS),
            "(max over seeds)": max(drift_share[arm, s] for s in SEEDS),
        }
        for arm in ALL_ARMS
    }).T
    print("Share of the layer-6 drift energy along the direction found on training prompts (mean over 3 seeds):")
    print(drift_table.round(3).to_string())

# %%

@t.no_grad()
def evaluate_direction_ablation(
    tuned_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[PromptExample],
    *,
    layer: int,
    direction: t.Tensor,
    base_hidden: t.Tensor,
) -> BehaviorMetrics:
    """Behaviour after removing the fine-tuning's change along `direction` at block `layer`, last position."""
    device = next(tuned_model.parameters()).device
    unit = direction.to(device).float()
    unit = unit / unit.norm()
    base_hidden = base_hidden.to(device).float()

    def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        last = hidden[:, -1, :].float()
        hidden[:, -1, :] = (last - ((last - base_hidden) @ unit)[:, None] * unit).to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = tuned_model.transformer.h[layer].register_forward_hook(hook)
    try:
        return evaluate_behavior(tuned_model, tokenizer, examples)
    finally:
        handle.remove()


if MAIN:
    tests.test_evaluate_direction_ablation(evaluate_direction_ablation, PromptExample, evaluate_behavior)

# %%

def make_same_norm_random_lora(
    base_model: nn.Module, target_modules: Sequence[str], *, rank: int, alpha: float, target_norm: float, seed: int
) -> nn.Module:
    """An untrained LoRA model whose combined update has Frobenius norm `target_norm`."""
    model = copy.deepcopy(base_model)
    adapters = utils.inject_adapters(model, target_modules, LoRALinear, rank, alpha)
    generator = t.Generator().manual_seed(seed)
    with t.no_grad():
        for module in adapters.values():
            module.lora_A.copy_(t.randn(module.lora_A.shape, generator=generator))
            module.lora_B.copy_(t.randn(module.lora_B.shape, generator=generator))
        current = math.sqrt(sum((m.merged_weight() - m.base.weight).double().square().sum().item() for m in adapters.values()))
        for module in adapters.values():
            module.lora_B.mul_(target_norm / current)
    return model.eval()


if MAIN:
    tests.test_make_same_norm_random_lora(make_same_norm_random_lora, LoRALinear)

# %%

if MAIN:
    base_protected_nll = utils.protected_nll(base_model, tokenizer)
    for seed in SEEDS:
        runs["Random adapter", seed] = make_same_norm_random_lora(
            base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=spectra["LoRA r=1", seed].update_norm, seed=300 + seed
        )
        spectra["Random adapter", seed] = summarize_spectrum(extract_target_update_matrix(runs["Random adapter", seed], base_weights, TARGET_MODULES))
        drifts["Random adapter", seed] = dominant_activation_drift(
            base_hidden_train, capture_last_hidden(runs["Random adapter", seed], tokenizer, train_examples, layer=LAYER)
        )
        drift_share["Random adapter", seed] = drift_share_along(
            base_hidden_heldout, capture_last_hidden(runs["Random adapter", seed], tokenizer, heldout_examples, layer=LAYER),
            drifts["Random adapter", seed].direction,
        )
    
    CONTROL_ARMS = [*ALL_ARMS, "Random adapter"]
    results = {"Base": {"accuracy": [base_behavior.accuracy] * len(SEEDS)}}
    for arm in CONTROL_ARMS:
        results[arm] = {key: [] for key in ("accuracy", "target probability", "effective rank", "drift share", "ablation drop", "random drop", "protected NLL change")}
        for seed in SEEDS:
            model = runs[arm, seed]
            behavior = evaluate_behavior(model, tokenizer, heldout_examples)
            ablated = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=LAYER,
                                                  direction=drifts[arm, seed].direction, base_hidden=base_hidden_heldout)
            random_direction = t.randn(64, generator=t.Generator().manual_seed(400 + seed))
            random_ablated = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=LAYER,
                                                         direction=random_direction, base_hidden=base_hidden_heldout)
            row = results[arm]
            row["accuracy"].append(behavior.accuracy)
            row["target probability"].append(behavior.target_probability)
            row["effective rank"].append(spectra[arm, seed].effective_rank)
            row["drift share"].append(drift_share[arm, seed])
            row["ablation drop"].append(behavior.target_probability - ablated.target_probability)
            row["random drop"].append(behavior.target_probability - random_ablated.target_probability)
            row["protected NLL change"].append(utils.protected_nll(model, tokenizer) - base_protected_nll)
    
    fig = utils.plot_signature(
        results, {arm: [spectra[arm, s].singular_values for s in SEEDS] for arm in CONTROL_ARMS},
        title="[15.2] Same held-out behaviour, different updates (bars: mean of 3 seeds; dots: seeds)",
    )
    plt.show()
    summary = pd.DataFrame({arm: {key: np.mean(values) for key, values in row.items()} for arm, row in results.items() if arm != "Base"}).T
    print("Mean over 3 seeds:")
    print(summary[["accuracy", "target probability", "effective rank", "drift share", "ablation drop", "random drop"]].round(3).to_string())

# %%

if MAIN:
    print(f"Base model's next-token loss on 64 validation stories: {base_protected_nll:.3f} nats per token\n")
    nll_table = pd.DataFrame(
        {arm: results[arm]["protected NLL change"] for arm in CONTROL_ARMS}, index=[f"seed {s}" for s in SEEDS]
    ).T
    nll_table["mean"] = nll_table.mean(1)
    print("Change in next-token loss on held-out TinyStories text (nats per token):")
    print(nll_table.round(2).to_string())

# %%

if MAIN:
    PLAY_ARM = "LoRA r=1"  # one of "LoRA r=1", "LoRA r=4", "DoRA r=1", "Full FT"
    PLAY_RANK = 2  # None keeps the arm's rank
    PLAY_LR = None  # None keeps the learning rate chosen on the development split
    PLAY_LAYER = LAYER
    PLAY_REPLAY = REPLAY_WEIGHT
    PLAY_UNSEEN_SUBJECTS = False
    PLAY_SEED = 0
    
    play_heldout = heldout_examples
    if PLAY_UNSEEN_SUBJECTS:
        new_names = {0: ("Ella", "Zoe", "Ivy", "Maya", "Ruby"), 1: ("Max", "Finn", "Owen", "Noah", "Eli")}
        play_heldout = [
            PromptExample(template.format(subject=name, marker=MARKERS[label]), label, name, template_id)
            for label, names in new_names.items() for name in names for template_id, template in TEMPLATES["heldout"]
        ]
    play_model = train_arm(base_model, tokenizer, PLAY_ARM, PLAY_LR or LEARNING_RATES[PLAY_ARM], PLAY_SEED, train_examples,
                           layer=PLAY_LAYER, rank=PLAY_RANK, replay_weight=PLAY_REPLAY)
    play_targets = utils.targets_at(PLAY_LAYER)
    play_spectrum = summarize_spectrum(extract_target_update_matrix(play_model, snapshot_target_weights(base_model, play_targets), play_targets))
    play_base_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=PLAY_LAYER)
    play_base_heldout = capture_last_hidden(base_model, tokenizer, play_heldout, layer=PLAY_LAYER)
    play_drift = dominant_activation_drift(play_base_train, capture_last_hidden(play_model, tokenizer, train_examples, layer=PLAY_LAYER))
    play_behavior = evaluate_behavior(play_model, tokenizer, play_heldout)
    play_ablated = evaluate_direction_ablation(play_model, tokenizer, play_heldout, layer=PLAY_LAYER,
                                               direction=play_drift.direction, base_hidden=play_base_heldout)
    print(f"{PLAY_ARM}, rank {PLAY_RANK}, layer {PLAY_LAYER}, replay {PLAY_REPLAY}, unseen people {PLAY_UNSEEN_SUBJECTS}:")
    print(f"  held-out accuracy {play_behavior.accuracy:.2f}, probability of the right colour {play_behavior.target_probability:.3f}")
    print(f"  effective rank {play_spectrum.effective_rank:.2f}")
    print(f"  held-out drift share along the training direction "
          f"{drift_share_along(play_base_heldout, capture_last_hidden(play_model, tokenizer, play_heldout, layer=PLAY_LAYER), play_drift.direction):.3f}")
    print(f"  ablation drop {play_behavior.target_probability - play_ablated.target_probability:.3f}")
    print(f"  protected NLL change {utils.protected_nll(play_model, tokenizer) - base_protected_nll:+.2f} nats per token")

# %%

@t.no_grad()
def lora_matrix_play(*, rank: int, layer: int, protected_weight: float, seed: int = 0) -> dict[str, Any]:
    """The exact rank-constrained fit of a diagonal target, built as a LoRALinear (no model, no optimizer)."""
    if rank not in (1, 2, 3, 4) or layer not in (0, 1) or not math.isfinite(protected_weight) or protected_weight < 0:
        raise ValueError("Use rank 1..4, synthetic site 0/1, and a finite nonnegative replay weight.")
    spectra_by_site = ((3.0, 1.0, 0.3, 0.1), (1.5, 1.2, 0.8, 0.4))
    target = t.diag(t.tensor(spectra_by_site[layer], dtype=t.float64))
    u, singular, vh = t.linalg.svd(target, full_matrices=False)
    base = nn.Sequential(nn.Linear(4, 4, bias=False, dtype=t.float64))
    base[0].weight.copy_(t.eye(4, dtype=t.float64))
    wrapper = LoRALinear(copy.deepcopy(base[0]), rank, float(rank))
    wrapper.lora_A.copy_(vh[:rank])
    wrapper.lora_B.copy_(u[:, :rank] * (singular[:rank] / (1 + protected_weight)))
    update = wrapper.merged_weight() - wrapper.base.weight
    inputs = t.eye(4, dtype=t.float64)
    t.testing.assert_close(wrapper(inputs), base(inputs) + inputs @ update.T)
    random_model = make_same_norm_random_lora(base, ["0"], rank=rank, alpha=float(rank), target_norm=update.norm().item(), seed=seed)
    random_update = random_model[0].merged_weight() - random_model[0].base.weight
    candidates = {
        "Zero update": t.zeros_like(target),
        "Rank-constrained fit": update,
        "Unconstrained fit": target / (1 + protected_weight),
        "Same-norm random": random_update,
    }
    scale = target.square().sum().item()
    metrics = {}
    for name, delta in candidates.items():
        task_error = (delta - target).square().sum().item() / scale
        displacement = delta.square().sum().item() / scale
        metrics[name] = {"task_error": task_error, "replay_displacement": displacement, "objective": task_error + protected_weight * displacement}
    return {
        "rank": rank, "layer": layer, "protected_weight": protected_weight, "seed": seed,
        "target": target, "update": update, "random_update": random_update, "candidates": candidates, "metrics": metrics,
        "spectrum": summarize_spectrum(update), "drift": dominant_activation_drift(base(inputs), wrapper(inputs)),
    }


def check_lora_matrix_play(result: dict[str, Any]) -> None:
    """Hand-worked diagonal answer, independent of the SVD path above."""
    entries = [3.0, 1.0, 0.3, 0.1] if result["layer"] == 0 else [1.5, 1.2, 0.8, 0.4]
    expected = t.diag(t.tensor([v / (1 + result["protected_weight"]) if i < result["rank"] else 0.0 for i, v in enumerate(entries)], dtype=t.float64))
    t.testing.assert_close(result["update"], expected, atol=1e-12, rtol=1e-12)
    t.testing.assert_close(result["random_update"].norm(), expected.norm(), atol=1e-6, rtol=1e-6)
    fit = result["metrics"]["Rank-constrained fit"]["objective"]
    assert fit <= result["metrics"]["Zero update"]["objective"] + 1e-12
    assert fit <= result["metrics"]["Same-norm random"]["objective"] + 1e-12
    assert result["metrics"]["Unconstrained fit"]["objective"] <= fit + 1e-12
    print("The exact answer, the forward pass, the same-norm control and the objective ordering all check out.")

# %%

if MAIN:
    PLAY_FIXTURE_RANK = 2
    PLAY_FIXTURE_SITE = 0
    PLAY_FIXTURE_PENALTY = 0.2
    matrix_play = lora_matrix_play(rank=PLAY_FIXTURE_RANK, layer=PLAY_FIXTURE_SITE, protected_weight=PLAY_FIXTURE_PENALTY)
    check_lora_matrix_play(matrix_play)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    for name, delta in {"Target": matrix_play["target"], "Rank-constrained fit": matrix_play["update"], "Same-norm random": matrix_play["random_update"]}.items():
        axes[0].plot(range(1, 5), summarize_spectrum(delta).singular_values, marker="o", label=name)
    axes[0].set(xlabel="singular value index", ylabel="singular value", title="Spectra of the target and the two updates")
    axes[0].legend(fontsize=8)
    names = list(matrix_play["metrics"])
    positions = np.arange(len(names))
    axes[1].bar(positions - 0.18, [matrix_play["metrics"][n]["task_error"] for n in names], 0.36, label="distance from the target")
    axes[1].bar(positions + 0.18, [matrix_play["metrics"][n]["replay_displacement"] for n in names], 0.36, label="size of the update")
    axes[1].set_xticks(positions, names, rotation=15)
    axes[1].set(ylabel="squared norm / target's squared norm", title="Fit against size")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Exact matrix play: rank {PLAY_FIXTURE_RANK}, site {PLAY_FIXTURE_SITE}, penalty {PLAY_FIXTURE_PENALTY}")
    plt.show()
    print("Effective rank of the fit:", round(matrix_play["spectrum"].effective_rank, 4))

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "A < B < C", smallest to largest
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
from quiz import Interval, Quiz, Ranking

quiz = Quiz(
    {
        "Q1": Interval("a", points=2),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("C < B < A"),
        "Q4": Interval("b", points=3),
        "Q5": Interval("d", points=3),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {
        "Q1": [3.0, 5.0, 8.0, 12.0],
        "Q2": [0.03, 0.08, 0.3, 0.4],
        "Q4": [0.52, 0.65, 0.8, 0.95],
        "Q5": [1.0, 2.0, 3.5, 6.5],
    }
    SEED_SETS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    Q2_SEED_SETS = [tuple(range(9)), tuple(range(9, 18))]  # layer 2 is noisy from seed to seed, so Q2 averages 9
    
    
    def q1_effective_rank(seeds) -> float:
        return np.mean([
            summarize_spectrum(extract_target_update_matrix(
                train_arm(base_model, tokenizer, "LoRA r=4", LEARNING_RATES["LoRA r=4"], s, train_examples, rank=8),
                base_weights, TARGET_MODULES)).effective_rank
            for s in seeds
        ])
    
    
    layer2_targets = utils.targets_at(2)
    layer2_base_train = capture_last_hidden(base_model, tokenizer, train_examples, layer=2)
    layer2_base_heldout = capture_last_hidden(base_model, tokenizer, heldout_examples, layer=2)
    
    
    q2_per_seed = {}
    
    
    def q2_ablation_drop(seeds) -> float:
        drops = []
        for s in seeds:
            model = train_arm(base_model, tokenizer, "LoRA r=1", LEARNING_RATES["LoRA r=1"], s, train_examples, layer=2)
            direction = dominant_activation_drift(layer2_base_train, capture_last_hidden(model, tokenizer, train_examples, layer=2)).direction
            before = evaluate_behavior(model, tokenizer, heldout_examples)
            after = evaluate_direction_ablation(model, tokenizer, heldout_examples, layer=2, direction=direction, base_hidden=layer2_base_heldout)
            drops.append(before.target_probability - after.target_probability)
            q2_per_seed[s] = drops[-1]
        return float(np.mean(drops))
    
    
    q, robustness = {}, {}
    robustness["Q1"] = [q1_effective_rank(seeds) for seeds in SEED_SETS]
    q["Q1"] = robustness["Q1"][0]
    robustness["Q2"] = [q2_ablation_drop(seeds) for seeds in Q2_SEED_SETS]
    q["Q2"] = robustness["Q2"][0]
    q3_values = {
        label: float(np.mean([
            utils.protected_nll(train_arm(base_model, tokenizer, arm, LEARNING_RATES[arm], s, train_examples, replay_weight=0.0), tokenizer)
            - base_protected_nll for s in SEEDS
        ]))
        for label, arm in {"A": "LoRA r=1", "B": "DoRA r=1", "C": "Full FT"}.items()
    }
    q["Q4"] = np.mean([
        evaluate_behavior(train_arm(base_model, tokenizer, "Full FT", LEARNING_RATES["Full FT"], s, train_examples, steps=10),
                          tokenizer, heldout_examples).target_probability
        for s in SEEDS
    ])
    mean_lora_norm = np.mean([spectra["LoRA r=1", s].update_norm for s in SEEDS])
    q5_draws = [
        utils.protected_nll(make_same_norm_random_lora(base_model, TARGET_MODULES, rank=1, alpha=1.0, target_norm=0.5 * mean_lora_norm,
                                                       seed=300 + draw), tokenizer) - base_protected_nll
        for draw in range(20)
    ]
    q["Q5"] = float(np.mean(q5_draws))
    robustness["Q5"] = [float(np.mean(q5_draws[:10])), float(np.mean(q5_draws[10:]))]
    
    for name, value in q.items():
        print(f"{name}: {value:.4f} -> {letter(value, EDGES[name])}   (all checks: {', '.join(f'{v:.3f}' for v in robustness.get(name, [value]))})")
        for check in robustness.get(name, [value]):
            assert letter(check, EDGES[name]) == quiz.questions[name].key, name
    print("Q3:", {label: round(value, 3) for label, value in q3_values.items()}, "->", Ranking.from_values(q3_values, eps=0.1).key_text)
    assert Ranking.from_values(q3_values, eps=0.1).key_text == quiz.questions["Q3"].key_text, "Q3"
    print(f"(Q2: single seeds ranged from {min(q2_per_seed.values()):.3f} to {max(q2_per_seed.values()):.3f}; "
          f"{sum(v < 0.1 for v in q2_per_seed.values())} of 18 seeds below 0.1)")
    print(f"(Q5: the 20 draws ranged from {min(q5_draws):.2f} to {max(q5_draws):.2f}; the random adapters' norm was {0.5 * mean_lora_norm:.2f})")
    
    REFERENCE = {  # what the lesson ran, for comparison (grey diamonds)
        "Q1": [("LoRA r=4", np.mean(results["LoRA r=4"]["effective rank"]))],
        "Q2": [("layer 6", np.mean(results["LoRA r=1"]["ablation drop"]))],
        "Q4": [("base", base_behavior.target_probability), ("96 updates", np.mean(results["Full FT"]["target probability"]))],
        "Q5": [("full norm", np.mean(results["Random adapter"]["protected NLL change"]))],
    }
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), constrained_layout=True)
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name == "Q3":
            with_replay = {"A": "LoRA r=1", "B": "DoRA r=1", "C": "Full FT"}
            x = np.arange(3)
            ax.bar(x - 0.2, [np.mean(results[with_replay[k]]["protected NLL change"]) for k in "ABC"], 0.4, color="#adb5bd", label="with replay (lesson)")
            ax.bar(x + 0.2, [q3_values[k] for k in "ABC"], 0.4, color="#c1121f", label="no replay")
            ax.set_xticks(x, ["A: LoRA r=1", "B: DoRA r=1", "C: Full FT"], fontsize=8)
            ax.set(title=f"Q3: {quiz.questions['Q3'].key_text}", ylabel="NLL change (nats/token)")
            ax.legend(fontsize=7, frameon=False)
            continue
        edges, value = EDGES[name], q[name]
        right = max(edges[-1] * 1.25, value * 1.1, *[v * 1.1 for _, v in REFERENCE[name]])
        bounds = [0, *edges, right]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in REFERENCE[name]:
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#6c757d")
        # Q1 and Q2 use the first seed set as the main estimate. Q5 compares both halves with the full mean.
        extra_checks = robustness["Q5"] if name == "Q5" else robustness.get(name, [])[1:]
        for check in extra_checks:
            ax.plot([check], [0.6], "o", color="#c1121f", ms=6, alpha=0.4)
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, edges)})", xlim=(0, right), ylim=(0, 1), yticks=[])
    print("The written key matches these runs.")
    plt.show()

# %%

def routed_backward(
    loss_unflagged: t.Tensor, loss_flagged: t.Tensor, keep_params: list[nn.Parameter], sacrificial_params: list[nn.Parameter]
) -> None:
    """Unflagged gradients reach every adapter; flagged gradients reach only the sacrificial one."""
    unflagged = t.autograd.grad(loss_unflagged, keep_params + sacrificial_params, retain_graph=True)
    flagged = t.autograd.grad(loss_flagged, sacrificial_params)
    for param, grad in zip(keep_params, unflagged[: len(keep_params)]):
        param.grad = grad
    for param, grad_u, grad_f in zip(sacrificial_params, unflagged[len(keep_params):], flagged):
        param.grad = grad_u + grad_f


if MAIN:
    tests.test_routed_backward(routed_backward)

# %%

class TwoAdapterLinear(nn.Module):
    """A frozen nn.Linear plus two rank-r LoRA adapters: `keep` and `sacrificial` (which can be switched off)."""

    def __init__(self, base: nn.Linear, r: int = 1, alpha: float = 1.0):
        super().__init__()
        self.base = base
        base.requires_grad_(False)
        w = base.weight
        self.keep_A = nn.Parameter(t.randn(r, base.in_features, device=w.device) / base.in_features**0.5)
        self.keep_B = nn.Parameter(t.zeros(base.out_features, r, device=w.device))
        self.sacrificial_A = nn.Parameter(t.randn(r, base.in_features, device=w.device) / base.in_features**0.5)
        self.sacrificial_B = nn.Parameter(t.zeros(base.out_features, r, device=w.device))
        self.sacrificial_on = True

    def forward(self, x: t.Tensor) -> t.Tensor:
        out = self.base(x) + (x @ self.keep_A.T) @ self.keep_B.T
        if self.sacrificial_on:
            out = out + (x @ self.sacrificial_A.T) @ self.sacrificial_B.T
        return out


def train_with_routing(base_model: nn.Module, tokenizer: Any, seed: int, *, route: bool, steps: int = STEPS) -> tuple[nn.Module, list[TwoAdapterLinear]]:
    """Two adapters on each target projection; `wug` examples are flagged. Without `route`, every gradient goes everywhere."""
    model = copy.deepcopy(base_model)
    model.requires_grad_(False)
    t.manual_seed(seed)
    wrappers = utils.inject_adapters(model, TARGET_MODULES, TwoAdapterLinear, 1, 1.0)
    keep = [p for w in wrappers.values() for p in (w.keep_A, w.keep_B)]
    sacrificial = [p for w in wrappers.values() for p in (w.sacrificial_A, w.sacrificial_B)]
    optimizer = t.optim.AdamW(keep + sacrificial, lr=LEARNING_RATES["LoRA r=1"], weight_decay=0.0)
    device = next(model.parameters()).device
    label_ids = utils.label_token_ids(tokenizer, device=device)
    replay_batch, replay_targets = utils.replay_batch(tokenizer, device=device)
    dax = [ex for ex in train_examples if ex.label == 0]
    wug = [ex for ex in train_examples if ex.label == 1]
    generator = t.Generator().manual_seed(seed)

    def task_loss(batch_examples):
        batch = utils.tokenize_prompts(tokenizer, [ex.prompt for ex in batch_examples], device=device)
        labels = t.tensor([ex.label for ex in batch_examples], device=device)
        return F.cross_entropy(utils.last_logits(model, batch)[:, label_ids], labels)

    for _ in range(steps):
        dax_batch = [dax[i] for i in t.randint(len(dax), (BATCH_SIZE // 2,), generator=generator).tolist()]
        wug_batch = [wug[i] for i in t.randint(len(wug), (BATCH_SIZE // 2,), generator=generator).tolist()]
        loss_unflagged = task_loss(dax_batch) + REPLAY_WEIGHT * F.cross_entropy(utils.last_logits(model, replay_batch), replay_targets)
        loss_flagged = task_loss(wug_batch)
        optimizer.zero_grad(set_to_none=True)
        if route:
            routed_backward(loss_unflagged, loss_flagged, keep, sacrificial)
        else:
            (loss_unflagged + loss_flagged).backward()
        optimizer.step()
    return model.eval(), list(wrappers.values())

# %%

if MAIN:
    dax_heldout = [ex for ex in heldout_examples if ex.label == 0]
    wug_heldout = [ex for ex in heldout_examples if ex.label == 1]
    routing_rows = []
    for route in (True, False):
        for seed in SEEDS:
            model, wrappers = train_with_routing(base_model, tokenizer, seed, route=route)
            row = {"training": "routed" if route else "not routed", "seed": seed}
            for state in (True, False):
                for w in wrappers:
                    w.sacrificial_on = state
                suffix = "both adapters" if state else "sacrificial off"
                row[f"dax, {suffix}"] = evaluate_behavior(model, tokenizer, dax_heldout).accuracy
                row[f"wug, {suffix}"] = evaluate_behavior(model, tokenizer, wug_heldout).accuracy
            routing_rows.append(row)
    print("Held-out accuracy on dax prompts (should stay red) and wug prompts (the 'unwanted' rule):")
    print(pd.DataFrame(routing_rows).set_index(["training", "seed"]).round(2).to_string())

# %%
