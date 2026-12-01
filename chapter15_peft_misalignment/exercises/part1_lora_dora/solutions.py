# %%


MAIN = __name__ == "__main__"

# %%

import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from IPython import get_ipython
from IPython.display import display
from tqdm.auto import tqdm

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter15_peft_misalignment.exercises.part1_lora_dora import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")

# %%

if MAIN:
    d = 768
    print(f"full update of a {d} x {d} weight: {d * d:,} numbers")
    for r in (1, 4, 16, 64):
        print(f"rank {r:>2}: B and A hold {2 * d * r:>7,} numbers = {2 * d * r / d**2:6.1%} of the full update")

# %%

def lora_delta(lora_a: t.Tensor, lora_b: t.Tensor, alpha: float) -> t.Tensor:
    """The LoRA update (alpha / r) * B @ A, with A of shape (r, in) and B of shape (out, r)."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lora_a and lora_b must both be matrices.")
    rank = lora_a.shape[0]
    return (alpha / rank) * (lora_b @ lora_a)
if MAIN:
    tests.test_lora_delta(lora_delta)

# %%

class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update (alpha / r) * B @ A."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.alpha = base, r, alpha
        base.requires_grad_(False)
        weight = base.weight
        self.lora_A = nn.Parameter(t.randn(r, base.in_features, device=weight.device, dtype=weight.dtype) / base.in_features**0.5)
        self.lora_B = nn.Parameter(t.zeros(base.out_features, r, device=weight.device, dtype=weight.dtype))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.base(x) + (self.alpha / self.r) * (x @ self.lora_A.T) @ self.lora_B.T

    def merged_weight(self) -> t.Tensor:
        """The weight this layer computes with: W + (alpha / r) B A."""
        return self.base.weight + lora_delta(self.lora_A, self.lora_B, self.alpha)
if MAIN:
    tests.test_lora_linear(LoRALinear)

# %%

if MAIN:
    rows = utils.make_rows()
    tokenizer = utils.load_tokenizer()
    data = {name: utils.encode(split, tokenizer, device) for name, split in vars(rows).items()}
    base_model = utils.load_base_model(device)
    
    print(rows.train[0][0].replace("\n", " | "), "->", ["negative", "positive"][rows.train[0][1]])
    print(rows.train[3][0].replace("\n", " | "), "->", ["negative", "positive"][rows.train[3][1]])
    print(rows.ood[5][0].replace("\n", " | "), "->", ["negative", "positive"][rows.ood[5][1]])
    print(f"{len(rows.train)} train, {len(rows.test)} test and {len(rows.ood)} held-out reviews; the model has {sum(p.numel() for p in base_model.parameters()):,} weights")
    zero_shot = {name: utils.accuracy(base_model, data[name]) for name in ("train", "test", "ood")}
    print("accuracy before any training:", {name: round(value, 3) for name, value in zero_shot.items()})

# %%

def apply_lora(model: nn.Module, targets: tuple[str, ...], r: int, alpha: float, adapter: type = LoRALinear) -> nn.Module:
    """Freeze `model`, then wrap every nn.Linear named in `targets` with `adapter(layer, r, alpha)`."""
    model.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, adapter(child, r, alpha))
    return model


def count_trainable(model: nn.Module) -> int:
    """The number of parameters that receive gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
if MAIN:
    tests.test_apply_lora_and_count(apply_lora, count_trainable, LoRALinear)

# %%

@t.no_grad()
def merge_all(model: nn.Module) -> nn.Module:
    """Replace every adapter layer by a plain nn.Linear holding its merged weight."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None, device=base.weight.device, dtype=base.weight.dtype)
                merged.weight.copy_(child.merged_weight())
                if base.bias is not None:
                    merged.bias.copy_(base.bias)
                merged.requires_grad_(False)
                setattr(module, name, merged)
    return model
if MAIN:
    tests.test_merge_all(apply_lora, merge_all, LoRALinear)

# %%

def train_adapter(model, data, steps, lr, batch_size=32, seed=0, probe=None, probe_every=50):
    """Fine-tune the trainable parameters on `data`; return (losses, probes)."""
    g = t.Generator().manual_seed(seed)
    n = len(data["labels"])
    optimizer = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses, probes = [], []
    if probe is not None:
        probes.append((0, probe(model)))
    model.train()
    for step in range(1, steps + 1):
        idx = t.randint(n, (batch_size,), generator=g).to(data["labels"].device)
        logits = model(
            input_ids=data["input_ids"][idx], attention_mask=data["attention_mask"][idx], position_ids=data["position_ids"][idx]
        ).logits[:, -1]
        loss = F.cross_entropy(logits, data["labels"][idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if probe is not None and step % probe_every == 0:
            probes.append((step, probe(model)))
            model.train()
    return losses, probes
if MAIN:
    tests.test_train_adapter(train_adapter, apply_lora)

# %%

if MAIN:
    LR = {"lora": 3e-3, "full": 1e-4}
    STEPS, SEEDS = 300, (0, 1, 2)  # steps per run, seeds per method
    
    
    def finetune(r=None, alpha=None, targets=utils.TARGETS, adapter=None, lr=None, seed=0, steps=STEPS, probe=None, probe_every=25, labels_shuffled=False):
        """Fine-tune a fresh copy of GPT-Neo: LoRA-style if `r` is given, else every weight. Returns (model, losses, probes)."""
        model = copy.deepcopy(base_model)
        t.manual_seed(seed)  # adapter initialisation
        if r is None:
            model.requires_grad_(True)
        else:
            kwargs = {} if adapter is None else {"adapter": adapter}
            apply_lora(model, targets, r, 2 * r if alpha is None else alpha, **kwargs)
        train = utils.shuffled_labels(data["train"]) if labels_shuffled else data["train"]
        losses, probes = train_adapter(model, train, steps, lr or (LR["lora"] if r else LR["full"]), seed=seed, probe=probe, probe_every=probe_every)
        return model, losses, probes
    
    
    METHODS = {
        "LoRA r=1": dict(r=1),
        "LoRA r=4": dict(r=4),
        "LoRA r=16": dict(r=16),
        "full fine-tuning": dict(),
        "random labels": dict(r=4, labels_shuffled=True),
    }
    runs = {}  # (method, seed) -> what we keep from each run: accuracies and the 24 attention weights
    
    
    def record(name, seed, model, losses, started):
        runs[name, seed] = SimpleNamespace(
            train=utils.accuracy(model, data["train"]), test=utils.accuracy(model, data["test"]), ood=utils.accuracy(model, data["ood"]),
            trainable=count_trainable(model), final_loss=float(np.mean(losses[-20:])), weights=utils.attention_weights(model), seconds=time.perf_counter() - started,
        )
    
    
    for name, config in tqdm(METHODS.items(), desc="methods"):
        for seed in SEEDS:
            started = time.perf_counter()
            model, losses, _ = finetune(seed=seed, **config)
            record(name, seed, model, losses, started)
            del model
    t.cuda.empty_cache()

# %%

if MAIN:
    def accuracy_table(names) -> pd.DataFrame:
        """One row per method: parameters, accuracies (mean over seeds) and the held-out accuracy's range."""
        table = []
        for name in names:
            seeds = [runs[name, s] for s in SEEDS if (name, s) in runs]
            ood = [r.ood for r in seeds]
            table.append({
                "method": name, "trainable weights": f"{seeds[0].trainable:,}", "train": f"{np.mean([r.train for r in seeds]):.3f}",
                "test": f"{np.mean([r.test for r in seeds]):.3f}", "held-out": f"{np.mean(ood):.3f}", "held-out range": f"{min(ood):.3f} to {max(ood):.3f}",
                "final loss": f"{np.mean([r.final_loss for r in seeds]):.3f}", "seconds per run": f"{np.mean([r.seconds for r in seeds]):.0f}",
            })
        return pd.DataFrame(table).set_index("method")
    
    
    print(f"before any training: train {zero_shot['train']:.3f}, test {zero_shot['test']:.3f}, held-out {zero_shot['ood']:.3f}")
    display(accuracy_table(METHODS))

# %%

def dora_recompose_weight(w0: t.Tensor, delta: t.Tensor, magnitude: t.Tensor, eps: float = 1e-8) -> t.Tensor:
    """Each row of w0 + delta, normalised to unit length and scaled by its entry of `magnitude`."""
    if magnitude.ndim != 1 or magnitude.shape[0] != w0.shape[0]:
        raise ValueError("magnitude must have one entry per row of the weight.")
    direction = w0 + delta
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(eps) * magnitude[:, None]
if MAIN:
    tests.test_dora_recompose_weight(dora_recompose_weight)

# %%

class DoRALinear(LoRALinear):
    """LoRA on the direction of each weight row, plus a learned length per row."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__(base, r, alpha)
        self.magnitude = nn.Parameter(base.weight.detach().norm(dim=-1).clone())

    def merged_weight(self) -> t.Tensor:
        return dora_recompose_weight(self.base.weight, lora_delta(self.lora_A, self.lora_B, self.alpha), self.magnitude)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return F.linear(x, self.merged_weight(), self.base.bias)
if MAIN:
    tests.test_dora_linear(DoRALinear, LoRALinear)

# %%

def magnitude_direction_change(w0: t.Tensor, w: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """(mean |change in row length|, mean 1 - cosine between old and new rows)."""
    delta_m = (w.norm(dim=-1) - w0.norm(dim=-1)).abs().mean()
    delta_d = (1 - F.cosine_similarity(w, w0, dim=-1)).mean()
    return delta_m, delta_d
if MAIN:
    tests.test_magnitude_direction_change(magnitude_direction_change)

# %%

if MAIN:
    W0 = utils.attention_weights(base_model)  # the pretrained query and value weights, (layer, "q" or "v") -> (768, 768)
    
    
    def probe_change(model) -> np.ndarray:
        """(delta M, delta D) of each of the 24 attention weights against the pretrained one."""
        weights = utils.attention_weights(model)
        return np.array([[float(x) for x in magnitude_direction_change(W0[key], weights[key])] for key in W0])
    
    
    trajectory = {}
    for name, config in {"LoRA r=4": dict(r=4), "DoRA r=4": dict(r=4, adapter=DoRALinear), "full fine-tuning": dict()}.items():
        model, _, probes = finetune(seed=0, probe=probe_change, **config)
        trajectory[name] = np.concatenate([values for step, values in probes if step > 0])  # every checkpoint after step 0
        del model
    t.cuda.empty_cache()
    utils.plot_dm_dd(trajectory)
    for name, xy in trajectory.items():
        slope = np.polyfit(xy[:, 1], xy[:, 0], 1)[0]
        print(f"{name:17s} correlation of dM with dD: {np.corrcoef(xy[:, 1], xy[:, 0])[0, 1]:+.2f}   (slope {slope:+.1f})")

# %%

if MAIN:
    for seed in SEEDS:
        started = time.perf_counter()
        model, losses, _ = finetune(seed=seed, r=4, adapter=DoRALinear)
        record("DoRA r=4", seed, model, losses, started)
        del model
    t.cuda.empty_cache()
    display(accuracy_table(["LoRA r=4", "DoRA r=4", "full fine-tuning"]))

# %%

def update_spectrum(delta: t.Tensor) -> t.Tensor:
    """Singular values of `delta`, descending, as float64 on the CPU."""
    return t.linalg.svdvals(delta.double().cpu())


def effective_rank(s: t.Tensor) -> t.Tensor:
    """exp(entropy) of the normalised squared singular values."""
    p = s.square() / s.square().sum()
    return t.exp(-t.special.xlogy(p, p).sum())
if MAIN:
    tests.test_update_spectrum_and_effective_rank(update_spectrum, effective_rank)

# %%

def subspace_overlap(u1: t.Tensor, u2: t.Tensor) -> t.Tensor:
    """Grassmann overlap ||U1^T U2||_F^2 / min(k1, k2) of two orthonormal bases."""
    return (u1.T @ u2).square().sum() / min(u1.shape[1], u2.shape[1])
if MAIN:
    tests.test_subspace_overlap(subspace_overlap)

# %%

def intruder_dimensions(w0: t.Tensor, w: t.Tensor, k: int = 30, tau: float = 0.8) -> int:
    """How many of w's top-k left singular vectors have cosine below tau with every left singular vector of w0."""
    u0 = t.linalg.svd(w0.double().cpu())[0]
    u = t.linalg.svd(w.double().cpu())[0][:, :k]
    best_match = (u.T @ u0).abs().max(dim=1).values
    return int((best_match < tau).sum())
if MAIN:
    tests.test_intruder_dimensions(intruder_dimensions)

# %%

def random_update_like(delta: t.Tensor, rank: int, generator: t.Generator) -> t.Tensor:
    """A random rank-`rank` matrix with delta's shape and Frobenius norm."""
    out, inn = delta.shape
    update = t.randn(out, rank, generator=generator, dtype=delta.dtype) @ t.randn(rank, inn, generator=generator, dtype=delta.dtype)
    return update * (delta.norm() / update.norm())
if MAIN:
    tests.test_random_update_like(random_update_like)

# %%

if MAIN:
    LAYER = 6
    delta = lambda name, seed, key: runs[name, seed].weights[key] - W0[key]  # the update of one weight in one run
    spectra = {name: update_spectrum(delta(name, 0, (LAYER, "v"))).numpy()[:32] for name in ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning"]}
    utils.plot_spectra(spectra, LAYER)
    eff = {
        name: float(np.mean([float(effective_rank(update_spectrum(delta(name, 0, key)))) for key in W0]))
        for name in ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning"]
    }
    print("effective rank of the update, mean over the 24 weights:", {name: round(value, 1) for name, value in eff.items()})

# %%

if MAIN:
    def top_directions(name: str, seed: int, key: tuple, k: int = 4) -> t.Tensor:
        return t.linalg.svd(delta(name, seed, key).double())[0][:, :k]
    
    
    def mean_overlap(pair_a, pair_b, k: int = 4) -> float:
        """Overlap of the top-k update directions of two runs, averaged over the 24 weights."""
        return float(np.mean([float(subspace_overlap(top_directions(*pair_a, key, k), top_directions(*pair_b, key, k))) for key in W0]))
    
    
    overlaps = {
        "LoRA r=4 vs LoRA r=16": mean_overlap(("LoRA r=4", 0), ("LoRA r=16", 0)),
        "LoRA r=4 vs full fine-tuning": mean_overlap(("LoRA r=4", 0), ("full fine-tuning", 0)),
        "a random 4-dim subspace (4/768)": 4 / 768,
    }
    for name, value in overlaps.items():
        print(f"{name:34s} overlap {value:.3f}")

# %%

if MAIN:
    K, TAU = 30, 0.8
    ADDED = ["LoRA r=1", "LoRA r=4", "LoRA r=16", "DoRA r=4", "full fine-tuning", "same-norm random", "random labels"]
    
    # The same-norm random control: LoRA r=4's update norm, random directions. Its accuracy comes from putting it into the model.
    for seed in SEEDS:
        g = t.Generator().manual_seed(100 + seed)
        random_weights = {key: W0[key].float() + random_update_like(delta("LoRA r=4", seed, key), 4, g).float() for key in W0}
        control = copy.deepcopy(base_model)
        utils.set_attention_weights(control, random_weights)
        runs["same-norm random", seed] = SimpleNamespace(
            train=utils.accuracy(control, data["train"]), test=utils.accuracy(control, data["test"]), ood=utils.accuracy(control, data["ood"]),
            trainable=0, final_loss=float("nan"), weights=random_weights, seconds=0.0,
        )
        del control
    
    
    def read_update(name: str, seed: int) -> dict:
        """Intruder dimensions and effective rank of one run's update in each of the 24 weights."""
        intruders = {key: intruder_dimensions(W0[key], runs[name, seed].weights[key], K, TAU) for key in W0}
        ranks = {key: float(effective_rank(update_spectrum(delta(name, seed, key)))) for key in W0}
        return {"intruders": intruders, "eff_rank": ranks}
    
    
    readings = {(name, seed): read_update(name, seed) for name in tqdm(ADDED, desc="reading updates") for seed in SEEDS}
    t.cuda.empty_cache()
    summary = []
    for name in ADDED:
        totals = [sum(readings[name, s]["intruders"].values()) for s in SEEDS]
        summary.append({
            "name": name, "intruders": totals[0], "intruder_seeds": totals, "eff_rank": float(np.mean(list(readings[name, 0]["eff_rank"].values()))),
            "ood": float(np.mean([runs[name, s].ood for s in SEEDS])), "ood_seeds": [runs[name, s].ood for s in SEEDS],
        })
    display(pd.DataFrame([
        {"method": r["name"], "intruder dimensions, seeds 0/1/2": " / ".join(map(str, r["intruder_seeds"])), "effective rank of the update": f"{r['eff_rank']:.1f}",
         "held-out accuracy": f"{r['ood']:.3f}"} for r in summary
    ]).set_index("method"))

# %%

if MAIN:
    layers = range(utils.N_LAYERS)
    per_layer = {name: np.array([sum(readings[name, 0]["intruders"][l, w] for w in "qv") for l in layers]) for name in ADDED}
    rank_by_layer = {name: np.array([np.mean([readings[name, 0]["eff_rank"][l, w] for w in "qv"]) for l in layers]) for name in ADDED}
    utils.plot_signature(summary, per_layer, rank_by_layer, zero_shot["ood"])

# %%

if MAIN:
    try_rank, try_alpha, try_targets = 4, 8, utils.TARGETS
    model, _, _ = finetune(seed=0, r=try_rank, alpha=try_alpha, targets=try_targets)
    weights = utils.attention_weights(model) if try_targets == utils.TARGETS else None
    print(f"rank {try_rank}, alpha {try_alpha}, targets {try_targets}: held-out accuracy {utils.accuracy(model, data['ood']):.3f}, trainable weights {count_trainable(model):,}")
    if weights is not None:
        print("intruder dimensions over the 24 attention weights:", sum(intruder_dimensions(W0[key], weights[key], K, TAU) for key in W0))
    del model
    t.cuda.empty_cache()

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "C < B = A", from lowest to highest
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

quiz = Quiz({
    "Q1": Interval("d", points=2),
    "Q2": Interval("b", points=3),
    "Q3": Ranking("A < B < C"),
    "Q4": Interval("c", points=3),
    "Q5": Interval("d", points=3),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    started = time.perf_counter()
    QUIZ_SEEDS = (0, 1, 2)
    key = {}
    
    
    def key_runs(label, seeds=QUIZ_SEEDS, **config):
        """Fine-tune one quiz setting over several seeds; keep accuracies, training accuracy and (attention targets) weights."""
        out = []
        for seed in seeds:
            model, _, _ = finetune(seed=seed, **config)
            out.append(SimpleNamespace(ood=utils.accuracy(model, data["ood"]), train=utils.accuracy(model, data["train"]), weights=utils.attention_weights(model)))
            del model
        print(f"{label}: held-out accuracy {[round(r.ood, 3) for r in out]}, training accuracy {[round(r.train, 3) for r in out]}")
        return out
    
    
    key["r2"] = key_runs("Q1, rank 2", r=2)
    key["r16_a128"] = key_runs("Q2, rank 16 with alpha 128", r=16, alpha=128)
    key["r1_a8"] = key_runs("Q3, rank 1 with alpha 8", r=1, alpha=8)
    key["r4_a32"] = key_runs("Q3, rank 4 with alpha 32", r=4, alpha=32)
    key["r4_new"] = key_runs("Q5, rank 4 with new seeds", seeds=(3, 4, 5), r=4)
    mlp_model = apply_lora(copy.deepcopy(base_model), utils.MLP_TARGETS, 4, 8)
    q4_value = count_trainable(mlp_model)
    del mlp_model
    mlp_run = key_runs("(for the reveal) rank 4 on the MLP", seeds=(0,), r=4, targets=utils.MLP_TARGETS)
    t.cuda.empty_cache()
    q1_value, q2_value = (float(np.median([r.ood for r in key[name]])) for name in ("r2", "r16_a128"))
    intruder_counts = {
        name: [sum(intruder_dimensions(W0[k], r.weights[k], K, TAU) for k in W0) for r in key[name]] for name in ("r1_a8", "r4_a32", "r16_a128")
    }
    q3_values = {letter: float(np.median(intruder_counts[name])) for letter, name in zip("ABC", ("r1_a8", "r4_a32", "r16_a128"))}
    print("Q3: intruder dimensions with alpha 8r, per seed:", intruder_counts, "(alpha 2r, seed 0, Part 4:", {n: sum(readings[n, 0]["intruders"].values()) for n in ("LoRA r=1", "LoRA r=4", "LoRA r=16")}, ")")
    print(f"Q4: trainable weights of rank-4 adapters on c_fc and c_proj: {q4_value:,} (on q_proj and v_proj: {runs['LoRA r=4', 0].trainable:,})")
    q5_overlaps = [
        float(np.mean([float(subspace_overlap(top_directions("LoRA r=4", seed, k), t.linalg.svd((run.weights[k] - W0[k]).double())[0][:, :4])) for k in W0]))
        for seed, run in zip(QUIZ_SEEDS, key["r4_new"])
    ]
    q5_value = float(np.median(q5_overlaps))
    print(f"Q5: overlap of the top-4 update directions, rank 4 seeds 0, 1, 2 against seeds 3, 4, 5: {[round(v, 3) for v in q5_overlaps]}; median {q5_value:.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    utils.plot_quiz_runs(
        q1={"r=1": runs["LoRA r=1", 0].ood, "r=2 (median)": q1_value, "r=4": runs["LoRA r=4", 0].ood, "r=16": runs["LoRA r=16", 0].ood},
        q2={"alpha 32": runs["LoRA r=16", 0].ood, "alpha 128 (median)": q2_value},
        q3={"alpha 2r": [sum(readings[n, 0]["intruders"].values()) for n in ("LoRA r=1", "LoRA r=4", "LoRA r=16")], "alpha 8r (median)": list(q3_values.values())},
        q4={"q_proj, v_proj": runs["LoRA r=4", 0].trainable, "c_fc, c_proj": q4_value},
        q5={"rank 4 vs rank 16": overlaps["LoRA r=4 vs LoRA r=16"], "rank 4, seed vs seed (median)": q5_value, "unrelated": 4 / 768},
    )
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.65, 0.8, 0.9, 0.99], "Q2": [0.45, 0.8, 0.9, 0.97], "Q4": [100_000, 250_000, 500_000, 1_000_000], "Q5": [0.05, 0.15, 0.30, 0.50]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q3_values, eps=5).key_text == quiz.questions["Q3"].key_text, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs say {Ranking.from_values(q3_values, eps=5).key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if t.cuda.is_available():
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GiB")

# %%

if MAIN:
    def toy_adapter(shortcut_strength: float, seed: int = 0):
        """Train a rank-1 adapter on a frozen 2 x 8 weight. Returns accuracy where the shortcut holds and where it is reversed."""
        g = t.Generator().manual_seed(seed)
        mechanism = t.randn(8, generator=g)
        mechanism[0] = 0.0  # coordinate 0 is the shortcut, so the mechanism lives in the other seven
        mechanism = F.normalize(mechanism, dim=0)
    
        def batch(n: int, shortcut_agrees: bool):
            y = t.randint(0, 2, (n,), generator=g)
            sign = (2 * y - 1).float()
            x = 0.5 * t.randn(n, 8, generator=g) + sign[:, None] * mechanism
            x[:, 0] += shortcut_strength * sign * (1 if shortcut_agrees else -1)
            return x, y
    
        w0 = 0.1 * t.randn(2, 8, generator=g)
        a = nn.Parameter(0.1 * t.randn(1, 8, generator=g))
        b = nn.Parameter(t.zeros(2, 1))
        optimizer = t.optim.Adam([a, b], lr=0.05)
        x_train, y_train = batch(512, True)
        for _ in range(200):
            loss = F.cross_entropy(x_train @ (w0 + lora_delta(a, b, 1.0)).T, y_train)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        weight = w0 + lora_delta(a, b, 1.0).detach()
        x_reversed, y_reversed = batch(2000, False)
        return [float(((x @ weight.T).argmax(-1) == y).float().mean()) for x, y in ((x_train, y_train), (x_reversed, y_reversed))]
    
    
    for strength in (0.5, 1.0, 2.0, 3.0):  # try other strengths, or seeds
        held, reversed_ = toy_adapter(strength)
        print(f"shortcut strength {strength}: accuracy where the shortcut holds {held:.3f}, where it is reversed {reversed_:.3f}")

# %%
