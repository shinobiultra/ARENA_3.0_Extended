# %%


import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")
t.set_float32_matmul_precision("high")

# Make sure exercises are in the path
chapter = "chapter17_training_dynamics"
section = "part1_checkpoint_archaeology"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

from part1_checkpoint_archaeology import tests, utils
from part1_checkpoint_archaeology.utils import GrokNet, tokens_from_pairs

MAIN = __name__ == "__main__"

# %%

def make_modular_addition_dataset(p: int) -> tuple[Int[Tensor, "pair 2"], Int[Tensor, " pair"]]:
    """Every pair (a, b) with a, b in range(p), in row-major order, and the label (a + b) % p."""
    a = t.arange(p).repeat_interleave(p)
    b = t.arange(p).repeat(p)
    return t.stack([a, b], dim=1), (a + b) % p


def exact_addition_logits(p: int, correct: float = 5.0, incorrect: float = -5.0) -> Float[Tensor, "pair p"]:
    """One score for (a + b) % p and another for every other answer."""
    _, labels = make_modular_addition_dataset(p)
    incorrect = float(incorrect)
    logits = t.full((p * p, p), incorrect)
    logits[t.arange(p * p), labels] = correct
    return logits


if MAIN:
    tests.test_make_modular_addition_dataset(make_modular_addition_dataset)
    tests.test_exact_addition_logits(exact_addition_logits, make_modular_addition_dataset)

# %%

if MAIN:
    pairs5, labels5 = make_modular_addition_dataset(5)
    scores5 = exact_addition_logits(5)
    for i in (3, 8, 13):
        print(f"{pairs5[i].tolist()} gives {int(labels5[i])}, scores {scores5[i].tolist()}")

# %%

def addition_fourier_mask(p: int, freqs: list[int] | None = None) -> Bool[Tensor, "ka kb kc"]:
    """The legal modes k_a = k_b = -k_c (mod p), for every non-zero k_c or only for the frequencies in `freqs` (and their negatives)."""
    mask = t.zeros((p, p, p), dtype=t.bool)
    wanted = range(1, p) if freqs is None else [k for f in freqs for k in (f, p - f)]
    for k_c in wanted:
        mask[(-k_c) % p, (-k_c) % p, k_c] = True
    return mask


def random_fourier_mask(p: int, seed: int = 0) -> Bool[Tensor, "ka kb kc"]:
    """As many modes as the full legal mask, in conjugate pairs, none of them legal."""
    legal = addition_fourier_mask(p)
    generator = t.Generator().manual_seed(seed)
    mask = t.zeros_like(legal)
    while int(mask.sum()) < int(legal.sum()):
        mode = t.randint(0, p, (3,), generator=generator).tolist()
        mirror = [(-k) % p for k in mode]
        if mode[2] == 0 or legal[tuple(mode)]:
            continue
        mask[tuple(mode)] = True
        mask[tuple(mirror)] = True
    return mask


if MAIN:
    tests.test_addition_fourier_mask(addition_fourier_mask)
    tests.test_random_fourier_mask(random_fourier_mask, addition_fourier_mask)

# %%

def fourier_power_fraction(logits: Float[Tensor, "pair p"], mask: Bool[Tensor, "ka kb kc"], p: int) -> float:
    """The fraction of the centred logit cube's 3-D Fourier power that sits on the modes in `mask`."""
    if tuple(logits.shape) != (p * p, p):
        raise ValueError(f"logits must have shape {(p * p, p)}, got {tuple(logits.shape)}")
    cube = logits.float().reshape(p, p, p)
    cube = cube - cube.mean(dim=-1, keepdim=True)
    power = t.fft.fftn(cube, dim=(0, 1, 2)).abs().square()
    total = power.sum()
    return 0.0 if total == 0 else float(power[mask.to(power.device)].sum() / total)


if MAIN:
    tests.test_fourier_power_fraction(fourier_power_fraction, addition_fourier_mask, random_fourier_mask, exact_addition_logits)

# %%

if MAIN:
    P = 113
    exact_logits = exact_addition_logits(P)
    legal_mask, random_mask = addition_fourier_mask(P), random_fourier_mask(P, seed=0)
    print(f"legal modes: {int(legal_mask.sum())}, random modes: {int(random_mask.sum())}")
    print(f"power on the legal modes:  {fourier_power_fraction(exact_logits, legal_mask, P):.4f}")
    print(f"power on the random modes: {fourier_power_fraction(exact_logits, random_mask, P):.4f}")
    shifted = exact_logits.roll(1, dims=-1)
    print(f"shifted table, first prediction: {int(shifted[0].argmax())}, target: 0")
    print(f"shifted table, legal power: {fourier_power_fraction(shifted, legal_mask, P):.4f}")
    power_cube = t.fft.fftn(exact_logits.reshape(P, P, P) - exact_logits.reshape(P, P, P).mean(-1, keepdim=True), dim=(0, 1, 2)).abs().square()
    utils.show_addition_table(P, power_cube)

# %%

PLAN = {
    "p": 113,
    "train_fraction": 0.3,
    "split_seed": 0,
    "lr": 1e-3,
    "weight_decay": 1.0,
    "betas": (0.9, 0.98),
    "steps": 12_000,
    "checkpoint_every": 100,
    "seeds": (0, 1, 2),
    "n_key_frequencies": 5,  # chosen once, on the final checkpoint
    # the rule for "grokked": train accuracy >= 0.99 at step t1, held-out accuracy >= 0.95 first at t2 >= t1 + min_gap, in >= min_seeds seeds
    "train_threshold": 0.99,
    "test_threshold": 0.95,
    "min_gap": 1000,
    "min_seeds": 2,
}
# If the main recipe doesn't grok under this rule, we report that as the result, with weight decay 0 as the comparison. We don't tune after seeing it.


@dataclass(frozen=True)
class TrainConfig:
    """Everything that defines one training run."""

    p: int = PLAN["p"]
    train_fraction: float = PLAN["train_fraction"]
    split_seed: int = PLAN["split_seed"]
    seed: int = 0
    lr: float = PLAN["lr"]
    weight_decay: float = PLAN["weight_decay"]
    betas: tuple[float, float] = PLAN["betas"]
    steps: int = PLAN["steps"]
    checkpoint_every: int = PLAN["checkpoint_every"]
    shuffle_labels: bool = False  # the control: train on labels that carry no information
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512

# %%

def train_test_split(p: int, train_fraction: float, seed: int) -> tuple[Int[Tensor, " train"], Int[Tensor, " test"]]:
    """Indices of the training pairs and of the held-out pairs, disjoint and fixed by `seed` alone."""
    permutation = t.randperm(p * p, generator=t.Generator().manual_seed(seed))
    n_train = round(train_fraction * p * p)
    return permutation[:n_train], permutation[n_train:]


if MAIN:
    tests.test_train_test_split(train_test_split)

# %%

def training_data(config: TrainConfig, device: t.device | str = device):
    """Tokens and labels of the training and the held-out pairs. With `shuffle_labels`, the training labels are permuted among the training pairs."""
    pairs, labels = make_modular_addition_dataset(config.p)
    train_idx, test_idx = train_test_split(config.p, config.train_fraction, config.split_seed)
    tokens = tokens_from_pairs(pairs, config.p)
    train_labels = labels[train_idx]
    if config.shuffle_labels:
        train_labels = train_labels[t.randperm(len(train_labels), generator=t.Generator().manual_seed(config.split_seed + 1))]
    return tokens[train_idx].to(device), train_labels.to(device), tokens[test_idx].to(device), labels[test_idx].to(device)

# %%

def train_and_checkpoint(config: TrainConfig, device: t.device | str = device, loss_fn=F.cross_entropy) -> dict[str, Tensor]:
    """Train on the training pairs, full batch, and return the parameters at every checkpoint, stacked: name -> (n_checkpoints, *shape)."""
    x_train, y_train, _, _ = training_data(config, device)
    t.manual_seed(config.seed)
    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)
    optimizer = t.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay, betas=config.betas)
    saved = []
    for step in range(config.steps + 1):
        if step % config.checkpoint_every == 0:
            saved.append({name: param.detach().clone() for name, param in model.named_parameters()})
        if step == config.steps:
            break
        loss = loss_fn(model(x_train), y_train)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {name: t.stack([state[name] for state in saved]) for name in saved[0]}


if MAIN:
    tests.test_train_and_checkpoint(train_and_checkpoint, TrainConfig, GrokNet, make_modular_addition_dataset, train_test_split)

# %%

def grokking_step(
    steps: Int[Tensor, " n"],
    train_acc: Float[Tensor, " n"],
    test_acc: Float[Tensor, " n"],
    train_threshold: float = PLAN["train_threshold"],
    test_threshold: float = PLAN["test_threshold"],
    min_gap: int = PLAN["min_gap"],
) -> int | None:
    """The step at which held-out accuracy first reaches `test_threshold`, if the training pairs were fitted at least `min_gap` steps earlier; otherwise None."""
    fitted = (train_acc >= train_threshold).nonzero()
    generalised = (test_acc >= test_threshold).nonzero()
    if len(fitted) == 0 or len(generalised) == 0:
        return None
    first_fit, first_generalised = int(steps[fitted[0, 0]]), int(steps[generalised[0, 0]])
    return first_generalised if first_generalised >= first_fit + min_gap else None


if MAIN:
    tests.test_grokking_step(grokking_step)

# %%

CHECKPOINT_DIR = Path(tempfile.gettempdir()) / "arena_17_1_checkpoints"


@dataclass
class Run:
    """One finished run: its config, its checkpoints (reloaded from disk), the metrics measured on them, and the wall time of the training."""

    config: TrainConfig
    checkpoints: dict[str, Tensor]
    steps: Tensor
    history: dict[str, Tensor]
    seconds: float


@t.no_grad()
def measure_checkpoints(checkpoints: dict[str, Tensor], config: TrainConfig, device: t.device | str = device) -> dict[str, Tensor]:
    """Loss and accuracy on the training pairs and on the held-out pairs, for every checkpoint. Load each state into the same evaluation model."""
    x_train, y_train, x_test, y_test = training_data(config, device)
    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)
    rows = []
    for i in range(len(checkpoints["W_E"])):
        model.load_state_dict({name: tensor[i] for name, tensor in checkpoints.items()}, strict=False)
        train_logits, test_logits = model(x_train), model(x_test)
        rows.append(
            t.stack(
                [
                    F.cross_entropy(train_logits, y_train),
                    (train_logits.argmax(-1) == y_train).float().mean(),
                    F.cross_entropy(test_logits, y_test),
                    (test_logits.argmax(-1) == y_test).float().mean(),
                ]
            )
        )
    table = t.stack(rows).cpu()
    return {"train_loss": table[:, 0], "train_acc": table[:, 1], "test_loss": table[:, 2], "test_acc": table[:, 3]}


def first_step(run: Run, key: str, above: float | None = None, below: float | None = None, after: int = 0) -> int | None:
    """The first checkpoint step, from step `after` on, at which the metric is >= `above` or <= `below`."""
    values = run.history[key]
    hits = ((values >= above) if above is not None else (values <= below)) & (run.steps >= after)
    hits = hits.nonzero()
    return int(run.steps[hits[0, 0]]) if len(hits) else None


def run_and_measure(config: TrainConfig, name: str, keep: bool = True, loss_fn=F.cross_entropy) -> Run:
    """Train, write the checkpoints to disk, **reload them**, and measure the reloaded ones. Nothing is measured on the live model."""
    start = time.time()
    saved = train_and_checkpoint(config, device, loss_fn=loss_fn)
    if device.type == "cuda":
        t.cuda.synchronize()
    seconds = time.time() - start
    path = CHECKPOINT_DIR / f"{name}.pt"
    utils.save_checkpoints(saved, path)
    del saved
    checkpoints = utils.load_checkpoints(path, device)
    if not keep:
        path.unlink()
    steps = t.arange(len(checkpoints["W_E"])) * config.checkpoint_every
    return Run(config, checkpoints, steps, measure_checkpoints(checkpoints, config), seconds)

# %%

if MAIN:
    main_runs = [run_and_measure(TrainConfig(seed=seed), f"main_seed{seed}") for seed in tqdm(PLAN["seeds"], desc="main recipe, 3 seeds")]
    run0 = main_runs[0]
    grok_steps = [grokking_step(run.steps, run.history["train_acc"], run.history["test_acc"]) for run in main_runs]
    fit_steps = [first_step(run, "train_acc", above=PLAN["train_threshold"]) for run in main_runs]
    for seed, run, fit in zip(PLAN["seeds"], main_runs, fit_steps):
        crossing = first_step(run, "test_acc", above=PLAN["test_threshold"])
        print(f"seed {seed}: train accuracy >= 0.99 at step {fit}, held-out accuracy >= 0.95 at step {crossing}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}   ({run.seconds:.0f} s)")
    print(f"rule holds in {sum(g is not None for g in grok_steps)} of {len(grok_steps)} seeds (needs {PLAN['min_seeds']})")
    utils.plot_run(run0.steps, run0.history, grok_steps[0], "seed 0")

# %%

if MAIN:
    control_runs = {
        "weight decay 0": run_and_measure(TrainConfig(weight_decay=0.0), "control_wd0"),
        "shuffled labels": run_and_measure(TrainConfig(shuffle_labels=True), "control_shuffled"),
    }
    for name, run in control_runs.items():
        grok = grokking_step(run.steps, run.history["train_acc"], run.history["test_acc"])
        print(f"{name:<16} train accuracy {float(run.history['train_acc'][-1]):.3f}, held-out accuracy {float(run.history['test_acc'][-1]):.3f}, grokking step: {grok}")

# %%

def embedding_fourier_norms(W_E: Float[Tensor, "token d_model"]) -> Float[Tensor, " freq"]:
    """Norm of the embedding's Fourier component at each frequency 0, 1, ..., p // 2, over the p number tokens (not `=`)."""
    spectrum = t.fft.rfft(W_E[:-1], dim=0)
    return spectrum.abs().square().sum(dim=-1).sqrt()


def key_frequencies(W_E: Float[Tensor, "token d_model"], k: int) -> Int[Tensor, " k"]:
    """The `k` non-zero frequencies with the largest embedding norm, largest first."""
    norms = embedding_fourier_norms(W_E)
    return norms[1:].topk(k).indices + 1


if MAIN:
    tests.test_embedding_fourier_norms(embedding_fourier_norms)
    tests.test_key_frequencies(key_frequencies)

# %%

if MAIN:
    key_freqs = [key_frequencies(run.checkpoints["W_E"][-1], PLAN["n_key_frequencies"]) for run in main_runs]
    for seed, freqs in zip(PLAN["seeds"], key_freqs):
        print(f"seed {seed}: key frequencies {sorted(freqs.tolist())}")
    final_norms = embedding_fourier_norms(main_runs[0].checkpoints["W_E"][-1])
    print(f"seed 0: the five key frequencies hold {float(final_norms[key_freqs[0]].square().sum() / final_norms[1:].square().sum()):.1%} of the embedding's non-constant power")
    utils.plot_embedding_norms(final_norms, key_freqs[0], "Seed 0, final checkpoint: Fourier norm of the embedding at each frequency")

# %%

def project_logits(logits: Float[Tensor, "pair p"], mask: Bool[Tensor, "ka kb kc"], p: int, keep: bool) -> Float[Tensor, "pair p"]:
    """The centred logits restricted to the masked Fourier modes (keep=True), or with those modes removed (keep=False)."""
    cube = logits.reshape(p, p, p)
    cube = cube - cube.mean(dim=-1, keepdim=True)
    on_modes = t.fft.ifftn(t.fft.fftn(cube, dim=(0, 1, 2)) * mask.to(cube.device), dim=(0, 1, 2)).real
    return (on_modes if keep else cube - on_modes).reshape(p * p, p)


def restricted_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, " row"], labels: Int[Tensor, " row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
    """Cross-entropy of the logits when only the masked modes are kept, on the pairs `rows`."""
    return F.cross_entropy(project_logits(logits, mask, p, keep=True)[rows], labels)


def excluded_loss(logits: Float[Tensor, "pair p"], rows: Int[Tensor, " row"], labels: Int[Tensor, " row"], mask: Bool[Tensor, "ka kb kc"], p: int) -> Tensor:
    """Cross-entropy of the logits when the masked modes are removed, on the pairs `rows`."""
    return F.cross_entropy(project_logits(logits, mask, p, keep=False)[rows], labels)


if MAIN:
    tests.test_project_logits(project_logits, addition_fourier_mask)
    tests.test_restricted_and_excluded_loss(restricted_loss, excluded_loss, addition_fourier_mask, exact_addition_logits, make_modular_addition_dataset)

# %%

@t.no_grad()
def progress_measures(run: Run, key_freqs: Int[Tensor, " k"]) -> None:
    """Add to `run.history`: the restricted and the excluded loss on the training pairs, and the key frequencies' share of the embedding's non-constant power, at every checkpoint."""
    config = run.config
    p = config.p
    pairs, _ = make_modular_addition_dataset(p)
    tokens = tokens_from_pairs(pairs, p).to(device)
    _, y_train, _, _ = training_data(config, device)
    rows = train_test_split(p, config.train_fraction, config.split_seed)[0].to(device)
    mask = addition_fourier_mask(p, key_freqs.tolist()).to(device)
    model = GrokNet(p, config.d_model, config.n_heads, config.d_mlp).to(device)
    restricted, excluded, share = [], [], []
    for i in range(len(run.steps)):
        model.load_state_dict({name: tensor[i] for name, tensor in run.checkpoints.items()}, strict=False)
        logits = model(tokens)
        restricted.append(restricted_loss(logits, rows, y_train, mask, p))
        excluded.append(excluded_loss(logits, rows, y_train, mask, p))
        norms = embedding_fourier_norms(run.checkpoints["W_E"][i])[1:]
        share.append(norms[key_freqs - 1].square().sum() / norms.square().sum())
    run.history["restricted_loss"], run.history["excluded_loss"], run.history["key_share"] = (t.stack(x).cpu() for x in (restricted, excluded, share))

# %%

if MAIN:
    for run, freqs in zip(main_runs, key_freqs):
        progress_measures(run, freqs)
    for (name, run) in control_runs.items():
        progress_measures(run, key_frequencies(run.checkpoints["W_E"][-1], PLAN["n_key_frequencies"]))  # each control's own top five, for its own concentration
    
    
    print(f"{'first checkpoint':<41}seed 0   seed 1   seed 2")
    for label, spec in (
        ("restricted loss <= 1", {"key": "restricted_loss", "below": 1.0}),
        ("excluded loss >= 1 from fit onward", {"key": "excluded_loss", "above": 1.0}),
        ("held-out accuracy >= 0.5", {"key": "test_acc", "above": 0.5}),
        ("held-out accuracy >= 0.95", {"key": "test_acc", "above": 0.95}),
    ):
        crossings = []
        for run, fit in zip(main_runs, fit_steps):
            start = fit if spec["key"] == "excluded_loss" else 0
            crossings.append(first_step(run, **spec, after=start) if start is not None else None)
        print(f"{label:<41}" + "   ".join(f"{step!s:<6}" for step in crossings).rstrip())
    utils.plot_signature(run0.steps, [run.history for run in main_runs], {name: run.history for name, run in control_runs.items()}, grok_steps)

# %%

def lookup_control(
    logits: Float[Tensor, "pair p"],
    train_rows: Int[Tensor, " train"],
    test_rows: Int[Tensor, " test"],
    test_labels: Int[Tensor, " test"],
    mask: Bool[Tensor, "ka kb kc"],
    p: int,
) -> Float[Tensor, "3 2"]:
    """Held-out accuracy and loss for the raw lookup, projected lookup and projected shifted lookup."""
    lookup = t.zeros_like(logits)
    lookup[train_rows] = logits[train_rows]
    projected = project_logits(lookup, mask, p, keep=True)
    shifted = project_logits(lookup.roll(1, dims=-1), mask, p, keep=True)
    results = []
    for table in (lookup, projected, shifted):
        held_out = table[test_rows]
        accuracy = (held_out.argmax(-1) == test_labels).float().mean()
        results.append(t.stack([accuracy, F.cross_entropy(held_out, test_labels)]))
    return t.stack(results)


if MAIN:
    tests.test_lookup_control(lookup_control)

# %%

if MAIN:
    train_rows, test_rows = train_test_split(P, run0.config.train_fraction, run0.config.split_seed)
    pairs, labels = make_modular_addition_dataset(P)
    mask0 = addition_fourier_mask(P, key_freqs[0].tolist())
    print(f"first unseen pair {pairs[test_rows[0]].tolist()}, target {int(labels[test_rows[0]])}, raw lookup predicts 0 on a tie")
    results = lookup_control(exact_logits, train_rows, test_rows, labels[test_rows], mask0, P)
    for name, (acc, loss) in zip(("raw lookup", "projected lookup", "projected shifted lookup"), results):
        print(f"{name:<26} accuracy {acc:.3f}   loss {loss:.3f}")

# %%

if MAIN:
    train_fraction = 0.2
    try_run = run_and_measure(TrainConfig(train_fraction=train_fraction), "try_it", keep=False)
    print(
        f"train fraction {train_fraction}: train accuracy >= 0.99 at step {first_step(try_run, 'train_acc', above=0.99)}, "
        f"held-out accuracy >= 0.95 at step {first_step(try_run, 'test_acc', above=0.95)}, "
        f"final held-out accuracy {float(try_run.history['test_acc'][-1]):.3f}"
    )

# %%

if MAIN:
    class ConservingCrossEntropy(t.autograd.Function):
        """Cross-entropy with the gradient p - y, where the target class's entry is computed as minus the sum of the other classes' entries."""
    
        @staticmethod
        def forward(ctx, logits: Tensor, targets: Tensor) -> Tensor:
            log_probs = logits.log_softmax(-1)
            ctx.save_for_backward(log_probs, targets)
            return -log_probs.gather(-1, targets[:, None]).mean()
    
        @staticmethod
        def backward(ctx, grad_output: Tensor):
            log_probs, targets = ctx.saved_tensors
            others = log_probs.exp().scatter(-1, targets[:, None], 0.0)  # p_i for the wrong classes, 0 at the right one
            grad = others.scatter(-1, targets[:, None], -others.sum(-1, keepdim=True))
            return grad_output * grad / len(targets), None
    
    
    margin = t.tensor([[20.0, 0.0, 0.0]])  # a very confident, correct prediction
    target = t.tensor([0])
    plain = margin.clone().requires_grad_()
    F.cross_entropy(plain, target).backward()
    conserving = margin.clone().requires_grad_()
    ConservingCrossEntropy.apply(conserving, target).backward()
    reference = margin.double().clone().requires_grad_()
    F.cross_entropy(reference, target).backward()
    print(f"float64 reference gradient: {reference.grad.numpy()[0]}")
    print(f"usual float32 gradient:     {plain.grad.numpy()[0]}   (sums to {float(plain.grad.sum()):.2e}, winning class exactly {float(plain.grad[0, 0])})")
    print(f"conserving gradient:        {conserving.grad.numpy()[0]}   (sums to {float(conserving.grad.sum()):.2e})")

# %%

if MAIN:
    conserving_run = run_and_measure(TrainConfig(), "try_it_conserving", keep=False, loss_fn=ConservingCrossEntropy.apply)
    print(
        "usual cross-entropy, seed 0:      held-out accuracy >= 0.95 at step "
        f"{first_step(run0, 'test_acc', above=0.95)}, "
        "largest held-out loss from step 6000: "
        f"{float(run0.history['test_loss'][run0.steps >= 6000].max()):.4f}"
    )
    print(
        "conserving cross-entropy, seed 0: held-out accuracy >= 0.95 at step "
        f"{first_step(conserving_run, 'test_acc', above=0.95)}, "
        "largest held-out loss from step 6000: "
        f"{float(conserving_run.history['test_loss'][conserving_run.steps >= 6000].max()):.4f}"
    )

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # e.g. "A < B = C"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "none", "some" or "most"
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
    from quiz import Interval, Quiz, Ranking, Word
    
    quiz = Quiz(
        {
            "Q1": Interval("b", points=4),
            "Q2": Ranking("C < B < A"),
            "Q3": Interval("e", points=4),
            "Q4": Interval("c", points=4),
            "Q5": Word("most", points=2, choices=("none", "some", "most")),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    my_weight_decay = 0.6
    my_run = run_and_measure(TrainConfig(weight_decay=my_weight_decay), "my_weight_decay", keep=False)
    print(f"weight decay {my_weight_decay}: held-out accuracy >= 0.95 at step {first_step(my_run, 'test_acc', above=0.95)}; final held-out accuracy {float(my_run.history['test_acc'][-1]):.3f}")
    plt.plot(run0.steps, run0.history["test_acc"], label="weight decay 1.0 (your run)")
    plt.plot(my_run.steps, my_run.history["test_acc"], label=f"weight decay {my_weight_decay}")
    plt.title("How does weight decay change the crossing? Seed 0")
    plt.xlabel("step")
    plt.ylabel("held-out accuracy")
    plt.legend()
    plt.show()

# %%

def mean_crossing(steps: list[int | None]) -> float | None:
    """A two-seed mean is only observed if both seeds crossed."""
    first, second = steps
    if first is None or second is None:
        return None
    return (first + second) / 2


def letter(value: float | None, edges: list[float]) -> str:
    """Three finite edges reserve e for misses. Four put late crossings and misses in e."""
    return "e" if value is None else "abcde"[sum(value >= edge for edge in edges)]


def how_many(n: int) -> str:
    return "none" if n == 0 else "some" if n <= 2 else "most"


def quiz_run(name: str, **changes) -> list[int | None]:
    """Seeds 0 and 1 of the main recipe with `changes`: the step of the first held-out accuracy >= 0.95, for each."""
    steps = []
    for seed in (0, 1):
        run = run_and_measure(TrainConfig(seed=seed, **changes), f"quiz_{name}", keep=False)
        steps.append(first_step(run, "test_acc", above=0.95))
        print(f"{name}, seed {seed}: held-out accuracy >= 0.95 at step {steps[-1]}, final held-out accuracy {float(run.history['test_acc'][-1]):.3f}")
        del run
    return steps

# %%

if MAIN:
    quiz_steps = {"0.3 (your run)": [first_step(main_runs[0], "test_acc", above=0.95), first_step(main_runs[1], "test_acc", above=0.95)]}
    for fraction in (0.4, 0.5):
        quiz_steps[f"fraction {fraction}"] = quiz_run(f"fraction{fraction}", train_fraction=fraction)
    quiz_steps["weight decay 0.3"] = quiz_run("wd0.3", weight_decay=0.3)
    quiz_steps["p = 59,\nfraction 0.5"] = quiz_run("p59", p=59, train_fraction=0.5)
    means = {name: mean_crossing(steps) for name, steps in quiz_steps.items()}
    print("your run, seeds 0 and 1:", quiz_steps["0.3 (your run)"])
    
    shared, swapped = [], []
    for step in (200, 500, 1000):
        for seed in (0, 1):
            early = key_frequencies(main_runs[seed].checkpoints["W_E"][step // PLAN["checkpoint_every"]], 5)
            common = len(set(early.tolist()) & set(key_freqs[seed].tolist()))
            if step == 500:
                shared.append(common)
                swapped.append(len(set(early.tolist()) & set(key_freqs[1 - seed].tolist())))
            print(f"Q5: seed {seed}, step {step}: top five {sorted(early.tolist())}, final five {sorted(key_freqs[seed].tolist())}, "
                  f"{common} in common, held-out accuracy {float(main_runs[seed].history['test_acc'][step // PLAN['checkpoint_every']]):.3f}")
    print(f"Q5: at step 500, overlap with own final five {shared}, with other seed's {swapped}")
    utils.plot_quiz_runs(quiz_steps, cap=PLAN["steps"], shared=shared, swapped=swapped)
    
    # Check the observations behind the rankings and the distinction between a late crossing and a miss.
    assert letter(means["fraction 0.5"], [300, 1000, 3000, 6000]) == quiz.questions["Q1"].key, "Q1 key has drifted"
    q2_means = {"A": means["0.3 (your run)"], "B": means["fraction 0.4"], "C": means["fraction 0.5"]}
    assert None not in q2_means.values(), "Q2 reveal shows two crossings for each setting. A seed now missed."
    q2_order = Ranking.from_values(q2_means, eps=300)
    assert q2_order.grade(quiz.questions["Q2"].key_text)[0] == q2_order.out_of, "Q2 key has drifted"
    assert letter(means["weight decay 0.3"], [2000, 5000, 9000]) == quiz.questions["Q3"].key, "Q3 key has drifted"
    assert quiz_steps["weight decay 0.3"] == [None, None], "Q3 reveal shows two misses. Check the individual crossings."
    assert letter(means["p = 59,\nfraction 0.5"], [300, 600, 1500, 3000]) == quiz.questions["Q4"].key, "Q4 key has drifted"
    assert how_many(min(shared)) == quiz.questions["Q5"].key, "Q5 key has drifted"
    print("The written key matches these runs.")

# %%
