"""Original CPU companion for hyperparameter scaling."""

from textwrap import dedent

import nbformat as nbf

_SETUP = r'''
import sys
from dataclasses import dataclass
from itertools import product
from math import log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F

VOCAB = 16
LENGTH = 12
STEPS_EXAMPLES = 1536
SEEDS = (11, 23)
RATES = (0.0, 0.001, 0.004, 0.012, 0.024, 0.048, 0.096, 0.192)
TRAIN_BATCH = 16
LIMIT = 4 * log(VOCAB)

t.set_num_threads(1)
root = next(
    folder for folder in (Path.cwd(), *Path.cwd().parents)
    if (folder / "infrastructure/extension/learner/quiz.py").is_file()
)
sys.path.insert(0, str(root / "infrastructure/extension/learner"))
from quiz import Interval, Quiz

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
'''

_MODEL = r'''
def make_splits(seed=355):
    motifs = t.tensor(list(product(range(VOCAB), repeat=3)))
    order = t.randperm(len(motifs), generator=t.Generator().manual_seed(seed))
    seqs = motifs[order[:2048]].repeat(1, LENGTH // 3)
    return seqs[:1536], seqs[1536:1792], seqs[1792:2048]


class CopyTransformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.token = nn.Embedding(VOCAB, width)
        self.position = nn.Embedding(LENGTH - 1, width)
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, tokens):
        batch, positions = tokens.shape
        x = self.token(tokens) + self.position.weight[:positions]
        q, k, v = self.qkv(self.attn_norm(x)).reshape(batch, positions, 3, 2, -1).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, positions, -1))
        return self.readout(x + self.mlp(self.mlp_norm(x)))


def make_model(width, seed):
    with t.random.fork_rng(devices=[]):
        t.random.default_generator.manual_seed(seed)
        return CopyTransformer(width)
'''

_QUAD = r'''
def quadratic_losses(curvature, start, lr, steps):
    curvature, start = np.asarray(curvature), np.asarray(start)
    positions = start * np.power(1 - lr * curvature, np.arange(steps + 1)[:, None])
    return 0.5 * (curvature * positions**2).sum(axis=-1)
'''

_COUNT = r'''
def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    embeddings = model.token.weight.numel() + model.position.weight.numel()
    return total, total - embeddings
'''

_TRAIN_HELPERS = r'''
def next_token_loss(model, sequences):
    logits = model(sequences[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), sequences[:, 1:].reshape(-1))


@t.no_grad()
def evaluate(model, split):
    losses = [float(next_token_loss(model, chunk)) * len(chunk) for chunk in split.split(128)]
    return sum(losses) / len(split)


@dataclass(frozen=True)
class Result:
    loss: float
    initial: float
    examples: int
    updates: int
    failed: bool


def example_order(size, examples, seed):
    rng = t.Generator().manual_seed(seed + 1000)
    epochs = (examples + size - 1) // size
    return t.cat([t.randperm(size, generator=rng) for _ in range(epochs)])[:examples]
'''

_TRAIN = r'''
def train_run(train, evaluation, *, width, lr, batch=TRAIN_BATCH, examples=STEPS_EXAMPLES,
              wd=0.0, seed=11):
    if examples < 1 or batch < 1 or examples % batch:
        raise ValueError("Use a positive example budget divisible by the batch size.")
    model = make_model(width, seed)
    optimizer = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, foreach=False)
    initial = evaluate(model, evaluation)
    order = example_order(len(train), examples, seed)
    for step, indices in enumerate(order.split(batch)):
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, train[indices])
        batch_loss = float(loss.detach())
        if not np.isfinite(batch_loss) or batch_loss > LIMIT:
            return Result(np.inf, initial, (step + 1) * batch, step, True)
        loss.backward()
        optimizer.step()
    final = evaluate(model, evaluation)
    if not np.isfinite(final) or final > LIMIT:
        return Result(np.inf, initial, examples, examples // batch, True)
    return Result(final, initial, examples, examples // batch, False)
'''

_FIT_CLASS = r'''
@dataclass(frozen=True)
class Fit:
    lr: float
    curvature: float
    interpolated: bool
'''

_FIT = r'''
def fit_log_quadratic(rates, losses):
    rates, losses = np.asarray(rates), np.asarray(losses)
    positive = rates > 0
    rates, losses = rates[positive], losses[positive]
    if not np.isfinite(losses).any():
        raise ValueError("At least one positive rate needs a finite loss.")
    best = int(np.argmin(np.where(np.isfinite(losses), losses, np.inf)))
    grid_fit = Fit(float(rates[best]), np.nan, False)
    if best == 0 or best == len(rates) - 1:
        return grid_fit
    bracket = slice(best - 1, best + 2)
    if not np.isfinite(losses[bracket]).all():
        return grid_fit
    x = np.log(rates[bracket] / rates[best])
    a, b, _ = np.polyfit(x, losses[bracket], deg=2)
    if a <= 0:
        return grid_fit
    vertex = -b / (2 * a)
    if not x[0] <= vertex <= x[-1]:
        return grid_fit
    return Fit(float(rates[best] * np.exp(vertex)), float(2 * a), True)
'''

_BIVARIATE = r'''
def fit_bivariate(rates, decays, losses):
    """Fit loss in log(LR), log(WD). Return origin, gradient and Hessian there."""
    logs = np.log(np.column_stack((rates, decays)))
    origin = logs.mean(axis=0)
    x, y = (logs - origin).T
    design = np.column_stack((np.ones(len(x)), x, y, x*x / 2, x*y, y*y / 2))
    coef, _, rank, _ = np.linalg.lstsq(design, losses, rcond=None)
    if rank != 6:
        raise ValueError("Fit needs a full-rank two-dimensional grid.")
    return origin, coef[1:3], np.array([[coef[3], coef[4]], [coef[4], coef[5]]])
'''

_SCALE = r'''
def scale_lr(lr, old_size, new_size, exponent):
    return lr * (new_size / old_size) ** exponent


def decay_only(lr, wd, updates):
    return (1 - lr * wd) ** updates
'''

_RUNS = r'''
def paired_run(train, evaluation, seeds=SEEDS, **kwargs):
    return [train_run(train, evaluation, seed=seed, **kwargs) for seed in seeds]


def losses(results):
    return np.array([result.loss for result in results])


def mean_loss(results):
    # A failed run keeps the mean at infinity so a partially unstable rate cannot win.
    return float(losses(results).mean())


def sweep(train, evaluation, lrs=RATES, seeds=SEEDS, **kwargs):
    return {lr: paired_run(train, evaluation, seeds, lr=lr, **kwargs) for lr in lrs}


def discrete_best(sweep_results):
    positive = {lr: mean_loss(results) for lr, results in sweep_results.items() if lr > 0}
    best = min(positive, key=positive.__getitem__)
    if not np.isfinite(positive[best]):
        raise ValueError("No completed positive-rate run.")
    return best
'''


def build_cells(kind: str) -> list:
    """Build the self-contained exercise or solution notebook."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError("Use exercises or solutions.")
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata))

    def exercise(title, task, hint, stub, answer, test, minutes, level=2):
        dots = "🔴" * level + "⚪" * (5 - level)
        md(
            f"### Exercise - {title}\n\n"
            f"> ```yaml\n> Difficulty: {dots}\n> Importance: 🔵🔵🔵🔵⚪\n>\n"
            f"> You should spend up to {minutes} minutes on this exercise.\n> ```\n\n"
            f"{dedent(task).strip()}\n\n"
            f"<details>\n<summary>Hint</summary>\n\n{dedent(hint).strip()}\n\n</details>"
        )
        code(answer if kind == "solutions" else stub, "exercise-definition")
        code(test, "exercise-test")
        if kind == "exercises":
            md(
                f"<details>\n<summary>Solution</summary>\n\n```python\n{dedent(answer).strip()}\n```\n\n</details>"
            )

    md(r"""
    # Hyperparameter Scaling

    A tiny language repeats three symbols. After `3 9 2 3 9`, it always writes `2`. Train a
    one-block Transformer to predict this language. When you widen it, would you keep the
    same learning rate, shrink it by a rule of thumb or pay for another sweep?

    In this section you will:

    - use a quadratic with known curvature to predict exactly when a large step breaks descent;
    - build a token-budgeted training loop for a causal Transformer and measure a zero-rate control;
    - fit a local learning-rate optimum and test whether a smaller model's setting transfers to a wider one;
    - examine how the budget, batch size and the learning-rate–weight-decay product change the comparison.

    **Prerequisites.** [ARENA 0.3 Optimization & Hyperparameters](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb)
    and a next-token training loop like the one in Unit 1. We supply the model here.
    [ARENA 1.1 Transformers from scratch](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter1_transformer_interp/exercises/part1_transformer_from_scratch/1.1_Transformer_from_Scratch_exercises.ipynb)
    goes deeper into its architecture. The [interactive quadratic practice](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/ALCHEMY.md#the-optimizer-lab)
    is optional.

    **Read first.** [CS 312 Unit 2 handout](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf)
    and its [pinned assignment code](https://github.com/deep-learning-alchemy/assignments/tree/069e18c52c93a0c6626b00f1c79de070ba30275f).

    ## Setup

    Use local Python, NumPy, Matplotlib and PyTorch. The runs use one CPU thread and generate all data here.
    There are no downloads. Allow about a minute for computation and about 60 minutes to work the exercises.
    """)
    code(_SETUP)
    md(r"""
    ## 1 · Find a cliff you can predict

    A gradient on a steep slope tells you which way is downhill at your current position.
    A large step can carry you past the bottom and far enough up the far wall that the loss rises.
    Imagine starting at $x=1$ with curvature 9 and taking a step of size 0.25. The update gives
    $x=1-0.25(9)=-1.25$. Its distance from the bottom grows.

    Each eigen-coordinate of a diagonal quadratic moves independently. At update $k$, coordinate
    $i$ is $x_{0,i}(1-\eta\lambda_i)^k$ and loss is $\tfrac{1}{2}\sum_i \lambda_i x_{k,i}^2$.
    In a direction you actually excite, shrinking requires $|1-\eta\lambda_i|<1$.
    Starting exactly on the shallow axis can hide that the same step size is unstable when the
    stiff coordinate moves. In the [quadratic companion](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/ALCHEMY.md#the-optimizer-lab),
    you can change the initial angle and add noise to excite that axis.

    ### Learning objectives

    - Derive the per-coordinate step multiplier and its stability range.
    - Build and read a divergence control that hides the unstable direction.
    """)
    exercise(
        "compute the loss trajectory",
        "Implement `quadratic_losses`. Include the initial loss at index zero and sum losses over coordinates.",
        "Build one axis for update count and one for the coordinate. Squaring moves the sign into oscillation of position, not loss.",
        """
        def quadratic_losses(curvature, start, lr, steps):
            raise NotImplementedError("Apply each coordinate's geometric multiplier.")
        """,
        _QUAD,
        """
        np.testing.assert_allclose(quadratic_losses([1, 9], [0, 1], 0.25, 2),
                                   [4.5, 7.03125, 10.986328125])
        np.testing.assert_allclose(quadratic_losses([1, 9], [1, 0], 0.25, 2),
                                   [0.5, 0.28125, 0.158203125])
        np.testing.assert_allclose(quadratic_losses([1, 9], [2, -1], 0.0, 3), [6.5] * 4)
        print("Three trajectories matched the hand calculation.")
        """,
        minutes=7,
    )
    md("""
    **Make a prediction first.** Keep the learning rate at 0.25. Start at `[1, 0.001]`.
    After 20 updates, will the loss be below its starting value? Will it still be falling?
    Estimate which update will give the lowest loss in this window.
    """)
    code(r"""
    n = np.arange(21)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for eta, point, label, style in [
        (0.18, [1, 1], "0.18, both coordinates", "-"),
        (0.25, [1, 1], "0.25, both coordinates", "-."),
        (0.25, [1, 0], "0.25, shallow-only start", ":"),
        (0.25, [1, 0.001], "0.25, tiny stiff component", "--"),
    ]:
        ax.semilogy(n, quadratic_losses([1, 9], point, eta, len(n)-1), style, label=label)
    perturbed = quadratic_losses([1, 9], [1, 0.001], 0.25, 20)
    best_step = int(np.argmin(perturbed))
    print(f"Lowest loss at step {best_step}: {perturbed[best_step]:.6f}")
    print(f"Start {perturbed[0]:.6f} | step 20 {perturbed[-1]:.6f}")
    ax.set(title="One learning rate can hide an unstable direction", xlabel="Gradient steps", ylabel="Quadratic loss")
    ax.scatter(best_step, perturbed[best_step], color="black", s=18, zorder=4)
    ax.set_xticks(np.arange(0, 21, 2))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, frameon=False, fontsize=9)
    plt.show()
    """)
    md("""
    Could you certify stability by comparing the first and last losses?

    <details><summary>Answer</summary>

    At step 12 the loss bottoms out at 0.001455. By step 20 it has risen to 0.033859,
    still well below its start near 0.5. The shallow coordinate shrinks by a factor
    of 0.75 each step while the tiny stiff coordinate grows in magnitude by a factor
    of 1.25. Comparing endpoints misses the turn.

    The exact stiff-axis boundary is 2/9 ≈ 0.222. At 0.25, removing the stiff coordinate
    from the start changes the apparent verdict even though the objective and learning rate stay
    fixed. On the Transformer, there is no fixed diagonal Hessian or fixed scalar preconditioner.
    We will measure the loss cliff across runs and keep the quadratic as intuition for why one can exist.

    </details>

    **Summary.** Stability depends on step size, local curvature and which directions receive updates.
    """)
    md(r"""
    ## 2 · Train a Transformer with a fixed token budget

    We generate every three-token motif from a 16-symbol vocabulary. Each motif repeats four times
    to make a length-12 sequence. The first target appears after only one known symbol, so the two
    earliest targets are unpredictable in the generator. Once all three symbols are visible, the
    continuation is a copy problem. Perfect copying with uniformly predicted early tokens would cost
    $(2/11)\ln(16)\approx 0.504$ nats per token. This is a population reference. Finite held-out splits
    can depart from the uniform early-token assumption.

    Split by **motif**, before building the runs. Seed 355 assigns 1,536 motifs for training,
    256 for choosing hyperparameters and 256 for evaluating the choices. Other motifs stay unused.
    Each comparison pairs initialization and shuffled training order for model seeds 11 and 23.
    In a width sweep the shape changes, so a shared seed gives paired random streams, with distinct parameters
    across architectures. Each update uses mean next-token cross entropy. We count 11 prediction targets
    per sequence. AdamW sees all parameters, with no scheduler or clipping. Stop and retain a failed
    run when the training minibatch or final evaluation loss is nonfinite or exceeds four times
    $\ln(16)$. This threshold defines a reported failure for this experiment.

    ### Learning objectives

    - Count trainable weights separately from the token and position tables.
    - Train on the same prefix of examples with a chosen learning rate and batch size.
    - Measure an unchanged-model control and make the evaluation split explicit.
    """)
    code(_MODEL)
    exercise(
        "count total and non-embedding parameters",
        """
        Return `(total, non_embedding)`. Count every parameter once. Exclude only the token
        and absolute-position embedding weights from the second number. The untied readout stays in both counts.
        """,
        """
        For width $w$, attention and MLP contain $8w^2$ matrix weights together.
        Count the biases, LayerNorm gains and offsets, and vocabulary readout separately.
        """,
        """
        def count_parameters(model):
            raise NotImplementedError("Count two totals with explicit embedding exclusions.")
        """,
        _COUNT,
        """
        for width, expected in [(8, (976, 760)), (16, (2960, 2528))]:
            assert count_parameters(make_model(width, seed=5)) == expected
        print("The untied readout was counted and only the two embedding tables were excluded.")
        """,
        minutes=6,
        level=1,
    )
    code(_TRAIN_HELPERS)
    md("""
    The model gets the prefix through token 10 and predicts the next token at every position.
    To make batch comparisons fair on examples, take one fixed shuffled prefix and cut it into
    batches of different sizes. At 1,536 examples, batch 16 gives 96 AdamW updates and batch 128
    gives 12. Compute and optimizer progress can differ despite equal example budget.
    """)
    exercise(
        "train and record one honest run",
        """
        In `train_run`, require positive `examples` and `batch` with `examples` divisible
        by `batch`. Otherwise raise `ValueError`. Use
        `make_model(width, seed)`, AdamW with `weight_decay=wd`, and the order from
        `example_order(len(train), examples, seed)`. Return a `Result` with final and initial
        held-out losses, examples seen, updates made and failure status. Apply the failure
        rule at each batch and at final evaluation. On a failed batch count its examples
        as seen and exclude its update. Report positive infinity as failed loss.
        """,
        "Zero gradients before computing each batch loss. Call `evaluate` outside the update loop, and use only the training subset to construct gradients.",
        """
        def train_run(train, evaluation, *, width, lr, batch=TRAIN_BATCH, examples=STEPS_EXAMPLES,
                      wd=0.0, seed=11):
            raise NotImplementedError("Train a fresh CPU model and track its budget and failure status.")
        """,
        _TRAIN,
        """
        train_data, dev_data, test_data = make_splits()
        motif_ids = [set(map(tuple, split[:, :3].tolist())) for split in (train_data, dev_data, test_data)]
        assert all(motif_ids[i].isdisjoint(motif_ids[j]) for i in range(3) for j in range(i))
        frozen = train_run(train_data[:24], dev_data[:13], width=8, lr=0, batch=8, examples=24)
        assert not frozen.failed and frozen.examples == 24 and frozen.updates == 3
        assert frozen.initial == frozen.loss

        # Nonzero decay distinguishes AdamW from Adam with an L2 penalty.
        trial = train_run(train_data[:24], dev_data[:13], width=8, lr=0.008, batch=8,
                          examples=24, wd=0.5, seed=9)
        expected = make_model(8, 9)
        optimizer = t.optim.AdamW(expected.parameters(), lr=0.008, weight_decay=0.5, foreach=False)
        for indices in t.randperm(24, generator=t.Generator().manual_seed(1009)).reshape(3, 8):
            rows = train_data[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = expected(rows[:, :-1])
            F.cross_entropy(logits.transpose(1, 2), rows[:, 1:]).backward()
            optimizer.step()
        with t.no_grad():
            target_loss = F.cross_entropy(expected(dev_data[:13, :-1]).transpose(1, 2),
                                          dev_data[:13, 1:]).item()
        assert np.isclose(trial.loss, target_loss, atol=1e-6, rtol=0), trial
        # A deliberately excessive first step makes the next loss cross LIMIT.
        # Score the same update at the deadline, then as part of a longer run.
        for requested, seen in [(8, 8), (24, 16)]:
            broken = train_run(train_data[:24], dev_data[:13], width=8, lr=100.,
                               batch=8, examples=requested, seed=9)
            assert broken.failed and np.isposinf(broken.loss), "Keep a failed run in the sweep."
            assert (broken.examples, broken.updates) == (seen, 1), broken
        for batch, examples in [(8, 9), (8, 0), (8, -8), (0, 8), (-8, 8)]:
            try:
                train_run(train_data[:24], dev_data[:13], width=8, lr=0, batch=batch, examples=examples)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Reject batch={batch}, examples={examples} before training.")
        print(f"Matched a separate AdamW replay, with {trial.updates} updates.")
        """,
        minutes=15,
        level=3,
    )
    code(_RUNS)
    md("""
    **Summary.** Equal examples fix exposure, while widths and batches change the compute and steps
    used to fit them. Preserve every arm's completed or failed status before inspecting which arm wins.
    """)

    md(r"""
    ## 3 · Measure a learning-rate transfer

    Unit 1 compared copying a learning rate with running a fresh sweep. Here you'll test
    a third option. Can you beat copying by predicting a rate from the narrow model's
    winning rate and the two widths alone?

    A useful first sweep spaces learning rates multiplicatively. A crude local fit in $\log\eta$
    treats the best point and its two finite neighbors as a bowl. Its vertex proposes a new rate.
    If the best point is an edge, touches a failed neighbor or gives an implausible fit, report
    the best grid point. A small fitted curvature means the bottom looks broad on the log scale.

    Keep the **measured grid winner** as the anchor for transfer so no additional evaluation of the
    fitted vertex leaks into the rule. Compare copying the width-16 rate, multiplying by
    $\sqrt{16/64}$, and tuning the target width on its own validation set. The square-root rule
    is a specific guess for this exercise. We never choose a transfer rule by its test result.

    ### Learning objectives

    - Fit and validate the shape of the local loss bowl.
    - Separate validation retuning from testing a source-only transfer rule.
    - Compare the same width at two example budgets.
    """)
    code(_FIT_CLASS)
    exercise(
        "fit a local quadratic in log learning rate",
        """
        Use the three consecutive positive-rate slots around the smallest finite loss. Return the
        rate proposal, second derivative with respect to log learning rate and whether a fit was
        used. If a valid convex vertex cannot be interpolated, return the winning discrete rate,
        a missing curvature and `False`. Use the given ascending rate grid.
        """,
        """
        Center the logarithms at the best grid point before fitting. Reject vertices outside the
        neighboring interval. Keep the failed slot in the ordering, even if it is ignored as a candidate.
        """,
        """
        def fit_log_quadratic(rates, losses):
            raise NotImplementedError("Fit the vertex on the observed log-rate bracket.")
        """,
        _FIT,
        """
        fit_rates = np.array([0, 0.001, 0.004, 0.016, 0.064])
        target_optimum = 0.011
        fit_values = np.r_[3.0, 0.2 + 0.7 * np.log(fit_rates[1:] / target_optimum)**2]
        fitted = fit_log_quadratic(fit_rates, fit_values)
        assert fitted.interpolated
        assert np.isclose(fitted.lr, target_optimum)
        assert np.isclose(fitted.curvature, 1.4)
        blocked = fit_values.copy()
        blocked[2] = np.inf
        assert fit_log_quadratic(fit_rates, blocked).lr == 0.016
        assert not fit_log_quadratic(fit_rates, blocked).interpolated
        assert not fit_log_quadratic([0, 1, 2, 3], [3, 3, 2, 1]).interpolated
        print("Recovered an off-grid vertex and kept a failed bracket out of the fit.")
        """,
        minutes=10,
        level=3,
    )
    md("""
    **Make a prediction first:** Will the validation-optimal grid rate at width 64 be larger or smaller
    than at width 16? At a fixed width, will doubling the budget select the same measured rate?
    """)
    code(r"""
    width_sweeps = {width: sweep(train_data, dev_data, width=width) for width in (16, 32, 64)}
    longer = sweep(train_data, dev_data, width=32, examples=2 * STEPS_EXAMPLES)
    anchors = {width: discrete_best(result) for width, result in width_sweeps.items()}
    for width, results in (*width_sweeps.items(), ("32 / double budget", longer)):
        values = [mean_loss(runs) for runs in results.values()]
        fit = fit_log_quadratic(RATES, values)
        print(f"{width!s:20s} grid eta={discrete_best(results):.4f}, "
              f"local eta={fit.lr:.4f}, interpolated={fit.interpolated}")
        print("  " + ", ".join(f"{lr:g}: {value:.3f}" for lr, value in zip(RATES, values, strict=True)))
    """)
    md("""
    ### Does the source rate transfer?

    The center of each band is a two-seed mean. Its endpoints are the two observed losses, not a
    confidence interval. A failed mean appears as a triangle above the finite curves.
    A hollow star marks a local fitted proposal at the winning grid loss
    for height reference. The transfer panel uses the disjoint test motifs, with one dot per seed.
    """)
    exercise(
        "Compare two transfer rules with target tuning",
        r"""
        Given validation-selected rates by width, evaluate three choices on the **target**
        width. Use the source rate unchanged, the source rate times $\sqrt{s/t}$ for
        source and target widths $s,t$, and the target's own validation winner. Return
        `(rates, runs)`, two dictionaries keyed by `"Copy"`, `"Square-root"` and
        `"Retune"` in that order. Call `measure(width, lr)` once per arm. Keep its full
        list of seed results, including failures.
        """,
        "Which of the three choices needs a validation sweep on the new width?",
        """
        def transfer(anchors, source, target, measure):
            raise NotImplementedError("Evaluate all three rates at the target width.")
        """,
        """
        def transfer(anchors, source, target, measure):
            rate = anchors[source]
            rates = {"Copy": rate, "Square-root": rate * np.sqrt(source / target),
                     "Retune": anchors[target]}
            return rates, {name: measure(target, lr) for name, lr in rates.items()}
        """,
        """
        def test_transfer(fn):
            calls = []

            def measure(width, lr):
                calls.append((width, lr))
                return [width * lr, np.inf]

            rates, arms = fn({8: 0.09, 72: 0.02}, 8, 72, measure)
            assert list(rates) == list(arms) == ["Copy", "Square-root", "Retune"]
            np.testing.assert_allclose(list(rates.values()), [0.09, 0.03, 0.02])
            np.testing.assert_allclose(sorted(calls), [(72, 0.02), (72, 0.03), (72, 0.09)])
            np.testing.assert_allclose(list(arms.values()), [[6.48, np.inf], [2.16, np.inf], [1.44, np.inf]])
            print("All three target comparisons retained both seeds.")

        test_transfer(transfer)
        """,
        minutes=8,
    )
    md("""
    **Make a prediction first:** Will the square-root rule recover most of the gap
    between copying the rate and retuning on the wider model?
    """)
    code(r"""
    rate_transfer, transfer_test = transfer(
        anchors, 16, 64, lambda width, lr: paired_run(train_data, test_data, width=width, lr=lr)
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    finite = [r.loss for results in width_sweeps.values() for trials in results.values()
              for r in trials if not r.failed]
    fail_y = max(finite) * 1.09
    for width, results in width_sweeps.items():
        matrix = np.stack([losses(result) for result in results.values()])
        avg = matrix.mean(axis=1)
        valid = np.isfinite(avg) & (np.array(RATES) > 0)
        x = np.array(RATES)
        curve, = left.plot(x[valid], avg[valid], "o-", label=f"width {width}")
        color = curve.get_color()
        left.fill_between(x[valid], matrix[valid].min(1), matrix[valid].max(1), color=color, alpha=0.13)
        left.scatter(x[1:][~valid[1:]], np.full((~valid[1:]).sum(), fail_y), marker="^", color=color)
        fit = fit_log_quadratic(x, avg)
        if fit.interpolated:
            left.scatter([fit.lr], [avg.min()], marker="*", s=105,
                         facecolors="none", edgecolors=color, zorder=5)
    left.axhline(mean_loss(width_sweeps[16][0.0]), color="0.5", linestyle="--", label="Width 16, zero LR")
    left.set(xscale="log", xlabel="Learning rate", ylabel="Validation nats per token",
             title="Same examples, different widths")
    left.legend(fontsize=8)
    for i, (name, runs) in enumerate(transfer_test.items()):
        valid = losses(runs)[np.isfinite(losses(runs))]
        right.scatter(np.full(valid.size, i), valid, color="#356a9a")
        if valid.size == len(runs):
            right.scatter([i], [valid.mean()], marker="_", s=140, color="black")
        failed_here = len(runs) - valid.size
        if failed_here:
            right.annotate(f"{failed_here} failed", (i, 0.95), xycoords=("data", "axes fraction"), ha="center")
        print(f"{name:22s} eta={rate_transfer[name]:g}; test losses {losses(runs).round(4)}")
    right.set(xticks=range(3), xticklabels=["Copy rate", "Square-root", "Retune"],
              ylabel="Test nats per token", title="Transfer to width 64")
    plt.show()
    """)
    md("""
    How much of the retuning gain did the square-root rule recover?

    <details><summary>Answer</summary>

    At 1,536 training examples, width 16 selects 0.048 on validation and widths 32 and 64 select
    0.012. At width 64, copying 0.048 gives mean test loss **0.693**. The square-root rule
    proposes 0.024 and improves it to **0.648**. The validation-retuned rate gives **0.533**.
    So the rule gets the direction right and leaves a measurable gap. Its apparent success depends
    on a fixed architecture family, optimizer and example budget.

    At width 32, doubling the budget moves the grid winner from 0.012 to 0.024, yet the two longer-run
    losses there are only 0.5219 and 0.5192. A difference of one grid slot near a flat bottom does not
    imply a precisely measured scaling law. The width-64 run at 0.192 crosses the stopping rule and
    remains marked in the plot.

    </details>

    **Summary.** Width and the number of examples both influence the usefulness of a rate.
    A fitted vertex is a proposal, and a test at a target width measures whether a transfer rule works.
    """)

    md(r"""
    ## 4 · Change the decay and the batch together

    Two AdamW runs with the same product $\eta\lambda$ apply the same decoupled multiplicative
    shrinkage per update. If every gradient were zero, $T$ updates would multiply a parameter by
    $(1-\eta\lambda)^T$. Actual gradients add an update computed with the chosen learning rate.
    Equal decay therefore makes a useful control, while leaving the rest of the optimizer free to differ.

    Fit a small quadratic response surface in log LR and log decay. Its mixed derivative measures how
    the LR slope changes with decay inside the fitted surface. It summarizes nine observed settings,
    so interpret it locally. Compare the observed losses along the diagonal with the same product.

    ### Learning objectives

    - Fit a bivariate quadratic and measure the interaction term.
    - Check equal-product shrinkage against a controlled torch optimizer step.
    - Compare batch-size rules while holding the number of examples fixed.
    """)
    exercise(
        "fit a two-dimensional response surface",
        r"""
        Inputs are three parallel 1-D arrays of strictly positive learning rates, strictly positive decays,
        and finite mean losses. Work with $x=\log\eta-\overline{\log\eta}$ and
        $y=\log\lambda-\overline{\log\lambda}$. Fit this surface by least squares.

        $$f=c+g_1x+g_2y+H_{11}x^2/2+H_{12}xy+H_{22}y^2/2$$

        Return both log centers,
        the gradient there and the 2×2 Hessian. Reject a rank-deficient design.
        """,
        "Use an explicit product column. Its coefficient goes into both off-diagonal entries.",
        """
        def fit_bivariate(rates, decays, losses):
            raise NotImplementedError("Build six features and fit the gradient and Hessian.")
        """,
        _BIVARIATE,
        """
        xy = np.array(list(product([-1.0, 0.0, 1.0], repeat=2)))
        x, y = xy.T
        known = 0.5 + 0.2*x - 0.35*y + x**2 + 0.7*x*y + 0.75*y**2
        origin, slope, hessian = fit_bivariate(np.exp(x - 4), np.exp(y - 2), known)
        np.testing.assert_allclose(origin, [-4, -2])
        np.testing.assert_allclose(slope, [0.2, -0.35])
        np.testing.assert_allclose(hessian, [[2, 0.7], [0.7, 1.5]])
        try:
            fit_bivariate(np.exp(x), np.exp(x), known)
        except ValueError:
            pass
        else:
            raise AssertionError("A diagonal sweep cannot identify a two-dimensional response.")
        print("Recovered the mixed term, and rejected a rank-deficient design.")
        """,
        minutes=10,
        level=3,
    )
    exercise(
        "write the two scaling rules",
        r"""
        `scale_lr` applies $\eta'=\eta(S'/S)^{\alpha}$ to a width or batch size $S$. Use negative
        $\alpha$ to lower the rate for a wider model. `decay_only` gives the remaining
        fraction after `updates` AdamW steps with a present, zero-valued gradient.
        """,
        "The zero-gradient factor multiplies each step. A zero learning rate or zero decay leaves it at one.",
        """
        def scale_lr(lr, old_size, new_size, exponent):
            raise NotImplementedError("Transfer the rate by a power of the size ratio.")


        def decay_only(lr, wd, updates):
            raise NotImplementedError("Calculate accumulated AdamW shrinkage.")
        """,
        _SCALE,
        """
        assert np.isclose(scale_lr(0.03, 16, 64, -0.5), 0.015)
        assert np.isclose(scale_lr(0.03, 16, 64, 0.5), 0.06)
        assert np.isclose(scale_lr(0.03, 16, 64, 0), 0.03)
        for eta, wd in [(0.1, 0.2), (0.2, 0.1), (0.1, 0)]:
            p = nn.Parameter(t.tensor([2.0], dtype=t.float64))
            opt = t.optim.AdamW([p], lr=eta, weight_decay=wd, foreach=False)
            for _ in range(7):
                p.grad = t.zeros_like(p)
                opt.step()
            assert np.isclose(p.detach().item(), 2.0 * decay_only(eta, wd, 7), atol=1e-12)
        print("Power-law transfers and zero-gradient AdamW replay passed.")
        """,
        minutes=6,
        level=2,
    )
    md("""
    **Make a prediction first:** If the same-product diagonal has identical zero-gradient shrinkage, which
    pair can still have the lowest trained loss? If linear batch scaling helps at batch 64, will it also win at 128?
    """)
    code(r"""
    anchor = anchors[32]
    grid_lrs = (anchor / 2, anchor, anchor * 2)
    grid_decays = (0.125, 0.25, 0.5)
    points = np.array(list(product(grid_lrs, grid_decays)))
    grid = np.array([mean_loss(paired_run(train_data, dev_data, width=32, lr=lr, wd=wd))
                     for lr, wd in points])
    finished = np.isfinite(grid)
    if finished.all():
        center, slope, surface_hessian = fit_bivariate(*points.T, grid)
        print("Local gradient in log coordinates", np.round(slope, 4))
        print("Fitted log-LR × log-decay derivative", round(surface_hessian[0, 1], 4))
    else:
        print("Response fitting skipped because the grid includes a failed run.")
    print("Equal-product diagonal:")
    for lr, wd in zip(grid_lrs, reversed(grid_decays), strict=True):
        value = grid[(points[:, 0] == lr) & (points[:, 1] == wd)].item()
        print(f"  eta={lr:g}, wd={wd:g}, shrink={decay_only(lr, wd, 96):.4f}, validation={value:.4f}")

    batch_sizes = (16, 64, 128)
    policies = {"Fixed": 0.0, "Square-root": 0.5, "Linear": 1.0}
    batch_runs = {}
    for batch in batch_sizes:
        for name, exponent in policies.items():
            batch_runs[batch, name] = (
                paired_run(train_data, test_data, width=32, batch=batch,
                           lr=scale_lr(anchor, TRAIN_BATCH, batch, exponent))
            )
        print(f"Batch {batch:3d} ({STEPS_EXAMPLES // batch:2d} updates):",
              ", ".join(f"{name} {mean_loss(batch_runs[batch, name]):.4f}" for name in policies))

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    heat = left.imshow(np.ma.masked_invalid(grid.reshape(3, 3)), cmap="Blues", origin="lower", aspect="auto")
    for row in range(3):
        for col in range(3):
            value = grid.reshape(3, 3)[row, col]
            left.text(col, row, f"{value:.3f}" if np.isfinite(value) else "failed",
                      color="white" if np.isfinite(value) and value > 0.69 else "black",
                      ha="center", va="center")
    left.plot([2, 1, 0], [0, 1, 2], linestyle="--", color="#a14522", label="Equal product")
    left.set(xticks=range(3), xticklabels=grid_decays, yticks=range(3), yticklabels=grid_lrs,
             xlabel="Weight decay", ylabel="Learning rate", title="Validation nats per token")
    left.legend(fontsize=8, loc="upper right")
    fig.colorbar(heat, ax=left, shrink=0.8)
    for name in policies:
        scores = [mean_loss(batch_runs[batch, name]) for batch in batch_sizes]
        right.plot(batch_sizes, np.where(np.isfinite(scores), scores, np.nan), "o-", label=name)
        for batch, score in zip(batch_sizes, scores, strict=True):
            if not np.isfinite(score):
                right.annotate(f"{name} failed", (batch, 0.94), xycoords=("data", "axes fraction"), ha="center")
    right.set(xscale="log", xticks=batch_sizes, xticklabels=batch_sizes, xlabel="Batch size",
              ylabel="Test nats per token", title="Same examples, fewer updates")
    right.minorticks_off()
    right.legend(fontsize=8)
    plt.show()
    """)
    md("""
    Where do the batch rules change order, and what quantity was fixed?

    <details><summary>Answer</summary>

    The equal-product diagonal gives shrinkage **0.7494** at all three settings. Its actual
    mean validation losses are **0.7354**, **0.5656** and **0.5671**. Equal shrinkage leaves the
    data-driven optimizer updates different. The local mixed derivative is −0.0367 nats per
    squared log unit, a fitted description of the grid.

    At batch 64 the linear rule gives **0.715** test loss and the square-root rule gives **0.836**.
    At batch 128 they reverse order (**1.101** versus **1.006**). The batch-16 anchor is **0.574**.
    These runs show a crossover in a fixed-example experiment. They do not measure throughput or
    gradient noise directly. An equal-update experiment would show the large batches more examples.

    </details>

    ### Try it yourself

    Change the batch exponent and check a new rule on validation. Keep the 1,536-example budget.
    Compare with the fixed-rate control at the same batch size. The test motifs above stay out of this choice.
    """)
    code(r"""
    trial_exponent = 0.75
    trial_batch = 64
    trial_rate = scale_lr(anchor, TRAIN_BATCH, trial_batch, trial_exponent)
    trial = paired_run(train_data, dev_data, width=32, batch=trial_batch, lr=trial_rate)
    fixed = paired_run(train_data, dev_data, width=32, batch=trial_batch, lr=anchor)
    print(f"Validation at batch {trial_batch}: η={trial_rate:.4f}, loss={mean_loss(trial):.4f}, "
          f"fixed-rate loss={mean_loss(fixed):.4f}")
    """)
    md("""
    **Summary.** Treat a scaling rule as a transfer prediction. Keep the quantities it claims to
    preserve fixed, then check what happens when actual gradients and step counts enter the run.
    """)

    md(r"""
    ### Exercise · Who paid for the failed trial? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    A candidate has validation losses 0.53 and a failed run. Its rival finishes at
    0.59 and 0.61. The failure occurred on batch 5 of size 16. Which rate does
    the declared rule choose? How many examples and optimizer updates did the
    failed run consume? Would a mean over surviving seeds make the same choice?

    <details><summary>Hint</summary>

    When does a minibatch count as seen? Which runs enter the mean?

    </details>

    <details><summary>Solution</summary>

    The rival wins at 0.60 because a failure gives the first rate infinite mean
    loss. The failed run saw 80 examples and completed four updates. Deleting its
    failed seed leaves 0.53 and reverses the selection. That would reward a rate
    for surviving on a smaller set of seeds.

    </details>

    **What did we establish?** The width sweep compares validation choices. The separate target runs measure transfer. The batch comparison changes the number of updates as well as the batch size.
    """)
    md("## 🎯 Held-out Quiz")
    md(r"""
    Allow about 20 minutes. Predict the signed loss changes in **nats per token**. Each answer uses the
    mean across seeds 29 and 37 on the test motifs. Within each seed, reuse its model initialization
    and data ordering for the two terms. Give one reason anchored in an observed comparison.

    ### Q1 · Easy — move off the width-16 grid

    *From the lesson:* Width 16 selects 0.048 on the validation grid.

    *This question changes:* On the quiz seeds, multiply that rate by 1.6. Subtract the loss at the original rate.

    ```diff
    - width=16, lr=anchors[16]
    + width=16, lr=1.6 * anchors[16]
    ```

    (a) below −0.20, (b) −0.20 to −0.08, (c) −0.08 to 0, (d) 0 to 0.10, (e) 0.10 or more.

    ### Q2 · Medium — transfer to a width between runs

    *From the lesson:* A square-root width transfer beats copying the source rate at width 64.

    *This question changes:* At width 48, measure square-root transfer loss minus copied-rate loss.

    ```diff
    - width=48, lr=anchors[16]
    + width=48, lr=scale_lr(anchors[16], 16, 48, -0.5)
    ```

    (a) below −0.30, (b) −0.30 to −0.12, (c) −0.12 to 0.17, (d) 0.17 to 0.30, (e) 0.30 or more.

    ### Q3 · Medium — keep decay-only shrinkage fixed

    *From the lesson:* The measured equal-product diagonal has different validation losses.

    *This question changes:* Begin off that grid with decay 0.175. Halve the rate and double decay.
    Subtract the loss before this change in settings.

    ```diff
    - width=32, lr=anchor, wd=0.175
    + width=32, lr=anchor / 2, wd=0.35
    ```

    (a) below −0.10, (b) −0.10 to 0, (c) 0 to 0.04, (d) 0.04 to 0.16, (e) 0.16 or more.

    ### Q4 · Hard — find the batch crossover

    *From the lesson:* The linear rule wins against square-root scaling at batch 64 and loses at 128.

    *This question changes:* Put batch 96 between them at the same number of examples. Give
    the linear-rule loss minus the square-root-rule loss.

    ```diff
    - width=32, batch=96, lr=scale_lr(anchor, 16, 96, 0.5)
    + width=32, batch=96, lr=scale_lr(anchor, 16, 96, 1.0)
    ```

    (a) below −0.06, (b) −0.06 to −0.02, (c) −0.02 to 0.02, (d) 0.02 to 0.08, (e) 0.08 or more.

    ### Q5 · Hard — stop at half the examples

    *From the lesson:* The width-32 loss changes when the model gets two passes through training data.

    *This question changes:* Use the width-32 anchor rate. Take only the first 768 examples of
    the same shuffled training order. Subtract the loss after 1,536 examples.

    ```diff
    - width=32, lr=anchor, examples=1536
    + width=32, lr=anchor, examples=768
    ```

    (a) below 0, (b) 0 to 0.04, (c) 0.04 to 0.08, (d) 0.08 to 0.12, (e) 0.12 or more.

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    """)
    code("""
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    """)
    md("The next cell contains the key and scores your predictions.")
    code("""
    quiz = Quiz({
        "Q1": Interval("b", points=1),
        "Q2": Interval("c", points=1),
        "Q3": Interval("d", points=1),
        "Q4": Interval("a", points=1),
        "Q5": Interval("e", points=1),
    })
    quiz.score(my_answers)
    """)
    md("""
    <details>
    <summary>Reveal Q1 · A larger width-16 rate</summary>

    **Answer b.** At 0.0768, the signed changes are −0.144 and −0.118, averaging **−0.131**.
    Part 3 selected 0.048 from a coarse grid on two other model seeds. The bottom was broad
    enough that a nearby run can improve. If you guessed a loss increase, look where 0.0768 sits
    between the flat bottom and the observed high-rate cliff.

    </details>

    <details>
    <summary>Reveal Q2 · Width 48</summary>

    **Answer c.** The signed changes are +0.142 and −0.082, averaging **+0.030**.
    Part 3 showed that width transfer can reduce an error from copying a source rate without
    hitting the retuned optimum. Here the two seeds even disagree on direction. If you predicted
    that square-root transfer always wins, the width-64 result was one comparison on an earlier seed pair.

    </details>

    <details>
    <summary>Reveal Q3 · Equal shrinkage</summary>

    **Answer d.** The changes are +0.067 and +0.099, averaging **+0.083**.
    Part 4 already separated equal decay from equality of data updates. If you chose a near-zero
    interval, recall that the step size on the gradient has halved even though the decay factor has stayed fixed.

    </details>

    <details>
    <summary>Reveal Q4 · The intermediate batch</summary>

    **Answer a.** Linear minus square-root gives −0.101 and −0.088, averaging **−0.094**.
    The main batch curves measure opposing effects of fewer updates and a larger rate.
    At batch 96 the larger step still wins here. If you expected the midpoint to be a tie,
    the curves have no reason to cross at the numerical midpoint of the batch sizes.

    </details>

    <details>
    <summary>Reveal Q5 · Half the budget</summary>

    **Answer e.** Early stop minus full budget gives +0.155 and +0.224, averaging **+0.190**.
    After halving examples, the model has seen a shorter prefix and received only 48 updates.
    If you expected the loss difference to vanish, the longer-budget point in Part 3 was a
    different operating regime with more updates already behind it.

    </details>

    **What this quiz tested**

    - The meaning of a validation-grid winner on new seeds.
    - What changes when a scaling rule is transferred rather than retuned.
    - Why matching shrinkage or examples preserves only the quantity you actually matched.

    <details>
    <summary>Help - how should I read the figure?</summary>

    Each pair of dots is one loss difference per seed. The black stroke is their mean and is the
    quiz's scored statistic. The same sign need not hold on both seeds.

    The key uses the worked run. Even equivalent reductions of cross-entropy can change a
    training trajectory. With a transposed loss tensor, Q1 gave +0.017 and −0.138 on the same
    two seeds, a mean of −0.061. The mean still favored the larger rate but crossed an interval
    edge. If you see a difference, compare each seed at the first and final update. Keep both
    measurements and your original prediction.

    </details>

    **Try it yourself.** Change the held-out width in Q2 after scoring. Choose a fresh seed pair and compare
    the two rates at a nearby width on DEV before drawing a general conclusion.
    """)
    code(r"""
    quiz_seeds = (29, 37)

    def quiz_run(**kwargs):
        return losses(paired_run(train_data, test_data, quiz_seeds, **kwargs))

    changes = {
        "Q1": quiz_run(width=16, lr=1.6*anchors[16]) - quiz_run(width=16, lr=anchors[16]),
        "Q2": quiz_run(width=48, lr=scale_lr(anchors[16], 16, 48, -0.5)) - quiz_run(width=48, lr=anchors[16]),
        "Q3": quiz_run(width=32, lr=anchor/2, wd=0.35) - quiz_run(width=32, lr=anchor, wd=0.175),
        "Q4": (quiz_run(width=32, batch=96, lr=scale_lr(anchor, 16, 96, 1.0))
               - quiz_run(width=32, batch=96, lr=scale_lr(anchor, 16, 96, 0.5))),
        "Q5": quiz_run(width=32, lr=anchor, examples=768) - quiz_run(width=32, lr=anchor),
    }
    edges = {
        "Q1": (-0.20, -0.08, 0.0, 0.10),
        "Q2": (-0.30, -0.12, 0.17, 0.30),
        "Q3": (-0.10, 0.0, 0.04, 0.16),
        "Q4": (-0.06, -0.02, 0.02, 0.08),
        "Q5": (0.0, 0.04, 0.08, 0.12),
    }
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for idx, (name, diff) in enumerate(changes.items()):
        ax.scatter([idx - 0.10, idx + 0.10], diff, color=["#2a689c", "#a84c2a"], s=33)
        ax.scatter([idx], [diff.mean()], marker="_", color="black", s=180)
        print(f"{name}: seeds {diff.round(4)}, mean {diff.mean():+.4f}")
    ax.axhline(0, color="0.5", linestyle="--")
    ax.set(title="Held-out variants on two new training seeds", xticks=range(5), xticklabels=changes,
           ylabel="Signed test loss difference (nats per token)")
    plt.show()
    worked_means = {"Q1": -0.131, "Q2": 0.030, "Q3": 0.083, "Q4": -0.094, "Q5": 0.190}
    for name, differences in changes.items():
        assert np.isfinite(differences).all(), f"{name} has a failed run."
        written = quiz.questions[name].key_text
        assert "abcde"[sum(worked_means[name] >= edge for edge in edges[name])] == written
        letter = "abcde"[sum(float(differences.mean()) >= edge for edge in edges[name])]
        if letter != written:
            print(f"{name} landed in {letter} on your run and {written} in the worked run. "
                  "Keep the original score and compare each seed with the worked answer.")
    """)

    md(r"""
    ## ☆ Bonus

    **What this companion did.** It trained a one-block Transformer on an original synthetic language,
    whose short-range copy task and known entropy make a failed sweep interpretable. Only two
    training seeds support the core point estimates, and two more support the quiz variants.
    A width change also alters parameter count and this parameterization's effective update sizes.
    Repeat the experiment on longer, less repetitive strings before transferring the numbers.

    **A next experiment.** Match update count instead of examples for the batch comparison and
    measure cumulative wall time as a separate outcome. Then repeat the width study with a
    parameterization designed to transfer learning rates. Before running, specify the acceptable
    loss gap to an independently tuned target width.

    For a broader treatment, read [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot
    Hyperparameter Transfer](https://arxiv.org/abs/2203.03466v2) and the [pinned CS 312 Unit 2
    assignment](https://github.com/deep-learning-alchemy/assignments/tree/069e18c52c93a0c6626b00f1c79de070ba30275f).
    """)
    return cells
