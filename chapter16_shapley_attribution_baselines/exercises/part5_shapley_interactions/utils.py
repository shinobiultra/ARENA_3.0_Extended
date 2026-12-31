"""Model loading, known pieces from 16.1 and 16.2, the exact reference and the plots for 16.5.

The methods of this lesson are all in the notebook.
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from huggingface_hub import hf_hub_download
from torch import Tensor
from transformer_lens import HookedTransformer, HookedTransformerConfig

INK = "#2B2F36"
MUTED = "#8A93A0"
HURTS = "#C93A3A"
HELPS = "#257DE0"
THIRD = "#F47230"
LIGHT = "#D7DBE0"

N_LAYERS, HEADS_PER_LAYER = 2, 12
N_HEADS = N_LAYERS * HEADS_PER_LAYER
FIRST, SECOND = t.triu_indices(N_HEADS, N_HEADS, 1)  # the two heads of each of the 276 pairs


# ---------------------------------------------------------------- names


def head_index(name: str) -> int:
    """ "1.10" -> 22: head h of layer l has the number 12 * l + h."""
    layer, head = name.split(".")
    return HEADS_PER_LAYER * int(layer) + int(head)


def head_name(index: int) -> str:
    """22 -> "1.10"."""
    return f"{int(index) // HEADS_PER_LAYER}.{int(index) % HEADS_PER_LAYER}"


def pair_names() -> list[str]:
    """The names of all 276 pairs of heads, in the order of `t.triu_indices(24, 24, 1)`."""
    return [f"{head_name(a)} - {head_name(b)}" for a, b in zip(FIRST, SECOND)]


# ---------------------------------------------------------------- the model


def load_model(device: t.device | str) -> HookedTransformer:
    """The two-layer attention-only model of 1.2: 12 heads per layer, no MLPs, no LayerNorm."""
    cfg = HookedTransformerConfig(
        d_model=768,
        d_head=64,
        n_heads=HEADS_PER_LAYER,
        n_layers=N_LAYERS,
        n_ctx=2048,
        d_vocab=50278,
        attention_dir="causal",
        attn_only=True,
        tokenizer_name="EleutherAI/gpt-neox-20b",
        seed=398,
        normalization_type=None,
        positional_embedding_type="shortformer",
        device=str(device),
    )
    model = HookedTransformer(cfg)
    path = hf_hub_download(
        "callummcdougall/attn_only_2L_half",
        "attn_only_2L_half.pth",
        revision="3a3d92c6d6491233925c2649582128538a16843a",
    )
    model.load_state_dict(t.load(path, map_location=device, weights_only=True))
    return model.requires_grad_(False)


def repeated_tokens(model: HookedTransformer, n_sequences: int, half: int, seed: int) -> Tensor:
    """Random tokens, written twice: [start, x_1 ... x_half, x_1 ... x_half]. Shape (n_sequences, 1 + 2 * half)."""
    generator = t.Generator().manual_seed(seed)
    first = t.randint(0, 48000, (n_sequences, half), generator=generator)
    start = t.full((n_sequences, 1), model.tokenizer.bos_token_id)
    return t.cat([start, first, first], dim=1).to(model.cfg.device)


def shuffle_first_half(tokens: Tensor, seed: int) -> Tensor:
    """The same tokens, but the first half in a random order. The second half, which we score, stays as it is."""
    generator = t.Generator().manual_seed(seed)
    half = (tokens.shape[1] - 1) // 2
    tokens = tokens.clone()
    for row in tokens:
        row[1 : half + 1] = row[1 : half + 1][t.randperm(half, generator=generator).to(row.device)]
    return tokens


def mean_head_outputs(model: HookedTransformer, seed: int = 99) -> Tensor:
    """Every head's average output on random tokens without any repetition. Shape (layer, head, d_head)."""
    generator = t.Generator().manual_seed(seed)
    tokens = t.randint(0, 48000, (16, 50), generator=generator).to(model.cfg.device)
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_z"))
    return t.stack([cache[f"blocks.{layer}.attn.hook_z"].mean((0, 1)) for layer in range(model.cfg.n_layers)])


def _directions(model: HookedTransformer, tokens: Tensor) -> tuple[Tensor, Tensor]:
    half = (tokens.shape[1] - 1) // 2
    correct = tokens[:, half + 2 :]
    return model.W_U.T[correct] - model.W_U.mean(1), model.b_U[correct] - model.b_U.mean()


def correct_token_score(model: HookedTransformer, final: Tensor, tokens: Tensor) -> Tensor:
    """How far the correct next token's logit lies above the average logit, averaged over the second half.

    final: the residual stream after the last layer, (batch, position, d_model). Returns shape (batch,).
    """
    half = (tokens.shape[1] - 1) // 2
    directions, bias = _directions(model, tokens)
    return ((final[:, half + 1 : -1] * directions).sum(-1) + bias).mean(-1)


def correct_token_probability(model: HookedTransformer, final: Tensor, tokens: Tensor) -> Tensor:
    """The same as `correct_token_score`, but read out as the probability of the correct next token."""
    half = (tokens.shape[1] - 1) // 2
    logits = final[:, half + 1 : -1] @ model.W_U + model.b_U
    return logits.softmax(-1).gather(-1, tokens[:, half + 2 :, None])[..., 0].mean(-1)


def attention_by_distance(model: HookedTransformer, tokens: Tensor, heads: list[int], distances: int = 4) -> Tensor:
    """How much each head attends 0, 1, 2, ... positions back, averaged over positions. Shape (heads, distances)."""
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name.endswith("hook_pattern"))
    rows = []
    for index in heads:
        pattern = cache[f"blocks.{index // HEADS_PER_LAYER}.attn.hook_pattern"][:, index % HEADS_PER_LAYER, 8:]
        positions = t.arange(8, tokens.shape[1], device=pattern.device)
        rows.append(t.stack([pattern[:, positions - 8, positions - d].mean() for d in range(distances)]))
    return t.stack(rows).cpu()


# ---------------------------------------------------------------- known from 16.1 and 16.2


def all_states(n: int) -> Tensor:
    """All 2**n on/off states of n players, shape (2**n, n). Row number r has player p on if bit p of r is 1."""
    return ((t.arange(2**n)[:, None] >> t.arange(n)) & 1).bool()


def dividends_from_scores(scores: Tensor) -> Tensor:
    """16.1's dividends for a table of 2**n scores: entry r is what the group in row r adds beyond its smaller groups."""
    dividends = scores.clone().double()
    rows = t.arange(len(scores))
    for player in range(int(math.log2(len(scores)))):
        has = rows[(rows >> player) & 1 == 1]
        dividends[has] -= dividends[has - (1 << player)]
    return dividends


def shapley_values(scores: Tensor) -> Tensor:
    """16.1's Shapley values for a table of 2**n scores: every dividend is split equally among its group."""
    states = all_states(int(math.log2(len(scores))))
    sizes = states.sum(1).clamp(min=1)
    return ((dividends_from_scores(scores) / sizes)[:, None] * states).sum(0)


def shapley_kernel(states: Tensor) -> Tensor:
    """16.2's row weights: (n - 1) / (C(n, s) s (n - s)) for a state with s of n players on, 0 for the empty and full state."""
    n = states.shape[1]
    by_size = [0.0] + [(n - 1) / (math.comb(n, s) * s * (n - s)) for s in range(1, n)] + [0.0]
    return t.tensor(by_size, dtype=t.float64)[states.sum(1)]


def fit_credits(columns: Tensor, targets: Tensor, row_weights: Tensor, total: float) -> Tensor:
    """16.2's fit: the credits for which `columns @ credits` is closest to `targets`, among those that sum to `total`."""
    n = columns.shape[1]
    columns, targets = columns.double(), targets.double()
    system = t.zeros(n + 1, n + 1, dtype=t.float64)
    system[:n, :n] = columns.T @ (row_weights[:, None] * columns)
    system[:n, n] = system[n, :n] = 1.0
    right = t.cat([columns.T @ (row_weights * targets), t.tensor([float(total)], dtype=t.float64)])
    return t.linalg.lstsq(system, right, driver="gelsd").solution[:n]


# ---------------------------------------------------------------- the exact reference for all 24 heads


@t.inference_mode()
def layer_table(model: HookedTransformer, tokens: Tensor, mean_z: Tensor, batch: int = 64) -> tuple[Tensor, Tensor]:
    """One run for each of the 4,096 on/off states of the twelve heads in layer 0.

    base[r]    the score in state r with every head of layer 1 off
    adds[r, h] what switching on head h of layer 1 adds to it

    A layer-0 head reads only the embeddings, so its output is the same in every state. We compute it once,
    and for each state only add up the outputs and redo the attention of layer 1.
    """
    half = (tokens.shape[1] - 1) // 2
    scored = slice(half + 1, tokens.shape[1] - 1)
    names = ("hook_embed", "hook_pos_embed", "blocks.0.attn.hook_z")
    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in names, stop_at_layer=1)
    embed, position, z = (cache[name] for name in names)
    first, second = model.blocks[0].attn, model.blocks[1].attn
    on = t.einsum("bthd,hde->hbte", z, first.W_O)
    off = t.einsum("hd,hde->he", mean_z[0], first.W_O)[:, None, None]
    resting, change = embed + off.sum(0) + first.b_O, on - off  # residual stream = resting + sum of the changes

    directions, bias = _directions(model, tokens)
    off_scores = t.einsum("hd,hde,bpe->bph", mean_z[1], second.W_O, directions).mean((0, 1))
    resting_score = (((resting[:, scored] + second.b_O) * directions).sum(-1) + bias).mean() + off_scores.sum()
    change_score = (change[:, :, scored] * directions).sum(-1).mean((1, 2))

    def project(x: Tensor, weight: Tensor) -> Tensor:
        return t.einsum("...pe,jed->...jpd", x, weight)

    queries = project((resting + position)[:, scored], second.W_Q) + second.b_Q[:, None]
    keys = project(resting + position, second.W_K) + second.b_K[:, None]
    query_changes, key_changes = project(change[:, :, scored], second.W_Q), project(change, second.W_K)
    reads = t.einsum("jde,bpe->bjpd", second.W_O, directions)
    writes = reads @ (project(resting, second.W_V) + second.b_V[:, None]).mT
    write_changes = reads[None] @ project(change, second.W_V).mT
    future = t.arange(tokens.shape[1]) > t.arange(half + 1, tokens.shape[1] - 1)[:, None]

    base, adds = [], []
    for states in all_states(HEADS_PER_LAYER).float().split(batch):
        states = states.to(tokens.device)
        q = queries + t.einsum("sh,h...->s...", states, query_changes)
        k = keys + t.einsum("sh,h...->s...", states, key_changes)
        attention = (q @ k.mT / model.cfg.d_head**0.5).masked_fill(future.to(q.device), -t.inf).softmax(-1)
        written = writes + t.einsum("sh,h...->s...", states, write_changes)
        adds.append(((attention * written).sum(-1).mean((1, 3)) - off_scores).double().cpu())
        base.append((resting_score + states @ change_score).double().cpu())
    return t.cat(base), t.cat(adds)


def look_up(on: Tensor, base: Tensor, adds: Tensor) -> Tensor:
    """The score of any state of the heads from the table: base plus what the layer-1 heads that are on add."""
    n_first = int(math.log2(len(base)))
    row = (on[:, :n_first].long() << t.arange(n_first)).sum(1)
    return base[row] + (adds[row] * on[:, n_first:]).sum(1)


def exact_pair_scores(base: Tensor, adds: Tensor) -> Tensor:
    """The exact interaction index of every pair of heads, from the table alone. Shape (heads, heads).

    A context is a random moment u between 0 and 1: every other head has arrived with probability u.
    Averaging over u turns the powers of u and 1 - u into factorials (a Beta integral).
    """

    def average(on_power: int, off_power: int) -> float:
        return math.factorial(on_power) * math.factorial(off_power) / math.factorial(on_power + off_power + 1)

    n_first, n_second = int(math.log2(len(base))), adds.shape[1]
    rows, sizes = t.arange(len(base)), all_states(n_first).sum(1)
    scores = t.zeros(n_first + n_second, n_first + n_second, dtype=t.float64)
    for a in range(n_first):
        without = rows[(rows >> a) & 1 == 0]
        weight = t.tensor([average(s, n_first - 1 - s) for s in sizes[without].tolist()], dtype=t.float64)
        scores[a, n_first:] = scores[n_first:, a] = weight @ (adds[without + (1 << a)] - adds[without])
        for b in range(a + 1, n_first):
            without = rows[((rows >> a) & 1 == 0) & ((rows >> b) & 1 == 0)]

            def corners(x: Tensor) -> Tensor:
                return x[without + (1 << a) + (1 << b)] - x[without + (1 << a)] - x[without + (1 << b)] + x[without]

            empty = [average(s, n_first - 2 - s) for s in sizes[without].tolist()]
            one_more = [average(s + 1, n_first - 2 - s) for s in sizes[without].tolist()]
            scores[a, b] = scores[b, a] = t.tensor(empty, dtype=t.float64) @ corners(base) + t.tensor(
                one_more, dtype=t.float64
            ) @ corners(adds.sum(1))
    return scores


def sample_states(n: int, n_samples: int, seed: int) -> tuple[Tensor, Tensor]:
    """Random states with 2 to n - 2 players on, and the probability with which each one was drawn.

    First the number of players s is drawn (with probability proportional to 1 / (s (n - s))), then a random set of that size.
    """
    generator = t.Generator().manual_seed(seed)
    sizes = t.arange(2, n - 1)
    size_probability = 1 / (sizes * (n - sizes)).double()
    size_probability /= size_probability.sum()
    drawn = t.multinomial(size_probability, n_samples, replacement=True, generator=generator)
    rank = t.rand(n_samples, n, generator=generator).argsort(1).argsort(1)
    sets_of_size = t.tensor([math.comb(n, int(s)) for s in sizes], dtype=t.float64)
    return rank < sizes[drawn][:, None], (size_probability / sets_of_size)[drawn]


def edge_states(n: int) -> Tensor:
    """The 2n + 2 states with 0, 1, n - 1 or n players on."""
    one = t.eye(n, dtype=t.bool)
    return t.cat([t.zeros(1, n, dtype=t.bool), one, ~one, t.ones(1, n, dtype=t.bool)])


# ---------------------------------------------------------------- plots


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
        }
    )


def plot_states(names: list[str], scores: Tensor, complete: float) -> None:
    """One bar per state of the heads, with the complete model as a dashed line."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    bars = ax.bar(names, scores.tolist(), color=HELPS, width=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.axhline(complete, color=INK, linestyle="--", linewidth=1)
    ax.text(-0.4, complete - 0.25, "all 24 heads", va="top")
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set(title="Which heads are switched on?", ylabel="correct token's logit\nabove the average", xlabel="heads that are on")
    plt.show()


def plot_knock_outs(changes: Tensor, named: list[int]) -> None:
    """What every head's removal costs the complete model; the heads you already know in blue."""
    fig, ax = plt.subplots(figsize=(8.5, 3.4), layout="constrained")
    order = changes.argsort()
    colors = [HELPS if int(i) in named else THIRD for i in order]
    ax.bar([head_name(i) for i in order], changes[order].tolist(), color=colors)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.bar(0, 0, color=HELPS, label="the three heads from 1.2")
    ax.bar(0, 0, color=THIRD, label="the other 21 heads")
    ax.legend(frameon=False, loc="lower right")
    ax.tick_params(axis="x", rotation=60)
    ax.set(title="Switch off one head of the complete model", ylabel="change in the score", xlabel="head that is switched off")
    plt.show()


def plot_pair_sources(names: list[str], by_size: dict[str, list[float]]) -> None:
    """Every pair's score as a stack: what comes from the pair itself, from groups of three, and from larger groups."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    up, down = np.zeros(len(names)), np.zeros(len(names))
    for (label, values), color in zip(by_size.items(), (HELPS, THIRD, MUTED)):
        values = np.array(values)
        ax.bar(names, values, bottom=np.where(values >= 0, up, down), color=color, label=label, width=0.65)
        up, down = up + np.clip(values, 0, None), down + np.clip(values, None, 0)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.legend(frameon=False, title="comes from")
    ax.tick_params(axis="x", rotation=35)
    ax.set(title="Where does each pair's score come from?", ylabel="pair score", xlabel="pair of heads")
    plt.show()


def plot_predictions(real: Tensor, predictions: dict[str, Tensor]) -> None:
    """Predicted against real score for every state of the five heads, one panel per explanation."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(3.4 * len(predictions), 3.5), sharex=True, sharey=True, layout="constrained")
    low = min(float(x.min()) for x in (real, *predictions.values())) - 0.6
    high = max(float(x.max()) for x in (real, *predictions.values())) + 0.6
    for ax, (label, predicted) in zip(axes, predictions.items()):
        ax.plot([low, high], [low, high], color=MUTED, linestyle="--", linewidth=1)
        ax.scatter(real, predicted, color=HELPS, s=26, alpha=0.75, edgecolor="white", linewidth=0.5)
        ax.set(title=label, xlabel="real score of the state", xlim=(low, high), ylim=(low, high))
    axes[0].set_ylabel("score the explanation predicts")
    plt.show()


def plot_lie_detector(exact: Tensor, estimates: dict[str, Tensor], impossible: Tensor) -> None:
    """Estimated against exact pair scores; the pairs that cannot interact in red."""
    fig, axes = plt.subplots(1, len(estimates), figsize=(3.7 * len(estimates), 3.8), sharex=True, sharey=True, layout="constrained")
    limit = 1.08 * max(float(x.abs().max()) for x in (exact, *estimates.values()))
    for ax, (label, estimate) in zip(np.atleast_1d(axes), estimates.items()):
        ax.plot([-limit, limit], [-limit, limit], color=MUTED, linestyle="--", linewidth=1)
        ax.scatter(exact[~impossible], estimate[~impossible], color=HELPS, s=20, alpha=0.7, label="could interact")
        ax.scatter(exact[impossible], estimate[impossible], color=HURTS, s=20, alpha=0.7, label="cannot interact", marker="x")
        ax.set(title=label, xlabel="exact pair score", ylim=(-limit, limit), xlim=(-1, limit))
    np.atleast_1d(axes)[0].set_ylabel("estimated pair score")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left")
    plt.show()


def plot_errors(runs: dict[str, list[int]], errors: dict[str, list[float]], zero_error: float) -> None:
    """Average error of all 276 pair scores against the number of model runs."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0), layout="constrained")
    for label, color, marker in zip(errors, (HURTS, HELPS, INK), ("o", "o", "D")):
        ax.plot(runs[label], errors[label], color=color, marker=marker, label=label)
    ax.axhline(zero_error, color=MUTED, linestyle="--", linewidth=1, label='control: say "0" for every pair')
    ax.set(xscale="log", yscale="log", xlabel="model runs", ylabel="average error of a pair score", title="What does each run buy?")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.show()


def plot_quiz(q1: float, scores: Tensor, probabilities: Tensor, pairs: Tensor, q3: float, q4: dict[str, float], differences: Tensor) -> None:
    """The five quiz experiments in one figure."""
    fig, axes = plt.subplot_mosaic([["Q1", "logit", "probability"], ["Q3", "Q4", "Q5"]], figsize=(11, 6), layout="constrained")
    bars = axes["Q1"].bar(["real circuit", "perfect backup"], [pairs[3, 4].item(), q1], color=[MUTED, HURTS], width=0.55)
    axes["Q1"].bar_label(bars, fmt="%.2f", padding=2)
    axes["Q1"].axhline(0, color=INK, linewidth=0.8)
    axes["Q1"].set(title="Q1: pair score of 1.4 - 1.10", ylabel="pair score", ylim=(-1.8, 0.3))
    rows = {"neither": 0b00111, "1.4": 0b01111, "1.10": 0b10111, "both": 0b11111}
    for key, table, color in (("logit", scores, HELPS), ("probability", probabilities, THIRD)):
        axes[key].bar(list(rows), [table[row].item() for row in rows.values()], color=color, width=0.6)
    axes["logit"].set(title="Q2: 0.4, 0.7 and 0.11 are on, plus ...", ylabel="logit above the average")
    axes["probability"].set(title="Q2: the same states", ylabel="probability of the correct token")
    bars = axes["Q3"].bar(["0.7 is a player", "0.7 always on"], [pairs[0, 4].item(), q3], color=[MUTED, HELPS], width=0.55)
    axes["Q3"].bar_label(bars, fmt="%.2f", padding=2)
    axes["Q3"].set(title="Q3: pair score of 0.4 - 1.10", ylabel="pair score")
    axes["Q3"].margins(y=0.15)
    labels = {"A": "A\nSHAP-IQ", "B": "B\nlouder", "C": "C\ncorners", "D": "D\nlouder"}
    bars = axes["Q4"].bar([labels[k] for k in "ABCD"], [q4[k] for k in "ABCD"], color=[HURTS, HURTS, HELPS, HELPS], width=0.6)
    axes["Q4"].bar_label(bars, fmt="%.3f", padding=2)
    axes["Q4"].set(yscale="log", title="Q4: average error, 3,010 runs", ylabel="average error")
    axes["Q4"].margins(y=0.15)
    axes["Q5"].hist(differences.numpy(), bins=60, color=HELPS)
    axes["Q5"].set(title="Q5: 0.4 and 0.7 in 6,000 contexts", xlabel="second difference", ylabel="number of contexts")
    plt.show()
