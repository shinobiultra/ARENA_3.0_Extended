"""Plumbing for [11.2] CCA, SVCCA and Representation Alignment: prompts, model loading, batching, running hooks and plots.

The methods the lesson teaches (whitening, CCA, Procrustes, ridge, KL, the hooks, the comparison of the two carriers, the
name table) are written by you in the notebook. Where a function here needs one of them, it takes a `learner` namespace that
holds your functions and calls yours.
"""

from __future__ import annotations

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t

MODEL_ID = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PYTHIA_ID = "EleutherAI/pythia-160m"
PYTHIA_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"  # NeelNanda/pile-10k
BATCH_SIZE = 24
DEVICE = t.device("cuda" if t.cuda.is_available() else "cpu")
CCA_INPUT_CAP = (
    32  # principal components kept in each view before CCA, to limit the sample-size problem of Part 2
)
CCA_RANK = 16  # canonical pairs the CCA map carries
SVCCA_VARIANCE = 0.99
RIDGE = 0.1
COLORS = {
    "own": "#d1495b",
    "ridge": "#2a7f62",
    "cca": "#37688c",
    "svcca": "#925c9e",
    "procrustes": "#cd8738",
    "shuffled": "#8d6e63",
    "random": "#999999",
    "unchanged": "#555555",
    "donor": "#222222",
    "table": "#7a5195",
}

# --- Prompts ---------------------------------------------------------------------------------------------------------------

# Every name is one GPT-2 token, with a space before it and without. A sentence and its swapped partner then always have
# the same number of tokens, and position i is the same word slot in both.
FAMILIAR_NAMES = tuple("Mary John Tom James Sarah Daniel David Emily Michael Robert Lisa Alice".split())
NEW_NAMES = tuple("Anne Paul Mark Susan Peter Kate Kevin Jason".split())
MORE_NAMES = tuple(
    "Laura Brian Anna George Henry Steven Rachel Jack Adam Ryan Amy Martin Simon Andrew Scott Jennifer Jessica Matthew Richard Thomas Eric "
    "Chris Frank Jane William Charles Joseph Joe Sam Max Alex Ben Dan Bob Bill Jim Mike Steve Tim Maria Elizabeth Michelle Kim Sean Ian "
    "Luke Roger Patrick Rose Jean".split()
)
# Every sentence has a word before its first name. At the very start a name is another token (no space in front), and GPT-2 then misses it.
TRAIN_TEMPLATES = (
    "When {a} and {b} went to the store, {b} gave a book to",
    "After {a} and {b} visited the park, {b} handed a drink to",
    "Then {a} and {b} were at the office. {b} gave a letter to",
)
CHECK_TEMPLATES = (
    "After {a} and {b} went to the cafe, {b} gave a cup to",
    "Yesterday {a} and {b} met at the library. {b} handed a notebook to",
    "When {a} and {b} visited the garden, {b} gave a flower to",
)


def ring(names, step: int = 1) -> list[tuple[str, str]]:
    """Pairs (name i, name i + step), going round the list. Each name is in two pairs."""
    return [(names[i], names[(i + step) % len(names)]) for i in range(len(names))]


def make_rows(templates, pairs, group: str) -> list[dict]:
    """Every template with every pair of names, in both orders. `original` is the name the prompt asks for, `other` the giver."""
    return [
        {
            "prompt": template.format(a=a, b=b),
            "original": a,
            "other": b,
            "template": i,
            "pair": j,
            "order": k,
            "group": group,
        }
        for i, template in enumerate(templates)
        for j, (left, right) in enumerate(pairs)
        for k, (a, b) in enumerate([(left, right), (right, left)])
    ]


def donor_indices(rows: list[dict]) -> list[int]:
    """For each prompt, the index of its donor: the same sentence with the two names swapped."""
    lookup = {(r["group"], r["template"], r["pair"], r["order"]): i for i, r in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError("Prompts must be unique.")
    return [lookup[r["group"], r["template"], r["pair"], 1 - r["order"]] for r in rows]


# --- Loading, batching and the provided hooks ------------------------------------------------------------------------------


def load_gpt2():
    """GPT-2 small at a fixed revision (float32), on the graphics card if there is one, and its tokenizer with left padding."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_ID, revision=REVISION, dtype=t.float32, attn_implementation="eager"
        )
        .to(DEVICE)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


def encode_rows(tokenizer, rows: list[dict], batch_size: int = BATCH_SIZE) -> list[dict]:
    """Batches, padded on the left to one common length. Position ids follow the attention mask, so padding never shifts a prompt.

    The last position of every row is then the one that predicts the answer.
    """
    prompts = [r["prompt"] for r in rows]
    longest = max(len(ids) for ids in tokenizer(prompts)["input_ids"])
    batches = []
    for start in range(0, len(rows), batch_size):
        batch = tokenizer(
            prompts[start : start + batch_size], return_tensors="pt", padding="max_length", max_length=longest
        )
        if not batch["attention_mask"][:, -1].all():
            raise ValueError("Use left padding before reading the last position.")
        batch["position_ids"] = (batch["attention_mask"].long().cumsum(1) - 1).clamp_min(0)
        batches.append({name: values.to(DEVICE) for name, values in batch.items()})
    return batches


def block_list(model) -> list:
    """The residual-stream boundaries: the input of each block, then the final layer norm's input."""
    if model.config.model_type == "gpt2":
        return [*model.transformer.h, model.transformer.ln_f]
    return [*model.gpt_neox.layers, model.gpt_neox.final_layer_norm]


def name_ids(tokenizer, rows: list[dict], field: str) -> t.Tensor:
    """The output token of each row's `original` or `other` name, with a space before it."""
    ids = [tokenizer.encode(" " + r[field], add_special_tokens=False) for r in rows]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Names must be single output tokens.")
    return t.tensor([i[0] for i in ids])


@t.inference_mode()
def capture_states(model, batches: list[dict]) -> tuple[t.Tensor, t.Tensor]:
    """Run the prompts once. Returns the state at every block input, `[prompt, layer, position, width]`, and the answer logits, on the CPU."""
    boundaries = block_list(model)
    states, logits = [], []
    for batch in batches:
        cache, handles = {}, []

        def make_hook(index):
            def hook(module, args):
                cache[index] = args[0].detach().cpu().clone()

            return hook

        try:
            for index, block in enumerate(boundaries):
                handles.append(block.register_forward_pre_hook(make_hook(index)))
            logits.append(model(**batch, use_cache=False).logits[:, -1].float().cpu())
        finally:
            for handle in handles:
                handle.remove()
        states.append(t.stack([cache[i] for i in range(len(boundaries))], 1))
    return t.cat(states), t.cat(logits)


def prepare(model, tokenizer, rows: list[dict]) -> SimpleNamespace:
    """Everything we need about a set of prompts: batches, states, answer logits, donors and the two names' tokens."""
    batches = encode_rows(tokenizer, rows)
    lengths = t.cat([b["attention_mask"].sum(1) for b in batches]).cpu()
    donors = t.tensor(donor_indices(rows))
    if not t.equal(lengths, lengths[donors]):
        raise ValueError(
            "A prompt and its donor must have the same number of tokens: use names that are one token each."
        )
    states, logits = capture_states(model, batches)
    return SimpleNamespace(
        rows=rows,
        batches=batches,
        states=states,
        logits=logits,
        donors=donors,
        original_ids=name_ids(tokenizer, rows, "original"),
        other_ids=name_ids(tokenizer, rows, "other"),
        group=np.array([r["group"] for r in rows]),
    )


def replace_hook(replacement: t.Tensor):
    """A forward pre-hook that puts `replacement` ([batch, width]) in place of the last position's input."""

    def hook(module, args):
        changed = args[0].clone()
        changed[:, -1] = replacement.to(changed)
        return (changed, *args[1:])

    return hook


@t.inference_mode()
def run_with_hook(model, batches: list[dict], layer: int, make_hook) -> t.Tensor:
    """Answer logits with `make_hook(start, stop)` registered on the input of block `layer`, for prompts start to stop of each batch."""
    block = block_list(model)[layer]
    logits, start = [], 0
    for batch in batches:
        stop = start + len(batch["input_ids"])
        handle = block.register_forward_pre_hook(make_hook(start, stop))
        try:
            logits.append(model(**batch, use_cache=False).logits[:, -1].float().cpu())
        finally:
            handle.remove()
        start = stop
    return t.cat(logits)


@t.inference_mode()
def state_after_hook(model, batches: list[dict], layer: int, make_hook, read_layer: int) -> t.Tensor:
    """The last position's state at the input of block `read_layer` (float64, on the CPU), while `make_hook` edits the input of block `layer`."""
    states = []

    def read(module, args):
        states.append(args[0][:, -1].double().cpu())

    reader = block_list(model)[read_layer].register_forward_pre_hook(read)
    try:
        run_with_hook(model, batches, layer, make_hook)
    finally:
        reader.remove()
    return t.cat(states)


# --- Small helpers for Part 3 ----------------------------------------------------------------------------------------------


def fit_cca_map(learner, x: t.Tensor, y: t.Tensor) -> t.Tensor:
    """The `[width, width]` matrix of your CCA transport: 32 principal components in each view, then 16 canonical pairs."""
    fit = learner.fit_cca(x, y, max_rank=CCA_INPUT_CAP)
    return learner.cca_difference_transport(
        t.eye(x.shape[1], dtype=x.dtype), fit, min(CCA_RANK, len(fit["correlations"]))
    )


def fit_maps(learner, x: t.Tensor, y: t.Tensor) -> dict[str, t.Tensor]:
    """Your four maps from `x` to `y` as matrices, and ridge fitted on wrongly paired rows. Training rows only."""
    eye = t.eye(x.shape[1], dtype=x.dtype)
    left, right = (
        learner.svd_whitener(x, max_rank=CCA_RANK)["basis"],
        learner.svd_whitener(y, max_rank=CCA_RANK)["basis"],
    )
    rigid = learner.fit_procrustes((x - x.mean(0)) @ left, (y - y.mean(0)) @ right)["rotation"]
    wrong_order = t.randperm(len(y), generator=t.Generator().manual_seed(910))
    return {
        "ridge": learner.fit_ridge_transport(x, y, RIDGE)["weights"],
        "cca": fit_cca_map(learner, x, y),
        "svcca": learner.cca_difference_transport(
            eye, learner.fit_cca(x, y, variance_fraction=SVCCA_VARIANCE)
        ),
        "procrustes": left @ rigid @ right.T,
        "ridge, wrong rows": learner.fit_ridge_transport(x, y[wrong_order], RIDGE)["weights"],
    }


def same_size_noise(edit: t.Tensor, seed: int) -> t.Tensor:
    """A random direction for every row, exactly as long as that row's edit."""
    noise = t.randn(edit.shape, generator=t.Generator().manual_seed(941 + seed), dtype=edit.dtype)
    return noise / noise.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)


def another_pair(rows: list[dict]) -> t.Tensor:
    """For each sentence, the index of the same sentence frame, in the same order, with a pair that shares no name with it."""
    lookup = {(r["group"], r["template"], r["pair"], r["order"]): i for i, r in enumerate(rows)}
    pairs = {
        group: 1 + max(r["pair"] for r in rows if r["group"] == group) for group in {r["group"] for r in rows}
    }
    return t.tensor(
        [lookup[r["group"], r["template"], (r["pair"] + 2) % pairs[r["group"]], r["order"]] for r in rows]
    )


def pair_interval(values: t.Tensor, rows: list[dict], draws: int = 2000) -> tuple[float, float]:
    """A 95% interval for the mean of `values`, from drawing name pairs with replacement (a pair's six sentences stay together)."""
    keys = [(r["group"], r["pair"]) for r in rows]
    means = np.array(
        [np.mean([float(v) for v, k in zip(values, keys) if k == key]) for key in dict.fromkeys(keys)]
    )
    picks = np.random.default_rng(0).integers(0, len(means), size=(draws, len(means)))
    low, high = np.quantile(means[picks].mean(1), [0.025, 0.975])
    return float(low), float(high)


# --- Tables and plots --------------------------------------------------------------------------------------------------------

MAP_LABELS = {
    "ridge": "Ridge map",
    "cca": "CCA map, 16 pairs",
    "svcca": "SVCCA map, 99% variance",
    "procrustes": "Procrustes map",
    "ridge, wrong rows": "Ridge, wrong rows",
}


def _color(name: str) -> str:
    keys = {
        "own": "own",
        "ridge, wrong": "shuffled",
        "random": "random",
        "another": "shuffled",
        "map from the name": "table",
        "name table": "table",
        "map": "ridge",
        "donor": "donor",
    }
    return COLORS.get(name) or COLORS[next((v for k, v in keys.items() if name.startswith(k)), "unchanged")]


def plot_maps(runs: dict, sizes: dict, prompts, learner) -> None:
    """Left: how long each map's edit is. Right: on how many sentences the other name then wins."""
    names = list(runs)
    wins = [len(prompts.rows) * learner.name_change_rate(runs[n], prompts.other_ids) for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True, sharey=True)
    for ax, values, label, form in (
        (axes[0], [sizes[n] for n in names], "Mean length of the edit at layer 10", "{:.1f}"),
        (axes[1], wins, f"Sentences where the other name wins (of {len(prompts.rows)})", "{:.0f}"),
    ):
        bars = ax.barh(range(len(names)), values, color=[_color(n) for n in names])
        ax.bar_label(bars, [form.format(v) for v in values], padding=3, fontsize=9)
        ax.set(xlabel=label, xlim=(0, 1.12 * max(values)))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), [MAP_LABELS.get(n, n[0].upper() + n[1:]) for n in names])
    axes[0].invert_yaxis()
    axes[1].axvline(wins[0], color=COLORS["unchanged"], linestyle="--", linewidth=1)
    fig.suptitle("Five maps carry the same difference from layer 6 to layer 10")
    plt.show()


def print_one_sentence(tokenizer, runs: dict, prompts, row: int = 0) -> None:
    """The probabilities of the two names, and GPT-2's best next word, for one sentence."""
    original, other = int(prompts.original_ids[row]), int(prompts.other_ids[row])
    print(prompts.rows[row]["prompt"], "...")
    for name, logits in runs.items():
        p = logits[row].softmax(-1)
        names = f"P({prompts.rows[row]['original']}) {float(p[original]):.2f}   P({prompts.rows[row]['other']}) {float(p[other]):.2f}"
        print(f"   {name:22} {names}   GPT-2 says{tokenizer.decode(int(p.argmax()))}")


def print_maps(runs: dict, sizes: dict, prompts, donor_logits: t.Tensor, learner) -> None:
    """One line per edit: its length, wins of the other name, wins gained and lost, name score, KL from the donor."""
    print(f"{'':25}{'length of edit':>15}{'other name wins':>17}{'gained, lost':>14}{'name score':>12}{'KL from donor at 10':>21}")
    before = prompts.logits.argmax(-1) == prompts.other_ids
    for name, logits in runs.items():
        now = logits.argmax(-1) == prompts.other_ids
        wins = round(len(now) * learner.name_change_rate(logits, prompts.other_ids))
        moved = f"+{int((now & ~before).sum())}, -{int((before & ~now).sum())}"
        score = float(learner.name_score(logits, prompts.other_ids, prompts.original_ids).mean())
        kl = float(learner.distribution_kl(donor_logits, logits).mean())
        print(f"   {name:22}{sizes[name]:>15.1f}{wins:>17}{moved:>14}{score:>12.2f}{kl:>21.2f}")


def print_sweep(sweep: list[dict], prompts) -> None:
    """Wins and the change of the name score for each source layer and carrier; an interval for GPT-2's own layers and for ridge."""
    carriers = [
        ("own", "GPT-2's own layers"),
        ("ridge", "ridge map"),
        ("cca", "CCA map"),
        ("random", "random"),
    ]
    print(f"{'source layer':<14}" + "".join(f"{label:>29}" for _, label in carriers))
    for source in sorted({r["source"] for r in sweep}):
        line = f"{source:<14}"
        for carrier, _ in carriers:
            row = next((r for r in sweep if r["source"] == source and r["carrier"] == carrier), None)
            if row is None:
                line += f"{'-':>29}"
                continue
            low, high = pair_interval(row["change"], prompts.rows)
            line += (
                f"{row['wins']:>5} wins {float(row['change'].mean()):+.2f} ({low:+.2f}, {high:+.2f})".rjust(
                    29
                )
                if carrier in ("own", "ridge")
                else f"{row['wins']:>5} wins {float(row['change'].mean()):+.2f}".rjust(29)
            )
        print(line)
    print("The second number is the mean change of the name score, with a 95% interval over name pairs.")


def plot_two_carriers(sweep: list[dict], prompts, learner) -> None:
    """The signature figure: the same difference, carried to layer 10 by GPT-2's own layers or by a fitted map."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    styles = {
        "own": ("GPT-2's own layers", "o-", 2.6),
        "ridge": ("Ridge map", "s-", 2.6),
        "cca": ("CCA map, 16 pairs", "^-", 1.4),
        "random": ("Random, as long as ridge's edit", ".:", 1.2),
    }
    unchanged = len(prompts.rows) * learner.name_change_rate(prompts.logits, prompts.other_ids)
    for carrier, (label, style, width) in styles.items():
        rows = sorted((r for r in sweep if r["carrier"] == carrier), key=lambda r: r["source"])
        x = [r["source"] for r in rows]
        axes[0].plot(x, [r["wins"] for r in rows], style, color=COLORS[carrier], linewidth=width, label=label)
        axes[1].plot(
            x,
            [float(r["change"].mean()) for r in rows],
            style,
            color=COLORS[carrier],
            linewidth=width,
            label=label,
        )
        if carrier in ("own", "ridge"):
            bounds = np.array([pair_interval(r["change"], prompts.rows) for r in rows])
            axes[1].fill_between(
                x, bounds[:, 0], bounds[:, 1], color=COLORS[carrier], alpha=0.18, linewidth=0
            )
    axes[0].axhline(unchanged, color=COLORS["unchanged"], linestyle="--", linewidth=1, label="No edit")
    axes[1].axhline(0, color=COLORS["unchanged"], linestyle="--", linewidth=1)
    axes[0].set(
        ylabel=f"Sentences where the other name wins (of {len(prompts.rows)})", ylim=(0, len(prompts.rows))
    )
    axes[1].set(ylabel="Change of the name score (logits)")
    for ax in axes:
        ax.set(xlabel="Source layer: where the difference is taken from", xticks=range(11))
        last = max((r for r in sweep if r["carrier"] == "own"), key=lambda r: r["source"])
        tip, text = (
            (last["wins"], last["wins"] + 28) if ax is axes[0] else (float(last["change"].mean()), 0.35)
        )
        ax.annotate(
            "donor at\nlayer 10",
            (last["source"], tip),
            xytext=(last["source"], text),
            ha="center",
            fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#333333"},
        )
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("One difference, two carriers: who brings it to layer 10?")
    plt.show()


def print_groups(runs: dict, prompts, learner) -> None:
    """For each group of sentences: which name wins how often, the two names' mean probabilities, the name score and the KL."""
    print(
        f"{'':28}{'wins:':>7}{'other':>7}{'original':>10}{'probability:':>16}{'other':>7}{'original':>10}{'name score':>13}{'KL from donor at 10':>21}"
    )
    for group in dict.fromkeys(prompts.group):
        mask = t.tensor(prompts.group == group)
        print(f"{group} ({int(mask.sum())} sentences)")
        for name, logits in runs.items():
            wins = int(mask.sum()) * learner.name_change_rate(logits[mask], prompts.other_ids[mask])
            original = int(mask.sum()) * learner.name_change_rate(logits[mask], prompts.original_ids[mask])
            score = float(
                learner.name_score(logits[mask], prompts.other_ids[mask], prompts.original_ids[mask]).mean()
            )
            kl = float(learner.distribution_kl(runs["donor at layer 10"][mask], logits[mask]).mean())
            index, probs = t.arange(int(mask.sum())), logits[mask].softmax(-1)
            p_other, p_original = (
                float(probs[index, ids[mask]].mean()) for ids in (prompts.other_ids, prompts.original_ids)
            )
            print(
                f"   {name:25}{'':>7}{wins:>7.0f}{original:>10.0f}{'':>16}{p_other:>7.2f}{p_original:>10.2f}{score:>+13.2f}{kl:>21.2f}"
            )


def plot_rivals(runs: dict, prompts, new_runs: dict, new_prompts, learner) -> None:
    """Left: every rival experiment on the 144 familiar-name sentences. Right: the map in each group of sentences."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True)
    names = list(runs)
    wins = [len(prompts.rows) * learner.name_change_rate(runs[n], prompts.other_ids) for n in names]
    bars = axes[0].barh(range(len(names)), wins, color=[_color(n) for n in names])
    axes[0].bar_label(bars, [f"{w:.0f}" for w in wins], padding=3, fontsize=9)
    axes[0].axvline(wins[0], color=COLORS["unchanged"], linestyle="--", linewidth=1)
    axes[0].set_yticks(range(len(names)), [n[0].upper() + n[1:] for n in names])
    axes[0].invert_yaxis()
    axes[0].set(
        xlabel=f"Sentences where the other name wins (of {len(prompts.rows)})",
        title="Source layer 6, familiar names",
    )
    axes[0].grid(axis="y", visible=False)
    groups = [
        ("familiar pairs", runs, prompts),
        ("new pairs", runs, prompts),
        ("new names", new_runs, new_prompts),
    ]
    shown = ["unchanged", "own layers", "map", "donor at layer 10"]
    for i, name in enumerate(shown):
        shares = []
        for group, group_runs, group_prompts in groups:
            mask = t.tensor(group_prompts.group == group)
            shares.append(
                100 * learner.name_change_rate(group_runs[name][mask], group_prompts.other_ids[mask])
            )
        axes[1].bar(
            np.arange(3) + (i - 1.5) * 0.2,
            shares,
            width=0.19,
            color=_color(name),
            label=name[0].upper() + name[1:],
        )
    axes[1].set_xticks(range(3), [f"{g}\n({int((p.group == g).sum())} sentences)" for g, _, p in groups])
    axes[1].set(
        ylabel="Sentences where the other name wins (%)",
        ylim=(0, 100),
        title="The same ridge map, one group at a time",
    )
    axes[1].legend(fontsize=9)
    plt.show()


def plot_play(tokenizer, runs: dict, prompts, title: str) -> None:
    """Probabilities of the two names and of each condition's top tokens, for one sentence."""
    names = [int(prompts.original_ids[0]), int(prompts.other_ids[0])]
    top = [int(i) for logits in runs.values() for i in logits[0].topk(3).indices]
    chosen = list(dict.fromkeys(names + top))
    fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    for i, (label, logits) in enumerate(runs.items()):
        ax.bar(
            np.arange(len(chosen)) + (i - 1.5) * 0.2,
            logits[0].softmax(-1)[chosen].tolist(),
            width=0.19,
            label=label[0].upper() + label[1:],
            color=_color(label),
        )
    ax.set_xticks(range(len(chosen)), [repr(tokenizer.decode(i)) for i in chosen], rotation=25, ha="right")
    ax.set(
        ylabel="Probability", xlabel="Next token (the original name first, then the other name)", title=title
    )
    ax.legend(fontsize=9)
    plt.show()


# --- Bonus: two models, no pairing -----------------------------------------------------------------------------------------


@t.inference_mode()
def sentence_states(
    model_id: str, revision: str, sentences: list[str], layer: int, batch_size: int = 100
) -> t.Tensor:
    """Each sentence's residual state at the output of block `layer`, averaged over its tokens (the first token excluded)."""
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(model_id, revision=revision, dtype=t.float32).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pooled = []
    for start in range(0, len(sentences), batch_size):
        batch = tokenizer(sentences[start : start + batch_size], return_tensors="pt", padding=True)
        hidden = model(**batch, output_hidden_states=True).hidden_states[layer]
        mask = batch["attention_mask"].clone().float()
        mask[:, 0] = 0  # the first token of a GPT-style model holds a huge, content-free state
        pooled.append((hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))
    return t.cat(pooled).double()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict) -> None:
    """One panel per quiz question: the runs that make the key."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2), constrained_layout=True)
    panels = [
        (q1, "Q1: correlations above 0.99 (median of 5 seeds)", "Count (of 16)", COLORS["cca"], "{:.0f}"),
        (
            q2,
            "Q2: ridge map from layer 6 to layer ...",
            "Change of the name score",
            COLORS["ridge"],
            "{:+.2f}",
        ),
        (q3, "Q3: three ridge penalties", "Change of the name score", COLORS["ridge"], "{:+.2f}"),
        (q4, "Q4: new names", "Change of the name score", COLORS["table"], "{:+.2f}"),
        (q5, "Q5: the answer in second place", "Change of the name score", COLORS["ridge"], "{:+.2f}"),
    ]
    for ax, (values, title, label, color, form) in zip(axes, panels):
        bars = ax.bar(range(len(values)), list(values.values()), color=color)
        ax.bar_label(bars, [form.format(v) for v in values.values()], padding=2, fontsize=9)
        ax.set_xticks(
            range(len(values)),
            [k.replace(" map", "\nmap").replace(" at ", "\nat ") for k in values],
            fontsize=10,
        )
        ax.set(title=title, ylabel=label)
        ax.margins(y=0.15)
        ax.grid(axis="x", visible=False)
    plt.show()
