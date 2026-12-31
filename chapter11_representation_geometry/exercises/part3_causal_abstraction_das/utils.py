"""Data, the exact two-variable model, and evaluation helpers for 11.3.

The GPT-2 plumbing (capturing block inputs, the full-forward intervention oracle and the
weight digest) lives in `das_native.py` and `run_native_development.py`, which 11.4 also uses.
"""

from __future__ import annotations

import itertools

import torch as t

# ---------------------------------------------------------------------------------------------
# The exact model: a used routing feature R, a side feature S, and an unused copy of R
# ---------------------------------------------------------------------------------------------


def make_organism(width: int = 8, seed: int = 17) -> dict:
    """A random rotation hides [2R-1, 2S-1, 2R-1, nuisance...]; the readout uses the first two."""
    if width < 3:
        raise ValueError("The organism needs two causal variables and one unused copy.")
    generator = t.Generator().manual_seed(seed)
    rotation = t.linalg.qr(t.randn(width, width, dtype=t.float64, generator=generator)).Q
    classes = t.tensor(list(itertools.product((-1, 1), repeat=2)), dtype=t.float64)
    return {"rotation": rotation, "readout": 2.0 * rotation[:, :2] @ classes.T}


def organism_pairs(organism: dict, repeats: int, seed: int, copy_direction: t.Tensor | None = None) -> dict:
    """All 16 base/source variable pairs, each with fresh independent nuisances.

    `copy_direction` (default: the rotation's third column) is the neural direction that carries the
    extra copy of R. The readout ignores the default direction. A direction that overlaps the used
    feature does reach the readout, through that overlap.
    """
    variables = t.tensor(list(itertools.product((0, 1), repeat=2)))
    base_variables = variables.repeat_interleave(4, 0).repeat(repeats, 1)
    source_variables = variables.repeat(4, 1).repeat(repeats, 1)
    generator = t.Generator().manual_seed(seed)
    rotation = organism["rotation"]
    directions = rotation.clone()
    if copy_direction is not None:
        directions[:, 2] = copy_direction

    def encode(values):
        latent = t.randn(len(values), rotation.shape[0], dtype=t.float64, generator=generator)
        latent[:, :2] = 2 * values - 1
        latent[:, 2] = latent[:, 0]  # A second copy of R, written along directions[:, 2].
        return latent @ directions.T

    return {
        "base": encode(base_variables),
        "source": encode(source_variables),
        "base_variables": base_variables,
        "source_variables": source_variables,
    }


# ---------------------------------------------------------------------------------------------
# The GPT-2 name-role task
# ---------------------------------------------------------------------------------------------

MODEL_ID = "gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
NAMES = tuple(
    "Mary John Tom James Sarah Daniel David Emily Michael Robert Lisa Alice Anne Paul Mark Susan".split()
)
TEMPLATES = {
    "train": (
        "When {a} and {b} went to the store, {repeat} gave a book to",
        "After {a} and {b} visited the park, {repeat} handed a drink to",
        "{a} and {b} were at the office. {repeat} gave a letter to",
    ),
    "development": (
        "While {a} and {b} were at the school, {repeat} gave a pen to",
        "When {a} and {b} arrived at the station, {repeat} handed a ticket to",
    ),
    "final": (
        "After {a} and {b} entered the museum, {repeat} gave a map to",
        "{a} and {b} met at the restaurant. {repeat} handed a menu to",
        "When {a} and {b} visited the beach, {repeat} gave a towel to",
    ),
}
FINAL_NAME_ORDER = (0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15)

# The recipe the development search selects; the final evaluation uses it unchanged.
FINAL_LAYER, FINAL_POSITION, FINAL_RANK = 9, "end", 8
FINAL_STEPS, FINAL_SEEDS = 240, (0, 1, 2)
RANDOM_SEEDS = tuple(range(700, 732))


def prompt_rows(split: str) -> list[dict]:
    """72 train, 48 development, or 96 final prompts, without model filtering.

    The final split uses new templates, and pairs the 12 training names differently with 4 new names.
    """
    if split not in TEMPLATES:
        raise ValueError("Choose train, development or final.")
    order = FINAL_NAME_ORDER if split == "final" else tuple(range(12))
    pairs = [(NAMES[order[i]], NAMES[order[i + 1]]) for i in range(0, len(order), 2)]
    rows = []
    for template_id, template in enumerate(TEMPLATES[split]):
        for pair_id, pair in enumerate(pairs):
            for orientation in (0, 1):
                a, b = pair if orientation == 0 else pair[::-1]
                for role in (0, 1):
                    repeat = (a, b)[role]
                    prompt = template.format(a=a, b=b, repeat=repeat)
                    start = prompt.rindex(repeat)
                    rows.append(
                        dict(
                            id=f"{split}/t{template_id}/p{pair_id}/o{orientation}/r{role}",
                            split=split,
                            template=template_id,
                            pair=pair_id,
                            orientation=orientation,
                            a=a,
                            b=b,
                            role=role,
                            answer=(a, b)[1 - role],
                            prompt=prompt,
                            span=[start, start + len(repeat)],
                            names_seen_in_training=a in NAMES[:12] and b in NAMES[:12],
                        )
                    )
    return rows


def interchange_pairs(rows: list[dict]) -> list[dict]:
    """Four interventions per base: same/cross-name donor x source role 0/1.

    Cross-name donors are the next disjoint name pair, with the same template and orientation. The
    same-name, same-role case is an exact identity control. The explicit counterfactual prompt (the
    base's names with the source's role) is also in the row set.
    """
    lookup = {(r["template"], r["pair"], r["orientation"], r["role"]): i for i, r in enumerate(rows)}
    if len(lookup) != len(rows):
        raise ValueError("The prompt identifiers must be unique.")
    count = len({r["pair"] for r in rows})
    pairs = []
    for base, row in enumerate(rows):
        for cross_name in (False, True):
            source_pair = (row["pair"] + int(cross_name)) % count
            for source_role in (0, 1):
                source = lookup[row["template"], source_pair, row["orientation"], source_role]
                counterfactual = lookup[row["template"], row["pair"], row["orientation"], source_role]
                pairs.append(
                    dict(
                        id=f"{row['id']}/cross{int(cross_name)}/sourceR{source_role}",
                        base=base,
                        source=source,
                        counterfactual=counterfactual,
                        target=(row["a"], row["b"])[1 - source_role],
                        changed_role=source_role != row["role"],
                        cross_name=cross_name,
                    )
                )
    return pairs


def name_token_ids(tokenizer, rows=None) -> dict[str, int]:
    """Every name must be exactly one space-prefixed GPT-2 token."""
    encoded = {name: tokenizer.encode(" " + name, add_special_tokens=False) for name in NAMES}
    if any(len(value) != 1 for value in encoded.values()):
        raise ValueError("Every prescribed name must be exactly one space-prefixed token.")
    return {name: value[0] for name, value in encoded.items()}


def native_metrics(logits, pairs, rows, names, native_logits) -> dict:
    """Interchange accuracy on each subgroup of pairs, plus answer probabilities.

    `cross_changed` (donor with different names and the other role) is the primary subgroup.
    `both_native_correct_cross_changed` keeps only pairs where GPT-2 answers both the base prompt and
    the explicit counterfactual prompt correctly; `native_wrong_cross_changed` is the rest.
    """
    logits, native_logits = logits.cpu(), native_logits.cpu()
    targets = t.tensor([names[p["target"]] for p in pairs])
    base = t.tensor([p["base"] for p in pairs])
    source = t.tensor([p["source"] for p in pairs])
    cf = t.tensor([p["counterfactual"] for p in pairs])
    native_correct = native_logits.argmax(-1).eq(t.tensor([names[r["answer"]] for r in rows]))
    changed = t.tensor([p["changed_role"] for p in pairs])
    cross = t.tensor([p["cross_name"] for p in pairs])
    both_correct = native_correct[base] & native_correct[cf]
    predictions = logits.argmax(-1)
    result = {}
    for name, mask in {
        "all": t.ones(len(pairs), dtype=t.bool),
        "changed": changed,
        "cross_changed": cross & changed,
        "cross_unchanged": cross & ~changed,
        "same_changed": ~cross & changed,
        "both_native_correct_cross_changed": both_correct & cross & changed,
        "native_wrong_cross_changed": ~both_correct & cross & changed,
    }.items():
        n = int(mask.sum())
        iia = float((predictions[mask] == targets[mask]).double().mean()) if n else float("nan")
        result[name] = dict(n=n, iia=iia)
    probabilities = logits.softmax(-1)
    target_probability = probabilities[t.arange(len(pairs)), targets]
    result["target_probability"] = float(target_probability.mean())
    result["cross_changed_target_probability"] = float(target_probability[cross & changed].mean())
    donor_answers = t.tensor([names[rows[i]["answer"]] for i in source])
    result["cross_donor_answer_probability"] = float(
        probabilities[t.arange(len(pairs)), donor_answers][cross].mean()
    )
    result["native_prompt_accuracy"] = float(native_correct.float().mean())
    return result


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------


def plot_who_answers(counts: dict[str, t.Tensor]) -> None:
    """One panel per kind of source: whose name GPT-2 says after the copy, at each depth."""
    import matplotlib.pyplot as plt

    labels = ["the base's answer (Mary)", "the base's other name (John)", "the source's answer (James)", "something else"]
    colors = ["#487d9b", "#bf4c28", "#e3a93c", "#d5dbe1"]
    fig, axes = plt.subplots(1, len(counts), figsize=(12, 4.2), sharey=True, constrained_layout=True)
    for ax, (title, table) in zip(axes, counts.items()):
        bottom = t.zeros(len(table))
        for column, (label, color) in enumerate(zip(labels, colors)):
            height = table[:, column].float()
            ax.bar(range(len(table)), height, bottom=bottom, color=color, width=0.92, label=label)
            for depth, value in enumerate(height.tolist()):
                if value >= 4:
                    ax.text(depth, float(bottom[depth]) + value / 2, f"{value:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if column < 2 else "#182c3a")
            bottom = bottom + height
        ax.grid(False)
        ax.set(title=title, xlabel="Vector copied at the input of block", xticks=range(len(table)))
    axes[0].set_ylabel(f"Pairs (of {int(table.sum(1)[0])})")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Whose name does GPT-2 say?")
    plt.show()
