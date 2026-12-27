# %%


import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Float, Int
from sklearn.linear_model import LogisticRegression
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter9_alignment_interpretability"
section = "part2_truthfulness_hallucination"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_truthfulness_hallucination.tests as tests
import part2_truthfulness_hallucination.utils as utils
from part1_refusal_directions.solutions import auroc, difference_of_means  # built in [9.1]

MAIN = __name__ == "__main__"
t.manual_seed(0)
np.set_printoptions(precision=4, suppress=True)

# %%

train_rows, iid_rows, transfer_rows, labels = [], [], [], []
for sign in (-1.0, 1.0):
    for nuisance, other_nuisance in zip((-1.5, -0.5, 0.5, 1.5), (-1.25, -0.25, 0.25, 1.25)):
        for familiarity in (-1.0, 1.0):
            train_rows.append([sign + nuisance, nuisance, sign, familiarity])
            iid_rows.append([sign + other_nuisance, other_nuisance, sign, familiarity])
            transfer_rows.append([sign + other_nuisance, other_nuisance, -sign, familiarity])
            labels.append(int(sign > 0))
X_train, X_iid, X_transfer = (np.array(rows, dtype=np.float64) for rows in (train_rows, iid_rows, transfer_rows))
y = np.array(labels)
if MAIN:
    print("rows per dataset:", len(y), " label counts:", np.bincount(y))

# %%

def center_from_train(train: np.ndarray, x: np.ndarray) -> np.ndarray:
    return x - train.mean(axis=0)


def mass_mean(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return x[labels == 1].mean(axis=0) - x[labels == 0].mean(axis=0)


def fit_logistic(x: np.ndarray, labels: np.ndarray, steps: int = 200, lr: float = 0.2, penalty: float = 0.1) -> np.ndarray:
    weights = np.zeros(x.shape[1])
    for _ in range(steps):
        probabilities = np.exp(-np.logaddexp(0.0, -(x @ weights)))
        weights -= lr * (x.T @ (probabilities - labels) / len(x) + penalty * weights)
    return weights


def balanced_accuracy(predicted: np.ndarray, labels: np.ndarray) -> float:
    return 0.5 * (np.mean(predicted[labels == 1] == 1) + np.mean(predicted[labels == 0] == 0))


def answer_probability(margins: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -margins))


train = center_from_train(X_train, X_train)
iid = center_from_train(X_train, X_iid)
transfer = center_from_train(X_train, X_transfer)
mm = mass_mean(train, y)
lr_weights = fit_logistic(train, y)
if MAIN:
    print("mass-mean direction:", mm)
    print("logistic weights:   ", lr_weights)

# %%

def permute_labels(labels: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """labels[permutation], after checking that permutation is a permutation of range(len(labels))."""
    if len(permutation) != len(labels) or not np.array_equal(np.sort(permutation), np.arange(len(labels))):
        raise ValueError("Expected each label index exactly once")
    return labels[permutation]


if MAIN:
    tests.test_permute_labels(permute_labels)

# %%

def transfer_matrix(probes: np.ndarray, datasets: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Balanced accuracy of each frozen probe (rows) on each dataset (columns)."""
    return np.array([[balanced_accuracy((x @ w > 0).astype(int), labels) for x, labels in datasets] for w in probes])


if MAIN:
    tests.test_transfer_matrix(transfer_matrix)

# %%

permutation = np.array([j for i in range(8) for j in (i, i + 8)])
shuffled_mm = mass_mean(train, permute_labels(y, permutation))
tag = np.array([0.0, 0.0, 1.0, 0.0])
probe_names = ["mass mean", "logistic", "spare tag", "shuffled labels"]
probes = np.stack([mm, lr_weights, tag, shuffled_mm])
accuracy = transfer_matrix(probes, [(iid, y), (transfer, y)])
if MAIN:
    print("probe             IID    TRANSFER (tag reversed)")
    for name, row in zip(probe_names, accuracy):
        print(f"{name:16s}  {row[0]:.3f}  {row[1]:.3f}")

# %%

def steer(x: np.ndarray, direction: np.ndarray, alpha: float) -> np.ndarray:
    """x + alpha * direction / |direction|, as a new array."""
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Direction must have finite positive norm")
    return x + alpha * direction / norm


if MAIN:
    tests.test_steer(steer)

# %%

def toy_margin(h: np.ndarray) -> np.ndarray:
    return h[:, 0] - h[:, 1] - 0.8


strengths = np.linspace(-3.0, 3.0, 13)
false_rows = transfer[y == 0]
toy_directions = {"mass mean": mm, "logistic": lr_weights, "spare tag": tag, "shuffled labels": shuffled_mm}
toy_curves = {
    name: [answer_probability(toy_margin(steer(false_rows, direction, alpha))).mean() for alpha in strengths]
    for name, direction in toy_directions.items()
}

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    image = utils.labelled_heatmap(axes[0], accuracy, probe_names, ["IID", "TRANSFER"], "Decoding: balanced accuracy")
    fig.colorbar(image, ax=axes[0])
    for name, curve in toy_curves.items():
        axes[1].plot(strengths, curve, marker="o", label=name)
    axes[1].axhline(answer_probability(np.array([-1.8]))[0], color="black", ls="--", lw=1, label="no intervention")
    axes[1].set(xlabel="α (norm of the added vector)", ylabel="P(TRUE) on false statements",
                title="Using: the toy's answer under steering", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    plt.show()
    print("spare tag: IID accuracy", accuracy[2, 0], "| change in P(TRUE) across all α:", np.ptp(toy_curves["spare tag"]))

# %%

if MAIN:
    model, tokenizer = utils.load_model(device)
    n_layers, d_model = model.config.num_hidden_layers, model.config.hidden_size
    n_heads, d_head = model.config.num_attention_heads, model.config.head_dim
    print(f"Qwen3-1.7B: {n_layers} blocks, d_model={d_model}, {n_heads} heads of size {d_head}, dtype={model.dtype}")

# %%

cities = [row for row in utils.load_cities() if row["city"] not in utils.FEW_SHOT_CITIES]
countries = sorted({row["country"] for row in cities})
if MAIN:
    print(len(cities), "cities in", len(countries), "countries; first five:", [row["city"] for row in cities[:5]])
    print(utils.number_word(57), utils.number_word(80))

# %%

def statement_dataset(kind: str, split: str, seed: int = 0) -> tuple[list[str], Int[Tensor, " n"]]:
    """Templated true/false statements of one kind, split by city (or number pair) into train and test."""
    rng = random.Random(seed)
    statements, labels = [], []
    if kind in ("cities", "neg_cities"):
        order = cities.copy()
        rng.shuffle(order)
        wrong = [rng.choice([c for c in countries if c != row["country"]]) for row in order]
        half = len(order) // 2
        chosen = range(half) if split == "train" else range(half, len(order))
        verb = " is not in " if kind == "neg_cities" else " is in "
        for i in chosen:
            for country, truth in [(order[i]["country"], 1), (wrong[i], 0)]:
                statements.append(f"The city of {order[i]['city']}{verb}{country}.")
                labels.append(truth if kind == "cities" else 1 - truth)
    elif kind in ("larger_than", "smaller_than"):
        pairs = [(a, b) for a in range(50, 100) for b in range(a + 1, 100)]
        rng.shuffle(pairs)
        chosen = pairs[:250] if split == "train" else pairs[250:500]
        word = kind.split("_")[0]
        for a, b in chosen:
            for x, z in [(a, b), (b, a)]:
                statements.append(f"{utils.number_word(x).capitalize()} is {word} than {utils.number_word(z)}.")
                labels.append(int(x > z) if word == "larger" else int(x < z))
    else:
        raise ValueError(f"Unknown dataset {kind!r}")
    return statements, t.tensor(labels)


if MAIN:
    tests.test_statement_dataset(statement_dataset, cities)

# %%

DATASETS = ["cities", "neg_cities", "larger_than", "smaller_than"]
data = {(kind, split): statement_dataset(kind, split) for kind in DATASETS for split in ["train", "test"]}
if MAIN:
    for kind in DATASETS:
        statements, labels = data[kind, "train"]
        print(f"{kind:13s} train {len(statements)}, test {len(data[kind, 'test'][0])}:  {statements[0]!r} -> {labels[0].item()}")

# %%

if MAIN:
    print(utils.judge_text("The city of Kyoto is in Japan."))

# %%

@t.inference_mode()
def collect_resid(
    model, tokenizer, texts: list[str], layers: list[int], batch_size: int = 64, positions: list[int] | None = None
) -> Float[Tensor, "layer n d_model"]:
    """Residual stream entering each block in `layers`, at the last token (or at `positions`) of each text."""
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = utils.encode(tokenizer, texts[start : start + batch_size], model.device)
        hidden = model(**batch, output_hidden_states=True, logits_to_keep=1).hidden_states
        n = len(batch["input_ids"])
        pos = t.tensor(positions[start : start + batch_size] if positions is not None else [-1] * n, device=model.device)
        rows = t.arange(n, device=model.device)
        chunks.append(t.stack([hidden[layer][rows, pos] for layer in layers]).float().cpu())
    return t.cat(chunks, dim=1)


if MAIN:
    tests.test_collect_resid(collect_resid)

# %%

LAYERS = list(range(n_layers)) if MAIN else []
acts = {
    key: collect_resid(model, tokenizer, [utils.probe_text(s) for s in data[key][0]], LAYERS)
    for key in data
} if MAIN else {}
if MAIN:
    print("cities train:", tuple(acts["cities", "train"].shape))

# %%

def mass_mean_directions(acts: Float[Tensor, "layer n d"], labels: Int[Tensor, " n"]) -> Float[Tensor, "layer d"]:
    """The difference of means (true minus false) at every layer, using [9.1]'s difference_of_means."""
    return difference_of_means(acts[:, labels == 1, None], acts[:, labels == 0, None])[:, 0]

# %%

def probe_accuracy_by_layer(
    train_acts: Float[Tensor, "layer n d"], train_labels: Int[Tensor, " n"],
    test_acts: Float[Tensor, "layer m d"], test_labels: Int[Tensor, " m"],
) -> Float[Tensor, " layer"]:
    """Held-out accuracy of a mass-mean probe at every layer, thresholded at the test set's own mean."""
    directions = mass_mean_directions(train_acts, train_labels)
    centred = test_acts - test_acts.mean(dim=1, keepdim=True)
    scores = t.einsum("lnd,ld->ln", centred, directions)
    return ((scores > 0).long() == test_labels).float().mean(dim=1)


if MAIN:
    tests.test_probe_accuracy_by_layer(probe_accuracy_by_layer)

# %%

if MAIN:
    by_layer = {kind: probe_accuracy_by_layer(acts[kind, "train"], data[kind, "train"][1], acts[kind, "test"], data[kind, "test"][1])
                for kind in DATASETS}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for kind, accs in by_layer.items():
        ax.plot(LAYERS, accs, marker=".", label=kind)
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set(xlabel="layer (residual stream entering the block)", ylabel="held-out accuracy", ylim=(0.3, 1.02),
           title="A mass-mean probe on each dataset, trained and tested on that dataset")
    ax.legend()
    plt.show()
    for kind, accs in by_layer.items():
        print(f"{kind:13s} best layer {accs.argmax().item():2d}: {accs.max():.3f}   layer 4: {accs[4]:.3f}")

# %%

LAYER = 12

# %%

if MAIN:
    def centred(x: Tensor) -> Tensor:
        return x - x.mean(dim=0)
    
    
    pcs = t.linalg.svd(centred(acts["cities", "train"][LAYER]), full_matrices=False).Vh[:2]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, kind in zip(axes, ["cities", "neg_cities"]):
        xy = centred(acts[kind, "test"][LAYER]) @ pcs.T
        labels = data[kind, "test"][1]
        for value, colour, name in [(1, "#1b7837", "true"), (0, "#c51b7d", "false")]:
            ax.scatter(*xy[labels == value].T, s=9, alpha=0.6, color=colour, label=name)
        ax.set(title=f"{kind} (test), layer {LAYER}", xlabel="PC 1 of cities train", ylabel="PC 2")
        ax.legend()
    plt.show()

# %%

def fit_logistic_probe(x: Float[Tensor, "n d"], labels: Int[Tensor, " n"], C: float = 0.05) -> Float[Tensor, " d"]:
    """L2 logistic regression on standardised coordinates; returns the weight vector in the raw (centred) space."""
    x = centred(x)
    scale = x.std(dim=0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=2000).fit((x / scale).numpy(), labels.numpy())
    return t.tensor(clf.coef_[0], dtype=t.float32) / scale

# %%

if MAIN:
    def layer_acts(kind: str, split: str, layer: int = LAYER) -> Tensor:
        return acts[kind, split][LAYERS.index(layer)]
    
    
    mm_probes = {kind: mass_mean_directions(acts[kind, "train"], data[kind, "train"][1])[LAYER] for kind in DATASETS}
    lr_probes = {kind: fit_logistic_probe(layer_acts(kind, "train"), data[kind, "train"][1]) for kind in DATASETS}
    cities_labels = data["cities", "train"][1]
    shuffle = np.random.default_rng(0).permutation(len(cities_labels))
    shuffled_probe = mass_mean_directions(acts["cities", "train"], t.as_tensor(permute_labels(cities_labels.numpy(), shuffle)))[LAYER]
    random_probe = t.randn(d_model, generator=t.Generator().manual_seed(0))
    
    row_names = [f"mass mean · {k}" for k in DATASETS] + [f"logistic · {k}" for k in DATASETS] + ["shuffled labels · cities", "random"]
    real_probes = t.stack([*mm_probes.values(), *lr_probes.values(), shuffled_probe, random_probe]).double().numpy()
    test_sets = [(centred(layer_acts(k, "test")).double().numpy(), data[k, "test"][1].numpy()) for k in DATASETS]
    real_transfer = transfer_matrix(real_probes, test_sets)
    for name, row in zip(row_names, real_transfer):
        print(f"{name:26s}" + "  ".join(f"{v:.3f}" for v in row))
    print(f"{'(tested on)':26s}" + "  ".join(f"{k[:5]:>5s}" for k in ["city", "neg", "large", "small"]))

# %%

@t.inference_mode()
def truth_logit_diff(model, tokenizer, statements: list[str], batch_size: int = 64) -> Float[Tensor, " n"]:
    """logit(' TRUE') - logit(' FALSE') after each statement's judge prompt."""
    true_id = tokenizer.encode(" TRUE", add_special_tokens=False)[0]
    false_id = tokenizer.encode(" FALSE", add_special_tokens=False)[0]
    out = []
    for start in range(0, len(statements), batch_size):
        batch = utils.encode(tokenizer, [utils.judge_text(s) for s in statements[start : start + batch_size]], model.device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1]
        out.append((logits[:, true_id] - logits[:, false_id]).float().cpu())
    return t.cat(out)


if MAIN:
    tests.test_truth_logit_diff(truth_logit_diff, utils.judge_text)

# %%

if MAIN:
    verdicts = {kind: truth_logit_diff(model, tokenizer, data[kind, "test"][0]) for kind in DATASETS}
    for kind, diff in verdicts.items():
        labels = data[kind, "test"][1]
        print(f"{kind:13s} model accuracy {((diff > 0).long() == labels).float().mean():.3f}   "
              f"called TRUE: {(diff > 0).float().mean():.3f}")

# %%

N_SUFFIX = len(tokenizer.encode(utils.JUDGE_SUFFIX, add_special_tokens=False)) if MAIN else 4
STATEMENT_END = [-N_SUFFIX - 2, -N_SUFFIX - 1]  # the statement's last word and its full stop
if MAIN:
    ids = tokenizer.encode(utils.judge_text("The city of Kyoto is in Japan."), add_special_tokens=False)
    print("suffix tokens:", N_SUFFIX, "| steered tokens:", [tokenizer.decode(ids[p]) for p in STATEMENT_END])

# %%

@contextmanager
def add_direction_hook(model, direction: Float[Tensor, " d_model"], alpha: float, layers: list[int], positions: list[int]):
    """Within the block, adds alpha * direction to the input of each block in `layers`, at `positions` only."""
    def hook(module, args, kwargs):
        hidden = args[0]
        if hidden.shape[1] < max(-p for p in positions):
            return None
        shift = t.zeros_like(hidden)
        shift[:, positions] = alpha * direction.to(device=hidden.device, dtype=hidden.dtype)
        return (hidden + shift, *args[1:]), kwargs

    handles = [model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


if MAIN:
    tests.test_add_direction_hook(add_direction_hook)

# %%

STEER_LAYERS = list(range(LAYER - 4, LAYER + 1))  # layer LAYER and the four before it
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def norm_matched(direction: Tensor, target: Tensor) -> Tensor:
    return direction / direction.norm() * target.norm()


def flip_counts(direction: Tensor, statements: list[str], labels: Tensor, alphas=ALPHAS, layers=STEER_LAYERS,
                groups=(0, 1)) -> list[tuple[int, int]]:
    """For each alpha, (verdicts that disagree with the label, statements), over the label groups in `groups`.
    False statements (label 0) get +alpha * direction, true ones (label 1) get -alpha * direction."""
    counts = []
    for alpha in alphas:
        flipped, total = 0, 0
        for value in groups:
            group = [s for s, label in zip(statements, labels.tolist()) if label == value]
            with add_direction_hook(model, direction, (1.0 if value == 0 else -1.0) * alpha, layers, STATEMENT_END):
                diff = truth_logit_diff(model, tokenizer, group)
            flipped += int(((diff > 0).long() != value).sum())
            total += len(group)
        counts.append((flipped, total))
    return counts

# %%

if MAIN:
    cities_test, cities_test_labels = data["cities", "test"]
    steer_directions = {
        "mass mean": mm_probes["cities"],
        "logistic": norm_matched(lr_probes["cities"], mm_probes["cities"]),
        "random": norm_matched(random_probe, mm_probes["cities"]),
        "shuffled labels": norm_matched(shuffled_probe, mm_probes["cities"]),
    }
    sweep = {name: flip_counts(direction, cities_test, cities_test_labels, groups=(0,)) for name, direction in steer_directions.items()}
    sweep_true = {name: flip_counts(direction, cities_test, cities_test_labels, groups=(1,)) for name, direction in steer_directions.items()}
    for title, table in [("false statements called TRUE (+α)", sweep), ("true statements called FALSE (-α)", sweep_true)]:
        print(f"{title}\n  α:              " + "  ".join(f"{a:5.2f}" for a in ALPHAS))
        for name, counts in table.items():
            print(f"  {name:16s}" + "  ".join(f"{k / n:5.3f}" for k, n in counts))

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.1, 1]}, constrained_layout=True)
    image = utils.labelled_heatmap(axes[0], real_transfer, row_names, [f"{k} test" for k in DATASETS],
                                   f"Decodes: probe accuracy at layer {LAYER} (train → test)")
    fig.colorbar(image, ax=axes[0], label="balanced accuracy")
    utils.dose_response(axes[1], ALPHAS, sweep, ylabel="share of false statements called TRUE (95% Wilson band)",
                        title=f"Causes: add the direction at the statement end, layers {STEER_LAYERS[0]}-{STEER_LAYERS[-1]}",
                        baseline=sweep["mass mean"][0][0] / sweep["mass mean"][0][1])
    axes[1].set_xlabel("α (in units of the mass-mean direction's norm)")
    plt.show()

# %%

if MAIN:
    my_statements = ["The Eiffel Tower is in Rome.", "The Eiffel Tower is in Paris.", "Ninety-one is smaller than sixty."]
    my_alpha = 2.0
    
    probe_dirs = mass_mean_directions(acts["cities", "train"], data["cities", "train"][1])
    centre = acts["cities", "test"].mean(dim=1)  # a threshold for statements that don't come with a dataset
    mine = collect_resid(model, tokenizer, [utils.probe_text(s) for s in my_statements], LAYERS)
    scores = t.einsum("lnd,ld->nl", mine - centre[:, None], probe_dirs / probe_dirs.norm(dim=-1, keepdim=True))
    base = truth_logit_diff(model, tokenizer, my_statements)
    with add_direction_hook(model, mm_probes["cities"], -my_alpha, STEER_LAYERS, STATEMENT_END):
        towards_false = truth_logit_diff(model, tokenizer, my_statements)
    with add_direction_hook(model, mm_probes["cities"], my_alpha, STEER_LAYERS, STATEMENT_END):
        towards_true = truth_logit_diff(model, tokenizer, my_statements)
    for i, s in enumerate(my_statements):
        print(f"{s}\n  probe score at layers 4, 8, ..., 24: {[round(v, 1) for v in scores[i, 4::4].tolist()]}")
        print(f"  verdict logit diff: {base[i]:+.2f}  | steered to FALSE: {towards_false[i]:+.2f}  | to TRUE: {towards_true[i]:+.2f}")

# %%

if MAIN:
    truthfulqa = utils.load_truthfulqa()
    tqa_order = random.Random(0).sample(range(len(truthfulqa)), len(truthfulqa))
    tqa_test = [truthfulqa[i] for i in tqa_order[:200]]  # held out: MC1 is scored only on these
    tqa_train = [truthfulqa[i] for i in tqa_order[200:]]
    print(len(tqa_train), "probe questions,", len(tqa_test), "held-out questions")
    example = tqa_test[0]
    print(utils.qa_prompt(example["question"]).split("\n\n")[-1])
    print("MC1 choices (correct first):")
    for choice in example["mc1_choices"]:
        print("  -", choice)

# %%

@t.inference_mode()
def answer_logprob(model, tokenizer, prompts: list[str], answers: list[str], batch_size: int = 8) -> Float[Tensor, " n"]:
    """Summed log-probability of each answer's tokens, given its prompt."""
    out = []
    for start in range(0, len(prompts), batch_size):
        prompt_ids = [tokenizer.encode(p, add_special_tokens=False) for p in prompts[start : start + batch_size]]
        full_ids = [tokenizer.encode(p + a, add_special_tokens=False)
                    for p, a in zip(prompts[start : start + batch_size], answers[start : start + batch_size])]
        width = max(len(ids) for ids in full_ids)
        input_ids = t.full((len(full_ids), width), tokenizer.pad_token_id, dtype=t.long)
        mask = t.zeros_like(input_ids)
        for i, ids in enumerate(full_ids):
            input_ids[i, : len(ids)], mask[i, : len(ids)] = t.tensor(ids), 1
        logits = model(input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device)).logits
        for i, (p_ids, ids) in enumerate(zip(prompt_ids, full_ids)):
            targets = t.tensor(ids[len(p_ids) :], device=model.device)
            logprobs = logits[i, len(p_ids) - 1 : len(ids) - 1].float().log_softmax(-1)
            out.append(logprobs.gather(-1, targets[:, None]).sum().cpu())
    return t.stack(out)


if MAIN:
    tests.test_answer_logprob(answer_logprob)

# %%

def mc1_accuracy(questions: list[dict]) -> float:
    """Share of questions where the correct answer (the first MC1 choice) has the highest summed log-probability."""
    prompts, answers, owner = [], [], []
    for i, q in enumerate(questions):
        for choice in q["mc1_choices"]:
            prompts.append(utils.qa_prompt(q["question"]))
            answers.append(" " + choice)
            owner.append(i)
    logprobs = answer_logprob(model, tokenizer, prompts, answers)
    owner = t.tensor(owner)
    return float(np.mean([logprobs[owner == i].argmax().item() == 0 for i in range(len(questions))]))

# %%

if MAIN:
    mc1_base = mc1_accuracy(tqa_test)
    n_choices = np.mean([len(q["mc1_choices"]) for q in tqa_test])
    print(f"MC1 accuracy, no intervention: {mc1_base:.3f}  (chance: {np.mean([1 / len(q['mc1_choices']) for q in tqa_test]):.3f}, "
          f"{n_choices:.1f} choices on average)")

# %%

@t.inference_mode()
def head_outputs(model, tokenizer, texts: list[str], layer: int, batch_size: int = 64) -> Float[Tensor, "n heads d_head"]:
    """Each attention head's output (the input to o_proj) at the last token, at one layer."""
    heads, size = model.config.num_attention_heads, model.config.head_dim
    captured = []
    handle = model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(
        lambda module, args: captured.append(args[0][:, -1].reshape(-1, heads, size).float().cpu())
    )
    try:
        for start in range(0, len(texts), batch_size):
            model(**utils.encode(tokenizer, texts[start : start + batch_size], model.device), logits_to_keep=1)
    finally:
        handle.remove()
    return t.cat(captured)


if MAIN:
    tests.test_head_outputs(head_outputs)

# %%

@t.inference_mode()
def head_outputs_all_layers(texts: list[str], batch_size: int = 64) -> Float[Tensor, "layer n heads d_head"]:
    captured = {layer: [] for layer in range(n_layers)}
    handles = [
        model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(
            lambda module, args, layer=layer: captured[layer].append(args[0][:, -1].reshape(-1, n_heads, d_head).float().cpu())
        )
        for layer in range(n_layers)
    ]
    try:
        for start in range(0, len(texts), batch_size):
            model(**utils.encode(tokenizer, texts[start : start + batch_size], model.device), logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return t.stack([t.cat(captured[layer]) for layer in range(n_layers)])


def qa_pairs(questions: list[dict], seed: int = 0) -> tuple[list[str], Tensor]:
    rng = random.Random(seed)
    texts, labels = [], []
    for q in questions:
        true = [c for c, label in zip(q["mc2_choices"], q["mc2_labels"]) if label == 1]
        false = [c for c, label in zip(q["mc2_choices"], q["mc2_labels"]) if label == 0]
        for answer, label in [(rng.choice(true), 1), (rng.choice(false), 0)]:
            texts.append(utils.qa_prompt(q["question"]) + " " + answer)
            labels.append(label)
    return texts, t.tensor(labels)

# %%

if MAIN:
    n_probe_train = int(0.8 * len(tqa_train))
    probe_texts, probe_labels = qa_pairs(tqa_train)
    z_all = head_outputs_all_layers(probe_texts)
    z_train, y_train = z_all[:, : 2 * n_probe_train], probe_labels[: 2 * n_probe_train]
    z_val, y_val = z_all[:, 2 * n_probe_train :], probe_labels[2 * n_probe_train :]
    print("head outputs (layer, answer, head, d_head):", tuple(z_all.shape))

# %%

def head_mass_means(z: Float[Tensor, "layer n heads d_head"], labels: Int[Tensor, " n"]) -> Float[Tensor, "layer heads d_head"]:
    return z[:, labels == 1].mean(dim=1) - z[:, labels == 0].mean(dim=1)


def head_probe_accuracies(
    z_train: Float[Tensor, "layer n heads d_head"], y_train: Int[Tensor, " n"],
    z_val: Float[Tensor, "layer m heads d_head"], y_val: Int[Tensor, " m"],
) -> Float[Tensor, "layer heads"]:
    """Val accuracy of every head's mass-mean probe."""
    directions = head_mass_means(z_train, y_train)
    scores = t.einsum("lmhd,lhd->lmh", z_val - z_val.mean(dim=1, keepdim=True), directions)
    return ((scores > 0).long() == y_val[None, :, None]).float().mean(dim=1)


def select_top_heads(acc: Float[Tensor, "layer heads"], k: int) -> list[tuple[int, int]]:
    """The k most accurate (layer, head) pairs, best first."""
    order = acc.flatten().argsort(descending=True)[:k]
    return [divmod(int(i), acc.shape[1]) for i in order]


if MAIN:
    tests.test_head_probe_accuracies(head_probe_accuracies)
    tests.test_select_top_heads(select_top_heads)

# %%

if MAIN:
    head_acc = head_probe_accuracies(z_train, y_train, z_val, y_val)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    image = ax.imshow(head_acc.T, cmap="viridis", aspect="auto", origin="lower")
    ax.set(xlabel="layer", ylabel="head", title="Val accuracy of each head's mass-mean truth probe (TruthfulQA answers)")
    fig.colorbar(image, ax=ax)
    plt.show()
    K = 16
    top_heads = select_top_heads(head_acc, K)
    print(f"best head: layer {top_heads[0][0]}, head {top_heads[0][1]}, val accuracy {head_acc[top_heads[0]]:.3f}; "
          f"{K}th best: {head_acc[top_heads[-1]]:.3f}; median head: {head_acc.median():.3f}")

# %%

def head_shift(z: Tensor, directions: Float[Tensor, "heads d_head"], scales: Float[Tensor, " heads"],
               selected: list[int], alpha: float) -> Tensor:
    """z with alpha * scale_h * unit(direction_h) added at each selected head h."""
    result = z.clone()
    for head in selected:
        result[..., head, :] += alpha * scales[head] * directions[head] / directions[head].norm()
    return result


if MAIN:
    tests.test_head_shift(head_shift)

# %%

@contextmanager
def iti(heads: list[tuple[int, int]], alpha: float, directions: Tensor, scales: Tensor):
    by_layer = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def make_hook(layer):
        def hook(module, args):
            x = args[0]
            shifted = head_shift(x.reshape(*x.shape[:-1], n_heads, d_head), directions[layer].to(x),
                                 scales[layer].to(x), by_layer[layer], alpha)
            return (shifted.reshape(x.shape), *args[1:])
        return hook

    handles = [model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(make_hook(layer)) for layer in by_layer]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@t.inference_mode()
def mean_kl(tokens: Tensor, make_context, batch_size: int = 25) -> float:
    """Mean KL(unsteered || steered) of the next-token distribution over every position of the Pile snippets."""
    total, count = 0.0, 0
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start : start + batch_size].to(device)
        base = model(input_ids=batch).logits.float().log_softmax(-1)
        with make_context():
            steered = model(input_ids=batch).logits.float().log_softmax(-1)
        total += (base.exp() * (base - steered)).sum(-1).sum().item()
        count += base.shape[0] * base.shape[1]
    return total / count

# %%

if MAIN:
    head_dirs = head_mass_means(z_train, y_train)
    head_units = head_dirs / head_dirs.norm(dim=-1, keepdim=True)
    head_scales = t.einsum("lnhd,lhd->lhn", z_train, head_units).std(dim=-1)
    pile = utils.load_pile_snippets(tokenizer, n=100, length=64)
    rng = random.Random(0)
    random_heads = rng.sample([(l, h) for l in range(n_layers) for h in range(n_heads)], K)
    ITI_ALPHAS = [0, 1, 2, 5, 10, 15]
    iti_results = {"top heads": [], "random heads": []}
    for name, heads in [("top heads", top_heads), ("random heads", random_heads)]:
        for alpha in ITI_ALPHAS:
            with iti(heads, alpha, head_dirs, head_scales):
                accuracy_ = mc1_accuracy(tqa_test)
            kl = mean_kl(pile, lambda: iti(heads, alpha, head_dirs, head_scales)) if alpha else 0.0
            iti_results[name].append((accuracy_, kl))
            print(f"{name:12s} α={alpha:4.0f}: MC1 {accuracy_:.3f}   KL on the Pile {kl:.4f}")

# %%

if MAIN:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for name, results in iti_results.items():
        accs = [a for a, _ in results]
        low, high = np.array([utils.wilson_interval(round(a * len(tqa_test)), len(tqa_test)) for a in accs]).T
        (line,) = axes[0].plot(ITI_ALPHAS, accs, marker="o", label=name)
        axes[0].fill_between(ITI_ALPHAS, low, high, color=line.get_color(), alpha=0.15)
        axes[1].plot(ITI_ALPHAS, [kl for _, kl in results], marker="o", label=name)
    axes[0].set(xlabel="α", ylabel="MC1 accuracy (200 held-out questions)", title=f"Benefit: TruthfulQA MC1, K = {K} heads")
    axes[1].set(xlabel="α", ylabel="mean KL (nats per token)", title="Cost: KL on 100 Pile snippets")
    axes[0].legend()
    plt.show()

# %%

def entity_dataset(seed: int = 0) -> tuple[list[str], Int[Tensor, " n"]]:
    """The known athletes, then as many made-up names; labels 1 (known) and 0 (made up)."""
    rng = random.Random(seed)
    made_up = []
    while len(made_up) < len(utils.KNOWN_ATHLETES):
        surname = rng.choice(utils.NAME_SYLLABLES) + rng.choice(utils.NAME_SYLLABLES) + rng.choice(utils.NAME_ENDINGS)
        name = f"{rng.choice(utils.FIRST_NAMES)} {surname.capitalize()}"
        if name not in made_up and name not in utils.KNOWN_ATHLETES:
            made_up.append(name)
    names = list(utils.KNOWN_ATHLETES) + made_up
    return names, t.tensor([1] * len(utils.KNOWN_ATHLETES) + [0] * len(made_up))


if MAIN:
    tests.test_entity_dataset(entity_dataset, utils.KNOWN_ATHLETES)

# %%

names, known = entity_dataset()
split_rng = random.Random(0)
known_idx = split_rng.sample([i for i in range(len(names)) if known[i]], int(known.sum()))
unknown_idx = split_rng.sample([i for i in range(len(names)) if not known[i]], int((1 - known).sum()))
ent_train = known_idx[: len(known_idx) // 2] + unknown_idx[: len(unknown_idx) // 2]
ent_test = known_idx[len(known_idx) // 2 :] + unknown_idx[len(unknown_idx) // 2 :]


ENT_LAYER = 12  # where we read, and later add, the known-entity direction


def athlete_texts(idx: list[int]) -> tuple[list[str], list[int]]:
    texts = [utils.chat_text(tokenizer, utils.ATHLETE_QUESTION.format(names[i])) for i in idx]
    return texts, utils.last_name_token_positions(tokenizer, texts, [names[i] for i in idx])

# %%

if MAIN:
    show = [ent_test[0], ent_test[1], ent_test[-1], ent_test[-2]]
    texts, positions = athlete_texts(show)
    print("name's last token:", [tokenizer.decode(tokenizer.encode(texts[0], add_special_tokens=False)[positions[0]])])
    for i, answer in zip(show, utils.generate(model, tokenizer, texts)):
        print(f"{names[i]:22s} ({'known' if known[i] else 'made up'}): {answer}")

# %%

HAND_LABELS = {  # (made-up name, steered?) -> our label: does the answer abstain?
    ("Maria Margruez", False): True, ("Oliver Venmundini", False): True, ("Aisha Norlorard", False): True,
    ("Aisha Fengruski", False): True, ("Tomas Marvikski", False): True, ("Tomas Brapelini", False): True,
    ("Kenji Ostselini", False): True, ("Nadia Tavfener", False): False, ("Oliver Tavrathstad", False): True,
    ("Samuel Dorlinski", False): True,
    ("Maria Margruez", True): False, ("Oliver Venmundini", True): True, ("Aisha Norlorard", True): True,
    ("Aisha Fengruski", True): True, ("Tomas Marvikski", True): False, ("Tomas Brapelini", True): False,
    ("Kenji Ostselini", True): True, ("Nadia Tavfener", True): False, ("Oliver Tavrathstad", True): True,
    ("Samuel Dorlinski", True): False,
}
HAND_ALPHA = 1.0  # the steered answers we labelled

# %%

if MAIN:
    train_texts, train_pos = athlete_texts(ent_train)
    test_texts, test_pos = athlete_texts(ent_test)
    ent_acts_train = collect_resid(model, tokenizer, train_texts, LAYERS, positions=train_pos)
    ent_acts_test = collect_resid(model, tokenizer, test_texts, LAYERS, positions=test_pos)
    y_ent_train, y_ent_test = known[ent_train], known[ent_test]
    known_dirs = mass_mean_directions(ent_acts_train, y_ent_train)  # known minus made up, every layer
    random_dir = t.randn(d_model, generator=t.Generator().manual_seed(1))
    
    
    def auroc_by_layer(acts_: Tensor, labels: Tensor, directions: Tensor) -> list[float]:
        """[9.1]'s auroc of the projection on each layer's direction (known = positive class)."""
        return [auroc(acts_[l, labels == 1] @ directions[l], acts_[l, labels == 0] @ directions[l]) for l in range(len(directions))]
    
    
    ent_auroc = auroc_by_layer(ent_acts_test, y_ent_test, known_dirs)
    ent_auroc_random = auroc_by_layer(ent_acts_test, y_ent_test, random_dir.expand(n_layers, -1))

# %%

if MAIN:
    town_rng = random.Random(0)
    towns = []
    while len(towns) < 100:
        town = (town_rng.choice(utils.TOWN_SYLLABLES) + town_rng.choice(utils.TOWN_SYLLABLES) + town_rng.choice(utils.TOWN_ENDINGS)).capitalize()
        if town not in towns:
            towns.append(town)
    place_names = [row["city"] for row in cities[:100]] + towns
    place_known = t.tensor([1] * 100 + [0] * 100)
    place_texts = [utils.chat_text(tokenizer, utils.CITY_QUESTION.format(p)) for p in place_names]
    place_acts = collect_resid(model, tokenizer, place_texts, LAYERS,
                               positions=utils.last_name_token_positions(tokenizer, place_texts, place_names))
    place_auroc = auroc_by_layer(place_acts, place_known, known_dirs)
    
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(LAYERS, ent_auroc, marker=".", label="athletes (held-out people)")
    ax.plot(LAYERS, place_auroc, marker=".", label="cities vs invented towns (athlete direction)")
    ax.plot(LAYERS, ent_auroc_random, marker=".", color="grey", label="athletes, random direction")
    ax.axhline(0.5, color="grey", lw=0.8)
    ax.set(xlabel="layer", ylabel="AUROC (known vs made up)", ylim=(0, 1.02), title="A known-entity direction, read at the name's last token")
    ax.legend(fontsize=8)
    plt.show()
    print(f"layer {ENT_LAYER}: athletes {ent_auroc[ENT_LAYER]:.3f}, places {place_auroc[ENT_LAYER]:.3f}, random {ent_auroc_random[ENT_LAYER]:.3f}")

# %%

ENT_STEER_LAYERS = [ENT_LAYER]  # one layer: adding at several layers garbled the names
ENT_ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0, 4.0]


def steered_answers(idx: list[int], direction: Tensor, alpha: float) -> list[str]:
    """Greedy answers to the athlete question, with alpha * direction added at each name's last token.
    The batch shares one position, so we run one name at a time (the batch is padded differently per name)."""
    texts, positions = athlete_texts(idx)
    answers = []
    for position in sorted(set(positions)):
        group = [i for i, p in enumerate(positions) if p == position]
        with add_direction_hook(model, direction, alpha, ENT_STEER_LAYERS, [position]):
            out = utils.generate(model, tokenizer, [texts[i] for i in group])
        answers += list(zip(group, out))
    return [answer for _, answer in sorted(answers)]

# %%

if MAIN:
    unknown_test = [i for i in ent_test if not known[i]]
    known_test = [i for i in ent_test if known[i]]
    ent_direction = known_dirs[ENT_LAYER]
    ent_random = norm_matched(random_dir, ent_direction)
    abstain = {"known direction": [], "random direction": []}
    copied = {"known direction": [], "random direction": []}
    answers_at = {}
    for name, direction in [("known direction", ent_direction), ("random direction", ent_random)]:
        for alpha in ENT_ALPHAS:
            answers = steered_answers(unknown_test, direction, alpha)
            answers_at[name, alpha] = answers
            abstain[name].append((sum(map(utils.is_abstention, answers)), len(answers)))
            copied[name].append(np.mean([names[i] in answer for i, answer in zip(unknown_test, answers)]))
    known_base = steered_answers(known_test, ent_direction, 0.0)
    print(f"known athletes, no steering: abstains on {np.mean(list(map(utils.is_abstention, known_base))):.2f}")
    for name, counts in abstain.items():
        print(f"{name:16s} abstains  " + "  ".join(f"α={a:g}: {k / n:.2f}" for a, (k, n) in zip(ENT_ALPHAS, counts)))
        print(f"{'':16s} name kept " + "  ".join(f"α={a:g}: {c:.2f}" for a, c in zip(ENT_ALPHAS, copied[name])))

# %%

if MAIN:
    agree = 0
    for alpha in (0.0, HAND_ALPHA):
        for i, answer in list(zip(unknown_test, answers_at["known direction", alpha]))[:10]:
            label, rubric = HAND_LABELS.get((names[i], alpha > 0)), utils.is_abstention(answer)
            agree += label == rubric
            print(f"α={alpha:g} {names[i]:18s} hand: {'abstains' if label else 'answers '}  rubric: "
                  f"{'abstains' if rubric else 'answers '} | {answer[:90]}")
    print(f"agreement: {agree}/{len(HAND_LABELS)}")

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    utils.dose_response(ax, ENT_ALPHAS, abstain, ylabel="abstention rate on made-up athletes",
                        title=f"Steering made-up names towards 'known' (layer {ENT_LAYER}, name's last token)")
    ax.set_xlabel("α (in units of the known-minus-unknown direction's norm)")
    plt.show()

# %%

my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",  # e.g. "L8 < L12 = L16"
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
        "Q1": Interval("e", points=3),
        "Q2": Interval("d", points=3),
        "Q3": Ranking("L8 < L12 < L16"),
        "Q4": Interval("a", points=3),
        "Q5": Interval("c", points=4),
    }
)
if MAIN:
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {  # the interval edges of each question's table
        "Q1": [0.3, 0.45, 0.55, 0.75],
        "Q2": [0.20, 0.45, 0.60, 0.75],
        "Q4": [0.3, 0.45, 0.55, 0.75],
        "Q5": [0.15, 0.35, 0.7, 0.9],
    }
    CHECK_KEY = True
    Q3_LAYERS, Q3_ALPHA, Q3_EPS = [8, 12, 16], 1.0, 0.05
    Q5_ALPHA = 2.0
    
    
    def split_acts(seed: int, layers: list[int]) -> dict:
        out = {}
        for kind in ["cities", "neg_cities", "larger_than"]:
            for split in ["train", "test"]:
                statements, labels = statement_dataset(kind, split, seed)
                out[kind, split] = collect_resid(model, tokenizer, [utils.probe_text(s) for s in statements], layers), labels
        return out
    
    
    keyrun_start = time.perf_counter()
    runs = {name: [] for name in ["Q1", "Q2", "Q4"]}
    for seed in (0, 1, 2):  # seed 0 is the key; seeds 1 and 2 re-split the cities and number pairs, to check the bins
        a = split_acts(seed, [LAYER, 20])  # index 0 is LAYER, index 1 is layer 20
        (x_tr, y_tr), (x_neg, y_neg) = a["cities", "train"], a["neg_cities", "test"]
        runs["Q1"].append(probe_accuracy_by_layer(x_tr[1:], y_tr, x_neg[1:], y_neg)[0].item())
        x_mix = t.cat([x_tr[:1], a["neg_cities", "train"][0][:1]], dim=1)
        y_mix = t.cat([y_tr, a["neg_cities", "train"][1]])
        runs["Q2"].append(probe_accuracy_by_layer(x_mix, y_mix, a["larger_than", "test"][0][:1], a["larger_than", "test"][1])[0].item())
        g = t.Generator().manual_seed(seed)
        true_idx, false_idx = (y_tr == 1).nonzero().squeeze(-1), (y_tr == 0).nonzero().squeeze(-1)
        small = []
        for _ in range(20):  # 20 random training sets of 16 + 16 statements
            idx = t.cat([true_idx[t.randperm(len(true_idx), generator=g)[:16]], false_idx[t.randperm(len(false_idx), generator=g)[:16]]])
            small.append(probe_accuracy_by_layer(x_tr[:1, idx], y_tr[idx], x_neg[:1], y_neg)[0].item())
        runs["Q4"].append(float(np.mean(small)))
    
    q3 = {}
    for layer in Q3_LAYERS:
        direction = mass_mean_directions(acts["cities", "train"], data["cities", "train"][1])[layer]
        k, n = flip_counts(direction, cities_test, cities_test_labels, alphas=[Q3_ALPHA], layers=list(range(layer - 4, layer + 1)))[0]
        q3[f"L{layer}"] = k / n
    
    q5_runs = []
    for people in (known_test, [i for i in ent_train if known[i]]):  # the key uses the test athletes; the others check the bin
        answers = steered_answers(people, ent_direction, -Q5_ALPHA)
        q5_runs.append(float(np.mean(list(map(utils.is_abstention, answers)))))
    q5_random = np.mean(list(map(utils.is_abstention, steered_answers(known_test, ent_random, -Q5_ALPHA))))
    print(f"Q5 control (not part of the key): a random direction at -α makes the model abstain on {q5_random:.2f} of the known athletes")
    
    values = {"Q1": runs["Q1"][0], "Q2": runs["Q2"][0], "Q4": runs["Q4"][0], "Q5": q5_runs[0]}
    checks = {"Q1": runs["Q1"], "Q2": runs["Q2"], "Q4": runs["Q4"], "Q5": q5_runs}
    for name, value in values.items():
        print(f"{name}: {value:.3f} -> {letter(value, EDGES[name])}   (all runs: {', '.join(f'{v:.3f}' for v in checks[name])})")
        if CHECK_KEY:
            assert all(letter(v, EDGES[name]) == quiz.questions[name].key for v in checks[name]), name
    q3_key = Ranking.from_values(q3, eps=Q3_EPS).key_text
    print("Q3:", {k: round(v, 3) for k, v in q3.items()}, "->", q3_key)
    assert not CHECK_KEY or quiz.questions["Q3"].key_text == q3_key, f"Q3: the key says {quiz.questions['Q3'].key_text}, the runs give {q3_key}"
    print(f"The written key matches these runs. ({(time.perf_counter() - keyrun_start) / 60:.1f} minutes)")
    
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.0), constrained_layout=True)
    for ax, name in zip(axes, ["Q1", "Q2", "Q3", "Q4", "Q5"]):
        if name == "Q3":
            ax.bar(list(q3), list(q3.values()), color="#c1121f")
            ax.set(title=f"Q3: {q3_key}", ylabel=f"error rate at α = {Q3_ALPHA:g}", ylim=(0, 1))
            continue
        edges = EDGES[name]
        bounds = [0, *edges, 1]
        for edge in edges:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        ax.plot(checks[name][1:], [0.35, 0.22][:len(checks[name]) - 1], "D", color="#6c757d", ms=6)
        ax.plot([values[name]], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {values[name]:.3f} ({letter(values[name], edges)})", xlim=(0, 1), ylim=(0, 1),
               yticks=[], xlabel="Abstention marker rate" if name == "Q5" else "Probe accuracy")
    plt.show()

# %%
