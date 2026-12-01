# %%


import math
import sys
import time
from collections import namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from IPython.display import display
from jaxtyping import Float
from torch import Tensor
from tqdm.auto import tqdm

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part1_sae_variants"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part1_sae_variants.tests as tests
import part1_sae_variants.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_num_threads(1)  # the toy SAEs are tiny: one thread is fastest, and keeps the runs reproducible
    t.set_float32_matmul_precision("high")

# %%

from part1_sae_variants.utils import PlantedBatch


def make_planted_dictionary(*, n_features: int, d_model: int, seed: int = 0) -> Float[Tensor, "n_features d_model"]:
    """A random dictionary with unit-norm rows."""
    generator = t.Generator().manual_seed(seed)
    return F.normalize(t.randn(n_features, d_model, generator=generator), dim=-1)


def sample_planted_batch(
    dictionary: Float[Tensor, "n_features d_model"],
    *,
    n_examples: int,
    feature_probability: float = 0.15,
    noise_std: float = 0.01,
    target_feature: int = 0,
    seed: int = 1,
) -> PlantedBatch:
    """Sparse non-negative codes, mixed through `dictionary`, with noise. Resamples codes and noise, never the dictionary."""
    generator = t.Generator().manual_seed(seed)
    n_features = dictionary.shape[0]
    is_on = t.rand(n_examples, n_features, generator=generator) < feature_probability
    strengths = 0.5 + t.rand(n_examples, n_features, generator=generator)
    feature_acts = is_on.float() * strengths
    activations = feature_acts @ dictionary
    if noise_std:
        activations = activations + noise_std * t.randn(activations.shape, generator=generator)
    return PlantedBatch(feature_acts, activations, is_on[:, target_feature], dictionary)


if MAIN:
    tests.test_planted_batch(make_planted_dictionary, sample_planted_batch)

# %%

if MAIN:
    N_FEATURES, D_MODEL = 8, 6
    dictionary = make_planted_dictionary(n_features=N_FEATURES, d_model=D_MODEL, seed=1)
    train = sample_planted_batch(dictionary, n_examples=4096, seed=2)
    heldout = sample_planted_batch(dictionary, n_examples=2048, seed=3)
    
    print(f"mean number of features on per example (the true L0): {(train.feature_acts > 0).float().sum(-1).mean():.2f}")
    example = int((train.feature_acts > 0).sum(-1).argmax())
    print(f"example {example}: features on = {(train.feature_acts[example] > 0).nonzero().flatten().tolist()}, strengths = {train.feature_acts[example][train.feature_acts[example] > 0].round(decimals=2).tolist()}")
    print("activations =", train.activations[example].round(decimals=2).tolist())
    print(f"largest cosine between two planted directions: {(dictionary @ dictionary.T - 2 * t.eye(N_FEATURES)).max():.2f}")

# %%

def relu_l1_encode(pre_acts: Float[Tensor, "batch n_features"]) -> Float[Tensor, "batch n_features"]:
    """ReLU. Sparsity comes from the L1 penalty in the loss."""
    return F.relu(pre_acts)


def topk_encode(pre_acts: Float[Tensor, "batch n_features"], k: int) -> Float[Tensor, "batch n_features"]:
    """Keep the k largest (non-negative) activations of each row."""
    positive = F.relu(pre_acts)
    values, indices = positive.topk(k, dim=-1)
    return t.zeros_like(positive).scatter(-1, indices, values)


if MAIN:
    tests.test_relu_and_topk_encoders(relu_l1_encode, topk_encode)

# %%

def batchtopk_encode(
    pre_acts: Float[Tensor, "batch n_features"], k: int, threshold: float | Tensor | None = None
) -> Float[Tensor, "batch n_features"]:
    """BatchTopK: the k * batch largest activations over the whole batch, or, with a threshold, everything above it."""
    positive = F.relu(pre_acts)
    if threshold is not None:
        return positive * (positive > threshold)
    flat = positive.flatten()
    values, indices = flat.topk(k * pre_acts.shape[0])
    return t.zeros_like(flat).scatter(0, indices, values).view_as(positive)


if MAIN:
    tests.test_batchtopk_encode(batchtopk_encode)

# %%

def decode_features(
    acts: Float[Tensor, "batch n_features"], W_dec: Float[Tensor, "n_features d_in"], b_dec: Float[Tensor, " d_in"]
) -> Float[Tensor, "batch d_in"]:
    """Map a code back to activation space."""
    return acts @ W_dec + b_dec


def sparse_autoencoder_loss(
    x: Float[Tensor, "batch d_in"], x_hat: Float[Tensor, "batch d_in"], acts: Float[Tensor, "batch n_features"], l1_coefficient: float
) -> Float[Tensor, ""]:
    """MSE plus l1_coefficient times the L1 norm of the code (summed over features, averaged over examples)."""
    return F.mse_loss(x_hat, x) + l1_coefficient * acts.abs().sum(-1).mean()


if MAIN:
    tests.test_decode_and_loss(decode_features, sparse_autoencoder_loss)

# %%

ENCODERS = {"relu_l1": relu_l1_encode, "topk": topk_encode, "batchtopk": batchtopk_encode}


def train_toy_sae(variant: str, data: PlantedBatch, *, k: int = 2, coefficient: float = 0.02, steps: int = 900, seed: int = 3, d_sae: int = 8) -> utils.SAE:
    """Train one variant on the planted data, with your encoders and loss plugged into the SAE."""
    sae = utils.SAE(variant, data.activations, d_sae, ENCODERS, k=k, seed=seed)
    utils.train_sae(sae, data.activations, simple_loss=sparse_autoencoder_loss, coefficient=coefficient, steps=steps, seed=seed + 100)
    return sae

# %%

if MAIN:
    start = time.time()
    toy_saes = {variant: train_toy_sae(variant, train) for variant in utils.VARIANTS}
    print(f"trained {len(toy_saes)} SAEs in {time.time() - start:.1f} s")
    with t.no_grad():
        rows = []
        for variant, sae in toy_saes.items():
            out = sae(heldout.activations)
            rows.append({"variant": utils.LABELS[variant], "held-out MSE": F.mse_loss(out.reconstruction, heldout.activations).item(), "L0": (out.acts > 0).float().sum(-1).mean().item()})
    display(pd.DataFrame(rows).round(5))

# %%

def train_mean_mse(train_x: Float[Tensor, "n d_model"], heldout_x: Float[Tensor, "m d_model"]) -> float:
    """MSE of predicting every held-out row with the train mean."""
    return float(F.mse_loss(train_x.mean(0).expand_as(heldout_x), heldout_x))


def dictionary_recovery(
    decoder: Float[Tensor, "n_learned d_model"], dictionary: Float[Tensor, "n_true d_model"], threshold: float = 0.8
) -> tuple[float, float, float]:
    """(true directions recovered, mean best cosine over true directions, fraction of learned rows that duplicate another)."""
    cosine = F.normalize(decoder, dim=-1) @ F.normalize(dictionary, dim=-1).T  # (learned, true)
    best_for_true = cosine.max(dim=0).values
    best_true_for_learned = cosine.argmax(dim=1)
    duplicates = 1 - best_true_for_learned.unique().numel() / decoder.shape[0]
    return float((best_for_true >= threshold).sum()), float(best_for_true.mean()), duplicates


if MAIN:
    tests.test_train_mean_mse(train_mean_mse)
    tests.test_dictionary_recovery(dictionary_recovery)

# %%

def select_feature_on_train(acts: Float[Tensor, "n n_features"], labels: Tensor) -> tuple[int, int]:
    """The feature (and its polarity, +1 or -1) whose AUC for the labels is furthest from 0.5. Look at train data only."""
    best_feature, best_polarity, best_auc = 0, 1, -1.0
    for feature in range(acts.shape[1]):
        auc = utils.roc_auc(acts[:, feature], labels)
        polarity = 1 if auc >= 0.5 else -1
        oriented = auc if polarity == 1 else 1 - auc
        if oriented > best_auc:
            best_feature, best_polarity, best_auc = feature, polarity, oriented
    return best_feature, best_polarity


def heldout_auc(acts: Float[Tensor, "n n_features"], labels: Tensor, feature: int, polarity: int) -> float:
    """The AUC of a feature chosen earlier, with its polarity. No choosing here."""
    auc = utils.roc_auc(acts[:, feature], labels)
    return auc if polarity == 1 else 1 - auc


if MAIN:
    tests.test_feature_selection(select_feature_on_train, heldout_auc)

# %%

SEEDS = list(range(3, 13))


def evaluate_toy(sae: utils.SAE, train: PlantedBatch, heldout: PlantedBatch) -> dict:
    """Everything we report about one trained SAE on the planted data."""
    with t.no_grad():
        out_train, out_heldout = sae(train.activations), sae(heldout.activations)
    recovered, mean_cosine, duplicates = dictionary_recovery(sae.W_dec.detach(), train.dictionary)
    feature, polarity = select_feature_on_train(out_train.acts, train.labels)
    generator = t.Generator().manual_seed(1000)  # shuffled labels: the control
    shuffled_train = train.labels[t.randperm(len(train.labels), generator=generator)]
    shuffled_heldout = heldout.labels[t.randperm(len(heldout.labels), generator=generator)]
    shuffled_feature, shuffled_polarity = select_feature_on_train(out_train.acts, shuffled_train)
    return {
        "mse": F.mse_loss(out_heldout.reconstruction, heldout.activations).item(),
        "l0": (out_heldout.acts > 0).float().sum(-1).mean().item(),
        "recovered": recovered,
        "mean_cosine": mean_cosine,
        "duplicates": duplicates,
        "auc": heldout_auc(out_heldout.acts, heldout.labels, feature, polarity),
        "shuffled_auc": heldout_auc(out_heldout.acts, shuffled_heldout, shuffled_feature, shuffled_polarity),
    }


def random_decoder_control(train: PlantedBatch, heldout: PlantedBatch, seeds: list[int]) -> dict:
    """An SAE whose decoder is random directions (and whose encoder is their transpose, with TopK 2), averaged over seeds."""
    center = train.activations.mean(0)
    points = []
    for seed in seeds:
        rows = make_planted_dictionary(n_features=train.dictionary.shape[0], d_model=train.dictionary.shape[1], seed=100 + seed)
        acts = topk_encode((heldout.activations - center) @ rows.T, 2)
        points.append((F.mse_loss(decode_features(acts, rows, center), heldout.activations).item(), dictionary_recovery(rows, train.dictionary)[0]))
    return {"mse": float(np.mean([p[0] for p in points])), "recovered": float(np.mean([p[1] for p in points]))}

# %%

if MAIN:
    start = time.time()
    toy_decoders: dict[str, list[Tensor]] = {variant: [] for variant in utils.VARIANTS}
    toy_runs: dict[str, list[dict]] = {variant: [] for variant in utils.VARIANTS}
    for variant in tqdm(utils.VARIANTS):
        for seed in SEEDS:
            sae = toy_saes[variant] if seed == 3 else train_toy_sae(variant, train, seed=seed)
            toy_decoders[variant].append(sae.W_dec.detach().clone())
            toy_runs[variant].append(evaluate_toy(sae, train, heldout))
    print(f"{len(utils.VARIANTS) * len(SEEDS)} SAEs trained and evaluated in {time.time() - start:.0f} s")
    
    baseline = train_mean_mse(train.activations, heldout.activations)
    random_control = random_decoder_control(train, heldout, SEEDS)
    true_l0 = (heldout.feature_acts > 0).float().sum(-1).mean().item()
    utils.plot_toy_signature(toy_runs, baseline, random_control, true_l0, N_FEATURES)
    
    summary = pd.DataFrame(
        {
            utils.LABELS[v]: {
                "median held-out MSE": np.median([r["mse"] for r in runs]),
                "mean recovered (of 8)": np.mean([r["recovered"] for r in runs]),
                "min..max recovered": f"{min(r['recovered'] for r in runs):.0f}..{max(r['recovered'] for r in runs):.0f}",
                "seed 3: AUC / shuffled": f"{runs[0]['auc']:.3f} / {runs[0]['shuffled_auc']:.3f}",
            }
            for v, runs in toy_runs.items()
        }
    ).T
    display(summary)
    print(f"train-mean baseline MSE: {baseline:.4f}; random decoder: MSE {random_control['mse']:.4f}, recovers {random_control['recovered']:.1f} of 8 on average")

# %%

def cross_seed_consistency(dictionaries: list[Float[Tensor, "n_features d_model"]]) -> float:
    """Mean best-match cosine between dictionaries trained from different seeds (all pairs, both directions)."""
    scores = []
    for i in range(len(dictionaries)):
        for j in range(i + 1, len(dictionaries)):
            cosine = F.normalize(dictionaries[i], dim=-1) @ F.normalize(dictionaries[j], dim=-1).T
            scores += [cosine.max(dim=1).values.mean(), cosine.max(dim=0).values.mean()]
    return float(t.stack(scores).mean())


if MAIN:
    tests.test_cross_seed_consistency(cross_seed_consistency)

# %%

if MAIN:
    consistency = {variant: cross_seed_consistency(toy_decoders[variant][:5]) for variant in utils.VARIANTS}
    random_dictionaries = [make_planted_dictionary(n_features=N_FEATURES, d_model=D_MODEL, seed=200 + s) for s in range(5)]
    consistency_control = cross_seed_consistency(random_dictionaries)
    utils.plot_consistency(consistency, consistency_control)
    print({utils.LABELS[v]: round(c, 3) for v, c in consistency.items()}, "random dictionaries:", round(consistency_control, 3))

# %%

if MAIN:
    K, COEFFICIENT = 1, 0.1  # change me
    play = {variant: evaluate_toy(train_toy_sae(variant, train, k=K, coefficient=COEFFICIENT), train, heldout) for variant in utils.VARIANTS}
    display(pd.DataFrame({utils.LABELS[v]: {"held-out MSE": r["mse"], "L0": r["l0"], "recovered (of 8)": r["recovered"], "AUC": r["auc"]} for v, r in play.items()}).T.round(4))

# %%

def causal_intervention(
    x: Float[Tensor, "n d_model"],
    acts: Float[Tensor, "n n_features"],
    W_dec: Float[Tensor, "n_features d_model"],
    b_dec: Float[Tensor, " d_model"],
    target_direction: Float[Tensor, " d_model"],
    labels: Tensor,
    strength: float = 0.75,
    seed: int = 0,
) -> dict[str, float]:
    """Steer and ablate along the learned row that matches the target, against an equal-strength orthogonal control."""
    target = F.normalize(target_direction, dim=0)
    rows = F.normalize(W_dec, dim=-1)
    feature = int((rows @ target).argmax())
    direction = rows[feature]

    generator = t.Generator().manual_seed(seed)
    control = t.randn(target.shape, generator=generator)
    control = F.normalize(control - (control @ target) * target, dim=0)

    off = x[~labels]
    steer = ((off + strength * direction) @ target - off @ target).mean()
    steer_control = ((off + strength * control) @ target - off @ target).mean()

    on_acts = acts[labels]
    reconstruction = on_acts @ W_dec + b_dec
    coefficients = on_acts[:, feature]
    baseline = reconstruction @ target
    ablate = (baseline - (reconstruction - coefficients[:, None] * direction) @ target).mean()
    ablate_control = (baseline - (reconstruction - coefficients[:, None] * control) @ target).mean()
    return {
        "steer": float(steer),
        "steer_control": float(steer_control),
        "ablate": float(ablate),
        "ablate_control": float(ablate_control),
        "cosine": float(direction @ target),
        "control_norm": float(control.norm()),
    }


if MAIN:
    tests.test_causal_intervention(causal_intervention)

# %%

if MAIN:
    intervention = {}
    for variant, sae in toy_saes.items():
        with t.no_grad():
            acts = sae(heldout.activations).acts
        intervention[variant] = causal_intervention(heldout.activations, acts, sae.W_dec.detach(), sae.b_dec.detach(), dictionary[0], heldout.labels)
    display(pd.DataFrame(intervention).T.rename(index=utils.LABELS).round(3))
    utils.plot_intervention(intervention)

# %%

if MAIN:
    from huggingface_hub import hf_hub_download  # noqa: F401  (the released SAE is downloaded with this)
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=utils.GPT2_REVISION)
    hf_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=utils.GPT2_REVISION)
    gpt2 = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=hf_tokenizer, device=device)
    gpt2.requires_grad_(False)
    HOOK = "blocks.6.hook_resid_pre"
    
    # Text: windows of 128 tokens (the first is the beginning-of-text token) from a pinned slice of pile-10k.
    train_tokens = utils.load_pile_tokens(hf_tokenizer, 3200)
    eval_tokens = utils.load_pile_tokens(hf_tokenizer, 400, skip=3200)  # different documents
    print(f"{train_tokens.shape[0]} training windows, {eval_tokens.shape[0]} held-out windows of {train_tokens.shape[1]} tokens")

# %%

@t.no_grad()
def collect_activations(model, tokens: Tensor, hook_name: str, batch_size: int = 64) -> Float[Tensor, "n d_model"]:
    """The residual stream at `hook_name` for every position except the first, one row per token."""
    layer = int(hook_name.split(".")[1])
    chunks = []
    for start in range(0, tokens.shape[0], batch_size):
        _, cache = model.run_with_cache(tokens[start : start + batch_size], names_filter=hook_name, stop_at_layer=layer + 1)
        acts = cache[hook_name][:, 1:]
        chunks.append(acts.reshape(-1, acts.shape[-1]))
    return t.cat(chunks)


if MAIN:
    tests.test_collect_activations(collect_activations)

# %%

if MAIN:
    acts_train = collect_activations(gpt2, train_tokens, HOOK)
    acts_eval = collect_activations(gpt2, eval_tokens, HOOK)
    with t.no_grad():
        _, cache = gpt2.run_with_cache(train_tokens[:32], names_filter=HOOK, stop_at_layer=7)
    norms = cache[HOOK].norm(dim=-1)
    print(f"{acts_train.shape[0]:,} training tokens and {acts_eval.shape[0]:,} held-out tokens, width {acts_train.shape[1]}")
    print(f"mean norm of the residual stream: {norms[:, 1:].mean():.0f} at positions 1 onwards, {norms[:, 0].mean():.0f} at position 0")
    # SAEs train best on activations of a fixed typical size: scale so that the mean norm is sqrt(d_model).
    SCALE = acts_train.shape[1] ** 0.5 / acts_train.norm(dim=-1).mean().item()
    x_train, x_eval = acts_train * SCALE, acts_eval * SCALE
    print(f"scale factor: {SCALE:.4f} (mean norm after scaling: {x_train.norm(dim=-1).mean():.1f} = sqrt({acts_train.shape[1]}))")

# %%

Spliced = namedtuple("Spliced", ["recovered", "clean", "zero", "spliced"])


@t.no_grad()
def ce_loss_recovered(model, sae, tokens: Tensor, hook_name: str, scale: float = 1.0, batch_size: int = 64) -> Spliced:
    """Fraction of the model's cross-entropy loss kept when `sae` replaces the residual stream at `hook_name`."""

    def zero_hook(act, hook):
        act = act.clone()
        act[:, 1:] = 0.0
        return act

    def splice_hook(act, hook):
        act = act.clone()
        act[:, 1:] = sae(act[:, 1:] * scale).reconstruction / scale
        return act

    def mean_loss(hooks):
        losses = [model.run_with_hooks(tokens[i : i + batch_size], return_type="loss", fwd_hooks=hooks) for i in range(0, tokens.shape[0], batch_size)]
        return float(t.stack(losses).mean())

    clean, zero, spliced = mean_loss([]), mean_loss([(hook_name, zero_hook)]), mean_loss([(hook_name, splice_hook)])
    return Spliced((zero - spliced) / (zero - clean), clean, zero, spliced)


if MAIN:
    tests.test_ce_loss_recovered(ce_loss_recovered)

# %%

SETTINGS = {
    "relu_l1": dict(coefficient=0.0045),
    "topk": dict(k=32),
    "batchtopk": dict(k=32),
    "gated": dict(coefficient=0.005),
    "jumprelu": dict(coefficient=0.001, threshold_init=1.0, bandwidth=0.5),
}


def train_real_sae(variant: str, data: Tensor, *, d_sae: int = 6144, steps: int = 3000, seed: int = 0, **settings) -> utils.SAE:
    """Train one variant on GPT-2 activations (already scaled to a mean norm of sqrt(d_model))."""
    options = {name: settings[name] for name in ("k", "bandwidth", "threshold_init") if name in settings}
    sae = utils.SAE(variant, data, d_sae, ENCODERS, seed=seed, **options).to(device)
    utils.train_sae(sae, data, simple_loss=sparse_autoencoder_loss, coefficient=settings.get("coefficient", 0.0), steps=steps, batch_size=2048, lr=5e-4, seed=seed, progress=True)
    return sae


def evaluate_real_sae(sae, tokens: Tensor, data: Tensor, hook_name: str, scale: float) -> dict:
    """L0, error, dead features and loss recovered of an SAE on held-out text."""
    out = utils.sae_forward_batched(sae, data)
    spliced = ce_loss_recovered(gpt2, sae, tokens, hook_name, scale)
    return {
        "l0": (out.acts > 0).float().sum(-1).mean().item(),
        "mse": F.mse_loss(out.reconstruction, data).item(),
        "dead": (~(out.acts > 0).any(0)).float().mean().item(),
        "recovered": spliced.recovered,
        "ce": spliced.spliced,
    }

# %%

if MAIN:
    real_saes, real_results = {}, {}
    for variant in utils.VARIANTS:
        start = time.time()
        real_saes[variant] = train_real_sae(variant, x_train, **SETTINGS[variant])
        real_results[variant] = evaluate_real_sae(real_saes[variant], eval_tokens, x_eval, HOOK, SCALE)
        print(f"{utils.LABELS[variant]:<10} {time.time() - start:4.0f} s  L0 {real_results[variant]['l0']:5.1f}  loss recovered {real_results[variant]['recovered']:.3f}")
    
    # Reference points: the released SAE (width 24,576, trained by its authors on other text), and an untrained one as a control.
    released = utils.ReleasedSAE(HOOK, device=device)
    released_result = evaluate_real_sae(released, eval_tokens, acts_eval, HOOK, 1.0)
    untrained = utils.SAE("topk", x_train, 6144, ENCODERS, k=32, seed=0).to(device).eval()
    untrained_result = evaluate_real_sae(untrained, eval_tokens, x_eval, HOOK, SCALE)
    reference = ce_loss_recovered(gpt2, untrained, eval_tokens, HOOK, SCALE)
    print(f"clean loss {reference.clean:.3f}, zero-ablation loss {reference.zero:.3f}")
    
    table = pd.DataFrame({**{utils.LABELS[v]: r for v, r in real_results.items()}, "released (width 24,576)": released_result, "untrained TopK (control)": untrained_result}).T
    display(table.rename(columns={"l0": "L0", "mse": "held-out MSE", "dead": "dead features", "recovered": "loss recovered", "ce": "spliced loss"}).round(4))
    utils.plot_frontier({**real_results, "released SAE (width 24,576)": released_result, "untrained TopK (control)": untrained_result})

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # e.g. "D < C < A = B", from lowest to highest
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
        "Q1": Interval("XX_Q1", points=3),
        "Q2": Ranking("XX_Q2"),
        "Q3": Interval("XX_Q3", points=4),
        "Q4": Interval("XX_Q4", points=5),
        "Q5": Word("XX_Q5", points=4, choices=("yes", "no")),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    QUIZ_SEEDS = [3, 4, 5, 6, 7]
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    # Q1: TopK with k = 1
    q1_counts = [dictionary_recovery(train_toy_sae("topk", train, k=1, seed=s).W_dec.detach(), dictionary)[0] for s in QUIZ_SEEDS]
    q1_value = float(np.median(q1_counts))
    print(f"Q1: TopK k=1 recovers {q1_counts} of 8 features over seeds {QUIZ_SEEDS}; median {q1_value:.0f} (k=2, seed 3: {toy_runs['topk'][0]['recovered']:.0f})")
    
    # Q2: noise 0.1, cross-seed consistency of the five variants
    noisy_train = sample_planted_batch(dictionary, n_examples=4096, noise_std=0.1, seed=2)
    q2_values = {}
    for variant, letter in zip(utils.VARIANTS, "ABCDE"):
        q2_values[letter] = cross_seed_consistency([train_toy_sae(variant, noisy_train, seed=s).W_dec.detach() for s in QUIZ_SEEDS])
    print("Q2: cross-seed consistency at noise 0.1:", {f"{letter} {utils.LABELS[v]}": round(q2_values[letter], 3) for v, letter in zip(utils.VARIANTS, "ABCDE")})
    print("    at noise 0.01 (Part 3):", {utils.LABELS[v]: round(c, 3) for v, c in consistency.items()})
    
    # Q3: 12 planted features, width 8
    dictionary12 = make_planted_dictionary(n_features=12, d_model=D_MODEL, seed=1)
    train12 = sample_planted_batch(dictionary12, n_examples=4096, seed=2)
    q3_counts = [dictionary_recovery(train_toy_sae("relu_l1", train12, seed=s).W_dec.detach(), dictionary12)[0] for s in QUIZ_SEEDS]
    q3_value = float(np.median(q3_counts)) / 12
    print(f"Q3: ReLU-L1 recovers {q3_counts} of 12 over seeds {QUIZ_SEEDS}; median fraction {q3_value:.3f} (a width-8 SAE has only 8 rows)")
    
    # Q4: doubled L1 coefficient on GPT-2, two seeds
    q4_results = [evaluate_real_sae(train_real_sae("relu_l1", x_train, coefficient=0.009, seed=s), eval_tokens, x_eval, HOOK, SCALE) for s in (0, 1)]
    q4_value = float(np.mean([r["recovered"] for r in q4_results]))
    print(f"Q4: coefficient 0.009: L0 {[round(r['l0'], 1) for r in q4_results]}, loss recovered {[round(r['recovered'], 3) for r in q4_results]} (coefficient 0.0045: {real_results['relu_l1']['recovered']:.3f} at L0 {real_results['relu_l1']['l0']:.1f})")
    
    # Q5: layer 2, TopK against BatchTopK, two seeds
    HOOK2 = "blocks.2.hook_resid_pre"
    acts2_train, acts2_eval = collect_activations(gpt2, train_tokens, HOOK2), collect_activations(gpt2, eval_tokens, HOOK2)
    SCALE2 = acts2_train.shape[1] ** 0.5 / acts2_train.norm(dim=-1).mean().item()
    x2_train, x2_eval = acts2_train * SCALE2, acts2_eval * SCALE2
    q5 = {variant: [evaluate_real_sae(train_real_sae(variant, x2_train, k=32, seed=s), eval_tokens, x2_eval, HOOK2, SCALE2) for s in (0, 1)] for variant in ("topk", "batchtopk")}
    for variant, results in q5.items():
        print(f"Q5: layer 2, {utils.LABELS[variant]} (k=32): L0 {[round(r['l0'], 1) for r in results]}, loss recovered {[round(r['recovered'], 4) for r in results]}")
    q5_batchtopk_wins = all(b["recovered"] > a["recovered"] for a, b in zip(q5["topk"], q5["batchtopk"]))
    q5_topk_wins = all(a["recovered"] > b["recovered"] for a, b in zip(q5["topk"], q5["batchtopk"]))
    
    utils.plot_quiz_runs(
        q1={"k = 2": toy_runs["topk"][0]["recovered"], "k = 1 (median)": q1_value},
        q2={v: q2_values[letter] for v, letter in zip(utils.VARIANTS, "ABCDE")},
        q3={"8 features": float(np.median([r["recovered"] for r in toy_runs["relu_l1"][:5]])) / 8, "12 features": q3_value},
        q4={"coefficient 0.0045": real_results["relu_l1"]["recovered"], "coefficient 0.009": q4_value},
        q5={"TopK": float(np.mean([r["recovered"] for r in q5["topk"]])), "BatchTopK": float(np.mean([r["recovered"] for r in q5["batchtopk"]]))},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [1.5, 3.5, 5.5, 6.5], "Q3": [0.50, 0.70, 0.875, 0.96], "Q4": [0.70, 0.85, 0.92, 0.96]}
    measured = {"Q1": q1_value, "Q3": q3_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert Ranking.from_values(q2_values, eps=0.05).key_text == quiz.questions["Q2"].key_text, f"Q2: the key says {quiz.questions['Q2'].key_text}, the runs say {Ranking.from_values(q2_values, eps=0.05).key_text}"
    assert (quiz.questions["Q5"].key == "yes") == q5_batchtopk_wins and (quiz.questions["Q5"].key == "no") == q5_topk_wins, "Q5: the key disagrees with the runs, or the two seeds disagree"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if device.type == "cuda":
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

# %%

def excess_kurtosis(x: Float[Tensor, "n d"]) -> Float[Tensor, " d"]:
    """Fisher (excess) kurtosis of each column."""
    centered = x - x.mean(0)
    return centered.pow(4).mean(0) / centered.pow(2).mean(0).pow(2) - 3


if MAIN:
    tests.test_excess_kurtosis(excess_kurtosis)

# %%

if MAIN:
    import warnings
    
    from sklearn.decomposition import FastICA
    
    with t.no_grad():
        centered = x_eval - x_eval.mean(0)
        sae_directions = real_saes["topk"].W_dec.detach()
        random_directions = F.normalize(t.randn(sae_directions.shape, generator=t.Generator().manual_seed(0)).to(device), dim=-1)
        kurtosis_sae = excess_kurtosis(centered @ sae_directions.T).cpu()
        kurtosis_random = excess_kurtosis(centered @ random_directions.T).cpu()
    print(f"GPT-2 layer 6: median excess kurtosis of the projections: TopK SAE directions {kurtosis_sae.median():.1f}, random directions {kurtosis_random.median():.1f}")
    print(f"  SAE directions with kurtosis above the largest random one ({kurtosis_random.max():.1f}): {(kurtosis_sae > kurtosis_random.max()).float().mean():.0%}")
    
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-2, float(kurtosis_sae.quantile(0.99)), 70)
    ax.hist(kurtosis_random.numpy(), bins=bins, alpha=0.6, color="grey", label="random directions")
    ax.hist(kurtosis_sae.clamp(max=float(bins[-1])).numpy(), bins=bins, alpha=0.6, color=utils.COLORS["topk"], label="TopK decoder directions")
    ax.set_xlabel("excess kurtosis of the projected activations (clipped at the 99th percentile of the SAE's)")
    ax.set_ylabel("number of directions")
    ax.set_title("Sparse directions have heavy tails")
    ax.legend()
    plt.tight_layout()
    plt.show()
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica = FastICA(n_components=D_MODEL, whiten="unit-variance", random_state=0, max_iter=2000).fit(train.activations.numpy())
    ica_directions = t.tensor(ica.mixing_.T, dtype=t.float32)  # one row per component (the sign of an ICA component is arbitrary)
    ica_recovered = dictionary_recovery(t.cat([ica_directions, -ica_directions]), dictionary)[0]
    print(f"planted toy: FastICA ({D_MODEL} components) recovers {ica_recovered:.0f} of 8 planted directions; ReLU-L1 SAE (seed 3) recovers {toy_runs['relu_l1'][0]['recovered']:.0f}")

# %%
