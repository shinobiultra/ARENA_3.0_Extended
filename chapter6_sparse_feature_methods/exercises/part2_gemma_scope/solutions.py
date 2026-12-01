# %%


import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from huggingface_hub import hf_hub_download
from IPython.display import display
from jaxtyping import Bool, Float, Int
from safetensors.torch import load_file
from torch import Tensor

device = t.device("cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter6_sparse_feature_methods"
section = "part2_gemma_scope"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part2_gemma_scope.tests as tests
import part2_gemma_scope.utils as utils

MAIN = __name__ == "__main__"
if MAIN:
    t.set_float32_matmul_precision("high")

# %%

def load_gemma_scope_sae(repo_id: str, revision: str, artifact: str, download=hf_hub_download) -> dict[str, Tensor]:
    """Load one released SAE (a folder `artifact` of the repository `repo_id`, at `revision`) and check it."""
    config_path = download(repo_id=repo_id, filename=f"{artifact}/config.json", revision=revision)
    params_path = download(repo_id=repo_id, filename=f"{artifact}/params.safetensors", revision=revision)
    config = json.loads(Path(config_path).read_text())
    params = load_file(params_path)
    names = ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")
    missing = [name for name in names if name not in params]
    if missing:
        raise ValueError(f"the SAE file is missing {missing}")
    if config.get("architecture") != "jump_relu":
        raise ValueError(f"expected a JumpReLU SAE, got {config.get('architecture')!r}")
    width, d_model = params["w_dec"].shape
    if config.get("width") != width:
        raise ValueError(f"the config says width {config.get('width')}, the decoder has {width} rows")
    if tuple(params["w_enc"].shape) != (d_model, width):
        raise ValueError(f"the encoder should have shape {(d_model, width)}, not {tuple(params['w_enc'].shape)}")
    return {name: params[name].float() for name in names}


if MAIN:
    tests.test_load_gemma_scope_sae(load_gemma_scope_sae)

# %%

if MAIN:
    start = time.time()
    chat_tokenizer, chat_model = utils.load_gemma("chat", device)
    chat_sae = load_gemma_scope_sae(utils.SAE_REPOS["chat"], utils.SAE_REVISIONS["chat"], utils.SAE_ARTIFACT)
    chat_sae = {name: tensor.to(device) for name, tensor in chat_sae.items()}
    neutral = utils.load_neutral_text(chat_tokenizer, device)
    neutral_mask = utils.valid_mask(neutral)
    width, d_model = chat_sae["w_dec"].shape
    print(f"SAE: {width:,} features on a {d_model}-dimensional residual stream; neutral text: {tuple(neutral['input_ids'].shape)} tokens")
    print(f"decoder rows have length {chat_sae['w_dec'].norm(dim=-1).min():.3f} to {chat_sae['w_dec'].norm(dim=-1).max():.3f}; thresholds run from {chat_sae['threshold'].min():.0f} to {chat_sae['threshold'].max():.0f}")
    resid_norm = utils.residuals(chat_model, neutral)[neutral_mask].norm(dim=-1).mean()
    print(f"a typical residual-stream vector has length {resid_norm:.0f}, so a steering coefficient of 100 is a shift of about {100 / resid_norm:.1%}")

# %%

def reconstruction_report(
    resid: Float[Tensor, "batch pos d_model"],
    feature_acts: Float[Tensor, "batch pos n_features"],
    reconstruction: Float[Tensor, "batch pos d_model"],
    mask: Bool[Tensor, "batch pos"],
    ce_clean: float,
    ce_spliced: float,
    ce_zero: float,
) -> dict[str, float]:
    """FVU, L0 and loss recovered of an SAE, over the tokens in `mask`."""
    x, x_hat, acts = resid[mask], reconstruction[mask], feature_acts[mask]
    fvu = ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    l0 = (acts > 0).float().sum(-1).mean()
    loss_recovered = (ce_zero - ce_spliced) / (ce_zero - ce_clean)
    return {"fvu": float(fvu), "l0": float(l0), "loss_recovered": float(loss_recovered)}


if MAIN:
    tests.test_reconstruction_report(reconstruction_report)

# %%

if MAIN:
    neutral_resid = utils.residuals(chat_model, neutral)
    neutral_acts = utils.feature_activations(chat_sae, neutral_resid)
    reconstruction = utils.decode(chat_sae, neutral_acts)
    
    splice = lambda r: utils.decode(chat_sae, utils.jumprelu_encode(chat_sae, r))
    ce_clean = utils.mean_cross_entropy(chat_model, neutral)
    ce_spliced = utils.mean_cross_entropy(chat_model, neutral, lambda start, end: splice)
    ce_zero = utils.mean_cross_entropy(chat_model, neutral, lambda start, end: t.zeros_like)
    report = reconstruction_report(neutral_resid, neutral_acts, reconstruction, neutral_mask, ce_clean, ce_spliced, ce_zero)
    print(f"cross-entropy: clean {ce_clean:.3f}, spliced {ce_spliced:.3f}, zero-ablated {ce_zero:.3f}")
    print(f"FVU {report['fvu']:.3f}   L0 {report['l0']:.1f}   loss recovered {report['loss_recovered']:.3f}")

# %%

def activation_density(feature_acts: Float[Tensor, "batch pos n_features"], mask: Bool[Tensor, "batch pos"]) -> Float[Tensor, " n_features"]:
    """The fraction of the tokens in `mask` on which each feature fires (activation above zero)."""
    return (feature_acts[mask] > 0).float().mean(0)


if MAIN:
    tests.test_activation_density(activation_density)

# %%

if MAIN:
    density = activation_density(neutral_acts, neutral_mask)
    never = int((density == 0).sum())
    print(f"{never:,} of {width:,} features never fire on these {int(neutral_mask.sum()):,} tokens ({never / width:.0%})")
    alive = density[density > 0]
    print(f"the others fire on {alive.median():.2%} of tokens (median), between {alive.min():.2%} and {alive.max():.1%}")

# %%

if MAIN:
    prompt_sets = utils.make_prompt_sets()
    discovery_prompts, discovery_labels = utils.prompts_and_labels(prompt_sets["discovery"])
    heldout_prompts, heldout_labels = utils.prompts_and_labels(prompt_sets["heldout"])
    near_miss_prompts = prompt_sets["near_miss"]
    for name, prompts in (("technical", prompt_sets["discovery"]["technical"]), ("narrative", prompt_sets["discovery"]["narrative"]), ("near miss", near_miss_prompts)):
        print(f"{name:<10}", *prompts[:2], sep="\n    ")
    
    
    def score_prompts(prompts: list[str]):
        """Per-prompt, per-feature scores (largest activation over the prompt's tokens), plus the activations and tokens."""
        inputs = utils.tokenize(chat_tokenizer, prompts, device)
        acts = utils.feature_activations(chat_sae, utils.residuals(chat_model, inputs))
        return utils.prompt_feature_scores(acts, utils.valid_mask(inputs)), acts, inputs
    
    
    discovery_scores, _, _ = score_prompts(discovery_prompts)
    heldout_scores, heldout_acts, heldout_inputs = score_prompts(heldout_prompts)
    near_miss_scores, near_miss_acts, near_miss_inputs = score_prompts(near_miss_prompts)
    print(f"\nscores: {tuple(discovery_scores.shape)} (prompts, features) for discovery, {tuple(heldout_scores.shape)} for held-out")

# %%

def select_feature_by_mean_difference(scores: Float[Tensor, "prompt feature"], labels: Bool[Tensor, " prompt"]) -> int:
    """The feature whose mean score is largest on the labelled prompts relative to the others."""
    difference = scores[labels].mean(0) - scores[~labels].mean(0)
    return int(difference.argmax())


if MAIN:
    tests.test_feature_selection(select_feature_by_mean_difference)

# %%

def roc_auc(scores: Float[Tensor, " prompt"], labels: Bool[Tensor, " prompt"]) -> float:
    """Probability that a random labelled prompt outscores a random other one, counting ties as one half."""
    positive, negative = scores[labels], scores[~labels]
    wins = (positive[:, None] > negative[None, :]).float().mean()
    ties = (positive[:, None] == negative[None, :]).float().mean()
    return float(wins + 0.5 * ties)


if MAIN:
    tests.test_roc_auc(roc_auc)

# %%

if MAIN:
    FEATURE = select_feature_by_mean_difference(discovery_scores, discovery_labels)
    difference = discovery_scores[discovery_labels].mean(0) - discovery_scores[~discovery_labels].mean(0)
    print(f"selected feature {FEATURE}: mean score {discovery_scores[discovery_labels, FEATURE].mean():.0f} on technical discovery prompts, {discovery_scores[~discovery_labels, FEATURE].mean():.0f} on narrative")
    print(f"discovery AUC {roc_auc(discovery_scores[:, FEATURE], discovery_labels):.3f}; runners-up by mean difference: {[int(i) for i in difference.topk(5).indices[1:]]}")

# %%

def permutation_null(scores: Tensor, labels: Tensor, auc_fn, n: int = 200, seed: int = 0) -> Tensor:
    """`n` AUCs of the scores against shuffled labels."""
    generator = t.Generator().manual_seed(seed)
    values = [auc_fn(scores, labels[t.randperm(len(labels), generator=generator)]) for _ in range(n)]
    return t.tensor(values)


if MAIN:
    tests.test_permutation_null(permutation_null, roc_auc)

# %%

if MAIN:
    heldout_density_features = utils.density_matched_features(density, FEATURE, 5, seed=0)
    heldout_auc = roc_auc(heldout_scores[:, FEATURE], heldout_labels)
    null = permutation_null(heldout_scores[:, FEATURE], heldout_labels, roc_auc, n=200)
    random_aucs = [roc_auc(heldout_scores[:, f], heldout_labels) for f in heldout_density_features]
    technical_vs_near_miss = roc_auc(
        t.cat([heldout_scores[heldout_labels, FEATURE], near_miss_scores[:, FEATURE]]),
        t.tensor([True] * int(heldout_labels.sum()) + [False] * len(near_miss_prompts)),
    )
    print(f"held-out AUC of feature {FEATURE}: {heldout_auc:.3f}")
    print(f"  shuffled labels (200 shuffles): mean {null.mean():.3f}, largest {null.max():.3f}")
    print(f"  five random features of the same density: {[round(a, 3) for a in random_aucs]}")
    print(f"  technical prompts against the 10 near misses: {technical_vs_near_miss:.3f}")
    fires = lambda scores: int((scores[:, FEATURE] > 0).sum())
    print(f"the feature fires on {fires(heldout_scores[heldout_labels])} of 40 held-out technical prompts, {fires(heldout_scores[~heldout_labels])} of 40 narrative ones and {fires(near_miss_scores)} of 10 near misses")
    utils.plot_auc_with_null(heldout_auc, null.numpy(), random_aucs, technical_vs_near_miss)

# %%

if MAIN:
    shuffled_labels = discovery_labels[t.randperm(len(discovery_labels), generator=t.Generator().manual_seed(1))]
    lucky = select_feature_by_mean_difference(discovery_scores, shuffled_labels)
    print(f"best feature for shuffled labels: {lucky}")
    print(f"  AUC on the discovery prompts it was chosen on: {roc_auc(discovery_scores[:, lucky], shuffled_labels):.3f}")
    print(f"  AUC on the held-out prompts, true labels:       {roc_auc(heldout_scores[:, lucky], heldout_labels):.3f}")

# %%

def top_activating_examples(
    feature_acts: Float[Tensor, "batch pos n_features"], mask: Bool[Tensor, "batch pos"], feature: int, k: int = 5
) -> list[tuple[int, int, float]]:
    """The `k` largest activations of `feature` over the tokens in `mask`: (prompt, token position, value)."""
    values = feature_acts[..., feature].masked_fill(~mask, float("-inf"))
    top = values.flatten().topk(k)
    prompts, positions = t.unravel_index(top.indices, values.shape)
    return [(int(p), int(q), float(v)) for p, q, v in zip(prompts, positions, top.values)]


if MAIN:
    tests.test_top_activating_examples(top_activating_examples)

# %%

if MAIN:
    def show_examples(acts: Tensor, inputs: dict, prompts: list[str], k: int = 6, feature: int = FEATURE) -> None:
        for prompt_index, position, value in top_activating_examples(acts, utils.valid_mask(inputs), feature, k):
            ids = inputs["input_ids"][prompt_index]
            tokens = [chat_tokenizer.decode([i]) for i in ids]
            pieces = [tok if j != position else f"[[{tok}]]" for j, tok in enumerate(tokens) if inputs["attention_mask"][prompt_index, j]]
            print(f"{value:7.0f}  {''.join(pieces)[5:]}")
    
    
    print(f"feature {FEATURE}: top activations on the held-out prompts ([[token]] is where it fires)")
    show_examples(heldout_acts, heldout_inputs, heldout_prompts)
    print("\nits narrative and near-miss activations:")
    narrative_acts = heldout_acts[~heldout_labels.to(device)]
    show_examples(narrative_acts, {k: v[~heldout_labels.to(device)] for k, v in heldout_inputs.items()}, heldout_prompts, k=2)
    show_examples(near_miss_acts, near_miss_inputs, near_miss_prompts, k=2)

# %%

if MAIN:
    YOUR_PROMPT = "Explain how a lighthouse keeper compiles the weather log into a database."
    your_scores, your_acts, your_inputs = score_prompts([YOUR_PROMPT])
    print(f"feature {FEATURE} fires at {your_scores[0, FEATURE]:.0f} on your prompt (typical technical: {heldout_scores[heldout_labels, FEATURE].median():.0f}, narrative: {heldout_scores[~heldout_labels, FEATURE].median():.0f})")
    if your_scores[0, FEATURE] > 0:
        show_examples(your_acts, your_inputs, [YOUR_PROMPT], k=3)

# %%

def direct_logit_attribution(direction: Float[Tensor, " d_model"], unembed: Float[Tensor, "vocab d_model"], k: int = 10):
    """The effect of one unit of `direction` on every token's logit, and the ids of the `k` tokens most raised and most lowered."""
    effects = unembed @ direction
    top = effects.topk(k).indices
    bottom = (-effects).topk(k).indices
    return top, bottom, effects


if MAIN:
    tests.test_direct_logit_attribution(direct_logit_attribution)

# %%

if MAIN:
    rms = float(neutral_resid[neutral_mask].norm(dim=-1).mean()) / d_model**0.5  # the final norm divides by the residual's root-mean-square
    unembed = chat_model.lm_head.weight.detach().float() * (1 + chat_model.model.norm.weight.detach().float()) * (100 / rms)
    direction = chat_sae["w_dec"][FEATURE]
    top_ids, bottom_ids, effects = direct_logit_attribution(direction, unembed, k=40)
    print("writes up:  ", [chat_tokenizer.decode([i]) for i in top_ids[:15]])
    print("writes down:", [chat_tokenizer.decode([i]) for i in bottom_ids[:15]])
    random_effects = (utils.random_directions(200, d_model, seed=0).to(device) @ unembed.T).abs().max(-1).values
    random_range = float(random_effects.median())
    print(f"the largest effect of a random unit direction is {random_range:.2f} (median over 200); this feature's: {effects.max():.2f} up and {effects.min():.2f} down")
    positive_ids = utils.readable_token_ids(chat_tokenizer, effects, True)
    negative_ids = utils.readable_token_ids(chat_tokenizer, effects, False)
    print("readable words it writes up:  ", [chat_tokenizer.decode([i]) for i in positive_ids])
    print("readable words it writes down:", [chat_tokenizer.decode([i]) for i in negative_ids])
    utils.plot_logit_effects(
        [chat_tokenizer.decode([i]) for i in positive_ids], effects[positive_ids].tolist(),
        [chat_tokenizer.decode([i]) for i in negative_ids], effects[negative_ids].tolist(), random_range,
    )

# %%

def steer_residual(resid: Float[Tensor, "batch pos d_model"], direction: Float[Tensor, " d_model"], coefficient: float) -> Float[Tensor, "batch pos d_model"]:
    """Add `coefficient` times `direction` to the residual stream at every position."""
    return resid + coefficient * direction


def ablate_feature(
    resid: Float[Tensor, "batch pos d_model"], feature_acts: Float[Tensor, "batch pos"], direction: Float[Tensor, " d_model"], fraction: float = 1.0
) -> Float[Tensor, "batch pos d_model"]:
    """Remove `fraction` of what the feature adds: subtract `fraction * feature_acts * direction`."""
    return resid - fraction * feature_acts[..., None] * direction


if MAIN:
    tests.test_steer_residual(steer_residual)
    tests.test_ablate_feature(ablate_feature)

# %%

def steering_dose_curve(measure, direction: Tensor, coefficients: list[float], steer_fn) -> np.ndarray:
    """(target score, perplexity) at each steering coefficient: an array of shape (len(coefficients), 2)."""
    rows = []
    for coefficient in coefficients:
        edit = lambda resid, c=coefficient: steer_fn(resid, direction, c)
        rows.append(measure(edit))
    return np.array(rows, dtype=float)


if MAIN:
    tests.test_steering_dose_curve(steering_dose_curve, steer_residual)

# %%

if MAIN:
    narrative_inputs = utils.tokenize(chat_tokenizer, prompt_sets["heldout"]["narrative"], device)
    technical_inputs = utils.tokenize(chat_tokenizer, prompt_sets["heldout"]["technical"], device)
    
    
    def target_score(logits: Tensor) -> float:
        """Mean logit of the words the feature writes up minus the mean logit of the words it writes down."""
        return float((logits[:, positive_ids].mean(-1) - logits[:, negative_ids].mean(-1)).mean())
    
    
    def measure(edit) -> tuple[float, float]:
        """(target score on held-out narrative prompts, perplexity on neutral text) with an edit of the residual stream."""
        target = target_score(utils.last_logits(chat_model, narrative_inputs, edit))
        perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: edit))
        return target, perplexity
    
    
    base_target, base_perplexity = measure(None)
    print(f"no edit: target score {base_target:.2f} on narrative prompts, perplexity {base_perplexity:.1f} on neutral text")
    
    COEFFICIENTS = [0, 50, 100, 200, 300]
    random_features = utils.density_matched_features(density, FEATURE, 5, seed=0)
    random_dirs = utils.random_directions(5, d_model, seed=0).to(device)
    curves = {"feature": steering_dose_curve(measure, direction, COEFFICIENTS, steer_residual)}
    curves["random feature"] = np.stack([steering_dose_curve(measure, chat_sae["w_dec"][f], COEFFICIENTS, steer_residual) for f in random_features])
    curves["random direction"] = np.stack([steering_dose_curve(measure, v, COEFFICIENTS, steer_residual) for v in random_dirs])
    
    
    def summarise(curve: np.ndarray, column: int, relative: bool):
        values = curve[..., column] - (base_target if relative else 0)
        return (values, values, values) if values.ndim == 1 else (values.mean(0), values.min(0), values.max(0))
    
    
    utils.plot_dose_curve(
        COEFFICIENTS,
        {name: summarise(curve, 0, True) for name, curve in curves.items()},
        {name: summarise(curve, 1, False) for name, curve in curves.items()},
        base_perplexity,
    )

# %%

if MAIN:
    rows = {"coefficient": COEFFICIENTS}
    rows["feature: change in target"] = (curves["feature"][:, 0] - base_target).round(2)
    rows["random features: mean change [min, max]"] = [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in zip(*summarise(curves["random feature"], 0, True))]
    rows["random directions: mean change"] = summarise(curves["random direction"], 0, True)[0].round(2)
    rows["feature: perplexity"] = curves["feature"][:, 1].round(1)
    rows["random features: mean perplexity"] = summarise(curves["random feature"], 1, False)[0].round(1)
    rows["random directions: mean perplexity"] = summarise(curves["random direction"], 1, False)[0].round(1)
    import pandas as pd
    
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    display(pd.DataFrame(rows).set_index("coefficient").T)

# %%

if MAIN:
    technical_resid = utils.residuals(chat_model, technical_inputs)
    technical_acts = utils.feature_activations(chat_sae, technical_resid)
    
    
    def ablation_effect(feature: int, fraction: float = 1.0) -> float:
        """Change in the target score on the technical prompts when `fraction` of one feature's contribution is removed."""
        edit = lambda resid: ablate_feature(resid, technical_acts[..., feature], chat_sae["w_dec"][feature], fraction)
        return target_score(utils.last_logits(chat_model, technical_inputs, edit)) - technical_base
    
    
    technical_base = target_score(utils.last_logits(chat_model, technical_inputs))
    ablated = ablation_effect(FEATURE)
    random_ablated = [ablation_effect(f) for f in random_features]
    print(f"target score on the technical prompts: {technical_base:.2f} (narrative: {base_target:.2f})")
    print(f"ablating feature {FEATURE}: {ablated:+.3f}; five random features of the same density: mean {np.mean(random_ablated):+.3f}, range [{min(random_ablated):+.3f}, {max(random_ablated):+.3f}]")

# %%

if MAIN:
    all_prompts = discovery_prompts + heldout_prompts + near_miss_prompts
    chat_inputs = utils.tokenize(chat_tokenizer, all_prompts, device)
    chat_mask = utils.valid_mask(chat_inputs)
    chat_all_resid = utils.residuals(chat_model, chat_inputs)
    chat_all_acts = utils.feature_activations(chat_sae, chat_all_resid)
    
    base_tokenizer, base_model = utils.load_gemma("base", device)
    base_inputs = utils.tokenize(base_tokenizer, all_prompts, device)
    assert t.equal(base_inputs["input_ids"], chat_inputs["input_ids"]), "the two models share a tokenizer"
    base_all_resid = utils.residuals(base_model, base_inputs)
    chat_norm, base_norm = chat_all_resid[chat_mask].norm(dim=-1).mean(), base_all_resid[chat_mask].norm(dim=-1).mean()
    base_rescaled = base_all_resid * (chat_norm / base_norm)
    for name, resid in (("chat model", chat_all_resid), ("base model, as it is", base_all_resid), ("base model, rescaled", base_rescaled)):
        acts = utils.feature_activations(chat_sae, resid)
        print(f"{name:<22} mean residual length {resid[chat_mask].norm(dim=-1).mean():6.0f}   L0 through the chat SAE: {(acts[chat_mask] > 0).float().sum(-1).mean():6.1f}")
    base_all_acts = utils.feature_activations(chat_sae, base_rescaled)

# %%

def feature_activation_shift(
    acts_a: Float[Tensor, "batch_a pos n_features"], mask_a: Bool[Tensor, "batch_a pos"],
    acts_b: Float[Tensor, "batch_b pos n_features"], mask_b: Bool[Tensor, "batch_b pos"],
) -> Float[Tensor, " n_features"]:
    """Firing rate of every feature in `b` minus its firing rate in `a`."""
    rate_a = (acts_a[mask_a] > 0).float().mean(0)
    rate_b = (acts_b[mask_b] > 0).float().mean(0)
    return rate_b - rate_a


if MAIN:
    tests.test_feature_activation_shift(feature_activation_shift)

# %%

if MAIN:
    shift = feature_activation_shift(chat_all_acts, chat_mask, base_all_acts, chat_mask).cpu()
    halves = t.randperm(len(all_prompts), generator=t.Generator().manual_seed(0)).to(device)
    half_a, half_b = halves[:85], halves[85:]
    control = feature_activation_shift(chat_all_acts[half_a], chat_mask[half_a], chat_all_acts[half_b], chat_mask[half_b]).cpu()
    print(f"largest |shift|, base against chat: {shift.abs().max():.2f}; between two halves of the prompts, one model: {control.abs().max():.2f}")
    print(f"features whose shift is larger than the control's largest: {int((shift.abs() > control.abs().max()).sum())}")
    rate_chat = (chat_all_acts[chat_mask] > 0).float().mean(0).cpu()
    rate_base = (base_all_acts[chat_mask] > 0).float().mean(0).cpu()
    print("features that change most (feature: chat rate -> base rate):")
    for f in shift.abs().topk(6).indices.tolist():
        print(f"  {f:>6}: {rate_chat[f]:.3f} -> {rate_base[f]:.3f}")
    utils.plot_shift(shift.numpy(), control.numpy())

# %%

if MAIN:
    held = slice(len(discovery_prompts), len(discovery_prompts) + len(heldout_prompts))
    chat_held = utils.prompt_feature_scores(chat_all_acts[held], chat_mask[held])[:, FEATURE]
    base_held = utils.prompt_feature_scores(base_all_acts[held], chat_mask[held])[:, FEATURE]
    for name, scores in (("chat model", chat_held), ("base model", base_held)):
        on_technical, on_narrative = int((scores[heldout_labels] > 0).sum()), int((scores[~heldout_labels] > 0).sum())
        print(f"{name}: held-out AUC {roc_auc(scores, heldout_labels):.3f}; fires on {on_technical}/40 technical, {on_narrative}/40 narrative; mean {scores[heldout_labels].mean():.0f} on technical")
    base_sae = load_gemma_scope_sae(utils.SAE_REPOS["base"], utils.SAE_REVISIONS["base"], utils.SAE_ARTIFACT)
    base_sae = {name: tensor.to(device) for name, tensor in base_sae.items()}
    cosine = t.nn.functional.normalize(base_sae["w_dec"], dim=-1) @ t.nn.functional.normalize(direction, dim=0)
    match = int(cosine.argmax())
    base_own = utils.prompt_feature_scores(utils.feature_activations(base_sae, base_all_resid[held]), chat_mask[held])[:, match]
    print(f"the base model's own SAE: closest decoder row is feature {match} (cosine {cosine.max():.2f}); its held-out AUC is {roc_auc(base_own, heldout_labels):.3f}")

# %%

if MAIN:
    OTHER_FEATURE = int(difference.topk(2).indices[1])
    other_auc = roc_auc(heldout_scores[:, OTHER_FEATURE], heldout_labels)
    other_null = permutation_null(heldout_scores[:, OTHER_FEATURE], heldout_labels, roc_auc, n=200)
    _, _, other_effects = direct_logit_attribution(chat_sae["w_dec"][OTHER_FEATURE], unembed, k=10)
    print(f"feature {OTHER_FEATURE}: held-out AUC {other_auc:.3f} (null: mean {other_null.mean():.3f}, largest {other_null.max():.3f})")
    print("writes up:  ", [chat_tokenizer.decode([i]) for i in other_effects.topk(10).indices])
    print("writes down:", [chat_tokenizer.decode([i]) for i in (-other_effects).topk(10).indices])

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking, Word
    
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",
        "Q4a": "",  # "yes" or "no"
        "Q4b": "",  # "a" to "e"
        "Q5": "",
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4a": "",
        "Q4b": "",
        "Q5": "",
    }

# %%

if MAIN:
    quiz = Quiz({
        "Q1": Interval("d", points=3),
        "Q2": Interval("c", points=4),
        "Q3": Interval("c", points=4),
        "Q4a": Word("yes", points=2, choices=("yes", "no")),
        "Q4b": Interval("e", points=4),
        "Q5": Interval("c", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    # Q1: held-out AUC on 40 new technical and 40 new narrative prompts
    quiz_prompts, quiz_labels = utils.prompts_and_labels(prompt_sets["quiz"])
    quiz_scores, _, _ = score_prompts(quiz_prompts)
    q1_value = roc_auc(quiz_scores[:, FEATURE], quiz_labels)
    print(f"Q1: AUC of feature {FEATURE} on 40 + 40 new prompts: {q1_value:.3f} (held-out set of Part 2: {heldout_auc:.3f})")
    
    # Q2: steering at -200
    q2_target = target_score(utils.last_logits(chat_model, narrative_inputs, lambda r: steer_residual(r, direction, -200.0)))
    q2_value = q2_target - base_target
    print(f"Q2: steering at -200 changes the target score by {q2_value:+.2f} (at +200: {curves['feature'][3, 0] - base_target:+.2f})")
    
    # Q3: ablating 50%
    q3_value = ablation_effect(FEATURE, 0.5)
    print(f"Q3: ablating half of the feature changes the target by {q3_value:+.3f} (all of it: {ablated:+.3f}; random features, half: {[round(ablation_effect(f, 0.5), 3) for f in random_features]})")
    
    # Q4: the base model through the chat SAE, on the held-out prompts
    q4_fires = int((base_held[heldout_labels] > 0).sum())
    q4_auc = roc_auc(base_held, heldout_labels)
    print(f"Q4: base model: feature fires on {q4_fires}/40 held-out technical prompts, AUC {q4_auc:.3f} (chat model: {int((chat_held[heldout_labels] > 0).sum())}/40, AUC {heldout_auc:.3f})")
    
    # Q5: perplexity at +400
    q5_perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: (lambda r: steer_residual(r, direction, 400.0))))
    q5_value = q5_perplexity - base_perplexity
    print(f"Q5: perplexity at +400: {q5_perplexity:.1f}, an increase of {q5_value:.1f} over {base_perplexity:.1f} (at +300: {curves['feature'][4, 1]:.1f})")
    
    utils.plot_quiz_runs(
        q1={"held-out": heldout_auc, "40 new": q1_value},
        q2={"+200": float(curves["feature"][3, 0] - base_target), "-200": q2_value},
        q3={"all": ablated, "half": q3_value},
        q4={"chat": heldout_auc, "base": q4_auc},
        q5={"no edit": base_perplexity, "+300": float(curves["feature"][4, 1]), "+400": q5_perplexity},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.6, 0.8, 0.88, 0.97], "Q2": [-2.0, -1.4, -0.8, -0.2], "Q3": [-0.45, -0.26, -0.10, -0.02], "Q4b": [0.6, 0.8, 0.88, 0.94], "Q5": [3, 8, 15, 40]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4b": q4_auc, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert quiz.questions["Q4a"].key == ("yes" if q4_fires >= 36 else "no"), "Q4a: the key disagrees with the run"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    if device.type == "cuda":
        print(f"Peak GPU memory of this whole run: {t.cuda.max_memory_allocated() / 2**30:.1f} GB")

# %%

if MAIN:
    firing = [p for p, s in zip(prompt_sets["heldout"]["narrative"] + near_miss_prompts, t.cat([heldout_scores[~heldout_labels, FEATURE], near_miss_scores[:, FEATURE]])) if s > 0]
    print("narrative and near-miss prompts that fire the feature:", *firing, sep="\n  ")
    YOUR_EDITS = [p for p in firing[:1]] + ["Explain how a baker watches the rain fall on the green leaves."]
    edit_scores, edit_acts, edit_inputs = score_prompts(YOUR_EDITS)
    for prompt, score in zip(YOUR_EDITS, edit_scores[:, FEATURE]):
        print(f"{score:6.0f}  {prompt}")

# %%

def greedy_token_search(distance, start_ids: Tensor, vocabulary: Tensor, steps: int = 50, n_candidates: int = 64, seed: int = 0):
    """Hill-climb on a prompt's tokens: swap one position at a time, keeping a swap only if it brings the prompt closer."""
    generator = t.Generator().manual_seed(seed)
    best = start_ids.clone()
    best_distance = float(distance(best[None])[0])
    history = [best_distance]
    for _ in range(steps):
        position = int(t.randint(len(best), (1,), generator=generator))
        tokens = vocabulary[t.randint(len(vocabulary), (n_candidates,), generator=generator)]
        candidates = best.repeat(n_candidates, 1)
        candidates[:, position] = tokens
        distances = distance(candidates)
        winner = int(distances.argmin())
        if float(distances[winner]) < best_distance:
            best, best_distance = candidates[winner].clone(), float(distances[winner])
        history.append(best_distance)
    return best, history


if MAIN:
    tests.test_greedy_token_search(greedy_token_search)

# %%

if MAIN:
    search_prompt = prompt_sets["heldout"]["narrative"][0]
    search_inputs = utils.tokenize(chat_tokenizer, [search_prompt], device)
    home_state = utils.residuals(chat_model, search_inputs)[0, -1]
    bos = int(chat_tokenizer.bos_token_id)
    vocabulary = t.arange(1000, 30000, device=device)
    
    
    def state_of_prompts(ids: Tensor) -> Tensor:
        """Layer-13 residual stream at the last token of each prompt in `ids` (shape (n, length)), BOS first."""
        batch = t.cat([t.full((len(ids), 1), bos, device=device), ids], dim=1)
        return utils.residuals(chat_model, {"input_ids": batch, "attention_mask": t.ones_like(batch)}, chunk=128)[:, -1]
    
    
    targets = {
        "unsteered state": home_state,
        f"steered +400 along feature {FEATURE}": home_state + 400 * direction,
        "steered +400 along a random direction": home_state + 400 * random_dirs[0],
    }
    start_ids = t.randint(1000, 30000, (8,), generator=t.Generator().manual_seed(0)).to(device)
    gaps = {}
    for name, target in targets.items():
        distance = lambda ids, target=target: (state_of_prompts(ids) - target).norm(dim=-1)
        best_ids, history = greedy_token_search(distance, start_ids, vocabulary, steps=50, n_candidates=64, seed=0)
        gaps[name] = history
        print(f"{name:<42} start {history[0]:7.0f}  after 50 swaps {history[-1]:7.0f}   ({history[-1] / float(target.norm()):.1%} of the target's length)   {chat_tokenizer.decode(best_ids)!r}")
    print(f"for scale: the steering shift itself has length 400, and the home state's length is {float(home_state.norm()):.0f}")

# %%
