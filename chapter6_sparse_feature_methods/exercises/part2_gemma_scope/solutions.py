# %%


import json
import math
import re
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

if MAIN:
    density = (neutral_acts[neutral_mask] > 0).float().mean(0)  # one number per feature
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
    matched_features = utils.density_matched_features(density, FEATURE)  # every feature that fires about as often as ours on neutral text
    heldout_auc = roc_auc(heldout_scores[:, FEATURE], heldout_labels)
    null = permutation_null(heldout_scores[:, FEATURE], heldout_labels, roc_auc, n=200)
    matched_aucs = np.array([roc_auc(heldout_scores[:, f], heldout_labels) for f in matched_features])
    matched_silent = int((heldout_scores[:, matched_features].max(0).values == 0).sum())
    technical_vs_near_miss = roc_auc(
        t.cat([heldout_scores[heldout_labels, FEATURE], near_miss_scores[:, FEATURE]]),
        t.tensor([True] * int(heldout_labels.sum()) + [False] * len(near_miss_prompts)),
    )
    print(f"held-out AUC of feature {FEATURE}: {heldout_auc:.3f}")
    print(f"  shuffled labels (200 shuffles): mean {null.mean():.3f}, largest {null.max():.3f}")
    print(f"  the {len(matched_features)} features of the same density: {matched_silent} never fire on these prompts (AUC 0.5); the rest run from {matched_aucs.min():.3f} to {matched_aucs.max():.3f}")
    print(f"  further from 0.5 than feature {FEATURE}: {int((np.abs(matched_aucs - 0.5) > abs(heldout_auc - 0.5)).sum())}")
    print(f"  technical prompts against the 10 near misses: {technical_vs_near_miss:.3f}")
    fires = lambda scores: int((scores[:, FEATURE] > 0).sum())
    print(f"the feature fires on {fires(heldout_scores[heldout_labels])} of 40 held-out technical prompts, {fires(heldout_scores[~heldout_labels])} of 40 narrative ones and {fires(near_miss_scores)} of 10 near misses")
    utils.plot_auc_with_null(heldout_auc, null.numpy(), matched_aucs, technical_vs_near_miss)

# %%

if MAIN:
    words_of = lambda prompt: re.findall("[a-z]+", prompt.lower())
    vocabulary = {kind: {word for prompt in prompts for word in words_of(prompt)} for kind, prompts in prompt_sets["discovery"].items()}
    word_list = vocabulary["technical"] - vocabulary["narrative"]
    count_words = lambda prompts: t.tensor([float(sum(word in word_list for word in words_of(prompt))) for prompt in prompts])
    print(f"{len(word_list)} words, for example {sorted(word_list)[::20]}")
    
    more_near_misses = utils.make_prompt_sets(n_near_miss=100)["near_miss"]  # the same shuffle as before, so it starts with our ten
    assert more_near_misses[:10] == near_miss_prompts
    for name, others in (("40 narrative prompts", prompt_sets["heldout"]["narrative"]), ("100 near misses", more_near_misses)):
        both, labels = prompt_sets["heldout"]["technical"] + others, t.arange(40 + len(others)) < 40
        feature_scores, word_scores = score_prompts(both)[0][:, FEATURE].cpu(), count_words(both)
        generator = t.Generator().manual_seed(0)
        redraw = lambda: t.cat([t.randint(40, (40,), generator=generator), 40 + t.randint(len(others), (len(others),), generator=generator)])
        leads = t.tensor([roc_auc(word_scores[drawn], labels) - roc_auc(feature_scores[drawn], labels) for drawn in (redraw() for _ in range(2000))])
        low, high = leads.quantile(t.tensor([0.025, 0.975])).tolist()
        feature_auc, list_auc = roc_auc(feature_scores, labels), roc_auc(word_scores, labels)
        print(f"40 held-out technical prompts against {name}: AUC of the word list {list_auc:.3f}, of the feature {feature_auc:.3f}")
        print(f"   the list leads by {list_auc - feature_auc:+.3f} (95% interval {low:+.3f} to {high:+.3f})")
        print(f"   of the {len(others)}, {int((word_scores[40:] > 0).sum())} contain a word from the list and {int((feature_scores[40:] > 0).sum())} fire the feature")

# %%

if MAIN:
    for prompt in ("Explain how a unit test compares two versions of a file.", "Explain how a beekeeper compares two versions of a file."):
        _, pair_acts, pair_inputs = score_prompts([prompt])
        fired = {chat_tokenizer.decode([token]): round(float(value)) for token, value in zip(pair_inputs["input_ids"][0, 1:], pair_acts[0, 1:, FEATURE]) if value > 0}
        print(f"{prompt}  the feature fires on: {fired or 'nothing'}")
    
    same_phrases, phrase_lengths = utils.same_phrases_two_subjects(chat_tokenizer)
    on_phrase = {}  # the largest activation on the phrase's own tokens, which are the last ones of the prompt: (phrase, subject)
    for kind, prompts in same_phrases.items():
        _, phrase_acts, _ = score_prompts(prompts)
        on_phrase[kind] = t.stack([values[-length:, FEATURE].max() for values, length in zip(phrase_acts, phrase_lengths)]).view(30, 4).cpu()
        print(f"after a {kind} subject, the feature fires on the phrase in {int((on_phrase[kind] > 0).sum())} of 120 prompts")
    gain = on_phrase["technical"].mean(1) - on_phrase["narrative"].mean(1)
    silent = t.cat([on_phrase["technical"], on_phrase["narrative"]], dim=1).max(1).values == 0
    print(f"of the 30 phrases, {int((gain > 0).sum())} get a higher mean activation after a technical subject, {int((gain < 0).sum())} after a narrative one, and {int(silent.sum())} get none after any subject")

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
    random_features = utils.draw_features(matched_features, 5, seed=1)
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
    rows["random directions: mean change [min, max]"] = [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in zip(*summarise(curves["random direction"], 0, True))]
    rows["feature: perplexity"] = curves["feature"][:, 1].round(1)
    rows["random features: mean perplexity [min, max]"] = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(*summarise(curves["random feature"], 1, False))]
    rows["random directions: mean perplexity [min, max]"] = [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(*summarise(curves["random direction"], 1, False))]
    import pandas as pd
    
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    display(pd.DataFrame(rows).set_index("coefficient").T)

# %%

if MAIN:
    directions = {
        "feature": direction[None],
        "matched": chat_sae["w_dec"][matched_features],
        "random": utils.random_directions(200, d_model, seed=0).to(device),
    }
    LABELS = {"matched": "features of the same density", "random": "random directions"}
    
    
    def contrast(logits: Tensor, up: list[int], down: list[int]) -> Tensor:
        """The mean logit of the words `up` minus the mean logit of the words `down`."""
        return logits[..., up].mean(-1) - logits[..., down].mean(-1)
    
    
    def steer_each(vectors: Tensor, keep, coefficient: float = 300) -> Tensor:
        """Steer the narrative prompts along each vector in turn, and stack what `keep` takes from the logits of each run."""
        edits = [lambda resid, v=v: steer_residual(resid, v, coefficient) for v in vectors]
        return t.stack([keep(utils.last_logits(chat_model, narrative_inputs, edit)).cpu() for edit in edits])
    
    
    # One run per direction. We keep the change of every token's logit, averaged over the 40 prompts.
    unsteered = utils.last_logits(chat_model, narrative_inputs)
    moved = {name: steer_each(vectors, lambda logits: (logits - unsteered).mean(0)) for name, vectors in directions.items()}
    
    away = {name: contrast(change, positive_ids, negative_ids).numpy() for name, change in moved.items()}
    print(f"feature {FEATURE} at +300: {away['feature'][0]:+.2f}")
    for name, label in LABELS.items():
        values = away[name]
        print(
            f"{len(values)} {label}: mean {values.mean():+.2f}, from {values.min():+.2f} to {values.max():+.2f}; "
            f"{(np.abs(values) > 1).sum()} move the target by more than 1, {(values > away['feature'][0]).sum()} raise it more than feature {FEATURE}"
        )
    furthest = np.argsort(-np.abs(away["matched"]))[:3]
    print("the features that move it furthest:", ", ".join(f"{matched_features[i]} ({away['matched'][i]:+.2f})" for i in furthest))
    utils.plot_against_feature(
        [("features of the same density", away["matched"], "random feature"), ("random directions", away["random"], "random direction")],
        away["feature"][0], f"change in the score on feature {FEATURE}'s words",
    )

# %%

def push_square(
    vectors: Float[Tensor, "direction d_model"],
    changes: Float[Tensor, "direction vocab"],
    unembed: Float[Tensor, "vocab d_model"],
    pick_words,
) -> Float[Tensor, "pushed owner"]:
    """Entry (i, j): how far a push along direction i moves the contrast between direction j's own words."""
    columns = []
    for vector in vectors:
        _, _, effects = direct_logit_attribution(vector, unembed)
        up, down = pick_words(effects, True), pick_words(effects, False)
        columns.append(changes[:, up].mean(-1) - changes[:, down].mean(-1))
    return t.stack(columns, dim=1)


if MAIN:
    tests.test_push_square(push_square)

# %%

if MAIN:
    pick_words = lambda effects, largest: utils.readable_token_ids(chat_tokenizer, effects, largest)
    
    # Feature 16 takes its place among the 76, in the order of their numbers. The random directions stay in the order we drew them.
    features = sorted([FEATURE, *matched_features])
    column = features.index(FEATURE)
    by_number = np.argsort([FEATURE, *matched_features])
    squares = {
        "matched": push_square(chat_sae["w_dec"][features], t.cat([moved["feature"], moved["matched"]])[by_number], unembed, pick_words),
        "random": push_square(directions["random"], moved["random"], unembed, pick_words),
    }
    own = {name: square.diagonal().numpy() for name, square in squares.items()}  # everyone on their own words
    own_16 = own["matched"][column]
    
    for i in range(2):
        random_word_effects = unembed @ directions["random"][i]
        up, down = pick_words(random_word_effects, True), pick_words(random_word_effects, False)
        print(f"random direction {i} moves its own words by {own['random'][i]:+.2f}: up {[chat_tokenizer.decode([w]) for w in up]}, down {[chat_tokenizer.decode([w]) for w in down]}")
    print(f"feature {FEATURE} moves its own words by {own_16:+.2f}; its direct effect alone predicts {3 * float(contrast(effects, positive_ids, negative_ids)):+.2f}")
    for name, values in (("matched", np.delete(own["matched"], column)), ("random", own["random"])):
        print(f"{len(values)} {LABELS[name]}, each on its own words: median {np.median(values):+.2f}; {(values > own_16).sum()} beat feature {FEATURE}")
    
    n = len(features)
    panels = {f"{n} features, in the order of their numbers": squares["matched"], f"{n} random directions, in the order we drew them": squares["random"][:n, :n]}
    own_wins = lambda square: int((square.argmax(0) == t.arange(n)).sum())  # columns in which nobody beats the owner of the words
    for name, square in panels.items():
        row_size = ((square.square().sum(1) - square.diagonal().square()) / (n - 1)).sqrt()  # root-mean-square of the row, without the diagonal
        print(f"{name}: the diagonal is the largest entry of its column in {own_wins(square)} of {n} columns (by chance: 1)")
        print(f"   the largest row sizes are {[round(float(size), 2) for size in row_size.topk(3).values]}, the median is {row_size.median():.2f}")
        print(f"   with every row divided by its size, the diagonal wins {own_wins(square / row_size[:, None])} columns")
    winners = squares["matched"].argmax(0)
    columns_lost = winners[winners != t.arange(n)].bincount(minlength=n)
    top_winners = {features[i]: int(columns_lost[i]) for i in columns_lost.topk(3).indices}
    print(f"of the {int(columns_lost.sum())} columns that the features' diagonal loses, three rows win {sum(top_winners.values())} (feature: columns): {top_winners}")
    utils.plot_push_squares(panels, column, FEATURE)

# %%

if MAIN:
    discovery_logits = {kind: utils.last_logits(chat_model, utils.tokenize(chat_tokenizer, prompt_sets["discovery"][kind], device)).mean(0) for kind in ("technical", "narrative")}
    class_gap = discovery_logits["technical"] - discovery_logits["narrative"]
    technical_words = utils.readable_token_ids(chat_tokenizer, class_gap, True)
    narrative_words = utils.readable_token_ids(chat_tokenizer, class_gap, False)
    print("higher on technical prompts:", [chat_tokenizer.decode([w]) for w in technical_words])
    print("higher on narrative prompts:", [chat_tokenizer.decode([w]) for w in narrative_words])
    print(f"words shared with feature {FEATURE}'s twelve: {len(set(technical_words + narrative_words) & set(positive_ids + negative_ids))}")
    
    # The same runs again, keeping one score per prompt: (direction, prompt)
    by_prompt = {name: steer_each(vectors, lambda logits: contrast(logits - unsteered, technical_words, narrative_words)).numpy() for name, vectors in directions.items()}
    neutral_ground = {name: scores.mean(1) for name, scores in by_prompt.items()}
    resample = np.random.default_rng(0).integers(40, size=(2000, 40))
    redrawn = {name: scores[:, resample].mean(-1) for name, scores in by_prompt.items()}  # (direction, resample)
    middle_95 = lambda values: "{:.2f} to {:.2f}".format(*np.quantile(values, [0.025, 0.975]))
    
    ours = neutral_ground["feature"][0]
    print(f"feature {FEATURE} at +300: {ours:+.2f} (95% interval {middle_95(redrawn['feature'])})")
    for name, label in LABELS.items():
        values, above = neutral_ground[name], (redrawn[name] > redrawn["feature"]).sum(0)
        print(f"  {(values > ours).sum()} of {len(values)} {label} beat it (interval {np.quantile(above, 0.025):.0f} to {np.quantile(above, 0.975):.0f}); they run from {values.min():+.2f} to {values.max():+.2f}, mean {values.mean():+.2f}")
    best = int(neutral_ground["matched"].argmax())
    print(f"the strongest is feature {matched_features[best]} ({neutral_ground['matched'][best]:+.2f}), with a held-out AUC of {matched_aucs[best]:.3f} in Part 2")
    heldout_gap = float(contrast(utils.last_logits(chat_model, technical_inputs) - unsteered, technical_words, narrative_words).mean())
    print(f"for scale: with no edit, this score is {heldout_gap:.1f} higher on the held-out technical prompts than on the narrative ones")
    utils.plot_against_feature(
        [("features of the same density", neutral_ground["matched"], "random feature"), ("random directions", neutral_ground["random"], "random direction")],
        ours, "change in the score on the words the prompts chose",
    )

# %%

if MAIN:
    technical_resid = utils.residuals(chat_model, technical_inputs)
    technical_acts = utils.feature_activations(chat_sae, technical_resid)
    
    
    technical_logits = utils.last_logits(chat_model, technical_inputs)
    technical_base = target_score(technical_logits)
    
    
    def ablation_effect(feature: int, fraction: float = 1.0, up: list[int] = positive_ids, down: list[int] = negative_ids) -> float:
        """Change in a score on the technical prompts (by default the target score) when `fraction` of one feature's contribution is removed."""
        edit = lambda resid: ablate_feature(resid, technical_acts[..., feature], chat_sae["w_dec"][feature], fraction)
        return float(contrast(utils.last_logits(chat_model, technical_inputs, edit) - technical_logits, up, down).mean())
    
    
    ablated = ablation_effect(FEATURE)
    matched_ablated = np.array([ablation_effect(f) for f in matched_features])
    prompts_fired = ((technical_acts > 0) & utils.valid_mask(technical_inputs)[..., None]).any(1).sum(0).cpu().numpy()  # for every feature
    matched_fired = prompts_fired[matched_features]
    print(f"target score on the technical prompts: {technical_base:.2f} (narrative: {base_target:.2f})")
    print(f"ablating feature {FEATURE}, which fires on {prompts_fired[FEATURE]} of the 40: {ablated:+.3f} (on the words the prompts chose: {ablation_effect(FEATURE, 1.0, technical_words, narrative_words):+.3f})")
    silent, firing = matched_ablated[matched_fired == 0], matched_ablated[matched_fired > 0]
    print(f"{len(silent)} features of the same density never fire on these prompts: every effect is between {silent.min():+.3f} and {silent.max():+.3f}")
    print(f"{len(firing)} fire on at least one: mean {firing.mean():+.3f}, from {firing.min():+.3f} to {firing.max():+.3f}; {(np.abs(firing) > 0.1).sum()} move the target by more than 0.1")
    largest = np.argsort(-np.abs(matched_ablated))[:4]
    print("the features that move it furthest:", ", ".join(f"{matched_features[i]} ({matched_ablated[i]:+.3f}, fires on {matched_fired[i]})" for i in largest))
    utils.plot_ablations(matched_fired, matched_ablated, matched_features, int(prompts_fired[FEATURE]), ablated)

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
    base_model = base_sae = None  # we don't need them again, and they take up 2 GB
    t.cuda.empty_cache()
    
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
        "Q2": Interval("a", points=4),
        "Q3": Interval("b", points=4),
        "Q4a": Word("yes", points=2, choices=("yes", "no")),
        "Q4b": Interval("e", points=4),
        "Q5": Interval("c", points=5),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    chat_all_acts = base_all_acts = acts = None  # Part 5's activations: we don't need them again, and they take up GPU memory
    t.cuda.empty_cache()
    
    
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
    q3_other = int(np.abs(matched_ablated).argmax())  # the control whose removal moved the target most
    print(
        f"Q3: ablating half of the feature changes the target by {q3_value:+.3f} (all of it: {ablated:+.3f}); "
        f"feature {matched_features[q3_other]}: half {ablation_effect(matched_features[q3_other], 0.5):+.3f}, all {matched_ablated[q3_other]:+.3f}"
    )
    
    # Q4: the base model's residual stream through the chat SAE, without the rescaling
    raw_held = utils.prompt_feature_scores(utils.feature_activations(chat_sae, base_all_resid[held]), chat_mask[held])[:, FEATURE]
    q4_technical, q4_narrative = int((raw_held[heldout_labels] > 0).sum()), int((raw_held[~heldout_labels] > 0).sum())
    q4_auc, rescaled_auc = roc_auc(raw_held, heldout_labels), roc_auc(base_held, heldout_labels)
    print(f"Q4: without the rescaling, the feature fires on {q4_technical}/40 technical and {q4_narrative}/40 narrative prompts, AUC {q4_auc:.3f} (rescaled: {rescaled_auc:.3f})")
    
    # Q5: perplexity at +400
    q5_perplexity = math.exp(utils.mean_cross_entropy(chat_model, neutral, lambda start, end: (lambda r: steer_residual(r, direction, 400.0))))
    q5_value = q5_perplexity - base_perplexity
    print(f"Q5: perplexity at +400: {q5_perplexity:.1f}, an increase of {q5_value:.1f} over {base_perplexity:.1f} (at +300: {curves['feature'][4, 1]:.1f})")
    
    utils.plot_quiz_runs(
        q1={"held-out": heldout_auc, "40 new": q1_value},
        q2={"+200": float(curves["feature"][3, 0] - base_target), "-200": q2_value},
        q3={"all": ablated, "half": q3_value},
        q4={"rescaled": rescaled_auc, "as it is": q4_auc},
        q5={"no edit": base_perplexity, "+300": float(curves["feature"][4, 1]), "+400": q5_perplexity},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.6, 0.8, 0.88, 0.97], "Q2": [-0.80, -0.25, 0.25, 0.80], "Q3": [-0.26, -0.10, -0.02, 0.02], "Q4b": [0.6, 0.9, 0.95, 0.98], "Q5": [3, 8, 15, 40]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4b": q4_auc, "Q5": q5_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert quiz.questions["Q4a"].key == ("yes" if q4_narrative >= 10 else "no"), "Q4a: the key disagrees with the run"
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
