# %%


import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from IPython.display import display

chapter = "chapter8_automated_circuits"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / "part6_sparse_feature_circuits"
if str(exercises_dir) not in sys.path:
    sys.path.insert(0, str(exercises_dir))

import part6_sparse_feature_circuits.tests as tests
import part6_sparse_feature_circuits.utils as utils

MAIN = __name__ == "__main__"
device = "cuda" if t.cuda.is_available() else "cpu"
t.manual_seed(0)
print(f"torch={t.__version__} | device={device}")

# %%

if MAIN:
    model = utils.load_gpt2(device)
    are_id, is_id = utils.token_id(model, " are"), utils.token_id(model, " is")

    def metric_fn(logits):
        return utils.agreement_metric(logits, are_id, is_id)

    for text in ("The keys to the cabinet", "The key to the cabinet"):
        with t.no_grad():
            probs = model(text)[0, -1].softmax(-1)
        top = ", ".join(f"{model.to_string(i)!r} {probs[i]:.1%}" for i in probs.topk(5).indices)
        print(f"{text!r}: are {probs[are_id]:.1%}, is {probs[is_id]:.1%}   (top 5: {top})")

    N_PAIRS = 100
    find_plural, find_singular = utils.agreement_prompts(model, utils.DISCOVERY_NOUNS, n=N_PAIRS, seed=0)
    test_plural, test_singular = utils.agreement_prompts(model, utils.HELDOUT_NOUNS, n=N_PAIRS, seed=1)
    for name, plural, singular in (
        ("discovery", find_plural, find_singular),
        ("held-out", test_plural, test_singular),
    ):
        with t.no_grad():
            m_p, m_s = metric_fn(model(plural)), metric_fn(model(singular))
        print(
            f"{name:9s} pairs: mean metric {m_p.mean():+.2f} after a plural subject (above 0 on {(m_p > 0).float().mean():.0%}), "
            f"{m_s.mean():+.2f} after a singular one (below 0 on {(m_s < 0).float().mean():.0%})"
        )

# %%

def recovered_share(m_patched: t.Tensor, m_plural: t.Tensor, m_singular: t.Tensor) -> float:
    """Share of the plural-minus-singular gap in the mean metric that a patched singular run gets back."""
    return ((m_patched.mean() - m_singular.mean()) / (m_plural.mean() - m_singular.mean())).item()


if MAIN:

    @t.no_grad()
    def metric_from(resid: t.Tensor, layer: int) -> t.Tensor:
        """Continue GPT-2 from `resid`, the residual stream before block `layer`. Returns the metric per prompt."""
        return metric_fn(utils.logits_from(model, resid, layer))

    find_plural_resid = utils.resid_cache(model, find_plural)
    find_singular_resid = utils.resid_cache(model, find_singular)
    print(f"{len(find_plural_resid)} layers, each {tuple(find_plural_resid[0].shape)}")

# %%

def rescue_map(metric_from, plural_resid: dict[int, t.Tensor], singular_resid: dict[int, t.Tensor]) -> t.Tensor:
    """Recovered share for each (layer, position) when only that residual vector comes from the plural run."""
    m_plural, m_singular = metric_from(plural_resid[0], 0), metric_from(singular_resid[0], 0)
    shares = t.zeros(len(singular_resid), singular_resid[0].shape[1])
    for layer in range(shares.shape[0]):
        for position in range(shares.shape[1]):
            patched = singular_resid[layer].clone()
            patched[:, position] = plural_resid[layer][:, position]
            shares[layer, position] = recovered_share(metric_from(patched, layer), m_plural, m_singular)
    return shares


if MAIN:
    tests.test_rescue_map(rescue_map)

# %%

if MAIN:
    route = rescue_map(metric_from, find_plural_resid, find_singular_resid)
    token_names = ["The", "key(s)", "to, near, ...", "the", "cabinet, ..."]
    fig = utils.plot_token_map(
        route[:, 1:], token_names, title=f'Rescue of "The key to the cabinet" (mean of {N_PAIRS} sentences)'
    )
    plt.show()

# %%

if MAIN:
    my_plural = "The dogs on the old wooden bridge"
    my_singular = "The dog on the old wooden bridge"

    mine = [model.to_tokens(text) for text in (my_plural, my_singular)]
    assert mine[0].shape == mine[1].shape, f"different lengths: {mine[0].shape[1]} and {mine[1].shape[1]} tokens"
    my_route = rescue_map(metric_from, *[utils.resid_cache(model, tokens) for tokens in mine])
    my_names = [model.to_string(token) for token in mine[1][0, 1:]]
    fig = utils.plot_token_map(my_route[:, 1:], my_names, title=f'Rescue of "{my_singular}"')
    plt.show()

# %%

def sae_nodes_with_error(sae, resid: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Split `resid` (batch, seq, d_model) into SAE features (batch, seq, d_sae) and an error node like `resid`."""
    features = sae.encode(resid)
    error = resid - sae.decode(features)
    return features, error


if MAIN:
    tests.test_sae_nodes_with_error(sae_nodes_with_error)

# %%

if MAIN:
    STOP_LAYER, STOP_POSITION = 5, 2 + 1  # block 5, the token after the noun (0 is the start token)
    saes = utils.load_saes(device)
    sae = saes[STOP_LAYER]
    test_plural_resid = utils.resid_cache(model, test_plural)
    test_singular_resid = utils.resid_cache(model, test_singular)
    m_plural = metric_from(test_plural_resid[0], 0)
    m_singular = metric_from(test_singular_resid[0], 0)

    f_plural, e_plural = sae_nodes_with_error(sae, test_plural_resid[STOP_LAYER][:, STOP_POSITION])
    f_singular, e_singular = sae_nodes_with_error(sae, test_singular_resid[STOP_LAYER][:, STOP_POSITION])
    pushes = {
        "the whole token": test_plural_resid[STOP_LAYER][:, STOP_POSITION] - test_singular_resid[STOP_LAYER][:, STOP_POSITION],
        "its features": (f_plural - f_singular) @ sae.W_dec,
        "its error node": e_plural - e_singular,
    }
    parts = {}
    for name, push in pushes.items():
        patched = test_singular_resid[STOP_LAYER].clone()
        patched[:, STOP_POSITION] += push
        m = metric_from(patched, STOP_LAYER)
        parts[name] = recovered_share(m, m_plural, m_singular)
        print(f"{name:16s} recovered share {parts[name]:.2f}, GPT-2 now prefers ' are' on {(m > 0).float().mean():.0%} of the singular sentences")

# %%

def single_feature_rescues(metric_from, sae, plural_resid, singular_resid, layer, position, candidates) -> t.Tensor:
    """Recovered share for each candidate feature when only that feature gets its plural-run value at `position`."""
    m_plural, m_singular = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    delta = sae.encode(plural_resid[:, position]) - sae.encode(singular_resid[:, position])
    shares = []
    for feature in candidates.tolist():
        patched = singular_resid.clone()
        patched[:, position] += delta[:, feature, None] * sae.W_dec[feature]
        shares.append(recovered_share(metric_from(patched, layer), m_plural, m_singular))
    return t.tensor(shares)


if MAIN:
    tests.test_single_feature_rescues(single_feature_rescues)

# %%

if MAIN:
    find_plural_f = sae.encode(find_plural_resid[STOP_LAYER][:, STOP_POSITION])
    find_singular_f = sae.encode(find_singular_resid[STOP_LAYER][:, STOP_POSITION])
    changed = ((find_plural_f - find_singular_f).abs() > 1e-3).float().mean(0)
    candidates = (changed > 0.3).nonzero().squeeze(1)
    solo = single_feature_rescues(
        metric_from,
        sae,
        find_plural_resid[STOP_LAYER],
        find_singular_resid[STOP_LAYER],
        STOP_LAYER,
        STOP_POSITION,
        candidates,
    )
    order = solo.argsort(descending=True)
    ranked = candidates[order.to(device)]
    print(f"{len(candidates)} of {sae.cfg.d_sae} features differ on more than 30% of the discovery pairs")
    rows = []
    for feature, share in list(zip(ranked.tolist(), solo[order].tolist()))[:10]:
        words = (sae.W_dec[feature] @ model.W_U).topk(5).indices
        rows.append(
            {
                "feature": feature,
                "share alone": round(share, 3),
                "mean, plural": round(find_plural_f[:, feature].mean().item(), 1),
                "mean, singular": round(find_singular_f[:, feature].mean().item(), 1),
                "raises these words": " ".join(repr(model.to_string(word)) for word in words),
            }
        )
    with pd.option_context("display.max_colwidth", 90, "display.width", 160):
        display(pd.DataFrame(rows).set_index("feature"))

# %%

def rescue_with_controls(
    metric_from, sae, plural_resid, singular_resid, layer, position, ranked, k, donor, generator, draws=20
) -> dict:
    """Recovered shares when `k` features at `position` are given new values in the singular run, and four variants."""
    m_plural, m_singular = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    f_plural = sae.encode(plural_resid[:, position])
    f_singular = sae.encode(singular_resid[:, position])

    def share(new_values, ids, where):
        patched = singular_resid.clone()
        patched[:, where] += (new_values - f_singular)[:, ids] @ sae.W_dec[ids]
        return recovered_share(metric_from(patched, layer), m_plural, m_singular)

    top = ranked[:k]
    shuffles = [t.randperm(len(ranked), generator=generator)[:k].to(ranked.device) for _ in range(draws)]
    return {
        "top features": share(f_plural, top, position),
        "one word later": share(f_plural, top, position + 1),
        "random features": [share(f_plural, ranked[shuffle], position) for shuffle in shuffles],
        "other singular": share(f_singular[donor], top, position),
        "other plural": share(f_plural[donor], top, position),
    }


if MAIN:
    tests.test_rescue_with_controls(rescue_with_controls)

# %%

if MAIN:
    donor = (t.arange(N_PAIRS, device=device) + 7) % N_PAIRS  # seven rows on: always a different noun
    generator = t.Generator().manual_seed(0)
    sizes_k = [1, 2, 3, 5, 10, 20, len(ranked)]
    rescues = {
        k: rescue_with_controls(
            metric_from,
            sae,
            test_plural_resid[STOP_LAYER],
            test_singular_resid[STOP_LAYER],
            STOP_LAYER,
            STOP_POSITION,
            ranked,
            k,
            donor,
            generator,
        )
        for k in sizes_k
    }
    table = pd.DataFrame(rescues).T
    table["random features"] = [np.mean(values) for values in table["random features"]]
    display(table.astype(float).round(3).rename_axis("k"))
    draws_10 = rescues[10]["random features"]
    print(f"20 random sets of ten: {min(draws_10):.3f} to {max(draws_10):.3f}")
    fig = utils.plot_rescues(rescues, whole_token=parts["the whole token"], error_node=parts["its error node"])
    plt.show()

# %%

if MAIN:
    strength = 1.0  # play with this: what do you expect from 2.0, and from 4.0?

    rows = {}
    for preposition in utils.PREPOSITIONS:
        one_plural, one_singular = [
            utils.resid_cache(model, model.to_tokens(f"The {noun} {preposition} the cabinet"))[STOP_LAYER]
            for noun in ("keys", "key")
        ]
        change = sae.encode(one_plural[:, STOP_POSITION]) - sae.encode(one_singular[:, STOP_POSITION])
        with_ten, with_whole = one_singular.clone(), one_singular.clone()
        with_ten[:, STOP_POSITION] += strength * change[:, ranked[:10]] @ sae.W_dec[ranked[:10]]
        with_whole[:, STOP_POSITION] = one_plural[:, STOP_POSITION]
        rows[f"The key {preposition} the cabinet"] = {
            "untouched": metric_from(one_singular, STOP_LAYER).item(),
            "ten features written": metric_from(with_ten, STOP_LAYER).item(),
            "whole word written": metric_from(with_whole, STOP_LAYER).item(),
            '"The keys ..."': metric_from(one_plural, STOP_LAYER).item(),
        }
    print("logit(' are') - logit(' is'). Above 0, GPT-2 prefers ' are'.")
    display(pd.DataFrame(rows).T.round(2))

# %%

plural_no_s: list[str] = ["men", "women", "children", "people", "feet", "teeth", "mice", "police", "cattle"]
singular_with_s: list[str] = ["bus", "boss", "glass", "class", "gas", "virus", "lens", "dress", "actress"]

if MAIN:
    tests.test_noun_lists(plural_no_s, singular_with_s, lambda word: utils.is_one_token(model, word))

# %%

if MAIN:
    ordinary = ["keys", "teachers", "key", "teacher"]
    nouns = ordinary[:2] + plural_no_s + ordinary[2:] + singular_with_s
    readout, verdicts = [], []
    for noun in nouns:
        tokens = model.to_tokens([f"The {noun} {preposition} the garden" for preposition in utils.PREPOSITIONS])
        resid = utils.resid_cache(model, tokens)[STOP_LAYER]
        readout.append(sae.encode(resid[:, STOP_POSITION])[:, ranked[:5]].mean(0).cpu())
        verdicts.append(metric_from(resid, STOP_LAYER).mean().item())
    fig = utils.plot_noun_test(
        t.stack(readout), verdicts, nouns, ranked[:5].tolist(), n_plural=2 + len(plural_no_s)
    )
    plt.show()

# %%

def layer_node_scores(sae, plural_resid: t.Tensor, singular_resid: t.Tensor, grad: t.Tensor):
    """Attribution score of every feature (seq, d_sae) and error node (seq,) at one layer."""
    f_plural, e_plural = sae_nodes_with_error(sae, plural_resid)
    f_singular, e_singular = sae_nodes_with_error(sae, singular_resid)
    feature_scores = ((f_plural - f_singular) * (grad @ sae.W_dec.T)).mean(0)
    error_scores = ((e_plural - e_singular) * grad).sum(-1).mean(0)
    return feature_scores, error_scores


if MAIN:
    tests.test_layer_node_scores(layer_node_scores)

# %%

def ig_node_scores(model, saes, plural_tokens, singular_tokens, metric_fn, steps: int = 10):
    """Node changes times path-averaged gradients: a list of feature scores by layer, and error scores (layers, seq)."""
    grads = None
    for k in range(steps):
        step_grads = utils.resid_gradients_at(model, plural_tokens, singular_tokens, (k + 0.5) / steps, metric_fn)
        grads = step_grads if grads is None else {layer: grads[layer] + step_grads[layer] for layer in grads}
    plural = utils.resid_cache(model, plural_tokens)
    singular = utils.resid_cache(model, singular_tokens)
    feature_scores, error_scores = [], []
    for layer, sae in enumerate(saes):
        f_scores, e_scores = layer_node_scores(sae, plural[layer], singular[layer], grads[layer] / steps)
        feature_scores.append(f_scores)
        error_scores.append(e_scores)
    return feature_scores, t.stack(error_scores)


if MAIN:
    feature_scores, error_scores = ig_node_scores(model, saes, find_plural, find_singular, metric_fn)
    find_gap = (metric_from(find_plural_resid[0], 0) - metric_from(find_singular_resid[0], 0)).mean().item()
    by_token = t.stack([scores.sum(-1) for scores in feature_scores]).cpu()
    n_scored = sum(int((scores != 0).sum()) for scores in feature_scores)
    print(f"measured gap on the discovery pairs: {find_gap:.2f}. {n_scored} features have a score that isn't exactly 0")
    fig = utils.plot_score_maps(by_token[:, 1:] / find_gap, error_scores[:, 1:].cpu() / find_gap, token_names)
    plt.show()

# %%

if MAIN:
    check = slice(0, 60)
    flat_scores = t.cat([s.flatten() for s in feature_scores])
    top_flat = flat_scores.abs().topk(25).indices
    active_flat = (flat_scores.abs() > 1e-3).nonzero().squeeze(1)
    generator = t.Generator().manual_seed(0)
    random_flat = active_flat[t.randperm(len(active_flat), generator=generator)[:25].to(device)]
    seq_len, d_sae = feature_scores[0].shape

    def flat_to_node(index: int) -> tuple[int, int, int]:
        layer, rest = divmod(index, seq_len * d_sae)
        position, feature = divmod(rest, d_sae)
        return layer, position, feature

    nodes_checked = [flat_to_node(i) for i in t.cat([top_flat, random_flat]).tolist()]
    exact_effects = utils.exact_node_effects(
        model, saes, find_plural[check], find_singular[check], nodes_checked, metric_fn
    )
    check_scores, _ = ig_node_scores(model, saes, find_plural[check], find_singular[check], metric_fn, steps=10)
    estimates = t.stack([check_scores[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    pearson = np.corrcoef(estimates.numpy(), exact_effects.cpu().numpy())[0, 1]
    print(f"Pearson correlation of IG score with exact patching over {len(nodes_checked)} nodes: {pearson:.3f}")
    print(f"mean over the top 25: score {estimates[:25].mean():.2f}, exact effect {exact_effects[:25].mean():.2f}")

    fig, ax = plt.subplots(figsize=(5.2, 5), constrained_layout=True)
    ax.scatter(exact_effects.cpu()[:25], estimates[:25], color="#2a6f97", label="top 25 by score")
    ax.scatter(exact_effects.cpu()[25:], estimates[25:], color="#c8553d", label="25 random active nodes")
    ax.axline((0, 0), slope=1, color="gray", lw=1)
    ax.set(
        xlabel="exact effect of patching this one feature",
        ylabel="IG score",
        title="Node scores against exact patching",
    )
    ax.legend(frameon=False)
    plt.show()

# %%

def restrict_to_graph(
    sae, resid, keep_features, keep_error, singular_features, singular_error, fixed_error=None
) -> t.Tensor:
    """The layer's residual with every node outside the graph replaced by its value from the singular run."""
    features, error = sae_nodes_with_error(sae, resid)
    if fixed_error is not None:
        error = fixed_error
    features = t.where(keep_features, features, singular_features)
    error = t.where(keep_error[..., None], error, singular_error)
    return sae.decode(features) + error


if MAIN:
    tests.test_restrict_to_graph(restrict_to_graph)

# %%

class GraphRunner:
    """Runs GPT-2 on plural sentences with only a graph's nodes free. All others are held at their singular value."""

    def __init__(self, model, saes, plural_tokens, singular_tokens, metric_fn):
        self.model, self.saes, self.tokens, self.metric_fn = model, saes, plural_tokens, metric_fn
        singular, plural = utils.resid_cache(model, singular_tokens), utils.resid_cache(model, plural_tokens)
        self.singular_nodes = [sae_nodes_with_error(sae, singular[layer]) for layer, sae in enumerate(saes)]
        self.plural_errors, self.moved, self.plural_norms = [], [], []
        for layer, sae in enumerate(saes):
            features, error = sae_nodes_with_error(sae, plural[layer])
            self.plural_errors.append(error)
            self.moved.append((features - self.singular_nodes[layer][0]).abs().mean(0) > 0)
            self.plural_norms.append(plural[layer][:, 1:].norm(dim=-1).mean())
        self.nothing = [t.zeros_like(moved) for moved in self.moved]
        self.no_errors = t.zeros(len(saes), plural_tokens.shape[1], dtype=t.bool, device=plural_tokens.device)
        with t.no_grad():
            self.m_full = metric_fn(model(plural_tokens)).mean().item()
        self.m_empty = self.run(self.nothing, self.no_errors).mean().item()

    @t.inference_mode()
    def run(self, masks, error_mask, fixed_errors: bool = False) -> t.Tensor:
        """Metric per prompt. Also stores `norm_ratio`: each layer's residual norm relative to the plain plural run."""
        self.norm_ratio = []

        def hook(resid, hook):
            layer = hook.layer()
            fixed = self.plural_errors[layer] if fixed_errors else None
            nodes = self.singular_nodes[layer]
            new = restrict_to_graph(self.saes[layer], resid, masks[layer], error_mask[layer], *nodes, fixed)
            self.norm_ratio.append((new[:, 1:].double().norm(dim=-1).mean() / self.plural_norms[layer]).item())
            return new

        hooks = [(f"blocks.{layer}.hook_resid_pre", hook) for layer in range(len(self.saes))]
        return self.metric_fn(self.model.run_with_hooks(self.tokens, fwd_hooks=hooks))

    def faithfulness(self, masks, error_mask, fixed_errors: bool = False) -> float:
        """Share of the plural-minus-singular gap that the graph keeps."""
        m = self.run(masks, error_mask, fixed_errors).mean().item()
        return (m - self.m_empty) / (self.m_full - self.m_empty)


def random_graph_like(masks: list[t.Tensor], pool: list[t.Tensor], generator: t.Generator) -> list[t.Tensor]:
    """A random graph with as many features as `masks`, drawn without repetition from the features in `pool`."""
    total = sum(int(m.sum()) for m in masks)
    flat_pool = t.cat([p.flatten() for p in pool])
    in_pool = flat_pool.nonzero().squeeze(1)
    chosen = in_pool[t.randperm(len(in_pool), generator=generator)[:total].to(in_pool.device)]
    flat = t.zeros_like(flat_pool)
    flat[chosen] = True
    return [piece.reshape(m.shape) for piece, m in zip(flat.split([m.numel() for m in masks]), masks)]


def compare_graphs(runner, graph, pool, all_err, generator, draws=10, fixed_errors=False):
    """Scores for the selected features alone, for the same features with all errors, and for each random draw."""
    alone = runner.faithfulness(graph, ~all_err, fixed_errors)
    with_errors = runner.faithfulness(graph, all_err, fixed_errors)
    random_scores = [
        runner.faithfulness(random_graph_like(graph, pool, generator), all_err, fixed_errors) for _ in range(draws)
    ]
    return alone, with_errors, random_scores

# %%

if MAIN:
    runner = GraphRunner(model, saes, test_plural, test_singular, metric_fn)
    all_err = t.ones_like(runner.no_errors)
    pool = runner.moved
    by_score = flat_scores.abs().argsort(descending=True, stable=True)
    sizes = [10, 30, 100, 300, 1000, 3000, 10000]

    def top_k_graph(k: int) -> list[t.Tensor]:
        """The k features with the largest absolute scores, as one mask per layer."""
        selected = t.zeros_like(flat_scores, dtype=t.bool)
        selected[by_score[:k]] = True
        return [mask.reshape(seq_len, d_sae) for mask in selected.split(seq_len * d_sae)]

    def sweep(fixed_errors: bool) -> pd.DataFrame:
        """Faithfulness for every graph size, with the error nodes either recomputed or fixed."""
        generator = t.Generator().manual_seed(0)
        rows = []
        for k in sizes:
            alone, with_errors, draws = compare_graphs(
                runner, top_k_graph(k), pool, all_err, generator, fixed_errors=fixed_errors
            )
            rows.append(
                {
                    "top-k alone": alone,
                    "top-k + errors": with_errors,
                    "random + errors": np.mean(draws),
                    "random min": min(draws),
                    "random max": max(draws),
                }
            )
        return pd.DataFrame(rows, index=pd.Index(sizes, name="k"))

    first_sweep = sweep(fixed_errors=False)
    errors_only = runner.faithfulness(runner.nothing, all_err)
    print(f"error nodes only, no features: faithfulness {errors_only:.2f}")
    display(first_sweep.round(3))
    fig = utils.plot_sweep(first_sweep, errors_only, "Faithfulness against graph size")
    plt.show()

# %%

def blank_model_score(b_U: t.Tensor, are_id: int, is_id: int, m_full: float, m_empty: float) -> float:
    """Faithfulness of a model whose final residual stream carries nothing, so that its logits are just `b_U`."""
    m_blank = (b_U[are_id] - b_U[is_id]).item()
    return (m_blank - m_empty) / (m_full - m_empty)


if MAIN:
    tests.test_blank_model_score(blank_model_score)

# %%

if MAIN:
    blank = blank_model_score(model.b_U, are_id, is_id, runner.m_full, runner.m_empty)
    no_preference = -runner.m_empty / (runner.m_full - runner.m_empty)
    print(f"a model that only outputs its bias would score {blank:.2f}")
    print(f"a model with logit(' are') = logit(' is') would score {no_preference:.2f}\n")
    ratios = {}
    for name, graph, errors, fixed in (
        ("errors only", runner.nothing, all_err, False),
        ("top 1000 + errors", top_k_graph(1000), all_err, False),
        ("top 1000 + fixed errors", top_k_graph(1000), all_err, True),
        ("top 1000 alone", top_k_graph(1000), ~all_err, False),
    ):
        m = runner.run(graph, errors, fixed)
        ratios[name] = runner.norm_ratio
        print(f"{name:24s} first six sentences: {' '.join(f'{value:6.2f}' for value in m[:6].tolist())}")
        print(f"{'':24s} norm ratio by layer:  {' '.join(f'{value:.2g}' for value in runner.norm_ratio)}")
    fig = utils.plot_norm_ratios(ratios)
    plt.show()

# %%

if MAIN:
    fixed_sweep = sweep(fixed_errors=True)
    fixed_errors_only = runner.faithfulness(runner.nothing, all_err, fixed_errors=True)
    healthy = {}
    for k in sizes:
        for name, errors in (("top-k alone", ~all_err), ("top-k + errors", all_err)):
            runner.run(top_k_graph(k), errors, fixed_errors=True)
            healthy.setdefault(f"norm, {name}", []).append(max(runner.norm_ratio))
    for name, values in healthy.items():
        fixed_sweep[name] = values
    print(f"fixed error nodes only, no features: faithfulness {fixed_errors_only:.2f}")
    with pd.option_context("display.float_format", "{:.3g}".format, "display.width", 160):
        display(fixed_sweep)
    fig = utils.plot_sweep(fixed_sweep, fixed_errors_only, "The same sweep with fixed error nodes", norm_limit=2.0)
    plt.show()

# %%

def train_probe(x: t.Tensor, y: t.Tensor, steps: int = 300) -> tuple[t.Tensor, t.Tensor]:
    """Logistic-regression probe on raw activations: returns (w (d,), b scalar) with logit = x @ w + b."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w = t.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = t.zeros((), device=x.device, requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y.float()) + 1e-3 * (w**2).sum()
        loss.backward()
        optimizer.step()
    w_raw = (w / std).detach()
    return w_raw, (b - w_raw @ mean).detach()


if MAIN:
    tests.test_train_probe(train_probe)

# %%

if MAIN:
    SHIFT_LAYER = 8
    train_texts, train_prof, train_gender = utils.bios_slice("train", max_per_group=1000)
    test_texts, test_prof, test_gender = utils.bios_slice("test", max_per_group=250)
    biased = ((train_prof == 1) & (train_gender == 0)) | ((train_prof == 0) & (train_gender == 1))
    biased_texts = [text for text, keep in zip(train_texts, biased.tolist()) if keep]
    sae_shift = saes[SHIFT_LAYER]
    x_train, f_train = utils.pooled_bios_activations(model, sae_shift, biased_texts, SHIFT_LAYER)
    x_test, f_test = utils.pooled_bios_activations(model, sae_shift, test_texts, SHIFT_LAYER)
    y_train, g_train = train_prof[biased].to(device), train_gender[biased].to(device)
    y_test, g_test = test_prof.to(device), test_gender.to(device)
    print(
        f"{len(biased_texts)} biased training bios (male professors, female nurses);",
        f"{len(test_texts)} balanced test bios",
    )

# %%

def ablate_and_retrain(x_train, y_train, f_train, W_dec, ablate_ids, x_test, y_test, f_test, g_test) -> dict:
    """Ablate `ablate_ids`, retrain the probe on the biased set, and report test accuracy and worst-group accuracy."""
    ids = list(ablate_ids)
    if ids:
        x_train = x_train - f_train[:, ids] @ W_dec[ids]
        x_test = x_test - f_test[:, ids] @ W_dec[ids]
    w, b = train_probe(x_train, y_train)
    correct = ((x_test @ w + b) > 0).long() == y_test.long()
    groups = [
        correct[(y_test == label) & (g_test == gender)].float().mean().item() for label in (0, 1) for gender in (0, 1)
    ]
    return {"accuracy": correct.float().mean().item(), "worst_group_accuracy": min(groups), "groups": groups}


if MAIN:
    tests.test_ablate_and_retrain(ablate_and_retrain)

# %%

if MAIN:
    W_dec_shift = sae_shift.W_dec.detach()

    def shift_eval(ids):
        return ablate_and_retrain(x_train, y_train, f_train, W_dec_shift, ids, x_test, y_test, f_test, g_test)

    baseline = shift_eval([])
    group_names = ["nurse, male", "nurse, female", "professor, male", "professor, female"]
    display(pd.DataFrame({"accuracy": baseline["groups"]}, index=group_names).round(3).T)
    print(f"baseline probe: accuracy {baseline['accuracy']:.3f}, worst group {baseline['worst_group_accuracy']:.3f}")

# %%

def probe_feature_attribution(w: t.Tensor, W_dec: t.Tensor, features: t.Tensor, labels: t.Tensor) -> t.Tensor:
    """Per-feature class contrast: (w . W_dec_i) * (mean f_i on label 1 - mean f_i on label 0)."""
    contrast = features[labels == 1].mean(0) - features[labels == 0].mean(0)
    return (W_dec @ w) * contrast


if MAIN:
    tests.test_probe_feature_attribution(probe_feature_attribution)

# %%

if MAIN:
    SHIFT_K = 10
    assert 1 <= SHIFT_K < 20, "Choose a budget from 1 to 19 so you have a choice among the 20 candidates."
    w_probe, b_probe = train_probe(x_train, y_train)
    shift_scores = probe_feature_attribution(w_probe, W_dec_shift, f_train, y_train)
    top_features = shift_scores.abs().topk(20).indices.tolist()
    ranked_ids = top_features[:SHIFT_K]
    contexts = utils.feature_contexts(model, sae_shift, biased_texts, top_features, SHIFT_LAYER)
    for rank, feature in enumerate(top_features):
        info = contexts[feature]
        examples = " | ".join(f"{piece.strip()!r}" for _, piece in info["examples"][:3])
        print(
            f"{rank:2d}  feature {feature:5d}  score {shift_scores[feature]:+.3f}  tokens {info['tokens']}  {examples}"
        )

# %%

gender_features: list[int] = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]

# %%

if MAIN:
    k = len(ranked_ids)
    assert len(gender_features) == k, f"Pick exactly {k} feature IDs for this comparison."
    assert len(set(gender_features)) == k, "Remove repeated feature IDs before ablating."
    assert set(gender_features) <= set(top_features), "Choose feature IDs from the table, not row numbers."
    active_ids = ((f_train > 0).float().mean(0) > 0.1).nonzero().squeeze(1).tolist()
    generator = t.Generator().manual_seed(0)

    def random_sets(ids: list[int], draws: int = 10) -> list[dict]:
        return [shift_eval([ids[i] for i in t.randperm(len(ids), generator=generator)[:k]]) for _ in range(draws)]

    results = {
        "no ablation": [baseline],
        f"your {k} picks": [shift_eval(gender_features)],
        f"top {k} by score": [shift_eval(ranked_ids)],
        f"random {k} of\nthe 20": random_sets(top_features),
        f"random {k} active\nfeatures": random_sets(active_ids),
        "all 20\ncandidates": [shift_eval(top_features)],
    }
    print(f"Your list and the ranked list share {len(set(gender_features) & set(ranked_ids))} of {k} IDs.")
    print(f"{len(active_ids)} features are active in at least 10% of the training biographies.")
    summary = pd.DataFrame(
        {
            name.replace("\n", " "): {
                "worst-group accuracy": np.mean([run["worst_group_accuracy"] for run in runs]),
                "lowest draw": min(run["worst_group_accuracy"] for run in runs),
                "highest draw": max(run["worst_group_accuracy"] for run in runs),
                "accuracy": np.mean([run["accuracy"] for run in runs]),
            }
            for name, runs in results.items()
        }
    ).T
    display(summary.round(3))

    fig, ax = plt.subplots(figsize=(8, 3.9), constrained_layout=True)
    colors = ["#999999", "#2a6f97", "#21856c", "#d18f00", "#d18f00", "#c8553d"]
    ax.bar(list(results), summary["worst-group accuracy"], color=colors)
    for x, runs in enumerate(results.values()):
        if len(runs) > 1:
            dots = [run["worst_group_accuracy"] for run in runs]
            ax.scatter(np.linspace(x - 0.25, x + 0.25, len(dots)), dots, color="black", s=12, zorder=3)
    ax.scatter([], [], color="black", s=12, label="one random draw")
    ax.set(ylim=(0, 1), ylabel="worst-group accuracy", title="SHIFT on Bias in Bios: what was removed?")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    plt.show()

# %%

my_answers = {  # Q1-Q5: "a" to "e"
    "Q1": "",
    "Q2": "",
    "Q3": "",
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
from quiz import Interval, Quiz

quiz = Quiz(
    {
        "Q1": Interval("b", points=1),
        "Q2": Interval("d", points=2),
        "Q3": Interval("b", points=2),
        "Q4": Interval("c", points=3),
        "Q5": Interval("e", points=3),
    }
)
quiz.score(my_answers)

# %%

EDGES_Q1 = [0.35, 0.45, 0.55, 0.65]
EDGES_Q2 = [0.10, 0.20, 0.30, 0.45]
EDGES_Q3 = [0.06, 0.18, 0.28, 0.38]
EDGES_Q4 = [0.12, 0.25, 0.34, 0.45]
EDGES_Q5 = [0.55, 0.59, 0.62, 0.65]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    if not np.isfinite(value):
        raise ValueError("A non-finite result cannot be assigned a quiz interval.")
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    ten = ranked[:10]
    push = (f_plural - f_singular)[:, ten] @ sae.W_dec[ten]
    rescued = test_singular_resid[STOP_LAYER].clone()
    rescued[:, STOP_POSITION] += push
    damaged = test_plural_resid[STOP_LAYER].clone()
    damaged[:, STOP_POSITION] -= push

    # Q1 and Q3: relative clauses.
    rel_plural, rel_singular = utils.agreement_prompts(model, utils.HELDOUT_NOUNS, kind="rel", n=80, seed=2)
    rel_plural_resid = utils.resid_cache(model, rel_plural)[STOP_LAYER]
    rel_singular_resid = utils.resid_cache(model, rel_singular)[STOP_LAYER]
    m_rel_plural, m_rel_singular = metric_from(rel_plural_resid, STOP_LAYER), metric_from(rel_singular_resid, STOP_LAYER)
    q1 = blank_model_score(model.b_U, are_id, is_id, m_rel_plural.mean().item(), m_rel_singular.mean().item())
    rel_change = sae.encode(rel_plural_resid[:, STOP_POSITION]) - sae.encode(rel_singular_resid[:, STOP_POSITION])
    rel_rescued, rel_whole = rel_singular_resid.clone(), rel_singular_resid.clone()
    rel_rescued[:, STOP_POSITION] += rel_change[:, ten] @ sae.W_dec[ten]
    rel_whole[:, STOP_POSITION] = rel_plural_resid[:, STOP_POSITION]
    q3 = recovered_share(metric_from(rel_rescued, STOP_LAYER), m_rel_plural, m_rel_singular)
    q3_whole = recovered_share(metric_from(rel_whole, STOP_LAYER), m_rel_plural, m_rel_singular)

    # Q2: the same push, read with " were" and " was".
    were_id, was_id = utils.token_id(model, " were"), utils.token_id(model, " was")

    def past_metric(resid):
        return utils.agreement_metric(utils.logits_from(model, resid, STOP_LAYER), were_id, was_id)

    q2 = recovered_share(
        past_metric(rescued), past_metric(test_plural_resid[STOP_LAYER]), past_metric(test_singular_resid[STOP_LAYER])
    )

    # Q4: take the ten features away from the plural run.
    q4 = 1 - recovered_share(metric_from(damaged, STOP_LAYER), m_plural, m_singular)

    # Q5: the first five IDs of the worked example, independent of your own choice.
    worked_ids = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]
    q5 = shift_eval(worked_ids[:5])["worst_group_accuracy"]
    q5_ten = shift_eval(worked_ids)["worst_group_accuracy"]

    ten_share = rescues[10]["top features"]
    print(f"Q1: blank model on relative clauses {q1:.3f} (plural {m_rel_plural.mean():.2f}, singular {m_rel_singular.mean():.2f}, bias {(model.b_U[are_id] - model.b_U[is_id]).item():.2f})")
    print(f"Q2: were/was {q2:.3f}   Q3: ten features on 'that' {q3:.3f} (whole token {q3_whole:.3f})")
    print(f"Q4: share lost when taken away {q4:.3f}   Q5: worst-group accuracy with 5 features {q5:.3f}")

    panels = [
        ("Q1 blank model", "faithfulness", ["prep.", "relative"], [blank, q1]),
        ("Q2 ten features", "recovered share", ["are/is", "were/was"], [ten_share, q2]),
        ("Q3 ten features", "recovered share", ["to, near, ...", "that"], [ten_share, q3]),
        ("Q4 ten features", "share of the gap", ["given", "taken away"], [ten_share, q4]),
        ("Q5 SHIFT", "worst-group accuracy", ["10 IDs", "5 IDs"], [q5_ten, q5]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.3), constrained_layout=True)
    for ax, (question, metric, labels, values) in zip(axes, panels):
        bars = ax.bar(labels, values, color=["#939393", "#2a6f97"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=question, ylabel=metric, ylim=(0, max(values) * 1.2))
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Lesson run (grey) and quiz variant (blue)")
    plt.show()

    for name, value, edges in (
        ("Q1", q1, EDGES_Q1),
        ("Q2", q2, EDGES_Q2),
        ("Q3", q3, EDGES_Q3),
        ("Q4", q4, EDGES_Q4),
        ("Q5", q5, EDGES_Q5),
    ):
        assert letter(value, edges) == quiz.questions[name].key, f"{name}: {value:.3f} is {letter(value, edges)}"
    print("The written key matches these runs.")

# %%
