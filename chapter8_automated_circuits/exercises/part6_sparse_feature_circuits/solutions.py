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

def exact_edge_patch_scores(clean_src: t.Tensor, corrupt_src: t.Tensor, edges: t.Tensor, metric) -> t.Tensor:
    """Exact effect of patching each source -> receiver edge. `metric` maps the receivers to a number."""
    receivers = clean_src @ edges
    base = metric(receivers)
    scores = t.zeros_like(edges)
    for i in range(edges.shape[0]):
        for j in range(edges.shape[1]):
            patched = receivers.clone()
            patched[j] -= edges[i, j] * (clean_src[i] - corrupt_src[i])
            scores[i, j] = base - metric(patched)
    return scores


if MAIN:
    tests.test_exact_edge_patch_scores(exact_edge_patch_scores)

# %%

def edge_scores_ig(clean_src: t.Tensor, corrupt_src: t.Tensor, edges: t.Tensor, metric, steps: int = 1) -> t.Tensor:
    """Gradient estimate of every edge's effect, averaged over `steps` points from corrupt to clean."""
    r_clean, r_corrupt = clean_src @ edges, corrupt_src @ edges
    grad_sum = t.zeros_like(r_clean)
    for k in range(1, steps + 1):
        point = (r_corrupt + k / steps * (r_clean - r_corrupt)).requires_grad_(True)
        grad_sum += t.autograd.grad(metric(point), point)[0]
    grad = grad_sum / steps
    return (clean_src - corrupt_src)[:, None] * edges * grad[None, :]


if MAIN:
    tests.test_edge_scores_ig(edge_scores_ig)

# %%

KAPPA = 3.0
if MAIN:

    def toy_readout(receivers, scale=KAPPA):
        return utils.toy_metric(receivers, scale)

    exact = exact_edge_patch_scores(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout)
    eap = edge_scores_ig(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout, steps=1)
    ig = edge_scores_ig(utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, toy_readout, steps=1000)
    planted = {"0 -> 0": (0, 0), "1 -> 1": (1, 1), "4 -> 0": (4, 0)}
    table = pd.DataFrame(
        {
            name: {"exact": exact[ij].item(), "EAP": eap[ij].item(), "IG (1000 steps)": ig[ij].item()}
            for name, ij in planted.items()
        }
    ).T
    display(table.round(4))
    print(f"largest error over all 24 edges: EAP {(eap - exact).abs().max():.4f}, IG {(ig - exact).abs().max():.2e}")

    fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
    ax.plot([-1, 1], [-1, 1], color="gray", lw=1, label="exact")
    ax.scatter(exact.flatten(), eap.flatten(), s=60, color="#c8553d", label="EAP (1 step)")
    ax.scatter(exact.flatten(), ig.flatten(), s=22, color="#2a6f97", label="IG (1000 steps)")
    ax.set(xlabel="exact patching effect", ylabel="estimate", title="Edge effects on the planted circuit")
    ax.legend(frameon=False)
    plt.show()

# %%

if MAIN:
    model = utils.load_gpt2(device)
    saes = utils.load_saes(device)
    clean_tokens, corrupt_tokens, are_id, is_id = utils.agreement_prompts(model, "prep", n=300)
    clean_tokens, corrupt_tokens = clean_tokens.to(device), corrupt_tokens.to(device)
    N_DISCOVER = 150
    discover = slice(0, N_DISCOVER)
    heldout = slice(N_DISCOVER, None)

    def metric_fn(logits):
        return utils.agreement_metric(logits, are_id, is_id)

    with t.no_grad():
        m_clean = metric_fn(model(clean_tokens))
        m_corrupt = metric_fn(model(corrupt_tokens))
    print(model.to_string(clean_tokens[0]), "|", model.to_string(corrupt_tokens[0]))
    print(
        f"{len(clean_tokens)} prompt pairs: {N_DISCOVER} to find the graph, {len(clean_tokens) - N_DISCOVER} held out"
    )
    print(
        f"metric: clean {m_clean.mean():.2f}, corrupt {m_corrupt.mean():.2f}; plural beats singular on "
        f"{(m_clean > 0).float().mean():.0%} of clean prompts; singular beats plural on "
        f"{(m_corrupt < 0).float().mean():.0%} of corrupt ones"
    )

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
    clean_resid = utils.resid_cache(model, clean_tokens)
    corrupt_resid = utils.resid_cache(model, corrupt_tokens)
    rows = []
    for layer in (0, 4, 8, 11):
        f, e = sae_nodes_with_error(saes[layer], clean_resid[layer][:, 2:])
        x = clean_resid[layer][:, 2:]
        rows.append(
            {
                "layer": layer,
                "features active per token (L0)": (f > 0).float().sum(-1).mean().item(),
                "||error|| / ||residual||": (e.norm(dim=-1) / x.norm(dim=-1)).mean().item(),
                "max |decode + error - residual|": (saes[layer].decode(f) + e - x).abs().max().item(),
            }
        )
    display(pd.DataFrame(rows).set_index("layer").round(4))

# %%

def layer_node_scores(sae, clean_resid: t.Tensor, corrupt_resid: t.Tensor, grad: t.Tensor):
    """Attribution score of every feature (seq, d_sae) and error node (seq,) at one layer."""
    f_clean, e_clean = sae_nodes_with_error(sae, clean_resid)
    f_corrupt, e_corrupt = sae_nodes_with_error(sae, corrupt_resid)
    feature_scores = ((f_clean - f_corrupt) * (grad @ sae.W_dec.T)).mean(0)
    error_scores = ((e_clean - e_corrupt) * grad).sum(-1).mean(0)
    return feature_scores, error_scores


if MAIN:
    tests.test_layer_node_scores(layer_node_scores)

# %%

def ig_node_scores(model, saes, clean_tokens, corrupt_tokens, metric_fn, steps: int = 10):
    """Endpoint node changes times path-averaged gradients: feature scores by layer, error scores (layers, seq)."""
    grads = None
    for k in range(steps):
        step_grads = utils.resid_gradients_at(model, clean_tokens, corrupt_tokens, (k + 0.5) / steps, metric_fn)
        grads = step_grads if grads is None else {layer: grads[layer] + step_grads[layer] for layer in grads}
    clean = utils.resid_cache(model, clean_tokens)
    corrupt = utils.resid_cache(model, corrupt_tokens)
    feature_scores, error_scores = [], []
    for layer, sae in enumerate(saes):
        f_scores, e_scores = layer_node_scores(sae, clean[layer], corrupt[layer], grads[layer] / steps)
        feature_scores.append(f_scores)
        error_scores.append(e_scores)
    return feature_scores, t.stack(error_scores)


if MAIN:
    feature_scores, error_scores = ig_node_scores(
        model, saes, clean_tokens[discover], corrupt_tokens[discover], metric_fn
    )
    total_effect = (m_clean[discover] - m_corrupt[discover]).mean().item()
    layer_table = pd.DataFrame(
        {
            "features": [s.sum().item() for s in feature_scores],
            "error nodes": error_scores.sum(1).tolist(),
        }
    )
    layer_table["total"] = layer_table["features"] + layer_table["error nodes"]
    layer_table["error share"] = layer_table["error nodes"] / layer_table["total"]
    print(f"total effect m_clean - m_corrupt = {total_effect:.2f}")
    display(layer_table.round(3))

    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax.bar(layer_table.index, layer_table["features"], color="#2a6f97", label="feature nodes")
    ax.bar(
        layer_table.index,
        layer_table["error nodes"],
        bottom=layer_table["features"],
        color="#c8553d",
        label="error nodes",
    )
    ax.axhline(total_effect, color="gray", ls="--", lw=1, label="total effect")
    ax.set(
        xlabel="layer",
        ylabel="attributed effect on the metric",
        xticks=range(12),
        title="Who carries the effect at each layer",
    )
    ax.legend(frameon=False)
    plt.show()

# %%

if MAIN:
    check_prompts = slice(0, 60)
    flat_scores = t.cat([s.flatten() for s in feature_scores])
    top_flat = flat_scores.abs().topk(25).indices
    active_flat = (flat_scores.abs() > 1e-3).nonzero().squeeze(1)
    generator = t.Generator().manual_seed(0)
    random_flat = active_flat[t.randperm(len(active_flat), generator=generator)[:25]]
    seq_len, d_sae = feature_scores[0].shape

    def flat_to_node(index: int) -> tuple[int, int, int]:
        layer, rest = divmod(index, seq_len * d_sae)
        position, feature = divmod(rest, d_sae)
        return layer, position, feature

    nodes_checked = [flat_to_node(i) for i in t.cat([top_flat, random_flat]).tolist()]
    exact_effects = utils.exact_node_effects(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], nodes_checked, metric_fn
    )
    check_scores, _ = ig_node_scores(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], metric_fn, steps=10
    )
    estimates = t.stack([check_scores[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    pearson = np.corrcoef(estimates.numpy(), exact_effects.cpu().numpy())[0, 1]
    print(f"Pearson correlation of IG score with exact patching over {len(nodes_checked)} nodes: {pearson:.3f}")

    fig, ax = plt.subplots(figsize=(5.2, 5), constrained_layout=True)
    ax.scatter(exact_effects.cpu()[:25], estimates[:25], color="#2a6f97", label="top 25 by score")
    ax.scatter(exact_effects.cpu()[25:], estimates[25:], color="#c8553d", label="25 random active nodes")
    ax.axline((0, 0), slope=1, color="gray", lw=1)
    ax.set(xlabel="exact patching effect", ylabel="IG score", title="Node scores against exact patching")
    ax.legend(frameon=False)
    plt.show()

# %%

def threshold_feature_graph(feature_scores: list[t.Tensor], error_scores: t.Tensor, tau: float):
    """Boolean node masks for |score| >= tau: (list of (seq, d_sae) masks, (layers, seq) error mask)."""
    return [s.abs() >= tau for s in feature_scores], error_scores.abs() >= tau


if MAIN:
    tests.test_threshold_feature_graph(threshold_feature_graph)

# %%

TAU = 0.01
if MAIN:
    rows = []
    for tau in (TAU / 4, TAU / 2, TAU):
        masks, err_mask = threshold_feature_graph(feature_scores, error_scores, tau)
        rows.append({"tau": tau, "feature nodes": sum(int(m.sum()) for m in masks), "error nodes": int(err_mask.sum())})
    display(pd.DataFrame(rows).set_index("tau"))
    graph_masks, graph_err_mask = threshold_feature_graph(feature_scores, error_scores, TAU)
    n_graph = sum(int(m.sum()) for m in graph_masks)
    per_layer = [int(m.sum()) for m in graph_masks]
    print(
        f"graph at tau = {TAU}: {n_graph} feature nodes, {int(graph_err_mask.sum())} error nodes; per layer {per_layer}"
    )

# %%

def skip_edge_scores(
    delta_up: t.Tensor, W_dec_up: t.Tensor, W_enc_down: t.Tensor, gate: t.Tensor, grad_down: t.Tensor
) -> t.Tensor:
    """Skip-path effect of every source feature on every target feature, averaged over the batch."""
    weights = W_dec_up @ W_enc_down
    per_prompt = delta_up[:, :, None] * weights[None] * (gate * grad_down)[:, None, :]
    return per_prompt.mean(0)


if MAIN:
    tests.test_skip_edge_scores(skip_edge_scores)

# %%

if MAIN:
    EDGE_LAYER, EDGE_POSITION = 7, 2  # the subject token, from layer 7's features into layer 8's
    edge_grads = None
    for k in range(10):
        step = utils.resid_gradients_at(
            model, clean_tokens[discover], corrupt_tokens[discover], (k + 0.5) / 10, metric_fn
        )
        edge_grads = step if edge_grads is None else {layer: edge_grads[layer] + step[layer] for layer in step}
    grad_down_resid = edge_grads[EDGE_LAYER + 1][:, EDGE_POSITION] / 10
    sources = feature_scores[EDGE_LAYER][EDGE_POSITION].abs().topk(30).indices
    targets = feature_scores[EDGE_LAYER + 1][EDGE_POSITION].abs().topk(10).indices
    sae_up, sae_down = saes[EDGE_LAYER], saes[EDGE_LAYER + 1]
    f_up_clean = sae_up.encode(clean_resid[EDGE_LAYER][discover][:, EDGE_POSITION])
    f_up_corrupt = sae_up.encode(corrupt_resid[EDGE_LAYER][discover][:, EDGE_POSITION])
    f_down_clean = sae_down.encode(clean_resid[EDGE_LAYER + 1][discover][:, EDGE_POSITION])
    edges = skip_edge_scores(
        (f_up_clean - f_up_corrupt)[:, sources],
        sae_up.W_dec[sources],
        sae_down.W_enc[:, targets],
        (f_down_clean[:, targets] > 0).float(),
        grad_down_resid @ sae_down.W_dec[targets].T,
    )
    node_scores = feature_scores[EDGE_LAYER + 1][EDGE_POSITION][targets]
    table = pd.DataFrame(
        {
            "target feature": targets.tolist(),
            "node score": node_scores.tolist(),
            "skip edges from the 30 top sources": edges.sum(0).tolist(),
            "strongest source": sources[edges.abs().argmax(0)].tolist(),
            "its edge": edges.gather(0, edges.abs().argmax(0)[None])[0].tolist(),
        }
    )
    display(table.round(3))

# %%

def restrict_to_graph(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error):
    """The layer's residual with every node outside the graph replaced by its corrupt-run value."""
    features, error = sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    error = t.where(keep_error[..., None], error, corrupt_error)
    return sae.decode(features) + error


if MAIN:
    tests.test_restrict_to_graph(restrict_to_graph)

# %%

class GraphRunner:
    """Runs GPT-2 on one set of prompts with only a graph's nodes free; everything else is pinned to the corrupt run."""

    def __init__(self, model, saes, clean_tokens, corrupt_tokens, metric_fn):
        self.model, self.saes, self.tokens, self.metric_fn = model, saes, clean_tokens, metric_fn
        corrupt = utils.resid_cache(model, corrupt_tokens)
        self.corrupt_nodes = [sae_nodes_with_error(sae, corrupt[layer]) for layer, sae in enumerate(saes)]
        clean = utils.resid_cache(model, clean_tokens)
        self.moved = [
            ((f_c - f_k).abs().mean(0) > 0)
            for (f_c, _), (f_k, _) in zip(
                [sae_nodes_with_error(s, clean[i]) for i, s in enumerate(saes)], self.corrupt_nodes
            )
        ]
        with t.no_grad():
            self.m_full = metric_fn(model(clean_tokens)).mean().item()
        self.m_empty = self.run(
            [m.new_zeros(m.shape, dtype=t.bool) for m in self.moved],
            t.zeros(len(saes), clean_tokens.shape[1], dtype=t.bool, device=clean_tokens.device),
        )

    @t.inference_mode()
    def run(self, masks, error_mask) -> float:
        def hook(resid, hook):
            layer = hook.layer()
            f_k, e_k = self.corrupt_nodes[layer]
            return restrict_to_graph(self.saes[layer], resid, masks[layer], error_mask[layer], f_k, e_k)

        hooks = [(f"blocks.{layer}.hook_resid_pre", hook) for layer in range(len(self.saes))]
        return self.metric_fn(self.model.run_with_hooks(self.tokens, fwd_hooks=hooks)).mean().item()

    def faithfulness(self, masks, error_mask) -> float:
        return (self.run(masks, error_mask) - self.m_empty) / (self.m_full - self.m_empty)

# %%

def random_graph_like(masks: list[t.Tensor], pool: list[t.Tensor], generator: t.Generator) -> list[t.Tensor]:
    """A random graph with as many feature nodes as `masks`, drawn from the nodes in `pool`."""
    total = sum(int(m.sum()) for m in masks)
    flat_pool = t.cat([p.flatten() for p in pool])
    candidates = flat_pool.nonzero().squeeze(1)
    chosen = candidates[t.randperm(len(candidates), generator=generator)[:total]]
    flat = t.zeros_like(flat_pool)
    flat[chosen] = True
    return [piece.reshape(m.shape) for piece, m in zip(flat.split([m.numel() for m in masks]), masks)]


if MAIN:
    tests.test_random_graph_like(random_graph_like)

# %%

def compare_graphs(runner, graph, pool, all_err, generator, draws=20):
    """Return scores for selected features alone, selected with errors, and each random draw with errors."""
    alone = runner.faithfulness(graph, ~all_err)
    with_errors = runner.faithfulness(graph, all_err)
    random_scores = [
        runner.faithfulness(random_graph_like(graph, pool, generator), all_err) for _ in range(draws)
    ]
    return alone, with_errors, random_scores


if MAIN:
    tests.test_compare_graphs(compare_graphs)

# %%

if MAIN:
    runner = GraphRunner(model, saes, clean_tokens[heldout], corrupt_tokens[heldout], metric_fn)
    all_err = t.ones(12, clean_tokens.shape[1], dtype=t.bool, device=device)
    flat_abs = t.cat([s.abs().flatten() for s in feature_scores])
    ranked = flat_abs.argsort(descending=True, stable=True)
    pool = [m.to(device) for m in runner.moved]
    print(f"{sum(int(p.sum()) for p in pool)} feature nodes differ between the clean and corrupt runs")
    sizes = [10, 30, 100, 300, 1000, 3000, 10000]

    def top_k_graph(k: int):
        selected = t.zeros_like(flat_abs, dtype=t.bool)
        selected[ranked[:k]] = True
        layers = selected.split([s.numel() for s in feature_scores])
        return [mask.reshape_as(s).to(device) for mask, s in zip(layers, feature_scores)]

    random_generator = t.Generator().manual_seed(0)
    top_alone, top_with_err, random_runs = [], [], []
    for k in sizes:
        graph = top_k_graph(k)
        alone, with_errors, draws = compare_graphs(runner, graph, pool, all_err, random_generator)
        top_alone.append(alone)
        top_with_err.append(with_errors)
        random_runs.append(draws)
    error_only = runner.faithfulness([p.new_zeros(p.shape) for p in pool], all_err)
    random_runs = np.array(random_runs)
    print(f"error nodes only: faithfulness {error_only:.2f}")
    display(
        pd.DataFrame(
            {
                "top-k features": top_alone,
                "top-k + error nodes": top_with_err,
                "random mean": random_runs.mean(1),
                "random max": random_runs.max(1),
            },
            index=pd.Index(sizes, name="k feature nodes"),
        ).round(3)
    )

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.fill_between(
        sizes,
        random_runs.min(1),
        random_runs.max(1),
        color="#999999",
        alpha=0.35,
        label="20 random graphs + error nodes (min to max)",
    )
    ax.plot(sizes, random_runs.mean(1), color="#666666", lw=1)
    ax.plot(sizes, top_with_err, "o-", color="#2a6f97", label="top-k features + error nodes")
    ax.plot(sizes, top_alone, "s--", color="#d18f00", label="top-k features alone")
    ax.axhline(error_only, color="#c8553d", ls=":", label="error nodes only")
    ax.axhline(1.0, color="black", lw=0.5)
    ax.set(
        xscale="log",
        xlabel="feature nodes in the graph",
        ylabel="faithfulness on held-out prompts",
        ylim=(min(-0.2, ax.get_ylim()[0]), max(1.2, ax.get_ylim()[1])),
        title="Faithfulness against graph size",
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    plt.show()

# %%

if MAIN:
    master_runner_faithfulness = runner.faithfulness([m.to(device) for m in graph_masks], all_err)
    graph_random = [
        runner.faithfulness(random_graph_like([m.to(device) for m in graph_masks], pool, random_generator), all_err)
        for _ in range(20)
    ]
    print(
        f"the graph at tau = {TAU} ({n_graph} feature nodes + all error nodes): "
        f"faithfulness {master_runner_faithfulness:.2f} "
        f"on held-out prompts; 20 random graphs of that size: mean {np.mean(graph_random):.2f}, "
        f"max {np.max(graph_random):.2f}"
    )

# %%

if MAIN:
    k_play = 1000
    play_index = sizes.index(k_play)
    print(f"{k_play} features: alone {top_alone[play_index]:.3f}, with errors {top_with_err[play_index]:.3f}")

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
    assert len(gender_features) == len(ranked_ids), f"Pick exactly {len(ranked_ids)} feature IDs for this comparison."
    assert len(set(gender_features)) == len(gender_features), "Remove repeated feature IDs before ablating."
    assert set(gender_features) <= set(top_features), "Choose feature IDs from the table, not row numbers."
    chosen = shift_eval(gender_features)
    ranked_k = shift_eval(ranked_ids)
    unread = shift_eval(top_features)
    random_evals = []
    generator = t.Generator().manual_seed(0)
    for _ in range(10):
        ids = t.randperm(sae_shift.cfg.d_sae, generator=generator)[:20].tolist()
        random_evals.append(shift_eval(ids))
    random_results = [result["worst_group_accuracy"] for result in random_evals]
    bars = {
        "no ablation": baseline["worst_group_accuracy"],
        f"your {len(gender_features)} picks": chosen["worst_group_accuracy"],
        f"top {len(ranked_ids)} unread": ranked_k["worst_group_accuracy"],
        "20 random (mean)": float(np.mean(random_results)),
        "top 20 unread": unread["worst_group_accuracy"],
    }
    random_accuracy = float(np.mean([result["accuracy"] for result in random_evals]))
    accuracies = [baseline["accuracy"], chosen["accuracy"], ranked_k["accuracy"], random_accuracy, unread["accuracy"]]
    print(f"Your list and the ranked list share {len(set(gender_features) & set(ranked_ids))} of {len(ranked_ids)} IDs.")
    display(
        pd.DataFrame({"worst-group accuracy": list(bars.values()), "accuracy": accuracies}, index=list(bars)).round(3)
    )
    print(f"20 random features: worst group {min(random_results):.3f} to {max(random_results):.3f} over 10 draws")

    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    ax.bar(list(bars), list(bars.values()), color=["#999999", "#2a6f97", "#21856c", "#d18f00", "#c8553d"])
    ax.scatter([3] * len(random_results), random_results, color="black", s=12, zorder=3, label="each random draw")
    ax.set(ylim=(0, 1), ylabel="worst-group accuracy", title="SHIFT on Bias in Bios")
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
        "Q1": Interval("c", points=1),
        "Q2": Interval("e", points=2),
        "Q3": Interval("c", points=2),
        "Q4": Interval("b", points=3),
        "Q5": Interval("d", points=3),
    }
)
quiz.score(my_answers)

# %%

EDGES_Q1 = [0.3, 0.7, 1.5, 3.0]
EDGES_Q2 = [100, 220, 280, 340]
EDGES_Q3 = [0.4, 0.6, 0.8, 0.9]
EDGES_Q4 = [0.5, 0.8, 0.9, 0.97]
EDGES_Q5 = [0.50, 0.56, 0.64, 0.72]


def letter(value: float, edges: list[float]) -> str:
    """The interval (a to e) that `value` falls in, given four increasing edges."""
    if not np.isfinite(value):
        raise ValueError("A non-finite result cannot be assigned a quiz interval.")
    return "abcde"[sum(value >= edge for edge in edges)]


if MAIN:
    # Q1: a gentler readout.
    exact_1 = exact_edge_patch_scores(
        utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, lambda r: utils.toy_metric(r, 1.0)
    )
    eap_1 = edge_scores_ig(
        utils.TOY_CLEAN, utils.TOY_CORRUPT, utils.TOY_EDGES, lambda r: utils.toy_metric(r, 1.0), steps=1
    )
    q1 = (eap_1 - exact_1).abs().max().item()

    # Q2: doubled threshold.
    q2 = sum(int(m.sum()) for m in threshold_feature_graph(feature_scores, error_scores, 2 * TAU)[0])

    # Q3: the same graph on relative-clause prompts.
    rel_clean, rel_corrupt, _, _ = utils.agreement_prompts(model, "rel", n=150)
    rel_runner = GraphRunner(model, saes, rel_clean.to(device), rel_corrupt.to(device), metric_fn)
    q3 = rel_runner.faithfulness([m.to(device) for m in graph_masks], all_err)

    # Q4: two integration steps, against exact patching over the same nodes.
    scores_2, _ = ig_node_scores(
        model, saes, clean_tokens[check_prompts], corrupt_tokens[check_prompts], metric_fn, steps=2
    )
    estimates_2 = t.stack([scores_2[layer][position, feature] for layer, position, feature in nodes_checked]).cpu()
    q4 = np.corrcoef(estimates_2.numpy(), exact_effects.cpu().numpy())[0, 1]

    # Q5 uses the first five IDs from the worked example, independent of your Part 3 choices.
    worked_ids = [600, 19874, 23063, 18206, 17209, 14175, 17268, 17713, 12146, 15543]
    q5 = shift_eval(worked_ids[:5])["worst_group_accuracy"]
    worked_accuracy = shift_eval(worked_ids)["worst_group_accuracy"]

    print(f"Q1: EAP error at kappa=1 {q1:.3f}   Q2: nodes at 2*tau {q2}   Q3: relative-clause faithfulness {q3:.3f}")
    print(f"Q4: Pearson with 2 steps {q4:.3f}   Q5: worst-group accuracy with 5 features {q5:.3f}")

    panels = [
        ("Q1", "Max. absolute error", ["κ = 3", "κ = 1"], [(eap - exact).abs().max().item(), q1], 3),
        ("Q2", "Feature nodes", ["τ", "2τ"], [n_graph, q2], 0),
        ("Q3", "Faithfulness", ["Prep.", "Relative"], [master_runner_faithfulness, q3], 2),
        ("Q4", "Pearson's r", ["10 steps", "2 steps"], [pearson, q4], 3),
        ("Q5", "Worst-group accuracy", ["10 IDs", "5 IDs"], [worked_accuracy, q5], 3),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.3), constrained_layout=True)
    for ax, (question, metric, labels, values, precision) in zip(axes, panels):
        bars = ax.bar(labels, values, color=["#939393", "#2a6f97"])
        ax.bar_label(bars, fmt=f"%.{precision}f", padding=3)
        ax.set(title=question, ylabel=metric, ylim=(0, max(values) * 1.2))
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("Lesson run (grey) and quiz variant (blue)")
    plt.show()

    assert letter(q1, EDGES_Q1) == quiz.questions["Q1"].key
    assert letter(q2, EDGES_Q2) == quiz.questions["Q2"].key
    assert letter(q3, EDGES_Q3) == quiz.questions["Q3"].key
    assert letter(q4, EDGES_Q4) == quiz.questions["Q4"].key
    assert letter(q5, EDGES_Q5) == quiz.questions["Q5"].key
    print("The written key matches these runs.")

# %%
