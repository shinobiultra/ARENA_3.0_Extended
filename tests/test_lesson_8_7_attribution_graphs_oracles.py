"""8.7's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import dataclasses
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter8_automated_circuits.exercises.part7_attribution_graphs.tests")
solutions = importlib.import_module("chapter8_automated_circuits.exercises.part7_attribution_graphs.solutions")
S = solutions


# --- Part 1: the planted graph ---------------------------------------------------------------------------


def _effects_relative_to_corrupt(circuit):
    """Wrong: scores each edge by the metric *with* only that edge, instead of the drop from removing it."""
    out = t.zeros_like(circuit.weights)
    for s, d in S.edge_list(circuit):
        mask = t.zeros_like(circuit.weights)
        mask[s, d] = 1.0
        out[s, d] = float(S.planted_metric(circuit, edge_mask=mask))
    return out


def _ig_endpoint_gradient(circuit, ig_steps=16):
    """Wrong: the plain gradient at gates = 1 (no integration)."""
    active = (circuit.weights != 0).float()
    gates = active.clone().requires_grad_(True)
    (grad,) = t.autograd.grad(S.planted_metric(circuit, edge_mask=gates), gates)
    return grad * active


def _ig_left_riemann(circuit, ig_steps=16):
    """Wrong: left Riemann sum (alpha = k / n) instead of the midpoint rule."""
    active = (circuit.weights != 0).float()
    scores = t.zeros_like(circuit.weights)
    for k in range(ig_steps):
        gates = (active * k / ig_steps).requires_grad_(True)
        (grad,) = t.autograd.grad(S.planted_metric(circuit, edge_mask=gates), gates)
        scores += grad * active
    return scores / ig_steps


def _minimality_from_full_graph(circuit, edges):
    """Wrong (the old bug): each edge's drop is measured in the full graph, so it equals faithfulness for a path."""
    clean = float(S.planted_metric(circuit))
    drops = []
    for s, d in edges:
        mask = t.ones_like(circuit.weights)
        mask[s, d] = 0.0
        drops.append(clean - float(S.planted_metric(circuit, edge_mask=mask)))
    return min(drops) / clean


def _minimality_last_edge_only(circuit, edges):
    """Wrong: removes only the last edge of the list, which happens to be the weakest one when padding is appended."""
    clean, corrupt = float(S.planted_metric(circuit)), float(S.planted_metric(circuit, inputs=circuit.corrupt_inputs))
    return (S.faithfulness(circuit, edges) - S.faithfulness(circuit, edges[:-1])) * (clean - corrupt) / (clean - corrupt)


def _minimality_largest_drop(circuit, edges):
    kept = S.faithfulness(circuit, edges)
    return max(kept - S.faithfulness(circuit, [e for e in edges if e != edge]) for edge in edges)


def _minimality_not_a_fraction(circuit, edges):
    """Wrong: the drop in the metric, not the fraction of the clean-corrupt gap."""
    return S.minimality(circuit, edges) * float(S.planted_metric(circuit))


def _ig_ignores_steps(circuit, ig_steps=16):
    return S.integrated_edge_attribution_scores(circuit, ig_steps=16)


# --- Part 2: influence and pruning -----------------------------------------------------------------------


def _influence_direct_only(graph):
    A = graph.adjacency.abs()
    return (A / A.sum(1, keepdim=True).clamp_min(1e-12))[-1]


def _influence_unnormalised(graph):
    A = graph.adjacency.abs()
    n = graph.n_feat
    step = A[-1].clone()
    total = step.clone()
    for _ in range(graph.n_layers + 1):
        step = step[:n] @ A[:n]
        total += step
    return total


def _influence_one_step_back(graph):
    """Wrong: credit takes at most one step back from the metric's own sources."""
    A = graph.adjacency.abs()
    A = A / A.sum(1, keepdim=True).clamp_min(1e-12)
    return A[-1] + A[-1, : graph.n_feat] @ A[: graph.n_feat]


def _influence_signed(graph):
    A = graph.adjacency / graph.adjacency.abs().sum(1, keepdim=True).clamp_min(1e-12)
    n, step = graph.n_feat, A[-1].clone()
    total = step.clone()
    for _ in range(graph.n_layers + 1):
        step = step[:n] @ A[:n]
        total += step
    return total


def _prune_by_count(graph, node_frac=0.8):
    """Wrong: keeps a fraction of the features, not enough of them to cover a fraction of the influence."""
    influence = S.node_influence(graph)[: graph.n_feat]
    return influence.argsort(descending=True)[: round(node_frac * graph.n_feat)].sort().values


def _prune_inclusive(graph, node_frac=0.8):
    influence = S.node_influence(graph)[: graph.n_feat]
    order = influence.argsort(descending=True)
    cumulative = influence[order].cumsum(0) / influence.sum()
    return order[: int((cumulative <= node_frac).sum())].sort().values


def _error_share_without_embeddings(graph, keep):
    influence = S.node_influence(graph)
    n, n_err = graph.n_feat, graph.n_err
    error = influence[n : n + n_err].sum()
    return float(error / (error + influence[keep].sum()))


def _error_share_of_every_feature(graph, keep):
    """Wrong: every feature's influence is in the denominator, so pruning changes nothing."""
    influence = S.node_influence(graph)
    return float(influence[graph.n_feat : graph.n_feat + graph.n_err].sum() / influence.sum())


def _group_ignores_keep(graph, keep):
    return S.group_supernodes(graph, t.arange(graph.n_feat))


def _group_by_layer_only(graph, keep):
    groups = {}
    for i in keep.tolist():
        groups.setdefault((int(graph.feat_layer[i]), 0), []).append(i)
    return dict(sorted(groups.items()))


# --- Part 3: prediction ------------------------------------------------------------------------------------


def _predicted_without_dividing_by_activation(graph, keep, remove, propagate=True):
    n = graph.n_feat
    A = graph.adjacency
    removed = t.zeros(n, dtype=t.bool)
    removed[list(remove)] = True
    r = t.zeros(n)
    r[removed] = -1.0
    if propagate:
        in_graph = t.zeros(n, dtype=t.bool)
        in_graph[keep] = True
        for layer in range(graph.n_layers):
            idx = ((graph.feat_layer == layer) & in_graph & ~removed).nonzero().squeeze(-1)
            r[idx] = A[idx, :n] @ r
    return float(A[-1, :n] @ r)


def _predicted_ignoring_pruning(graph, keep, remove, propagate=True):
    return S.predicted_effect(graph, t.arange(graph.n_feat), remove, propagate)


def _predicted_direct_only(graph, keep, remove, propagate=True):
    return S.predicted_effect(graph, keep, remove, propagate=False)


def _predicted_first_feature_only(graph, keep, remove, propagate=True, floor=False):
    """Wrong: removes one feature of the supernode instead of all of them."""
    return S.predicted_effect(graph, keep, list(remove)[:1], propagate)


def _predicted_absolute_edges(graph, keep, remove, propagate=True, floor=False):
    """Wrong: ignores the sign of every edge, so inhibition counts as excitation."""
    return S.predicted_effect(dataclasses.replace(graph, adjacency=graph.adjacency.abs()), keep, remove, propagate)


def _predicted_one_hop(graph, keep, remove, propagate=True, floor=False):
    """Wrong: features react to the removed features, but not to each other's reactions."""
    n, A = graph.n_feat, graph.adjacency
    r = t.zeros(n)
    r[list(remove)] = -1.0
    if propagate:
        rest = [i for i in keep.tolist() if i not in set(remove)]
        r[rest] = (A[rest, :n] @ r) / graph.feat_act[rest]
    return float(A[-1, :n] @ r)


def _predicted_overwrites_removed(graph, keep, remove, propagate=True, floor=False):
    """Wrong: a removed feature in a later layer is recomputed, so it comes back to life."""
    n, A = graph.n_feat, graph.adjacency
    r = t.zeros(n)
    r[list(remove)] = -1.0
    if propagate:
        for layer in range(1, graph.n_layers):
            idx = [i for i in keep.tolist() if int(graph.feat_layer[i]) == layer]
            r[idx] = (A[idx, :n] @ r) / graph.feat_act[idx]
    return float(A[-1, :n] @ r)


# --- Part 3: the intervention, its control and the comparison -------------------------------------------------


def _effect_in_replacement_model(model, transcoders, graph, *args, **kwargs):
    """Wrong (the old bug): every MLP is a transcoder plus its clean error, so GPT-2's own MLPs never respond."""
    with model.hooks(fwd_hooks=S.replacement_hooks(model, transcoders, graph)):
        return S.real_effect(model, transcoders, graph, *args, **kwargs)


def _effect_ignores_freeze(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, dose=dose)


def _effect_freezes_attention_only(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=("hook_pattern",) if freeze else (), dose=dose)


def _effect_scaled_by_dose(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: removes everything and scales the answer, as if the model were linear."""
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze) * t.as_tensor(dose)


def _effect_adds_the_write(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze, dose=(-t.as_tensor(dose)).tolist())


def _effect_first_feature_only(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: subtracts one feature's write per supernode instead of the sum of all of them."""
    return S.real_effect(model, transcoders, graph, [list(s)[:1] for s in sets], metric_fn, freeze=freeze, dose=dose)


def _effect_at_first_features_site(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: takes the layer and position from the set's first feature and uses them for the whole set."""
    layer, pos = graph.feat_layer.clone(), graph.feat_pos.clone()
    for features in sets:
        layer[list(features)], pos[list(features)] = int(layer[features[0]]), int(pos[features[0]])
    moved = dataclasses.replace(graph, feat_layer=layer, feat_pos=pos)
    return S.real_effect(model, transcoders, moved, sets, metric_fn, freeze=freeze, dose=dose)


def _effect_freezes_the_last(ending):
    """Wrong: holds only the last hook with this ending (the final LayerNorm, or the last layer's attention)."""

    def effect(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
        last = {"hook_scale": "ln_final.hook_scale", "hook_pattern": f"blocks.{graph.n_layers - 1}.attn.hook_pattern"}
        endings = tuple(last[e] if e == ending else e for e in freeze)
        return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=endings, dose=dose)

    return effect


def _effect_first_dose_for_all(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    dose = dose if isinstance(dose, (int, float)) else dose[0]
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze, dose=dose)


def _effect_every_position(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: subtracts the write at all positions."""
    doses = t.as_tensor(dose, dtype=t.float32).expand(len(sets))
    writes = t.zeros(graph.n_layers, len(sets), 1, model.cfg.d_model)
    for b, features in enumerate(sets):
        for i in features:
            layer = int(graph.feat_layer[i])
            writes[layer, b, 0] += doses[b] * graph.feat_act[i] * transcoders[layer].W_dec[graph.feat_id[i]]
    hooks = [(f"blocks.{layer}.hook_mlp_out", lambda act, hook: act - writes[hook.layer()]) for layer in range(graph.n_layers)]
    out = model.run_with_hooks(graph.tokens.expand(len(sets), -1), fwd_hooks=hooks)
    return metric_fn(out) - graph.metric_value


def _control_from_the_whole_layer(graph, groups):
    """Wrong: matches activation but lets the control sit at any position."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat) if int(graph.feat_layer[i]) == layer and i not in features]
        pool.sort(key=lambda j: min(abs(float(graph.feat_act[j] - graph.feat_act[i])) for i in features))
        controls[(layer, pos)] = pool[: len(features)] if len(pool) >= len(features) else None
    return controls


def _control_unmatched(graph, groups):
    """Wrong: right site and size, but the weakest features instead of the nearest in activation."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat)
                if (int(graph.feat_layer[i]), int(graph.feat_pos[i])) == (layer, pos) and i not in features]
        pool.sort(key=lambda j: float(graph.feat_act[j]))
        controls[(layer, pos)] = pool[: len(features)] if len(pool) >= len(features) else None
    return controls


def _control_with_repeats(graph, groups):
    """Wrong: the same candidate can stand in for two features."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat)
                if (int(graph.feat_layer[i]), int(graph.feat_pos[i])) == (layer, pos) and i not in features]
        nearest = [min(pool, key=lambda j: abs(float(graph.feat_act[j] - graph.feat_act[i]))) for i in features]
        controls[(layer, pos)] = nearest if len(pool) >= len(features) else None
    return controls


def _control_too_small(graph, groups):
    """Wrong: returns whatever the site has instead of None."""
    controls = S.matched_control(graph, groups)
    return {key: [] if control is None else control for key, control in controls.items()}


def _shift_unpaired(predicted, free, frozen, n_boot=4000, seed=0):
    """Wrong: a different resample for each correlation."""
    gen, n = t.Generator().manual_seed(seed), len(predicted)
    a, b = t.randint(n, (n_boot, n), generator=gen), t.randint(n, (n_boot, n), generator=gen)
    shift = S.pearson(predicted[a], frozen[a]) - S.pearson(predicted[b], free[b])
    lo, hi = t.quantile(shift, t.tensor([0.025, 0.975])).tolist()
    return float(S.pearson(predicted, free)), float(S.pearson(predicted, frozen)), (lo, hi)


def _shift_reversed(predicted, free, frozen, n_boot=4000, seed=0):
    r_free, r_frozen, (lo, hi) = S.agreement_shift(predicted, free, frozen, n_boot, seed)
    return r_free, r_frozen, (-hi, -lo)


def _shift_90_percent(predicted, free, frozen, n_boot=4000, seed=0):
    idx = t.randint(len(predicted), (n_boot, len(predicted)), generator=t.Generator().manual_seed(seed))
    shift = S.pearson(predicted[idx], frozen[idx]) - S.pearson(predicted[idx], free[idx])
    lo, hi = t.quantile(shift, t.tensor([0.05, 0.95])).tolist()
    return float(S.pearson(predicted, free)), float(S.pearson(predicted, frozen)), (lo, hi)


def _leave_out_the_rest(keys, predicted, measured):
    """Wrong: keeps only the named layer instead of dropping it."""
    layers = t.tensor([layer for layer, _ in keys])
    return {n: float(S.pearson(predicted[layers == n], measured[layers == n])) for n in layers.unique().tolist()}


def _leave_out_by_zeroing(keys, predicted, measured):
    """Wrong: the left-out supernodes stay in, as points at the origin."""
    layers = t.tensor([layer for layer, _ in keys])
    return {n: float(S.pearson(predicted * (layers != n), measured * (layers != n))) for n in layers.unique().tolist()}


def _leave_out_everything_below(keys, predicted, measured):
    """Wrong: keeps only the layers after the named one, so the last entry is empty and the first is right."""
    layers = t.tensor([layer for layer, _ in keys])
    return {n: float(S.pearson(predicted[layers > n], measured[layers > n])) for n in layers.unique().tolist()}


def _leave_out_one_supernode(keys, predicted, measured):
    """Wrong: drops the first supernode at the layer, not all of them."""
    out = {}
    for n in sorted({layer for layer, _ in keys}):
        first = next(i for i, (layer, _) in enumerate(keys) if layer == n)
        rest = [i for i in range(len(keys)) if i != first]
        out[n] = float(S.pearson(predicted[rest], measured[rest]))
    return out


def _propagate(graph, keep, remove, propagate, step, layers=None, readout=lambda r: r):
    """predicted_effect with a different update rule: `step(A[idx], r, idx)` gives the new relative changes."""
    n, A = graph.n_feat, graph.adjacency
    r = t.zeros(n)
    r[list(remove)] = -1.0
    for layer in layers or range(graph.n_layers) if propagate else []:
        idx = [i for i in keep.tolist() if int(graph.feat_layer[i]) == layer and i not in set(remove)]
        if idx:
            r[idx] = step(A[idx, :n], r, idx)
    return float(A[-1, :n] @ readout(r))


def _predicted_reversed_layers(graph, keep, remove, propagate=True, floor=False):
    """Wrong: goes from the last layer to the first, so nothing is passed on more than once."""
    step = lambda A, r, idx: (A @ r) / graph.feat_act[idx]
    return _propagate(graph, keep, remove, propagate, step, layers=list(reversed(range(graph.n_layers))))


def _predicted_divides_by_source(graph, keep, remove, propagate=True, floor=False):
    """Wrong: divides each edge by the source's activation instead of the target's."""
    return _propagate(graph, keep, remove, propagate, lambda A, r, idx: (A / graph.feat_act) @ r)


def _predicted_ignores_floor(graph, keep, remove, propagate=True, floor=False):
    return S.predicted_effect(graph, keep, remove, propagate)


def _predicted_floor_at_the_end(graph, keep, remove, propagate=True, floor=False):
    """Wrong: passes on the changes below -1, and applies the floor only when reading out the metric."""
    readout = (lambda r: r.clamp_min(-1.0)) if floor else (lambda r: r)
    return _propagate(graph, keep, remove, propagate, lambda A, r, idx: (A @ r) / graph.feat_act[idx], readout=readout)


def _predicted_floor_both_sides(graph, keep, remove, propagate=True, floor=False):
    """Wrong: stops growth at +1 as well."""
    bound = 1.0 if floor else float("inf")
    return _propagate(graph, keep, remove, propagate, lambda A, r, idx: ((A @ r) / graph.feat_act[idx]).clamp(-bound, bound))


def _predicted_floor_always(graph, keep, remove, propagate=True, floor=False):
    return S.predicted_effect(graph, keep, remove, propagate, floor=True)


def _effect_forgets_ln2(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: freezes the LayerNorms before attention and at the end, but not the ones before the MLPs."""
    endings = tuple(x for e in freeze for x in ((".ln1.hook_scale", "ln_final.hook_scale") if e == "hook_scale" else (e,)))
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=endings, dose=dose)


def _shift_zero_width(predicted, free, frozen, n_boot=4000, seed=0):
    r_free, r_frozen = float(S.pearson(predicted, free)), float(S.pearson(predicted, frozen))
    return r_free, r_frozen, (r_frozen - r_free, r_frozen - r_free)


def _influence_two_steps(graph):
    """Wrong: stops following credit after two steps back."""
    A = graph.adjacency.abs()
    A = A / A.sum(1, keepdim=True).clamp_min(1e-12)
    n, m = graph.n_feat, A[-1]
    return m + m[:n] @ A[:n] + m[:n] @ A[:n, :n] @ A[:n]


def _group_at_the_last_position(graph, keep):
    return S.group_supernodes(dataclasses.replace(graph, feat_pos=t.full_like(graph.feat_pos, graph.n_pos - 1)), keep)


def _predicted_through_pruned_features(graph, keep, remove, propagate=True, floor=False):
    """Wrong: lets pruned features pass changes on, and only leaves their own edges to the metric out."""
    in_graph = t.zeros(graph.n_feat)
    in_graph[keep] = 1.0
    in_graph[list(remove)] = 1.0
    everything = t.arange(graph.n_feat)
    step = lambda A, r, idx: ((A @ r) / graph.feat_act[idx]).clamp_min(-1.0 if floor else -float("inf"))
    return _propagate(graph, everything, remove, propagate, step, readout=lambda r: r * in_graph)


def _control_in_the_given_order(graph, groups):
    """Wrong: matches the features in the order they are listed, not from the strongest to the weakest."""
    act, controls = graph.feat_act.tolist(), {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat)
                if (int(graph.feat_layer[i]), int(graph.feat_pos[i])) == (layer, pos) and i not in features]
        chosen = []
        for i in features if len(pool) >= len(features) else []:
            chosen.append(min(pool, key=lambda j: abs(act[j] - act[i])))
            pool.remove(chosen[-1])
        controls[(layer, pos)] = chosen or None
    return controls


def _effect_first_copy_when_frozen(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: with something frozen, every copy of the prompt gets the first set's intervention."""
    out = S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze, dose=dose)
    return out[:1].expand(len(sets)).clone() if freeze else out


def _kept(per_layer):
    def kept_by_layer(keys, predicted, measured):
        layers = t.tensor([layer for layer, _ in keys])
        return {n: float(per_layer(predicted, measured, layers, n)) for n in layers.unique().tolist()}

    return kept_by_layer


_kept_elsewhere = _kept(lambda p, m, layers, n: S.slope(p[layers != n], m[layers != n]))  # the *other* layers
_kept_correlation = _kept(lambda p, m, layers, n: S.pearson(p[layers == n], m[layers == n]))
_kept_mean_ratio = _kept(lambda p, m, layers, n: (m[layers == n] / p[layers == n]).mean())
_kept_inverted = _kept(lambda p, m, layers, n: S.slope(m[layers == n], p[layers == n]))
_kept_up_to_here = _kept(lambda p, m, layers, n: S.slope(p[layers <= n], m[layers <= n]))


_kept_without_signs = _kept(lambda p, m, layers, n: S.slope(p[layers == n].abs(), m[layers == n].abs()))


def _prune_by_floored_count(graph, node_frac=0.8):
    """Wrong: keeps `node_frac` of the features, not of their influence."""
    k = max(int(node_frac * graph.n_feat), 1)
    return S.node_influence(graph)[: graph.n_feat].argsort(descending=True)[:k].sort().values


def _effect_first_position_per_layer(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: within a layer, every feature of a set gets the position of the set's first feature there."""
    pos = graph.feat_pos.clone()
    for features in sets:
        first = {}
        for i in features:
            pos[i] = first.setdefault(int(graph.feat_layer[i]), int(graph.feat_pos[i]))
    return S.real_effect(model, transcoders, dataclasses.replace(graph, feat_pos=pos), sets, metric_fn, freeze, dose)


def _put_back_variant(stand_ins, freeze=("hook_pattern", "hook_scale"), scale=lambda dose: dose):
    """put_back with another rule for which layers keep their transcoder after k swaps."""

    def put_back(model, transcoders, graph, sets, predicted, metric_fn, order, dose=0.02):
        slopes = []
        for k in range(len(order) + 1):
            with model.hooks(fwd_hooks=S.replacement_hooks(model, transcoders, graph, stand_ins(graph.n_layers, order, k))):
                measured = S.real_effect(model, transcoders, graph, sets, metric_fn, freeze, dose) / scale(dose)
            slopes.append(S.slope(predicted, measured))
        return slopes

    return put_back


_put_back_ignores_order = _put_back_variant(lambda n, order, k: [x for x in range(n) if x not in sorted(order)[:k]])
_put_back_one_at_a_time = _put_back_variant(lambda n, order, k: [x for x in range(n) if x not in order[max(k - 1, 0) : k]])
_put_back_the_opposite = _put_back_variant(lambda n, order, k: list(order[:k]))
_put_back_nothing_frozen = _put_back_variant(lambda n, order, k: [x for x in range(n) if x not in order[:k]], freeze=())
_put_back_not_per_dose = _put_back_variant(lambda n, order, k: [x for x in range(n) if x not in order[:k]], scale=lambda dose: 1.0)


def _put_back_without_the_start(*args, **kwargs):
    return S.put_back(*args, **kwargs)[1:]


# --- Correct solutions written differently, which the tests must accept -----------------------------------------


def _effect_with_recomputed_activations(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Right: reads the activations off a fresh transcoder pass instead of `graph.feat_act`."""
    _, acts, _ = S.run_transcoders(model, transcoders, graph.tokens)
    fresh = t.stack([acts[layer][pos, f] for layer, pos, f in zip(graph.feat_layer, graph.feat_pos, graph.feat_id)])
    return S.real_effect(model, transcoders, dataclasses.replace(graph, feat_act=fresh), sets, metric_fn, freeze, dose)


def _influence_closed_form(graph):
    """Right: solves (I - F) instead of summing the powers of F."""
    A = graph.adjacency.abs()
    A = A / A.sum(1, keepdim=True).clamp_min(1e-12)
    n = graph.n_feat
    through = t.linalg.solve((t.eye(n) - A[:n, :n]).T, A[-1, :n])
    return A[-1] + through @ A[:n]


def _kept_with_lstsq(keys, predicted, measured):
    out = {}
    for layer in sorted({layer for layer, _ in keys}):
        idx = [i for i, (other, _) in enumerate(keys) if other == layer]
        out[layer] = t.linalg.lstsq(predicted[idx, None], measured[idx, None]).solution.item()
    return out


CORRECT = [
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_with_recomputed_activations}, "fresh-activations"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_closed_form}, "closed-form"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_with_lstsq}, "lstsq"),
]

CASES = [
    ("test_exact_edge_ablation_effects", ("exact_edge_ablation_effects", "make_planted_circuit"),
     {"exact_edge_ablation_effects": _effects_relative_to_corrupt}, "edge-alone"),
    ("test_integrated_edge_attribution_scores", ("integrated_edge_attribution_scores", "make_planted_circuit"),
     {"integrated_edge_attribution_scores": _ig_endpoint_gradient}, "endpoint-gradient"),
    ("test_integrated_edge_attribution_scores", ("integrated_edge_attribution_scores", "make_planted_circuit"),
     {"integrated_edge_attribution_scores": _ig_left_riemann}, "left-riemann"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_direct_only}, "direct-only"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_unnormalised}, "unnormalised"),
    ("test_prune_graph", ("prune_graph", "Graph"), {"prune_graph": _prune_inclusive}, "inclusive-cutoff"),
    ("test_error_node_share", ("error_node_share", "Graph"),
     {"error_node_share": _error_share_without_embeddings}, "no-embeddings"),
    ("test_group_supernodes", ("group_supernodes", "Graph"), {"group_supernodes": _group_by_layer_only}, "layer-only"),
    ("test_predicted_effect", ("predicted_effect", "Graph"),
     {"predicted_effect": _predicted_without_dividing_by_activation}, "no-division"),
    ("test_predicted_effect", ("predicted_effect", "Graph"),
     {"predicted_effect": _predicted_ignoring_pruning}, "ignores-pruning"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_direct_only}, "no-propagation"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_in_replacement_model}, "replacement-model"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_ignores_freeze}, "ignores-freeze"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_freezes_attention_only}, "freezes-attention-only"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_scaled_by_dose}, "scales-the-answer"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_adds_the_write}, "adds-the-write"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_every_position}, "every-position"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_from_the_whole_layer}, "whole-layer"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_unmatched}, "weakest-features"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_with_repeats}, "repeats"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_too_small}, "smaller-set"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_unpaired}, "unpaired"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_reversed}, "reversed"),
    ("test_integrated_edge_attribution_scores", ("integrated_edge_attribution_scores", "make_planted_circuit"), {"integrated_edge_attribution_scores": _ig_ignores_steps}, "ignores-steps"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_one_step_back}, "one-step-back"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_signed}, "signed"),
    ("test_prune_graph", ("prune_graph", "Graph"), {"prune_graph": _prune_by_count}, "fraction-of-features"),
    ("test_error_node_share", ("error_node_share", "Graph"), {"error_node_share": _error_share_of_every_feature}, "every-feature"),
    ("test_group_supernodes", ("group_supernodes", "Graph"), {"group_supernodes": _group_ignores_keep}, "ignores-keep"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_first_feature_only}, "first-feature-only"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_absolute_edges}, "absolute-edges"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_one_hop}, "one-hop"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_overwrites_removed}, "revives-removed"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_first_feature_only}, "first-feature-only"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_at_first_features_site}, "first-features-site"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_freezes_the_last("hook_scale")}, "final-layernorm-only"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_freezes_the_last("hook_pattern")}, "last-attention-only"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_first_dose_for_all}, "first-dose-for-all"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_90_percent}, "90-percent"),
    ("test_leave_one_layer_out", ("leave_one_layer_out",), {"leave_one_layer_out": _leave_out_the_rest}, "keeps-the-layer"),
    ("test_leave_one_layer_out", ("leave_one_layer_out",), {"leave_one_layer_out": _leave_out_by_zeroing}, "zeroes"),
    ("test_leave_one_layer_out", ("leave_one_layer_out",), {"leave_one_layer_out": _leave_out_everything_below}, "drops-below"),
    ("test_leave_one_layer_out", ("leave_one_layer_out",), {"leave_one_layer_out": _leave_out_one_supernode}, "one-supernode"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_reversed_layers}, "reversed-layers"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_divides_by_source}, "divides-by-source"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_ignores_floor}, "ignores-floor"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_floor_at_the_end}, "floor-at-the-end"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_floor_both_sides}, "floor-both-sides"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_floor_always}, "floor-always"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_forgets_ln2}, "forgets-ln2"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_zero_width}, "zero-width"),
    ("test_minimality", ("minimality", "faithfulness", "make_planted_circuit"),
     {"minimality": _minimality_from_full_graph}, "full-graph-drops"),
    ("test_minimality", ("minimality", "faithfulness", "make_planted_circuit"), {"minimality": _minimality_last_edge_only}, "last-edge-only"),
    ("test_minimality", ("minimality", "faithfulness", "make_planted_circuit"), {"minimality": _minimality_largest_drop}, "largest-drop"),
    ("test_minimality", ("minimality", "faithfulness", "make_planted_circuit"), {"minimality": _minimality_not_a_fraction}, "not-a-fraction"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_two_steps}, "two-steps"),
    ("test_group_supernodes", ("group_supernodes", "Graph"), {"group_supernodes": _group_at_the_last_position}, "last-position"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_through_pruned_features}, "through-pruned"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_in_the_given_order}, "given-order"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_first_copy_when_frozen}, "first-copy-when-frozen"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_elsewhere}, "elsewhere"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_correlation}, "correlation"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_mean_ratio}, "mean-ratio"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_inverted}, "inverted"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_up_to_here}, "up-to-here"),
    ("test_kept_by_layer", ("kept_by_layer",), {"kept_by_layer": _kept_without_signs}, "without-signs"),
    ("test_prune_graph", ("prune_graph", "Graph"), {"prune_graph": _prune_by_floored_count}, "floored-count"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_first_position_per_layer}, "first-position-per-layer"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_ignores_order}, "ignores-order"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_one_at_a_time}, "one-at-a-time"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_the_opposite}, "the-opposite"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_nothing_frozen}, "nothing-frozen"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_not_per_dose}, "not-per-dose"),
    ("test_put_back", ("put_back", "replacement_hooks", "Graph", "Transcoder"), {"put_back": _put_back_without_the_start}, "without-the-start"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises(AssertionError):  # a variant that crashes proves nothing about the test
        getattr(tests, test_name)(*_arguments(names, replaced))


@pytest.mark.parametrize("test_name,names,replaced,label", CORRECT, ids=[f"{c[0][5:]}-{c[3]}" for c in CORRECT])
def test_correct_alternative_passes(test_name, names, replaced, label):
    getattr(tests, test_name)(*_arguments(names, replaced))


def test_the_graph_is_exact_in_its_own_world():
    """With everything frozen and a tiny dose, predictions match the replacement model but not the model itself."""
    model, transcoders, graph, metric = tests.tiny_model_and_graph(S.Graph, S.Transcoder)
    model.tokenizer = SimpleNamespace(decode=lambda token: str(int(token)), padding_side="right")
    graph = S.build_replacement_graph(model, transcoders, graph.tokens, metric)
    everything = t.arange(graph.n_feat)
    groups = list(S.group_supernodes(graph, everything).values())
    predicted = t.tensor([S.predicted_effect(graph, everything, s) for s in groups])
    args = (model, transcoders, graph, groups, metric, ("hook_pattern", "hook_scale"), 0.002)
    in_model = S.real_effect(*args) / 0.002
    with model.hooks(fwd_hooks=S.replacement_hooks(model, transcoders, graph)):
        in_replacement = S.real_effect(*args) / 0.002
    t.testing.assert_close(in_replacement, predicted, atol=2e-2, rtol=2e-2)
    assert float((in_model - predicted).abs().max()) > 0.1
