"""8.6's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

PACKAGE = "chapter8_automated_circuits.exercises.part6_sparse_feature_circuits"
tests = importlib.import_module(f"{PACKAGE}.tests")
solutions = importlib.import_module(f"{PACKAGE}.solutions")

# Part 1: the rescue map


def _map_normalises_per_prompt(metric_from, plural_resid, singular_resid):
    m_p, m_s = metric_from(plural_resid[0], 0), metric_from(singular_resid[0], 0)
    out = t.zeros(len(singular_resid), singular_resid[0].shape[1])
    for layer in range(out.shape[0]):
        for position in range(out.shape[1]):
            patched = singular_resid[layer].clone()
            patched[:, position] = plural_resid[layer][:, position]
            out[layer, position] = ((metric_from(patched, layer) - m_s) / (m_p - m_s)).mean()
    return out


def _map_starts_from_plural(metric_from, plural_resid, singular_resid):
    return solutions.rescue_map(metric_from, singular_resid, plural_resid)


def _map_edits_in_place(metric_from, plural_resid, singular_resid):
    m_p, m_s = metric_from(plural_resid[0], 0), metric_from(singular_resid[0], 0)
    out = t.zeros(len(singular_resid), singular_resid[0].shape[1])
    for layer in range(out.shape[0]):
        for position in range(out.shape[1]):
            singular_resid[layer][:, position] = plural_resid[layer][:, position]
            out[layer, position] = solutions.recovered_share(metric_from(singular_resid[layer], layer), m_p, m_s)
    return out


def _map_always_layer_zero(metric_from, plural_resid, singular_resid):
    first = {layer: plural_resid[0] for layer in plural_resid}
    return solutions.rescue_map(metric_from, first, {layer: singular_resid[0] for layer in singular_resid})


def _map_written_differently(metric_from, plural_resid, singular_resid):
    """Correct, with masks and einsum-free arithmetic instead of slices."""
    m_p, m_s = metric_from(plural_resid[0], 0).mean(), metric_from(singular_resid[0], 0).mean()
    rows = []
    for layer in sorted(singular_resid):
        base, change = singular_resid[layer], plural_resid[layer] - singular_resid[layer]
        eye = t.eye(base.shape[1])
        rows.append([(metric_from(base + change * eye[p][None, :, None], layer).mean() - m_s) / (m_p - m_s) for p in range(base.shape[1])])
    return t.tensor([[float(v) for v in row] for row in rows])


# Part 2: features on one token


def _solo_uses_mean_change(metric_from, sae, plural_resid, singular_resid, layer, position, candidates):
    delta = (sae.encode(plural_resid[:, position]) - sae.encode(singular_resid[:, position])).mean(0)
    m_p, m_s = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    out = []
    for feature in candidates.tolist():
        patched = singular_resid.clone()
        patched[:, position] += delta[feature] * sae.W_dec[feature]
        out.append(solutions.recovered_share(metric_from(patched, layer), m_p, m_s))
    return t.tensor(out)


def _solo_accumulates(metric_from, sae, plural_resid, singular_resid, layer, position, candidates):
    delta = sae.encode(plural_resid[:, position]) - sae.encode(singular_resid[:, position])
    m_p, m_s = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    patched, out = singular_resid.clone(), []
    for feature in candidates.tolist():
        patched[:, position] += delta[:, feature, None] * sae.W_dec[feature]
        out.append(solutions.recovered_share(metric_from(patched, layer), m_p, m_s))
    return t.tensor(out)


def _solo_every_position(metric_from, sae, plural_resid, singular_resid, layer, position, candidates):
    delta = sae.encode(plural_resid) - sae.encode(singular_resid)
    m_p, m_s = metric_from(plural_resid, layer), metric_from(singular_resid, layer)
    return t.tensor(
        [
            solutions.recovered_share(metric_from(singular_resid + delta[..., [f]] * sae.W_dec[f], layer), m_p, m_s)
            for f in candidates.tolist()
        ]
    )


def _solo_written_differently(metric_from, sae, plural_resid, singular_resid, layer, position, candidates):
    """Correct: replaces the feature vector and decodes the change."""
    f_p, f_s = sae.encode(plural_resid[:, position]), sae.encode(singular_resid[:, position])
    m_p, m_s = metric_from(plural_resid, layer).mean(), metric_from(singular_resid, layer).mean()
    out = []
    for feature in candidates:
        new = f_s.clone()
        new[:, feature] = f_p[:, feature]
        push = t.zeros_like(singular_resid)
        push[:, position] = (new - f_s) @ sae.W_dec
        out.append((metric_from(singular_resid + push, layer).mean() - m_s) / (m_p - m_s))
    return t.stack(out)


def _rescue_variant(**changes):
    """A wrong rescue: the solution with one entry computed differently."""

    def fn(metric_from, sae, plural, singular, layer, position, ranked, k, donor, generator, draws=20):
        args = (metric_from, sae, plural, singular, layer, position, ranked, k, donor, generator, draws)
        out = solutions.rescue_with_controls(*args)
        m_p, m_s = metric_from(plural, layer), metric_from(singular, layer)
        f_p, f_s = sae.encode(plural[:, position]), sae.encode(singular[:, position])
        top = ranked[:k]

        def share(push, where):
            patched = singular.clone()
            patched[:, where] += push
            return solutions.recovered_share(metric_from(patched, layer), m_p, m_s)

        if changes.get("one_feature"):
            out["top features"] = share((f_p - f_s)[:, ranked[k - 1 : k]] @ sae.W_dec[ranked[k - 1 : k]], position)
        if changes.get("later_encoded_there"):
            there = sae.encode(plural[:, position + 1]) - sae.encode(singular[:, position + 1])
            out["one word later"] = share(there[:, top] @ sae.W_dec[top], position + 1)
        if changes.get("donor_minus_donor"):
            out["other plural"] = share((f_p[donor] - f_s[donor])[:, top] @ sae.W_dec[top], position)
        if changes.get("singular_from_plural_base"):
            out["other singular"] = share((f_s[donor] - f_p)[:, top] @ sae.W_dec[top], position)
        if changes.get("random_mean"):
            out["random features"] = [sum(out["random features"]) / draws]
        if changes.get("same_draw"):
            out["random features"] = out["random features"][:1] * draws
        return out

    fn.__name__ = "rescue_" + next(iter(changes))
    return fn


def _rescue_written_differently(metric_from, sae, plural, singular, layer, position, ranked, k, donor, generator, draws=20):
    """Correct: masks over all features, additions on a zero tensor, and draws made one at a time."""
    f_p, f_s = sae.encode(plural[:, position]), sae.encode(singular[:, position])
    m_p, m_s = metric_from(plural, layer).mean(), metric_from(singular, layer).mean()

    def run(source, ids, where):
        mask = t.zeros(f_s.shape[1])
        mask[ids] = 1
        push = t.zeros_like(singular)
        push[:, where] = ((source - f_s) * mask) @ sae.W_dec
        return ((metric_from(singular + push, layer).mean() - m_s) / (m_p - m_s)).item()

    out = {"other plural": run(f_p[donor], ranked[:k], position), "other singular": run(f_s[donor], ranked[:k], position)}
    out["random features"] = []
    for _ in range(draws):
        out["random features"].append(run(f_p, ranked[t.randperm(len(ranked), generator=generator)[:k]], position))
    out["top features"], out["one word later"] = run(f_p, ranked[:k], position), run(f_p, ranked[:k], position + 1)
    return out




def _nodes_without_error(sae, resid):
    features = sae.encode(resid)
    return features, t.zeros_like(resid)


def _nodes_error_of_half_reconstruction(sae, resid):
    features = sae.encode(resid)
    return features, resid - 0.5 * sae.decode(features)


def _layer_scores_skip_error(sae, clean_resid, corrupt_resid, grad):
    feature_scores, error_scores = solutions.layer_node_scores(sae, clean_resid, corrupt_resid, grad)
    return feature_scores, t.zeros_like(error_scores)


def _layer_scores_wrong_direction(sae, clean_resid, corrupt_resid, grad):
    return solutions.layer_node_scores(sae, corrupt_resid, clean_resid, grad)


def _layer_scores_grad_not_projected(sae, clean_resid, corrupt_resid, grad):
    feature_scores, error_scores = solutions.layer_node_scores(sae, clean_resid, corrupt_resid, grad)
    f_c, f_k = sae.encode(clean_resid), sae.encode(corrupt_resid)
    return ((f_c - f_k) * grad.sum(-1, keepdim=True)).mean(0), error_scores


def _restrict_keeps_all_error(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error, fixed=None):
    features, error = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    return sae.decode(features) + error


def _restrict_swapped(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error, fixed=None):
    features, error = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, corrupt_features, features)
    error = t.where(keep_error[..., None], corrupt_error, error)
    return sae.decode(features) + error


def _restrict_drops_error_everywhere(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error, fixed=None):
    features, _ = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    return sae.decode(features)


def _restrict_ignores_fixed_error(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error, fixed=None):
    return solutions.restrict_to_graph(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error)


def _restrict_fixed_error_everywhere(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error, fixed=None):
    if fixed is None:
        return solutions.restrict_to_graph(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error)
    features = t.where(keep_features, sae.encode(resid), corrupt_features)
    return sae.decode(features) + fixed


def _compare_random_without_errors(runner, graph, pool, all_err, generator, draws=10, fixed_errors=False):
    alone, both, _ = solutions.compare_graphs(runner, graph, pool, all_err, generator, 1, fixed_errors)
    scores = [
        runner.faithfulness(solutions.random_graph_like(graph, pool, generator), ~all_err, fixed_errors)
        for _ in range(draws)
    ]
    return alone, both, scores


def _compare_forgets_fixed_errors(runner, graph, pool, all_err, generator, draws=10, fixed_errors=False):
    return solutions.compare_graphs(runner, graph, pool, all_err, generator, draws)


def _compare_reseeds(runner, graph, pool, all_err, generator, draws=10, fixed_errors=False):
    return solutions.compare_graphs(runner, graph, pool, all_err, t.Generator().manual_seed(0), draws, fixed_errors)


def _blank_metric_not_score(b_U, are_id, is_id, m_full, m_empty):
    return (b_U[are_id] - b_U[is_id]).item()


def _blank_assumes_zero_metric(b_U, are_id, is_id, m_full, m_empty):
    return -m_empty / (m_full - m_empty)


def _blank_wrong_sign(b_U, are_id, is_id, m_full, m_empty):
    return solutions.blank_model_score(b_U, is_id, are_id, m_full, m_empty)


# Part 4


def _probe_not_raw_units(x, y, steps=300):
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w = t.zeros(x.shape[1], requires_grad=True)
    b = t.zeros((), requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y.float())
        loss.backward()
        optimizer.step()
    return (w / std).detach(), b.detach()


def _probe_without_training(x, y, steps=300):
    return t.zeros(x.shape[1]), t.zeros(())


def _attribution_without_contrast(w, W_dec, features, labels):
    return (W_dec @ w) * features.mean(0)


def _attribution_without_projection(w, W_dec, features, labels):
    return features[labels == 1].mean(0) - features[labels == 0].mean(0)


def _ablate_reports_mean_group(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test):
    result = solutions.ablate_and_retrain(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test)
    result["worst_group_accuracy"] = result["accuracy"]
    return result


def _ablate_does_nothing(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test):
    return solutions.ablate_and_retrain(x_train, y_train, f_train, W_dec, [], x_test, y_test, f_test, g_test)


CASES = [
    (
        "test_rescue_map",
        "rescue_map",
        [_map_normalises_per_prompt, _map_starts_from_plural, _map_edits_in_place, _map_always_layer_zero],
    ),
    (
        "test_single_feature_rescues",
        "single_feature_rescues",
        [_solo_uses_mean_change, _solo_accumulates, _solo_every_position],
    ),
    (
        "test_rescue_with_controls",
        "rescue_with_controls",
        [
            _rescue_variant(one_feature=True),
            _rescue_variant(later_encoded_there=True),
            _rescue_variant(donor_minus_donor=True),
            _rescue_variant(singular_from_plural_base=True),
            _rescue_variant(random_mean=True),
            _rescue_variant(same_draw=True),
        ],
    ),
    (
        "test_blank_model_score",
        "blank_model_score",
        [_blank_metric_not_score, _blank_assumes_zero_metric, _blank_wrong_sign],
    ),
    ("test_sae_nodes_with_error", "sae_nodes_with_error", [_nodes_without_error, _nodes_error_of_half_reconstruction]),
    (
        "test_layer_node_scores",
        "layer_node_scores",
        [_layer_scores_skip_error, _layer_scores_wrong_direction, _layer_scores_grad_not_projected],
    ),
    (
        "test_restrict_to_graph",
        "restrict_to_graph",
        [
            _restrict_keeps_all_error,
            _restrict_swapped,
            _restrict_drops_error_everywhere,
            _restrict_ignores_fixed_error,
            _restrict_fixed_error_everywhere,
        ],
    ),
    ("test_train_probe", "train_probe", [_probe_not_raw_units, _probe_without_training]),
    (
        "test_probe_feature_attribution",
        "probe_feature_attribution",
        [_attribution_without_contrast, _attribution_without_projection],
    ),
    ("test_ablate_and_retrain", "ablate_and_retrain", [_ablate_reports_mean_group, _ablate_does_nothing]),
]


@pytest.mark.parametrize("test_name, solution_name, _wrong", CASES)
def test_solution_passes(test_name, solution_name, _wrong):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize(
    "test_name, wrong",
    [(test_name, wrong) for test_name, _, variants in CASES for wrong in variants],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_wrong_variant_fails(test_name, wrong):
    with pytest.raises((AssertionError, RuntimeError, ValueError, TypeError)):
        getattr(tests, test_name)(wrong)


@pytest.mark.parametrize(
    "test_name, other",
    [
        ("test_rescue_map", _map_written_differently),
        ("test_single_feature_rescues", _solo_written_differently),
        ("test_rescue_with_controls", _rescue_written_differently),
    ],
)
def test_other_correct_solution_passes(test_name, other):
    getattr(tests, test_name)(other)


def test_compare_graphs_accepts_solution_and_rejects_variants():
    tests.test_compare_graphs(solutions.compare_graphs, solutions.random_graph_like)
    for wrong in (_compare_random_without_errors, _compare_forgets_fixed_errors, _compare_reseeds):
        with pytest.raises(AssertionError):
            tests.test_compare_graphs(wrong, solutions.random_graph_like)


def test_noun_lists_reject_nouns_that_cannot_separate_the_labels():
    good = (["men", "women", "children", "feet"], ["bus", "boss", "glass", "gas"])
    tests.test_noun_lists(*good, lambda word: True)
    for plural, singular in ((good[0][:3], good[1]), ([*good[0], "keys"], good[1]), (good[0], [*good[1], "key"])):
        with pytest.raises(AssertionError):
            tests.test_noun_lists(plural, singular, lambda word: True)
    with pytest.raises(AssertionError):
        tests.test_noun_lists(*good, lambda word: word != "gas")


def test_random_graph_like_matches_size_and_pool():
    masks = [t.zeros(2, 5, dtype=t.bool), t.zeros(2, 5, dtype=t.bool)]
    masks[0][0, :3] = True
    pool = [t.ones(2, 5, dtype=t.bool), t.ones(2, 5, dtype=t.bool)]
    pool[1][0] = False
    generator = t.Generator().manual_seed(0)
    drawn = [solutions.random_graph_like(masks, pool, generator) for _ in range(20)]
    for graph in drawn:
        assert sum(int(m.sum()) for m in graph) == 3
        assert all(not (m & ~p).any() for m, p in zip(graph, pool))
    assert len({tuple(t.cat([m.flatten() for m in graph]).tolist()) for graph in drawn}) > 5


def test_agreement_nouns_are_disjoint_and_quiz_uses_no_discovery_noun():
    utils = importlib.import_module(f"{PACKAGE}.utils")
    assert not set(utils.DISCOVERY_NOUNS) & set(utils.HELDOUT_NOUNS)
    assert len(set(utils.DISCOVERY_NOUNS)) == len(set(utils.HELDOUT_NOUNS)) == 20
