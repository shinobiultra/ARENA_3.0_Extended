"""8.4 ACDC and circuit metrics: CPU oracles for the lesson's methods and deliberately wrong variants, no model loads."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter8_automated_circuits"
PART = "part4_acdc_circuit_metrics"
MASTER = "master_8_4.py"
METHODS = (
    "single_edge_effects",
    "attention_by_offset",
    "top_k_circuit",
    "random_circuit",
    "completeness_scores",
    "edge_drops",
    "roc_point",
    "faithfulness",
    "acdc",
    "ood_faithfulness",
)


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method_ast(name):
    path = ROOT / "infrastructure/chapters" / CHAPTER / MASTER
    return next(
        node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == name
    )


def compile_functions(source: str, name: str, namespace: dict | None = None):
    namespace = {"t": t, "tqdm": lambda iterable, **kwargs: iterable, **(namespace or {})}
    exec(compile("from __future__ import annotations\n" + source, MASTER, "exec"), namespace)
    return namespace[name]


def method(name):
    # Future annotations avoid needing model classes. Decorators still execute normally.
    namespace = {"t": t, "tqdm": lambda iterable, **kwargs: iterable}
    if name == "ood_faithfulness":
        namespace["faithfulness"] = method("faithfulness")
    source = ast.unparse(ast.Module(body=[method_ast(name)], type_ignores=[]))
    exec(compile("from __future__ import annotations\n" + source, MASTER, "exec"), namespace)
    return namespace[name]


def two_layer_edge_mask():
    """The 25 x 73 edge mask of the two-layer model, built by hand (529 edges)."""
    mask = t.zeros(25, 73, dtype=t.bool)
    mask[0, :] = True
    mask[1:13, 36:] = True
    mask[13:25, 72] = True
    assert int(mask.sum()) == 529
    return mask


def run_test(name, function):
    test = getattr(section_tests(), "test_" + name)
    return test(function, two_layer_edge_mask()) if name == "random_circuit" else test(function)


@pytest.mark.parametrize("name", METHODS)
def test_independent_method_fixture(name):
    run_test(name, method(name))


def test_acdc_matches_brute_force_on_three_edges():
    run_test("acdc_matches_brute_force", method("acdc"))


# ---------------------------------------------------------------------------------------------------------------
# Deliberately wrong variants: each must fail the lesson's own test
# ---------------------------------------------------------------------------------------------------------------


def acdc_against_the_full_model(metric_fn, edge_mask, receiver_order, receiver_owner, threshold, verbose=False):
    """Wrong: every removal is judged against the full model's metric, so small removals never add up."""
    circuit = edge_mask.clone()
    baseline = metric_fn(circuit)
    n_tests = 0
    for v in receiver_order:
        owner = receiver_owner[v]
        if owner is not None and not circuit[owner].any():
            circuit[:, v] = False
            continue
        for u in reversed(edge_mask[:, v].nonzero().flatten().tolist()):
            circuit[u, v] = False
            n_tests += 1
            if metric_fn(circuit) - baseline >= threshold:
                circuit[u, v] = True
    return circuit, n_tests


def acdc_earliest_sender_first(metric_fn, edge_mask, receiver_order, receiver_owner, threshold, verbose=False):
    """Wrong: senders are tried earliest first, so the embedding edge is tested before the heads'."""
    circuit = edge_mask.clone()
    current = metric_fn(circuit)
    n_tests = 0
    for v in receiver_order:
        owner = receiver_owner[v]
        if owner is not None and not circuit[owner].any():
            circuit[:, v] = False
            continue
        for u in edge_mask[:, v].nonzero().flatten().tolist():
            circuit[u, v] = False
            new = metric_fn(circuit)
            n_tests += 1
            if new - current < threshold:
                current = new
            else:
                circuit[u, v] = True
    return circuit, n_tests


def acdc_never_drops_nodes(metric_fn, edge_mask, receiver_order, receiver_owner, threshold, verbose=False):
    """Wrong: the inputs of a head with no outgoing edges are still tested one by one."""
    circuit = edge_mask.clone()
    current = metric_fn(circuit)
    n_tests = 0
    for v in receiver_order:
        for u in reversed(edge_mask[:, v].nonzero().flatten().tolist()):
            circuit[u, v] = False
            new = metric_fn(circuit)
            n_tests += 1
            if new - current < threshold:
                current = new
            else:
                circuit[u, v] = True
    return circuit, n_tests


def acdc_keeps_what_barely_matters(metric_fn, edge_mask, receiver_order, receiver_owner, threshold, verbose=False):
    """Wrong: the comparison is inverted, so edges are removed only when cutting them costs a lot."""
    circuit = edge_mask.clone()
    current = metric_fn(circuit)
    n_tests = 0
    for v in receiver_order:
        owner = receiver_owner[v]
        if owner is not None and not circuit[owner].any():
            circuit[:, v] = False
            continue
        for u in reversed(edge_mask[:, v].nonzero().flatten().tolist()):
            circuit[u, v] = False
            new = metric_fn(circuit)
            n_tests += 1
            if new - current > threshold:
                current = new
            else:
                circuit[u, v] = True
    return circuit, n_tests


@pytest.mark.parametrize(
    "wrong", [acdc_against_the_full_model, acdc_earliest_sender_first, acdc_never_drops_nodes, acdc_keeps_what_barely_matters]
)
def test_wrong_acdc_fails_the_lesson_tests(wrong):
    with pytest.raises(AssertionError):
        run_test("acdc", wrong)


def test_acdc_that_never_prunes_a_dead_node_fails_the_brute_force_graph_or_counts():
    # the three-edge graph also checks the count of tested edges through the first test; here the wrong variant
    # must fail at least one of the two ACDC tests
    failures = 0
    for name in ("acdc", "acdc_matches_brute_force"):
        try:
            run_test(name, acdc_never_drops_nodes)
        except AssertionError:
            failures += 1
    assert failures >= 1


def faithfulness_swapped_ends(value, full, empty):
    return (value - full) / (empty - full)


def faithfulness_unnormalised(value, full, empty):
    return value - empty


def faithfulness_divides_by_the_value(value, full, empty):
    return (value - empty) / value


@pytest.mark.parametrize("wrong", [faithfulness_swapped_ends, faithfulness_unnormalised, faithfulness_divides_by_the_value])
def test_wrong_faithfulness_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("faithfulness", wrong)


def ood_with_in_distribution_endpoints(circuit, dataset, make_metric_fn, edge_mask):
    """Wrong: normalises with the full and empty values of the original dataset, not of the new one."""
    original = make_metric_fn((1.0, -5.0))
    metric = make_metric_fn(dataset)
    return float((metric(circuit) - original(t.zeros_like(edge_mask))) / (original(edge_mask) - original(t.zeros_like(edge_mask))))


def ood_unnormalised(circuit, dataset, make_metric_fn, edge_mask):
    return make_metric_fn(dataset)(circuit)


def ood_forgets_the_empty_circuit(circuit, dataset, make_metric_fn, edge_mask):
    metric = make_metric_fn(dataset)
    return metric(circuit) / metric(edge_mask)


@pytest.mark.parametrize("wrong", [ood_with_in_distribution_endpoints, ood_unnormalised, ood_forgets_the_empty_circuit])
def test_wrong_ood_faithfulness_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("ood_faithfulness", wrong)


def roc_point_swapped(circuit, reference, edge_mask):
    circuit, reference = circuit & edge_mask, reference & edge_mask
    tpr = (circuit & reference).sum() / reference.sum()
    fpr = (circuit & ~reference).sum() / (edge_mask & ~reference).sum()
    return tpr.item(), fpr.item()


def roc_point_fpr_over_all_edges(circuit, reference, edge_mask):
    circuit, reference = circuit & edge_mask, reference & edge_mask
    tpr = (circuit & reference).sum() / reference.sum()
    fpr = (circuit & ~reference).sum() / edge_mask.sum()
    return fpr.item(), tpr.item()


@pytest.mark.parametrize("wrong", [roc_point_swapped, roc_point_fpr_over_all_edges])
def test_wrong_roc_point_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("roc_point", wrong)


def top_k_of_the_lowest_scores(scores, edge_mask, k):
    flat = scores.float().masked_fill(~edge_mask, float("inf")).flatten()
    circuit = t.zeros(edge_mask.numel(), dtype=t.bool)
    circuit[(-flat).topk(k).indices] = True
    return circuit.reshape(edge_mask.shape) & edge_mask


def top_k_ignoring_the_mask(scores, edge_mask, k):
    circuit = t.zeros(edge_mask.numel(), dtype=t.bool)
    circuit[scores.float().flatten().topk(k).indices] = True
    return circuit.reshape(edge_mask.shape)


@pytest.mark.parametrize("wrong", [top_k_of_the_lowest_scores, top_k_ignoring_the_mask])
def test_wrong_top_k_circuit_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("top_k_circuit", wrong)


def edge_drops_with_the_wrong_sign(circuit, faith_fn):
    base = faith_fn(circuit)
    drops = []
    for u, v in circuit.nonzero().tolist():
        smaller = circuit.clone()
        smaller[u, v] = False
        drops.append(faith_fn(smaller) - base)
    return t.tensor(drops)


def edge_drops_that_accumulate(circuit, faith_fn):
    base = faith_fn(circuit)
    drops = []
    smaller = circuit.clone()
    for u, v in circuit.nonzero().tolist():
        smaller[u, v] = False
        drops.append(base - faith_fn(smaller))
    return t.tensor(drops)


@pytest.mark.parametrize("wrong", [edge_drops_with_the_wrong_sign, edge_drops_that_accumulate])
def test_wrong_edge_drops_fail(wrong):
    with pytest.raises(AssertionError):
        run_test("edge_drops", wrong)


def completeness_with_independent_knockouts(circuit, edge_mask, faith_fn, n_subsets, frac, generator):
    """Wrong: the circuit and the full model are knocked out with different random subsets."""
    circuit_scores, model_scores = [], []
    for _ in range(n_subsets):
        circuit_scores.append(faith_fn(circuit & ~(circuit & (t.rand(circuit.shape, generator=generator) < frac))))
        model_scores.append(faith_fn(edge_mask & ~(circuit & (t.rand(circuit.shape, generator=generator) < frac))))
    return t.tensor(circuit_scores), t.tensor(model_scores)


def completeness_knocking_out_any_edge(circuit, edge_mask, faith_fn, n_subsets, frac, generator):
    """Wrong: the knockout set is drawn from the whole graph, not only from the circuit."""
    circuit_scores, model_scores = [], []
    for _ in range(n_subsets):
        knockout = edge_mask & (t.rand(circuit.shape, generator=generator) < frac)
        circuit_scores.append(faith_fn(circuit & ~knockout))
        model_scores.append(faith_fn(edge_mask & ~knockout))
    return t.tensor(circuit_scores), t.tensor(model_scores)


@pytest.mark.parametrize("wrong", [completeness_with_independent_knockouts, completeness_knocking_out_any_edge])
def test_wrong_completeness_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("completeness_scores", wrong)


def single_edge_effects_cutting_cumulatively(metric_fn, edge_mask):
    effects = t.zeros(edge_mask.shape)
    circuit = edge_mask.clone()
    for u, v in edge_mask.nonzero().tolist():
        circuit[u, v] = False
        effects[u, v] = metric_fn(circuit)
    return effects


@pytest.mark.parametrize("wrong", [single_edge_effects_cutting_cumulatively])
def test_wrong_single_edge_effects_fail(wrong):
    with pytest.raises(AssertionError):
        run_test("single_edge_effects", wrong)


def random_circuit_that_ignores_the_mask(edge_mask, n_edges, generator):
    chosen = t.randperm(edge_mask.numel(), generator=generator)[:n_edges]
    circuit = t.zeros(edge_mask.numel(), dtype=t.bool)
    circuit[chosen] = True
    return circuit.reshape(edge_mask.shape)


def random_circuit_of_the_wrong_size(edge_mask, n_edges, generator):
    valid = edge_mask.flatten().nonzero().flatten()
    chosen = valid[t.randperm(len(valid), generator=generator)[: n_edges - 1]]
    circuit = t.zeros(edge_mask.numel(), dtype=t.bool)
    circuit[chosen] = True
    return circuit.reshape(edge_mask.shape)


@pytest.mark.parametrize("wrong", [random_circuit_that_ignores_the_mask, random_circuit_of_the_wrong_size])
def test_wrong_random_circuit_fails(wrong):
    with pytest.raises(AssertionError):
        run_test("random_circuit", wrong)
