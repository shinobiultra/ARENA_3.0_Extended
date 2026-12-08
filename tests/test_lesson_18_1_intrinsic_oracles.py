"""18.1 Concept bottlenecks, Backpacks and IIT: hand-worked fixtures, and wrong variants that must fail."""

from __future__ import annotations

import importlib

import pytest

MODULE = "chapter18_intrinsic_interpretability.exercises.part1_concept_bottlenecks_backpacks_iit"

ORACLES = [
    ("test_concept_bottleneck", ["ConceptBottleneck"]),
    ("test_train_cbm", ["ConceptBottleneck", "train_cbm"]),
    ("test_intervened_accuracy", ["ConceptBottleneck", "intervened_accuracy"]),
    ("test_leakage_probe", ["leakage_probe"]),
    ("test_mix_senses", ["mix_senses"]),
    ("test_sense_top_tokens", ["sense_top_tokens"]),
    ("test_contextual_weights", ["contextual_weights"]),
    ("test_edit_sense", ["edit_sense"]),
    ("test_edit_effects", ["edit_sense", "edit_effects"]),
    ("test_interchange", ["interchange"]),
    ("test_counterfactual_target", ["counterfactual_target"]),
    ("test_iit_loss", ["iit_loss", "interchange"]),
    ("test_interchange_accuracy", ["CALC", "interchange_accuracy", "interchange", "counterfactual_target"]),
    ("test_train_iit", ["CALC", "train_iit"]),
]


@pytest.fixture(scope="module")
def methods():
    return importlib.import_module(MODULE + ".solutions")


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module(MODULE + ".tests")


@pytest.mark.parametrize("oracle,names", ORACLES)
def test_methods_against_fixtures_and_wrong_variants(oracle, names, methods, checks):
    utils = importlib.import_module(MODULE + ".utils")
    args = [utils.CalculatorMLP if n == "CALC" else getattr(methods, n) for n in names]
    getattr(checks, oracle)(*args)


def test_shapes_labels_follow_the_rule():
    utils = importlib.import_module(MODULE + ".utils")
    data = utils.make_shapes(300, seed=5)
    for shape, concepts, label in zip(data.shapes.tolist(), data.concepts.tolist(), data.labels.tolist()):
        round_, red, large = concepts
        assert round_ == float(shape == 0)
        assert label == int(shape != 2 and (red == 1.0 or large == 1.0))
    assert data.images.shape == (300, 3, 32, 32)
