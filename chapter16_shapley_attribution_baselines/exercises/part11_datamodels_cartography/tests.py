"""Datamodel and dataset cartography exercise checks.

Reuse the tests from the individual topics to keep their exercise checks aligned.
"""

from ..part10_datamodels.datamodel_methods_tests import (
    test_centered_weight_similarity,
    test_correct_class_margins,
    test_fit_datamodel_path,
    test_fit_lasso,
    test_lasso_kkt,
    test_lasso_objective,
    test_matched_random_removals,
    test_sample_subsets,
    test_select_supportive,
    test_soft_threshold,
)
from ..part11_dataset_cartography.cartography_methods_tests import (
    test_align_epoch,
    test_batched_logits,
    test_evaluate_models,
    test_gold_probabilities,
    test_matched_random_indices,
    test_retrieval_curve,
    test_select_indices,
    test_selection_overlap,
    test_train_ensemble,
    test_training_statistics,
)

__all__ = [
    "test_align_epoch",
    "test_batched_logits",
    "test_centered_weight_similarity",
    "test_correct_class_margins",
    "test_evaluate_models",
    "test_fit_datamodel_path",
    "test_fit_lasso",
    "test_gold_probabilities",
    "test_lasso_kkt",
    "test_lasso_objective",
    "test_matched_random_indices",
    "test_matched_random_removals",
    "test_retrieval_curve",
    "test_sample_subsets",
    "test_select_indices",
    "test_select_supportive",
    "test_selection_overlap",
    "test_soft_threshold",
    "test_train_ensemble",
    "test_training_statistics",
]
