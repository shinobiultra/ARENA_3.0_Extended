"""Shapley interaction, allocation, and sampling exercise checks.

Reuse the tests from the individual topics to keep their exercise checks aligned.
"""

from ..part3_shapley_interactions_shapiq.tests import (
    test_discrete_second_difference_isolates_synergy_from_additive_effects,
    test_exact_shapley_values_make_main_effect_ranking_misleading,
    test_interaction_recovery_report_tracks_rank_spurious_terms_and_error,
    test_pairwise_sii_recovers_pair_hidden_by_large_additive_effects,
    test_permutation_sampling_is_reproducible_and_converges,
    test_polynomial_game_enumerates_exact_ground_truth,
    test_shapiq_pairwise_matrix_matches_student_exact_sii,
    test_within_size_value_permutation_breaks_target_semantics,
)
from ..part16_shapley_taylor_faith_shap.interaction_methods_tests import (
    test_contextual_pair_synergy,
    test_faith_design_matrix,
    test_faith_kernel_weights,
    test_faith_shap_closed_form,
    test_faith_shap_interactions,
    test_faithfulness_error,
    test_masked_model_game,
    test_mobius_transform,
    test_reconstruct_game,
    test_shapley_taylor_interactions,
)
from ..part17_shapiq_estimators.estimator_methods_tests import (
    test_coalition_design,
    test_constrained_wls,
    test_kernel_weights,
    test_kernelshap_iq,
    test_pair_residual_design,
    test_query_sampled_game,
    test_sample_coalitions,
    test_shapiq_estimate,
    test_sii_query_weights,
)

__all__ = [
    "test_coalition_design",
    "test_constrained_wls",
    "test_contextual_pair_synergy",
    "test_discrete_second_difference_isolates_synergy_from_additive_effects",
    "test_exact_shapley_values_make_main_effect_ranking_misleading",
    "test_faith_design_matrix",
    "test_faith_kernel_weights",
    "test_faith_shap_closed_form",
    "test_faith_shap_interactions",
    "test_faithfulness_error",
    "test_interaction_recovery_report_tracks_rank_spurious_terms_and_error",
    "test_kernel_weights",
    "test_kernelshap_iq",
    "test_masked_model_game",
    "test_mobius_transform",
    "test_pair_residual_design",
    "test_pairwise_sii_recovers_pair_hidden_by_large_additive_effects",
    "test_permutation_sampling_is_reproducible_and_converges",
    "test_polynomial_game_enumerates_exact_ground_truth",
    "test_query_sampled_game",
    "test_reconstruct_game",
    "test_sample_coalitions",
    "test_shapiq_estimate",
    "test_shapiq_pairwise_matrix_matches_student_exact_sii",
    "test_shapley_taylor_interactions",
    "test_sii_query_weights",
    "test_within_size_value_permutation_breaks_target_semantics",
]
