"""Token, modality, and image region attribution exercise checks.

Reuse the tests from the individual topics to keep their exercise checks aligned.
"""

from ..part4_tokenshap_token_shapley.tests import (
    test_correlated_support_does_not_identify_attribution,
    test_exact_shapley_recovers_known_token_roles,
    test_grouped_players_expose_tokenization_dependence,
    test_local_and_position_controls_fail_semantically,
    test_mask_tokens_and_coalition_values_preserve_positions,
    test_pair_differences_reveal_redundancy_and_synergy,
    test_random_token_and_shuffled_value_controls_fail,
    test_sampled_shapley_matches_exact_and_is_seeded,
    test_sampling_convergence_reports_seed_distribution,
)
from ..part5_vlm_modality_region_shap.tests import (
    test_all_coalitions_and_normalization,
    test_exact_shapley_values_splits_two_player_synergy,
    test_render_region_clip_image_has_exact_components,
    test_shapley_efficiency_report_requires_complete_coalition_table,
    test_vlm_modality_game_contains_expected_image_text_coalitions,
    test_vlm_modality_shap_report_detects_synergy_and_efficiency,
    test_vlm_region_game_keeps_background_as_negative_control,
    test_vlm_region_shap_report_localizes_object_region,
)

__all__ = [
    "test_all_coalitions_and_normalization",
    "test_correlated_support_does_not_identify_attribution",
    "test_exact_shapley_recovers_known_token_roles",
    "test_exact_shapley_values_splits_two_player_synergy",
    "test_grouped_players_expose_tokenization_dependence",
    "test_local_and_position_controls_fail_semantically",
    "test_mask_tokens_and_coalition_values_preserve_positions",
    "test_pair_differences_reveal_redundancy_and_synergy",
    "test_random_token_and_shuffled_value_controls_fail",
    "test_render_region_clip_image_has_exact_components",
    "test_sampled_shapley_matches_exact_and_is_seeded",
    "test_sampling_convergence_reports_seed_distribution",
    "test_shapley_efficiency_report_requires_complete_coalition_table",
    "test_vlm_modality_game_contains_expected_image_text_coalitions",
    "test_vlm_modality_shap_report_detects_synergy_and_efficiency",
    "test_vlm_region_game_keeps_background_as_negative_control",
    "test_vlm_region_shap_report_localizes_object_region",
]
