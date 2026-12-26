"""Independent checks for the W48 prior reversal."""

import numpy as np
import pytest

from research_track.blocks.B10.w48_priors import matches, prior_reversal
from research_track.blocks.B10.w48_witness import make_world


def test_detector_follows_pixels_with_the_question_held_fixed():
    for seed in range(12):
        world = make_world(seed)
        assert matches(world, world.pictures["present"])
        assert not matches(world, world.pictures["hard"])
        with pytest.raises(ValueError, match="one patch"):
            matches(world, world.pictures["easy"])


def test_reverse_prior_changes_conflict_decisions_without_changing_the_slopes():
    tables = prior_reversal()
    odds = np.array([[1 / 8, 1 / 2], [2, 8]])
    for name, prior_odds in (("balanced", 1), ("common", 3), ("rare", 1 / 3)):
        np.testing.assert_allclose(np.exp(tables[name]), odds * prior_odds)
    assert tables["common"][0, 1] > 0 > tables["balanced"][0, 1]
    assert tables["rare"][1, 0] < 0 < tables["balanced"][1, 0]
    np.testing.assert_allclose(tables["common"] - tables["rare"], np.log(9))
