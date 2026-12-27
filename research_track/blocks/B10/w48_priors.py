"""W48 optional control. Keep the four test cells fixed while reversing a fitted prior."""

from itertools import product

import numpy as np

from research_track.blocks.B10.w48_witness import (
    MASKS,
    PAINT,
    SHAPES,
    World,
    four_cells,
    make_world,
)


def matches(world: World, picture: np.ndarray) -> bool:
    """Identify the silhouette of the queried colour, using pixels only.

    Present and hard-negative pictures contain exactly one patch of this colour.
    Translate both sets of pixels to a common origin before comparing them.
    """
    y, x = np.where(np.all(picture == PAINT[world.colour], axis=-1))
    seen = np.column_stack((x, y))
    target = np.asarray(MASKS[SHAPES.index(world.shape)])
    if len(seen) != len(target):
        raise ValueError("Expected one patch of the queried colour")

    def silhouette(points: np.ndarray) -> set[tuple[int, int]]:
        return {(int(dx), int(dy)) for dx, dy in points - points.min(axis=0)}

    return silhouette(seen) == silhouette(target)


def prior_reversal() -> dict[str, np.ndarray]:
    """Rows are absent/present, columns are claims of absence/presence.

    The image and witness coefficients are stipulated, not estimated from a VLM.
    The intercept alone is fitted to binary training labels. The held-out worlds
    never determine the intercept or the coefficients.
    """
    worlds = [make_world(seed) for seed in range(1000, 1008)]
    signal = np.array(
        [
            [1 if matches(world, world.pictures[kind]) else -1 for kind in ("hard", "present")]
            for world in worlds
        ]
    )
    tables = {}
    for name, positives in (("balanced", 4), ("common", 6), ("rare", 2)):
        labels = np.arange(8) < positives
        intercept = np.log(labels.sum() / (~labels).sum())
        margins = intercept + signal[:, :, None] * np.log(4) + np.array([-1, 1]) * np.log(2)
        tables[name] = margins.mean(axis=0)
    return tables


if __name__ == "__main__":
    present, claim = np.array(list(product((False, True), repeat=2))).T
    for name, table in prior_reversal().items():
        print(name, "yes-minus-no margins in nats")
        print(np.round(table, 3))
        print({k: round(float(v), 3) for k, v in four_cells(table.ravel(), present, claim).items()})
