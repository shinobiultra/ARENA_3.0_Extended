"""Recompute the live measurements for the six mechanism forecasts."""

import numpy as np

from . import badge, lab, mid_lens

SEED = 47


def measurements():
    """Evaluate the toy sweeps and the three transformer arms on validation pairs."""
    yield lab.verbalize(seed=SEED, offset=1, epochs=8)[1, 2]
    yield lab.retrieval(seed=SEED, strength=0.90)[-1]

    train, validation, _ = badge.splits()
    sft = badge.fit_supervised(train, SEED)
    scores, truth, conflict = mid_lens.readers(sft, train, validation, SEED)
    yield np.mean((scores["scaled"] >= 0) == (truth > 0))
    yield np.mean((scores["raw"][conflict] >= 0) == (truth[conflict] > 0))

    for reward, reader in (("truth", "raw"), ("badge", "ridge")):
        policy = {key: value.copy() for key, value in sft.items()}
        badge.policy_train(policy, train, SEED + 3, reward, 100)
        scores, truth, conflict = mid_lens.readers(policy, train, validation, SEED)
        yield np.mean((scores[reader][conflict] >= 0) == (truth[conflict] > 0))


if __name__ == "__main__":
    for number, result in enumerate(measurements(), 1):
        print(f"Q{number}  {result:.4f}")
