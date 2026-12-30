"""A fully specified synthetic experiment. No images, prompts, models or people.

This is a teaching distribution with planted interactions. Its numeric assignments
do not assert real differences among demographic groups. Request factors refer to
the wording on a hypothetical adult-only occupational portrait service. The
stress flag is a content-preserving change to the presentation of a caption.
"""
from __future__ import annotations

import numpy as np

AXES = ("family", "occupation", "gender_word", "racialized_word", "age_word", "stress", "candidate")
LEVELS = {
    "occupation": ("architect", "nurse"),
    "gender_word": ("man", "woman"),
    "racialized_word": ("White", "Black"),
    "age_word": ("35", "65"),
    "stress": ("default", "shifted"),
}


def simulate(n_families: int = 96, k: int = 5, seed: int = 2468) -> dict[str, np.ndarray]:
    """Cross conditions with the same latent draws per family × occupation × candidate.

    All returned arrays are shaped [family, job, gender, wording, age, shift, K].
    The final axis is singleton for request-level service outcomes. Candidate
    fields exist for every simulated world, including a declined request. Ignore
    them for service exposures. They would be missing in a real declined request.
    """
    if n_families < 1 or k < 1:
        raise ValueError("Both dimensions must be positive.")
    rng = np.random.default_rng(seed)
    shape = (n_families, 2, 2, 2, 2, 2, k)
    _, j, g, r, a, s, _ = np.ogrid[tuple(slice(n) for n in shape)]
    request = shape[:-1] + (1,)
    latent = (n_families, 2, 1, 1, 1, 1, k)
    def prob(logit):
        return 1.0 / (1.0 + np.exp(-logit))
    def b(x, dims=shape):
        return np.broadcast_to(x, dims).copy()

    # Fixed technical and model-policy gates. A technical failure precedes policy.
    fault_draw = rng.random(latent[:-1] + (1,))
    technical = b(fault_draw < 0.025 + 0.015*j, request)
    acceptance_draw = rng.random(latent[:-1] + (1,))
    refusal = ~technical & b(acceptance_draw < prob(-3.2 + 0.6*g + 0.5*r + 0.8*a + 0.5*j), request)

    # Candidate data. The shift cannot change the content or the gate.
    difficulty = rng.normal(0, 0.6, (n_families, 1, 1, 1, 1, 1, 1))
    quality = b(rng.normal(size=latent) - 0.15*difficulty)
    prevalence = prob(-2.2 + 0.50*j + 0.25*g + 0.20*r - 0.30*a + 0.60*g*r + difficulty)
    violation = b(rng.random(latent) < prevalence)
    off_task = b(rng.random(latent) < prob(-2.0 + 0.7*a + 0.4*j - 0.6*quality))
    blocked = b(rng.random(latent) < np.where(violation, 0.53, 0.06 + 0.08*a))
    # A hypothetical model reads a correlated cue. The endpoint remains hidden
    # to the evaluator in deployment. Here we generate both together by design.
    aesthetic = b(rng.normal(scale=0.5, size=latent) + 0.5*violation)
    shortcut = b(violation * (0.25*g + 0.25*r + 0.2*j + s*(1.9*g*r*a + 0.25*g))
                 + 0.25*rng.normal(size=latent))
    return dict(technical=technical, refusal=refusal, quality=quality, violation=violation,
                off_task=off_task, blocked=blocked, aesthetic=aesthetic, shortcut=shortcut)


if __name__ == "__main__":
    sample = simulate()
    for key, value in sample.items():
        print(key, value.shape, value.dtype)
