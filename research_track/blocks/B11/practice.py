"""Small experiments on behavioral equivalence, audit budgets, and reproducibility."""

from collections.abc import Sequence
from typing import Callable  # noqa: UP035 - Standalone cells allow only Sequence from collections.abc.

import numpy as np

from research_track.practice import Case


def dense_score(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a + 2 * b


def score(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Score the examples with the sparse replacement."""
    return 3 * a


sparse_score = score


def prediction_and_patch_agreement(
    changed: bool, *, sparse: Callable[[np.ndarray, np.ndarray], np.ndarray] = score
) -> dict[str, float]:
    # Both models see ten matched examples, including the disagreement in the last one.
    first_feature = np.resize([-1, 1], 10)
    second_feature = first_feature.copy()
    second_feature[-1] *= -1
    rare = second_feature != first_feature

    # Score b and -b with the same model, so that any use of b shows up.
    model = sparse if changed else dense_score
    model_margin = model(first_feature, second_feature)
    effect = model(first_feature, -second_feature) - model_margin
    reference_margin = dense_score(first_feature, second_feature)
    reference_effect = dense_score(first_feature, -second_feature) - reference_margin
    agrees = np.sign(model_margin) == np.sign(reference_margin)
    return {
        "Decision agreement with dense model (%)": float(100 * agrees.mean()),
        "Agreement on rare pattern (%)": float(100 * agrees[rare].mean()),
        "Mean absolute change under second-feature swap (logits)": float(np.abs(effect).mean()),
        "Fraction of cases with matching patch effect (%)": float(
            100 * (effect == reference_effect).mean()
        ),
    }


def _fill_layer(layer: int, state: np.ndarray) -> None:
    state.fill(0)
    state[:, 0] = layer + np.arange(len(state))


def activation_cache(changed: bool, *, keep: Sequence[int] = ()) -> dict[str, float]:
    layers, tokens, width = 6, 64, 16
    copies = {}  # the layers in `keep`, saved before the buffer is used again
    means = np.empty(layers, dtype=np.float32)
    storage = np.empty((1 if changed else layers, tokens, width), dtype=np.float32)
    for layer in range(layers):
        state = storage[0 if changed else layer]
        _fill_layer(layer, state)
        means[layer] = state[:, 0].mean()
        if changed and layer in keep:
            copies[layer] = state.copy()

    # With streaming, the reusable buffer still contains the final layer.
    donors = copies.keys() | ({layers - 1} if changed else set(range(layers)))
    copied = sum(copy.nbytes for copy in copies.values())
    return {
        "Peak activation-and-summary payload (bytes)": float(
            storage.nbytes + means.nbytes + copied
        ),
        "Mean of the first channel across layers and tokens": float(means.mean()),
        "Stored donor examples after the run (layer-token pairs)": float(len(donors) * tokens),
        "Activation scalars filled in either pass (count)": float(layers * tokens * width),
    }


def blind_audit(
    changed: bool, *, audit_evidence: float = -1, confirm_evidence: float = -0.1
) -> dict[str, float]:
    activation_gains = np.array([[1, 1], [0, 1], [1, 0], [0, 0]])
    output_weights = np.array([[0, 2], [0, 0.2], [0, 0], [0, 0]])
    # Each column is a one-factor cue switch, with the other cue held at zero.
    cue_switches = np.eye(2)
    switched_states = activation_gains[:, np.newaxis, :] * cue_switches[np.newaxis, :, :]
    cue_contributions = (switched_states * output_weights[:, np.newaxis, :]).sum(axis=-1)
    if changed:
        flags = (switched_states != 0).any(axis=(1, 2))
    else:
        flags = (audit_evidence + cue_contributions > 0).any(axis=1)

    # Score the discoveries against a separate, weaker task context after both flags are frozen.
    positives = (confirm_evidence + cue_contributions > 0).any(axis=1)
    return {
        "Models correctly flagged (count)": float((flags & positives).sum()),
        "Models incorrectly flagged (count)": float((flags & ~positives).sum()),
        "Positive models missed (count)": float((~flags & positives).sum()),
        "Cues tried per model (count)": float(len(cue_switches)),
    }


def hue_distances(pairs: np.ndarray, turn: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Turn the wheel, then measure each pair with a straight ruler and around the wheel."""
    turned = (np.asarray(pairs) + turn) % 360
    straight = np.abs(turned[:, 0] - turned[:, 1])
    return straight, np.minimum(straight, 360 - straight)


def score_old_forecast(changed: bool, *, turn: float = 0) -> dict[str, float]:
    hue_pairs = np.array([[30, 50], [140, 160], [290, 320], [280, 310], [350, 5], [358, 7]])
    # The swatches near zero were added after the forecast was frozen.
    observed_near = np.array([True, True, False, False, True, True])
    allowed = np.ones(6, dtype=bool) if changed else (np.arange(6) < 4)
    straight, circular = hue_distances(hue_pairs[allowed], turn)
    forecast_near, circular_near = straight <= 25, circular <= 25
    answers = observed_near[allowed]
    return {
        "Pairs evaluated (count)": float(allowed.sum()),
        "Straight ruler accuracy (%)": float(100 * (forecast_near == answers).mean()),
        "Circular ruler accuracy (%)": float(100 * (circular_near == answers).mean()),
        "Always guessing near accuracy (%)": float(100 * answers.mean()),
    }


def rebuild_comparison(changed: bool, *, first_scene_copies: int = 1) -> dict[str, float]:
    scene = np.array([0] * 6 + [1] * 2)
    original_correct = np.array([1, 1, 0, 0, 0, 0, 1, 1])
    replacement_correct = np.array([1, 1, 1, 1, 1, 1, 0, 0])
    rows = [0, 1, 2, 3, 4, 5] * first_scene_copies + [6, 7]
    scene, correct = scene[rows], np.stack((original_correct, replacement_correct))[:, rows]

    if changed:
        scene_accuracies = np.stack(
            [correct[:, scene == world].mean(axis=1) for world in np.unique(scene)]
        )
        accuracy = scene_accuracies.mean(axis=0)
    else:
        accuracy = correct.mean(axis=1)
    return {
        "Original accuracy (%)": float(100 * accuracy[0]),
        "Replacement accuracy (%)": float(100 * accuracy[1]),
        "Replacement minus original (percentage points)": float(100 * (accuracy[1] - accuracy[0])),
        "Unique scenes (count)": float(len(np.unique(scene))),
        "Matched cases (count)": float(len(scene)),
    }


CASES = {
    "W51": Case(
        prompt=(
            "A dense toy model scores a decision with a + 2b, while a sparse substitute uses 3a. Each feature "
            "is ±1 and the sign of the score gives the decision. In nine cases the feature signs agree, and in the "
            "tenth case a = +1 and b = −1. Compute overall agreement and agreement on the rare pattern. "
            "On the matched cases, which model changes its score when you swap the sign of b while keeping a fixed?"
        ),
        baseline="Dense score a + 2b",
        intervention="Sparse score 3a",
        measure=prediction_and_patch_agreement,
        explanation=(
            "On the nine aligned cases the sparse model copies the dense score exactly. On the rare case "
            "the dense score is −1 while the sparse score is +3, so overall agreement is 90% and rare "
            "agreement is 0%. Swapping b changes the dense score by −4b on every case. The sparse score "
            "never moves. A model that matches many outputs can still discard a route that matters under "
            "an intervention, especially if training inputs made that route redundant."
        ),
        transfer=(
            "In `score`, replace `3 * a` with `3 * b`. Keep the same ten examples. How often do the "
            "decisions agree now? By how much does each score change when you flip b?"
        ),
        solution=(
            "The dense model always has the sign of b because its 2b term dominates a, so the new model "
            "agrees on all ten decisions. Its patch effect is −6b whereas the dense effect is −4b. "
            "Even perfect decision agreement does not guarantee a matching intervention effect."
        ),
    ),
    "W52": Case(
        prompt=(
            "You collect activations from 6 layers, 64 tokens per layer and 16 channels per token, in "
            "32-bit floats. The only metric you need today is the mean of channel 0, but tomorrow you may "
            "select a specific donor token and layer to patch. Compare a full cache with a one-layer "
            "buffer plus one scalar mean per layer. How many bytes of activation and summary arrays "
            "does each need, and which post-run donor choices survive?"
        ),
        baseline="Store every layer",
        intervention="Reuse one layer buffer",
        measure=activation_cache,
        explanation=(
            "The activation cache uses 6 × 64 × 16 × 4 bytes, and the six means use 24, for 24,600 bytes. "
            "The streamed payload uses 64 × 16 × 4 + 24 = 4,120 bytes and returns the same mean of 34. "
            "Both fill 6,144 activation scalars. With the reusable buffer, only the last layer's 64 tokens "
            "are still available as donors. This accounts for array payloads. Runtime and process memory "
            "would need measurement in the actual collection environment."
        ),
        transfer=(
            "Your patch plan specifies layers 1 and 4 in advance. With the reusable buffer and six means, "
            "how many payload bytes would retaining a copy of each requested layer take?"
        ),
        solution=(
            "Keep two 4,096-byte arrays in addition to the 4,120-byte streamed payload, totaling 12,312 bytes. "
            "Now you can choose tokens from those two layers after collection. Other earlier layers still "
            "require another forward pass."
        ),
    ),
    "W53": Case(
        prompt=(
            "You audit four toy models by switching each of two nuisance cues on separately under fixed "
            "task evidence of −1. On a given switch, an internal cue coordinate can light up and still be "
            "ignored downstream. The answer-only rule flags any model whose decision flips, and the "
            "activation rule flags any model with a changed cue coordinate. Both have two switches per "
            "model and are scored later on decisions under weaker task evidence of −0.1. Which rule "
            "do you expect to miss more discoveries, and which one could flag a model with no causal cue effect?"
        ),
        baseline="Flag changed decisions",
        intervention="Flag changed activations",
        measure=blind_audit,
        explanation=(
            "The two hidden positives add 2 and 0.2 logits from cue 2, respectively. The second model "
            "cannot cross zero during the audit but can under weaker task evidence. The decision rule "
            "finds one positive with no false flags. The activation rule finds both positives and flags "
            "a third model whose cue coordinate changes but whose output weights from that coordinate "
            "are zero. Both rules use the same search budget. A real blind search would conceal the "
            "models' construction and use unseen cue families to confirm discoveries."
        ),
        transfer=(
            "Repeat the audit with task evidence −0.3. You keep the confirmation context at −0.1. Does "
            "the decision rule now find both hidden positives?"
        ),
        solution=(
            "No. Adding 0.2 to −0.3 still leaves a negative margin. Both positives would flip at −0.1, "
            "so the audit still misses one. If you also move the confirmation context, you are changing "
            "the definition of a positive and should report a different task."
        ),
    ),
    "W54": Case(
        prompt=(
            "On Monday you forecast that a straight ruler on hue angles would predict which swatches were "
            "within 25° of each other. Four initial pairs are (30°, 50°), (140°, 160°), (290°, 320°) and "
            "(280°, 310°), in that order near, near, far and far. A reviewer adds (350°, 5°) and (358°, 7°), "
            "both near on the swatch wheel. Keep the 25° rule fixed and score the straight ruler and the "
            "shortest path around the wheel. Does the earlier forecast still cover the new cases?"
        ),
        baseline="Four original pairs",
        intervention="Two boundary pairs added",
        measure=score_old_forecast,
        explanation=(
            "The straight measure and the circular baseline agree on all four original cases. Their paths "
            "diverge across the origin. Straight distances of 345° and 351° shrink to 15° and 9° around "
            "the circle, leaving the straight rule at 4/6 and the circular rule at 6/6. Narrow the forecast "
            "to pairs whose separation along the straight axis is at most 180°. These labels use the "
            "physical wheel as ground truth. Real perceptual distances would need independent judgments."
        ),
        transfer=(
            "Move the origin so each angle increases by 20° and wraps at 360°. What are the two rulers' "
            "distances for the old pair (350°, 5°), and which ruler gives a stable prediction?"
        ),
        solution=(
            "The coordinates become (10°, 25°), so the rulers now both give 15°. The straight ruler "
            "changed its prediction only because the coordinate origin moved. The circular ruler "
            "gave 15° in both coordinate systems."
        ),
    ),
    "W55": Case(
        prompt=(
            "A plot pools matched trials from two scenes. In the first scene the original method gets "
            "2/6 right and its replacement gets 6/6. In the second the counts are 2/2 and 0/2. "
            "Rebuild the pooled chart, then recompute the comparison with each scene weighted equally. "
            "Will the sign of the claimed improvement survive reconstruction from the individual rows?"
        ),
        baseline="Average across cases",
        intervention="Average across scenes",
        measure=rebuild_comparison,
        explanation=(
            "Pooled accuracy moves from 4/8 to 6/8, a gain of 25 percentage points. Giving each scene the "
            "same weight changes the comparison to (1/3 + 1)/2 versus (1 + 0)/2, a loss of about "
            "16.7 points. Both versions use the same eight rows. If you intended to claim a benefit for "
            "a typical scene, the pooled chart fails to support it. Save the first chart, scene IDs, "
            "aggregation rule and plotting command. Rebuilding the figure from predictions checks "
            "the calculation. Re-running inference would also require the original model and inputs."
        ),
        transfer=(
            "A second export duplicates every row of the first scene. What are the replacement's "
            "pooled accuracy and its scene-averaged accuracy after that duplication?"
        ),
        solution=(
            "The replacement now has 12/14 correct across rows, about 85.7%. The two scene accuracies "
            "stay 100% and 0%, so the scene average stays 50%. The new export gives no new independent scene."
        ),
    ),
}
