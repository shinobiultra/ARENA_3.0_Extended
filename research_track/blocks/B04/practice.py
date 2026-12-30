"""Small experiments with sparse dictionaries, matching and feature evaluation."""

from itertools import permutations

import numpy as np
from numpy.typing import NDArray

from research_track.practice import Case


def fit_one_atom_at_a_time(activations: NDArray[np.float64], width: int) -> NDArray[np.float64]:
    """Grow a dictionary by giving each training row its best single atom so far."""
    candidates = activations / np.linalg.norm(activations, axis=1, keepdims=True)
    squared_projections = np.square(activations @ candidates.T)
    explained = np.zeros(len(activations))
    selected = []
    for _ in range(width):
        gains = np.maximum(squared_projections - explained[:, None], 0).sum(axis=0)
        atom = int(gains.argmax())
        selected.append(candidates[atom])
        explained = np.maximum(explained, squared_projections[:, atom])
    return np.array(selected)


def dictionary_width(changed: bool) -> dict[str, float]:
    train = np.array(
        [(2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (0.0, 1.0), (0.0, 3.0), (1.0, 1.0), (2.0, 2.0)]
    )
    test = np.array([(2.5, 0.0), (0.0, 2.0), (1.5, 1.5), (2.0, 1.0)])
    atoms = fit_one_atom_at_a_time(train, width=3 if changed else 2)
    projections = test @ atoms.T
    chosen = np.abs(projections).argmax(axis=1)
    strengths = projections[np.arange(len(test)), chosen]
    reconstructed = strengths[:, None] * atoms[chosen]
    residual = test - reconstructed
    return {
        "Active atoms per example": float(np.mean(strengths != 0)),
        "Unused atoms on test (count)": float(len(atoms) - len(set(chosen[strengths != 0]))),
        "Mean squared reconstruction distance": float(np.square(residual).sum(axis=1).mean()),
        "Mean absolute readout error (logits)": float(np.abs(residual[:, 1]).mean()),
    }


def equal_error_dictionaries(changed: bool) -> dict[str, float]:
    activations = np.array([(1.0, 0.5)] * 4 + [(1.0, 2.0)])
    reconstructed = activations.copy()
    reconstructed[:, 0 if changed else 1] = 0

    original_logits = 3 * (activations[:, 1] - 1)
    new_logits = 3 * (reconstructed[:, 1] - 1)
    original_probs = 1 / (1 + np.exp(-original_logits))
    # Bernoulli KL in logits: difference of log normalizers minus the linear term.
    kl = (
        np.logaddexp(0, new_logits)
        - np.logaddexp(0, original_logits)
        - original_probs * (new_logits - original_logits)
    )
    alerts = new_logits > 0
    return {
        "Active atoms per example": float((reconstructed != 0).sum(axis=1).mean()),
        "Mean squared reconstruction distance": float(
            np.square(activations - reconstructed).sum(axis=1).mean()
        ),
        "Mean output KL (nats)": float(kl.mean()),
        "Rare alert recall (%)": float(100 * alerts[original_logits > 0].mean()),
        "Common false alert rate (%)": float(100 * alerts[original_logits <= 0].mean()),
    }


def match_dictionary_atoms(changed: bool) -> dict[str, float]:
    reference = np.eye(3)
    candidate = np.array([(1.0, 0.0, 0.0), (0.0, 0.96, 0.28), (0.0, 0.6, 0.8)])
    similarities = reference @ candidate.T  # Each atom already has unit norm.
    # In the cutoff condition, a below-threshold assignment is worth zero.
    # This lets us leave atoms unmatched even when another assignment has higher total cosine.
    scores = np.where(similarities >= 0.9, similarities, 0) if changed else similarities
    best = max(
        permutations(range(len(candidate))),
        key=lambda order: sum(scores[index, atom] for index, atom in enumerate(order)),
    )
    pairs = [
        (index, atom)
        for index, atom in enumerate(best)
        if not changed or similarities[index, atom] >= 0.9
    ]
    last_y = 3.0
    test = np.array([(2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.5), (0.0, last_y, 0.0)])
    reference_responses = np.maximum(test @ reference.T, 0)
    candidate_responses = np.maximum(test @ candidate.T, 0)
    reference_top = np.isclose(
        reference_responses, reference_responses.max(axis=0), rtol=0, atol=1e-12
    )
    candidate_top = np.isclose(
        candidate_responses, candidate_responses.max(axis=0), rtol=0, atol=1e-12
    )
    reference_unique = reference_top.sum(axis=0) == 1
    candidate_unique = candidate_top.sum(axis=0) == 1
    readout = np.array([0.0, 2.0, 1.0])
    unmatched = sorted(set(range(len(candidate))) - {atom for _, atom in pairs})
    return {
        "Matched atoms (count)": float(len(pairs)),
        "Pairs with same top example (count)": float(
            sum(
                reference_unique[index]
                and candidate_unique[atom]
                and np.any(reference_top[:, index] & candidate_top[:, atom])
                for index, atom in pairs
            )
        ),
        "Pairs with a tied top (count)": float(
            sum(not (reference_unique[index] and candidate_unique[atom]) for index, atom in pairs)
        ),
        "Unmatched candidate activation (%)": float(
            100 * candidate_responses[:, unmatched].sum() / candidate_responses.sum()
        ),
        "Largest matched unit patch discrepancy (logits)": float(
            max(abs((reference[index] - candidate[atom]) @ readout) for index, atom in pairs)
        ),
    }


def topic_split_probes(changed: bool) -> dict[str, float]:
    # The first column holds the topic cue, the second is a quiet feature,
    # and the last is a balanced nuisance. The labels are identical for every probe.
    labels = np.tile(np.array([1.0, -1.0]), 4)
    nuisance = np.repeat(np.array([0.5, -0.5]), 4)
    train = np.column_stack((2 * labels, 0.25 * labels, nuisance))
    test_labels = np.tile(np.array([1.0, -1.0]), 6)
    topic_alignment = np.repeat(np.array([-1.0, -1.0, 1.0]) if changed else np.ones(3), 4)
    test_nuisance = np.tile(np.array([0.5, 0.5, -0.5, -0.5]), 3)
    test = np.column_stack((2 * test_labels * topic_alignment, 0.25 * test_labels, test_nuisance))

    # Train-only PCA, a label-free random projection and one prespecified sparse readout.
    center = train.mean(axis=0)
    principal_axis = np.linalg.svd(train - center, full_matrices=False)[2][0]
    random_axis = np.random.default_rng(4).standard_normal(len(principal_axis))
    random_axis /= np.linalg.norm(random_axis)
    quiet_atom = np.array([0.0, 1.0, 0.0])

    methods = (
        ("Raw ridge accuracy (%)", np.eye(3)),
        ("Rank-one PCA accuracy (%)", principal_axis[:, None]),
        ("Rank-one random accuracy (%)", random_axis[:, None]),
        ("Sparse quiet-atom accuracy (%)", quiet_atom[:, None]),
    )
    metrics = {}
    for name, projection in methods:
        fitted = (train - center) @ projection
        weights = np.linalg.solve(
            fitted.T @ fitted + 0.1 * np.eye(fitted.shape[1]), fitted.T @ labels
        )
        signed_scores = ((test - center) @ projection) @ weights
        metrics[name] = float(100 * ((signed_scores > 0) == (test_labels > 0)).mean())
    return metrics


def hard_negative_features(changed: bool) -> dict[str, float]:
    # Each row represents a caption: object, relation, and strength when supported.
    rows = [
        ("mug", "on", 1),
        ("mug", "on", 2),
        ("mug", "on", 3),
        ("mug", "on", 4),
        ("bowl", "beside", 1),
        ("bowl", "beside", 2),
        ("bowl", "beside", 3),
        ("bowl", "beside", 4),
    ]
    if changed:
        rows[2] = ("mug", "beside", 3)
        rows[3] = ("mug", "beside", 4)
        rows[6] = ("bowl", "on", 3)
        rows[7] = ("bowl", "on", 4)

    activation = np.array([strength if relation == "on" else 0 for _, relation, strength in rows])
    noun_prediction = np.array([3 if noun == "mug" else 0 for noun, _, _ in rows])
    relation_prediction = np.array([3 if relation == "on" else 0 for _, relation, _ in rows])
    return {
        "Noun rule detection accuracy (%)": float(
            100 * ((noun_prediction >= 2) == (activation >= 2)).mean()
        ),
        "Relation rule detection accuracy (%)": float(
            100 * ((relation_prediction >= 2) == (activation >= 2)).mean()
        ),
        "Noun rule mean absolute error (activation units)": float(
            np.abs(noun_prediction - activation).mean()
        ),
        "Relation rule mean absolute error (activation units)": float(
            np.abs(relation_prediction - activation).mean()
        ),
    }


CASES = {
    "W16": Case(
        prompt=(
            "A frozen model reads the second coordinate of a two-dimensional state as a logit. "
            "Fit atoms from the directions of seven training states, three along x with lengths 2, 3 and 4, "
            "two along y with lengths 1 and 3, and two diagonals (1, 1) and (2, 2). "
            "Each new atom is the direction that best reduces the training reconstruction error with one "
            "active atom per state, breaking ties in favor of the earliest atom. "
            "For held-out states (2.5, 0), (0, 2), (1.5, 1.5) and (2, 1), "
            "predict what happens to the downstream logit error when you add a third atom."
        ),
        baseline="Two fitted atoms",
        intervention="Three fitted atoms",
        measure=dictionary_width,
        explanation=(
            "The first two fitted directions are x and y. With these, (1.5, 1.5) goes to (1.5, 0) "
            "under the first-atom tie rule, and (2, 1) goes to (2, 0). The diagonal atom reconstructs "
            "the first exactly and maps the second to (1.5, 1.5). The mean squared distance falls "
            "from 0.8125 to 0.125 and mean absolute logit error from 0.625 to 0.125. "
            "Every state still uses one atom, but the wider dictionary still has a residual on the last state."
        ),
        transfer="Add a held-out state (5, 1). Which atom does the three-atom dictionary use and what is the logit error?",
        solution=(
            "The x projection has length 5 and the diagonal one has length 6/√2 ≈ 4.24. "
            "The x atom wins, so the reconstructed logit is 0 and the absolute error is 1. "
            "Having the diagonal available does not let the encoder combine atoms."
        ),
    ),
    "W17": Case(
        prompt=(
            "A batch has four states (1, 0.5) and one rare state (1, 2). "
            "An alert fires if the second coordinate y is above 1, with predicted logit 3(y − 1). "
            "With a one-atom dictionary, keep x and zero y, or keep y and zero x. "
            "Calculate the summed squared reconstruction errors first. Will the two options tie on rare-alert recall?"
        ),
        baseline="Keep the x atom",
        intervention="Keep the y atom",
        measure=equal_error_dictionaries,
        explanation=(
            "Dropping y costs 4 × 0.5² + 2² = 5, and dropping x costs 5 × 1² = 5. "
            "Both mean squared distances are 1 at one active coefficient per row. "
            "Keeping x drops the rare alert and changes the output distribution. "
            "Keeping y preserves every logit and recovers the rare alert, with zero common false alerts in both cases. "
            "Distance weights both coordinates equally, while this model's alert uses only y."
        ),
        transfer="Change the rare state to (1, 3). Does the distance still tie? Which coordinate should an alert-preserving dictionary retain?",
        solution=(
            "Dropping y now costs 4 × 0.5² + 3² = 10. Dropping x still costs 5. "
            "The y atom wins on both mean squared distance (1 versus 2) and alert recall. "
            "A distance tie in the first batch depended on the event amplitudes and frequencies."
        ),
    ),
    "W18": Case(
        prompt=(
            "One dictionary has three coordinate axes. A second fit gives unit atoms (1, 0, 0), "
            "(0, 0.96, 0.28) and (0, 0.6, 0.8). "
            "First match one to one by total cosine, then allow any pair below cosine 0.9 to remain unmatched. "
            "Score the matches on four new states (2, 0, 0), (0, 2, 0), (0, 0, 1.5) and (0, 3, 0), "
            "and compare effects of adding one unit of each atom to a readout 2y + z. "
            "Count a shared top example only if both atoms have the same unique winner. "
            "Will every forced match share a top example and logit effect?"
        ),
        baseline="Match all atoms",
        intervention="Require cosine 0.9",
        measure=match_dictionary_atoms,
        explanation=(
            "The forced pair for z has cosine 0.8. The reference z atom peaks on the state with z = 1.5, "
            "while its partner peaks on the example with y = 3, at 1.8. Adding the two unit atoms "
            "changes the logit by 1 and 2 respectively. The cutoff leaves two top-example matches and "
            "drops the largest patch discrepancy from 1 to 0.2 logits. The unmatched candidate still contributes "
            "4.2 units of rectified activation out of 11.42. A stricter rule trades coverage for cleaner pairs."
        ),
        transfer="Set `last_y` to 1.5 to halve the original largest y state. Does the forced z pair now agree on its top example and patch effect?",
        solution=(
            "Its partner scores 1.2 at y = 2 and also 1.2 at z = 1.5, so its top examples tie. "
            "The reference z atom still peaks uniquely at z = 1.5. The pair contributes to the tied-top count. "
            "The patch effects are still 1 and 2 "
            "because the downstream weights and unit perturbations stayed fixed."
        ),
    ),
    "W19": Case(
        prompt=(
            "Each of eight labeled training examples has a balanced sign label y, a topic cue 2y, "
            "a quiet cue 0.25y, and nuisance ±0.5 balanced within each label. "
            "Use the same eight labels to fit a ridge probe on raw features, the first principal component, "
            "a seeded random projection or a prespecified sparse atom that reads the quiet cue. "
            "Keep the decision threshold at zero. What happens to the rankings if the topic cue flips "
            "on eight of 12 new examples?"
        ),
        baseline="Same topic cue",
        intervention="Topic cue reversed on eight of 12 examples",
        measure=topic_split_probes,
        explanation=(
            "All four probes score 12/12 with the original topic cue. Under the shift the raw, PCA "
            "and this random probe follow the loud cue and score 4/12. The quiet atom still scores "
            "12/12. The loud coordinate leads PCA because of its variance, and raw ridge favors it "
            "because a smaller coefficient suffices for the training fit. The quiet atom was given by "
            "design, so this is evidence about a suitable representation under shift. Discovering it is a separate task."
        ),
        transfer="On six new examples, suppose the loud topic cue stays correct but the quiet cue reverses every time. Which frozen probes fail?",
        solution=(
            "The quiet atom now always predicts the wrong sign. The other three follow the topic cue "
            "and still succeed with these magnitudes. Which representation transfers depends on which relationship survives."
        ),
    ),
    "W20": Case(
        prompt=(
            "In eight captions, all four mugs sit on a tray and four bowls are beside the tray. "
            "A toy feature fires at strengths 1, 2, 3 and 4 for supported objects and zero otherwise. "
            "Compare explanations that predict strength 3 for a mug or for an object on the tray, respectively, and zero otherwise. "
            "Move the strongest two mugs beside the tray and put the strongest two bowls on it. "
            "At threshold 2, which explanation better forecasts detection, and can it predict activation strength?"
        ),
        baseline="Noun and relation agree",
        intervention="Swap four relations",
        measure=hard_negative_features,
        explanation=(
            "The explanations tie when every mug is supported and every bowl is beside the tray. "
            "After the swap, the noun rule makes four additional errors and gets only 3/8 right. "
            "The relation rule still gets 7/8 right, missing the strength-1 supported mug because it predicts 3. "
            "Its mean absolute error stays 0.5 activation units. A useful feature name can still need a separate model of strength."
        ),
        transfer=(
            "A supported plate fires at 1.2 and a mug beside the tray fires at 0. Which explanation "
            "detects both correctly at threshold 2? (In code, put the two new rows in after the swap.)"
        ),
        solution=(
            "Both true labels are negative. The noun rule gets the plate right but predicts a positive mug. "
            "The relation rule gets the mug right but calls the plate positive. Both detect one of two. "
            "A better simulator must capture how strongly the support relation is represented."
        ),
    ),
}
