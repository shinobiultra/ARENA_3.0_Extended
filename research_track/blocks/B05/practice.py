"""Interventions in small forward models with known alternative explanations."""

from math import exp, sqrt

from research_track.practice import Case


def restore_role_margin(changed: bool) -> dict[str, float]:
    corrupted_site = (-1.0, 1.0)
    clean_site = (1.0, 1.0)
    unrelated_site = (-1.0, -1.0)
    backup = 0.5

    def margins(site: tuple[float, float]) -> tuple[float, float]:
        role, number = site
        return 3 * role + backup, 2 * number

    patched = clean_site if changed else corrupted_site
    margin, number_margin = margins(patched)
    corrupted_margin, _ = margins(corrupted_site)
    unrelated_margin, unrelated_number = margins(unrelated_site)
    return {
        "Role margin (logits)": margin,
        "Role restoration (logits)": margin - corrupted_margin,
        "Unrelated donor role shift (logits)": unrelated_margin - corrupted_margin,
        "Patched number margin (logits)": number_margin,
        "Unrelated donor number margin (logits)": unrelated_number,
    }


def prune_redundant_routes(changed: bool) -> dict[str, float]:
    # Rows are prompts, each with a response from route A and route B.
    validation = [(1, 1), (1, 1), (1, 0), (0, 1)]
    holdout = [(1, 1), (1, 1), (0, 1), (0, 0)]

    def coverage(rows: list[tuple[int, int]], routes: set[int]) -> float:
        return 100 * sum(any(row[route] for route in routes) for row in rows) / len(rows)

    kept = {0, 1}
    order = (1, 0) if changed else (0, 1)
    for route in order:
        proposed = kept - {route}
        if coverage(validation, proposed) >= 75:
            kept = proposed
    return {
        "Routes kept (count)": float(len(kept)),
        "Pruning-set coverage (%)": coverage(validation, kept),
        "Held-out coverage (%)": coverage(holdout, kept),
        "Held-out coverage after restoration (%)": coverage(holdout, {0, 1}),
    }


def interchange_along_direction(changed: bool) -> dict[str, float]:
    base = (1.0, 1.0)
    donor = (1.0, -1.0) if changed else (-1.0, -1.0)
    direction = (1 / sqrt(2), 1 / sqrt(2))
    projected_difference = sum(
        (source - target) * component
        for source, target, component in zip(donor, base, direction, strict=True)
    )
    mixed_patch = (
        base[0] + projected_difference * direction[0],
        base[1] + projected_difference * direction[1],
    )
    x_patch = (donor[0], base[1])

    def forward(state: tuple[float, float]) -> float:
        return state[0]

    base_score = forward(base)
    return {
        "Original donor score shift (logits)": forward(donor) - base_score,
        "Score shift after patching only x (logits)": forward(x_patch) - base_score,
        "Score shift after patching mixed direction (logits)": forward(mixed_patch) - base_score,
        "Change in unused donor coordinate": donor[1] - base[1],
    }


def attention_surrogate(changed: bool) -> dict[str, float]:
    q, k = 1.0, 1.0
    new_q, new_k = 2.0, 0.4 if changed else 1.0
    delta_q, delta_k = new_q - q, new_k - k
    first_order_change = delta_q * k + q * delta_k
    interaction = delta_q * delta_k
    original_score = q * k
    original_change = new_q * new_k - original_score

    def probability(score: float) -> float:
        # The competing token's attention score is fixed at zero.
        return 1 / (1 + exp(-score))

    baseline_probability = probability(original_score)
    return {
        "First-order score shift": first_order_change,
        "Interaction term": interaction,
        "Original model score shift": original_change,
        "Predicted attention shift (percentage points)": 100
        * (probability(original_score + first_order_change) - baseline_probability),
        "Original attention shift (percentage points)": 100
        * (probability(original_score + original_change) - baseline_probability),
    }


def patch_or_edit_fact(changed: bool) -> dict[str, float]:
    target = (0.5, 0.0)
    clean_donor = (1.5, 0.0)
    synonyms = (0.25, 0.5)
    unrelated = (0.4, -0.8)
    orthogonal = (0.0, 1.0)
    original_weight = 1.0
    matched_effect = original_weight * (clean_donor[0] - target[0])
    edited_weight = original_weight + matched_effect / target[0] if changed else original_weight

    def shift(state: tuple[float, float]) -> float:
        return (edited_weight - original_weight) * state[0]

    return {
        "Target shift on first pass (logits)": shift(target) if changed else matched_effect,
        "Fresh target shift (logits)": shift(target),
        "Synonym shift (logits)": shift(synonyms),
        "Unrelated fact shift (logits)": shift(unrelated),
        "Orthogonal fact shift (logits)": shift(orthogonal),
    }


CASES = {
    "W21": Case(
        prompt=(
            'In a toy role circuit, ask “Who did the pilot lend a map to? To the ___” after corrupting the recipient cue. '
            "One head writes a pair (recipient sign, singular sign). The corrupted state is (−1, 1), "
            "a matched clean recipient is (1, 1), and an unrelated plural noun gives (−1, −1). "
            "The recipient margin is three times the recipient sign plus 0.5 from another path, and the number margin "
            "is twice the singular sign. Predict the signed changes from swapping in the matched donor and the unrelated donor."
        ),
        baseline="Swap the state with itself",
        intervention="Swap in the matched recipient",
        measure=restore_role_margin,
        explanation=(
            "The clean swap shifts the role margin from −2.5 to 3.5, a +6 logit rescue, "
            "with the number margin still at +2. The unrelated donor leaves the role at −2.5 "
            "but changes number to −2, so the hook can also perturb a collateral output. "
            "This result localizes an effect at the selected head on this template. The untouched backup also contributes."
        ),
        transfer="On a passive template, the backup contribution is −4 instead of +0.5. Does the same clean swap restore the preferred answer?",
        solution=(
            "The swap still adds 6 logits, from −7 to −1, but the margin stays negative. "
            "A reproducible signed effect can fall short of restoring the behavior."
        ),
    ),
    "W22": Case(
        prompt=(
            "Two routes can each trigger the same output. On four pruning prompts their success pairs are "
            "(1, 1), (1, 1), (1, 0), (0, 1), where 1 marks a firing route. "
            "Remove each route if at least three prompts still fire, then check four held-out pairs "
            "(1, 1), (1, 1), (0, 1), (0, 0). "
            "Does reversing the deletion order change the route kept or the coverage on either set?"
        ),
        baseline="Try deleting route A first",
        intervention="Try deleting route B first",
        measure=prune_redundant_routes,
        explanation=(
            "The first deletion succeeds in either order. The second would remove the last route and fail the "
            "75% rule. Keeping B covers 3/4 held-out examples, while keeping A covers 2/4. Both achieved 3/4 "
            "on the pruning set. Restoring the dropped route covers 3/4 in either case. The order can hide a "
            "second useful route, and the last held-out prompt shows that both routes together have limited coverage."
        ),
        transfer="If you require all four pruning prompts to fire, can the procedure delete either route? What happens on the held-out set?",
        solution=(
            "No single-route solution reaches 4/4 on the pruning set, so both orders keep both. "
            "The held-out set still gets 3/4 because its last prompt never fires."
        ),
    ),
    "W23": Case(
        prompt=(
            "A two-coordinate model outputs x and never reads z. Start at (x, z) = (1, 1) and swap in "
            "either just the donor's x or just its projection along the unit direction (1, 1)/√2. "
            "The first donor is (−1, −1), so both coordinates move together. "
            "Change the donor to (1, −1), leaving the used coordinate fixed. "
            "Will either patch claim a change that the full donor input does not produce?"
        ),
        baseline="Donor differs on both coordinates",
        intervention="Donor differs only on z",
        measure=interchange_along_direction,
        explanation=(
            "For the first donor both patches change the score by −2. For the second, the full donor "
            "and x-only patch give zero shift. The mixed direction takes dot((0, −2), (1, 1)/√2) = −√2 "
            "and adds −1 to x. It creates a new route from donor z to target x that the original model never uses. "
            "Correlated donors alone cannot tell the two patch rules apart."
        ),
        transfer="Use donor (3, −1) with the same base. How do the x-only and mixed patches compare?",
        solution=(
            "The x-only patch shifts the output by +2. The donor difference (2, −2) has zero dot product "
            "with the mixed direction, so the mixed patch now has no effect despite the real +2 shift."
        ),
    ),
    "W24": Case(
        prompt=(
            "One attention candidate has initial scalar query and key q = k = 1. Its attention score "
            "gives a softmax probability against a distractor with score 0. "
            "A first-order surrogate estimates score changes as kΔq + qΔk. "
            "First set q to 2 with k fixed, then also set k to 0.4. "
            "Predict the sign of the attention change in each run, both for the surrogate and for the original product qk."
        ),
        baseline="Change query only",
        intervention="Change query and key",
        measure=attention_surrogate,
        explanation=(
            "With only the query change both scores increase by 1. When the key also changes, "
            "the first-order score shift is +1 − 0.6 = +0.4, but the omitted interaction is "
            "1 × (−0.6) = −0.6. The original score shift is −0.2. The change in softmax probability "
            "also reverses sign against the fixed distractor. Agreement in the first run only certified the approximation "
            "under the single-input perturbation."
        ),
        transfer="Keep q = 2 and choose a new key that leaves attention at its original probability. What would the first-order surrogate predict?",
        solution=(
            "Use k = 0.5 so qk returns to 1. The surrogate adds 1 − 0.5 = 0.5 to the original score "
            "and predicts more attention. The omitted interaction is −0.5, exactly canceling the estimated increase."
        ),
    ),
    "W25": Case(
        prompt=(
            "A model reads the first activation coordinate into a fact margin with weight 1. The current "
            "example has state (0.5, 0), while a clean donor has (1.5, 0). "
            "Compare a temporary patch from the donor to a weight edit matched for the same first-pass margin increase. "
            "Compute the shift on a synonym (0.25, 0.5), an unrelated fact (0.4, −0.8) and a control (0, 1). "
            "Which shifts survive after the temporary patch is removed?"
        ),
        baseline="Patch the target activation",
        intervention="Edit the first readout weight",
        measure=patch_or_edit_fact,
        explanation=(
            "The patch increases the margin by 1 logit once. Raising the weight from 1 to 3 matches "
            "that increase at x = 0.5. On later passes the edit still adds 1 on the target, 0.5 on "
            "the synonym, and 0.8 on the unrelated fact. The orthogonal fact stays fixed. "
            "A weight update acts wherever the changed coefficient is used, including unrelated facts that share the coordinate."
        ),
        transfer="An unrelated fact has x = −0.6 and original margin −0.6. What change does the same edit make, and does it flip the sign?",
        solution=(
            "The difference is two times x, or −1.2 logits. The new margin is −1.8, so the sign is preserved. "
            "Counting answer flips alone would miss this collateral margin change."
        ),
    ),
}
