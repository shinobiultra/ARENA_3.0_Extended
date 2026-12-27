"""Small decoding comparisons with explicit targets and accessible context."""

from math import tanh

import numpy as np
from numpy.typing import NDArray

from research_track.practice import Case


def decode(margins: NDArray[np.float64]) -> NDArray[np.str_]:
    """The phrase for each fox-minus-kite margin. A margin of exactly zero picks neither."""
    return np.select([margins > 0, margins < 0], ["red fox", "red kite"], default="tie")


def receiver_template(changed: bool) -> dict[str, float]:
    train_states = np.array([-2.0, -0.5, 0.5, 2.0])
    final_margins = 1.2 * train_states
    # Fit the toy translator only on separate final-output margins.
    design = np.column_stack((train_states, np.ones(len(train_states))))
    slope, intercept = np.linalg.lstsq(design, final_margins, rcond=None)[0]

    donors = np.array([1.0, -1.0])
    phrases = np.array(["red fox", "red kite"])
    template_prior = -1.25 if changed else 1.25
    receiver_margins = 0.75 * donors + template_prior

    def exact_phrase_accuracy(margins: NDArray[np.float64]) -> float:
        return float(100 * (decode(margins) == phrases).mean())

    return {
        "Raw lens exact phrase accuracy (%)": exact_phrase_accuracy(0.4 * donors),
        "Tuned lens exact phrase accuracy (%)": exact_phrase_accuracy(slope * donors + intercept),
        "Receiver exact phrase accuracy (%)": exact_phrase_accuracy(receiver_margins),
        "Receiver fox-donor margin (logits)": float(receiver_margins[0]),
        "Receiver kite-donor margin (logits)": float(receiver_margins[1]),
        "Receiver without donor margin (logits)": template_prior,
        "Receiver margins of exactly zero (ties)": float((decode(receiver_margins) == "tie").sum()),
    }


def two_token_jacobian(changed: bool) -> dict[str, float]:
    first = 2.0 if changed else 0.1
    second = 0.2

    def forward(h1: float, h2: float) -> NDArray[np.float64]:
        return np.array([2 * h1, 2 * h2 + 3 * tanh(h1)])

    analytic = np.array([[2.0, 0.0], [3 * (1 - tanh(first) ** 2), 2.0]])
    epsilon = 1e-5
    finite_difference = np.column_stack(
        (
            (forward(first + epsilon, second) - forward(first - epsilon, second)) / (2 * epsilon),
            (forward(first, second + epsilon) - forward(first, second - epsilon)) / (2 * epsilon),
        )
    )
    return {
        "Same-position mean derivative": float(analytic.trace() / 2),
        "First-to-second derivative": float(analytic[1, 0]),
        "Second-to-first derivative": float(analytic[0, 1]),
        "Reachable-position average derivative": float(analytic.sum() / 2),
        "Largest finite-difference discrepancy": float(
            np.max(np.abs(analytic - finite_difference))
        ),
    }


def lens_scoring(changed: bool) -> dict[str, float]:
    # The two columns are margins contributed by two group maps.
    train = np.array([(2.0, 0.0), (-2.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
    train_labels = np.array([1.0, -1.0, 1.0, -1.0])
    weights = np.linalg.lstsq(train, train_labels, rcond=None)[0]
    permuted_weights = np.linalg.lstsq(train, train_labels[[0, 1, 3, 2]], rcond=None)[0]

    truth = np.array([1.0, -1.0, 1.0, -1.0])
    policy = np.array([1.0, -1.0, -1.0, 1.0])
    layers = np.array(
        [
            np.column_stack((policy, 0.2 * truth)),
            np.column_stack((0.2 * policy, truth)),
        ]
    )
    all_scores = layers @ weights
    truth_hits = (all_scores > 0) == (truth > 0)
    layer = int(truth_hits.sum(axis=1).argmax()) if changed else 0
    scores = all_scores[layer]
    distractor = 1.0
    return {
        "Layer scored": float(layer + 1),
        "Truth with two candidates (%)": float(100 * truth_hits[layer].mean()),
        "Policy with two candidates (%)": float(100 * ((scores > 0) == (policy > 0)).mean()),
        "Truth with all three candidates (%)": float(100 * ((scores * truth) > distractor).mean()),
        "Truth with shuffled training labels (%)": float(
            100 * (((layers[layer] @ permuted_weights) > 0) == (truth > 0)).mean()
        ),
    }


def swap_oracle_donor(changed: bool) -> dict[str, float]:
    donor = (-1.0, 0.25) if changed else (1.0, 0.25)
    absent = (0.0, 0.25)

    def answer_margin(
        state: tuple[float, float], question: int, expected_site: bool = True
    ) -> float:
        prior = (0.3, -0.2)[question]
        return prior + 2 * state[question] * expected_site

    return {
        "Left question red margin (logits)": answer_margin(donor, 0),
        "Right question red margin (logits)": answer_margin(donor, 1),
        "Question-only left margin (logits)": answer_margin((0.0, 0.0), 0),
        "Absent left cue margin (logits)": answer_margin(absent, 0),
        "Wrong site left margin (logits)": answer_margin(donor, 0, expected_site=False),
    }


def selective_oracle(changed: bool) -> dict[str, float]:
    # Zero in truth marks a question with no answer. Any forced guess there is wrong.
    truth = np.array([1, -1, 0, 1, -1, 0, 1, -1])
    validation_text = np.array([0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25])
    validation_donor = np.array([0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20])
    text = np.array(
        [0.88, 0.82, 0.77, 0.71, -0.69, -0.61, 0.50, -0.40]
        if changed
        else [0.91, 0.84, 0.72, 0.68, -0.58, -0.32, 0.56, -0.10]
    )
    donor = np.array(
        [0.92, -0.83, 0.77, 0.55, -0.51, -0.22, 0.47, -0.39]
        if changed
        else [0.95, -0.85, 0.30, 0.67, -0.62, -0.28, 0.54, -0.48]
    )
    target_count = len(truth) // 2

    def summarize(
        scores: NDArray[np.float64], validation: NDArray[np.float64]
    ) -> tuple[float, float, float]:
        threshold = np.sort(validation)[-target_count]
        accepted = np.abs(scores) >= threshold
        top_indices = np.argsort(-np.abs(scores), kind="stable")[:target_count]
        errors = np.sign(scores) != truth
        return (
            float(100 * errors[top_indices].mean()),
            float(100 * accepted.mean()),
            float(100 * accepted[truth == 0].mean()),
        )

    text_risk, text_coverage, _ = summarize(text, validation_text)
    oracle_risk, oracle_coverage, oracle_false_answers = summarize(donor, validation_donor)
    return {
        "Text-only error at 50% coverage (%)": text_risk,
        "Donor reader error at 50% coverage (%)": oracle_risk,
        "Text-only coverage at validation threshold (%)": text_coverage,
        "Donor reader coverage at validation threshold (%)": oracle_coverage,
        "Unanswerable cases answered by donor reader at threshold (%)": oracle_false_answers,
    }


CASES = {
    "W26": Case(
        prompt=(
            'Two donor states, +1 and −1, encode the phrases “red fox” and “red kite”. '
            "A raw lens gives a fox-minus-kite margin of 0.4 times the state, and a tuned lens learns a "
            "translator from final output margins of 1.2 times the state. "
            "The receiver instead gives a margin of 0.75 times the donor plus the template's prior, "
            "which flips from +1.25 to −1.25 without touching either donor. "
            "Predict which phrase changes for each donor and whether the receiver's overall exact phrase score changes."
        ),
        baseline="Receiver template A",
        intervention="Receiver template B",
        measure=receiver_template,
        explanation=(
            "Both direct lenses keep both phrases correct. The receiver says red fox for both states "
            "under template A and red kite for both under B. It stays at 1/2 exact phrase accuracy, "
            "though the fox donor's margin moves from +2 to −0.5 and the kite donor's moves from +0.5 to −2. "
            "The same template flip also changes "
            "the output with no donor. Scoring only the first word gives full credit because both candidates start with red."
        ),
        transfer="How negative must the prior be to flip the receiver's phrase for the fox donor (+1)? Treat a zero margin as a tie.",
        solution=(
            "The margin is 0.75 plus the prior. It ties at −0.75 and switches to red kite below that. "
            "An unchanged donor can be overruled by the receiver text."
        ),
    ),
    "W27": Case(
        prompt=(
            "At two positions a toy model maps scalar states h1, h2 to outputs 2h1 and 2h2 + 3 tanh(h1). "
            "Draw the 2 × 2 derivative matrix with outputs as rows. "
            "Before comparing to finite differences, predict how raising h1 from 0.1 to 2 changes "
            "the same-position average and the sum over reachable positions divided by two. Keep h2 = 0.2."
        ),
        baseline="First state 0.1",
        intervention="First state 2",
        measure=two_token_jacobian,
        explanation=(
            "The diagonal stays 2, and the second input never affects the first output. The cross-position "
            "term 3(1 − tanh²(h1)) falls from about 2.970 to 0.212 as the first state saturates. "
            "Dividing its contribution by two gives reachable-position averages of about 3.485 and 2.106. "
            "Finite differences agree with the ordinary derivative. A single fixed map fitted in one regime "
            "would miss how local the cross-position sensitivity is."
        ),
        transfer="Replace tanh(h1) by h1 and add a third output 2h3 + 3h2. What is the reachable-position average for three inputs?",
        solution=(
            "There are three diagonal blocks of 2 and two cross-position blocks of 3, giving (6 + 6)/3 = 4. "
            "The two-position value in this linear model was 3.5. Divide by source positions, "
            "including the last source position, which has no later destination."
        ),
    ),
    "W28": Case(
        prompt=(
            "Fit two group-map weights to rows (2, 0), (−2, 0), (0, 1) and (0, −1) with labels +, −, +, −. "
            "On four evaluation items, truth and the model's policy agree twice and disagree twice. "
            "Layer 1's group scores are (policy, 0.2 × truth), and layer 2's are (0.2 × policy, truth). "
            "Score tokens using a signed margin s, with logits s for +, −s for − and 1 for an unrelated token. "
            "If you select the best layer on these same items, predict whether the reader improves at matching truth, policy or both."
        ),
        baseline="Layer fixed before scoring",
        intervention="Layer selected on these items",
        measure=lens_scoring,
        explanation=(
            "The fitted weights are 0.5 and 1. Layer 1 follows policy on all four and matches truth twice. "
            "Layer 2 matches truth four times in the two-token vocabulary, but it matches policy only twice. "
            "With the distractor included, layer 2 gets only the two agreement cases right at strength 1.1. "
            "Swapping the training labels of the second group drops its two-token truth score to zero. "
            "The reported gain used the same items for layer choice and measurement. Freeze the choice before a fresh evaluation."
        ),
        transfer="At fixed layer 2, drop the distractor's logit from 1 to 0.8. What changes in truth and policy agreement?",
        solution=(
            "Both correct-token magnitudes, 1.1 on agreement cases and 0.9 on conflicts, now beat 0.8. "
            "Full-vocabulary truth accuracy goes from 2/4 to 4/4. The restricted choice is unchanged, "
            "so its policy agreement stays 2/4. Token filtering and choosing the evaluation target are separate decisions."
        ),
    ),
    "W29": Case(
        prompt=(
            "A toy question-conditioned reader can inspect a left or right slot in a donor state. "
            "Positive numbers indicate red, negative indicate blue, and zero means the cue is absent. "
            "The left and right questions have fixed red-minus-blue priors of +0.3 and −0.2, and the reader adds twice "
            "the corresponding donor slot only at the expected injection site. "
            "Change the donor from (1, 0.25) to (−1, 0.25). Which answers and controls should move?"
        ),
        baseline="Donor A",
        intervention="Donor B",
        measure=swap_oracle_donor,
        explanation=(
            "The left margin switches from +2.3 to −1.7, while the right stays at +0.3. "
            "Question-only, the wrong injection site and an absent left cue each give +0.3 for the left question. "
            "A fluent red answer in these controls could be explained by the question prior alone. "
            "The matched flip here establishes that the expected injection site carries information the toy reader uses."
        ),
        transfer="Suppose a blue left cue has activation −0.1. What does the reader answer? Which extra comparison would show whether the cue affects the score even if the answer is wrong?",
        solution=(
            "The left margin is still positive, +0.3 + 2 × (−0.1) = +0.1, so it answers red. "
            "Swap in a weak red cue (+0.1) and compare margins on identical questions. "
            "The margin moves even though neither answer changes, and a matched no-cue control gives the intermediate +0.3."
        ),
    ),
    "W30": Case(
        prompt=(
            "Two toy readers give signed scores for A or B and abstain on low absolute scores. "
            "Set each threshold to answer half of eight validation questions, then freeze it. "
            "The donor reader's four most confident English answers are all correct, and its score "
            "for unanswerable question 3 rises from +0.30 to +0.77 in the translation simulation. "
            "Predict the change in error rate at 50% coverage if this question displaces one of the four correct answers."
        ),
        baseline="Simulated English scores",
        intervention="Simulated scores after translation",
        measure=selective_oracle,
        explanation=(
            "At four attempted questions the text-only reader makes two errors in each language. "
            "The donor reader goes from zero errors to one by confidently guessing on question 3. "
            "At the frozen thresholds of 0.65 and 0.60, translated coverage becomes 5/8 for text "
            "and 3/8 for the donor reader. That donor reader also answers one of two unanswerable items. "
            "Score both operating conditions because a fixed budget and a fixed threshold answer different questions."
        ),
        transfer="In the translated set, reduce the donor reader's question-3 confidence from 0.77 to 0.58. What changes at the fixed 0.60 threshold and at its four-question budget?",
        solution=(
            "The frozen threshold now abstains on question 3, so coverage falls from 3/8 to 2/8 and "
            "both unanswerable questions are declined. But 0.58 still outranks the next confidence, 0.55. "
            "If four answers are required, question 3 still enters the top four and the error rate remains 1/4."
        ),
    ),
}
