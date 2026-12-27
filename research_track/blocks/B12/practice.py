"""Small experiments on failure revision, external validity, and defending a claim."""

from collections.abc import Sequence

import numpy as np

from research_track.practice import Case


def hard_negative_review(
    changed: bool, added: Sequence[tuple[float, bool]] = ()
) -> dict[str, float]:
    # Each image has a score, and either shows a cup in the foreground or doesn't.
    images = [(3, True), (2, True), (1, False), (0, False)]
    if changed:
        images += [(5, False), (4, False)]
    images += added
    scores = np.array([score for score, _ in images], dtype=float)
    foreground_cup = np.array([cup for _, cup in images])
    top_two = np.argsort(scores)[-2:]
    detected = scores >= 1.5
    return {
        "Top two true positives (count)": float(foreground_cup[top_two].sum()),
        "Precision at frozen threshold (%)": float(100 * foreground_cup[detected].mean()),
        "Recall at frozen threshold (%)": float(100 * detected[foreground_cup].mean()),
        "Negative cases tested (count)": float((~foreground_cup).sum()),
    }


def alerts_with_deadline(changed: bool, sooner: float = 0) -> dict[str, float]:
    event_scores = np.array([0.9] * 6 + [0.5] * 3 + [0.2])
    event_times = np.array([5] * 4 + [10, 12] + [5] * 4) - sooner
    ordinary_scores = np.array([0.9] * 3 + [0.5] * 12 + [0.2] * 75)
    threshold = 0.7 if changed else 0.4
    event_alerts = event_scores >= threshold
    false_alerts = int((ordinary_scores >= threshold).sum())
    return {
        "Event alerts by the deadline (out of 10)": float(
            (event_alerts & (event_times <= 10)).sum()
        ),
        "Event alerts after deadline (count)": float((event_alerts & (event_times > 10)).sum()),
        "False alerts (out of 90 ordinary cases)": float(false_alerts),
        "Review time spent on false alerts (minutes)": float(2 * false_alerts),
    }


def score_at_fixed_threshold(changed: bool, threshold: float = 0.5) -> dict[str, float]:
    contributions = np.array(
        [
            [0.9, 0, 0],
            [0.8, 0.1, 0],
            [0.15, 0.22, 0.21],
            [0.3, 0.1, -0.05],
            [0.6, -0.2, -0.1],
            [0.2, 0, 0],
        ]
    )
    visible = contributions if changed else contributions[:, :1]
    alerts = visible.sum(axis=1) >= threshold
    positive, rare_positive, negative = alerts[:2], alerts[2], alerts[3:]
    return {
        "Ordinary positive cases alerted (out of 2)": float(positive.sum()),
        "Rare positive cases alerted (out of 1)": float(rare_positive),
        "False alerts (out of 3 negative cases)": float(negative.sum()),
        "Channel readings (count)": float(visible.size),
    }


def translate_patch_neighbors(
    changed: bool, cup_share: float = 0.10, false_positive_rate: float | None = None
) -> dict[str, float]:
    english = np.array(["cup", "clock", "room", "boat"])
    spanish = np.array(["taza", "reloj", "habitación", "barco"])
    patch_target = np.tile([0, 1, 0, 1], 2)
    retrieved_concept = np.array([0, 1, 0, 1, 0, 1, 3, 0])
    in_the_scene = [0, 1, 2]  # both scenes show cups and clocks in a room, and no boat
    words = (spanish if changed else english)[retrieved_concept]

    vocabulary = {
        word: label
        for label, synonyms in enumerate(zip(english, spanish, strict=True))
        for word in synonyms
    }
    decoded = np.array([vocabulary[word] for word in words])
    predicted_cup = decoded == 0
    is_cup = patch_target == 0
    sensitivity = predicted_cup[is_cup].mean()
    if false_positive_rate is None:
        false_positive_rate = predicted_cup[~is_cup].mean()
    true_alerts = sensitivity * cup_share
    false_alerts = false_positive_rate * (1 - cup_share)
    return {
        "English exact-word local hits (out of 8)": float((words == english[patch_target]).sum()),
        "Bilingual local hits (out of 8)": float((decoded == patch_target).sum()),
        "Bilingual scene-relevant hits (out of 8)": float(np.isin(decoded, in_the_scene).sum()),
        "Cup precision in balanced scenes (%)": float(100 * is_cup[predicted_cup].mean()),
        f"Expected cup precision at {100 * cup_share:g}% prevalence (%)": float(
            100 * true_alerts / (true_alerts + false_alerts)
        ),
    }


def defend_local_explanation(
    changed: bool, weights: Sequence[float] = (1, 2)
) -> dict[str, float]:
    object_identity = np.array([-1, 1, -1, 1])
    background = -object_identity if changed else object_identity
    state = np.stack((object_identity, background), axis=1)
    margins = state @ weights
    flip_object = (state * [-1, 1]) @ weights
    flip_background = (state * [1, -1]) @ weights
    return {
        "Object decision accuracy (%)": float(100 * (np.sign(margins) == object_identity).mean()),
        "Local reader accuracy (%)": float(100 * (state[:, 0] == object_identity).mean()),
        "Mean absolute change under object swap (logits)": float(
            np.abs(flip_object - margins).mean()
        ),
        "Mean absolute change under background swap (logits)": float(
            np.abs(flip_background - margins).mean()
        ),
    }


CASES = {
    "W56": Case(
        prompt=(
            "You wrote that the two highest scores from a candidate cup feature pick out a foreground cup. "
            "In the first set, scores 3 and 2 have cups in the foreground and scores 1 and 0 have none. "
            "A rival explanation is that the score responds to a cup anywhere. Add two images with cups "
            "only in the background, scoring 5 and 4. How do the top two and the precision at your frozen "
            "threshold of 1.5 change?"
        ),
        baseline="Four original examples",
        intervention="Two background-only examples added",
        measure=hard_negative_review,
        explanation=(
            "Both new high scores belong to negatives for the foreground task. The top two go from "
            "two correct to zero, and precision at the original threshold falls from 2/2 to 2/4. Both "
            "foreground cups still clear the threshold. Withdraw the claim about localization. The "
            "examples are consistent with detection anywhere in the frame. An occlusion confined to "
            "the background cup would help distinguish that from a background texture correlation."
        ),
        transfer=(
            "Keep the new six examples and add a foreground cup scoring 1.25. What are precision and "
            "recall at 1.5, and which claim now needs revision?"
        ),
        solution=(
            "The same four images are called positive, so precision stays 2/4. Only two of three "
            "foreground cups are found, so recall drops to 2/3. Even foreground cups can miss the frozen threshold."
        ),
    ),
    "W57": Case(
        prompt=(
            "An image-labeling demo can occasionally attach the wrong label to a stored image. A human "
            "can intercept it if alerted within 10 seconds, and a false alert costs that person two "
            "minutes. Of ten would-be errors, six score 0.9 (four of these alerts come after 5 seconds, one "
            "after 10 and one after 12), three score 0.5 (all after 5 seconds) and one scores 0.2. Of 90 "
            "ordinary cases, 3 score 0.9, 12 score 0.5 and 75 score 0.2. Compare thresholds 0.4 and 0.7 and predict which fits a ten-minute false-alert "
            "budget, and by how many timely detections it differs."
        ),
        baseline="Alert threshold 0.4",
        intervention="Alert threshold 0.7",
        measure=alerts_with_deadline,
        explanation=(
            "At threshold 0.4, five high-score and three mid-score event alerts arrive in time. At 0.7 "
            "only the five high-score ones count. Both thresholds send one late alarm. False alerts "
            "fall from 15 to 3, costing 30 versus 6 minutes, so only 0.7 meets the budget. A timely alert "
            "is an opportunity to intercept the error. To claim it prevented an error, you would have "
            "to measure whether reviewers caught it and could act in time."
        ),
        transfer=(
            "At threshold 0.7, the detector emits every score four seconds sooner with scores and review "
            "costs fixed. Which of the reported counts change?"
        ),
        solution=(
            "The late high-score alarm moves from 12 seconds to 8. Timely detections rise from five "
            "to six and late event alerts drop from one to zero. False alerts and the six-minute "
            "review cost stay fixed. Only timing changed."
        ),
    ),
    "W58": Case(
        prompt=(
            "A monitor adds up channel readings and alerts at a frozen threshold of 0.5. At first it can "
            "read only the first channel. Two ordinary positives start at 0.9 and 0.8, a rare positive "
            "starts at 0.15, and three negatives start at 0.30, 0.60 and 0.20. With a larger budget, the two "
            "extra channels together add 0 and 0.1 to the ordinary positives, 0.43 to the rare positive, "
            "and 0.05, −0.30 and 0 to the negatives. How do errors and channel-reading cost change on "
            "these same six examples?"
        ),
        baseline="Read one channel",
        intervention="Read three channels",
        measure=score_at_fixed_threshold,
        explanation=(
            "The ordinary positives already clear 0.5. The rare positive rises from 0.15 to 0.58. "
            "The false alarm at 0.60 drops to 0.30. The cost in read coordinates rises from 6 to 18. "
            "Use the same threshold when attributing these changes to added channels, and measure "
            "time and memory on real hardware before treating that count as an operational cost."
        ),
        transfer=(
            "With only one channel, lower the threshold from 0.5 to 0.25. Is this a cheap way to "
            "recover the rare positive in these examples? How many false alerts does it give?"
        ),
        solution=(
            "The rare positive is still below the threshold at 0.15. Both 0.30 and 0.60 now trigger "
            "false alerts, compared with one at the original cutoff. If you choose a new cutoff, "
            "use separate tuning examples before comparing it on these held-out cases."
        ),
    ),
    "W59": Case(
        prompt=(
            "For two four-patch scenes with cup, clock, cup, clock in the foreground, a fixed reader emits "
            "cup, clock, cup, clock in the first scene and cup, clock, boat, cup in the second. Both wider "
            "scenes show cups and clocks in a room, and no boat. Replace just the displayed words with "
            "their Spanish equivalents and compare English exact matching, bilingual local scoring and "
            "bilingual scene-level scoring. Which measures move with this language change, and what "
            "happens to cup precision at 10% cups if sensitivity and false positive rate stay fixed?"
        ),
        baseline="English output labels",
        intervention="Spanish output labels",
        measure=translate_patch_neighbors,
        explanation=(
            "Only the English exact match changes, going from 6/8 to 0/8. A bilingual judge still gives "
            "6/8 for matching the local object and 7/8 for relevance to the whole scene. The wider rubric "
            "catches the boat, but it forgives the reader for naming a cup where there's a clock, since the "
            "scene has cups elsewhere. Switching rubrics changes the task. Calling a patch a cup "
            "gives 3/4 sensitivity and 1/4 false positive rate on this toy set. At 10% cups and fixed rates, "
            "precision becomes 0.075/(0.075 + 0.225) = 25%, down from 75%. Translating the final labels "
            "alone only tests the scoring rule. A multilingual model comparison also needs paired "
            "prompts, fluent review, and checks for how the model tokenizes each answer."
        ),
        transfer=(
            "Evaluate the same reader at 25% cup prevalence. Suppose sensitivity stays 75% but the false "
            "positive rate rises to 40% on the new scenes. What precision do you expect, and could you "
            "explain the change entirely by prevalence?"
        ),
        solution=(
            "True alerts are 0.25 × 0.75 = 0.1875 of the total and false alerts are 0.75 × 0.40 = 0.30. "
            "Precision is about 38.5%. With the original false positive rate, it would be 50%, so a change "
            "in prevalence alone cannot explain the new result."
        ),
    ),
    "W60": Case(
        prompt=(
            "Your figure shows a toy reader perfectly decoding cup versus clock from a local coordinate "
            "that takes values ±1. The model's decision margin is local coordinate + twice the background "
            "coordinate, and the two signs agree on every example in the figure. Sketch both paths to "
            "the decision and predict what happens to the reader and the model when you swap just the "
            "background signs. Which equally sized coordinate swap moves the margin more?"
        ),
        baseline="Object and background signs agree",
        intervention="Background signs swapped",
        measure=defend_local_explanation,
        explanation=(
            "The local reader stays at 100%. The decision margin changes from three times the local sign "
            "to minus the local sign, so model accuracy collapses to zero. The two swaps both change "
            "one coordinate by magnitude 2. They move the margin by 2 and 4 logits, respectively. The "
            "local state carried object identity, and before the swap, either coordinate could explain the "
            "model's perfect accuracy. Include the failed "
            "examples and signed margins in your figure archive. A new counterbalanced background family "
            "would test how far the narrower claim transfers."
        ),
        transfer=(
            "Repeat the swapped-background test with weights 2 on the local coordinate and 1 on "
            "background. Does the model maintain accuracy? What can you conclude about background influence?"
        ),
        solution=(
            "The new margin is 2s − s = s for local sign s, so accuracy stays at 100%. A background "
            "swap still moves the score by 2 logits. The prediction is robust on these matched examples, "
            "but the margin shows measurable background influence."
        ),
    ),
}
