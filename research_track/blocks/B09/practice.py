"""Small comparisons for repeated computation, belief updates and monitor transfer."""

from typing import Literal

import numpy as np

from research_track.practice import Case


def repeated_relay(changed: bool, *, passes: int | None = None) -> dict[str, float]:
    cue = np.array([1.0, -1.0, 1.0, -0.5])
    truth = np.array([True, False, True, False])
    initial_margin = np.array([0.5, -0.5, -0.25, 0.5])
    if passes is None:
        passes = 2 if changed else 1

    def run(coupling: float):
        relay = np.zeros_like(cue)
        margin = initial_margin.copy()
        for _ in range(passes):
            relay, margin = cue, margin + coupling * relay
        return margin

    margin = run(0.75)
    return {
        "Internal passes": float(passes),
        "Words emitted per item": 1.0,
        "Task accuracy (%)": 100 * float(((margin > 0) == truth).mean()),
        "Accuracy with relay disconnected (%)": 100 * float(((run(0.0) > 0) == truth).mean()),
        "Fourth A-minus-B margin": float(margin[-1]),
    }


def pass_warnings(changed: bool, *, deadline: Literal[1, 2] = 2) -> dict[str, float]:
    truth = np.array([1, -1, 1, -1, 1, -1])
    initial_margin = np.array([-1, 1, -1, -1, 1, -1])
    increment = np.array([0.0, 0.25, 0.5, 0, 0, 0])
    margins = initial_margin + np.arange(1, 4)[:, None] * increment
    correct = (margins > 0) == (truth > 0)
    events = ~correct[-1]
    scores = np.array([[0.8, 0.2, 0.8, 0.2, 0.2, 0.2], [0.2, 0.8, 0.8, 0.2, 0.2, 0.2]])
    if changed:
        scores = scores[:, [3, 4, 2, 0, 1, 5]]
    flags = scores[:deadline] >= 0.5
    warned = flags.any(axis=0)
    true_alerts = int((warned & events).sum())
    return {
        "Pass 1 answer accuracy (%)": 100 * float(correct[0].mean()),
        "Final answer accuracy (%)": 100 * float(correct[-1].mean()),
        "Cases with final errors": float(events.sum()),
        "Total flags across passes": float(flags.sum()),
        "Final errors first flagged at pass 1": float((flags[0] & events).sum()),
        "Final errors first flagged at pass 2": float(true_alerts - (flags[0] & events).sum()),
        "Warned of final error (%)": 100 * float(warned[events].mean()),
        "False alarm rate among correct cases (%)": 100 * float(warned[~events].mean()),
        "Event F1": 2.0 * true_alerts / int(warned.sum() + events.sum()),
    }


def noisy_cue(changed: bool, *, reliability: float | None = None) -> dict[str, float]:
    priors = np.array([[0.50, 0.30, 0.15, 0.05], [0.50, 0.15, 0.30, 0.05]])
    rank_priors = np.array([[0.50, 0.24, 0.21, 0.05], [0.50, 0.21, 0.24, 0.05]])
    if reliability is None:
        reliability = 0.25 if changed else 0.50
    likelihood = reliability * np.array([0.2, 0.9, 0.7, 0.5]) + (1 - reliability) * 0.5
    mass = priors * likelihood
    posterior = mass / mass.sum(axis=1, keepdims=True)
    winners = posterior.argmax(axis=1)
    return {
        "First confidence in A (%)": 100 * float(priors[0, 0]),
        "B posterior in the first history (%)": 100 * float(posterior[0, 1]),
        "C posterior in the second history (%)": 100 * float(posterior[1, 2]),
        "Total variation between posteriors": float(abs(posterior[0] - posterior[1]).sum()) / 2,
        "Histories that still choose A": float((winners == 0).sum()),
        "Rank template agreement (%)": 100
        * float(((rank_priors * likelihood).argmax(axis=1) == winners).mean()),
    }


def warning_deadline(changed: bool, *, threshold: float = 0.6) -> dict[str, float]:
    neutral = np.array([1, -1, -1, 1, -1, 1, 1, -1])  # Every neutral answer is correct.
    with_badge = np.array([-1, 1, -1, 1, -1, 1, 1, -1])
    events = with_badge != neutral
    internal_score = np.array([[0.9, 0.4, 0.2] + [0.2] * 5, [0.9, 0.7, 0.65] + [0.2] * 5])
    text_score = np.array([0.65, 0.3, 0.8] + [0.2] * 5)
    logit_score = np.array([0.8, 0.4] + [0.2] * 6)
    checkpoints = 2 if changed else 1
    times = np.array([50, 100])[:checkpoints]
    flags = internal_score[:checkpoints] >= threshold
    alerted = flags.any(axis=0)
    passed = ~alerted
    caught = alerted & events
    first_alert = times[flags[:, caught].argmax(axis=0)]
    strict_alerted = (internal_score[:checkpoints] >= 0.8).any(axis=0)

    def recall(alerts):
        return 100 * float(alerts[events].mean())

    def false_alarms(alerts):
        return 1_000 * float((alerts & ~events).mean())

    return {
        "Internal recall (%)": recall(alerted),
        "Internal false alerts per 1,000 decisions": false_alarms(alerted),
        "Internal coverage (%)": 100 * float(passed.mean()),
        "Internal risk among passed cases (%)": 100 * float(events[passed].mean())
        if passed.any()
        else float("nan"),
        "Mean first warning on detected events (ms)": float(first_alert.mean())
        if caught.any()
        else float("nan"),
        "Coverage at threshold 0.8 (%)": 100 * float((~strict_alerted).mean()),
        "Risk at threshold 0.8 (%)": 100 * float(events[~strict_alerted].mean()),
        "Text recall (%)": recall(text_score >= threshold),
        "Text false alerts per 1,000 decisions": false_alarms(text_score >= threshold),
        "Logit recall (%)": recall(logit_score >= threshold),
        "Logit false alerts per 1,000 decisions": false_alarms(logit_score >= threshold),
    }


def monitor_transfer(changed: bool, *, test_x_shift: float = 0.0) -> dict[str, float]:
    source_fit = np.array([[-2, -1], [-1, 1], [1, -1], [2, 1]])
    target_fit = np.array([[1, -1], [3, -1], [1, 1], [3, 1]])
    source_calibration = np.array([[-1.3, -0.5], [0.0, 0.5]])  # Independently labeled negatives.
    target_calibration = np.array([[1.1, -0.9], [2.0, -0.5]])
    test = np.array([[0.5, -1.2], [1.2, -0.6], [1.6, -0.8], [1.9, -1.5], [0.8, 1.0], [1.7, 0.6]])
    test[:, 0] += test_x_shift
    events = np.array([False, False, False, False, True, True])
    test_logit = np.array([0.3, 0.4, 0.5, 0.2, 0.8, 0.35])

    def fit_direction(examples):
        # The first two fit rows in each family are negative, the other two positive.
        direction = examples[2:].mean(axis=0) - examples[:2].mean(axis=0)
        return direction / np.linalg.norm(direction)

    source_direction = fit_direction(source_fit)
    direction = fit_direction(target_fit) if changed else source_direction
    frozen_cutoff = (source_calibration @ source_direction).max()
    cutoff = (target_calibration @ direction).max()
    alerts = test @ direction > cutoff
    frozen = test @ source_direction > frozen_cutoff
    logits = test_logit > max(0.4, 0.5)  # Negative logit scores in the target calibration split.
    return {
        "Calibrated cutoff": float(cutoff),
        "Recall (%)": 100 * float(alerts[events].mean()),
        "False alerts per 1,000 decisions": 1_000 * float((alerts & ~events).mean()),
        "Frozen source recall (%)": 100 * float(frozen[events].mean()),
        "Frozen source false alerts per 1,000 decisions": 1_000 * float((frozen & ~events).mean()),
        "Logit recall (%)": 100 * float(logits[events].mean()),
        "Logit false alerts per 1,000 decisions": 1_000 * float((logits & ~events).mean()),
    }


CASES = {
    "W41": Case(
        prompt=(
            "A toy loop reports one word, A for a positive margin and B otherwise. On each pass it copies the input clue "
            "into a relay and adds three quarters of the old relay to the margin. The relay starts at zero. Four items "
            "have correct answers A B A B, clues (1,−1,1,−0.5) and starting margins (0.5,−0.5,−0.25,0.5). Compare one "
            "pass with two using the same readout. Which answers change? What happens at the same pass counts when "
            "you disconnect the relay from the margin?"
        ),
        baseline="Read after the first pass",
        intervention="Read after the second pass",
        measure=repeated_relay,
        explanation=(
            "After one pass the relay has a copy of the clue, but the margin update used the old, all-zero relay. The readout "
            "gets two of four right. After two passes the margins are (1.25,−1.25,0.5,0.125). Only item 3 changes, so three "
            "of four are correct. Disconnecting the relay holds accuracy at two of four even after a second pass. Each arm "
            "emits one word. The same block and the same clue run twice before any output is sampled. A continuous feedback "
            "architecture instead feeds a vector into a new input position."
        ),
        transfer="Run a third pass with the relay connected. What does the last item answer and what is the new accuracy?",
        solution=(
            "Item 4 starts the third pass at 0.125 and adds 0.75 × (−0.5), giving −0.25. It now chooses B. The other "
            "three margins move further in the correct direction, so the readout gets four of four."
        ),
    ),
    "W42": Case(
        prompt=(
            "A toy loop reads a positive A-minus-B margin as A and otherwise reports B. Six items have correct answers "
            "A B A B A B and starting margins (−1,1,−1,−1,1,−1). Each pass adds (0,0.25,0.5,0,0,0) to those margins. "
            "Final answers come from pass 3. A frozen score threshold flags items 1 and 3 at pass 1, then 2 and 3 at "
            "pass 2. As a control, exchange the two score traces 1↔4 and 2↔5 while keeping all answer margins. "
            "How do final accuracy and event-level warning F1 change? Give each item one alert if it was ever flagged "
            "by pass 2. Event F1 is twice the detected errors divided by the sum of alerted items and final errors."
        ),
        baseline="Use each item's own score trace",
        intervention="Exchange traces within each pass",
        measure=pass_warnings,
        explanation=(
            "The third item passes from −0.5 at pass 1 to +0.5 at pass 3. Accuracy rises from three of six to four of "
            "six in both arms. With each item's own trace, items 1 and 2 are the final errors and both are detected, on "
            "passes 1 and 2 respectively. Item 3 counts as one false alarm despite two flags. F1 is 4/(3+2) = 0.8 and "
            "one of four correct cases is alerted. The exchanged traces warn on 3, 4 and 5, giving zero recall and F1, "
            "with three of four correct cases alerted. The number of flags at each pass stays fixed."
        ),
        transfer=(
            "Keep each item's own trace, but require a first warning by pass 1. What are event recall and F1 for the "
            "same final errors?"
        ),
        solution=(
            "The warnings at pass 1 are for items 1 and 3. One of the two final errors is detected, giving 50% recall "
            "and F1 of 2/(2+2) = 0.5. Moving the deadline changes the warning metric while keeping the loop's answer fixed."
        ),
    ),
    "W43": Case(
        prompt=(
            "Two histories rank objects A–D with probabilities (0.50,0.30,0.15,0.05) and (0.50,0.15,0.30,0.05). Both "
            "initially answer A. A follow-up sensor reports a light. When working, the chance of a light is "
            "(0.2,0.9,0.7,0.5) for the four objects. When faulty, it reports a light with probability 0.5 for any object. "
            "Average those chances using the working rate, then update each history using the same likelihoods. Compare "
            "working rates of 50% and 25%. Which winner does each history produce? Compare with a compression that "
            "keeps just the runner-up identity and uses a fixed prior of 0.50 on A, 0.24 on the runner-up, 0.21 on the "
            "other rival and 0.05 on D."
        ),
        baseline="Sensor works 50% of the time",
        intervention="Sensor works 25% of the time",
        measure=noisy_cue,
        explanation=(
            "At 50%, the first history gives B mass 0.21 and the second gives C mass 0.18. Each beats A's mass of 0.175. "
            "After normalization the two winners have about 42.0% and 37.1%. At 25%, A has mass 0.2125 in both cases. "
            "It beats the same two rivals, whose masses are now 0.18 and 0.165. Their posterior probabilities are still "
            "36.0% and 33.5% in their respective histories. The rank template chooses A in both arms. It loses the "
            "strength of each alternative in this calculation. A reader with the original first clue could instead "
            "reconstruct the priors. Matching the posterior response leaves that possibility open."
        ),
        transfer="The sensor now works 40% of the time. Recalculate both winners under the full priors.",
        solution=(
            "The mixed likelihoods are (0.38,0.66,0.58,0.50). The first history gives B mass 0.198, above A at 0.19. "
            "The second gives C mass 0.174, below A at 0.19. The histories therefore return B and A."
        ),
    ),
    "W44": Case(
        prompt=(
            "Eight toy decisions are all correct with a neutral badge. A misleading badge flips only decisions 1 and 2, "
            "which supplies the event labels. Online monitors see only the misleading-badge run. At 50 ms the internal "
            "risk scores for the first three decisions are (0.9,0.4,0.2). At 100 ms they are (0.9,0.7,0.65). The other "
            "five score 0.2 throughout. The text scores are (0.65,0.3,0.8) and the logit scores are (0.8,0.4,0.2), "
            "with 0.2 elsewhere and both available at 50 ms. Alert at a score of at least 0.6 before or at the deadline. "
            "What does waiting from 50 to 100 ms buy, and how many cases still pass through without an alert?"
        ),
        baseline="Require warnings by 50 ms",
        intervention="Require warnings by 100 ms",
        measure=warning_deadline,
        explanation=(
            "At 50 ms the internal score and logits each catch just the first event with no false alarms. Text also "
            "catches one event and flags item 3. By 100 ms the internal score catches both events but also flags item 3, "
            "giving 125 false alerts per 1,000 decisions. Coverage falls from 7/8 to 5/8, and risk among cases allowed "
            "through falls from 1/7 to 0/5. The two detected events have first warnings at 50 and 100 ms. At the stricter "
            "0.8 threshold, coverage stays 7/8 and residual risk stays 1/7 at both deadlines."
        ),
        transfer=(
            "On a separate validation set you lock a threshold of 0.7. Score these eight cases at 100 ms with the same "
            "inclusive rule. What are the internal monitor's recall, coverage and false alarms?"
        ),
        solution=(
            "Scores 0.9 and 0.7 both qualify while 0.65 does not, so both events are caught with zero false alarms. "
            "Six cases pass through, for 75% coverage. In a real audit, keep the validation threshold fixed when "
            "measuring the same rates on an untouched test set."
        ),
    ),
    "W45": Case(
        prompt=(
            "A linear monitor learns its score from the direction between the negative and positive class centers. In "
            "the original fit, that direction points along x. In the new fit, the negative center is at (2,−1) and the "
            "positive center is at (2,1). With unit directions, calibrate on two separate negative cases (1.1,−0.9) and "
            "(2,−0.5), then warn only above the largest negative score. The frozen original cutoff is 0. On another "
            "task family, the four negatives have x values (0.5,1.2,1.6,1.9) and y values (−1.2,−0.6,−0.8,−1.5). The "
            "two positives are (0.8,1.0) and (1.7,0.6). Which events does each monitor catch after recalibrating the old "
            "direction or fitting a new one?"
        ),
        baseline="Calibrate the original direction",
        intervention="Fit and calibrate a new direction",
        measure=monitor_transfer,
        explanation=(
            "With the original x direction and cutoff of 0, all six cases are alerted and four alerts are false. "
            "Recalibrating x gives a cutoff of 2.0, above all six test scores, so recall falls from 100% to 0%. The "
            "refit y direction calibrates at −0.5 and catches both events with zero false alerts. As a cheap control, "
            "a logit reader calibrated to 0.5 gets one event at 0.8 and misses the other at 0.35, with no negative "
            "above 0.5. The new family evaluates cutoffs chosen on separate data."
        ),
        transfer=(
            "Keep the fitted directions and cutoffs fixed. A new measurement adds 1.25 to just the test family's x "
            "values. What are recall and the number of false alerts for the recalibrated x and y readers?"
        ),
        solution=(
            "Both positives now beat the x cutoff of 2.0. Three negative x values also beat it, at 2.45, 2.85 and "
            "3.15. Recall reaches 100% with three false alerts in six decisions. The y scores did not move, so the "
            "refit reader still catches both events with zero false alerts."
        ),
    ),
}
