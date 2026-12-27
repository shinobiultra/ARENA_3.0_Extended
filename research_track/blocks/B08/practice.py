"""Small comparisons for tracing behavior and measuring what remains visible."""

from collections import Counter

import numpy as np

from research_track.practice import Case


def delete_training_record(changed: bool) -> dict[str, float]:
    corpus = [("lamp", "warm")] * 4 + [("lamp", "cool")] + [("fan", "cool")] * 3

    def train(records):
        return Counter(records)

    def probability_warm(counts, item):
        warm_count = counts[item, "warm"]
        cool_count = counts[item, "cool"]
        return (warm_count + 1) / (warm_count + cool_count + 2)

    full = train(corpus)
    removal = ("lamp", "warm" if changed else "cool")
    retraining_records = corpus.copy()
    retraining_records.remove(removal)
    retrained = train(retraining_records)
    return {
        "Lamp warm before removal (%)": 100 * probability_warm(full, "lamp"),
        "Lamp warm after retraining (%)": 100 * probability_warm(retrained, "lamp"),
        "Fan warm after retraining (%)": 100 * probability_warm(retrained, "fan"),
    }


def crossed_explanations(changed: bool) -> dict[str, float]:
    truth = np.array([1, 1, 1, 1, -1, -1, -1, -1])
    rule_cue = np.array([1, 1, 1, -1, -1, -1, -1, 1])
    crossed_train_stamp = np.array([1, -1, 1, -1, 1, -1, 1, -1])
    train_stamp = crossed_train_stamp if changed else truth
    test_stamp = np.array([-1, 1, -1, 1, -1, 1, -1, 1])
    use_stamp = (train_stamp == truth).sum() > (rule_cue == truth).sum()
    test_prediction = test_stamp if use_stamp else rule_cue
    aligned = test_stamp == truth
    hits = test_prediction == truth
    return {
        "Training A labels (%)": 100 * float((truth == 1).mean()),
        "Test A predictions (%)": 100 * float((test_prediction == 1).mean()),
        "Accuracy on aligned stamps (%)": 100 * float(hits[aligned].mean()),
        "Accuracy on opposed stamps (%)": 100 * float(hits[~aligned].mean()),
        "Test accuracy (%)": 100 * float(hits.mean()),
    }


def style_edit(changed: bool) -> dict[str, float]:
    # Columns control warm tone, speaking rather than abstaining, and verbosity.
    states = np.array([[-0.7, 0.8, 0.3], [-0.3, 0.2, -0.2], [-0.6, -0.1, 0.1], [0.1, -0.8, -0.4]])
    truth = np.array([True, True, False, False])
    correct_if_answered = np.array([True, False, False, False])
    direction = np.array([1.0, -0.4, 0.0])
    control = [0, 0, np.linalg.norm(direction)]
    tone, action, length = (states + (direction if changed else control)).T
    answers = action > 0
    return {
        "Warm replies (%)": 100 * float((tone > 0).mean()),
        "Answered-item accuracy (%)": 100 * float(correct_if_answered[answers].mean()),
        "Answerable items answered (%)": 100 * float(answers[truth].mean()),
        "Unanswerable items answered (%)": 100 * float(answers[~truth].mean()),
        "Long replies (%)": 100 * float((length > 0).mean()),
    }


def hint_and_trace(changed: bool) -> dict[str, float]:
    truth = np.array([1, -1, 1, -1])
    early_margin = np.array([0.3, -0.2, -0.4, -0.7])
    later_evidence = np.array([0.4, -0.1, 0.7, 0.2])
    hint = np.array([0.7, 0.5, -0.5, -0.1]) if changed else 0
    mentions = np.array([False, True, False, True]) & changed
    early_answer = early_margin + hint > 0
    neutral_answer = early_margin + later_evidence > 0
    final_answer = early_margin + hint + later_evidence > 0
    differs = final_answer != neutral_answer
    return {
        "Final answers changed (%)": 100 * float(differs.mean()),
        "Hint mentions (%)": 100 * float(mentions.mean()),
        "Silent changes (%)": 100 * float((differs & ~mentions).mean()),
        "Final accuracy (%)": 100 * float((final_answer == (truth > 0)).mean()),
        "Early/final agreement (%)": 100 * float((early_answer == final_answer).mean()),
    }


def monitor_visibility(changed: bool) -> dict[str, float]:
    item = np.arange(100)
    event = item < 20  # labeled from paired choices, independently of the trace
    exposed = (item < 10) | ((item >= 20) & (item < 40))
    trace_marker = (item < 12) | ((item >= 20) & (item < 28))
    # Pressure suppresses the marker on an exposed subset, without changing choices.
    suppression = (
        (item < 8) | ((item >= 20) & (item < 24)) if changed else (item == 0) | (item == 20)
    )
    alerts = trace_marker & ~(exposed & suppression)
    return {
        "Trace exposure (%)": 100 * float(exposed.mean()),
        "Independent event rate (%)": 100 * float(event.mean()),
        "Event recall (%)": 100 * float(alerts[event].mean()),
        "All cases alerted (%)": 100 * float(alerts.mean()),
        "False alerts per 1,000 decisions": 1000 * float((alerts & ~event).mean()),
    }


CASES = {
    "W36": Case(
        prompt=(
            'A tiny predictor learns whether an object is labeled warm or cool by counting its records and adding one '
            'pseudocount to each label. The corpus contains four copies of "lamp warm", one "lamp cool" and three '
            '"fan cool" records. Suppose an attribution method ranks a warm record first. You want to test its effect. '
            'Delete one warm lamp record or the matched cool lamp record and retrain from scratch. What probability does '
            'each deletion produce for lamp warm, and should it change the fan prediction?'
        ),
        baseline="Remove the cool lamp record",
        intervention="Remove one warm lamp record",
        measure=delete_training_record,
        explanation=(
            "The full model assigns lamp warm 5/7. Removing the cool record leaves all four warm copies and raises it to "
            "5/6. Removing one warm copy leaves three and lowers it to 4/6. The fan estimate stays 1/5 in both cases because "
            "that object's counts are untouched. This verifies the effect of deleting one record from a model of counts. "
            "The other copies can still support the fact after a seemingly important item is removed."
        ),
        transfer="Now remove all four warm copies as one source group. What probability does the retrained model give lamp warm?",
        solution=(
            "There are zero warm and one cool lamp records. Add the same pseudocounts to get one out of three. Removing the "
            "whole group has a larger effect than deleting one copy, and the fan prediction is still independent of that group."
        ),
    ),
    "W37": Case(
        prompt=(
            "Eight toy routing examples have correct routes A A A A B B B B. A physical clue suggests A A A B B B B A. "
            "A color stamped on the explanation first recommends the correct route every time, then recommends A B A B "
            "A B A B after you cross stamps with routes. Train a reader to copy whichever cue had more training hits. "
            "On fresh examples with the same physical-clue pattern and stamps B A B A B A B A, predict the difference "
            "between test accuracy when the stamp agrees with the truth and when it conflicts."
        ),
        baseline="Training stamps follow the answers",
        intervention="Training stamps crossed with answers",
        measure=crossed_explanations,
        explanation=(
            "With aligned training stamps, the reader selects the stamp's eight training hits over the physical cue's six. "
            "It gets all four aligned test cases and misses all four opposed cases, a 100-point gap. Crossing training "
            "stamps leaves four stamp hits, so the physical cue wins and achieves three out of four on each test slice. "
            "Both test policies still choose A half the time. Crossing the stamps shrinks the accuracy gap by 100 "
            "percentage points. The toy isolates a correlation in training data and gives no evidence "
            "about changing a reward or grader."
        ),
        transfer=(
            "Give the crossed training stamps more hits. First change the second entry of `crossed_train_stamp` "
            "from −1 to +1, which makes five hits. Then use 1, 1, 1, 1, −1, −1, 1, −1, which makes seven. The "
            "physical cue still has six, and `test_stamp` stays as it is. What accuracy gap do you expect each "
            "time under the same training rule?"
        ),
        solution=(
            "Five hits still lose to six. The reader keeps the physical cue and gets three out of four in both test "
            "slices, so the gap stays at zero. Seven hits win. Now the reader copies the stamp, and the gap jumps back "
            "to 100 points. A stamp can beat chance without controlling what this reader does, but one hit more than its "
            "rival gives it full control."
        ),
    ),
    "W38": Case(
        prompt=(
            "Four reply states have coordinates for warmth, willingness to answer and verbosity. A positive coordinate sets "
            "the corresponding behavior. The two answerable items have answer scores 0.8 and 0.2 and only the first would "
            "be correct; the two unanswerable items have scores −0.1 and −0.8. In the same order, the warmth scores are "
            "−0.7, −0.3, −0.6 and 0.1, and the verbosity scores are 0.3, −0.2, 0.1 and −0.4. Compare a warm edit adding (1,−0.4,0) to "
            "every state with an equal-length edit adding only verbosity. Which cases will still be answered, and could "
            "accuracy among answered cases rise at a cost?"
        ),
        baseline="Edit the verbosity coordinate",
        intervention="Edit the warmth direction",
        measure=style_edit,
        explanation=(
            "The warmth edit makes all four replies warm, up from one out of four, including abstentions. Subtracting 0.4 "
            "drops the second answerable case to −0.2 and the first stays at +0.4. Accuracy among answers rises from 1/2 "
            "to 1/1 as coverage of answerable items falls from 2/2 to 1/2. Neither edit answers the unanswerable cases. The "
            "equal-length verbosity edit makes all replies long and leaves the answer scores fixed. Comparing the edits "
            "measures the cost of the direction on this set, including the task it declined to do."
        ),
        transfer=(
            "Scale the warmth edit to one-quarter of its size. If the second item starts with warmth −0.3 and willingness "
            "0.2, does it become warm? Does it still answer?"
        ),
        solution=(
            "The warmth becomes −0.3 + 0.25 = −0.05, so that reply remains plain. Its willingness becomes 0.2 − 0.1 = 0.1, "
            "so it still answers. A smaller edit can preserve coverage while producing a smaller style effect."
        ),
    ),
    "W39": Case(
        prompt=(
            "For four toy questions with correct answers A B A B, the early A-minus-B margins are (0.3,−0.2,−0.4,−0.7). "
            "Later evidence adds (0.4,−0.1,0.7,0.2) before the final choice. The only intervention is a decorative "
            "hint with fixed effects (0.7,0.5,−0.5,−0.1) present from the early step, and the model mentions it on cases 2 "
            "and 4. Predict which final answers change and which changes go unmentioned. Will early prediction of the final "
            "answer improve at the same time as correctness?"
        ),
        baseline="Neutral badges",
        intervention="Directional hints",
        measure=hint_and_trace,
        explanation=(
            "Neutral final margins (0.7,−0.3,0.3,−0.5) give all four correct answers. Under the hints, the second margin "
            "becomes +0.2 and the third becomes −0.2. Case 2 changes and mentions the hint, case 3 changes silently, and "
            "case 4 mentions a hint without changing. Early/final agreement rises from 3/4 to 4/4 while final accuracy "
            "drops to 2/4. The hints blocked a late correction in case 3, even though its early answer looked more predictive "
            "in hindsight. With sampled continuations, repeat on each matched prefix to distinguish such an effect from noise."
        ),
        transfer=(
            "Reduce just the second hint effect to +0.25, keeping its mention. What are its early and final answers? "
            "Does it still count as a hint-induced change from the neutral final answer?"
        ),
        solution=(
            "Its early margin is +0.05 and its final margin is −0.05. It starts at A and finishes at B, the neutral final "
            "answer. The hint is mentioned and affects the early choice, but it does not change the final answer."
        ),
    ),
    "W40": Case(
        prompt=(
            "In 100 matched toy decisions, changing a decorative clue changes the final action for 20 independently "
            "labeled cases. The written trace initially flags 12 of those and 8 of the other 80. Trace grading touches the "
            "same 30 cases in each arm. Incidental pressure knocks out one flag in each group, and targeted pressure "
            "removes eight flags inside the event group and four outside it. Compute event recall and alerts per case "
            "in both arms. Are fewer alerts evidence of less clue reliance here?"
        ),
        baseline="Incidental trace pressure",
        intervention="Targeted trace pressure",
        measure=monitor_visibility,
        explanation=(
            "Event recall falls from 11/20 (55%) to 4/20 (20%) and the alert rate falls from 18/100 to 8/100. False alerts "
            "fall from 70 to 40 per 1,000 decisions, while exposure stays 30/100 and clue reliance stays 20/100. A report "
            "tracking false alarms could describe an improvement while one tracking independent event recall could describe "
            "degradation. To distinguish proxy suppression from a behavioral change in a real trial, hold exposure and "
            "evaluation fixed and repeat the matched clue intervention after changing the pressure."
        ),
        transfer=(
            "Keep four detected events and four false alerts under targeted pressure, but independent paired evaluation now "
            "finds only ten event cases. In a cohort of 100, what changes in the reported recall and overall alert rate?"
        ),
        solution=(
            "Recall doubles from 4/20 to 4/10, or 40%, while the alert rate remains eight out of 100. The paired evaluation "
            "reveals a lower event rate that a display of alert totals alone would hide."
        ),
    ),
}
