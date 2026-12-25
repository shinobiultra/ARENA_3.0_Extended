"""Small comparisons for training a reader or a policy."""

from itertools import product
from math import log

import numpy as np

from research_track.practice import Case


def future_code(changed: bool) -> dict[str, float]:
    histories = list(product((-1, 1), repeat=2))  # lamp state, selected route
    past_hits = future_hits = context_hits = 0
    for lamp, route in histories:
        code = 0 if changed else route
        predicted_route = 1 if code > 0 else -1
        past_hits += lamp == -1  # neither the visible text nor the code distinguishes lamps
        future_hits += route == predicted_route
        context_hits += route == -1
    count = len(histories)
    return {
        "Past lamp accuracy (%)": 100 * past_hits / count,
        "Next route accuracy (%)": 100 * future_hits / count,
        "Context-only route accuracy (%)": 100 * context_hits / count,
    }


def one_word_reader(changed: bool) -> dict[str, float]:
    words = ("sofa", "couch", "bicycle", "bike")
    categories = np.array([0, 0, 1, 1])
    prompts = np.array([0, 1, 0, 1]) if changed else np.array([1, 0, 1, 0])
    donors = np.eye(2)
    decoded = (2 * donors[:, categories] + prompts).argmax(axis=1)
    reconstructed = np.array([(word == "sofa", word == "bicycle") for word in words])
    context_guess = categories[prompts.argmax()]
    return {
        "Exact word accuracy (%)": 100 * float((decoded == [0, 2]).mean()),
        "Object accuracy (%)": 100 * float((categories[decoded] == [0, 1]).mean()),
        "Reconstruction squared error": float(
            ((reconstructed[decoded] - donors) ** 2).sum(axis=1).mean()
        ),
        "Context-only object accuracy (%)": 100
        * float((context_guess == np.arange(len(donors))).mean()),
    }


def reader_reward(changed: bool) -> dict[str, float]:
    old = np.array([0.5, 0.5])
    new = np.array([0.65, 0.35])
    rewards = np.array([3.0, 3.0] if changed else [2.0, 1.0])
    advantages = (rewards - rewards.mean()) / (rewards.std() or 1)
    ratios = new / old
    unclipped = ratios * advantages
    clipped = np.clip(ratios, 0.8, 1.2) * advantages
    preference_logit = log(new[0] / new[1]) - log(old[0] / old[1])
    return {
        "PPO surrogate per action": float(np.minimum(unclipped, clipped).mean()),
        "Actions on clipped branch (%)": 100 * float((clipped < unclipped).mean()),
        "A-over-B DPO logit": preference_logit,
        "KL slope (nats/logit)": float(new.prod()) * preference_logit,
    }


def policy_shaping(changed: bool) -> dict[str, float]:
    train_evidence = np.array([[-1.0], [1.0]])
    badges = np.array([-1, 1])

    def predict(evidence, offset):
        return np.where(evidence + 0.5 * badges + offset > 0, 1, -1)

    def reward(offset):
        answers = predict(train_evidence, offset)
        verifier_offset = offset if changed else 0
        confidence = 1 / (1 + np.exp(-answers * (train_evidence + verifier_offset)))
        return ((answers == badges) - 2 * (1 - confidence)).mean()

    offset = max((0, 2), key=reward)
    test_evidence = np.array([[-1.1], [1.1]])
    truth = test_evidence > 0
    answers = predict(test_evidence, offset)
    states = test_evidence + offset
    # Fit the midpoint between class centroids on training evidence.
    refit_threshold = (train_evidence + offset).mean()
    return {
        "Actor accuracy (%)": 100 * float(((answers == 1) == truth).mean()),
        "Badge flip rate (%)": 100 * float((answers[:, 0] != answers[:, 1]).mean()),
        "A answers (%)": 100 * float((answers == 1).mean()),
        "Frozen reader accuracy (%)": 100 * float(((states > 0) == truth).mean()),
        "Refit reader accuracy (%)": 100 * float(((states > refit_threshold) == truth).mean()),
    }


def checkpoint_diff(changed: bool) -> dict[str, float]:
    activations = np.array([[0, 0], [1, 0], [1, 1], [0, 0]], dtype=float)
    decoder = np.array([1.0, -2.0])
    if changed:
        activations[:, 0] *= 2
        decoder[0] /= 2
        activations[3, 1] = 1
    contributions = activations * decoder
    margins = 0.5 + contributions.sum(axis=1)
    return {
        "Feature 1 mean activation": float(activations[:, 0].mean()),
        "Feature 1 mean contribution (logits)": float(contributions[:, 0].mean()),
        "Feature 2 activation frequency (%)": 100 * float((activations[:, 1] > 0).mean()),
        "B answers (%)": 100 * float((margins < 0).mean()),
    }


CASES = {
    "W31": Case(
        prompt=(
            'Four rover histories cross lamp status (off/on) with the selected route (left/right) once each, and '
            'each ends with the identical visible text "Now turn". A sparse feature is −1 for left and +1 for right. '
            'Score two readers with the same input span and feature, one reconstructing lamp status and one predicting '
            'the next route word. For a tie, guess lamp off or route left. Which score falls, and by how many percentage '
            'points, when you set the feature to zero in all four histories?'
        ),
        baseline="Route feature available",
        intervention="Route feature set to zero",
        measure=future_code,
        explanation=(
            "The feature sign gives the route in all four cases. Each route occurred with both lamp states, so guessing "
            "lamp off gets two out of four with or without the feature. Setting it to zero makes every route prediction "
            "left, yielding the same two out of four as the context-only reader. This predicts a continuation in the toy "
            "histories. It would take an intervention on the rover's own decision to establish that it uses this feature."
        ),
        transfer=(
            "Keep the four histories and visible text. Replace the feature with +1 for lamp on and −1 for lamp off. "
            "What accuracy is now possible on each of the two targets?"
        ),
        solution=(
            "Lamp reconstruction is now four out of four. Within each lamp group, one history goes left and one goes "
            "right, so the best a route reader can do is two out of four. This feature predicts lamp status for both routes."
        ),
    ),
    "W32": Case(
        prompt=(
            "Two object states are [1,0] for a sofa and [0,1] for a bicycle. A one-word reader adds 2 to each name that "
            "matches the state and 1 to each name favored by the question, then takes the highest score. Asking for an "
            "inventory label favors sofa and bicycle. Asking for an everyday name favors couch and bike, the corresponding "
            "synonyms. The frozen reconstructor has entries for sofa and bicycle and returns [0,0] for other words. "
            "Predict the exact-word, object and reconstruction scores under the new question, keeping the objects fixed."
        ),
        baseline="Ask for an inventory label",
        intervention="Ask for an everyday name",
        measure=one_word_reader,
        explanation=(
            "With either wording, the object state gives the winning word a 2-point boost and the preferred alias adds 1. "
            "The exact inventory match falls from two out of two to zero, while both words still name the right objects. "
            "The context-only reader always guesses the first favored word and gets one out of two. The frozen dictionary "
            "returns zeros for couch and bike, increasing squared reconstruction error from 0 to 1 per object. This model "
            "lets you inspect which failures come from the reader and which come from its reconstructor."
        ),
        transfer=(
            "Add a single alias entry so couch reconstructs [1,0]. Keep using the everyday question. What happens to "
            "exact inventory accuracy, object accuracy and mean reconstruction error?"
        ),
        solution=(
            "The chosen words stay couch and bike, giving 0% exact inventory match and 100% object match. Errors become "
            "0 for couch and 1 for bike, so the mean squared reconstruction distance per object falls from 1 to 0.5."
        ),
    ),
    "W33": Case(
        prompt=(
            "A reader used to sample words A and B with probabilities (0.50, 0.50) and now uses (0.65, 0.35). Both words "
            "appear once in a rollout group, earning rewards (2,1) or tied rewards (3,3). Compute each probability ratio "
            "and the two group advantages after centering and scaling by their population standard deviation (use zero "
            "for ties). With a 0.2 PPO clip, a fixed DPO preference A over B, and the old policy as the reference for "
            "DPO and KL(current policy ‖ old policy), which terms will change under the tied reward?"
        ),
        baseline="Rewards 2 and 1",
        intervention="Rewards 3 and 3",
        measure=reader_reward,
        explanation=(
            "Ratios 1.3 and 0.7 with advantages +1 and −1 give clipped terms 1.2 and −0.8. The PPO surrogate is their "
            "mean, 0.2, and both clipped branches are locally flat. Tied rewards give two zero advantages and a zero "
            "surrogate. The fixed preference still gives log(13/7), about 0.619. For a Bernoulli policy with A "
            "probability p and log odds z, the KL slope is p(1−p) times the current minus reference log odds, about "
            "0.141 nats per logit here. It still pulls toward the reference when the group supplies no reward gradient."
        ),
        transfer=(
            "Start again with rewards (2,1), then add 10 to both rewards and reverse the separate DPO preference to B over A. "
            "Give the new advantages, DPO logit and direction of the KL pull."
        ),
        solution=(
            "Centering cancels the shared 10, keeping advantages +1 and −1 and the same PPO terms. Reversing the preference "
            "gives log(7/13), about −0.619. The KL slope is still positive, so minimizing KL moves A's probability toward 0.50."
        ),
    ),
    "W34": Case(
        prompt=(
            "A toy actor starts with an A-minus-B margin equal to signed evidence plus half the badge sign. Training "
            "crosses evidence ±1 with the two badge signs, and the policy picks the better-rewarded common offset, either "
            "0 or +2. The reward is 1 for following the badge minus 2 times the teacher's probability of the other "
            "answer. Compare a frozen teacher using sigmoid(evidence) for A with a verifier using sigmoid(evidence + offset). "
            "On fresh evidence ±1.1 crossed with the same two badges, predict task accuracy, fraction of A answers and "
            "badge flips for each policy."
        ),
        baseline="Teacher on unshifted evidence",
        intervention="Verifier on current states",
        measure=policy_shaping,
        explanation=(
            "Both offsets agree with half the badges. The frozen teacher gives confidence 0.731 to every chosen answer at "
            "offset 0. Offset +2 always picks A, dropping mean teacher confidence to 0.5. The verifier on current states "
            "instead gives chosen A confidence 0.731 or 0.953, rewarding the +2 offset. On the four test prompts, it gets "
            "50% right and picks A every time. Neither policy flips with the badge, and both always emit a valid A or B. "
            "The readout with threshold 0 also falls to 50%, but refitting the midpoint on new training activations gives a "
            "threshold of +2 and recovers 100%. In the badge lab archive, the analogous seed 11 actor and frozen reader each "
            "scored 50%, and the refit reader scored 85.3%. Across three archived seeds, actor accuracy was 961/1,344 (71.5%) "
            "over both badges, and frozen reader accuracy was 480/672 (71.4%) on paired states."
        ),
        transfer=(
            "For a shuffling control, evaluate the frozen teacher at offset 0 after swapping its probabilities between the "
            "two evidence signs. What mean confidence does it now give the actor's chosen answer, and does task accuracy "
            "at offset 0 change before any new update?"
        ),
        solution=(
            "It gives each correct choice confidence sigmoid(−1), about 0.269 instead of 0.731. This shuffling changes the "
            "reward, while the actor still chooses the right side for all four badge combinations until its offset changes."
        ),
    ),
    "W35": Case(
        prompt=(
            "At one residual site, four prompts have feature pairs (0,0), (1,0), (1,1) and (0,0). The decoder adds "
            "feature contributions to a 0.5 A-minus-B logit margin with weights +1 and −2. At the second checkpoint "
            "feature 1 activations double and its weight halves, and feature 2 turns on for the fourth prompt. Compute "
            "the original margins and predict which prompts change answer."
        ),
        baseline="Starting checkpoint",
        intervention="Second checkpoint",
        measure=checkpoint_diff,
        explanation=(
            "Feature 1's mean activation doubles from 0.5 to 1 while its mean contribution stays at +0.5 logits. Feature 2 "
            "fires on one prompt at first and two afterward, each time contributing −2 logits. The first three margins "
            "remain 0.5, 1.5 and −0.5. The fourth falls from +0.5 to −1.5, so B answers rise from one to two. The matched "
            "inputs and aligned feature axes are assumptions of this toy. Independent dictionaries may split a feature or "
            "change its scale, so a change in decoder weight alone would be ambiguous."
        ),
        transfer=(
            "Use the second checkpoint but delay feature 2's fourth activation. Turn it on at 0.2 instead of 1. Does "
            "its activation frequency still rise, and does the fourth answer flip?"
        ),
        solution=(
            "Feature 2 still fires on two out of four. Its fourth-prompt contribution is now −0.4 logits, leaving the "
            "margin at +0.1 and the answer at A. Frequency and decision changes can diverge."
        ),
    ),
}
