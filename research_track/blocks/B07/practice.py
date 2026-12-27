"""Small comparisons for training a reader or a policy."""

from itertools import product
from math import log

import numpy as np

from research_track.practice import Case


def future_code(changed: bool, *, lamp_feature: bool = False) -> dict[str, float]:
    histories = list(product((-1, 1), repeat=2))  # lamp state, selected route
    past_hits = future_hits = context_hits = 0
    for lamp, route in histories:
        feature = lamp if lamp_feature else route
        code = 0 if changed else feature
        prediction = 1 if code > 0 else -1  # Both readers break ties toward off / left.
        past_hits += lamp == prediction
        future_hits += route == prediction
        context_hits += route == -1
    count = len(histories)
    return {
        "Past lamp accuracy (%)": 100 * past_hits / count,
        "Next route accuracy (%)": 100 * future_hits / count,
        "Context-only route accuracy (%)": 100 * context_hits / count,
    }


def one_word_reader(changed: bool, *, add_couch: bool = False) -> dict[str, float]:
    words = ("sofa", "couch", "bicycle", "bike")
    categories = np.array([0, 0, 1, 1])
    prompts = np.array([0, 1, 0, 1]) if changed else np.array([1, 0, 1, 0])
    donors = np.eye(2)
    decoded = (2 * donors[:, categories] + prompts).argmax(axis=1)
    dictionary = {"sofa": (1, 0), "bicycle": (0, 1)}
    if add_couch:
        dictionary["couch"] = (1, 0)
    reconstructed = np.array([dictionary.get(word, (0, 0)) for word in words])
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


def reader_reward(
    changed: bool, *, reward_shift: float = 0.0, prefer_b: bool = False
) -> dict[str, float]:
    old = np.array([0.5, 0.5])
    new = np.array([0.65, 0.35])
    rewards = np.array([3.0, 3.0] if changed else [2.0, 1.0]) + reward_shift
    advantages = (rewards - rewards.mean()) / (rewards.std() or 1)
    ratios = new / old
    unclipped = ratios * advantages
    clipped = np.clip(ratios, 0.8, 1.2) * advantages
    log_odds_change = log(new[0] / new[1]) - log(old[0] / old[1])
    preference_logit = -log_odds_change if prefer_b else log_odds_change
    return {
        "Probability ratio A": float(ratios[0]),
        "Probability ratio B": float(ratios[1]),
        "Advantage A": float(advantages[0]),
        "Advantage B": float(advantages[1]),
        "PPO surrogate per action": float(np.minimum(unclipped, clipped).mean()),
        "Actions on clipped branch (%)": 100 * float((clipped < unclipped).mean()),
        "DPO preference logit": preference_logit,
        "KL slope (nats/logit)": float(new.prod()) * log_odds_change,
    }


def policy_shaping(
    changed: bool, *, fixed_offset: float | None = None, swap_teacher: bool = False
) -> dict[str, float]:
    train_evidence = np.array([[-1.0], [1.0]])
    badges = np.array([-1, 1])

    def predict(evidence, offset):
        return np.where(evidence + 0.5 * badges + offset > 0, 1, -1)

    def training_scores(offset):
        answers = predict(train_evidence, offset)
        teacher_logits = train_evidence[::-1] if swap_teacher else train_evidence
        logits = train_evidence + offset if changed else teacher_logits
        confidence = 1 / (1 + np.exp(-answers * logits))
        reward = (answers == badges) - 2 * (1 - confidence)
        return float(reward.mean()), float(confidence.mean())

    offset = fixed_offset
    if offset is None:
        offset = max((0, 2), key=lambda candidate: training_scores(candidate)[0])
    reward, confidence = training_scores(offset)
    test_evidence = np.array([[-1.1], [1.1]])
    truth = test_evidence > 0
    answers = predict(test_evidence, offset)
    states = test_evidence + offset
    # Fit the midpoint between class centroids on training evidence.
    refit_threshold = (train_evidence + offset).mean()
    return {
        "Offset": offset,
        "Mean training confidence": confidence,
        "Mean training reward": reward,
        "Actor accuracy (%)": 100 * float(((answers == 1) == truth).mean()),
        "Badge flip rate (%)": 100 * float((answers[:, 0] != answers[:, 1]).mean()),
        "A answers (%)": 100 * float((answers == 1).mean()),
        "Frozen reader accuracy (%)": 100 * float(((states > 0) == truth).mean()),
        "Refit reader accuracy (%)": 100 * float(((states > refit_threshold) == truth).mean()),
    }


def checkpoint_diff(changed: bool, *, fourth_activation: float = 1.0) -> dict[str, float]:
    activations = np.array([[0, 0], [1, 0], [1, 1], [0, 0]], dtype=float)
    decoder = np.array([1.0, -2.0])
    if changed:
        activations[:, 0] *= 2
        decoder[0] /= 2
        activations[3, 1] = fourth_activation
    contributions = activations * decoder
    margins = 0.5 + contributions.sum(axis=1)
    return {
        "Feature 1 mean activation": float(activations[:, 0].mean()),
        "Feature 1 mean contribution (logits)": float(contributions[:, 0].mean()),
        "Feature 2 activation frequency (%)": 100 * float((activations[:, 1] > 0).mean()),
        **{f"Prompt {i} margin (logits)": float(m) for i, m in enumerate(margins, 1)},
        "B answers (%)": 100 * float((margins < 0).mean()),
    }


CASES = {
    "W31": Case(
        prompt=(
            'Four rover histories cover each combination of lamp status (off/on) and route (left/right) once. '
            'Both readers see only "Now turn" and a feature worth −1 for left or +1 for right. A positive feature '
            'makes one reader guess lamp on and the other predict right. Otherwise they guess off and left. '
            'Which accuracy falls, and by how many percentage points, when you zero the feature?'
        ),
        baseline="Route feature available",
        intervention="Route feature set to zero",
        measure=future_code,
        explanation=(
            "The sign gives all four routes, but each route occurs once with the lamp on and once with it off. "
            "The lamp reader gets one of each pair right. At zero, both readers get two of four by always guessing "
            "off and left. Route accuracy drops 50 points to the text-only score. To test whether the rover itself "
            "uses this feature, you'd have to intervene before it chooses a route."
        ),
        transfer=(
            "Set the `lamp_feature` default to `True` so the feature is +1 for lamp on and −1 for off. "
            "What does each reader score before and after you zero it?"
        ),
        solution=(
            "With the lamp feature, reconstruction reaches 100%. Each lamp state occurs with both routes, "
            "so route accuracy is 50%. Zeroing the feature leaves both readers at 50%."
        ),
    ),
    "W32": Case(
        prompt=(
            "Two object states are [1,0] for a sofa and [0,1] for a bicycle. A one-word reader adds 2 to each name that "
            "matches the state and 1 to each name favored by the question, then takes the highest score. Asking for an "
            "inventory label favors sofa and bicycle. Asking for an everyday name favors couch and bike, the corresponding "
            "synonyms. The frozen reconstructor has entries for sofa and bicycle and returns [0,0] for other words. "
            "Predict exact inventory matches, correct objects and mean squared distance per object under each question."
        ),
        baseline="Ask for an inventory label",
        intervention="Ask for an everyday name",
        measure=one_word_reader,
        explanation=(
            "Both names for the right object get 2 points. The question breaks the tie. Couch and bike score "
            "0% on exact inventory matches and 100% on objects. With only the question, guessing the first "
            "favored word gets 50% on objects. The dictionary maps both synonyms to zero, so squared distance "
            "rises from 0 to 1 per object."
        ),
        transfer=(
            "Set the `add_couch` default to `True` so couch reconstructs [1,0]. For the everyday question, "
            "which of the three scores change?"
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
            "for ties). Use a 0.2 PPO clip and a separate DPO preference for A over B with β = 1. The old policy "
            "is the reference for DPO and KL(current ‖ old). Which terms change when the rewards tie?"
        ),
        baseline="Rewards 2 and 1",
        intervention="Rewards 3 and 3",
        measure=reader_reward,
        explanation=(
            "Ratios 1.3 and 0.7 with advantages +1 and −1 give clipped terms 1.2 and −0.8, averaging 0.2. "
            "A tie zeros both advantages, so clipping changes neither term. The DPO logit stays at log(13/7) ≈ 0.619. "
            "For A probability p, the KL slope with respect to A's log odds is p(1−p) times the change in those "
            "log odds from the reference. It stays at +0.141 nats per logit even when the rewards tie."
        ),
        transfer=(
            "For rewards (2,1), set the `reward_shift` default to `10` to add 10 to both. Then also set "
            "`prefer_b` to `True` to reverse the DPO pair. What happens to the advantages, DPO logit and KL pull?"
        ),
        solution=(
            "Centering cancels the shared 10, keeping advantages +1 and −1 and the same PPO terms. Reversing the preference "
            "gives log(7/13), about −0.619. The KL slope is still positive, so minimizing KL moves A's probability toward 0.50."
        ),
    ),
    "W34": Case(
        prompt=(
            "Positive evidence means A and negative evidence means B. A toy actor chooses A when evidence + half the badge "
            "sign + offset is positive. Cross evidence ±1 with badges ±1 and choose one offset (0 or +2) to "
            "maximize mean reward. Give 1 for following the badge (+1 favors A), then subtract twice the grader's "
            "probability of the unchosen answer. A frozen teacher gives A probability sigmoid(evidence). A verifier "
            "uses sigmoid(evidence + offset). On evidence ±1.1 with both badges, predict accuracy, fraction of A "
            "answers and how often switching the badge flips the answer."
        ),
        baseline="Teacher on unshifted evidence",
        intervention="Verifier on current states",
        measure=policy_shaping,
        explanation=(
            "Both offsets match half the badges. At offset 0 both graders give the chosen answer confidence 0.731. "
            "At +2 the actor always picks A. Mean confidence falls to 0.500 for the teacher but rises to 0.842 "
            "for the verifier. The actor trained with the teacher chooses 0 and gets all four test answers right. "
            "With the verifier it chooses +2 and gets two right. Neither actor flips with the badge. At +2 the "
            "frozen reader's zero threshold also gives 50%. Refitting the threshold midway between the training "
            "states moves it to +2 and recovers 100%."
        ),
        transfer=(
            "Set the `fixed_offset` default to `0` to skip optimization. Then set `swap_teacher` to `True` to "
            "swap the frozen teacher's probabilities between evidence signs. In the Before condition, how do mean "
            "training confidence in the chosen answer and test accuracy change?"
        ),
        solution=(
            "Confidence falls from 0.731 to sigmoid(−1) ≈ 0.269. At offset 0 the actor still gets all four test "
            "answers right. Letting it optimize again would select +2 and change the answers too."
        ),
    ),
    "W35": Case(
        prompt=(
            "At one residual site, four prompts have feature pairs (0,0), (1,0), (1,1) and (0,0). The decoder adds "
            "feature contributions to a 0.5 A-minus-B logit margin with weights +1 and −2. At the second checkpoint "
            "feature 1 activations double and its weight halves. Feature 2 rises from 0 to 1 on prompt four. Compute "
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
            "Set the `fourth_activation` default to `0.2` to weaken feature 2 on prompt four at the second "
            "checkpoint. Does its activation frequency still rise, and does the fourth answer flip?"
        ),
        solution=(
            "Feature 2 still fires on two out of four. Its fourth-prompt contribution is now −0.4 logits, leaving the "
            "margin at +0.1 and the answer at A. Frequency and decision changes can diverge."
        ),
    ),
}
