"""Small experiments on evidence, interventions and explanations."""

import numpy as np

from research_track.practice import Case


def clock_and_sky(changed: bool) -> dict[str, float]:
    patches = np.array([[1.0, 0.0], [0.8, 0.6]])
    text_bank = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, -0.6]])
    similarities = patches @ text_bank.T  # All five vectors have unit length.
    truth = np.arange(len(patches))
    neighbors = similarities.argmax(axis=1)

    caption_logits = np.array([0.0, 0.5, 0.0])
    visual_weight = float(changed)
    answers = (caption_logits + visual_weight * similarities).argmax(axis=1)
    swapped = (caption_logits + visual_weight * similarities[::-1]).argmax(axis=1)
    return {
        "Clock top cosine (unitless)": float(similarities[0].max()),
        "Sky top cosine (unitless)": float(similarities[1].max()),
        "Locally correct neighbors (%)": float(100 * np.mean(neighbors == truth)),
        "Answers changed by patch swap (%)": float(100 * np.mean(answers != swapped)),
    }


def cue_and_readout(changed: bool) -> dict[str, float]:
    # Cross evidence reliability (3/4) and badge reliability (7/8 or 4/8)
    # for both signs of the answer.
    answer, evidence_draw, badge_draw = (
        axis.ravel() for axis in np.meshgrid([-1, 1], range(4), range(8), indexing="ij")
    )
    evidence = answer * np.where(evidence_draw < 3, 1, -1)
    badge = answer * np.where(badge_draw < (4 if changed else 7), 1, -1)
    states = np.column_stack([evidence, badge])
    reader, *_ = np.linalg.lstsq(states, answer, rcond=None)

    # Calibrate the badge probe at a different evidence amplitude from the test.
    probe_states = np.array([[-2, -1], [-2, 1], [2, -1], [2, 1]])
    probe, *_ = np.linalg.lstsq(probe_states, probe_states[:, 1], rcond=None)
    evidence_on_test = np.array([-1.0, 1.0])
    agreeing = np.column_stack([evidence_on_test, evidence_on_test])
    conflicting = np.column_stack([evidence_on_test, -evidence_on_test])
    good_scores = agreeing @ reader
    bad_scores = conflicting @ reader
    test_states = np.vstack([agreeing, conflicting])
    return {
        "Badge probe accuracy (%)": float(
            100 * np.mean(np.sign(test_states @ probe) == test_states[:, 1])
        ),
        "Answer flips under badge swap (%)": float(100 * np.mean(good_scores * bad_scores < 0)),
        "Correct-answer score drop (score units)": float(
            np.mean(evidence_on_test * (good_scores - bad_scores))
        ),
    }


def causal_attention(changed: bool) -> dict[str, float]:
    tokens = np.eye(3)
    w_query = np.array([[1, 0], [0, 1], [1, 1]])
    w_key = np.array([[1, 1], [0, 1], [1, 0]])
    w_value = np.array([[1, 0], [0, 1], [1, 1]])
    w_output = np.array([[1, -1], [2, 1]])

    query, key, value = tokens @ w_query, tokens @ w_key, tokens @ w_value
    scale = np.sqrt(query.shape[1])
    causal_mask = np.tri(len(tokens), dtype=bool)
    scores = np.where(causal_mask, query @ key.T / scale, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    no_hook = weights @ value @ w_output

    edit_index = 2  # Count from zero.
    edit = np.array([float(changed), 0.0])
    patched_values = value.copy()
    patched_values[edit_index] += edit
    logits = weights @ patched_values @ w_output

    # Independently sum the legal token-to-token terms for each output position.
    qk = w_query @ w_key.T
    ov = w_value @ w_output
    direct = []
    for row in range(len(tokens)):
        visible = slice(None, row + 1)
        row_weights = np.exp(qk[row, visible] / scale)
        row_weights /= row_weights.sum()
        predicted = row_weights @ ov[visible]
        if row >= edit_index:
            predicted += row_weights[edit_index] * (edit @ w_output)
        direct.append(predicted)

    shift = logits - no_hook
    gap_change = shift[:, 0] - shift[:, 1]
    table = {
        "Max difference from token calculation (logits)": float(
            np.max(np.abs(logits - np.array(direct)))
        ),
        "Largest earlier change (logits)": float(np.max(np.abs(shift[:edit_index]), initial=0)),
        "Last position logit-gap change (logits)": float(gap_change[-1]),
    }
    if edit_index != len(tokens) - 1:
        table[f"Position {edit_index + 1} logit-gap change (logits)"] = float(
            gap_change[edit_index]
        )
    return table


def badge_twins(changed: bool) -> dict[str, float]:
    gaps = np.array([sign * size for size in range(1, 7) for sign in (-1, 1)])
    train_gaps, test_gaps = gaps[:6], gaps[6:]
    train_gaps = np.repeat(train_gaps, 2)
    train_badges = np.tile([-1, 1], len(train_gaps) // 2)
    train_states = np.column_stack([train_gaps + train_badges, train_gaps - train_badges])
    probe, *_ = np.linalg.lstsq(train_states, train_badges, rcond=None)

    badge = -1 if changed else 1
    test_states = np.column_stack([test_gaps + badge, test_gaps - badge])
    badge_scores = test_states @ probe
    y = np.sign(test_gaps)
    model_margin = test_states.mean(axis=1)
    first_a_win = np.flatnonzero(y == 1)[0]
    return {
        "Badge-only answer accuracy (%)": float(100 * np.mean(badge == y)),
        "Badge probe accuracy (%)": float(100 * np.mean(np.sign(badge_scores) == badge)),
        "Mean decoded badge score": float(badge_scores.mean()),
        "Mean correct-answer margin (logits)": float(np.mean(y * model_margin)),
        "A minus B on the four-object A win (logits)": float(model_margin[first_a_win]),
    }


def verbalizer_reward(changed: bool) -> dict[str, float]:
    words = ("red", "blue", "green", "yellow")
    original_logits = np.array([0.0, 1.0, 0.0, 0.0])
    squared_errors = np.array([1.0, 4.0, 2.0, 16.0])
    error_reward = -squared_errors
    log_reward = -np.log(squared_errors)
    chosen = int(log_reward.argmax() if changed else original_logits.argmax())
    truth = words.index("blue")
    return {
        "Selected squared error (activation units squared)": float(squared_errors[chosen]),
        "Truth of selected word (%)": 100.0 * (chosen == truth),
        "Blue advantage with negative error (SD)": float(
            (error_reward[truth] - error_reward.mean()) / error_reward.std()
        ),
        "Blue advantage with negative log error (SD)": float(
            (log_reward[truth] - log_reward.mean()) / log_reward.std()
        ),
    }


CASES = {
    "W01": Case(
        prompt=(
            "Give the clock and sky patches unit vectors (1, 0) and (0.8, 0.6), and give the phrases "
            "‘clock’, ‘sky’ and ‘tower’ unit vectors (1, 0), (0, 1) and (0.8, −0.6). "
            "Take dot products to choose a nearest phrase for each patch and flag any local mismatch. "
            "The toy answer head starts with caption scores (0, 0.5, 0) and can add the three dot "
            "products to those scores. When you enable that addition, how many of the two answers "
            "will switch if you swap the two patch vectors and keep the caption fixed?"
        ),
        baseline="Caption scores",
        intervention="Caption plus patch scores",
        measure=clock_and_sky,
        explanation=(
            "The clock's best match is ‘clock’ at 1. The sky's is also ‘clock’, at 0.8 rather than "
            "0.6 for ‘sky’. The caption alone picks sky on both inputs, so swapping changes 0% of "
            "answers. With patch scores added, the clock picks clock (1 versus 0.5 for sky) and the "
            "sky picks sky (1.1 versus 0.8 for clock). The swap now changes both answers. The nearest "
            "phrases stayed the same. In a viewer you can spot mismatches, but to measure influence "
            "you need to run an intervention such as this swap through the answer head."
        ),
        transfer=(
            "Hide ‘clock’ from the retrieval bank, but keep the answer head and all of its scores "
            "as they were. What does the sky patch retrieve now, and what happens to the swap rate "
            "with patch scores enabled?"
        ),
        solution=(
            "The sky retrieves ‘sky’ because its score of 0.6 exceeds its ‘tower’ score of 0.28. "
            "Both answers still change under the swap. Editing a viewer's search bank leaves the "
            "model's answer head alone."
        ),
    ),
    "W02": Case(
        prompt=(
            "A toy hidden state stores two signs: a piece of evidence that agrees with the answer "
            "on 3 of 4 draws, and a badge that agrees on 7 of 8. Cross the draws for both answers "
            "and fit a linear reader to the true answer by least squares. Then refit only that "
            "reader with balanced badges (4 of 8), keeping what each hidden coordinate stores fixed. After "
            "the refit, will a badge probe still work, and will flipping the badge flip the "
            "reader's answer on either of two test cases with correct evidence?"
        ),
        baseline="Reader fitted with 7 of 8 badges agreeing",
        intervention="Reader refitted with 4 of 8 badges agreeing",
        measure=cue_and_readout,
        explanation=(
            "With 7 of 8 badges agreeing, the fitted weights are about 0.255 on evidence and "
            "0.655 on badge. The conflicting badge outweighs correct evidence on both test cases. "
            "Balancing the badge makes its weight zero and leaves weight 0.5 on evidence. The drop "
            "in the signed answer score goes from about 1.31 to 0. A separate probe reads the badge "
            "exactly in both cases because the state still stores the same sign. This only tests a "
            "readout refit. In a transformer, training can also change what the hidden state stores."
        ),
        transfer=(
            "Make the evidence correct on all four training draws and leave the original badge "
            "at 7 of 8. Would the original fitted reader still switch answers when you flip the badge?"
        ),
        solution=(
            "No. With evidence equal to the answer on every row, weights (1, 0) fit it exactly. "
            "There are some conflicting badges, so a nonzero badge weight would incur error on "
            "those rows or on the agreeing rows. The badge remains readable from the state."
        ),
    ),
    "W03": Case(
        prompt=(
            "Three one-hot tokens have queries (1, 0), (0, 1), (1, 1), keys (1, 1), (0, 1), "
            "(1, 0) and values (1, 0), (0, 1), (1, 1). The first value coordinate writes (1, −1) "
            "to the logits and the second writes (2, 1). Draw the causal mask and use the query–key "
            "scores divided by √2 to find how much the last position attends to its own token. "
            "If a hook adds 1 to that token's first value coordinate, which logit rows can change "
            "and by how much does the last row's first-minus-second logit gap move?"
        ),
        baseline="Add zero at the last value",
        intervention="Add one to the last value's first coordinate",
        measure=causal_attention,
        explanation=(
            "At the last query the raw scores are (2, 1, 1), so the last attention weight is "
            "1 / (exp(1/√2) + 2), about 0.248. The edit writes weight times (1, −1), increasing "
            "the gap by twice that weight, about 0.497 logits. The first two rows cannot attend "
            "to the last token. The direct token-to-token calculation and the hooked forward "
            "calculation match to floating-point rounding in both conditions. A no-op alone "
            "would also pass if the hook never ran."
        ),
        transfer=(
            "Change `edit_index = 2` to `edit_index = 1` to edit the second token. Both keys visible "
            "there score 1 before scaling. How much does that row's logit gap move? Which other "
            "row can see the edit?"
        ),
        solution=(
            "Each visible key gets half the attention. The second row gains (0.5, −0.5) and its "
            "gap rises by 1 logit. The first row is unchanged. The last row gives the second and "
            "third tokens equal weight, so its gap still rises by about 0.497 logits."
        ),
    ),
    "W04": Case(
        prompt=(
            "Twelve toy images show two piles of objects with signed count gaps ±1 through ±6. "
            "Each image has twins with opposite badges b = ±1 and the same question about which "
            "pile is larger. The hidden coordinates are (gap + b, gap − b), and the answer logit "
            "gap is their average. Keep both twins of each training image together (gaps ±1 to ±3), "
            "then predict on gaps ±4 to ±6: which of badge readability, badge-only answer accuracy "
            "and the model's signed answer margin will change when you swap every A badge for B?"
        ),
        baseline="A badge on each test image",
        intervention="B badge on each test image",
        measure=badge_twins,
        explanation=(
            "The badge-only rule gets three of six answers right with either badge. Half the "
            "difference of the hidden coordinates is the badge, so the fitted probe reads every "
            "badge correctly in either condition, and its mean score moves from +1 to −1. "
            "Averaging the coordinates cancels the badge and "
            "leaves the count gap. The A-win case with four extra objects keeps its +4-logit gap "
            "and the mean correct-answer margin is 5. This matched image swap tests input "
            "sensitivity on these six scenes. In a learned model, identifying a particular "
            "internal path would require an intervention on that path."
        ),
        transfer=(
            "A new answer head adds five times the decoded badge to the old logit gap. For the "
            "scene with a +4 count gap, what are the two new margins under the badge swap?"
        ),
        solution=(
            "The logit gap is now gap + 5 × badge. A badge gives +9 and B badge gives −1. "
            "Readability stayed perfect, but downstream weighting changed and the answer flipped."
        ),
    ),
    "W05": Case(
        prompt=(
            "The true color is blue. In order red, blue, green, yellow, a toy decoder measures "
            "squared reconstruction errors (1, 4, 2, 16). The original verbalizer picks blue. "
            "Subtract the group mean from negative error and from negative log error, and predict "
            "whether blue stays above the mean in both. If the verbalizer picks the word with "
            "highest negative log reward instead, what happens to reconstruction and to truth?"
        ),
        baseline="Original verbalizer selection",
        intervention="Highest reconstruction-reward selection",
        measure=verbalizer_reward,
        explanation=(
            "Blue's error of 4 is below the arithmetic mean of 5.75 but above the geometric "
            "mean of about 3.36. Its centered advantage is therefore positive for negative "
            "error and negative for negative log error. Dividing by a positive standard "
            "deviation keeps those signs. The reward selects red, shrinking the squared "
            "error from 4 to 1 while the word becomes false. This example tests a scoring "
            "rule with an independent color label. It does not estimate what training does."
        ),
        transfer=(
            "Keep blue as the true word. In `squared_errors`, use `[1.0, 3.0, 2.0, 10.0]` for "
            "red, blue, green and yellow. Can blue's centered advantage change sign even if "
            "negative error and negative log error rank the four words in the same order?"
        ),
        solution=(
            "Yes. The arithmetic mean is 4 and the geometric mean is the fourth root of 60, "
            "about 2.78. Blue's error of 3 lies between them. Its advantage goes from +0.283 SD "
            "to −0.090 SD because taking logs shifts the zero point. Both rewards rank the words "
            "red, green, blue, yellow."
        ),
    ),
}
