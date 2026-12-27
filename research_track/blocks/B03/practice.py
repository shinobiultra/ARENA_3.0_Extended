"""Small experiments on representation geometry and what survives a change of basis."""

from itertools import product

import numpy as np

from research_track.practice import Case


def rotation_45():
    return np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)


def prune_in_a_rotated_basis(changed: bool) -> dict[str, float]:
    hidden = np.array([3.0, 2.0])
    readout = np.array([1.0, -2.0])
    if changed:
        rotation = rotation_45()
        hidden = hidden @ rotation
        readout = readout @ rotation

    top = int(np.abs(hidden).argmax())
    return {
        "Dense readout (logits)": float(hidden @ readout),
        "Top-coordinate magnitude (activation units)": float(abs(hidden[top])),
        "Top-1 pruned readout (logits)": float(hidden[top] * readout[top]),
    }


def collide_antipodal_features(changed: bool) -> dict[str, float]:
    # Rows are neither, second only, first only, and both.
    inputs = np.array(list(product([0.0, 1.0], repeat=2)))
    joint = 0.25 if changed else 0.0
    probabilities = np.array([0.5 + joint, 0.25 - joint, 0.25 - joint, joint])
    antipodal = np.array([[1.0, -1.0], [0.0, 0.0]])
    costs = np.array([1.0, 4.0])

    def expected_error(encoder) -> float:
        hidden = inputs @ encoder.T
        reconstructed = np.maximum(hidden @ encoder, 0)
        return float(probabilities @ (((inputs - reconstructed) ** 2) @ costs))

    return {
        "Feature co-occurrence (%)": float(100 * joint),
        "Signed feature cosine (unitless)": float(antipodal[:, 0] @ antipodal[:, 1]),
        "Antipodal weighted error (cost per example)": expected_error(antipodal),
        "Rotated antipodal error (cost per example)": expected_error(rotation_45() @ antipodal),
        "Separate axes error (cost per example)": expected_error(np.eye(2)),
    }


def fit_family_lookup(changed: bool) -> dict[str, float]:
    train_rule = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    train_target = np.array([-1.5, -0.5, 1.5, 0.5])
    test_rule = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    test_target = test_rule[:, 0].copy()
    train_design, test_design = train_rule, test_rule
    if changed:
        # A family identifier contributes on a training family and is absent on test families.
        train_design = np.column_stack([train_rule, 2 * np.eye(len(train_rule))])
        test_design = np.column_stack([test_rule, np.zeros((len(test_rule), len(train_rule)))])

    ridge = 0.25
    gram = train_design.T @ train_design
    weights = np.linalg.solve(gram + ridge * np.eye(len(gram)), train_design.T @ train_target)
    hessian = 2 * gram / len(train_design)
    return {
        "Readout width (coordinates)": float(len(weights)),
        "Rule coefficient (unitless)": float(weights[0]),
        "Training mean squared error (score units squared)": float(
            np.mean((train_design @ weights - train_target) ** 2)
        ),
        "Held-out family mean squared error (score units squared)": float(
            np.mean((test_design @ weights - test_target) ** 2)
        ),
        "Largest training loss curvature (score units squared per weight squared)": float(
            np.linalg.eigvalsh(hessian)[-1]
        ),
    }


def read_fact_across_templates(changed: bool) -> dict[str, float]:
    training = np.array(list(product([-1.0, 1.0], [-0.5, 0.5])))
    answer, offset = training.T
    states = np.column_stack([answer + offset, answer - offset])
    one_coordinate, *_ = np.linalg.lstsq(states[:, :1], answer, rcond=None)
    population, *_ = np.linalg.lstsq(states, answer, rcond=None)

    test_answers = np.array([-1.0, 1.0])
    test_offset = 2.0 if changed else 0.5
    test_states = np.column_stack([test_answers + test_offset, test_answers - test_offset])
    coordinate_scores = test_states[:, :1] @ one_coordinate
    centered_scores = coordinate_scores - coordinate_scores.mean()
    population_scores = test_states @ population
    return {
        "Single-coordinate accuracy (%)": float(
            100 * np.mean(np.sign(coordinate_scores) == test_answers)
        ),
        "Recentered single-coordinate accuracy (%)": float(
            100 * np.mean(np.sign(centered_scores) == test_answers)
        ),
        "Single-coordinate class gap (score units)": float(
            coordinate_scores[test_answers > 0].min() - coordinate_scores[test_answers < 0].max()
        ),
        "Two-coordinate accuracy (%)": float(
            100 * np.mean(np.sign(population_scores) == test_answers)
        ),
        "Weakest signed single-coordinate margin (score units)": float(
            np.min(test_answers * coordinate_scores)
        ),
        "Weakest signed two-coordinate margin (score units)": float(
            np.min(test_answers * population_scores)
        ),
    }


def edit_on_a_ring(changed: bool) -> dict[str, float]:
    def ring(degrees):
        radians = np.deg2rad(np.mod(degrees, 360))
        return np.stack([np.cos(radians), np.sin(radians)], axis=-1)

    def design(states):
        return np.column_stack([np.ones(len(states)), states])

    def fit(states, targets):
        weights, *_ = np.linalg.lstsq(design(states), targets, rcond=None)
        return weights

    def change(start, end):
        cross = start[0] * end[1] - start[1] * end[0]
        return float(np.rad2deg(np.arctan2(cross, start @ end)))

    global_angles = np.array([-180, -90, 0, 90])
    local_angles = np.array([90, 105, 135, 150])
    global_states = ring(global_angles)
    global_readout = fit(global_states, global_angles)
    global_wrapped_readout = fit(global_states, global_angles % 360)
    local_readout = fit(ring(local_angles), local_angles)
    circular_readout = fit(global_states, global_states)
    states = ring(np.array([120, 130 if changed else 120]))
    start, edited = states
    delta = edited - start
    before, after = design(states) @ circular_readout
    return {
        "Hidden-state edit length (activation units)": float(np.linalg.norm(delta)),
        "Global readout change (degrees)": float(delta @ global_readout[1:]),
        "Global readout, 0–360 targets (degrees)": float(delta @ global_wrapped_readout[1:]),
        "Local readout change (degrees)": float(delta @ local_readout[1:]),
        "Fitted circular readout change (degrees)": change(before, after),
        "Signed angular change (degrees)": change(start, edited),
    }


CASES = {
    "W11": Case(
        prompt=(
            "A two-coordinate hidden row (3, 2) has a readout with weights (1, −2). First "
            "calculate the logit, then repeat when you keep only the coordinate with the "
            "largest absolute hidden activation. Rotate both rows by 45° clockwise, mapping "
            "(x, y) to (x + y, y − x)/√2. Which logit do you expect to stay identical, and will the "
            "pruned logit keep its sign?"
        ),
        baseline="Original hidden basis",
        intervention="Hidden and readout rows rotated together",
        measure=prune_in_a_rotated_basis,
        explanation=(
            "The original dense logit is 3 − 4 = −1, and retaining only the first coordinate "
            "gives +3. The rotated rows are (5, −1)/√2 and (−1, −3)/√2. Their dot product "
            "is still −1, but keeping only the largest hidden coordinate gives −2.5. The "
            "linear maps on either side of the hidden vector compensate for the rotation. "
            "The coordinate pruning rule depends on the basis. A rotation across an "
            "elementwise nonlinearity need not preserve the dense function either."
        ),
        transfer=(
            "Replace the 45° rotation with the 90° rotation that sends (h₁, h₂) to (h₂, −h₁). "
            "Does the top-1 logit still differ from the original top-1 result?"
        ),
        solution=(
            "No. The hidden row becomes (2, −3) and the weights (−2, −1). The second hidden "
            "coordinate now survives, and its contribution is (−3)(−1) = +3. A signed "
            "permutation moves the coordinates and their weights together."
        ),
    ),
    "W12": Case(
        prompt=(
            "Two binary features fire on 25% of examples each. Encode them as (1, 0) and "
            "(−1, 0), sum their vectors when both fire, then decode with each vector's "
            "dot product clipped below at zero. A squared miss on the second feature costs "
            "four times a miss on the first. If you change the data from mutually exclusive "
            "features to perfect co-occurrence without changing their individual rates, "
            "what happens to expected reconstruction cost, and would separate orthogonal axes fail too?"
        ),
        baseline="Features fire separately",
        intervention="Features always fire together when active",
        measure=collide_antipodal_features,
        explanation=(
            "One active feature decodes perfectly. When both fire, their signal sums to zero "
            "and the decoder misses both, at cost 1 + 4 = 5. The co-occurrence rate becomes "
            "25%, giving expected cost 1.25. Rotating both encoding vectors together gives "
            "the same cancellation and leaves their cosine at −1. Two separate axes cost "
            "zero here because the toy has room for both. In narrower learned codes, adding "
            "an axis may mean giving up capacity for another feature."
        ),
        transfer=(
            "On one new example the first feature fires with value 1 and the second with value 0.5. "
            "What does the antipodal decoder return, and what is the weighted error on this example? "
            "(In code, send the new row through the encoder on its own. The four probabilities "
            "belong to the four rows above.)"
        ),
        solution=(
            "The sum is (0.5, 0). The raw dot products are 0.5 and −0.5, so the clipped "
            "outputs are (0.5, 0). The cost is (1 − 0.5)² + 4(0.5 − 0)² = 1.25 on this example. "
            "The features interfere even when their amplitudes differ."
        ),
    ),
    "W13": Case(
        prompt=(
            "Four training families have a rule coordinate (−1, −1, 1, 1) and supervised "
            "scores (−1.5, −0.5, 1.5, 0.5). Held-out families have rule coordinates (−2, −1, 1, 2) "
            "and scores equal to those coordinates. Fit ridge regression with penalty 0.25 "
            "times squared weight length, using a sum of squared training errors. Widen "
            "the input by giving each training family its own extra coordinate with value 2. "
            "These coordinates are zero in all held-out families. Will the wider fit "
            "lower both mean squared errors, and what would happen to training curvature?"
        ),
        baseline="One rule coordinate",
        intervention="Rule plus four family coordinates",
        measure=fit_family_lookup,
        explanation=(
            "The narrow fit puts weight 16/17 on the rule. The wider fit can pay for smaller "
            "weights on several family coordinates, and its rule weight falls to 16/33. "
            "Training mean squared error falls from about 0.2535 to 0.0018. On new families "
            "the lookup coordinates are all zero and error rises from about 0.0087 to 0.6635. "
            "The largest curvature of the training mean squared error rises from 2 to 4, "
            "because each added coordinate contributes 4 to the corresponding diagonal of "
            "the example Gram matrix. This is one fixed sample and one penalty. Curvature "
            "describes sensitivity of this fit's training loss."
        ),
        transfer=(
            "Suppose you take more views of the same four families and randomly split views "
            "across training and test. Could a good wider fit on those test views establish "
            "that the widened readout transfers to new families?"
        ),
        solution=(
            "The identity coordinates can be active on both sides of that split. If scores "
            "are stable within a family, looking up those coordinates can succeed without "
            "using the rule. To measure transfer, hold out whole families so a matching "
            "training coordinate is never available."
        ),
    ),
    "W14": Case(
        prompt=(
            "For a set of fixed facts and balanced false foils, put label y = ±1 in a toy "
            "state (y + c, y − c), where c is a prompt template offset. Fit a single-coordinate "
            "reader and a two-coordinate reader on the four combinations of y and offsets ±0.5. "
            "On a new template with c = 2 rather than c = 0.5, which reader keeps its accuracy? "
            "Then subtract the unlabeled mean of the balanced test pair's first-coordinate "
            "scores. Will the original one-coordinate weights now separate the labels again?"
        ),
        baseline="Evaluation offset +0.5",
        intervention="Evaluation offset +2",
        measure=read_fact_across_templates,
        explanation=(
            "The single-coordinate fit learns weight 0.8. The first coordinate is "
            "−0.5 for the negative label at c = 0.5, but +1 at c = 2. That changes a correct "
            "margin of +0.4 to a wrong margin of −0.8 and cuts accuracy from 100% to 50%. "
            "The two one-coordinate scores still differ by 1.6. Setting their threshold to "
            "their unlabeled mean restores 100% accuracy on this balanced pair. The "
            "two-coordinate fit averages the coordinates, cancelling the offset exactly "
            "and keeping every signed margin at 1 without calibrating on the test pair."
        ),
        transfer=(
            "Try a template with c = −3, holding the underlying facts fixed. Which label "
            "does the frozen single-coordinate reader now miss? What changes if you recenter?"
        ),
        solution=(
            "The positive label is missed because 1 − 3 = −2, with a signed score of −1.6. "
            "The two-coordinate average still equals y. Centering the one-coordinate scores "
            "again leaves the balanced pair on opposite sides of its threshold. The error "
            "pattern can move between labels when a template offset changes sign."
        ),
    ),
    "W15": Case(
        prompt=(
            "A toy hidden state traces the unit circle. Use the same four global states to "
            "fit two scalar angle readers. One uses targets −180°, −90°, 0° and 90°. The "
            "other uses the equivalent numbers 180°, 270°, 0° and 90°. Compare with a scalar "
            "reader trained nearby and a global reader fitted to cosine and sine targets. "
            "What direction will each reader report when you rotate 120° forward by 10°?"
        ),
        baseline="Leave the hidden state at 120°",
        intervention="Rotate the hidden state forward by 10°",
        measure=edit_on_a_ring,
        explanation=(
            "The global fit with signed targets reports −21.8°. Writing the same targets "
            "in [0°, 360°) reverses the report to +21.8°. The physical edit has not changed. "
            "The local scalar fit reports +10.3°. Fitting cosine and sine targets gives "
            "+10° when you compare the predicted directions, matching the true edit. Those "
            "two targets are invariant to full turns, and this toy already places them "
            "in a linearly readable plane."
        ),
        transfer=(
            "Apply the same +10° rotation at 175°. If angles are written in [−180°, 180°), "
            "what is the change obtained by ordinary subtraction, and what is the signed "
            "shortest movement on the circle?"
        ),
        solution=(
            "The endpoint is displayed as −175°, so ordinary subtraction gives −350°. "
            "On the circle the state moved forward by 10°. Use the signed circular "
            "difference before deciding an angle reader predicted the wrong direction."
        ),
    ),
}
