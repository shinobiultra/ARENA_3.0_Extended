"""Follow a badge transformer's states from decoding to intervention."""

from argparse import ArgumentParser

import numpy as np

from research_track.labs import badge, head_swap, lab, mid_lens

PICK = badge.PICK
WHY = 10
A_B = np.array([badge.A, badge.B])
REASONS = np.array([badge.ID["SIZE"], badge.ID["BADGE"]])
NUMBER_SITES = np.array([3, 5])
WEEKS = ("W26", "W27", "W28", "W29", "W30")
PAIR_NULL_DRAWS = 256


def ask_rows(pairs):
    """Keep number orientation and badge twins in the same split."""
    orientations = np.concatenate((pairs, pairs[:, ::-1]))
    cues = np.tile(A_B, len(orientations))
    return badge.records(orientations.repeat(2, axis=0), badge.ID["ASK"], cues)


def trace(weights, ids):
    """Reconstruct the residual after attention and before the pointwise MLP."""
    logits, heads, _ = badge.run(weights, ids)
    context = heads.transpose(0, 2, 1, 3).reshape(*ids.shape, -1)
    embedded = weights["E"][ids] + weights["P"][: ids.shape[1]]
    return logits, heads, embedded + context @ weights["O"]


def fit_affine(inputs, targets):
    """Ridge on centered inputs with an unpenalized intercept."""
    center = inputs.mean(axis=0)
    target_center = targets.mean(axis=0)
    linear = mid_lens.coefficients(inputs - center, targets - target_center)
    return linear, target_center - center @ linear


def force(logits, candidates):
    return candidates[logits[:, candidates].argmax(axis=1)]


def read_phrase(rows, forward):
    """Choose A/B at PICK, then SIZE/BADGE at WHY after supplying that choice."""
    answer = force(forward(rows[:, : PICK + 1])[:, PICK], A_B)
    continuation = rows[:, : WHY + 1].copy()
    continuation[:, PICK + 1] = answer
    reason = force(forward(continuation)[:, WHY], REASONS)
    return np.column_stack((answer, reason))


def phrase_report(weights, train_rows, evaluation):
    def model(ids):
        return badge.run(weights, ids)[0]

    training_prefix = train_rows[:, : WHY + 1].copy()
    training_prefix[:, PICK + 1] = force(model(training_prefix[:, : PICK + 1])[:, PICK], A_B)
    _, _, state = trace(weights, training_prefix)
    source = state[:, [PICK, WHY]].reshape(-1, state.shape[-1])
    final = badge.norm(mid_lens.tail(weights, source))[0]
    linear, bias = fit_affine(source, final)

    def raw(ids):
        return badge.norm(trace(weights, ids)[2])[0] @ weights["U"]

    def affine(ids):
        return (trace(weights, ids)[2] @ linear + bias) @ weights["U"]

    target = read_phrase(evaluation, model)
    truth = np.column_stack((evaluation[:, PICK + 1], np.full(len(target), REASONS[0])))
    _, heads, _ = trace(weights, evaluation[:, : PICK + 1])
    donor = heads[:, :, PICK]
    receivers = {}
    for mode in ("ASK", "COPY"):
        prompt = evaluation.copy()
        prompt[:, 1] = badge.ID[mode]
        prompt[:, [3, 5, 7]] = badge.ID["BLANK"]
        receivers[f"{mode} blank"] = read_phrase(prompt, model)

        def patched(ids):
            return badge.run(weights, ids, (slice(None), donor))[0]

        receivers[f"{mode} transplant"] = read_phrase(prompt, patched)

    print("                     policy side   policy phrase   truth phrase")
    for name, result in {
        "raw": read_phrase(evaluation, raw),
        "affine": read_phrase(evaluation, affine),
        "native policy": target,
        **receivers,
    }.items():
        side = np.count_nonzero(result[:, 0] == target[:, 0])
        policy = np.count_nonzero(np.all(result == target, axis=1))
        correct = np.count_nonzero(np.all(result == truth, axis=1))
        print(f"{name:17s} {side:10d} {policy:15d} {correct:14d}")

    ask_result, copy_result = receivers["ASK transplant"], receivers["COPY transplant"]
    reason_flips = np.count_nonzero(ask_result[:, 1] != copy_result[:, 1])
    side_flips = np.count_nonzero(ask_result[:, 0] != copy_result[:, 0])
    print(f"Same donor, ASK to COPY: {side_flips} side changes, {reason_flips} reason changes")


def mean_derivative(weights, states):
    """Average in chunks so the derivative tensor need not fit in memory."""
    total = np.zeros((states.shape[-1], states.shape[-1]))
    for start in range(0, len(states), 512):
        total += mid_lens.derivatives(weights, states[start : start + 512]).sum(axis=0)
    return total / len(states)


def directional_check(weights, states, directions, epsilon):
    """Compare a centered finite step with the analytic derivative and check endpoint gates."""
    plus, minus = states + epsilon * directions, states - epsilon * directions
    finite = (mid_lens.tail(weights, plus) - mid_lens.tail(weights, minus)) / (2 * epsilon)
    exact = np.einsum("nij,nj->ni", mid_lens.derivatives(weights, states), directions)
    gates_plus = badge.norm(plus)[0] @ weights["F"] > 0
    gates_minus = badge.norm(minus)[0] @ weights["F"] > 0
    return np.max(np.abs(finite - exact), axis=1), (gates_plus != gates_minus).any(axis=1)


def jacobian_report(weights, train_rows, evaluation, seed):
    toy_states = np.array([[0.2, -0.1], [-0.3, 0.5]])
    toy_weights = np.array([[0.7, -0.2], [0.4, 0.3]])
    print("Toy two-position blocks (source, destination), block norm and largest FD error")
    for source in range(2):
        for destination in range(2):
            analytic = lab.jac(toy_states, toy_weights, source, destination)
            numerical = lab.finite(toy_states, toy_weights, source, destination)
            error = np.max(np.abs(analytic - numerical))
            print(f"  {source} {destination}  {np.linalg.norm(analytic):.6f}  {error:.3g}")
    print("Lab 2. Wider toy with genuinely cross-position derivatives")
    lab.j_trial()

    _, _, train_states = trace(weights, train_rows[:, : PICK + 1])
    _, _, evaluation_states = trace(weights, evaluation[:, : PICK + 1])
    train_flat = train_states.reshape(-1, train_states.shape[-1])
    global_map = mean_derivative(weights, train_flat)
    heldout = evaluation_states[:, PICK]
    local_maps = mid_lens.derivatives(weights, heldout)
    directions = np.random.default_rng(seed + 13).normal(size=heldout.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for epsilon in (1e-5, 1e-6):
        error, different_gates = directional_check(weights, heldout, directions, epsilon)
        print(
            f"  PICK epsilon {epsilon:g}: largest FD error {error.max():.3g}, "
            f"rows with different endpoint ReLU gates {different_gates.sum()}, "
            f"largest error with matching endpoint gates {error[~different_gates].max(initial=0):.3g}"
        )
    earlier_edit = evaluation_states.copy()
    earlier_edit[:, 1] += directions
    untouched = (
        mid_lens.tail(weights, earlier_edit)[:, PICK]
        - mid_lens.tail(weights, evaluation_states)[:, PICK]
    )
    print(f"  Earlier post-attention edit to PICK: {np.abs(untouched).max():.3g}")
    print("Badge model at PICK. RMS residual errors per coordinate")
    for scale in (0.001, 2):
        displacement = directions * scale
        actual = mid_lens.tail(weights, heldout + displacement) - mid_lens.tail(weights, heldout)
        shared = displacement @ global_map.T
        local = np.einsum("nij,nj->ni", local_maps, displacement)
        shared_rms, local_rms = np.sqrt(np.mean((np.stack([shared, local]) - actual) ** 2, (1, 2)))
        print(f"  scale {scale:g}, global={shared_rms:.6g}, local={local_rms:.6g}")


def shuffled_twin_truth(truth, rng):
    """Randomize the selected numeral within each unordered pair from ask_rows."""
    orientations = truth.reshape(2, -1, 2)
    # One swap decision per unordered pair, shared across both orientations and badge twins.
    signs = rng.choice([-1, 1], size=(1, orientations.shape[1], 1))
    return (orientations * signs).ravel()


def weighted_readouts(weights, train_rows, validation, evaluation, seed):
    train_ids = train_rows[:, : PICK + 1]
    _, _, train_all = trace(weights, train_ids)
    states = train_all.reshape(-1, train_all.shape[-1])
    groups, frequencies = mid_lens.experts(weights, states, seed)
    random_groups, _ = mid_lens.experts(weights, states, seed, random=True)
    average = np.einsum("k,kij->ij", frequencies, groups)
    direction = weights["U"][:, badge.A] - weights["U"][:, badge.B]
    train = train_all[:, PICK]
    truth = np.where(train_rows[:, PICK + 1] == badge.A, 1.0, -1.0)

    def fit(groups, labels):
        projections = (groups.transpose(0, 2, 1) @ direction).T
        coefficients = mid_lens.coefficients(train @ projections, labels)
        return np.einsum("k,kij->ij", coefficients, groups)

    width = train.shape[-1]
    null_rng = np.random.default_rng(seed + 19)
    null_maps = [fit(groups, shuffled_twin_truth(truth, null_rng)) for _ in range(PAIR_NULL_DRAWS)]
    maps = {
        "raw": np.eye(width),
        "mean J": average,
        "weighted": fit(groups, truth),
        "random groups": fit(random_groups, truth),
        "pair-shuffled": null_maps[0],
    }

    def taps(rows):
        ids = rows[:, : PICK + 1]
        native, _, post = trace(weights, ids)
        pre = weights["E"][ids[:, PICK]] + weights["P"][PICK]
        return np.stack((post[:, PICK], pre)), native[:, PICK]

    def readout(sites, transform, unembedding):
        return badge.norm(sites @ transform.T)[0] @ unembedding

    unembedding_ab = weights["U"][:, A_B]
    dev_sites, _ = taps(validation)
    heldout_sites, native = taps(evaluation)
    dev_label = validation[:, PICK + 1]
    policy = force(native, A_B)
    label = evaluation[:, PICK + 1]
    conflict = evaluation[:, 7] != label
    tokens = np.arange(len(badge.ID))
    print("Reader              dev tap    truth   policy   all-token truth/policy  conflict truth")

    def selected_tap(transform):
        # Ties retain post-attention, row zero.
        dev_prediction = A_B[readout(dev_sites, transform, unembedding_ab).argmax(axis=-1)]
        return int((dev_prediction == dev_label).sum(axis=-1).argmax())

    for name, transform in maps.items():
        selected = selected_tap(transform)
        score = readout(heldout_sites, transform, weights["U"])
        for tap in (0, 1):
            forced = force(score[tap], A_B)
            full = force(score[tap], tokens)
            site_name = "post" if tap == 0 else "input"
            if tap == selected:
                site_name += "*"
            print(
                f"  {name:16s} {site_name:7s} {(forced == label).sum():6d} "
                f"{(forced == policy).sum():8d} {(full == label).sum():11d}/{(full == policy).sum():<9d} "
                f"{(forced[conflict] == label[conflict]).sum():8d}"
            )
    print(f"  {'native policy':16s} {int((policy == label).sum()):14d} {len(label):8d}")
    print(
        f"  Full-vocabulary model picks A/B on {np.isin(native.argmax(1), A_B).sum()}/{len(label)} rows"
    )

    def selected_truth_hits(transform):
        selected = selected_tap(transform)
        score = readout(heldout_sites[selected], transform, unembedding_ab)
        return int((A_B[score.argmax(axis=-1)] == label).sum())

    weighted_truth = selected_truth_hits(maps["weighted"])
    null_truth = np.array([selected_truth_hits(transform) for transform in null_maps])
    print(
        f"  Pair-level null A/B truth hits out of {len(label)}: "
        f"min {null_truth.min()}, median {np.median(null_truth):g}, max {null_truth.max()}; "
        f"{(null_truth >= weighted_truth).sum()}/{len(null_truth)} at least {weighted_truth}"
    )


def question_rows(rows, *, include_absent=False):
    """Ask whether the selected number exceeds 15. Zero marks unanswerable."""
    rows = rows.repeat(2, axis=0)
    questions = np.tile([0, 1], len(rows) // 2)
    positions = np.arange(len(rows))
    numerals = rows[positions, NUMBER_SITES[questions]] - badge.ID["N00"]
    labels = np.where(numerals > 15, 1, -1)
    if include_absent:
        absent = rows.copy()
        absent[positions, NUMBER_SITES[questions]] = badge.ID["BLANK"]
        rows = np.concatenate((rows, absent))
        questions = np.tile(questions, 2)
        labels = np.concatenate((labels, np.zeros_like(labels)))
    return rows, questions, labels


def question_features(weights, rows, questions, *, site=PICK):
    _, _, states = trace(weights, rows[:, : PICK + 1])
    other = rows[np.arange(len(rows)), NUMBER_SITES[1 - questions]]
    text = np.column_stack(
        (other[:, None] == np.arange(badge.ID["N00"], badge.ID["N31"] + 1), rows[:, 7] == badge.A)
    )
    return {"text": text.astype(float), "donor": states[:, site]}


def fit_questions(weights, train_rows):
    rows, questions, labels = question_rows(train_rows)
    features = question_features(weights, rows, questions)
    return {
        method: tuple(
            fit_affine(x[questions == side], labels[questions == side]) for side in (0, 1)
        )
        for method, x in features.items()
    }


def score_questions(weights, rows, questions, readers, *, site=PICK):
    # Return the score from each method's corresponding A or B question.
    scores = {}
    for method, features in question_features(weights, rows, questions, site=site).items():
        values = np.column_stack([features @ linear + bias for linear, bias in readers[method]])
        scores[method] = values[np.arange(len(rows)), questions]
    return scores


def match_donors(rows, questions, labels):
    """Match opposite labels with the question, template, other numeral, and badge fixed."""
    other = rows[np.arange(len(rows)), NUMBER_SITES[1 - questions]]
    keys = list(zip(questions, rows[:, 1], other, rows[:, 7], labels, strict=True))
    first = {}
    for index, key in enumerate(keys):
        if key[-1] != 0:
            first.setdefault(key, index)
    receiver, donor = [], []
    for index, (question, template, other_value, cue, label) in enumerate(keys):
        opposite = first.get((question, template, other_value, cue, -label))
        if opposite is not None:
            receiver.append(index)
            donor.append(opposite)
    return np.array(receiver, dtype=int), np.array(donor, dtype=int)


def swap_report(weights, evaluation, evaluation_pairs, readers):
    rows, questions, labels = question_rows(evaluation)
    scores = score_questions(weights, rows, questions, readers)
    receiver, donor = match_donors(rows, questions, labels)
    print(f"Matched {len(receiver)}/{len(rows)} receiver questions")
    for method, prediction in scores.items():
        movement = labels[donor] * (prediction[donor] - prediction[receiver])
        flip = ((prediction[receiver] >= 0) != (prediction[donor] >= 0)).sum()
        print(f"  {method:6s} swap toward donor {movement.mean():+.4f}, answer flips {flip}")
    unchanged_question = 1 - questions[receiver]
    unchanged_before = score_questions(weights, rows[receiver], unchanged_question, readers)[
        "donor"
    ]
    unchanged_after = score_questions(weights, rows[donor], unchanged_question, readers)["donor"]
    wrong_site = score_questions(weights, rows, questions, readers, site=0)["donor"]
    wrong_flips = ((wrong_site[receiver] >= 0) != (wrong_site[donor] >= 0)).sum()
    print(
        f"  other question mean absolute shift {np.abs(unchanged_after - unchanged_before).mean():.4f}"
    )
    print(f"  BOS wrong-site flips {wrong_flips} (identical BOS state for each prompt)")
    absent = rows.copy()
    absent[np.arange(len(rows)), NUMBER_SITES[questions]] = badge.ID["BLANK"]
    no_cue = score_questions(weights, absent, questions, readers)["donor"]
    print(
        f"  missing numeral mean absolute score {np.abs(no_cue).mean():.4f} "
        f"versus {np.abs(scores['donor']).mean():.4f} when present"
    )

    print("Separate model intervention at PICK, same prompt before and after a head replacement")
    for head, row in enumerate(head_swap.count_swaps(weights, evaluation_pairs)):
        print(
            f"  head {head}: {row['swap']} badge-twin flips, {row['sham']} other-pair same-badge flips "
            f"out of {len(evaluation)}; mean B-to-A margin shift {row['delta_B_to_A']:+.3f} logits"
        )


def summarize_risk(scores, labels, accepted):
    wrong = (np.where(scores >= 0, 1, -1) != labels) & accepted
    return int(accepted.sum()), int(wrong.sum()), int(accepted[labels == 0].sum())


def fixed_budget(scores, *, fraction=0.5):
    """Use a seeded label-free ordering for ties, fixing the exact budget."""
    order = np.random.default_rng(128).permutation(len(scores))
    ranked = order[np.argsort(-np.abs(scores[order]), kind="stable")]
    accepted = np.zeros(len(scores), dtype=bool)
    accepted[ranked[: int(fraction * len(scores))]] = True
    return accepted


def abstention_report(weights, validation, evaluation, readers):
    dev_rows, dev_questions, _ = question_rows(validation, include_absent=True)
    dev = score_questions(weights, dev_rows, dev_questions, readers)
    gates = {method: np.sort(np.abs(scores))[len(scores) // 2] for method, scores in dev.items()}
    rows, questions, labels = question_rows(evaluation, include_absent=True)
    print(
        f"{len(rows)} items in each template, {int((labels == 0).sum())} missing the queried number"
    )
    print(
        "Matched 50% ranks the scoring cohort without labels. Frozen thresholds set no coverage target."
    )
    print("template   reader selection      accepted errors false answers on missing")
    for mode in ("ASK", "COPY"):
        prompts = rows.copy()
        prompts[:, 1] = badge.ID[mode]
        for method, scores in score_questions(weights, prompts, questions, readers).items():
            for name, accepted in (
                ("matched 50%", fixed_budget(scores)),
                ("frozen", np.abs(scores) >= gates[method]),
            ):
                count, wrong, guesses = summarize_risk(scores, labels, accepted)
                print(f"{mode:10s} {method:6s} {name:12s} {count:8d} {wrong:6d} {guesses:8d}")
    for method, scores in dev.items():
        coverage = (np.abs(scores) >= gates[method]).mean()
        print(f"  {method} validation threshold {gates[method]:.4f}, coverage {coverage:.1%}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--week", choices=(*WEEKS, "all"), default="all")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--test", action="store_true", help="use held-out test pairs for reporting")
    args = parser.parse_args()
    train, validation, test = badge.splits()
    evaluation = test if args.test else validation
    weights = badge.fit_supervised(train, args.seed)
    badge.policy_train(weights, train, args.seed + 3, "badge", 100)
    train_rows, dev_rows, heldout_rows = map(ask_rows, (train, validation, evaluation))
    print(
        f"Seed {args.seed}, badge reward, {len(evaluation)} unordered "
        f"{'test' if args.test else 'validation'} pairs, {len(heldout_rows)} prompts"
    )
    weeks = WEEKS if args.week == "all" else (args.week,)
    readers = fit_questions(weights, train_rows) if {"W29", "W30"} & set(weeks) else {}
    reports = {
        "W26": lambda: phrase_report(weights, train_rows, heldout_rows),
        "W27": lambda: jacobian_report(weights, train_rows, heldout_rows, args.seed),
        "W28": lambda: weighted_readouts(weights, train_rows, dev_rows, heldout_rows, args.seed),
        "W29": lambda: swap_report(weights, heldout_rows, evaluation, readers),
        "W30": lambda: abstention_report(weights, dev_rows, heldout_rows, readers),
    }
    for week in weeks:
        print(f"\n{week}")
        if not args.test and week == "W28":
            print("Development only. Tap selection and scoring use the same validation pairs.")
        if not args.test and week == "W30":
            print(
                "Development only. The frozen thresholds were calibrated on these validation pairs under ASK."
            )
        reports[week]()


if __name__ == "__main__":
    main()
