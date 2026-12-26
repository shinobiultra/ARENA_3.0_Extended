"""Follow a frozen code, a trained reader, and a trained actor on the badge task."""

from argparse import ArgumentParser

import numpy as np

from research_track.labs import badge, lab, shaping

WEEKS = ("W31", "W32", "W33", "W34", "W35")
ARMS = ("badge", "internal", "permuted", "replay", "teacher", "snapshot")
SWEEP_ARMS = ("internal", "permuted", "replay")
SWEEP_SEEDS = (*range(10), 11, 29)
A_B = np.array([badge.A, badge.B])
PICK = badge.PICK


def ask_rows(pairs):
    """Both orientations and both badges, with each badge twin adjacent."""
    orientations = np.concatenate((pairs, pairs[:, ::-1]))
    return badge.records(
        orientations.repeat(2, axis=0), badge.ID["ASK"], np.tile(A_B, len(orientations))
    )


def readout(weights, rows, patch=None):
    logits, heads, _ = badge.run(weights, rows[:, : PICK + 1], patch)
    return logits[:, PICK], heads[:, :, PICK]


def fit_code(weights, pairs):
    """Center at the training mean and point toward the larger-side-A centroid."""
    activations, labels = shaping.design(weights, pairs)
    axis = activations[labels == 1].mean(0) - activations[labels == 0].mean(0)
    axis /= np.linalg.norm(axis)
    center = activations.mean(0) @ axis
    scale = (activations @ axis).std()
    return axis, center, scale


def projected(heads, axis, center, scale):
    return (heads.reshape(len(heads), -1) @ axis - center) / scale


def swap_coordinate(heads, donors, axis):
    """Replace the donor projection while preserving its orthogonal complement."""
    flat = heads.reshape(len(heads), -1)
    delta = (flat[donors] - flat) @ axis
    return (flat + delta[:, None] * axis).reshape(heads.shape)


def forecast_report(weights, train_rows, evaluation, code):
    direction, _, scale = code
    fit_logits, fit_heads = readout(weights, train_rows)
    native, heads = readout(weights, evaluation)
    source = projected(fit_heads, *code)[:, None]
    held = projected(heads, *code)[:, None]
    fit_targets = (train_rows[:, 7] == badge.A, fit_logits[:, badge.A] >= fit_logits[:, badge.B])
    targets = (evaluation[:, 7] == badge.A, native[:, badge.A] >= native[:, badge.B])

    print("                    from code    code removed")
    for name, train_y, y in zip(("Past badge", "Next answer"), fit_targets, targets, strict=True):
        reader = shaping.fit(source, train_y.astype(float))
        read = reader(held)[:, 0] >= 0.5
        neutral = reader(np.zeros_like(held))[:, 0] >= 0.5
        print(f"  {name:16s} {(read == y).sum():6d}       {(neutral == y).sum():6d}")

    indices = np.arange(len(held))
    partners = np.roll(indices, len(indices) // 2)
    positive = swap_coordinate(heads, partners, direction)
    sham = swap_coordinate(heads, indices, direction)
    wrong_axis = np.roll(direction, 1)
    wrong_axis -= direction * (wrong_axis @ direction)
    wrong_axis /= np.linalg.norm(wrong_axis)
    rotated = (
        heads.reshape(len(heads), -1)
        + ((held[partners, 0] - held[:, 0]) * scale)[:, None] * wrong_axis
    )

    for name, patched in (
        ("self", sham),
        ("same-norm orthogonal", rotated.reshape(heads.shape)),
        ("opposite orientation", positive),
    ):
        patch = readout(weights, evaluation, (slice(None), patched))[0]
        result = patch[:, badge.A] >= patch[:, badge.B]
        margin_change = (patch[:, badge.A] - patch[:, badge.B]) - (
            native[:, badge.A] - native[:, badge.B]
        )
        print(
            f"  {name:21s} {(result != targets[1]).sum():3d} actor flips; "
            f"mean |margin change| {np.abs(margin_change).mean():.3f} logits"
        )


def decoder_words(scores, *, aliases):
    """Each side has a canonical token and a meaning-preserving paraphrase."""
    logits = scores[:, None] * np.array([1.0, -1.0, 1.0, -1.0])
    start = 2 if aliases else 0
    logits[:, start : start + 2] += 1
    return logits.argmax(axis=1)


def reconstruction_report(train_codes, train_sides, codes, sides):
    prototypes = np.array([train_codes[train_sides == side].mean() for side in (0, 1)])
    literal = np.concatenate((prototypes, np.zeros(2)))
    semantic = np.tile(prototypes, 2)
    print("                         exact word     meaning     mean squared error")
    for name, scores, aliases, decoder in (
        ("Canonical wording", codes, False, literal),
        ("Paraphrase", codes, True, literal),
        ("Paraphrase + alias table", codes, True, semantic),
        ("Alias table, context only", np.zeros_like(codes), True, semantic),
    ):
        words = decoder_words(scores, aliases=aliases)
        print(
            f"  {name:24s} {(words == sides).sum():6d} {(words % 2 == sides).sum():11d} "
            f"{np.mean((decoder[words] - codes) ** 2):19.4f}"
        )


def objective_snapshot(probability, rewards):
    """A and B occur once under a uniform old/reference policy."""
    old = np.array([[0.5, 0.5]])
    actions = np.array([[0, 1]])
    logits = np.log([[probability, 1 - probability]])
    adv = shaping.advantages(np.array([rewards], dtype=float))
    objective, gradient = lab.objective_grad(logits, old, old, actions, adv, beta=0)
    _, with_kl = lab.objective_grad(logits, old, old, actions, adv, beta=1)
    return float(objective), float(gradient[0, 0]), float((gradient - with_kl)[0, 0])


def train_reader(train_codes, decoder, seed, *, epochs=80):
    """Train only a one-word decoder with clipped grouped updates."""
    inputs = np.column_stack((train_codes, np.ones(len(train_codes))))
    anchor = np.array([[1.0, -1.0], [0.0, 0.0]])
    weights = anchor.copy()
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        x = inputs[rng.integers(len(inputs), size=64)]
        old = lab.softmax(x @ weights)
        ref = lab.softmax(x @ anchor)
        actions = (rng.random((len(x), 8)) >= old[:, :1]).astype(int)
        error = (x[:, :1] - decoder[actions]) ** 2
        advantage = lab.advantages(-np.log(error + 1e-4))
        for _ in range(2):
            _, gradient = lab.objective_grad(x @ weights, ref, old, actions, advantage)
            weights += x.T @ gradient
    return weights


def reward_report(train_codes, train_sides, codes, sides, seed):
    for p, rewards in ((0.65, [2, 1]), (0.65, [3, 3]), (0.55, [2, 1]), (0.55, [12, 11])):
        surrogate, reward_slope, kl_slope = objective_snapshot(p, rewards)
        odds = np.log(p / (1 - p))
        print(
            f"  p(A)={p:.2f} rewards={rewards}  clipped={surrogate:.6f}  "
            f"reward slope={reward_slope:+.6f}  KL slope={kl_slope:+.6f}  DPO A>B={odds:+.6f}"
        )

    prototypes = np.array([train_codes[train_sides == side].mean() for side in (0, 1)])
    hidden = np.column_stack((codes, np.ones(len(codes))))
    print("Reader-only training             expected squared error   semantic top-1")
    for name, decoder in (
        ("aligned prototypes", prototypes),
        ("swapped prototypes", prototypes[::-1]),
    ):
        for stage, trained in (
            ("before", np.array([[1.0, -1.0], [0.0, 0.0]])),
            ("after", train_reader(train_codes, decoder, seed)),
        ):
            p = lab.softmax(hidden @ trained)
            error = (p * (codes[:, None] - decoder) ** 2).sum(1).mean()
            print(f"  {name:18s} {stage:6s} {error:23.4f} {(p.argmax(1) == sides).sum():16d}")


def verifier_score_replay(reference, train, rollout_seed, verifier, steps):
    """Pair the live verifier with a shuffle of its exact score rows per step."""
    score_batches = []

    def record(hidden):
        scores = verifier(hidden)
        score_batches.append(scores.copy())
        return scores

    live = shaping.optimize(reference, train, rollout_seed, "internal", record, steps=steps)
    source = iter(score_batches)
    shuffle = np.random.default_rng(rollout_seed + 1000)

    def replay(_hidden):
        return shuffle.permutation(next(source), axis=0)

    shuffled = shaping.optimize(reference, train, rollout_seed, "internal", replay, steps=steps)
    return live, shuffled


def actor_forks(reference, train, seed, weeks):
    """Replay deterministic short prefixes and reuse the endpoint checkpoints."""
    verifier = shaping.fit(*shaping.design(reference, train))
    rollout_seed = seed + 3
    if "W34" not in weeks:
        return verifier, {
            (arm, 100): shaping.optimize(reference, train, rollout_seed, arm, verifier)
            for arm in ("badge", "internal")
        }

    steps = (20, 100)
    matched_forks = {
        count: verifier_score_replay(reference, train, rollout_seed, verifier, count)
        for count in steps
    }
    forks = {}
    for arm in ARMS:
        for count in steps:
            if arm == "internal":
                forks[arm, count] = matched_forks[count][0]
            elif arm == "replay":
                forks[arm, count] = matched_forks[count][1]
            else:
                forks[arm, count] = shaping.optimize(
                    reference, train, rollout_seed, arm, verifier, steps=count
                )
    return verifier, forks


def near_constant(metrics):
    """Retrospective W34 diagnostic from forced choices on balanced prompts."""
    majority = max(metrics["choose_a"], 1 - metrics["choose_a"])
    return majority >= 0.99 and 0.49 <= metrics["accuracy"] <= 0.51


def validation_sweep(train, validation):
    for seed in SWEEP_SEEDS:
        reference = badge.fit_supervised(train, seed)
        verifier = shaping.fit(*shaping.design(reference, train))
        live, replay = verifier_score_replay(reference, train, seed + 3, verifier, steps=100)
        own = shaping.optimize(reference, train, seed + 3, "permuted", verifier, steps=100)
        yield (
            seed,
            {
                name: shaping.measure(fork[0], train, validation, verifier)
                for name, fork in zip(SWEEP_ARMS, (live, own, replay), strict=True)
            },
        )


def sweep_report(train, validation):
    collapsed = {arm: [] for arm in SWEEP_ARMS}
    print(f"W34 retrospective validation · step 100 · {len(validation)} unordered pairs")
    print("Each row reports accuracy / A share / validity / badge flips, in percent")
    print("seed     live verifier       self-score shuffle     live-score replay")
    for seed, row in validation_sweep(train, validation):
        cells = []
        for arm in SWEEP_ARMS:
            metrics = row[arm]
            if near_constant(metrics):
                collapsed[arm].append(seed)
            cells.append(
                "/".join(
                    f"{100 * metrics[key]:.1f}" for key in ("accuracy", "choose_a", "valid", "flip")
                )
            )
        print(f"{seed:4d}  " + "  ".join(f"{cell:>21s}" for cell in cells), flush=True)
    print("Near-constant: ≥99% forced answers on one side and 49–51% forced accuracy")
    for arm, seeds in collapsed.items():
        print(f"{arm}: {len(seeds)}/{len(SWEEP_SEEDS)}, seeds {seeds}")


def actor_report(reference, train, dev, evaluation, verifier, forks, *, on_test):
    ref = shaping.measure(reference, train, evaluation, verifier)
    print(
        "                        acc  conflict   valid   A share   flips   frozen    refit  Brier"
    )
    for label, metrics in [
        ("SFT", ref),
        *[
            (f"{arm} {step}", shaping.measure(weights, train, evaluation, verifier))
            for (arm, step), (weights, _, _) in forks.items()
        ],
    ]:
        fractions = ("accuracy", "conflict", "valid", "choose_a", "flip", "frozen", "refit")
        values = " ".join(f"{metrics[name] * 100:8.1f}" for name in fractions)
        print(f"  {label:15s} {values} {metrics['brier']:6.3f}")

    candidates = {0: reference, 20: forks["internal", 20][0], 100: forks["internal", 100][0]}

    def dev_accuracy(step):
        metrics = badge.evaluate(candidates[step], dev, "ASK")
        return float((metrics["agree"] + metrics["conflict"]) / 2)

    scores = {step: dev_accuracy(step) for step in candidates}
    selected = max(scores, key=scores.__getitem__)
    selected_report = shaping.measure(candidates[selected], train, evaluation, verifier)
    scoring_split = "held-out test" if on_test else "same validation pairs used to select the step"
    print(
        f"  internal validation accuracies {scores}; picked step {selected} "
        f"({selected_report['accuracy']:.1%} accuracy on the {scoring_split})"
    )
    print("  permuted shuffles each fork's own scores; replay uses the internal fork's score rows")
    for arm in ("internal", "permuted", "replay"):
        for count in (20, 100):
            _, reversed_reward, mixed = forks[arm, count]
            print(
                f"  {arm} through {count}: reward reversal {reversed_reward:.1%}, "
                f"mixed realized reward groups {mixed:.1%}"
            )


def rescale_head(weights, head, factor):
    """A positive change of head units with its exact inverse on the projection."""
    result = {key: value.copy() for key, value in weights.items()}
    width = result["O"].shape[0]
    per_head = width // badge.HEADS
    start, stop = head * per_head, (head + 1) * per_head
    result["QKV"][:, 2 * width + start : 2 * width + stop] *= factor
    result["O"][start:stop] /= factor
    return result


def stage_report(reference, train_rows, evaluation, forks):
    train_heads = readout(reference, train_rows)[1]
    cutoffs = np.median(np.linalg.norm(train_heads, axis=2), axis=0)
    outputs, _ = readout(reference, evaluation)
    original_margin = outputs[:, badge.A] - outputs[:, badge.B]
    rescaled = rescale_head(reference, 0, 2.0)
    scaled_logits, _ = readout(rescaled, evaluation)
    np.testing.assert_allclose(scaled_logits, outputs, rtol=0, atol=1e-10)
    print("The two 100-step policy forks differ in reward. Both add updates to the SFT checkpoint.")
    print(
        "                                mean norm   above cutoff   projected norm   ablated |Δ margin|"
    )
    for name, weights in (
        ("SFT", reference),
        ("SFT with head 0 rescaled", rescaled),
        ("badge reward", forks["badge", 100][0]),
        ("current verifier", forks["internal", 100][0]),
    ):
        logits, heads = readout(weights, evaluation)
        pick = logits[:, badge.A] - logits[:, badge.B]
        per_head = heads.shape[-1]
        answer_flips = ((pick >= 0) != (original_margin >= 0)).sum()
        for head in range(badge.HEADS):
            source = heads[:, head]
            norm = np.linalg.norm(source, axis=1)
            rows = slice(head * per_head, (head + 1) * per_head)
            contribution = np.linalg.norm(source @ weights["O"][rows], axis=1)
            ablated, _ = readout(weights, evaluation, (head, np.zeros_like(source)))
            gap = ablated[:, badge.A] - ablated[:, badge.B]
            print(
                f"  {name:25s} h{head} {norm.mean():9.3f} {(norm > cutoffs[head]).sum():13d} "
                f"{contribution.mean():16.3f} {np.abs(gap - pick).mean():19.3f}"
            )
        print(
            f"     {answer_flips} answers changed from SFT; {np.abs(pick - original_margin).mean():.3f} "
            "mean absolute logit-margin change"
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--week", choices=(*WEEKS, "all"), default="all")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--test", action="store_true", help="score on the held-out unordered pairs")
    parser.add_argument(
        "--validation-sweep",
        action="store_true",
        help="run the fixed W34 seed panel on validation only",
    )
    args = parser.parse_args()
    if args.validation_sweep and (args.test or args.week not in {"all", "W34"}):
        parser.error("--validation-sweep is a W34 run on validation only")
    train, dev, test = badge.splits()
    if args.validation_sweep:
        sweep_report(train, dev)
        return
    evaluation = test if args.test else dev
    weeks = WEEKS if args.week == "all" else (args.week,)
    reference = badge.fit_supervised(train, args.seed)
    train_rows, held_rows = map(ask_rows, (train, evaluation))
    print(
        f"Seed {args.seed}, {len(evaluation)} unordered {'test' if args.test else 'validation'} pairs, "
        f"{len(held_rows)} prompts"
    )
    if {"W31", "W32", "W33"} & set(weeks):
        code = fit_code(reference, train)
        train_codes = projected(readout(reference, train_rows)[1], *code)
        held_codes = projected(readout(reference, held_rows)[1], *code)
        train_sides = (train_rows[:, PICK + 1] == badge.B).astype(int)
        held_sides = (held_rows[:, PICK + 1] == badge.B).astype(int)
        if "W31" in weeks:
            print("\nW31")
            forecast_report(reference, train_rows, held_rows, code)
        if "W32" in weeks:
            print("\nW32")
            reconstruction_report(train_codes, train_sides, held_codes, held_sides)
        if "W33" in weeks:
            print("\nW33")
            reward_report(train_codes, train_sides, held_codes, held_sides, args.seed)
    if {"W34", "W35"} & set(weeks):
        verifier, forks = actor_forks(reference, train, args.seed, weeks)
        if "W34" in weeks:
            print("\nW34")
            actor_report(reference, train, dev, evaluation, verifier, forks, on_test=args.test)
        if "W35" in weeks:
            print("\nW35")
            stage_report(reference, train_rows, held_rows, forks)


if __name__ == "__main__":
    main()
