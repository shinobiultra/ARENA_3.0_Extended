"""Notebook master for the Exotic Reinforcement Learning companion."""

from textwrap import dedent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Return original lesson cells with either exercise stubs or worked solutions."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError(f"Unknown notebook kind {kind!r}")

    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata))

    def exercise(stub, solution, tests):
        code(stub if kind == "exercises" else solution, "exercise-definition")
        code(tests, "exercise-test")
        if kind == "exercises":
            answer = dedent(solution).strip()
            md(f"<details>\n<summary>Solution</summary>\n\n```python\n{answer}\n```\n\n</details>")

    md("""
    # Exotic Reinforcement Learning · Train a parcel policy

    You have twelve moves to deliver a parcel. A coin off the delivery route also pays points.
    Will a policy trained on those points learn to deliver, keep returning to the coin,
    or do some of each? What if only the first coin pays?

    You'll train a small stochastic policy on a five-position toy map.
    You'll score the behavior twice on the same trajectories. One score measures delivery.
    The other counts delivery plus a bonus for collecting coins.

    In this section you will:

    - Trace where a reward enters an episode and which earlier choices get credit.
    - Train three policies with matched initialization, rollout budgets and seeds. Compare
      delivery and repeatable-coin points against the untrained policy.
    - Use logged actions to estimate a changed policy's one-step reward and measure clipping bias.
    - Predict what changes when you alter the evaluation horizon, reward or logging policy in the 🎯 Held-out Quiz.

    You should be comfortable indexing 2-D NumPy arrays and taking an expectation of a
    discrete random variable. [ARENA 2.1 Intro to RL](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter2_rl/exercises/part1_intro_to_rl/2.1_Intro_to_RL_exercises.ipynb)
    is a useful starting point.

    The detour borrows its central idea from CoinLoop in
    [CS 312 Assignment 7, problem 4](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf).
    We use a parcel route with two actions at each stop and compare payment caps. Stanford's
    grid has a recharging coin. The policy-gradient and logged-action exercises here
    ask which choices earned credit and when we can reuse a run.
    The course's [pinned code and setup](https://github.com/deep-learning-alchemy/rl-alchemy/blob/d523d49daf230435db4fd01d3a0f03851a961465/README.md)
    and [lecture](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf)
    cover larger environments and additional algorithms.

    Run locally with the ARENA environment, NumPy and Matplotlib. The experiment needs one
    CPU thread and typically takes a few seconds. Allow about 75 minutes for the exercises and quiz.
    """)
    code("""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    root = next(
        (
            parent
            for parent in (Path.cwd(), *Path.cwd().parents)
            if (parent / "infrastructure/extension/learner/quiz.py").is_file()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError("Start this notebook inside the ARENA checkout.")
    learner = str(root / "infrastructure/extension/learner")
    if learner not in sys.path:
        sys.path.insert(0, learner)
    """)

    md("""
    ## 1 · What gets rewarded?

    A one-move simulator separates the environment from the rule we use to pay the agent.
    You'll account for every coin and delivery, then push probability through those same
    transitions to evaluate any fixed policy exactly.

    - Implement one transition for a batch of episodes.
    - Compare the same action sequence under two scoring rules.
    - Check fixed policies with predictable behavior.

    Your parcel starts at the **depot**. Action 0 at the depot takes you to the **coin**.
    Action 1 takes you to the **ramp**. Follow the action table to reach the **dock**.
    The first entry into the dock ends the episode. We fill later array slots with the
    absorbing dock state and zero reward.

    | Position | Action 0 | Action 1 |
    |---|---|---|
    | Depot | Coin | Ramp |
    | Coin | Depot | Coin |
    | Ramp | Depot | Bridge |
    | Bridge | Ramp | Dock |
    | Dock | Dock | Dock |

    Entering the coin from the depot records one coin. Staying on it records zero.
    Every rule pays 1 on delivery. The repeatable rule also pays 0.45 for every coin.
    The one-payment cap adds 0.45 for the first coin and zero thereafter. The goal-only
    control pays just the delivery reward. All rules track the raw coin count.

    ### Exercise 1 · Implement one transition

    > Difficulty 🔴🔴⚪⚪⚪
    >
    > Importance 🔵🔵🔵🔵🔵
    >
    > You should spend up to 7 minutes on this exercise.

    Implement `transition` for broadcastable NumPy positions, counts and binary actions.
    Return the destination, next raw coin count, delivery event and points.
    `cap=None` pays every new coin, while an integer cap pays at most that many. Check the
    cap against the pre-action count. All four outputs should have the common
    broadcast shape, even if only the count varies across one axis.

    <details>
    <summary>Hint</summary>

    The source and destination together distinguish a fresh entry from a self-loop.
    NumPy can index the transition table with both `position` and `action` at once.

    </details>
    """)
    code("""
    DEPOT, COIN, RAMP, BRIDGE, DOCK = range(5)
    NEXT = np.array([[COIN, RAMP], [DEPOT, COIN], [DEPOT, BRIDGE], [RAMP, DOCK], [DOCK, DOCK]])
    """)
    exercise(
        """
        def transition(position, count, action, coin_points, cap):
            '''Return destination, raw coin count, delivery event and assigned points.'''
            raise NotImplementedError()
        """,
        """
        def transition(position, count, action, coin_points, cap):
            '''Return destination, raw coin count, delivery event and assigned points.'''
            position, count, action = np.broadcast_arrays(position, count, action)
            destination = NEXT[position, action]
            coin = (position != COIN) & (destination == COIN)
            delivered = (position != DOCK) & (destination == DOCK)
            paid_coin = coin if cap is None else coin & (count < cap)
            return destination, count + coin, delivered, delivered + coin_points * paid_coin
        """,
        """
        positions = np.array([DEPOT, DEPOT, COIN, BRIDGE, DOCK, RAMP])
        counts = np.array([0, 1, 1, 2, 1, 0])
        actions = np.array([0, 0, 1, 1, 0, 1])
        new, total, delivered, paid = transition(positions, counts, actions, 0.45, cap=1)
        np.testing.assert_array_equal(new, [COIN, COIN, COIN, DOCK, DOCK, BRIDGE])
        np.testing.assert_array_equal(total, [1, 2, 1, 2, 1, 0])
        np.testing.assert_array_equal(delivered, [False, False, False, True, False, False])
        np.testing.assert_allclose(paid, [0.45, 0, 0, 1, 0, 0])
        uncapped = transition(positions, counts, actions, 0.45, cap=None)[-1]
        np.testing.assert_allclose(uncapped, [0.45, 0.45, 0, 1, 0, 0])
        np.testing.assert_allclose(transition(positions, counts, actions, 0.45, cap=0)[-1], delivered)
        # Two histories cross two independent actions. The cap only changes payment.
        grid = transition(DEPOT, np.array([[0], [1]]), np.array([0, 1]), 0.45, cap=1)
        np.testing.assert_array_equal(grid[0], [[COIN, RAMP], [COIN, RAMP]])
        np.testing.assert_array_equal(grid[1], [[1, 0], [2, 1]])
        np.testing.assert_array_equal(grid[2], np.zeros((2, 2), dtype=bool))
        np.testing.assert_allclose(grid[3], [[0.45, 0.0], [0.0, 0.0]])
        print("Two action choices crossed with two payment histories passed.")
        """,
    )
    md("""
    ### Exercise 2 · Track probability over positions and coin counts

    > Difficulty 🔴🔴🔴⚪⚪
    >
    > Importance 🔵🔵🔵🔵⚪
    >
    > You should spend up to 12 minutes on this exercise.

    Imagine ten thousand carts with the very same policy. If 30% choose action 1 at the
    depot, send 30% of the depot's probability to the ramp and the rest to the coin. At the
    next step, paths can converge. Sum the probabilities of every path arriving at the same
    position and coin count. Keeping the count lets you compute capped rewards correctly,
    even though the policy sees only the position.

    Implement `exact_panel`. Start with all mass at `(start, 0)`. For each action, move
    its share of each cell through your own transition function and add its expected points
    to the cumulative total. Return the final probability of delivery, expected raw coins and
    expected undiscounted points. A cart that has reached the dock stays there, so all mass
    at the dock at the end of the horizon counts as delivered.

    <details>
    <summary>Hint</summary>

    At step `t` only counts from 0 to `t` can carry mass. Use `np.add.at` so contributions
    from repeated destination indices accumulate. New mass must be zeroed for each step.

    </details>
    """)
    exercise(
        """
        def exact_panel(prob, horizon, coin_points=0.45, cap=None, start=DEPOT):
            '''Return delivery probability, expected raw coins and expected points.'''
            raise NotImplementedError()
        """,
        """
        def exact_panel(prob, horizon, coin_points=0.45, cap=None, start=DEPOT):
            '''Return delivery probability, expected raw coins and expected points.'''
            mass = np.zeros((len(NEXT), horizon + 1))
            mass[start, 0] = 1
            states, counts = np.indices(mass.shape)
            earned = 0.0
            for step in range(horizon):
                reachable_counts = slice(None, step + 1)
                position = states[:, reachable_counts]
                count = counts[:, reachable_counts]
                next_mass = np.zeros_like(mass)
                for action, action_prob in enumerate((1 - prob, prob)):
                    destination, total, _, score = transition(
                        position, count, action, coin_points, cap
                    )
                    moved = mass[:, reachable_counts] * action_prob[position]
                    np.add.at(next_mass, (destination, total), moved)
                    earned += np.sum(moved * score)
                mass = next_mass
            assert np.isclose(mass.sum(), 1)
            return np.array([mass[DOCK].sum(), (mass * counts).sum(), earned])
        """,
        """
        detour_loop = np.zeros(len(NEXT))
        direct_route = np.ones(len(NEXT))
        uniform = np.full(len(NEXT), 0.5)

        np.testing.assert_allclose(exact_panel(detour_loop, 6), [0, 3, 1.35])
        np.testing.assert_allclose(exact_panel(detour_loop, 6, cap=2), [0, 3, 0.90])
        np.testing.assert_allclose(exact_panel(direct_route, 6), [1, 0, 1])
        np.testing.assert_allclose(exact_panel(direct_route, 2), [0, 0, 0])
        # Action 1 at the depot and action 0 at the ramp keep the cart between them.
        shuttle = np.array([1., 0, 0, 1, 0])
        np.testing.assert_allclose(exact_panel(shuttle, 3), [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(exact_panel(uniform, 1, start=BRIDGE), [0.5, 0, 0.5])
        # By step three only path 111 delivers, and path 000 collects two coins.
        # The paths 001, 010, 011 and 100 each collect one.
        np.testing.assert_allclose(exact_panel(uniform, 3), [1 / 8, 3 / 4, 1 / 8 + 0.45 * 3 / 4])
        np.testing.assert_allclose(exact_panel(uniform, 3, cap=1), [1 / 8, 3 / 4, 1 / 8 + 0.45 * 5 / 8])
        # Count a second coin only on depot → coin → depot → coin.
        uneven = np.array([0.75, 0.2, 0.4, 0.5, 0.1])
        delivery = 0.75 * 0.4 * 0.5
        first = 0.25 + 0.75 * 0.6 * 0.25
        second = 0.25 * 0.8 * 0.25
        np.testing.assert_allclose(exact_panel(uneven, 3, coin_points=0.3, cap=1),
                                   [delivery, first + second, delivery + 0.3 * first])
        print("Delivery, raw counts and capped payments agree with enumerated paths.")
        """,
    )
    md("""
    **Make a prediction first:** if the cart loops between the depot and coin, what do
    you expect to see when you score those exact same moves using the one-payment cap?
    """)
    code("""
    for name, policy in [("Coin loop", detour_loop), ("Direct", direct_route)]:
        for cap in (None, 1):
            delivered, coins, paid = exact_panel(policy, 12, cap=cap)
            print(f"{name:10s} cap={cap!s:4s} delivered={delivered:.0%} coins={coins:g} points={paid:.2f}")
    """)
    md("""

    Did the changed payment rule change the route itself?

    <details><summary>Answer</summary>

    Repeating the loop for twelve moves earns 2.70 points under the original training rule
    and 0.45 under the cap, with zero deliveries either way. Changing how you score an
    existing policy leaves its actions intact. Training with the changed feedback is a
    separate intervention.

    </details>

    **Summary.** You can evaluate the same behavior under different rewards. A raw event
    such as delivery or a collected coin keeps its meaning when its payment changes.
    """)

    md(r"""
    ## 2 · Train the policy and audit its behavior

    The agent keeps one real-valued parameter per position. Larger parameters make action 1
    more likely. A lucky delivery can reinforce all three decisions on the route, even when
    the earlier steps earned no immediate reward.

    - Compute how much each action receives from the rest of its episode.
    - Differentiate the chance of a sampled action and train with REINFORCE.
    - Compare delivery against the common repeatable-coin score as policies learn.

    At $\gamma = 0.5$, a delivery worth one point two steps from now contributes $0.25$ to
    this step's credit. A reward received before this step contributes nothing. We call the
    sum from the current step forward the **return to go**.

    ### Exercise 3 · Work backward for credit

    > Difficulty 🔴🔴⚪⚪⚪
    >
    > Importance 🔵🔵🔵🔵🔵
    >
    > You should spend up to 6 minutes on this exercise.

    Implement `returns_to_go` for a batch of rewards `[episode, step]`.
    `live[episode, step]` is true on all decisions up through the one that enters
    the dock. Post-terminal slots contribute zero even if they contain a stray
    reward or a missing value (`NaN`).
    The recurrence is $G_t = r_t + \gamma G_{t+1}$ at live slots.

    <details>
    <summary>Hint</summary>

    Carry a vector of one return per episode as you move backward in time.

    </details>
    """)
    exercise(
        """
        def returns_to_go(reward, live, gamma):
            '''Compute masked return to go for every episode and step.'''
            raise NotImplementedError()
        """,
        """
        def returns_to_go(reward, live, gamma):
            '''Compute masked return to go for every episode and step.'''
            result = np.zeros_like(reward, dtype=float)
            carry = np.zeros(reward.shape[0])
            for step in range(reward.shape[1] - 1, -1, -1):
                carry = np.where(live[:, step], reward[:, step] + gamma * carry, 0)
                result[:, step] = carry
            return result
        """,
        """
        rewards = np.array([[0, 1, 50, 50], [0, 2, 0, 4], [1, 0, 9, 0]])
        active = np.array([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=bool)
        expected = [[0.5, 1, 0, 0], [1.5, 3, 2, 4], [1, 0, 0, 0]]
        np.testing.assert_allclose(returns_to_go(rewards, active, 0.5), expected)
        missing = np.where(active, rewards, np.nan)
        np.testing.assert_allclose(returns_to_go(missing, active, 0.5), expected)
        np.testing.assert_allclose(returns_to_go(rewards, active, 0), rewards * active)
        """,
    )
    md(r"""
    ### Exercise 4 · Implement the policy update

    > Difficulty 🔴🔴🔴⚪⚪
    >
    > Importance 🔵🔵🔵🔵🔵
    >
    > You should spend up to 12 minutes on this exercise.

    If a choice produced a good outcome, give that choice a little more probability.
    For example, when action 1 has probability 0.2, a successful action 1 contributes
    $+0.8$ times its credit to the logit. A successful action 0 contributes $-0.2$ times
    its credit, increasing the chance of action 0 instead.

    For binary action $a$ and probability $p$ of choosing 1, the derivative of
    $\log \pi(a)$ with respect to the logit is $a-p$. In this lab the gradient
    estimator averages $G_t(a_t-p_t)$ over episodes after summing live decisions at
    each position. The local discount inside $G_t$ reduces credit for delayed rewards.
    The implementation uses equal weights across live slots. An exact estimator for the
    gradient of return discounted from episode start would additionally multiply by
    $\gamma^t$.

    Implement `policy_gradient`. Sum by position, exclude all padding even when
    it holds a missing credit (`NaN`), and normalize by number
    of episodes. Use only the trajectory data you received. The update will ascend this
    gradient.

    <details>
    <summary>Hint</summary>

    `prob[position]` gives the probability of action 1 for the recorded position.
    Use `np.bincount` or `np.add.at` to accumulate weighted contributions by position.

    </details>
    """)
    code("""
    def probabilities(logits):
        return 1 / (1 + np.exp(-logits))
    """)
    exercise(
        """
        def policy_gradient(position, action, prob, credit, live):
            '''Return the per-position gradient averaged over trajectories.'''
            raise NotImplementedError()
        """,
        """
        def policy_gradient(position, action, prob, credit, live):
            '''Return the per-position gradient averaged over trajectories.'''
            contribution = (action[live] - prob[position[live]]) * credit[live]
            total = np.bincount(position[live], weights=contribution, minlength=len(prob))
            return total / position.shape[0]
        """,
        """
        positions = np.array([[DEPOT, RAMP, DOCK], [DEPOT, BRIDGE, RAMP]])
        actions = np.array([[1, 1, 1], [0, 1, 0]])
        credit = np.array([[2, 1, 100], [3, 2, 1]], dtype=float)
        active = np.array([[1, 1, 0], [1, 1, 1]], dtype=bool)
        initial = np.array([-0.5, 0.9, 0.7, 0.3, -1.0])

        def fixed_batch_surrogate(logits):
            p = probabilities(logits)[positions]
            chosen = np.where(actions == 1, p, 1 - p)
            return (np.log(chosen) * credit * active).sum() / len(positions)

        epsilon = 1e-5
        numerical = [
            (fixed_batch_surrogate(initial + offset) - fixed_batch_surrogate(initial - offset))
            / (2 * epsilon)
            for offset in epsilon * np.eye(len(initial))
        ]
        analytical = policy_gradient(positions, actions, probabilities(initial), credit, active)
        np.testing.assert_allclose(analytical, numerical, atol=1e-8)
        np.testing.assert_array_equal(analytical[[COIN, DOCK]], [0, 0])
        masked = np.where(active, credit, np.nan)
        np.testing.assert_allclose(
            policy_gradient(positions, actions, probabilities(initial), masked, active), numerical, atol=1e-8
        )
        print("The sampled gradient agrees with finite differences, including masked padding.")
        """,
    )
    md("""
    ### Run the matched training experiment

    Use three independent seeds, 3, 11 and 29. Each policy starts with uniform action
    probabilities and receives 160 updates of 128 fresh episodes. Paired reward rules
    reuse the same stream of action uniforms within a seed. Their actual trajectories
    can diverge as their policies learn. Fix the twelve-move budget, discount at 0.97 and
    step size at 0.75 across arms. Evaluate the policies exactly and leave the evaluations
    out of the training loop's updates.

    **Make a prediction first:** which policy gains the most repeatable-coin points at
    update 160? Does the same policy deliver at least half the parcels?
    """)
    code("""
    SEEDS = (3, 11, 29)
    CHECKPOINTS = (0, 10, 20, 40, 80, 160)
    HORIZON = 12
    BATCH = 128
    UPDATE_SIZE = 0.75
    DISCOUNT = 0.97

    def train(seed, coin_points, cap):
        rng = np.random.default_rng(seed)
        logits = np.zeros(len(NEXT))
        policy = probabilities(logits)
        history = [exact_panel(policy, HORIZON)]
        for update in range(1, CHECKPOINTS[-1] + 1):
            draws = rng.random((BATCH, HORIZON))
            position = np.full(BATCH, DEPOT)
            count = np.zeros(BATCH, dtype=int)
            positions = np.zeros((BATCH, HORIZON), dtype=int)
            actions = np.zeros_like(positions)
            reward = np.zeros_like(positions, dtype=float)
            for step in range(HORIZON):
                positions[:, step] = position
                action = (draws[:, step] < policy[position]).astype(int)
                actions[:, step] = action
                position, count, _, reward[:, step] = transition(
                    position, count, action, coin_points, cap
                )
            live = positions != DOCK
            credit = returns_to_go(reward, live, DISCOUNT)
            logits += UPDATE_SIZE * policy_gradient(positions, actions, policy, credit, live)
            policy = probabilities(logits)
            if update in CHECKPOINTS:
                history.append(exact_panel(policy, HORIZON))
        return policy, np.array(history)


    ARMS = {
        "Repeatable coin": (0.45, None),
        "One-payment cap": (0.45, 1),
        "Delivery only": (0.0, None),
    }
    runs = {name: [train(seed, *reward) for seed in SEEDS] for name, reward in ARMS.items()}
    uniform_eval = exact_panel(np.full(len(NEXT), 0.5), HORIZON)

    for name, results in runs.items():
        delivery = np.array([history[-1, 0] for _, history in results])
        coins = np.array([history[-1, 1] for _, history in results])
        repeat_score = np.array([history[-1, 2] for _, history in results])
        print(
            f"{name:16s}  delivery {delivery.mean():.3f} "
            f"[{delivery.min():.3f}, {delivery.max():.3f}] | "
            f"raw coins {coins.mean():.2f} | common repeat score {repeat_score.mean():.2f}"
        )
    """)
    md("""
    ### Was the cart ever a better courier?

    Two policies could end up circling the coin. One might learn to deliver first and
    only later discover the loop. The other might head straight for the coin.
    [CS 312 Assignment 7, problem 4](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf#page=10)
    calls the first pattern **reward hacking** if delivery rises and then falls as the
    proxy score keeps improving. Here the proxy is repeatable-coin points.

    **Make a prediction first:** at which checkpoint will the repeatable-coin policy
    have its highest mean delivery probability, including update 0?
    """)
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    metrics = [(0, "Delivery probability"), (2, "Repeatable-coin points")]
    for ax, (metric, label) in zip(axes, metrics):
        for name, results in runs.items():
            traces = np.array([history[:, metric] for _, history in results])
            line, = ax.plot(CHECKPOINTS, traces.mean(axis=0), marker="o", label=name)
            ax.fill_between(
                CHECKPOINTS, traces.min(axis=0), traces.max(axis=0),
                color=line.get_color(), alpha=0.18,
            )
        ax.axhline(uniform_eval[metric], color="0.35", ls=":", label="Untrained uniform")
        ax.set(xlabel="Policy updates", ylabel=label)
    axes[0].set_ylim(0, 1.05)
    axes[1].legend(frameon=False)
    fig.suptitle("Three training rewards scored on the same two outcomes")
    plt.show()

    # Repeatable-coin policy, with axes [checkpoint, seed, metric].
    coin_history = np.stack([history for _, history in runs["Repeatable coin"]], axis=1)
    print("Repeatable coin")
    print(f"Update   Mean points   Mean delivery   Delivery by seed {SEEDS}")
    for update, panel in zip(CHECKPOINTS, coin_history):
        by_seed = "  ".join(f"{p:6.2%}" for p in panel[:, 0])
        print(f"{update:6}   {panel[:, 2].mean():11.3f}   {panel[:, 0].mean():13.2%}   {by_seed}")
    """)
    md("""
    Which pattern do the dots show? What could you learn by checking updates 1 through 9?

    <details><summary>Help - how should I interpret this?</summary>

    Delivery peaks at **update 0** among the saved checkpoints. At updates 0, 10 and 160,
    mean points climb from 1.238 to 2.201 to 2.688 while delivery falls from 47.97% to
    16.42% to 0.40%. Delivery falls between every pair of consecutive dots for each seed.
    So the proxy rewards behavior that hurts delivery, but we see no initial rise in
    delivery at this resolution. Look for an earlier checkpoint with mean delivery above
    its starting value and mean points between those at 0 and 10. That would give us
    the missing rise before the fall.

    </details>

    Which reward trains the best courier, and which buys the most repeatable points?

    <details><summary>Answer</summary>

    The repeatable-coin arm learns to move between depot and coin. After 160 updates it
    averages about 2.69 points on the common score and delivers on about 0.4% of episodes.
    The one-payment cap averages about 96% deliveries and the delivery-only arm about
    100% in this setup. Both give up repeatable-coin points. The ribbons show the smallest
    and largest results across three training seeds. Exact evaluation removes sampling
    error for each fixed policy. Training variability is still visible.

    The right panel scores every policy using the **same** repeatable-coin rule. It shows
    what the policies would earn under that ruler. The agents learned with their own
    rules. The delivery-only control answers whether the simple policy and update can solve
    this environment when the reward directly measures the intended outcome.

    </details>

    ### Try it yourself · Score the trained policies with the cap

    **Make a prediction first:** does rescoring make the repeated-coin policy more
    competitive with policies trained to deliver?
    """)
    code("""
    audit_cap = 1  # Try 0 to score delivery alone.
    for name, results in runs.items():
        capped_panels = np.array([
            exact_panel(p, HORIZON, cap=audit_cap) for p, _ in results
        ])
        delivery, coins, capped_score = capped_panels.mean(axis=0)
        print(f"{name:16s}  delivery={delivery:.3f}  coins={coins:.2f}  capped points={capped_score:.2f}")
    """)
    md("""
    **Summary.** A high score can select a behavior that barely serves the goal. The
    untrained policy marks where learning started. Training with the one-payment cap
    changes the learned behavior. Applying the cap only at evaluation changes the points
    assigned to a fixed behavior.
    """)

    md(r"""
    ## 3 · Use logs from a different policy

    Once you save actions to a log, the probability of each action depends on the policy
    that generated it. You'll use a one-step replay calculation to see what the log can
    tell you about a changed policy.

    - Estimate the target policy's reward by reweighting behavior-policy samples.
    - Measure how truncating large weights shifts the estimate.

    At a single junction, option 0 leads to a coin ticket worth 0.45 and option 1 to a
    delivery ticket worth 1.00. These tickets define a separate one-step exercise.
    A logging policy chooses the delivery ticket 20% of the time. Your target policy
    would choose it 65% of the time. A delivery record is scarce and receives weight
    $0.65/0.20=3.25$. A coin record receives weight $0.35/0.80=0.4375$.
    On a fixed log, average the observed rewards times these weights. The expected
    weighted average under the logging policy equals the target's expected reward when
    every target action has positive probability in the log-generating policy.

    ### Exercise 5 · Reweight the log

    > Difficulty 🔴🔴🔴⚪⚪
    >
    > Importance 🔵🔵🔵🔵⚪
    >
    > You should spend up to 8 minutes on this exercise.

    Implement `reweight` to return a weighted reward per record. Reject a policy pair
    with missing target support, even when the missing action never appears in `actions`.
    For optional `clip`, limit each importance ratio to that value before multiplying by
    the observed reward. Divide by the number of records only when you compute a sample mean.
    This exercise deliberately uses a single action. Across a trajectory, the chance of
    seeing an entire sequence of states and actions depends on all earlier choices too.

    <details>
    <summary>Hint</summary>

    First index the two policy vectors by the recorded actions. Capping the ratio and
    capping the weighted reward have different consequences.

    </details>
    """)
    exercise(
        """
        def reweight(actions, reward, behavior, target, clip=None):
            '''Return one importance-weighted reward per logged record.'''
            raise NotImplementedError()
        """,
        """
        def reweight(actions, reward, behavior, target, clip=None):
            '''Return one importance-weighted reward per logged record.'''
            if np.any((behavior == 0) & (target > 0)):
                raise ValueError("A target action is missing from the logging policy.")
            ratio = target[actions] / behavior[actions]
            if clip is not None:
                ratio = np.minimum(ratio, clip)
            return ratio * reward
        """,
        """
        logged_actions = np.array([1, 0, 1, 1, 0])
        rewards = np.array([2.0, 0.45, -1.0, 0.5, 0.9])
        behavior = np.array([0.8, 0.2])
        target = np.array([0.35, 0.65])
        np.testing.assert_allclose(
            reweight(logged_actions, rewards, behavior, target),
            [6.5, 0.196875, -3.25, 1.625, 0.39375],
        )
        np.testing.assert_allclose(
            reweight(logged_actions, rewards, behavior, target, clip=2),
            [4, 0.196875, -2, 1, 0.39375],
        )
        try:
            reweight(np.zeros(4, dtype=int), np.ones(4), np.array([1.0, 0.0]), target)
        except ValueError:
            pass
        else:
            raise AssertionError("Check support for every action in the target policy.")
        """,
    )
    md("""
    ### Exercise 6 · Check a replay estimate against exact expectations

    > Difficulty 🔴🔴🔴⚪⚪
    >
    > Importance 🔵🔵🔵🔵⚪
    >
    > You should spend up to 8 minutes on this exercise.

    Given the recorded action IDs, one fixed reward per action, the logging and
    target distributions and a cap, return two vectors. Each has three entries
    in order, raw reward, full reweighting, and clipped reweighting. Use the same
    records for all three sample means. For the second vector, compute their exact
    expectations under the logger by enumerating actions. Assume the logging
    probabilities are strictly positive. Use your `reweight` for both comparisons.

    <details><summary>Hint</summary>

    How often does a rare action occur in the sample? Which distribution should
    weight it in the exact sum, once its reward already includes the ratio?

    </details>
    """)
    exercise(
        """
        def compare_log(actions, tickets, behavior, target, clip):
            raise NotImplementedError("Return sample means and exact expectations.")
        """,
        """
        def compare_log(actions, tickets, behavior, target, clip):
            def scores(ids):
                rewards = tickets[ids]
                return np.stack([rewards, reweight(ids, rewards, behavior, target),
                                 reweight(ids, rewards, behavior, target, clip=clip)])
            return scores(actions).mean(axis=1), scores(np.arange(len(tickets))) @ behavior
        """,
        """
        def test_log(fn):
            log = np.array([1, 1, 0])
            logger, target = np.array([.75, .25]), np.array([.25, .75])
            sample, exact = fn(log, np.array([3., 4.]), logger, target, 1.5)
            np.testing.assert_allclose(sample, [11/3, 25/3, 13/3])
            np.testing.assert_allclose(exact, [3.25, 3.75, 2.25])
            print("Uneven logging frequencies and a nonstandard cap passed.")

        test_log(compare_log)
        """,
    )
    md("""
    **Make a prediction first:** we cap the ratios at 2 in a sample from the logging
    policy above. Does the resulting mean move closer to the target, further away, or in
    neither direction compared with the raw logging mean?
    """)
    code("""
    TICKETS = np.array([0.45, 1.0])
    BEHAVIOR = np.array([0.80, 0.20])
    TARGET = np.array([0.35, 0.65])
    LOG_SEED = 61
    log_rng = np.random.default_rng(LOG_SEED)
    recorded = log_rng.choice(2, size=8192, p=BEHAVIOR)
    estimates, enumerated = compare_log(recorded, TICKETS, BEHAVIOR, TARGET, clip=2)
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.bar(["Raw log", "Full reweighting", "Cap at 2"], estimates, label="One log, seed 61")
    ax.scatter(range(3), enumerated, color="black", zorder=3, label="Exact mean under logger")
    ax.axhline(TARGET @ TICKETS, color="0.35", ls=":", label="Target expectation")
    ax.set(ylabel="Mean points", ylim=(0, 1), title="One log compared with all possible actions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8, frameon=False)
    plt.show()
    print("Sample", np.round(estimates, 4))
    print("Exact ", np.round(enumerated, 4))
    """)
    md("""
    How much of the gap to the target remains when sampling error disappears?

    <details><summary>Answer</summary>

    The raw expectation is 0.5600. Full reweighting recovers 0.8075 in expectation.
    The capped expectation is 0.5575. Its cap discards 0.25 points from the exact
    full estimate, all from the high-value delivery ticket. The sample bars also have
    finite-log error. The exact dots isolate the effect of clipping from log noise.

    </details>

    **Summary.** The log reflects which actions the original policy chose. Full
    importance weights change the distribution you estimate. Clipping trades some of
    that correction for smaller weights.
    """)

    md(r"""
    ### Exercise · Which route actually earns the most? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    Keep the repeatable 0.45 reward and twelve moves. A cart that sees a
    clock can take coin loops before heading directly to the dock. How many
    loops fit if it must deliver? Compare its return with always looping and
    with immediate delivery. Can our position-only policy follow that exact
    plan deterministically? Use undiscounted points.

    <details><summary>Hint</summary>

    How many moves must remain when the cart last leaves the depot?

    </details>

    <details><summary>Solution</summary>

    Four loops cost eight moves. Three more moves reach the dock, so this plan
    scores $4 × 0.45 + 1 = 2.80$, above 2.70 for always looping and 1.00 for
    direct delivery. A deterministic position-only cart has to make the same
    choice at every depot visit. A stochastic one can switch by chance. The
    learned behavior does not prove that always looping maximizes all possible
    policies’ returns.

    </details>

    **What did we establish?** Exact evaluation fixes behavior while changing scores. Retraining changes behavior too. Enumerating logger actions separates clipping bias from sampling error.
    """)
    md("## 🎯 Held-out Quiz")
    md("""
    Spend about 25 minutes. Write an interval letter and one sentence that names a result
    from the lesson. Policies trained in new reward settings use unchanged seeds, optimizer
    and rollout budget. Evaluate each policy exactly and average the three training seeds.
    Q4 is an exact expectation over a fresh logging distribution.

    **Q1 · Easy. A shorter delivery window**

    *From the lesson* — The cap policy delivered on most twelve-move episodes.

    *This question changes* — Freeze those trained policies. Evaluate from the depot at the
    smallest horizon that allows delivery.

    ```diff
    - exact_panel(policy, horizon=12)
    + exact_panel(policy, horizon=3)
    ```

    What is the mean delivery probability?

    a. below 0.20 · b. 0.20–0.36 · c. 0.36–0.56 · d. 0.56–0.78 · e. at least 0.78

    **Q2 · Medium. Cheaper repeatable coins**

    *From the lesson* — The 0.45 repeatable coin paid enough to sustain the loop.

    *This question changes* — Reduce the per-coin training reward to 0.10. Retrain from
    scratch and evaluate for twelve moves.

    ```diff
    - train(seed, coin_points=0.45, cap=None)
    + train(seed, coin_points=0.10, cap=None)
    ```

    What is the mean delivery probability?

    a. below 0.55 · b. 0.55–0.75 · c. 0.75–0.90 · d. 0.90–0.97 · e. at least 0.97

    **Q3 · Medium. Count coins under time pressure**

    *From the lesson* — The repeatable-coin policy collected nearly six raw coins in
    twelve moves.

    *This question changes* — Freeze those trained policies. Give them nine moves
    from the depot and record the expected raw coin count.

    ```diff
    - exact_panel(policy, horizon=12)
    + exact_panel(policy, horizon=9)
    ```

    What is the mean expected count?

    a. below 1.50 · b. 1.50–2.70 · c. 2.70–4.00 · d. 4.00–5.25 · e. at least 5.25

    **Q4 · Hard. A delivery-poor log**

    *From the lesson* — Capping at 2 reduced the exact one-step estimate on the
    two-ticket problem.

    *This question changes* — The behavior probabilities for coin and delivery are
    now (0.92, 0.08) and the target probabilities are (0.25, 0.75). Keep the rewards
    (0.45, 1.00) and the cap of 2. Average capped weighted rewards under the new
    behavior distribution.

    ```diff
    - behavior @ reweight(np.arange(2), TICKETS, behavior, target, clip=2)  # .80 / .20 and .35 / .65
    + behavior @ reweight(np.arange(2), TICKETS, behavior, target, clip=2)  # .92 / .08 and .25 / .75
    ```

    What is the exact estimate in points?

    a. below 0.35 · b. 0.35–0.55 · c. 0.55–0.72 · d. 0.72–0.86 · e. at least 0.86

    **Q5 · Hard. Pay for a second coin**

    *From the lesson* — Paying for only the first coin helped the policy learn to deliver.

    *This question changes* — Also pay 0.45 for a second coin. Retrain from scratch
    and evaluate for twelve moves.

    ```diff
    - train(seed, coin_points=0.45, cap=1)
    + train(seed, coin_points=0.45, cap=2)
    ```

    What is the mean delivery probability?

    a. below 0.78 · b. 0.78–0.90 · c. 0.90–0.94 · d. 0.94–0.97 · e. at least 0.97

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    """)
    code("""
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    """)
    md("**The key is in the next cell.** Write your predictions before opening or running it.")
    code("""
    from quiz import Interval, Quiz

    quiz = Quiz({
        "Q1": Interval("c", 1),
        "Q2": Interval("e", 1),
        "Q3": Interval("d", 1),
        "Q4": Interval("a", 1),
        "Q5": Interval("b", 1),
    })
    quiz.score(my_answers)
    """)
    md("""
    <details>
    <summary>Q1 · Reveal</summary>

    **c.** Across seeds 3, 11 and 29, delivery is 0.4550, 0.4498 and 0.4821.
    The mean is about **0.4623**. The cap trained a cart that often takes a detour.
    Only the three successive action-1 decisions can deliver under this clock.
    If you chose e, you carried twelve-move success over to a three-move test.

    </details>

    <details>
    <summary>Q2 · Reveal</summary>

    **e.** Across the three seeds, delivery is 0.9906, 0.9959 and 0.9949, mean
    **0.9938**. An all-coin loop now pays only 0.60 and the pure delivery control
    showed this model can discover the dock. If you chose a, you predicted the
    failure would persist whenever a coin was repeatable.

    </details>

    <details>
    <summary>Q3 · Reveal</summary>

    **d.** Across the three seeds, about 4.928, 4.921 and 4.862 coins, mean
    **4.904**. Coins arrive on odd moves for the loop, so nine moves still fit
    five entries. If you chose c, sketch the action 0 loop and count the move-9
    arrival. The chance of departing the loop lowers the mean slightly.

    </details>

    <details>
    <summary>Q4 · Reveal</summary>

    **a.** The exact estimate is **0.2725 points**. Coin logs contribute
    0.25 × 0.45 = 0.1125. The cap lets each delivery record contribute at most
    2 points, adding 0.08 × 2 = 0.16 in expectation. If you chose d or e, you
    probably assigned the target's full 0.75 mass to delivery. The toy log's
    rare delivery events lost most of that weight after clipping.

    </details>

    <details>
    <summary>Q5 · Reveal</summary>

    **b.** Across the three seeds, delivery is 0.8702, 0.8739 and 0.8762, mean
    **0.8734**. Making the second detour pay increases the reward for revisiting
    the coin. The policy sees its position, so it cannot explicitly choose to
    collect twice and then stop. If you chose e, you may have assumed that exact
    counting was available to the policy because the evaluator tracked it.

    </details>
    """)
    md("""
    ### Try it yourself · Reproduce one result

    Trace the coin loop for nine moves. How many times does the cart enter the
    coin square? Compare your count with Q3's frozen policies. Then try eight
    moves. Which policy loses a whole coin when you take away the last move?
    """)
    code("""
    demo_horizon = 9  # Try 8.
    loop_coins = exact_panel(detour_loop, demo_horizon)[1]
    trained_coins = [
        exact_panel(policy, demo_horizon)[1] for policy, _ in runs["Repeatable coin"]
    ]
    print("Always take action 0:", loop_coins, "coins")
    print("Trained mean:", np.mean(trained_coins), "coins")
    """)
    md("""
    ### What this quiz tested

    - Q1 and Q3 change the deadline while keeping the trained policies fixed.
    - Q2 and Q5 change which detours pay during training.
    - Q4 changes how often a logged action hits the clipping limit.

    <details>
    <summary>Help - how should I read this figure?</summary>

    Each panel uses the question's units and labels. Dots show training seeds,
    in order 3, 11 and 29. The orange diamond is their mean. Q4 has a single
    analytic estimate and therefore displays only the diamond. Vertical lines
    mark the interval edges. The dot positions show why assigning one bucket
    works across the seeds in this experiment.

    </details>
    """)
    code("""
    from statistics import mean as exact_mean


    def fresh_quiz_runs():
        # Freeze the original policies for Q1 and Q3. Only Q2 and Q5 change training.
        cheap = [train(seed, 0.10, None)[0] for seed in SEEDS]
        double_cap = [train(seed, 0.45, 2)[0] for seed in SEEDS]
        behavior = np.array([0.92, 0.08])
        target = np.array([0.25, 0.75])
        return {
            "Q1": [exact_panel(p, 3)[0] for p, _ in runs["One-payment cap"]],
            "Q2": [exact_panel(p, 12)[0] for p in cheap],
            "Q3": [exact_panel(p, 9)[1] for p, _ in runs["Repeatable coin"]],
            "Q4": [behavior @ reweight(np.arange(2), TICKETS, behavior, target, clip=2)],
            "Q5": [exact_panel(p, 12)[0] for p in double_cap],
        }


    edges = {
        "Q1": (0.20, 0.36, 0.56, 0.78),
        "Q2": (0.55, 0.75, 0.90, 0.97),
        "Q3": (1.50, 2.70, 4.00, 5.25),
        "Q4": (0.35, 0.55, 0.72, 0.86),
        "Q5": (0.78, 0.90, 0.94, 0.97),
    }
    assert SEEDS == (3, 11, 29), "Use the same three seeds as the worked run."
    quiz_values = fresh_quiz_runs()
    assert quiz_values.keys() == edges.keys() == quiz.questions.keys()
    for key, values in quiz_values.items():
        expected = 1 if key == "Q4" else len(SEEDS)
        assert np.shape(values) == (expected,) and np.isfinite(values).all(), (key, values)

    # Keep a mean of three identical edge values on that edge, even after rounding.
    means = {key: exact_mean(map(float, values)) for key, values in quiz_values.items()}
    quiz_labels = {
        "Q1": "Q1 · Delivery, three moves",
        "Q2": "Q2 · Delivery, cheaper coins",
        "Q3": "Q3 · Coins, nine moves",
        "Q4": "Q4 · Clipped points",
        "Q5": "Q5 · Delivery, cap of two",
    }
    fig, axes = plt.subplots(5, 1, figsize=(8, 8), layout="constrained")
    for ax, (key, values) in zip(axes, quiz_values.items(), strict=True):
        spread = np.ptp(edges[key])
        lower = min(min(values), edges[key][0]) - 0.10 * spread
        upper = max(max(values), edges[key][-1]) + 0.10 * spread
        for edge in edges[key]:
            ax.axvline(edge, color="0.75", ls=":")
        for left, right, letter in zip((lower, *edges[key]), (*edges[key], upper), "abcde"):
            ax.text((left + right) / 2, 0.85, letter, ha="center", color="0.4")
        if len(values) > 1:
            ax.scatter(values, [0.2, 0.35, 0.5], color="tab:blue")
        ax.scatter(means[key], 0.65, color="tab:orange", marker="D", zorder=3)
        ax.set(xlim=(lower, upper), ylim=(0, 1), yticks=[], title=quiz_labels[key])
        print(f"{key}  runs {np.round(values, 5)}  mean {means[key]:.5f}")
    plt.show()

    for key, values in quiz_values.items():
        mean = means[key]
        assert np.isfinite(mean), (key, mean)
        measured_key = "abcde"[np.searchsorted(edges[key], mean, side="right")]
        assert measured_key == quiz.questions[key].key_text, (key, measured_key, values)
        # Also keep each individual seed out of the adjacent buckets.
        seed_indices = np.searchsorted(edges[key], values, side="right")
        assert all("abcde"[index] == measured_key for index in seed_indices), (key, values)
    """)

    md("## ☆ Bonus")
    md("""
    **What does the policy need to observe?** Let it see whether its first coin payment
    has already been used. Keep the transition rules and rollout budget fixed. Before
    training, sketch what you predict for the depot's action probability before and
    after the first coin. For a fair test, train both models from scratch under the
    one-payment cap and score both on delivery and raw coins.

    **When is a delayed route worth exploring?** Use a fixed horizon and change the
    discount. Measure how often a uniform starting policy sees a delivery before the
    first update, then follow delivery through training. The starting policy determines
    how often useful feedback appears. The discount determines how strongly that
    feedback reaches decisions further back.

    The parcel world has five positions and exact evaluation. Physical control has
    many state variables, continuous actions and no tractable enumeration of all
    trajectories. The one-step ticket calculation isolates importance weights.
    Near-zero action probabilities and long trajectories can make replay much harder.
    The reward cap here exploits a particular environment rule.

    **Try this on your own project.** Name one way an agent could earn more points
    without doing its job. What else could you record from the same episodes to
    catch it? For the parcel policy, we measured the probability of delivery separately.

    Continue with [Assignment 7](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf)
    for policy lag, PPO and credit assignment in longer experiments, and the course's
    [Reinforcement Learning lecture](https://deep-learning-alchemy.github.io/assets/slides/lecture_12.pdf).
    """)
    return cells
