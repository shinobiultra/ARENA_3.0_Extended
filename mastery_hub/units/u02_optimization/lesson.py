"""Canonical, original CPU quadratic companion; no upstream lesson is modified."""

from __future__ import annotations

import textwrap


def clean(source: str) -> str:
    return textwrap.dedent(source).strip()


def build_cells(kind: str) -> list[dict[str, object]]:
    """Return deterministic nbformat cells; core method stays in learner code."""
    if kind not in {'exercises', 'solutions'}:
        raise ValueError('kind must be exercises or solutions')
    cells = []

    def add(cell_type, source, tags=(), **metadata):
        cell = {
            'cell_type': cell_type,
            'id': f'quadratic-{len(cells):03d}',
            'metadata': {'tags': list(tags), **metadata},
            'source': clean(source),
        }
        if cell_type == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def md(source):
        add('markdown', source)

    def code(source, tags=(), **metadata):
        add('code', source, tags, **metadata)

    def exercise(
        title, difficulty, importance, minutes, question, stub, answer, test, hint, interpretation
    ):
        md(f'''### Exercise - {title}

> ```yaml
> Difficulty: {'🔴' * difficulty}{'⚪' * (5 - difficulty)}
> Importance: {'🔵' * importance}{'⚪' * (5 - importance)}
>
> You should spend up to {minutes} minutes on this exercise.
> ```

{question}

<details><summary>Expected output</summary>\n\n{interpretation}\n\n</details>

<details><summary>Help / hint</summary>\n\n{hint}\n\n</details>

<details><summary>Solution</summary>\n\n```python\n{clean(answer)}\n```\n\n</details>''')
        code(answer if kind == 'solutions' else stub, ('exercise-definition',))
        code(test, ('exercise-test',))

    md(r'''
    # [u02] Optimizer dynamics you can see
    ''')
    md(r'''
    # Introduction

    You try one learning rate on two slopes of the same bowl. On the shallow slope the loss drops.
    On the steep slope the step takes you past the bottom. Will the loss still drop there?

    **Read first:** the handout for CS 312's hyperparameter-scaling assignment,
    [A2](https://deep-learning-alchemy.github.io/assets/assignments/a2_hyperparameter_scaling.pdf), and lectures
    [3](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf) and
    [4](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf) of Stanford's
    [Deep Learning Alchemy](https://deep-learning-alchemy.github.io/). This notebook adds a loss you can solve
    by hand, so that you can see every step of an optimizer and check it against a formula.

    Let $L(x)=\frac12 x^T Hx$ with $H=\operatorname{diag}(1,9)$, start at $x_0=(1,0)$ and take one gradient step
    with $\eta=0.1$. The gradient is $(1,0)$, so **$x_1=(0.9,0)$ and $L(x_1)=0.405$**. Start instead along the stiff
    axis: $(0,1)$ becomes $(0,0.1)$. The same learning rate removes 90% of one coordinate and 10% of the other.
    Raise it to $\eta=0.25$ and that stiff coordinate lands at $-1.25$: crossing the valley *raises* the loss.

    This bowl stays the same throughout training. A neural network's curvature can change after
    every update. Use the bowl to predict which settings will work, then try the unit 2 training
    notebook in `training/exercises.ipynb` and look for the first place your rule fails.

    We use float64 throughout and one convention, $v_{t+1}=\beta v_t+Hx_t+\epsilon_t$, $x_{t+1}=x_t-\eta v_{t+1}$,
    where $\epsilon_t$ is an independent seeded $N(0,\sigma^2 I)$ gradient perturbation. There is **no
    $(1-\beta)$ multiplier**: the Bonus shows what that changes.

    **In this section you will:**

    - build a rotated Hessian and find its stiff and shallow directions;
    - implement heavy-ball momentum and simulate it, with noise and an honest stopping rule;
    - derive the stability boundary from characteristic roots and check it against the simulation. The signature
      result is one figure of loss and step size over time, drawn with controls that should fail;
    - test your explanations with those controls, and then on a held-out quiz.

    **Prerequisites:** [[0.3] Optimization](https://learn.arena.education/chapter0_fundamentals/03_optimization/)
    (gradient descent and momentum in PyTorch).
    Allow about 60 to 90 minutes, plus 25 minutes for the quiz. If you are short of time, do Exercises 1 to 4 first.
    ''')
    md(r'''
    ## Content & Learning Objectives

    ### 1️⃣ Build the landscape and the update

    You build the loss surface, one heavy-ball step, and a simulator that stops honestly when a run blows up.
    By the end, your simulator reproduces the hand-computed numbers above.

    > ##### Learning Objectives
    >
    > - Construct a rotated Hessian and explain its stiff and shallow directions
    > - Implement unnormalized heavy-ball momentum and a reproducible, seeded simulation
    > - Stop a diverging run without hiding the divergence behind clipped values

    ### 2️⃣ Stability, and the signature figure

    You derive when the update converges from the characteristic roots, check it against your simulator, and draw
    one figure that compares plain gradient descent, momentum and noise, with controls that should fail.

    > ##### Learning Objectives
    >
    > - Derive the stability boundary from characteristic roots, including the equality case
    > - Understand why rotating the whole experiment changes the plot but not the loss
    > - Distinguish a geometric effect from a plotting artifact using controls

    ### 🎯 Held-out Quiz

    Six questions on variants of the runs you made. You predict them, score yourself locally, and open the reveals.

    > ##### Learning Objectives
    >
    > - Predict what a described change to a run you made will do, before running it
    > - Compare your reasoning with the real numbers

    ### ☆ Bonus

    The $(1-\beta)$ momentum convention, Nesterov momentum, a nearly flat direction, and the limits of this toy.

    ## Setup

    CPU only, no downloads, about a minute.
    ''')
    code(r'''
        import sys
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        from IPython import get_ipython
        from IPython.display import display

        if get_ipython() is not None:
            get_ipython().run_line_magic('matplotlib', 'inline')

        # Everything here runs locally on the CPU: no installs, downloads, models, accounts or GPU.
        ROOT = next(
            (
                p
                for p in (Path.cwd(), *Path.cwd().parents)
                if (p / 'arena_ext/mastery/quadratic.py').is_file()
            ),
            None,
        )
        if ROOT is None:
            raise FileNotFoundError(
                "Save your notebook inside mastery_hub/units/u02_optimization/ in the ARENA checkout and reopen it in Jupyter."
            )
        for path in (ROOT, ROOT / 'infrastructure' / 'extension' / 'learner'):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        np.set_printoptions(precision=5, suppress=True)
        plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True})
        print('CPU / NumPy float64')
    ''')
    md(r'''
    # 1️⃣ Build the landscape and the update

    A quadratic $L(x)=\frac12 x^THx$ has contours that are ellipses. The Hessian $H$ has two eigenvalues, its
    curvatures: a large one (the **stiff** direction, tight contours) and a small one (the **shallow** direction,
    wide contours). Gradient descent takes a step proportional to the gradient, so it moves fast along the stiff
    direction and slowly along the shallow one. Rotating the ellipse changes which *coordinate axis* is stiff, not
    how stiff it is.
    ''')
    exercise(
        'build the landscape `quadratic_hessian`',
        1,
        4,
        8,
        r'''Implement $H=R\,\mathrm{diag}(\lambda_{min},\lambda_{max})R^T$ with
$R=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}$.
Require $0<\lambda_{min}\leq\lambda_{max}$; do not rotate the eigenvalues themselves.
Before running the test, sketch which direction has tight contours at 90 degrees.''',
        r'''
            def quadratic_hessian(lambda_min, lambda_max, rotation_deg=0.0):
                raise NotImplementedError('Construct the rotation and Hessian.')
        ''',
        r'''
            def quadratic_hessian(lambda_min, lambda_max, rotation_deg=0.0):
                if not (0 < lambda_min <= lambda_max):
                    raise ValueError('Need 0 < lambda_min <= lambda_max')
                angle = np.deg2rad(rotation_deg)
                R = np.array(
                    [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float64
                )
                return R @ np.diag([lambda_min, lambda_max]) @ R.T
        ''',
        r'''
            H = quadratic_hessian(1.0, 9.0, 90.0)
            np.testing.assert_allclose(H, np.diag([9.0, 1.0]), atol=1e-14)
            # At 45 degrees the shallow direction points along (1, 1).
            np.testing.assert_allclose(quadratic_hessian(1.0, 9.0, 45.0), [[5.0, -4.0], [-4.0, 5.0]])
            np.testing.assert_allclose(np.linalg.eigvalsh(quadratic_hessian(2.0, 7.0, 31.0)), [2.0, 7.0])
            assert np.allclose(H, H.T), 'A Hessian must be symmetric.'
            print('Exercise 1 passed: rotation preserves curvature, not axis labels.')
        ''',
        'Convert degrees to radians first. Matrix multiplication is @; elementwise multiplication gives the wrong landscape.',
        'two eigenvalues remain 1 and 9; at 90 degrees the diagonal is [9, 1].',
    )
    exercise(
        'one heavy-ball step `heavy_ball_step`',
        1,
        5,
        8,
        '''Return `(x_next, v_next)` without mutating either input. Accept a supplied noise vector;
this keeps the random-number generator outside the update. Work out the second test by hand:
nonzero initial velocity exposes an accidental normalized-momentum (the $(1-\\beta)$ convention) implementation.''',
        r'''
            def heavy_ball_step(x, v, H, eta, beta, noise):
                raise NotImplementedError('Update velocity before position.')
        ''',
        r'''
            def heavy_ball_step(x, v, H, eta, beta, noise):
                v_next = beta * np.asarray(v) + H @ np.asarray(x) + np.asarray(noise)
                x_next = np.asarray(x) - eta * v_next
                return x_next, v_next
        ''',
        r'''
            x = np.array([1.0, 0.0])
            v = np.zeros(2)
            x1, v1 = heavy_ball_step(x, v, np.diag([1.0, 9.0]), 0.1, 0.0, np.zeros(2))
            np.testing.assert_allclose(x1, [0.9, 0.0])
            assert np.isclose(0.5 * x1 @ np.diag([1.0, 9.0]) @ x1, 0.405)
            # The introduction's overshoot: along the stiff axis, eta = 0.25 lands at -1.25.
            np.testing.assert_allclose(
                heavy_ball_step([0.0, 1.0], v, np.diag([1.0, 9.0]), 0.25, 0.0, np.zeros(2))[0], [0.0, -1.25]
            )
            x2, v2 = np.array([1.0, -1.0]), np.array([2.0, 1.0])
            H2, noise2 = np.diag([2.0, 3.0]), np.array([0.2, -0.1])
            a, b = heavy_ball_step(x2, v2, H2, 0.1, 0.5, noise2)
            # Check the convention before comparing the numbers.
            wrong_v = 0.5 * v2 + 0.5 * (H2 @ x2 + noise2)
            assert not np.allclose(b, wrong_v), (
                'Your step scales the new gradient by (1 - beta). Give the gradient weight 1 here.'
            )
            np.testing.assert_allclose(b, [3.2, -2.6])
            np.testing.assert_allclose(a, [0.68, -0.74])
            np.testing.assert_array_equal(x, [1.0, 0.0])
            np.testing.assert_array_equal(v, [0.0, 0.0])
            print(
                'Exercise 2 passed: x1=(0.9,0), loss=0.405; momentum/noise convention and immutability checked.'
            )
        ''',
        'Compute the new velocity in a new array. Position uses that velocity, not the previous one. The gradient enters with weight 1, not 1 - beta.',
        'the worked example, the stiff-axis overshoot and the nonzero-velocity case all pass.',
    )
    md('''### From one step to a trajectory

Record the initial state as row zero. A run of `steps=3` must contain four states and four losses.
The initial update norm is zero, because no update occurred yet. Stop before storing a nonfinite
or over-budget candidate, retaining the valid prefix and an explicit reason. A stopped curve is
not evidence of convergence. A magnitude limit is a safety guard, not a mathematical stability test.''')
    exercise(
        'simulate, including honest stopping `simulate_student`',
        2,
        5,
        15,
        '''Implement the loop with `np.random.default_rng(seed)`, one two-component Gaussian draw
per step (even at sigma zero), and `v0=0`. Return arrays `states`, `losses`, `update_norms`
and a string `stop_reason`. Assume the starting point is finite and inside `max_norm`.
Reject nonfinite candidates and proposed states with norm exceeding `max_norm`.
Use `np.errstate` around candidate arithmetic so an unstable demonstration can stop cleanly.''',
        r'''
            def simulate_student(H, x0, eta, beta, steps, noise_std=0.0, seed=0, max_norm=1e6):
                raise NotImplementedError('Store the initial state, then implement the guarded loop.')
        ''',
        r'''
            def simulate_student(H, x0, eta, beta, steps, noise_std=0.0, seed=0, max_norm=1e6):
                x = np.array(x0, dtype=np.float64, copy=True)
                H = np.asarray(H, dtype=np.float64)
                if x.shape != (2,) or H.shape != (2, 2):
                    raise ValueError('This lesson uses two-dimensional states.')
                if steps < 0 or noise_std < 0 or not 0 <= beta < 1 or eta < 0:
                    raise ValueError('Invalid optimizer controls')
                v = np.zeros(2, dtype=np.float64)
                rng = np.random.default_rng(seed)
                states, losses, updates = [x.copy()], [float(0.5 * x @ H @ x)], [0.0]
                reason = 'completed'
                for _ in range(steps):
                    noise = rng.normal(0.0, noise_std, size=2)
                    with np.errstate(over='ignore', invalid='ignore'):
                        candidate, v_next = heavy_ball_step(x, v, H, eta, beta, noise)
                        loss = float(0.5 * candidate @ H @ candidate)
                        norm = float(np.linalg.norm(candidate))
                    if not np.all(np.isfinite(candidate)) or not np.isfinite(loss) or not np.isfinite(norm):
                        reason = 'nonfinite'
                        break
                    if norm > max_norm:
                        reason = 'max_norm'
                        break
                    updates.append(float(np.linalg.norm(candidate - x)))
                    states.append(candidate.copy())
                    losses.append(loss)
                    x, v = candidate, v_next
                return {
                    'states': np.array(states),
                    'losses': np.array(losses),
                    'update_norms': np.array(updates),
                    'stop_reason': reason,
                }
        ''',
        r'''
            run = simulate_student(np.diag([1.0, 9.0]), [1.0, 0.0], 0.1, 0.0, 3)
            np.testing.assert_allclose(run['states'][:, 0], [0.0 + 1.0, 0.9, 0.81, 0.729])
            np.testing.assert_allclose(run['losses'], 0.5 * np.array([1.0, 0.9, 0.81, 0.729]) ** 2)
            np.testing.assert_allclose(run['update_norms'], [0.0, 0.1, 0.09, 0.081])
            assert run['states'].shape == (4, 2) and run['stop_reason'] == 'completed'
            # At the minimum with zero velocity, only noise can move us.
            for seed in (12, 13):
                noisy = simulate_student(np.eye(2), [0.0, 0.0], 0.1, 0.4, 2, noise_std=0.2, seed=seed)
                first, second = np.random.default_rng(seed).normal(0.0, 0.2, size=(2, 2))
                x1 = -0.1 * first
                np.testing.assert_allclose(noisy['states'][1], x1)
                np.testing.assert_allclose(noisy['states'][2], x1 - 0.1 * (0.4 * first + x1 + second))
            short = simulate_student(np.eye(2), [1.0, 0.0], 4.0, 0.0, 100, max_norm=10.0)
            assert short['stop_reason'] == 'max_norm' and len(short['states']) == 3
            assert np.isfinite(short['losses']).all(), 'Never hide divergence behind clipped values.'
            print('Exercise 3 passed: analytic trajectory and truncated unstable prefix checked.')
        ''',
        'Draw noise inside the loop. Append only after checking the candidate; compare norms before changing x.',
        'four stored states; unstable candidate beyond norm 10 stops after [1, -3, 9].',
    )
    md(r'''
    **Summary of 1️⃣.** You built the landscape, the heavy-ball update and a simulator that reports how it stopped.
    The same $\eta$ shrinks one coordinate by 90% and another by 10%, and a too-large $\eta$ flips the sign of the
    stiff one. Next: when does that flipping blow up, and when does it die out?

    # 2️⃣ Stability, and the signature figure

    Follow one coordinate along an eigenvector of curvature $\lambda$. Turn off noise.
    Plain gradient descent multiplies that coordinate by $1-\eta\lambda$ each step.
    Try $\lambda=9$ and $\eta=0.15$. Starting at 1 gives $1,-0.35,0.1225,\ldots$.
    The sign tells you whether you crossed the bottom. The magnitude tells you how far away you are.

    ### What changes when the step remembers the last one?

    With momentum, substitute $\eta v_t=x_{t-1}-x_t$ into the update from Exercise 2.
    That gives $x_{t+1}=(1+\beta-\eta\lambda)x_t-\beta x_{t-1}$. Try a path of the form $x_t=r^t$.
    Substituting it gives the characteristic equation

    $$p(r)=r^2-(1+\beta-\eta\lambda)r+\beta=0.$$

    Each distinct root contributes a term proportional to $r^t$. If the roots coincide, the solution
    can also contain $t r^t$, so the first few steps may grow even when the path eventually shrinks.

    **Which number sets the pace?** Write $p(r)=(r-r_1)(r-r_2)$. The constant term gives
    $r_1r_2=\beta$. If $(1+\beta-\eta\lambda)^2<4\beta$, the roots are complex conjugates
    $a+bi$ and $a-bi$. Their product is $a^2+b^2$, the square of either root's magnitude. So

    $$|r_1|=|r_2|=\sqrt{\beta}.$$

    For example, take $\beta=1/4$ and $\eta\lambda=5/4$. The roots are $\pm i/2$.
    Both have real part zero, yet the coordinate keeps moving. The envelope halves per step.
    While the roots stay complex, changing $\eta$ changes how often the coordinate crosses zero.
    The envelope still decays at the same rate. Squaring the coordinate for the loss squares that rate.

    **When does every start converge?** We need both roots strictly inside the unit circle in every
    direction. For $0\leq\beta<1$ the complex pair already qualifies. For real roots, the product
    $\beta<1$ rules out both having magnitude at least one. Check the two ends of the interval:
    $p(1)=\eta\lambda$ and $p(-1)=2(1+\beta)-\eta\lambda$ must both be positive.
    On our positive-definite bowl the stiffest direction sets the upper limit,
    $0<\eta\lambda_{max}<2(1+\beta)$. At the upper limit a root is $-1$, so an oscillation can
    persist forever. With zero momentum the condition reduces to $0<\eta<2/\lambda_{max}$.
    Noise can keep the loss above zero even inside the stable range.
    ''')
    exercise(
        'independent stability oracle `stability_radius`',
        2,
        5,
        10,
        '''Implement the largest absolute characteristic root across the two eigenvalues.
Use `np.roots`, not the simulator. Explain why an oracle derived from the recurrence can
catch a time-stepping bug even if a short trajectory happens to look plausible.''',
        r'''
            def stability_radius(lambda_min, lambda_max, eta, beta):
                raise NotImplementedError('Find the two polynomial roots for each curvature.')
        ''',
        r'''
            def stability_radius(lambda_min, lambda_max, eta, beta):
                return float(
                    max(
                        abs(root)
                        for lam in (lambda_min, lambda_max)
                        for root in np.roots([1.0, -(1.0 + beta - eta * lam), beta])
                    )
                )
        ''',
        r'''
            assert np.isclose(stability_radius(1.0, 9.0, 0.1, 0.0), 0.9)
            assert np.isclose(stability_radius(1.0, 9.0, 2 / 9, 0.0), 1.0)
            assert stability_radius(1.0, 9.0, 0.3, 0.0) > 1.0
            # Both directions have complex roots here. Check the magnitude, including the imaginary part.
            np.testing.assert_allclose(stability_radius(1.0, 9.0, 0.3, 0.5), np.sqrt(0.5))
            boundary = simulate_student(np.diag([1.0, 9.0]), [0.0, 1.0], 2 / 9, 0.0, 8)
            np.testing.assert_allclose(boundary['losses'], np.full(9, 4.5))
            print('Exercise 4 passed: strict boundary, unstable GD and stable heavy ball distinguished.')
        ''',
        'The root magnitude, not its real part, determines decay. Complex conjugates can decay while oscillating.',
        'rho=0.9, equality rho=1, and unchanged boundary loss 4.5.',
    )
    md(r'''
    ### A worked example on a rotated bowl

    Take $\lambda\in\{0.7,6\}$, rotated by 57 degrees, with $\eta=0.39$, $\beta=0.35$ and start $(-0.8,1.1)$.
    Plain gradient descent would need $\eta<2/6=0.33$, and this $\eta$ is larger. With momentum the boundary is
    $\eta\lambda_{max}<2(1+\beta)$: here $0.39\times6=2.34$, against $2\times1.35=2.7$. So we expect the run to
    converge, and to oscillate on the way. Check it with your oracle and your simulator.
    ''')
    code(r'''
        worked = {
            'lambda_min': 0.7,
            'lambda_max': 6.0,
            'rotation_deg': 57.0,
            'eta': 0.39,
            'beta': 0.35,
            'steps': 100,
            'x0': [-0.8, 1.1],
        }
        H_worked = quadratic_hessian(worked['lambda_min'], worked['lambda_max'], worked['rotation_deg'])
        rho = stability_radius(worked['lambda_min'], worked['lambda_max'], worked['eta'], worked['beta'])
        run_worked = simulate_student(
            H_worked, worked['x0'], worked['eta'], worked['beta'], worked['steps']
        )
        gd_limit = 2 / worked['lambda_max']
        print(f"plain gradient descent needs eta < {gd_limit:.3f}; this run uses eta = {worked['eta']}")
        print(
            f"eta * lambda_max = {worked['eta'] * worked['lambda_max']:.2f}, against 2 * (1 + beta) = {2 * (1 + worked['beta']):.2f}"
        )
        print(
            f'spectral radius = {rho:.4f}  ->  {"converges" if rho < 1 else "does not converge"} from every start'
        )
        print(
            f"loss: {run_worked['losses'][0]:.4f} at step 0, {run_worked['losses'][-1]:.3e} at step {worked['steps']}; stop: {run_worked['stop_reason']}"
        )
        uphill = int(np.count_nonzero(np.diff(run_worked['losses']) > 0))
        print(f'steps on which the loss rose: {uphill} of {worked["steps"]}')
        assert rho < 1 and run_worked['losses'][-1] < 1e-6 * run_worked['losses'][0]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.semilogy(run_worked['losses'])
        ax.set(
            xlabel='step', ylabel='loss', title='Worked example: stable, yet the loss rises on some steps'
        )
        display(fig)
        plt.close(fig)
    ''')
    exercise(
        'rotate the whole experiment `rotate_experiment`',
        2,
        4,
        12,
        '''Does the tilt of a valley make it harder to descend?
First return `(H_rotated, x0_rotated)` for a counterclockwise rotation of the whole experiment.

Then write `compare_rotations`. Use your simulator to return three loss arrays in order, one for
the original run, one with the whole experiment rotated, and a control with only the bowl rotated.
Use the same learning rate, momentum and number of steps for all three. Leave noise off.
Which two curves do you expect to coincide?''',
        r'''
            def rotate_experiment(H, x0, rotation_deg):
                raise NotImplementedError('Apply a common orthogonal change of coordinates.')


            def compare_rotations(H, x0, rotation_deg, eta, beta, steps):
                raise NotImplementedError('Return the three loss curves, including the control.')
        ''',
        r'''
            def rotate_experiment(H, x0, rotation_deg):
                angle = np.deg2rad(rotation_deg)
                R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                return R @ H @ R.T, R @ np.asarray(x0)


            def compare_rotations(H, x0, rotation_deg, eta, beta, steps):
                Hr, xr = rotate_experiment(H, x0, rotation_deg)
                base = simulate_student(H, x0, eta, beta, steps)['losses']
                together = simulate_student(Hr, xr, eta, beta, steps)['losses']
                bowl_only = simulate_student(Hr, x0, eta, beta, steps)['losses']
                return base, together, bowl_only
        ''',
        r'''
            H = np.diag([1.0, 9.0])
            x0 = np.array([1.0, 0.5])
            # A positive quarter turn takes (x, y) to (-y, x).
            H90, x90 = rotate_experiment(H, x0, 90.0)
            np.testing.assert_allclose(x90, [-0.5, 1.0])
            np.testing.assert_allclose(H90, np.diag([9.0, 1.0]), atol=1e-14)
            Hr, xr = rotate_experiment(H, x0, 37.0)
            angle = np.deg2rad(37.0)
            np.testing.assert_allclose(xr, np.cos(angle) * x0 + np.sin(angle) * x90)
            a, b, control = compare_rotations(H, x0, 37.0, 0.12, 0.4, 40)
            np.testing.assert_allclose(a, simulate_student(H, x0, 0.12, 0.4, 40)['losses'])
            np.testing.assert_allclose(a, b, atol=1e-13)
            np.testing.assert_allclose(control, simulate_student(Hr, x0, 0.12, 0.4, 40)['losses'])
            assert not np.allclose(a, control), 'Keep the original start for the last run.'
            n1 = simulate_student(H, x0, 0.12, 0.4, 40, noise_std=0.2, seed=12)
            n2 = simulate_student(H, x0, 0.12, 0.4, 40, noise_std=0.2, seed=12)
            np.testing.assert_array_equal(n1['states'], n2['states'])
            print('Exercise 5 passed: rotation invariant; missing state rotation fails; seeded noise replays.')
        ''',
        'Imagine drawing the start on a transparent sheet over the contours. What moves if you turn both sheets? What if you turn just the contours?',
        'The fully rotated experiment preserves the loss at every step. Rotating only the bowl changes the loss.',
    )
    md(r'''
    ### Predict, then draw the signature figure

    The figure below compares plain gradient descent, heavy ball and heavy ball with noise on the same rotated
    landscape, next to controls that should fail. The left panel shows paths over contours; the middle panel
    shows the loss; the right panel shows the step size.

    **Make a prediction first:** at $\eta=0.12$ and $\beta=0.6$, which direction crosses zero first,
    the stiff one or the shallow one? Write down your answer before you run the next cell.
    ''')
    code(
        r'''
        H = quadratic_hessian(1.0, 9.0, 20.0)
        start = np.array([1.0, 0.7])
        runs = {
            'GD baseline': simulate_student(H, start, 0.12, 0.0, 90),
            'heavy ball': simulate_student(H, start, 0.12, 0.6, 90),
            'noise sigma=0.3': simulate_student(H, start, 0.12, 0.6, 90, 0.3, 7),
            'unstable eta=0.5': simulate_student(H, start, 0.5, 0.6, 90, max_norm=100.0),
            'zero learning rate': simulate_student(H, start, 0.0, 0.6, 90),
            'fixed optimum': simulate_student(H, [0.0, 0.0], 0.12, 0.6, 90),
        }
        signature_figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        grid = np.linspace(-1.5, 1.5, 160)
        xx, yy = np.meshgrid(grid, grid)
        points = np.stack([xx, yy], axis=-1)
        zz = 0.5 * np.einsum('...i,ij,...j->...', points, H, points)
        axes[0].contour(xx, yy, zz, levels=[0.02, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0], colors='0.75')
        for name, run in runs.items():
            state = run['states']
            steps = np.arange(len(state))
            zeros = int(np.count_nonzero(run['losses'] == 0))
            axes[0].plot(*state.T, '.-', markersize=2, label=name)
            positive = np.ma.masked_less_equal(run['losses'], 0.0)
            axes[1].plot(steps, positive, label=f'{name} (zero losses: {zeros})')
            axes[2].plot(steps, run['update_norms'], label=name)
        axes[0].set(
            xlim=(-1.5, 1.5),
            ylim=(-1.5, 1.5),
            xlabel='x[0]',
            ylabel='x[1]',
            title='Contour trajectory (fixed viewing window)',
        )
        axes[0].set_aspect('equal')
        axes[1].set(yscale='log', xlabel='step', ylabel='loss', title='Decay, noisy floor and failure')
        axes[2].set_yscale('symlog', linthresh=1e-5)
        axes[2].set(xlabel='step', ylabel='update norm', title='Displacement per step')
        axes[1].legend(fontsize=7)
        signature_figure.suptitle('Rotated quadratic, beta=0.6 except GD; eta=0.12 except where labelled')
        signature_figure.tight_layout()
        display(signature_figure)
        plt.close(signature_figure)
        print('Loss at the optimum (off the log scale):', runs['fixed optimum']['losses'].max())
        print(
            'Unstable stop:',
            runs['unstable eta=0.5']['stop_reason'],
            '| retained steps:',
            len(runs['unstable eta=0.5']['states']) - 1,
        )
    ''',
        ('signature-result',),
    )
    code(r'''
        # Which axis does what? Read the heavy-ball path in the Hessian's own eigenbasis.
        angle = np.deg2rad(20.0)
        shallow_axis = np.array([np.cos(angle), np.sin(angle)])
        stiff_axis = np.array([-np.sin(angle), np.cos(angle)])
        path = runs['heavy ball']['states']
        along = {'shallow': path @ shallow_axis, 'stiff': path @ stiff_axis}
        print('First three stiff coordinates:', along['stiff'][:3])
        for name, coordinate in along.items():
            crossings = np.flatnonzero(np.sign(coordinate[1:]) != np.sign(coordinate[:-1])) + 1
            print(
                f'{name:8s}: first crossing of zero at step {crossings[0]}, {len(crossings)} crossings in 90 steps;'
                f' |coordinate| at step 0, 45, 90 = {abs(coordinate[0]):.3f}, {abs(coordinate[45]):.1e}, {abs(coordinate[90]):.1e}'
            )
    ''')
    code(r'''
        base, together, bowl_only = compare_rotations(H, start, 43.0, 0.12, 0.6, 90)
        replay = simulate_student(H, start, 0.12, 0.6, 90, 0.3, 7)
        controls = {
            'zero learning rate': np.all(runs['zero learning rate']['states'] == start),
            'fixed optimum': np.all(runs['fixed optimum']['losses'] == 0),
            'rotation': np.allclose(together, base) and not np.allclose(bowl_only, base),
            'noise reproducibility': np.array_equal(replay['states'], runs['noise sigma=0.3']['states']),
            'unstable step': runs['unstable eta=0.5']['stop_reason'] == 'max_norm',
        }
        assert all(controls.values()), controls
        print('Largest loss change when both turn:', np.max(np.abs(together - base)))
        print('Largest loss change when only the bowl turns:', np.max(np.abs(bowl_only - base)))
        print('Final noisy loss:', runs['noise sigma=0.3']['losses'][-1])
        print(
            f"Final loss after 90 steps: gradient descent {runs['GD baseline']['losses'][-1]:.1e}, heavy ball {runs['heavy ball']['losses'][-1]:.1e}"
        )
    ''')
    md(r'''The orange loss sometimes rises between steps. How can you tell whether the oscillations are dying out?

<details><summary>Answer</summary>

Look along the bowl's own axes. The stiff coordinate starts at $0.316$, crosses zero at step 1 and
moves from $-0.025$ to $-0.203$ on step 2. That first crossing makes sense because
$\eta\lambda=0.12\times9=1.08$. The first step travels farther than the distance to the bottom.
The shallow coordinate first crosses at step 8.

Over 90 steps the stiff coordinate crosses 35 times and the shallow one only 8 times. Both pairs
of roots are complex, so both envelopes shrink by a factor $\sqrt{\beta}\approx0.77$ per step.
By step 90 the two magnitudes are $1.8\times10^{-11}$ and $3.6\times10^{-11}$.
An upward step fits comfortably inside a shrinking envelope.

In the middle panel, plain gradient descent (blue) ends at a loss of $7.1\times10^{-11}$.
Heavy ball (orange) reaches $2.1\times10^{-21}$. Noise (green) keeps the loss near $10^{-2}$.
The red run leaves the contour panel's viewing window at step 2. The simulator still records the
path through step 5. The next proposal has norm about 155, beyond the limit of 100.

</details>

The zero-learning-rate run stays at the start. The run started at the minimum stays there too,
with a loss of zero throughout. A log axis cannot display zero, so check the printed value below
the figure. Your two rotations show why moving the starting point with the bowl matters.

### Exercise - Falsify your explanation (no code)

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.
> ```

A friend claims that if the spectral radius exceeds one, *every* trajectory diverges. Use
$H=\mathrm{diag}(1,9)$, $\eta=0.3$, $\beta=0$ and zero noise. Find a starting point away from the
minimum that converges anyway. Now give the stiff coordinate a starting value of $10^{-6}$.
How many steps until its absolute value first exceeds 1? Predict before running the cell below.

<details><summary>Hint</summary>

Write one scalar recurrence for each axis. A zero coordinate stays zero.

</details>

<details><summary>Answer</summary>

Start at $(1,0)$. The shallow coordinate shrinks by a factor $0.7$ each step. The stiff coordinate
has multiplier $1-0.3\times9=-1.7$, but multiplying zero by it still gives zero. Starting at
$(1,10^{-6})$ gives a stiff coordinate of magnitude $10^{-6}(1.7)^t$. This first exceeds one
at step 27. A single shrinking trajectory can hide an unstable direction.

</details>''')
    code(r'''
        # A deliberately falsifiable claim: all starts diverge above the global GD boundary.
        H_counter = np.diag([1.0, 9.0])
        aligned = simulate_student(H_counter, [1.0, 0.0], 0.3, 0.0, 50)
        perturbed = simulate_student(H_counter, [1.0, 1e-6], 0.3, 0.0, 50)
        assert stability_radius(1.0, 9.0, 0.3, 0.0) > 1.0
        assert aligned['losses'][-1] < aligned['losses'][0]
        assert perturbed['losses'][-1] > perturbed['losses'][0]
        assert np.flatnonzero(np.abs(perturbed['states'][:, 1]) > 1)[0] == 27
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.semilogy(aligned['losses'], label='exactly shallow-axis start')
        ax.semilogy(perturbed['losses'], label='stiff-axis component 1e-6')
        ax.set(
            xlabel='step',
            ylabel='loss',
            title='Counterexample: global instability versus one initial state',
        )
        ax.legend()
        fig.tight_layout()
        display(fig)
        plt.close(fig)
    ''')
    md('''## Independent reference comparison

The taught method above is your implementation. Only now import the package reference to check
it on a new ordinary deterministic configuration. Agreement between implementations is a useful
engineering check; the hand-computed cases and characteristic-root derivation provide independent
mathematical evidence.''')
    code(
        r'''
        from arena_ext.mastery.quadratic import QuadraticConfig, simulate, spectral_radius

        reference_config = QuadraticConfig(
            lambda_min=0.8,
            lambda_max=4.0,
            angle_deg=23.0,
            eta=0.07,
            beta=0.4,
            steps=13,
            x0=(0.3, -0.7),
            noise_std=0.0,
            seed=0,
        )
        reference = simulate(reference_config)
        own = simulate_student(quadratic_hessian(0.8, 4.0, 23.0), [0.3, -0.7], 0.07, 0.4, 13)
        np.testing.assert_allclose(own['states'], reference.states, atol=1e-13)
        np.testing.assert_allclose(own['losses'], reference.losses, atol=1e-13)
        np.testing.assert_allclose(own['update_norms'], reference.update_norms, atol=1e-13)
        print('Independent package parity: states, losses and update norms agree.')
    ''',
        ('reference-comparison',),
    )
    md('''## Try it yourself

Change one cause at a time and see what happens. Before you run, write down which axis will overshoot and
whether the envelope should decay. Try doubling both curvatures and halving eta: deterministic paths should agree
step for step. For noise, decide whether the gradient scale should also change to preserve that invariance. The seed
fixes one noise realization; changing it is a new experiment.

Use the optimizer lab for step-by-step playback. To reproduce the signature run, set η to 0.12 and β to 0.6.
In **Advanced settings**, set the curvatures to 1 and 9, the angle to 20°, the start to (1, 0.7),
noise to 0 and the number of steps to 90.
In a full checkout, run this from the repository root.

```bash
uv run --no-sync --offline streamlit run mastery_hub/app.py --server.address=127.0.0.1 --server.port=18506 --server.headless=true --browser.gatherUsageStats=false
```

With the separate study environment, replace `uv run --no-sync --offline` with `.venv-study/bin/python -m`.
Open [the lab](http://127.0.0.1:18506/).''')
    code(
        r'''
        # Edit one value at a time. This cell is CPU arithmetic only.
        play = {
            'lambda_min': 1.0,
            'lambda_max': 9.0,
            'rotation_deg': 20.0,
            'eta': 0.12,
            'beta': 0.6,
            'noise_std': 0.0,
            'seed': 7,
            'steps': 90,
            'x0': [1.0, 0.7],
        }
        play_H = quadratic_hessian(play['lambda_min'], play['lambda_max'], play['rotation_deg'])
        play_run = simulate_student(
            play_H, play['x0'], play['eta'], play['beta'], play['steps'], play['noise_std'], play['seed']
        )
        selected_step = min(10, len(play_run['states']) - 1)  # inspect a different step by changing this
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(play_run['losses'], label='your experiment')
        ax.scatter([selected_step], [play_run['losses'][selected_step]], label=f'step {selected_step}')
        ax.set(xlabel='step', ylabel='loss', title='Play: observed loss (linear scale, zeros preserved)')
        ax.legend()
        display(fig)
        plt.close(fig)
        print('Selected state:', play_run['states'][selected_step], '| stop:', play_run['stop_reason'])
    ''',
        ('play-cell',),
    )
    md(r'''
    **Summary of 2️⃣.**

    - Exercise 4 found a constant loss at the upper boundary. The rotated bowl with curvature 6 showed
      how momentum lets a larger learning rate converge, even with occasional increases in loss.
    - Exercise 5 changed the angle. Turning the start and the bowl together preserved every loss.
      Turning just the bowl changed where the run began relative to the stiff axis.
    - In the figure, heavy ball's envelope shrank while its noisy twin levelled off. The rerun with
      the same seed reproduced that noisy curve. It takes new seeds to tell how typical it was.

    # 🎯 Held-out Quiz

    You have built a simulator and used it on one landscape. Six experiments follow that you have not run. Before you
    see them, predict them.

    This is how Stanford's CS 312 *[Deep Learning Alchemy](https://deep-learning-alchemy.github.io/)* tests
    understanding: if you understand a system, you can say what it will do in a setting you have not tried. A wrong
    answer is not a failure. It is the most useful thing that can happen here, because it shows which part of
    your picture is off.

    **How it works.**

    1. Each question shows its change as a diff against a call you ran in this notebook.
    2. Write your answers, and one sentence of reasoning for each, in the answer cell. The reasoning should name a
       result from this lesson. Do not run new experiments first.
    3. Run `quiz.score(my_answers)`, then open the **Reveal** dropdowns. Each has the real numbers and what a good
       mental model would have said.

    **Difficulty** says how far a question takes you from what you ran. **Easy** is something you built, used on
    the case it was designed for. **Medium** is one setting turned beyond the range you ran. **Hard** is a regime
    you never saw, or a number rather than a direction.

    **Scoring.** Only the correct interval earns points. A
    ranking gives one point for every pair of runs you put in the right order; write `=` when you think two runs
    land within 0.5 of each other on the stated scale. There are 22 points in total. Scoring happens locally.
    Your answers stay in your copy of the notebook.

    > ```yaml
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 25 minutes on this quiz.
    > ```

    Every question is a change to the signature run, `simulate_student(H, start, .12, .6, 90)` with
    `H = quadratic_hessian(1., 9., 20.)` and `start = [1., .7]`, unless it says otherwise.

    ## Q1. Turn the whole experiment &nbsp;·&nbsp; Easy &nbsp;·&nbsp; 2 points

    **From the lesson.** In Exercise 5 you rotated the Hessian and the start together and compared losses.

    **This question changes.** The angle. We rotate the whole experiment to 75 degrees: the Hessian and the start.

    ```diff
    - H = quadratic_hessian(1., 9., 20.);  start = [1., .7]
    + H, start = rotate_experiment(quadratic_hessian(1., 9., 20.), [1., .7], 55.)   # 75 degrees in all
    ```

    After 90 steps, is the final loss **lower**, the **same** (within 1% relative) or **higher** than the signature
    run's?

    ## Q2. Four momenta &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 6 points

    **From the lesson.** The signature run uses $\beta=0.6$ at $\eta=0.12$, and Exercise 4's oracle says momentum
    changes the decay rate in each eigendirection.

    **This question changes.** The momentum. We run four values at the same $\eta$.

    ```diff
    - simulate_student(H, start, .12, .6, 90)
    + simulate_student(H, start, .12, beta, 90)      # beta = 0 (A), .3 (B), .6 (C), .9 (D)
    ```

    **Rank the final loss** of **A** ($\beta=0$), **B** ($0.3$), **C** ($0.6$) and **D** ($0.9$), lowest first, for
    example `A < B = C < D`. Use `=` for runs whose $\log_{10}$ final loss is within 0.5 of each other.

    ## Q3. A bigger step &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

    **From the lesson.** The signature run takes 26 steps to bring the loss below $10^{-6}$ (the first step at which
    it is below that).

    **This question changes.** The learning rate. We nearly double it.

    ```diff
    - simulate_student(H, start, .12, .6, 90)
    + simulate_student(H, start, .25, .6, 200)
    ```

    How many steps until the loss first falls below $10^{-6}$?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | 13 or fewer | 14 to 20 | 21 to 32 | 33 to 60 | more than 60, or never |

    ## Q4. Noise and momentum &nbsp;·&nbsp; Medium &nbsp;·&nbsp; 3 points

    **From the lesson.** The noisy run in the signature figure sits on a floor instead of decaying to zero.

    **This question changes.** The run, its momentum, and how long we watch. We add noise $\sigma=0.3$ at
    $\beta=0.6$ and at $\beta=0.9$, run 1,000 steps from seeds 0 to 19, average the loss over steps 300 to 1000 for each
    seed, and average over the seeds.

    ```diff
    - simulate_student(H, start, .12, .6, 90)
    + simulate_student(H, start, .12, beta, 1000, noise_std=.3, seed=seed)    # beta .6 then .9
    ```

    The ratio (mean loss at $\beta=0.9$) / (mean loss at $\beta=0.6$) is in:

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 1 | 1 to 2 | 2 to 3 | 3 to 6 | 6 or more |

    ## Q5. The upper stability boundary &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

    **From the lesson.** Exercise 4 gave the boundary $\eta\lambda_{max}<2(1+\beta)$, and you saw it at $\beta=0$
    and $\beta=0.6$.

    **This question changes.** The momentum, to a value you have not tried, and what we ask for: a number.

    ```diff
    - stability_radius(1., 9., .12, .6) < 1          # is this step size stable?
    + sup { eta : stability_radius(1., 9., eta, .9) < 1 }    # how large can eta get?
    ```

    The upper boundary of stable step sizes at $\beta=0.9$ (with $\lambda\in\{1,9\}$) is in:

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.1 | 0.1 to 0.2 | 0.2 to 0.3 | 0.3 to 0.4 | 0.4 or more |

    ## Q6. A longer valley &nbsp;·&nbsp; Hard &nbsp;·&nbsp; 4 points

    **From the lesson.** In Exercise 1 the ratio of curvatures was $\kappa=\lambda_{max}/\lambda_{min}=9$, and momentum
    let you take larger steps on it.

    **This question changes.** We lengthen the valley and tune each optimizer to minimize its
    worst-case spectral radius. How well does that long-run criterion predict a race to a fixed loss?

    ```diff
    - H = quadratic_hessian(1., 9., 20.)         # kappa = 9, eta = .12, beta = .6
    + H = quadratic_hessian(1., 100., 20.)       # kappa = 100, minimize the worst-case spectral radius
    ```

    For both valleys use $\eta=2/(1+\kappa)$ and $\beta=0$ for gradient descent.
    For heavy ball take $\eta=4/(1+\sqrt{\kappa})^2$ and $\beta=((\sqrt{\kappa}-1)/(\sqrt{\kappa}+1))^2$.
    Both use the same starting point as the signature run and zero initial velocity.

    Count the steps each tuned optimizer needs to bring the loss below $10^{-6}$ times its starting loss, and take the
    ratio (gradient-descent steps) / (heavy-ball steps). At $\kappa=9$ the same tuning needs 31 and 14 steps, a
    ratio of 2.2. At $\kappa=100$ the ratio is in:

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 4 | 4 to 8 | 8 to 12 | 12 to 16 | 16 or more |

    ## Your answers

    Fill in the cell below, every answer and one sentence of reasoning for each, before you open any Reveal.
    Run the answer cell to keep your predictions in memory.

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    ''')
    code(
        r'''
        my_answers = {
            "Q1": "",  # "lower", "same" or "higher"
            "Q2": "",  # e.g. "A < B = C < D"
            "Q3": "",  # "a" to "e"
            "Q4": "",  # "a" to "e"
            "Q5": "",  # "a" to "e"
            "Q6": "",  # "a" to "e"
        }
        my_reasons = {  # one sentence each: which result from this lesson are you relying on?
            "Q1": "",
            "Q2": "",
            "Q3": "",
            "Q4": "",
            "Q5": "",
            "Q6": "",
        }
    ''',
        ('quiz-answers',),
    )
    md('The key is in the next cell. Run it after making all six predictions.')
    code(
        r'''
        from quiz import Interval, Quiz, Ranking, Word

        quiz = Quiz(
            {
                "Q1": Word("same", points=2, choices=("lower", "same", "higher")),
                "Q2": Ranking("C < B < A < D"),
                "Q3": Interval("c", points=3),
                "Q4": Interval("d", points=3),
                "Q5": Interval("e", points=4),
                "Q6": Interval("b", points=4),
            }
        )
        quiz.score(my_answers)
    ''',
        ('quiz-score',),
    )
    md(r'''
    ## Reveal

    <details>
    <summary>Reveal - Q1: turn the whole experiment</summary>

    After 90 steps the final loss is **2.1313e-21** at 20 degrees and **2.1313e-21** with everything turned to 75 degrees. They differ by a relative 4.4e-15, which is floating-point rounding. **Answer: same.**

    **The mental model.** Rotating the Hessian and the start together is a change of coordinates, not a change of problem. Exercise 5 showed it: $R H R^T$ and $R x_0$ describe the same bowl from a turned head, so the loss curve is the same and only the plotted path moves. If you chose lower or higher, you probably read the tilt of the contours as part of the dynamics. The experiment that does change the loss is the one you rotated by halves: the Hessian turned and the start left behind, which is the control Exercise 5's test uses.

    </details>

    <details>
    <summary>Reveal - Q2: four momenta</summary>

    | run | $\beta$ | $\log_{10}$ final loss after 90 steps | spectral radius at $\eta=0.12$ |
    | --- | --- | --- | --- |
    | A | 0 | -10.15 | 0.880 |
    | B | 0.3 | -16.57 | 0.809 |
    | C | 0.6 | -20.67 | 0.775 |
    | D | 0.9 | -4.29 | 0.949 |

    No two are within 0.5 of each other. **Answer: `C < B < A < D`.**

    **The mental model.** The root of largest magnitude sets the long-run rate here. A coordinate
    with envelope proportional to $\rho^t$ contributes loss on the scale of $\rho^{2t}$.
    Plain gradient descent (A) is held back by the shallow direction. Some momentum (B, C) speeds it up.
    At $\beta=0.6$ both directions have complex roots. Their magnitude $\sqrt{\beta}$ increases as
    you turn momentum up further. For D it is $\sqrt{0.9}=0.949$, slower than A's 0.880.
    If you put D lowest, you may have assumed that extra momentum always helps.

    </details>

    <details>
    <summary>Reveal - Q3: a bigger step</summary>

    The signature run needs **26** steps to get the loss below $10^{-6}$. At $\eta=0.25$ it needs **27**. The spectral radius is 0.7746 at both step sizes, and $\sqrt{0.6}=0.7746$. **Answer: c** (21 to 32).

    **The mental model.** Both directions have complex roots at both step sizes.
    The oscillation frequency changes, so the first crossing of a threshold can shift.
    The envelope keeps the same decay rate $\sqrt{\beta}$, as you derived before Exercise 4.
    The larger step still satisfies the stability condition because $0.25\times9=2.25<3.2$.
    If you chose a or b, check which part of the gradient-descent argument depended on having a real root.

    </details>

    <details>
    <summary>Reveal - Q4: noise and momentum</summary>

    Averaged over steps 300 to 1000 and then over 20 seeds, the loss is **0.0170** at $\beta=0.6$ (seed SD 0.0008) and **0.0653** at $\beta=0.9$ (seed SD 0.0058). The ratio is **3.84**. **Answer: d** (3 to 6).

    **The mental model.** Without noise, $\beta=0.9$ was the slowest run in Q2. With noise it gives the higher floor here, because momentum accumulates the noise: the velocity is a running sum of past gradients, so a noise kick keeps pushing for about $1/(1-\beta)$ steps. As a rule of thumb (not derived here), the floor scales with that effective step, and $\frac{1/(1-0.9)}{1/(1-0.6)}=4$, close to the 3.84 measured. If you chose a, check the convention in Exercise 2. We sum past gradients without the $(1-\beta)$ factor that normalizes an exponential average. Each noise kick has mean zero, but its contribution to the variance of the update accumulates. Compare the seed spread with the gap between the two means.

    </details>

    <details>
    <summary>Reveal - Q5: the upper stability boundary</summary>

    The boundary $\eta\lambda_{max}<2(1+\beta)$ gives $\eta<2(1.9)/9=$ **0.4222**. The oracle agrees: the spectral radius is 0.9487 just below that step size and 1.0301 just above, and it is 2.189 at $\eta=0.5$. **Answer: e** (0.4 or more).

    **The mental model.** Exercise 4 gave you the boundary as a formula, so the question needs one substitution: $\beta=0.9$ into $2(1+\beta)/\lambda_{max}$. Plain gradient descent has its upper boundary at $2/9\approx0.222$, and momentum nearly doubles that. At the upper boundary the stiff mode has a root of $-1$, so it keeps oscillating. The stable interval is open and there is no largest stable step. If you chose c or d, check whether you used the $\beta=0$ or the $\beta=0.6$ boundary from the lesson.

    </details>

    <details>
    <summary>Reveal - Q6: a longer valley</summary>

    | $\kappa$ | gradient descent steps | heavy-ball steps | ratio |
    | --- | --- | --- | --- |
    | 9 | 31 | 14 | 2.2 |
    | 100 | 346 | 58 | 6.0 |

    **Answer: b** (4 to 8). The tuned per-step rates at $\kappa=100$ are 0.980 for gradient descent and 0.818 for heavy ball, and the ratio of their logs rounds to 10.0.

    **The mental model.** Tuned momentum turns the rate $\frac{\kappa-1}{\kappa+1}$ into $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$, so the gain grows with $\kappa$: measured in rates it is about 10 at $\kappa=100$. Measured in steps to $10^{-6}$ the gain is smaller, 6.0, because the tuned heavy ball sits on a double root, where the error decays like $t\rho^t$ instead of $\rho^t$, which costs extra steps. If you chose c, you used the asymptotic ratio and forgot that factor of $t$. If you chose a, you took the $\kappa=9$ ratio of 2.2 to be typical.

    </details>

    ## What this quiz tested

    - **Rotation changes coordinates, not the problem** (Q1). The loss curve of a whole rotated experiment is the original's.
    - **Momentum has a sweet spot** (Q2, Q3). With complex roots the envelope shrinks by $\sqrt\beta$ per step. Increasing momentum can slow that decay.
    - **Noise raises the floor more when momentum is large** (Q4). The speed-up and the noise cost come from the same accumulation.
    - **The boundary is a formula you can solve** (Q5): $\eta<2(1+\beta)/\lambda_{max}$, and momentum can at most double it.
    - **A rate ratio is not a step-count ratio** (Q6). Tuned momentum gains more on a longer valley, but by less than its asymptotic rate suggests.

    ## Try it yourself - reproduce one result

    Optional. Check Q3 with your own simulator. Does the first step below the threshold match the Reveal?
    Then change the step size again and predict whether the count will stay close.
    ''')
    code(r'''
        check_loss = simulate_student(H, start, 0.25, 0.6, 200)['losses']
        hits = np.flatnonzero(check_loss < 1e-6)
        print("First step below the threshold:", int(hits[0]) if len(hits) else "none")
    ''')
    md('''
    ## The runs behind this quiz

    This cell runs all six experiments with the reference simulator. Use the six panels to compare
    the shapes of the curves, especially the first few steps in Q6.
    ''')
    code(
        r'''
        def letter(value, edges):
            """Which of five intervals a-e the value falls in, for four ascending edges."""
            return "abcde"[sum(value >= edge for edge in edges)]


        def losses(steps=90, **settings):
            """Reference-simulator losses for the signature run with some settings changed."""
            base = {
                'lambda_min': 1.0,
                'lambda_max': 9.0,
                'angle_deg': 20.0,
                'x0': (1.0, 0.7),
                'eta': 0.12,
                'beta': 0.6,
                'steps': steps,
            }
            return simulate(QuadraticConfig(**{**base, **settings})).losses


        def first_below(curve, threshold):
            """First step at which the loss is below the threshold, or None."""
            hits = np.flatnonzero(curve < threshold)
            return int(hits[0]) if len(hits) else None


        def radius(eta, beta):
            """Largest characteristic-root magnitude over the two curvatures 1 and 9."""
            config = QuadraticConfig(lambda_min=1.0, lambda_max=9.0, eta=eta, beta=beta)
            return spectral_radius(config)


        # Q1: rotate the whole experiment to 75 degrees (Hessian and start together)
        rot55 = np.array(
            [
                [np.cos(np.deg2rad(55.0)), -np.sin(np.deg2rad(55.0))],
                [np.sin(np.deg2rad(55.0)), np.cos(np.deg2rad(55.0))],
            ]
        )
        q1_base = losses()
        q1_turned = losses(angle_deg=75.0, x0=tuple(rot55 @ [1.0, 0.7]))
        q1_relative = abs(q1_turned[-1] - q1_base[-1]) / q1_base[-1]
        q1_word = "same" if q1_relative < 0.01 else ("lower" if q1_turned[-1] < q1_base[-1] else "higher")
        print(
            f"Q1: final loss {q1_base[-1]:.4e} (20 degrees) and {q1_turned[-1]:.4e} (75 degrees); relative difference {q1_relative:.1e}"
        )

        # Q2: four momenta at eta = .12
        q2_curves = {name: losses(beta=beta) for name, beta in zip("ABCD", [0.0, 0.3, 0.6, 0.9])}
        q2_logs = {name: float(np.log10(curve[-1])) for name, curve in q2_curves.items()}
        print(
            "Q2: log10 final loss "
            + ", ".join(
                f"{name} (beta {b}) {q2_logs[name]:.2f}" for name, b in zip("ABCD", [0, 0.3, 0.6, 0.9])
            )
        )
        print(
            "Q2: spectral radius at eta .12 "
            + ", ".join(f"{name} {radius(0.12, b):.3f}" for name, b in zip("ABCD", [0, 0.3, 0.6, 0.9]))
        )

        # Q3: eta .25
        q3_base = first_below(q1_base, 1e-6)
        q3_curve = losses(steps=200, eta=0.25)
        q3_steps = first_below(q3_curve, 1e-6)
        print(
            f"Q3: steps until loss < 1e-6: {q3_base} at eta .12, {q3_steps} at eta .25; spectral radius {radius(0.12, 0.6):.4f} and {radius(0.25, 0.6):.4f}; sqrt(beta) = {np.sqrt(0.6):.4f}"
        )

        # Q4: noise sigma .3, beta .6 versus .9, steps 300-1000, 20 seeds
        q4 = {}
        for beta in (0.6, 0.9):
            per_seed = [
                losses(steps=1000, beta=beta, noise_std=0.3, seed=seed)[300:].mean() for seed in range(20)
            ]
            q4[beta] = (float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)))
        q4_ratio = q4[0.9][0] / q4[0.6][0]
        print(
            f"Q4: mean loss {q4[0.6][0]:.4f} (beta .6, seed SD {q4[0.6][1]:.4f}) and {q4[0.9][0]:.4f} (beta .9, seed SD {q4[0.9][1]:.4f}); ratio {q4_ratio:.2f}"
        )

        # Q5: upper stability boundary at beta .9
        q5_edge = 2 * (1 + 0.9) / 9.0
        assert radius(q5_edge * 0.999, 0.9) < 1 <= radius(q5_edge * 1.001, 0.9), (
            "the closed form should sit on the oracle's boundary"
        )
        print(
            f"Q5: upper stability boundary at beta .9 is 2(1+beta)/lambda_max = {q5_edge:.4f} (radius just below {radius(q5_edge * 0.999, 0.9):.4f}, just above {radius(q5_edge * 1.001, 0.9):.4f}; at eta .5: {radius(0.5, 0.9):.3f})"
        )


        # Q6: kappa 100, tuned gradient descent and heavy ball, steps to 1e-6 of the starting loss
        def tuned_steps(kappa):
            s = np.sqrt(kappa)
            gd = losses(steps=1000, lambda_max=float(kappa), eta=2 / (1.0 + kappa), beta=0.0)
            hb = losses(
                steps=1000,
                lambda_max=float(kappa),
                eta=4 / (1 + s) ** 2,
                beta=float(((s - 1) / (s + 1)) ** 2),
            )
            return gd, hb, first_below(gd, 1e-6 * gd[0]), first_below(hb, 1e-6 * hb[0])


        q6_curves = {kappa: tuned_steps(kappa) for kappa in (9, 100)}
        for kappa, (_, _, gd_steps, hb_steps) in q6_curves.items():
            print(
                f"Q6: kappa {kappa}: gradient descent {gd_steps} steps, heavy ball {hb_steps} steps, ratio {gd_steps / hb_steps:.1f}"
            )
        q6_ratio = q6_curves[100][2] / q6_curves[100][3]
        gd_rate, hb_rate = (100 - 1) / (100 + 1), (np.sqrt(100) - 1) / (np.sqrt(100) + 1)
        print(
            f"Q6: kappa 100 per-step rates: gradient descent {gd_rate:.3f}, heavy ball {hb_rate:.3f}; ratio of their logs {np.log(hb_rate) / np.log(gd_rate):.1f}"
        )

        # one figure of all the quiz's runs
        quiz_figure, qaxes = plt.subplots(2, 3, figsize=(15, 8))
        qaxes[0, 0].semilogy(q1_base, label='20 degrees (signature run)')
        qaxes[0, 0].semilogy(q1_turned, '--', label='75 degrees, whole experiment')
        qaxes[0, 0].set(title='Q1: rotate everything', xlabel='step', ylabel='loss')
        for name, beta in zip("ABCD", [0.0, 0.3, 0.6, 0.9]):
            qaxes[0, 1].semilogy(np.maximum(q2_curves[name], 1e-30), label=f'{name}: beta {beta}')
        qaxes[0, 1].set(title='Q2: four momenta (floored at 1e-30)', xlabel='step', ylabel='loss')
        qaxes[0, 2].semilogy(q1_base, label=f'eta .12: {q3_base} steps')
        qaxes[0, 2].semilogy(q3_curve, label=f'eta .25: {q3_steps} steps')
        qaxes[0, 2].axhline(1e-6, color='k', ls=':', lw=1)
        qaxes[0, 2].set(
            title='Q3: a bigger step', xlabel='step', ylabel='loss', xlim=(0, 60), ylim=(1e-14, 10)
        )
        for beta, color in ((0.6, 'C0'), (0.9, 'C3')):
            qaxes[1, 0].semilogy(
                losses(steps=1000, beta=beta, noise_std=0.3, seed=0),
                color=color,
                alpha=0.6,
                lw=0.7,
                label=f'beta {beta}, seed 0',
            )
            qaxes[1, 0].axhline(q4[beta][0], color=color, ls='--', lw=1.5)
        qaxes[1, 0].set(
            title='Q4: noise floors (dashed: mean over steps 300-1000 and 20 seeds)',
            xlabel='step',
            ylabel='loss',
        )
        etas = np.linspace(0.02, 0.6, 300)
        qaxes[1, 1].plot(etas, [radius(e, 0.9) for e in etas], label='spectral radius at beta .9')
        qaxes[1, 1].axhline(1, color='k', ls=':', lw=1)
        qaxes[1, 1].axvline(q5_edge, color='C3', ls='--', label=f'2(1+beta)/lambda_max = {q5_edge:.3f}')
        qaxes[1, 1].set(
            title='Q5: where the radius crosses one',
            xlabel='eta',
            ylabel='spectral radius',
            ylim=(0.9, 1.15),
        )
        for name, color in (('gradient descent', 'C0'), ('heavy ball', 'C3')):
            curve = q6_curves[100][0 if name == 'gradient descent' else 1]
            qaxes[1, 2].semilogy(curve / curve[0], color=color, label=f'{name}, kappa 100')
        qaxes[1, 2].axhline(1e-6, color='k', ls=':', lw=1)
        qaxes[1, 2].set(
            title='Q6: tuned optimizers at kappa 100',
            xlabel='step',
            ylabel='loss / starting loss',
            xlim=(0, 400),
            ylim=(1e-12, 10),
        )
        for axis in qaxes.ravel():
            axis.legend(fontsize=7)
        quiz_figure.tight_layout()
        display(quiz_figure)
        plt.close(quiz_figure)

        # the written key must still be what these runs produce
        assert q1_word == quiz.questions["Q1"].key, "Q1 key has drifted"
        assert Ranking.from_values(q2_logs, eps=0.5).key_text == quiz.questions["Q2"].key_text, (
            "Q2 key has drifted"
        )
        assert letter(q3_steps, [14, 21, 33, 61]) == quiz.questions["Q3"].key, "Q3 key has drifted"
        assert letter(q4_ratio, [1, 2, 3, 6]) == quiz.questions["Q4"].key, "Q4 key has drifted"
        assert letter(q5_edge, [0.1, 0.2, 0.3, 0.4]) == quiz.questions["Q5"].key, "Q5 key has drifted"
        assert letter(q6_ratio, [4, 8, 12, 16]) == quiz.questions["Q6"].key, "Q6 key has drifted"
        print("The written key matches these runs.")
    ''',
        ('quiz-key-runs',),
    )
    md(r'''<details>
<summary>Help - how should I read this figure?</summary>

Top left is Q1: the loss curve of the whole experiment turned to 75 degrees (dashed orange) lies on the signature run's (blue). Top middle is Q2: the four momenta, with $\beta=0.6$ (green) lowest, then 0.3 (orange), then 0 (blue), and 0.9 (red) highest and jagged. Top right is Q3: the two step sizes fall at the same rate and cross the dotted $10^{-6}$ line one step apart. Bottom left is Q4: one noisy run for each momentum, with the dashed lines at the average floors, the red one about four times the blue. Bottom middle is Q5: the spectral radius is near 0.949 across the oscillatory range and then crosses 1 at the dashed line, $\eta=0.422$. Bottom right is Q6: at $\kappa=100$, tuned heavy ball (red) reaches the dotted line long before tuned gradient descent (blue).
</details>

# ☆ Bonus

## What this lesson doesn't show

The loss is globally quadratic and positive definite, noise is isotropic and independent (not data-dependent), and
stability is an asymptotic statement that does not promise monotone loss or fast convergence. Same-seed comparisons
are paired experiments, not independent samples. In a neural network the local Hessian changes along a trajectory,
gradients are minibatch estimates, and a projected 2-D trajectory can hide unstable directions. This notebook
runs no model, so it supports no claim about transformers, scaling laws or one optimizer beating another. Treat
it as the place to build the pictures, and check them on a real network before you rely on them.

## The $(1-\beta)$ momentum convention

With zero initial velocity, try an exponential moving average of the gradients,
$v\leftarrow\beta v+(1-\beta)g$. Keep the position update $x\leftarrow x-\eta v$.
How would you reproduce this trajectory using the original update $v\leftarrow\beta v+g$?
Try the smaller learning rate $\eta(1-\beta)$ in your simulator. Then use the condition
$\eta\lambda_{max}<2(1+\beta)$ to work out how the stability boundary moves.
''')
    code(r'''
        def simulate_ema(H, x0, eta, beta, steps):
            """The EMA convention, v <- beta v + (1 - beta) grad, x <- x - eta v."""
            x, v = np.array(x0, dtype=float), np.zeros(2)
            losses = [0.5 * x @ H @ x]
            for _ in range(steps):
                v = beta * v + (1 - beta) * (H @ x)
                x = x - eta * v
                losses.append(0.5 * x @ H @ x)
            return np.array(losses)


        H = quadratic_hessian(1.0, 9.0, 20.0)
        start = np.array([1.0, 0.7])
        ema = simulate_ema(H, start, 0.3, 0.6, 60)
        ours = simulate_student(H, start, 0.3 * (1 - 0.6), 0.6, 60)['losses']
        np.testing.assert_allclose(ema, ours, rtol=1e-9, atol=1e-30)
        print('EMA momentum at eta = .3 matches our update at eta * (1 - beta) =', 0.3 * (1 - 0.6))
    ''')
    md('''## Nesterov momentum

Nesterov momentum evaluates the gradient where the velocity is about to take you, not where you are:
$v\\leftarrow\\beta v+\\nabla L(x-\\eta\\beta v)$. Predict first: at $\\eta=0.12$ and $\\beta=0.9$, does looking ahead
give a smaller loss at steps 50, 100 and 200 than heavy ball?
''')
    code(r'''
        def simulate_nesterov(H, x0, eta, beta, steps):
            x, v = np.array(x0, dtype=float), np.zeros(2)
            losses = [0.5 * x @ H @ x]
            for _ in range(steps):
                v = beta * v + H @ (x - eta * beta * v)
                x = x - eta * v
                losses.append(0.5 * x @ H @ x)
            return np.array(losses)


        H = quadratic_hessian(1.0, 9.0, 20.0)
        start = np.array([1.0, 0.7])
        heavy = simulate_student(H, start, 0.12, 0.9, 200)['losses']
        nesterov = simulate_nesterov(H, start, 0.12, 0.9, 200)
        for name, curve in (('heavy ball', heavy), ('Nesterov', nesterov)):
            print(
                f'{name:10s}: loss at step 50 {curve[50]:.3e}, step 100 {curve[100]:.3e}, step 200 {curve[200]:.3e}'
            )
    ''')
    md('''## A nearly flat direction: stable can still be too slow

Make the shallow curvature tiny, say $\\lambda_{min}=0.01$, and keep $\\eta$ at 95% of the upper stability
boundary for the stiff direction. Use $\\lambda_{max}=9$ and $\\beta=0$. All roots are inside the unit circle, so every run converges, but how many steps does it need? Try it
with your own `simulate_student` and compare against the roots from `stability_radius`. The answer is why
people want momentum, preconditioning and adaptive step sizes at all.

## Open questions and further reading

- Where does the $\\sqrt\\beta$ decay rate of Q3 come from, and why does it not depend on $\\eta$ while every direction has complex roots?
- With noise, is there a best $\\beta$ for the floor, and is it the best $\\beta$ for the speed of decay?
- Read [Why Momentum Really Works](https://distill.pub/2017/momentum/) for the eigendirection picture,
  original ARENA 0.3 for optimizer implementations, and the CS 312 lectures and handout linked at the top.
''')
    return cells
