"""Build the Alchemy loss-geometry companion notebooks."""

from textwrap import dedent, indent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Return a self-contained exercises or solutions notebook as cells."""
    if kind not in ("exercises", "solutions"):
        raise ValueError(f"Unknown notebook kind: {kind}")
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

    def code(text, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(text).strip(), metadata=metadata))

    def exercise(name, signature, task, body, test, hint, minutes):
        md(f"""### Exercise - implement `{name}`

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to {minutes} minutes on this exercise.
> ```

{task}
""")
        solution = signature + "\n" + indent(dedent(body).strip(), "    ")
        source = (
            solution if kind == "solutions" else signature + "\n    raise NotImplementedError()"
        )
        code(source, "exercise-definition")
        code(test, "exercise-test")
        md(f"<details><summary>Hint</summary>\n\n{hint}\n\n</details>")
        if kind == "exercises":
            md(f"<details><summary>Solution</summary>\n\n```python\n{solution}\n```\n\n</details>")

    md("""
    # Loss landscapes of a trained network

    A small ReLU classifier learns to separate two tangled crescents. You get two checkpoints
    with identical predictions and very different weights. Is the straight line between them a
    safe way to move from one to the other? Would you trust a sharpness measurement to tell you?

    In this section you will:

    - change the coordinates of a trained ReLU net while keeping its input–output function fixed.
    - measure raw and transported loss slices and their curvature.
    - test interpolation barriers before and after aligning hidden units, including a known permutation control.
    - use the same gradient update in two coordinate systems, then compare ordinary SGD and Adam at fixed settings.

    **Prerequisites:** [ARENA 0.3 Optimization & Hyperparameters](https://learn.arena.education/chapter0_fundamentals/03_optimization/).
    You should know gradient descent, a linear layer, and how to take a gradient with PyTorch.
    """)

    md("""
    ## Setup

    This notebook runs locally on one CPU thread in under a minute. It generates every point and trains every model you
    see. Four independent draws have different jobs. Fit weights on TRAIN (seed 101), use unlabeled DEV inputs to match
    hidden units (seed 102), and score the figures on a fixed evaluation panel (seed 103). The quiz uses its own new
    scoring panel and changes the settings before you run it. Each draw has 256 points.
    """)
    code("""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch as t
    import torch.nn.functional as F

    t.set_num_threads(1)
    DTYPE = t.float64
    WIDTH = 24
    ROOT_MARKER = Path("infrastructure") / "extension" / "learner" / "quiz.py"
    root_dir = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / ROOT_MARKER).is_file())

    def moons(seed, n=256):
        rng = t.Generator().manual_seed(seed)
        y = t.arange(n, dtype=DTYPE) % 2
        a = np.pi * t.rand(n, dtype=DTYPE, generator=rng)
        x = t.stack(((1 - 2 * y) * a.cos() + y - 0.5,
                     (1 - 2 * y) * a.sin() + 0.45 * y - 0.225), dim=1)
        return x + 0.08 * t.randn(x.shape, dtype=DTYPE, generator=rng), y

    def unpack(theta):
        first, bias, last, offset = theta.split((2 * WIDTH, WIDTH, WIDTH, 1))
        return first.view(WIDTH, 2), bias, last, offset

    def pack(first, bias, last, offset):
        return t.cat((first.flatten(), bias, last, offset))

    def activated(theta, x):
        first, bias, _, _ = unpack(theta)
        return F.relu(x @ first.T + bias)

    def logits(theta, x):
        _, _, last, offset = unpack(theta)
        return activated(theta, x) @ last + offset

    def nll(theta, panel):
        x, y = panel
        return F.binary_cross_entropy_with_logits(logits(theta, x), y)

    def train(seed, steps=320):
        rng = t.Generator().manual_seed(seed)
        theta = 0.35 * t.randn(4 * WIDTH + 1, dtype=DTYPE, generator=rng)
        theta.requires_grad_()
        optimizer = t.optim.Adam([theta], lr=0.02)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            nll(theta, train_panel).backward()
            optimizer.step()
        return theta.detach()

    train_panel, dev_panel, scoring_panel = (moons(seed) for seed in (101, 102, 103))
    anchor, second = train(seed=7), train(seed=13)
    x, y = scoring_panel
    fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
    ax.scatter(*x[y == 0].T, s=12, color="#4477aa", label="Class 0")
    ax.scatter(*x[y == 1].T, s=12, color="#cc6677", label="Class 1")
    ax.set(title="An independent draw of the two crescents", xlabel="Input coordinate 1", ylabel="Input coordinate 2")
    ax.legend(frameon=False)
    plt.show()
    print("Held-out negative log-likelihood:", round(nll(anchor, scoring_panel).item(), 4))
    """)

    md(r"""
    ## 1 · Curvature in different units

    A ReLU unit receiving \(z=3\) sends \(3\) to the next layer. With outgoing weight 2, its contribution is 6.
    Scale its incoming weight and bias by 4 and divide its outgoing weight by 4. It now sends 12, but its contribution
    is still 6. The same cancellation works for negative inputs, where both activations are zero.

    Write the action on the flattened parameter vector as a positive diagonal map \(T\). The incoming weights and
    biases get factor \(c\), the outgoing weights get \(1/c\), and the output bias gets factor 1.
    This is an exact symmetry of the function at every parameter vector, including away from a checkpoint.
    """)
    exercise(
        "scale_vector",
        "def scale_vector(theta, factor):",
        "Return the elementwise multipliers for a flattened parameter vector of shape [4 * WIDTH + 1]. "
        "Broadcast the same positive factor to all hidden units. Return a tensor with the same dtype and shape as "
        "theta and raise `ValueError` for a nonpositive factor.",
        """
        if factor <= 0:
            raise ValueError("ReLU rescaling needs a positive factor.")
        first, bias, last, offset = unpack(theta)
        return pack(t.full_like(first, factor), t.full_like(bias, factor),
                    t.full_like(last, 1 / factor), t.ones_like(offset))
        """,
        """
        multipliers = scale_vector(anchor, 4)
        assert multipliers.shape == anchor.shape and multipliers.dtype == anchor.dtype
        t.testing.assert_close(multipliers[:3 * WIDTH], t.full((3 * WIDTH,), 4.0, dtype=DTYPE))
        t.testing.assert_close(multipliers[3 * WIDTH:-1], t.full((WIDTH,), 0.25, dtype=DTYPE))
        assert multipliers[-1].item() == 1
        t.testing.assert_close(logits(anchor, x), logits(anchor * multipliers, x))
        for invalid in (0, -2):
            try:
                scale_vector(anchor, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("A ReLU rescaling needs a strictly positive factor.")
        print("Rescaling test passed.")
        """,
        "Use unpack and pack to apply the multipliers to the same groups used by the forward pass.",
        7,
    )
    md(r"""
    ### Ask what happens after a nudge

    A direction \(v\) is a vector of small changes to the parameters. The directional curvature is the second
    derivative of \(L(\theta + a v)\) with respect to the scalar displacement \(a\) at zero. It is
    \(v^T H v\), with \(H\) the Hessian of the loss. To compute it, you only need the product \(Hv\).
    Differentiate once to get the gradient, take its dot product with \(v\), then differentiate that scalar.

    We'll nudge the first **outgoing** weight. After the rescaling, the same raw nudge multiplies an activation
    four times as big. To reproduce the original nudge, use \(Tv\) in the rescaled parameters.
    """)
    exercise(
        "hvp",
        "def hvp(loss, point, direction):",
        "Given a callable scalar loss and two equal-size one-dimensional tensors, return the Hessian–vector "
        "product at point. Include affine losses, whose gradient is constant. Keep the direction fixed. "
        "Leave the caller's tensor and any .grad fields untouched.",
        """
        local = point.detach().clone().requires_grad_()
        value = loss(local)
        if not value.requires_grad:
            return t.zeros_like(local)
        gradient, = t.autograd.grad(value, local, create_graph=True, allow_unused=True)
        if gradient is None or not gradient.requires_grad:
            return t.zeros_like(local)
        product, = t.autograd.grad(gradient @ direction.detach(), local, allow_unused=True)
        return t.zeros_like(local) if product is None else product
        """,
        """
        point = t.tensor([2., -1.], dtype=DTYPE)
        direction = t.tensor([-1., 2.], dtype=DTYPE)
        def polynomial(z):
            return 2 * z[0] ** 2 + 3 * z[0] * z[1] + z[1] ** 3
        t.testing.assert_close(hvp(polynomial, point, direction), t.tensor([2., -15.], dtype=DTYPE))
        flat = hvp(lambda z: 2 * z[0] - z[1], point, direction)
        t.testing.assert_close(flat, t.zeros_like(point))
        assert point.grad is None and not point.requires_grad
        print("Hessian–vector product test passed.")
        """,
        "Keep a graph for the first derivative. What happens when that derivative no longer depends on the input?",
        10,
    )
    md("""
    **Make a prediction first:** Compare raw nudges at the two checkpoints. What curvature ratio do you expect?
    Then transport the nudge to the new coordinates. Will the two entire loss slices agree or just their origins?
    """)
    code("""
    direction = t.zeros_like(anchor)
    direction[3 * WIDTH] = 1
    stretch = scale_vector(anchor, 4.0)
    stretched = anchor * stretch
    physical_direction = direction * stretch
    evaluation = lambda params: nll(params, scoring_panel)

    def curvature(point, v, panel=scoring_panel):
        return (v @ hvp(lambda params: nll(params, panel), point, v)).item()

    steps = t.linspace(-1.2, 1.2, 81, dtype=DTYPE)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    for ax, title, v in zip(axes, ("Same raw nudge", "Same transported nudge"),
                            (direction, physical_direction), strict=True):
        ax.plot(steps, [evaluation(anchor + a * direction) for a in steps], label="Original")
        ax.plot(steps, [evaluation(stretched + a * v) for a in steps], "--", label="Rescaled")
        ax.set(title=title, xlabel="Nudge coefficient", ylabel="Held-out NLL")
        ax.legend(frameon=False)
    plt.show()
    base_k = curvature(anchor, direction)
    raw_k = curvature(stretched, direction)
    transported_k = curvature(stretched, physical_direction)
    print(f"Curvature original={base_k:.6f}, rescaled raw={raw_k:.6f}, transported={transported_k:.6f}")
    """)

    md("""
    Which nudge gives the same loss path in both coordinate systems?

    <details><summary>Answer</summary>

    The outgoing activation is multiplied by four, so the raw outgoing-weight curvature is sixteen times larger
    at the rescaled checkpoint. The transported displacement divides the nudge by four and the whole loss curve
    comes back, including its curvature. A numerical nudge in one coordinate system need not represent the same
    change to the model in another. See the [ARENA optimizer exercises](https://learn.arena.education/chapter0_fundamentals/03_optimization/)
    for a refresher on directional steps.

    </details>

    **Summary.** Ask which displacement your curvature measurement holds fixed. An exact symmetry lets you check that
    question by computing the same path in two ways.
    """)

    md(r"""
    ## 2 · The straight line between two sets of weights

    Imagine two hidden units with the names A and B. Swap their names, including the weights that leave each
    unit, and the classifier computes the same function. The midpoint between the original and swapped parameter
    vectors averages A with B. Neither original contribution is guaranteed to survive this averaging.

    We'll evaluate the line \((1-a)\theta_A + a\theta_B\), with \(a\) increasing from 0 to 1.
    At each grid point, subtract the height of the line joining the endpoint losses from the actual loss.
    Our **barrier** is the largest of these sampled differences.
    Using this reference lets us distinguish a hump from an endpoint that already has higher loss.
    """)
    exercise(
        "interpolation",
        "def interpolation(left, right, fractions, loss):",
        "Evaluate the given scalar loss on the line between left and right at each supplied fraction. Fractions "
        "include 0 and 1 as the first and last entries. Return the loss tensor and the maximum excess above the "
        "linear interpolation of endpoint losses.",
        """
        values = t.stack([loss(t.lerp(left, right, a)) for a in fractions])
        chord = t.lerp(values[0], values[-1], fractions)
        return values, (values - chord).max().item()
        """,
        """
        fractions = t.tensor([0., .25, .5, .75, 1.], dtype=DTYPE)
        curve, height = interpolation(t.zeros(1, dtype=DTYPE), t.ones(1, dtype=DTYPE),
                                      fractions, lambda z: (z + 4 * z * (1 - z)).sum())
        t.testing.assert_close(curve, t.tensor([0., 1., 1.5, 1.5, 1.], dtype=DTYPE))
        assert abs(height - 1) < 1e-12
        skewed_curve, skewed = interpolation(t.zeros(1, dtype=DTYPE), t.ones(1, dtype=DTYPE),
                                             fractions, lambda z: (z * (1 - z)**3).sum())
        assert abs(skewed - 27 / 256) < 1e-12, "Check the excess at every fraction."
        print("Interpolation test passed.")
        """,
        "Calibrate against the chord, not the higher endpoint. Even an ordinary sloped line has zero barrier.",
        8,
    )
    md(r"""
    ### What if we only want the average model?

    [CS 312 Assignment 3, problem 1](https://deep-learning-alchemy.github.io/assets/assignments/a3_optimization2.pdf#page=3)
    asks how much extra loss you pay for a 50:50 blend. Its **midpoint barrier** subtracts the mean
    of the two endpoint losses from the loss halfway along the path.

    **Make a prediction first:** on the test curve \(L(a)=a(1-a)^3\), what fraction of the largest
    excess on our five-point grid will you see if you only check the midpoint?
    """)
    code("""
    midpoint = skewed_curve[2] - (skewed_curve[0] + skewed_curve[-1]) / 2
    print(f"Midpoint {midpoint:.5f} | grid maximum {skewed:.5f} | share {midpoint / skewed:.1%}")
    """)
    md(r"""
    <details><summary>Help - how should I interpret this?</summary>

    Both endpoints have zero loss, so you can read the excess straight off the curve. Halfway along
    you get \(1/16\), just 59% of the \(27/256\) you get at \(a=1/4\). If you plan to average
    two checkpoints equally, the midpoint answers exactly your question. If you want to move between
    them, that same check can miss the worst part of the trip.

    </details>
    """)
    md("""
    ### Learn which unit is which

    Feed both models the same development inputs. Compare two units by the cosine between their **centered**
    activation vectors across those inputs. One decoder may have twice the activation of its partner, or may fire
    at a different overall rate. Centering and normalizing let us focus on the variation across examples.

    A row-wise best match can choose the same unit several times. Instead, choose the largest remaining similarity,
    match its two units, and remove their row and column. This greedy assignment makes a valid permutation.
    An exact permuted copy is a check that a recoverable matching can be found. An independently trained model may
    use its features differently, and the greedy criterion need not find the best alignment.
    """)
    exercise(
        "match_units",
        "def match_units(reference, candidate):",
        "Both input arrays are shaped [examples, units]. Return a long tensor of candidate unit indices in the "
        "reference unit order. Center and normalize each unit, then repeatedly remove the row and column of the "
        "largest unused cosine. Zero activation variance should give cosine zero.",
        """
        ref = F.normalize(reference - reference.mean(0), dim=0)
        cand = F.normalize(candidate - candidate.mean(0), dim=0)
        similarity = ref.T @ cand
        order = t.empty(similarity.shape[0], dtype=t.long, device=similarity.device)
        for _ in range(len(order)):
            index = similarity.argmax().item()
            row, col = divmod(index, similarity.shape[1])
            order[row] = col
            similarity[row] = -t.inf
            similarity[:, col] = -t.inf
        return order
        """,
        """
        reference = t.tensor([[0., 3., 1.], [1., 0., 5.], [0., 2., 2.], [4., 1., 0.]], dtype=DTYPE)
        candidate = reference[:, [2, 0, 1]] * t.tensor([3., 2., .5]) + t.tensor([7., -3., 8.])
        t.testing.assert_close(match_units(reference, candidate), t.tensor([1, 2, 0]))
        duplicates = candidate[:, [0, 0, 2]]
        t.testing.assert_close(match_units(reference, duplicates).sort().values, t.arange(3))
        # The offsets change the raw cosines. The constant unit has zero centered norm.
        shifted = t.tensor([[0., 0., 1.], [0., 1., 1.], [1., 2., 1.]], dtype=DTYPE)
        partner = shifted[:, [1, 2, 0]] + t.tensor([3., 0., 1.])
        t.testing.assert_close(match_units(shifted, partner), t.tensor([2, 0, 1]))
        # Both rows want column zero. Only the second row has a perfect match.
        p, q = t.tensor([[1., -1., 1., -1.], [1., -1., 0., 0.]], dtype=DTYPE)
        t.testing.assert_close(match_units(t.stack((p, q), 1), t.stack((q, -p), 1)), t.tensor([1, 0]))
        print("Hidden matching test passed.")
        """,
        "Keep examples along the first axis when centering and normalizing. Erase whole rows and columns after a match.",
        12,
    )
    code("""
    def permute(theta, order):
        first, bias, last, offset = unpack(theta)
        return pack(first[order], bias[order], last[order], offset)

    def alignment(reference, candidate):
        dev_inputs = dev_panel[0]
        order = match_units(activated(reference, dev_inputs), activated(candidate, dev_inputs))
        return permute(candidate, order)

    def shuffled(theta, seed):
        return permute(theta, t.randperm(WIDTH, generator=t.Generator().manual_seed(seed)))

    fractions = t.linspace(0, 1, 21, dtype=DTYPE)
    twin = shuffled(anchor, seed=17)
    t.testing.assert_close(logits(anchor, x), logits(twin, x))
    """)
    exercise(
        "compare_alignment",
        "def compare_alignment(left, right, fractions, loss, align):",
        "Measure both paths on the same grid and scoring loss. First keep the original ordering, then call "
        "`align(left, right)` once and use its returned endpoint. Return the two results of `interpolation` "
        "in that order. Keep the left endpoint fixed and never optimize the ordering on the scoring panel. "
        "The supplied `alignment` uses only DEV inputs.",
        """
        raw = interpolation(left, right, fractions, loss)
        aligned = align(left, right)
        return raw, interpolation(left, aligned, fractions, loss)
        """,
        """
        def test_comparison(fn):
            left = t.tensor([2., -1.], dtype=DTYPE)
            right = left.flip(0)
            grid = t.tensor([0., .5, 1.], dtype=DTYPE)
            calls = 0

            def align(a, b):
                nonlocal calls
                calls += 1
                t.testing.assert_close(a, left)
                t.testing.assert_close(b, right)
                return b.flip(0)
            # Swapping entries preserves the endpoint loss but changes the midpoint.
            raw, fixed = fn(left, right, grid, lambda z: -(z ** 2).sum(), align)
            assert calls == 1, "Call align once to choose the endpoint."
            t.testing.assert_close(raw[0], t.tensor([-5., -.5, -5.], dtype=DTYPE))
            t.testing.assert_close(fixed[0], t.full((3,), -5., dtype=DTYPE))
            assert abs(raw[1] - 4.5) < 1e-10 and abs(fixed[1]) < 1e-10
            # Alignment need not recover a copy of the left endpoint.
            other = t.tensor([1., 3.], dtype=DTYPE)
            _, moved = fn(left, other, grid, lambda z: z[0], lambda a, b: b.flip(0))
            t.testing.assert_close(moved[0], t.tensor([2., 2.5, 3.], dtype=DTYPE))
            print("Matched paths retain the raw ordering and use the proposed endpoint.")

        test_comparison(compare_alignment)
        """,
        "Which variables must be identical across the two paths so only the ordering changes?",
        8,
    )
    md("""
    **Make a prediction first:** The permuted copy has exactly the same logits as the original.
    Can its unaligned path have a barrier? Will DEV alignment help both the permuted copy and the independent run?
    """)
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained")
    barriers = {}
    for ax, title, candidate in zip(axes, ("Permuted copy", "Second training run"), (twin, second), strict=True):
        comparison = compare_alignment(anchor, candidate, fractions, evaluation, alignment)
        t.testing.assert_close(logits(candidate, x), logits(alignment(anchor, candidate), x))
        for suffix, style, (values, barrier) in zip(("", ", aligned"), ("-", "--"), comparison, strict=True):
            name = title + suffix
            ax.plot(fractions, values, style, marker=".", label="DEV aligned" if suffix else "Original ordering")
            barriers[name] = barrier
        ax.set(title=title, xlabel="Fraction toward the second checkpoint", ylabel="Held-out NLL")
        ax.legend(frameon=False)
    plt.show()
    for name, value in barriers.items():
        print(f"{name:28} {value:.5f}")
    """)
    md("""
    Which endpoint pair still has a visible barrier after alignment?

    <details><summary>Answer</summary>

    The permuted-copy barrier is 0.30016 before DEV alignment and zero afterward. Both orderings produce identical
    endpoint logits. The independent-seed barrier falls from 0.07602 to 0.01901, with endpoint logits again preserved.
    These are maxima over the sampled grid. A narrow peak between samples could still escape detection.
    The two trainings can learn different functions, so aligning unit names gives no guarantee of a flat line.

    </details>

    **Summary.** A straight-line barrier describes the specific path between two parameter vectors.
    An endpoint-preserving alignment can change that path.
    """)

    md(r"""
    ## 3 · Follow the same gradient update in both coordinate systems

    Unit 2 asked whether a learning rate transfers to a wider model. Here the width stays
    fixed. If you rescale the weights without changing any predictions, will a step at the
    same learning rate still give the same predictions in both models?

    Take one step in the original coordinates and transform the result. For a single coordinate with
    \(w'=4w\), a derivative of 8 with respect to \(w\) becomes a derivative of 2 with respect to \(w'\).
    A step of length \(\eta\cdot8\) in the original coordinates ought to have length \(\eta\cdot32\) in the
    new ones. Ordinary SGD uses \(\eta\cdot2\). A multiplier of sixteen closes the gap.

    For a diagonal map \(T\), the gradient transforms as \(g' = T^{-1}g\). The transported SGD rule in
    the new coordinates is \(\theta' \leftarrow \theta' - \eta T^2 g'\). This comparison controls
    the parameter-space step through an explicit known symmetry. Adam gets its own fixed learning rate
    and serves as another recipe to compare across the two coordinate systems.
    """)
    exercise(
        "transported_step",
        "def transported_step(params, gradient, rate, scale):",
        "Make one out-of-place SGD step at the supplied rate in rescaled parameters. Scale holds the diagonal "
        "entries of the change of coordinates, and gradient is measured in the rescaled parameters.",
        """
        return params - rate * scale.square() * gradient
        """,
        """
        point = t.tensor([1., -2., 3.], dtype=DTYPE)
        derivative = t.tensor([3., 7., -2.], dtype=DTYPE)
        scale = t.tensor([4., .5, 1.], dtype=DTYPE)
        scaled_point = point * scale
        next_point = transported_step(scaled_point, derivative / scale, .1, scale)
        t.testing.assert_close(scaled_point, point * scale, msg="Leave the original parameters unchanged.")
        t.testing.assert_close(next_point, t.tensor([2.8, -1.35, 3.2], dtype=DTYPE))
        t.testing.assert_close(next_point, (point - .1 * derivative) * scale)
        print("Transported SGD test passed.")
        """,
        "One factor undoes the gradient transformation. The second scales the movement into the new coordinates.",
        8,
    )
    code("""
    def sgd_path(initial, rate, steps, scale=None):
        scale = t.ones_like(initial) if scale is None else scale
        path = [initial]
        for _ in range(steps):
            current = path[-1].detach().requires_grad_()
            gradient, = t.autograd.grad(nll(current, train_panel), current)
            path.append(transported_step(current, gradient, rate, scale).detach())
        return t.stack(path)

    def adam_path(initial, rate, steps):
        current = initial.clone().requires_grad_()
        optimizer = t.optim.Adam([current], lr=rate)
        path = [current.detach().clone()]
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            nll(current, train_panel).backward()
            optimizer.step()
            path.append(current.detach().clone())
        return t.stack(path)

    def path_loss(path, panel=scoring_panel):
        return np.array([nll(point, panel).item() for point in path])

    early = train(seed=7, steps=25)
    """)
    md("""
    **Make a prediction first:** All five optimizer traces start at the same function. Which loss curves should
    overlap step for step? Will keeping Adam's learning rate fixed reproduce its original curve in the new coordinates?
    """)
    code("""
    def compare_optimizers(initial, factor=4.0, sgd_rate=.30, adam_rate=.025, steps=24):
        scale = scale_vector(initial, factor)
        scaled = initial * scale
        return {
            "SGD original": sgd_path(initial, sgd_rate, steps),
            "SGD rescaled": sgd_path(scaled, sgd_rate, steps),
            "SGD transported": sgd_path(scaled, sgd_rate, steps, scale),
            "Adam original": adam_path(initial, adam_rate, steps),
            "Adam rescaled": adam_path(scaled, adam_rate, steps),
        }

    def plot_paths(paths):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        styles = {"SGD original": "-", "SGD rescaled": "-", "SGD transported": ":",
                  "Adam original": "-", "Adam rescaled": "--"}
        for label, path in paths.items():
            ax.plot(path_loss(path), styles[label], label=label)
        ax.set(title="Functionally identical starting points, different updates",
               xlabel="Full-batch updates", ylabel="Held-out NLL")
        ax.legend(frameon=False)
        return fig

    trajectories = compare_optimizers(early)
    t.testing.assert_close(trajectories["SGD original"] * scale_vector(early, 4.0),
                           trajectories["SGD transported"])
    plot_paths(trajectories)
    plt.show()
    print({name: round(float(path_loss(path)[-1]), 6) for name, path in trajectories.items()})
    """)
    md("""
    Which optimizer curves coincide throughout training?

    <details><summary>Answer</summary>

    Transported SGD and the original SGD take exactly the same path when compared in the same coordinates.
    Raw SGD spends the same numerical learning-rate budget in both runs, but it does not make the same function
    changes. Adam divides by a running magnitude of gradients, which compensates for aspects of gradient scaling.
    A coordinate change also changes the length of the parameter update needed to match a function change.
    At update 24 the two equivalent SGD trajectories both reach 0.3058. Raw rescaled SGD reaches 0.2554.
    The Adam lanes end at 0.2306 and 0.1392. In this fixed recipe, rescaling helps both raw optimizers by
    their final score, even though neither follows its original sequence of functions.

    </details>

    **Summary.** Change the coordinates of both the model and its optimizer if your aim is to reproduce the same
    sequence of functions.

    ### Try it yourself

    Vary the rescaling factor. The transported curve should keep following original SGD up to roundoff.
    Watch for a factor that makes raw SGD change direction sharply. The fixed rates isolate coordinate sensitivity.
    Ranking tuned optimizers would require a comparable tuning budget for each recipe.
    """)
    code("""
    alternative = compare_optimizers(early, factor=2.0)
    print("Factor 2, final loss:",
          {name: round(float(path_loss(path)[-1]), 4) for name, path in alternative.items()})
    """)

    md(r"""
    ### Exercise · Can a flat grid hide a barrier? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    A colleague samples only fractions 0, 0.5 and 1 and finds loss 1 at all
    three. Construct a smooth nonnegative loss along this path with exactly
    those measurements and a positive barrier. Which extra fraction would
    distinguish it from a constant loss?

    <details><summary>Hint</summary>

    Which oscillating function vanishes at all three sample points?

    </details>

    <details><summary>Solution</summary>

    One example is $1 + \sin^2(2\pi a)$. The chord equals 1 everywhere.
    At $a=0.25$ loss is 2, so the true barrier is 1 while the sampled barrier
    is zero. A finer grid can reveal an omitted peak. A finite grid alone cannot
    guarantee the maximum between samples.

    </details>

    **What did we establish?** The transported nudge checks curvature units, the permuted copy checks alignment, and transported SGD checks an entire trajectory. Each equality depends on its particular transformation.
    """)
    md("## 🎯 Held-out Quiz")
    md("""
    Allow about 25 minutes. Predict an interval for each quantity and write one sentence tying the prediction
    to a result from the lesson. All questions use a new 256-point scoring panel. Hold the training data, model
    settings, and development alignment inputs fixed unless the question explicitly changes them.

    ### Q1 · Easy — New units, same function

    **From the lesson.** Rescaling by four keeps the classifier's logits fixed.

    **This question changes** the rescaling factor. Measure the maximum absolute difference in logits.

    ```diff
    - scale = scale_vector(anchor, 4)
    + scale = scale_vector(anchor, 2.5)
    ```

    What is the maximum absolute difference? **a.** below 1e-10 · **b.** [1e-10, 1e-8) · **c.** [1e-8, 1e-6) ·
    **d.** [1e-6, 1e-4) · **e.** at least 1e-4.

    ### Q2 · Medium — Shuffle a different way

    **From the lesson.** A known permutation created an unaligned straight-line barrier between functionally
    identical classifiers.

    **This question changes** which permutation you draw. Keep the 21 fractions.

    ```diff
    - twin = shuffled(anchor, seed=17)
    + twin = shuffled(anchor, seed=29)
    ```

    How high is the unaligned barrier in NLL? **a.** below 0.02 · **b.** [0.02, 0.07) · **c.** [0.07, 0.12) ·
    **d.** [0.12, 0.17) · **e.** at least 0.17.

    ### Q3 · Medium — Move one outgoing weight

    **From the lesson.** The raw outgoing-weight curvature grew under rescaling.

    **This question changes** the scale. Use the same raw outgoing-weight direction on both checkpoints.

    ```diff
    - factor = 4.0
    + factor = 3.5
      k_ratio = curvature(anchor * scale_vector(anchor, factor), direction) / curvature(anchor, direction)
    ```

    Which interval contains the ratio? **a.** below 2 · **b.** [2, 8) · **c.** [8, 16) · **d.** [16, 24) ·
    **e.** at least 24.

    ### Q4 · Hard — An early look at SGD

    **From the lesson.** The two rescaled SGD recipes make different updates, even when they start from one function.

    **This question changes** the factor and the number of updates. Use the original learning rate, 0.30,
    in both recipes. Subtract the final transported loss from the final raw rescaled loss.

    ```diff
    - paths = compare_optimizers(early, factor=4.0, sgd_rate=.30, steps=24)
    + paths = compare_optimizers(early, factor=6.0, sgd_rate=.30, steps=12)
    ```

    Which interval contains the difference in NLL? **a.** below −0.12 · **b.** [−0.12, −0.025) ·
    **c.** [−0.025, 0.025) · **d.** [0.025, 0.12) · **e.** at least 0.12.

    ### Q5 · Hard — Align a new training run

    **From the lesson.** You used DEV activations to align hidden units between two independent runs.

    **This question changes** the second model's initial weights. Compute both barriers with the new model
    and subtract aligned barrier from unaligned barrier.

    ```diff
    - candidate = train(seed=13)
    + candidate = train(seed=43)
      aligned = alignment(anchor, candidate)
    ```

    Which interval contains the decrease in barrier? **a.** below −0.10 · **b.** [−0.10, 0.10) · **c.** [0.10, 0.55) ·
    **d.** [0.55, 1.10) · **e.** at least 1.10.

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    """)
    code("""
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    """)
    md("The answer key and scores are in the next cell.")
    code("""
    sys.path.append(str(root_dir / ROOT_MARKER.parent))
    from quiz import Interval, Quiz

    quiz = Quiz({
        "Q1": Interval("a", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Interval("c", points=2),
        "Q4": Interval("b", points=2),
        "Q5": Interval("d", points=2),
    })
    quiz.score(my_answers)
    """)
    md("""
    <details><summary>Reveal - Q1</summary>

    **Answer a.** The maximum difference is about **9.8e−15** on scoring seed 109.

    The lesson's transported loss slices agreed along their entire length. That follows from positive
    homogeneity, and substituting 2.5 for 4 preserves the same cancellation. If you chose a higher interval,
    check whether you changed the outgoing weights in the inverse direction.

    </details>

    <details><summary>Reveal - Q2</summary>

    **Answer e.** The barrier is **0.20271** with permutation seed 29 and scoring seed 109.

    The first permuted-copy curve climbed between equal-loss endpoints. Mixing wires at an intermediate
    checkpoint can be damaging for a second permutation too. If you chose a, draw the middle point for the
    two-unit example and ask which units it averages.

    </details>

    <details><summary>Reveal - Q3</summary>

    **Answer c.** The ratio is **12.25** on scoring seed 109.

    An outgoing-weight nudge at the rescaled parameters changes logits by 3.5 times as much.
    Curvature takes two derivatives, so the factor from the lesson's outgoing-weight direction appears twice.
    If you chose b because the activation scales by 3.5, distinguish the first derivative from the second.

    </details>

    <details><summary>Reveal - Q4</summary>

    **Answer b.** The raw recipe scores **0.21615** and transported SGD **0.27130** after 12 steps.
    The gap is **−0.05515** on scoring seed 109.

    In the main trace, raw rescaled SGD ended below the original and transported curves at the fixed rate.
    A change of coordinates can give an ordinary numerical update a helpful preconditioner. If you chose d or e,
    you may have equated a larger step with a worse result. This setting gives a counterexample.

    </details>

    <details><summary>Reveal - Q5</summary>

    **Answer d.** For model seed 43, the unaligned barrier is **0.96517** and the aligned barrier is **0.04030**.
    The decrease on scoring seed 109 is **0.92486**.

    The two-seed lesson run also benefited from matching DEV activations, but it started lower.
    If you expected the same small improvement, compare the unaligned heights first. If you expected a perfect
    match, recall why aligning different training runs is harder than undoing a known permutation.

    </details>

    If you carried each main result forward unchanged, how much credit would you
    get? Which of those hits follows from symmetry?

    <details><summary>Answer</summary>

    Take zero logit drift, a barrier of 0.30016, a curvature factor of exactly 16,
    an SGD difference of −0.05035 and an alignment gain of 0.05701. That earns
    three of five answers, including two plausible guesses. Only Q1 keeps the
    original value by symmetry up to rounding. Q2 and Q4 happen to land in the
    same intervals. For Q3 you need the new scale, and for Q5 the new endpoint
    changes the height of the unaligned path dramatically.

    </details>

    ### Try it yourself - reproduce a result

    Change the permutation seed in Q2 and recompute its barrier. Compare the aligned and unaligned paths while
    keeping the endpoints' functions and scoring examples fixed.
    """)
    md("""
    <details><summary>Help - how should I read this figure?</summary>

    Each dot shows a result from the new scoring panel. Dashed lines divide the answer intervals from left to right.
    The first panel uses a compressed scale to show a discrepancy close to machine precision alongside its thresholds.
    The remaining panels use linear axes in the units printed below them.

    </details>

    ### What this quiz tested

    - Follow an exact function-preserving change through a perturbation and a gradient update.
    - Predict a straight-line interpolation effect even when the endpoint logits agree.
    - Recognize which results follow from symmetry and which depend on training and search choices.
    """)
    md("""
    ### The key runs

    This cell reruns the five experiments, displays the measurements, and checks the written key.
    """)
    code("""
    quiz_panel = moons(109)
    quiz_loss = lambda state: nll(state, quiz_panel)
    q1 = (logits(anchor * scale_vector(anchor, 2.5), quiz_panel[0]) - logits(anchor, quiz_panel[0])).abs().max()
    q2 = interpolation(anchor, shuffled(anchor, seed=29), fractions, quiz_loss)[1]
    q3 = curvature(anchor * scale_vector(anchor, 3.5), direction, quiz_panel) / curvature(anchor, direction, quiz_panel)
    s6 = scale_vector(early, 6.)
    q4raw = sgd_path(early * s6, .3, 12)[-1]
    q4transport = sgd_path(early * s6, .3, 12, s6)[-1]
    q4 = (quiz_loss(q4raw) - quiz_loss(q4transport)).item()
    third = train(seed=43)
    q5 = (interpolation(anchor, third, fractions, quiz_loss)[1]
          - interpolation(anchor, alignment(anchor, third), fractions, quiz_loss)[1])

    edges = {"Q1": [1e-10, 1e-8, 1e-6, 1e-4], "Q2": [.02, .07, .12, .17], "Q3": [2, 8, 16, 24],
             "Q4": [-.12, -.025, .025, .12], "Q5": [-.10, .10, .55, 1.10]}
    measured = dict(zip(edges, map(float, [q1, q2, q3, q4, q5]), strict=True))
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.6), layout="constrained")
    labels = ["Max logit change", "Barrier", "Curvature ratio", "Loss difference", "Barrier decrease"]
    for ax, (question, value), label in zip(axes, measured.items(), labels, strict=True):
        if question == "Q1":
            ax.set_xscale("symlog", linthresh=1e-12)
            ax.set_xticks([0, 1e-10, 1e-8, 1e-6, 1e-4],
                          ["0", "1e−10", "1e−8", "1e−6", "1e−4"])
        for edge in edges[question]:
            ax.axvline(edge, color="#a8acb4", linestyle="--", linewidth=1)
        ax.scatter(value, 0, color="#007a73", zorder=3)
        ax.set(title=question, xlabel=label, yticks=[], ylim=(-.5, .5))
    fig.suptitle("Quiz experiments with their interval edges")
    plt.show()
    print({question: round(value, 6) if question != "Q1" else value
           for question, value in measured.items()})
    for question, value in measured.items():
        assert np.isfinite(value), (question, value)
        letter = "abcde"[sum(value >= edge for edge in edges[question])]
        assert quiz.questions[question].key == letter, (question, value, letter)
    print("All five measured answers match the key.")
    """)
    md("""
    ## ☆ Bonus

    Train a third model with SGD and match it to the Adam checkpoint. Compare unit alignment with a two-segment
    path through a trainable midpoint. Use TRAIN for fitting the midpoint, DEV to decide its training budget,
    and new data to measure the final path. Compare against both a direct line and the fitted midpoint path.

    ### What this lesson doesn't show

    The model has one ReLU hidden layer. Its rescaling and permutations were chosen to be exact symmetries.
    Batch normalization, weight decay, and architectures with tied weights can change which rescalings preserve
    the objective. Parameter-space interpolation probes particular paths in a much larger space, and the reported
    curvature concerns one direction. The figures use one synthetic generator and the declared training recipes.

    ### Source

    [CS 312 Optimization 2 assignment at the published revision](https://github.com/deep-learning-alchemy/assignments/tree/57c60bbeef200ee20f5bdd847bfefaf7646fee78).
    """)
    return cells
