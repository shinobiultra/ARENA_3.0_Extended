"""Build the Generalization companion on synthetic compass strings."""

from textwrap import dedent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Return the exercises or solutions cells for the Generalization companion."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError("kind must be exercises or solutions")
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, *tags):
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata={"tags": list(tags)}))

    def exercise(description, stub, answer, test, hint, expected):
        md(description)
        code(answer if kind == "solutions" else stub, "exercise-definition")
        code(test, "exercise-test")
        md(f"<details><summary>Hint</summary>\n\n{hint}\n\n</details>")
        if kind == "exercises":
            md(
                f"<details><summary>Solution</summary>\n\n```python\n{dedent(answer).strip()}\n```\n\n</details>"
            )
        md(f"<details><summary>Expected output</summary>\n\n{expected}\n\n</details>")

    md(r'''
    # Generalization on four-symbol rings

    Place `E S W W W W W N` on a ring. Can you find `N E S` clockwise? Start at the last
    position and wrap to the beginning. Any rotation of this ring has the same answer. So how
    many independent examples have you collected if you label all eight rotations?

    We'll train two small classifiers on made-up rings of eight compass symbols. One reads a
    flat list of position-specific inputs. The other learns a reader shared across every
    three-symbol window. You'll test both on wholly new rings, then see what happens when
    you change the number of labelled rings or the number of views per ring.

    In this section you will:

    - Detect leakage by recovering arbitrary family labels from a row split.
    - Compare cyclic augmentation with repeated examples at a matched training budget.
    - Measure how a model designed to share evidence across positions changes the learning curve.
    - Test the limits of both explanations with shuffled labels and unseen settings.

    **Prerequisites.** Python array indexing, one-hot encoding, and the training loop from
    [ARENA 0.3 Optimization & Hyperparameters](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb).
    Pair this notebook with [CS 312 Unit 6 Generalization](https://deep-learning-alchemy.github.io/assets/assignments/a6_generalization.pdf)
    and its [pinned assignment page](https://github.com/deep-learning-alchemy/assignments/tree/7f0db017cb89e31c7d387b907480f977dd033127).

    ## Content & Learning Objectives

    ### 1️⃣ What counts as a new example?

    A new starting position can make a ring look new while sharing all its information
    with a training row.

    - Implement a circular rule and an independent-family split.
    - Measure leakage with labels that carry no deliberate relationship to the input.

    ### 2️⃣ Spend one label eight ways

    A label can teach a model about several views when you know a transformation preserves it.
    You will also build a model that shares a learned detector across every starting position.

    - Generate different views under a fixed presentation budget.
    - Implement a shared circular-window reader and test its behavior at the seam.
    - Plot learning curves on unseen families and compare matched controls.

    ### 🎯 Held-out Quiz

    Predict how the same experiment changes at new budgets or under altered controls.

    - Predict results from the leakage check, learning curves and seam test.
    - Run the variants and explain which lesson result transfers to each case.

    ### ☆ Bonus

    Change the label rule and decide which augmentations still preserve it.
    ''')
    md('''
    ## Setup code

    Run locally from the repository root or this notebook's folder. The experiments use one
    CPU thread and need no downloads. Allow about one hour for the exercises and quiz.
    ''')
    code('''
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    ROOT = next(
        p for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "infrastructure/extension/learner/quiz.py").is_file()
    )
    sys.path.insert(0, str(ROOT / "infrastructure/extension/learner"))
    from quiz import Interval, Quiz

    SYMBOLS = "NESW"
    LENGTH = 8
    SEEDS = (11, 23, 37)
    BUDGETS = (16, 64, 256)
    VIEWS = np.arange(LENGTH)
    UPDATES = 120
    BATCH = 64
    ''')
    md('''
    ## 1️⃣ What counts as a new example?

    Consider `E S W W W W W N` and `W N E S W W W W`. Counting rotations as different
    rows is fine when you want to measure different starting positions of a known ring.
    For performance on new rings, both rows belong to one **family**, the orbit formed by
    shifting the starting position around the ring. Reflections can change which triplets
    occur clockwise, so we keep a reflected ring in a separate family unless it is also a
    rotation. We use only length-eight rings with eight distinct views.
    ''')
    exercise(
        '''
        ### Exercise 1 · Label circular windows

        > ```yaml
        > Difficulty: 🔴🔴⚪⚪⚪
        > Importance: 🔵🔵🔵🔵⚪
        >
        > You should spend up to 5 minutes on this exercise.
        > ```

        Given `rows` of shape `(batch, length)` and a `pattern` of three integer symbols,
        return a Boolean vector of shape `(batch,)`. A row is positive when the pattern
        occurs anywhere clockwise, including at a starting position near the end.
        ''',
        '''
        def ring_label(rows, pattern=(0, 1, 2)):
            raise NotImplementedError()
        ''',
        '''
        def ring_label(rows, pattern=(0, 1, 2)):
            first, second, third = pattern
            matches = (
                (rows == first)
                & (np.roll(rows, -1, axis=1) == second)
                & (np.roll(rows, -2, axis=1) == third)
            )
            return matches.any(axis=1)
        ''',
        '''
        cases = np.array([[1, 2, 3, 3, 0], [1, 0, 3, 3, 2], [3, 3, 0, 1, 2]])
        for labels_found, expected in [
            (ring_label(cases), [True, False, True]),
            (ring_label(cases, (2, 1, 0)), [False, True, False]),
            (ring_label(cases[:0]), []),
        ]:
            assert np.asarray(labels_found).dtype == np.bool_, (
                "Return a Boolean mask. NumPy treats integer zeros and ones as row indices."
            )
            np.testing.assert_array_equal(labels_found, np.array(expected, dtype=bool), strict=True)
        print("Both seam cases, clockwise order and an empty batch passed.")
        ''',
        "Line up the symbol at each start with the following two symbols using `np.roll`. Which axis holds positions?",
        "Both seam cases, clockwise order and an empty batch passed.",
    )
    exercise(
        '''
        ### Exercise 2 · Keep families together

        > ```yaml
        > Difficulty: 🔴🔴⚪⚪⚪
        > Importance: 🔵🔵🔵🔵🔵
        >
        > You should spend up to 8 minutes on this exercise.
        > ```

        `family` contains one integer ID per row. With the provided NumPy generator `rng`,
        permute the sorted unique IDs once and take the first `n_train_groups` for training.
        Return two one-dimensional index arrays `(train, test)` in original row order. Group
        IDs can be nonconsecutive and some groups may have more rows than others.
        ''',
        '''
        def split_by_family(family, n_train_groups, rng):
            raise NotImplementedError()
        ''',
        '''
        def split_by_family(family, n_train_groups, rng):
            family_ids = np.unique(family)
            train_ids = rng.permutation(family_ids)[:n_train_groups]
            belongs_to_train = np.isin(family, train_ids)
            return np.flatnonzero(belongs_to_train), np.flatnonzero(~belongs_to_train)
        ''',
        '''
        family = np.array([43, -1, 43, 42, 42, -1, 43, 0, 4])
        train, test = split_by_family(family, 2, np.random.default_rng(3))
        np.testing.assert_array_equal(train, [0, 2, 6, 8])
        np.testing.assert_array_equal(test, [1, 3, 4, 5, 7])
        assert not set(family[train]) & set(family[test])
        train_empty, test_all = split_by_family(family, 0, np.random.default_rng(3))
        assert train_empty.size == 0
        np.testing.assert_array_equal(test_all, np.arange(len(family)))
        print("An interleaved, uneven family split passed.")
        ''',
        "Choose a subset of unique IDs, then ask which rows belong to that subset with `np.isin`.",
        "An interleaved, uneven family split passed.",
    )
    md('''
    ### Give the model labels with nothing to discover

    First generate a balanced pool of rings under the circular rule. For this leakage
    check alone, assign the first 96 families a new random balanced label. Keep it fixed
    across each family's views. Our deliberately simple classifier memorizes one label per
    family, and guesses zero when it has never seen the family. It can match a family by
    rotating a ring to its lexicographically smallest view.

    **Make a prediction first:** Both splits train on 576 rows. In the first split, each
    ring contributes six training views and two evaluation views. In the second, training
    gets all eight views from 72 families and evaluation gets all eight from 24 other
    families. Which split will make the memorizer look useful?
    ''')
    code('''
    def orbit_key(row):
        return min(tuple(np.roll(row, -start)) for start in range(len(row)))


    def make_pool(n_per_class, seed, *, excluded=()):
        rng = np.random.default_rng(seed)
        seen = set(excluded)
        buckets = [[], []]
        while min(map(len, buckets)) < n_per_class:
            # Check labels in batches so generation stays fast.
            proposals = rng.integers(0, len(SYMBOLS), size=(256, LENGTH))
            for row, label in zip(proposals, ring_label(proposals), strict=True):
                bucket = buckets[int(label)]
                if len(bucket) == n_per_class:
                    continue
                if any(np.array_equal(row, np.roll(row, step)) for step in (1, 2, 4)):
                    continue
                key = orbit_key(row)
                if key not in seen:
                    seen.add(key)
                    bucket.append(row.copy())
        rings = np.stack(buckets, axis=1).reshape(-1, LENGTH)
        labels = np.tile([0, 1], n_per_class)
        return rings, labels


    def lookup_predictions(train_rows, train_labels, query_rows):
        bank = {orbit_key(row): label for row, label in zip(train_rows, train_labels, strict=True)}
        keys = [orbit_key(row) for row in query_rows]
        return np.array([bank.get(key, 0) for key in keys]), np.array([key in bank for key in keys])


    rings, labels = make_pool(448, seed=211)
    pool_train, pool_test = rings[:512], rings[512:]
    y_train, y_test = labels[:512], labels[512:]
    assert len({orbit_key(row) for row in rings}) == len(rings)
    leak_rng = np.random.default_rng(31)
    random_labels = leak_rng.permutation(np.tile([0, 1], 48))
    all_views = np.stack([np.roll(rings[:96], -view, axis=1) for view in VIEWS], axis=1)
    leak_rows = all_views.reshape(-1, LENGTH)
    leak_truth = np.repeat(random_labels, LENGTH)
    leak_family = np.repeat(np.arange(96), LENGTH)
    # A row split with exactly six training views per family, chosen without labels.
    by_row = np.stack([leak_rng.permutation(LENGTH) for _ in range(96)])
    absolute = by_row + LENGTH * np.arange(96)[:, None]
    train_group, test_group = split_by_family(leak_family, 72, leak_rng)
    split_cases = {
        "Views of seen families": (absolute[:, :6].ravel(), absolute[:, 6:].ravel()),
        "Unseen families": (train_group, test_group),
    }
    split_scores = []
    for train_ix, test_ix in split_cases.values():
        assert len(train_ix) == 576 and len(test_ix) == 192
        guess, covered = lookup_predictions(leak_rows[train_ix], leak_truth[train_ix], leak_rows[test_ix])
        split_scores.append((covered.mean(), (guess == leak_truth[test_ix]).mean()))
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    where = np.arange(len(split_cases))
    ax.bar(where - 0.2, np.array(split_scores)[:, 0], 0.4, label="Family found in training")
    ax.bar(where + 0.2, np.array(split_scores)[:, 1], 0.4, label="Accuracy on arbitrary labels")
    ax.set(xticks=where, xticklabels=list(split_cases), ylabel="Fraction of evaluation rows", ylim=(0, 1.08),
           title="A new view can give away a family's label")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    plt.show()
    for label, (coverage, accuracy) in zip(split_cases, split_scores, strict=True):
        print(f"{label}: {coverage:.1%} coverage, {accuracy:.1%} accuracy")
    ''')
    md('''
    Which split lets a memorizer recover arbitrary labels?

    <details><summary>Answer</summary>

    The memorizer gets every label right on views of seen families. On unseen families it
    falls back to one constant prediction and its accuracy is the test fraction labelled
    zero. This check can succeed on a row split even when the labels were assigned without
    reference to the rule. The two splits answer different questions about what will be new
    at deployment.

    </details>

    ### Summary of 1️⃣

    Track family IDs independently of labels. Split at the level you want to generalize to,
    then generate views inside each split. The learning curves below use 512 candidate
    training families and a fixed set of 384 separate test families.

    The same choice comes up when you value training data. In ARENA 16.9, each
    training example is a player in a Shapley game. If you want to value one new
    ring label, treat all its rotations as one player. If seven views are already
    in the training set, adding the eighth measures the value of one more view.
    ''')
    md('''
    ## 2️⃣ Spend one label eight ways

    A compass ring lies still while you move your finger to a new starting point. The
    clockwise rule still has the same answer, so we can use the original label on every
    rotated view. Compare an eight-view training table with a table that repeats the first
    view eight times. The label budget, training rows per family, batch size and number of
    updates match. The models see different inputs.
    ''')
    exercise(
        '''
        ### Exercise 3 · Spend a fixed presentation budget

        > ```yaml
        > Difficulty: 🔴🔴⚪⚪⚪
        > Importance: 🔵🔵🔵🔵⚪
        >
        > You should spend up to 8 minutes on this exercise.
        > ```

        Return `(views, view_labels)` of shape `(groups * len(offsets), length)` and
        `(groups * len(offsets),)` from `make_views`. In each family's contiguous block,
        use each supplied offset in order, even when it repeats. A positive offset moves
        the starting point to the right in the original sequence. The labels stay aligned
        with their source family.
        ''',
        '''
        def make_views(rows, labels, offsets):
            raise NotImplementedError()
        ''',
        '''
        def make_views(rows, labels, offsets):
            rotated = np.stack([np.roll(rows, -offset, axis=1) for offset in offsets], axis=1)
            return rotated.reshape(-1, rows.shape[1]), np.repeat(labels, len(offsets))
        ''',
        '''
        example = np.array([[0, 1, 2, 3], [3, 0, 3, 0]])
        views, view_labels = make_views(example, np.array([1, 0]), [1, 3, 1])
        np.testing.assert_array_equal(views, [
            [1, 2, 3, 0], [3, 0, 1, 2], [1, 2, 3, 0],
            [0, 3, 0, 3], [0, 3, 0, 3], [0, 3, 0, 3],
        ])
        np.testing.assert_array_equal(view_labels, [1, 1, 1, 0, 0, 0])
        assert np.all(ring_label(views) == view_labels)
        print("View order, label alignment, and preservation of the rule passed.")
        ''',
        "Stack on the new view axis after the family axis. Compare `np.repeat` and `np.tile` on two labels.",
        "View order, label alignment, and preservation of the rule passed.",
    )
    md(r'''
    ### Give a learned detector the same job at every starting position

    A flat multilayer perceptron sees a separate one-hot block for each position. It can
    learn to detect a three-symbol pattern at one position and still miss it elsewhere.
    In the shared model, a single bank of 16 learned linear readers sees every length-three
    window. For our opening ring, the bank will see the window `N E S` at the final position
    even if `N` is at the far end of the array. Each reader reports its strongest response
    anywhere. A last linear layer makes a single prediction from the 16 maxima. This is a
    circular width-three convolution followed by max pooling.

    Each position is a one-hot vector of width four. Join three consecutive vectors to
    make a width-twelve window, yielding a `(batch, length, 12)` tensor. The same `detector`
    runs on each window. After applying ReLU, max-pool over `length` independently for each
    channel. Rotating the ring permutes the windows and leaves their per-channel maxima
    invariant. Training changes the detector weights and cannot remove that property.
    ''')
    exercise(
        '''
        ### Exercise 4 · Build the circular readout

        > ```yaml
        > Difficulty: 🔴🔴🔴⚪⚪
        > Importance: 🔵🔵🔵🔵🔵
        >
        > You should spend up to 12 minutes on this exercise.
        > ```

        Implement `shared_logits(x, detector, readout)`. The input is an integer tensor
        of shape `(batch, length)`. Return one logit per ring, shape `(batch,)`. Use the
        supplied `nn.Linear` layers. The first accepts a 12-coordinate window and returns
        one coordinate per channel. The second accepts one pooled vector per ring and
        returns a one-coordinate output. For the later seam check `wrap=False` drops
        the final two windows so neither is allowed to cross the seam.
        ''',
        '''
        def shared_logits(x, detector, readout, wrap=True):
            raise NotImplementedError()
        ''',
        '''
        def shared_logits(x, detector, readout, wrap=True):
            symbols = F.one_hot(x, num_classes=4).float()
            neighbors = [torch.roll(symbols, -step, dims=1) for step in (0, 1, 2)]
            windows = torch.cat(neighbors, dim=-1)
            if not wrap:
                windows = windows[:, :-2]
            local_features = detector(windows).relu()
            return readout(local_features.amax(dim=1)).squeeze(-1)
        ''',
        '''
        detector = nn.Linear(12, 2)
        readout = nn.Linear(2, 1)
        # Two hand-written readers, one for N E S and one for S W W.
        with torch.no_grad():
            detector.weight.zero_()
            detector.weight[0, [0, 5, 10]] = 1
            detector.weight[1, [2, 7, 11]] = 1
            detector.bias.fill_(-2)
            readout.weight.copy_(torch.tensor([[2., -1.]]))
            readout.bias.zero_()
        x = torch.tensor([[1, 2, 3, 3, 0], [1, 2, 3, 0, 0], [0, 1, 2, 0, 0]])
        torch.testing.assert_close(shared_logits(x, detector, readout), torch.tensor([1., 2., 2.]))
        torch.testing.assert_close(shared_logits(x[:1], detector, readout), torch.tensor([1.]))
        torch.testing.assert_close(shared_logits(x, detector, readout, wrap=False), torch.tensor([-1., 0., 2.]))
        generator = torch.Generator().manual_seed(7)
        for shift in range(1, 8):
            rows = torch.randint(0, 4, (12, 8), generator=generator)
            torch.testing.assert_close(
                shared_logits(rows, detector, readout), shared_logits(rows.roll(shift, 1), detector, readout)
            )
        print("The weighted two-channel readout, seam ablation and rotation invariance passed.")
        ''',
        "Concatenate one-hot tensors shifted by zero, one and two positions along the feature axis. Apply ReLU before pooling, and squeeze only the final one-coordinate axis.",
        "The weighted two-channel readout, seam ablation and rotation invariance passed.",
    )
    md('''
    ### Compare predictions on the same rings

    On four new rings, suppose the per-ring fractions correct are `[1, 1, 0, 1]` after
    augmentation and `[1, 0.5, 0, 0.5]` after repeats. The difference is `0.25` on average.
    In a bootstrap draw of four families you might draw indices `[1, 1, 0, 2]`, yielding
    the same difference by a different path. Other draws produce other values. Each draw
    takes both models' scores on the same ring and carries all of its views together.
    Sampling individual views could count eight near-duplicate decisions as eight
    independent observations.
    ''')
    exercise(
        '''
        ### Exercise 5 · Bootstrap the paired difference by family

        > ```yaml
        > Difficulty: 🔴🔴⚪⚪⚪
        > Importance: 🔵🔵🔵🔵⚪
        >
        > You should spend up to 8 minutes on this exercise.
        > ```

        `new_correct` and `base_correct` are Boolean or numeric arrays of shape
        `(families, views)` sharing the same rows and columns. Compute each family's
        accuracy difference across its views. Use `rng.integers` to draw `draws` samples
        of `len(new_correct)` families with replacement, and return a vector of `draws`
        mean differences. Preserve the sign `new - base`. To reproduce the exact
        interval below, draw the family indices one bootstrap sample at a time
        or as a single array of shape `(draws, families)`.
        ''',
        '''
        def paired_family_bootstrap(new_correct, base_correct, rng, draws):
            raise NotImplementedError()
        ''',
        '''
        def paired_family_bootstrap(new_correct, base_correct, rng, draws):
            difference = new_correct.mean(axis=1) - base_correct.mean(axis=1)
            family_draws = rng.integers(0, len(difference), size=(draws, len(difference)))
            return difference[family_draws].mean(axis=1)
        ''',
        '''
        new = np.array([[True, True], [True, False], [False, False]])
        base = np.array([[True, False], [True, True], [False, False]])
        draws = paired_family_bootstrap(new, base, np.random.default_rng(59), draws=7)
        # The three family differences are +1/2, -1/2 and 0. Every mean of
        # three must be a multiple of 1/6, regardless of how you arrange the draws.
        assert np.shape(draws) == (7,)
        sixths = 6 * np.asarray(draws)
        np.testing.assert_allclose(sixths, np.rint(sixths), atol=1e-6)
        assert np.max(np.abs(sixths)) <= 3
        # The same 21 indices can fill rows or columns. Their overall mean is fixed.
        indices = np.random.default_rng(59).integers(0, 3, size=21)
        expected = np.array([0.5, -0.5, 0.0])[indices].mean()
        np.testing.assert_allclose(np.mean(draws), expected, atol=1e-7)
        paired = paired_family_bootstrap(new, new, np.random.default_rng(24), draws=8)
        np.testing.assert_array_equal(paired, np.zeros(8))
        print("Signed differences, whole families and paired sampling passed.")
        ''',
        "Average over views first. Use a single index matrix to sample differences, so each draw uses the same families for both models.",
        "Signed differences, whole families and paired sampling passed.",
    )
    md('''
    ### The learning curve

    We pick 16, 64 or 256 distinct families from a balanced candidate pool. Each smaller
    set is a prefix of each larger training set. The test families are drawn separately
    with 192 per class, and evaluation uses their eight views. All fits use Adam at 0.01,
    120 updates of 64 rows, and three seeds. Within each seed, arch-matched comparisons
    use the same initialization and index draws from equally sized training tables. We
    score the final checkpoint. The shuffled-label run permutes labels between training
    families before rotating them, so the labels remain consistent within a family.

    **Make a prediction first:** At 64 labelled families, how much will all eight views
    improve the flat classifier over eight repeats? Which architecture could already
    behave the same on all views before seeing any data?
    ''')
    code('''
    class CircularReader(nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = nn.Linear(12, 16)
            self.readout = nn.Linear(16, 1)

        def forward(self, x, wrap=True):
            return shared_logits(x, self.detector, self.readout, wrap=wrap)


    class FlatReader(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(LENGTH * 4, 48), nn.ReLU(), nn.Linear(48, 1))

        def forward(self, x):
            one_hot = F.one_hot(x, num_classes=4).float().flatten(start_dim=1)
            return self.layers(one_hot).squeeze(-1)


    METHODS = {
        "Flat · repeat": (False, [0] * LENGTH, False),
        "Flat · rotate": (False, VIEWS, False),
        "Flat · shuffled labels": (False, VIEWS, True),
        "Shared · repeat": (True, [0] * LENGTH, False),
        "Shared · rotate": (True, VIEWS, False),
    }


    def fit(budget, task, seed):
        shared, offsets, shuffled = task
        target = y_train[:budget]
        if shuffled:
            target = np.random.default_rng(seed + 10000).permutation(target)
        rows, target = make_views(pool_train[:budget], target, offsets)
        x, y = torch.from_numpy(rows), torch.as_tensor(target, dtype=torch.float32)
        torch.manual_seed(seed)
        model = CircularReader() if shared else FlatReader()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        batches = torch.Generator().manual_seed(seed + 1000)
        for _ in range(UPDATES):
            indices = torch.randint(len(x), (BATCH,), generator=batches)
            loss = F.binary_cross_entropy_with_logits(model(x[indices]), y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return model


    test_rows, test_views_truth = make_views(pool_test, y_test, VIEWS)
    test_x = torch.from_numpy(test_rows)


    @torch.no_grad()
    def correct_on_views(model, views, truth):
        return (model(views) > 0).numpy() == truth


    def correct_on_test(model):
        correct = correct_on_views(model, test_x, test_views_truth)
        return correct.reshape(len(pool_test), len(VIEWS))


    results = {
        name: {
            budget: np.stack([correct_on_test(fit(budget, task, seed)) for seed in SEEDS])
            for budget in BUDGETS
        }
        for name, task in METHODS.items()
    }
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    styles = [
        ("#005c80", "--", "o", "#005c80", 6),
        ("#005c80", "-", "o", "#005c80", 6),
        ("#65646e", ":", "o", "#65646e", 6),
        ("#995014", "--", "o", "none", 10),
        ("#995014", "-", "D", "#995014", 5),
    ]
    for (name, by_budget), (color, line, mark, fill, size) in zip(results.items(), styles, strict=True):
        per_seed = np.array([by_budget[b].mean(axis=(1, 2)) for b in BUDGETS])
        ax.plot(BUDGETS, per_seed.mean(axis=1), color=color, linestyle=line, marker=mark,
                markerfacecolor=fill, markersize=size, label=name)
        ax.scatter(np.repeat(BUDGETS, len(SEEDS)), per_seed.ravel(), color=color, alpha=0.35, s=12)
        print(f"{name:25s}", "  ".join(f"{score:.3f}" for score in per_seed.mean(axis=1)))
    ax.set(xscale="log", xticks=BUDGETS, xticklabels=BUDGETS, ylim=(0.38, 1.04),
           xlabel="Distinct labelled training families", ylabel="Accuracy on unseen families",
           title="Views per label change the learning curve for a flat classifier")
    ax.minorticks_off()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, frameon=False)
    plt.show()

    rotated = results["Flat · rotate"][64][0]
    repeated = results["Flat · repeat"][64][0]
    interval = np.quantile(paired_family_bootstrap(rotated, repeated, np.random.default_rng(5), 2000), [0.025, 0.975])
    print(f"64 families, seed {SEEDS[0]} · rotate gain {(rotated.mean() - repeated.mean()):+.3f};"
          f" paired family bootstrap [{interval[0]:+.3f}, {interval[1]:+.3f}]")
    ''')
    md('''
    At 64 families, which reader gains from seeing new rotations?

    <details><summary>Answer</summary>

    At 64 families, the flat reader moves from **62.4%** with repeats to **84.1%** with rotations.
    The seed-11 improvement is 23.0 percentage points and the paired family resampling interval
    runs from 20.6 to 25.4 points. This interval describes variation across test families for
    those two fitted models. The dots on the plot show variation across three training seeds.
    It takes more labels for the repeat-only arm to reach 75% in this sweep.

    The shared model reaches **98.0%** with either policy at 64 families. Each training view of
    a given ring yields the same pooled features. The two models also have different parameter
    counts (225 shared and 1,633 flat), so interpret their accuracy gap as a comparison of
    complete architectures.
    The flat model trained with shuffled family labels scores 47.2% at 64 families. That control
    checks whether the augmentation pipeline yields high accuracy even after we remove the
    intended association between training rings and labels.

    </details>

    ### Summary of 2️⃣

    A new labelled family and a new view have different costs and can have different benefits.
    Correct rotations improved the flat model at every budget we ran. The shared reader can
    use a detector learned at any position and already handles rotations by construction.

    ### Could a reader pass without seeing a ring?

    Look back at `make_pool`. We interleaved one negative and one positive to keep
    the training budgets balanced. The rule also puts information into the **order**
    of the evaluation families. A predictor with access to the row number could use it.
    Test that possibility on one original view per family, keeping the ring and
    its label together. Use a fixed trained model and do no further tuning.
    ''')
    exercise(
        '''
        ### Exercise 6 · Compare a classifier with an order-only rule

        > Difficulty 🔴🔴🔴⚪⚪
        >
        > Importance 🔵🔵🔵🔵⚪
        >
        > You should spend up to 9 minutes on this exercise.

        `rows` contains one ring per family and `truth` is a NumPy vector of
        binary labels. `predict(rows)` returns one prediction per row. Score it
        beside a rule that always alternates 0, 1, 0, 1 in presentation order.
        Repeat after applying permutation `order` to **both** rows and labels.
        Call the predictor on both orderings. Return a 2×2 array of accuracies
        with original and permuted order as rows, model and alternating rule as columns.
        Keep the inputs unchanged.
        ''',
        '''
        def compare_order(predict, rows, truth, order):
            raise NotImplementedError("Check what travels with the example.")
        ''',
        '''
        def compare_order(predict, rows, truth, order):
            alternating = np.arange(len(truth)) % 2
            def score(x, y):
                return [(predict(x) == y).mean(), (alternating == y).mean()]
            return np.array([score(rows, truth), score(rows[order], truth[order])])
        ''',
        '''
        def test_order(fn):
            x = np.array([[0], [1], [1], [0]])
            y = np.array([0, 1, 0, 1])
            # A one-step rotation differs from its inverse.
            order = np.array([1, 2, 3, 0])
            calls = []
            def predict(rows):
                calls.append(rows.copy())
                return rows[:, 0]
            np.testing.assert_allclose(fn(predict, x, y, order), [[0.5, 1.], [0.5, 0.]])
            np.testing.assert_array_equal(x[:, 0], [0, 1, 1, 0])
            np.testing.assert_array_equal(y, [0, 1, 0, 1])
            assert any(np.array_equal(item, x[order]) for item in calls), "Call predict on rows[order]."
            shuffled = np.array([3, 0, 1, 2])
            np.testing.assert_allclose(fn(predict, x, x[:, 0], shuffled), [[1., .5], [1., .5]])
            # A deliberately order-dependent predictor must get a new call too.
            np.testing.assert_allclose(
                fn(lambda rows: np.arange(len(rows)) % 2, x, y, order),
                [[1., 1.], [0., 0.]],
            )
            print("Model, order-only rival and reordered labels checked.")

        test_order(compare_order)
        ''',
        "Which prediction should stay in the same slot when a ring moves to a different slot?",
        "Model, order-only rival and reordered labels checked.",
    )
    md('''
    **Make a prediction first:** Which reader will change its score when we shuffle
    all 384 families? Would using distinct training and test families prevent it?
    ''')
    code('''
    fixed_reader = fit(64, METHODS["Flat · rotate"], 11)

    @torch.no_grad()
    def read_rows(rows):
        return (fixed_reader(torch.from_numpy(rows)) > 0).numpy()

    order = np.random.default_rng(59).permutation(len(pool_test))
    print("First six labels before and after the shuffle:", y_test[:6], y_test[order][:6])
    order_scores = compare_order(read_rows, pool_test, y_test, order)
    print("                        Flat reader   Order only")
    for label, pair in zip(("Original order", "Shuffled families"), order_scores, strict=True):
        print(f"{label:22s} {pair[0]:10.1%}   {pair[1]:10.1%}")
    ''')
    md('''
    Which score could you get from an empty file with exactly the right number of rows?

    <details><summary>Answer</summary>

    The alternating rule scores 100% in the original order because we built the table
    that way. It falls to 53.6% after the shuffle. Our model reads each ring
    independently and keeps its 85.4% accuracy. This checks one possible leak. A different leak,
    such as seeing rotated duplicates in training, would survive the shuffle.
    This diagnostic uses only the original view, so its score can differ from the
    eight-view family means on the previous plot.

    </details>

    ## Try it yourself

    Keep the presentation budget at eight rows per family. The trial below uses four
    consecutive starting points twice each. Choose four starting points spaced out over
    the ring and run the cell again. Where should diversity help? Compare both controls on the
    same development panel of 128 families. It excludes every training and test family, including
    their rotations. Iterate on development scores. To assess a rule you chose here, freeze the
    rule and evaluate it on a fresh panel.
    ''')
    code('''
    # Change these eight offsets while holding the row budget and seed fixed.
    my_offsets = [0, 1, 2, 3] * 2
    trial_seed = SEEDS[1]
    already_used = {orbit_key(row) for row in rings}
    dev_rings, dev_labels = make_pool(64, seed=421, excluded=already_used)
    assert already_used.isdisjoint(orbit_key(row) for row in dev_rings)
    dev_views, dev_truth = make_views(dev_rings, dev_labels, VIEWS)
    dev_x = torch.from_numpy(dev_views)

    def score_dev(model):
        return correct_on_views(model, dev_x, dev_truth).mean()

    trial = fit(64, (False, my_offsets, False), trial_seed)
    trial_acc = score_dev(trial)
    same_seed_arms = [
        score_dev(fit(64, METHODS[name], trial_seed)) for name in ("Flat · repeat", "Flat · rotate")
    ]
    print(f"DEV seed {trial_seed}: repeats {same_seed_arms[0]:.1%}, your views {trial_acc:.1%},"
          f" all eight {same_seed_arms[1]:.1%}")
    ''')
    md('''
    With seed 23, the development accuracies are **61.6%** for repeats, **74.3%** for
    the four consecutive starts, and **83.1%** for all eight starts. These are measurements
    on the same development families and one training seed.
    ''')
    md(r"""
    ### Exercise · Which average belongs to a family? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    A data-cleaning step leaves eight test views for one family and two
    for another. Model A gets 6/8 and 0/2 right. Model B gets 3/8 and 2/2.
    Which model wins over all rows? Which wins on the average family? What
    must change in the paired bootstrap if families have unequal coverage?

    <details><summary>Hint</summary>

    Start by sampling a family uniformly. What is the chance that it is the second family?

    </details>

    <details><summary>Solution</summary>

    A wins over rows, 60% to 50%. The equal-family scores are 37.5% for
    A and 68.75% for B. Compute each model’s rate within each family, then
    resample the paired differences between those rates, with one vote per
    family. Missing views might still be harder than retained ones. Report
    coverage and check why those six views disappeared.

    </details>

    **What did we establish?** The lookup checks family overlap. The rotation contrast fixes presentation count. The order shuffle checks whether a decision travels with its ring.
    """)
    md('## 🎯 Held-out Quiz')
    md('''
    Allow 20–25 minutes. Predict each outcome before you run the quiz experiments. Use one
    letter and one sentence that points to a result you measured. Where the question uses a
    median, compute it across the three new training seeds **101, 103 and 107** on the
    lesson's fixed test families. Accuracy and recall below are fractions from 0 to 1.
    Changes in accuracy are absolute differences in those fractions.

    ### Q1 · Medium · An intermediate label budget

    **From the lesson.** You measured the gap between all eight views and eight repetitions.
    **This question changes** the budget to 32 families and uses the new seeds.

    ```diff
    - fit(64, METHODS[method], seed)  # each flat arm with true labels
    + fit(32, METHODS[method], seed)
    ```

    What is the median paired test accuracy gain, rotate minus repeat?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.05 | 0.05–0.15 | 0.15–0.30 | 0.30–0.45 | 0.45 or above |

    ### Q2 · Hard · Move the seam into the model

    **From the lesson.** The shared reader pools over every window, including windows crossing
    the seam. **This question changes** evaluation at 64 families by dropping the last two
    windows of each ring after training. Score only positive test views whose pattern occurs
    exclusively across the seam. This keeps the fitted weights and the test examples fixed.

    ```diff
    - shared_logits(seam_views, detector, readout, wrap=True)
    + shared_logits(seam_views, detector, readout, wrap=False)
    ```

    What is the median drop in recall (with wrap minus without wrap)?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.20 | 0.20–0.40 | 0.40–0.55 | 0.55–0.65 | 0.65 or above |

    ### Q3 · Easy · Familiar families in a new mixture

    **From the lesson.** The exact lookup could recover arbitrary labels when their families
    appeared in training. **This question changes** the split to 32 training families, one
    view each, and 80 queried families, all at offset three. Exactly 32 of the queried
    families are also in the bank. Predict lookup coverage, the fraction of query keys found
    in the bank, regardless of the labels.

    ```diff
    - lookup_predictions(leak_rows[train_ix], leak_truth[train_ix], leak_rows[test_ix])
    + lookup_predictions(rings[:32], random_labels[:32], np.roll(rings[:80], -3, axis=1))
    ```

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.45 | 0.45–0.60 | 0.60–0.75 | 0.75–0.90 | 0.90 or above |

    ### Q4 · Hard · Two starts, four repeats each

    **From the lesson.** Rotating inputs helped the flat reader. **This question changes** the
    budget to 128 families and trains on just two starting positions, opposite each other.
    Each family still has eight rows in the training table. We sample those rows
    with replacement, so a family can appear more or less often during training.

    ```diff
    - fit(64, (False, VIEWS, False), seed)
    + fit(128, (False, [0, 4] * 4, False), seed)
    ```

    What is the median test accuracy?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.55 | 0.55–0.65 | 0.65–0.70 | 0.70–0.84 | 0.84 or above |

    ### Q5 · Medium · More families with wrong answers

    **From the lesson.** The shuffled-label control keeps labels coherent across each family's
    rotations. **This question changes** its training budget to 128 families. Keep the
    evaluation labels and all eight training rotations.

    ```diff
    - fit(64, METHODS["Flat · shuffled labels"], seed)
    + fit(128, METHODS["Flat · shuffled labels"], seed)
    ```

    What is the median test accuracy?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 0.38 | 0.38–0.57 | 0.57–0.67 | 0.67–0.77 | 0.77 or above |

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    ''')
    code('''
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    ''')
    md(
        '**Spoiler warning.** The answer key is in the next cell. Record your predictions above before you open it.'
    )
    code('''
    quiz = Quiz({
        "Q1": Interval("c", points=1),
        "Q2": Interval("e", points=1),
        "Q3": Interval("a", points=1),
        "Q4": Interval("d", points=1),
        "Q5": Interval("b", points=1),
    })
    quiz.score(my_answers)
    ''')
    md('''
    <details><summary>Reveal Q1</summary>

    The answer is **c**.

    The gains in seed order are `+0.235`, `+0.207` and `+0.233`. The median is `+0.233`.
    The gap at 64 families already showed that encountering the same feature at new positions
    is useful to the flat reader. If you chose **a**, look at how few distinct positions were
    observed for each pattern in the repeated arm. The rotation benefit already appears at
    this smaller label budget.

    </details>

    <details><summary>Reveal Q2</summary>

    The answer is **e**.

    Recall with wrap is `1.000` for each seed. Without wrap it is `0.039`, `0.089`, `0.303`.
    The median drop is `0.911`. All 380 evaluated views (from 190 families) contain the
    complete pattern only across the seam. In Exercise 4, dropping windows removed the
    hand-written pattern detector's response on a seam case. If you chose **a**, look at
    which starts remain visible. If you expected exactly zero recall, remember the trained
    reader can still act on partial patterns and other windows correlated with the label.

    </details>

    <details><summary>Reveal Q3</summary>

    The answer is **a**.

    The lookup covers `32/80 = 0.400`. The family key in the row-split experiment is
    exactly invariant at every starting position. If you chose **e**, count how many of the
    80 query families have any training row. Every query uses an unseen offset and 48 query
    families have unseen keys.

    </details>

    <details><summary>Reveal Q4</summary>

    The answer is **d**.

    The test accuracies are `0.767`, `0.781`, `0.754` and the median is `0.767`. The lesson
    showed that the flat reader benefits when a given feature is presented in multiple
    positions. If you chose **e** based on the 64-family all-rotation fit, account for the
    much narrower set of within-family views with this policy. Read this number as the result
    of a policy change at a new label budget.

    </details>

    <details><summary>Reveal Q5</summary>

    The answer is **b**.

    The test accuracies are `0.524`, `0.533`, `0.441` and the median is `0.524`. Shuffled labels
    preserve their coherence within a family, but their alignment with the compass rule is
    accidental. If you chose **d** based on the flat reader's rising curve, look at the control
    line as the budget grows. More labels helped the flat reader when the labels taught the
    same rule across families.

    </details>

    <details><summary>Help - how should I read this figure?</summary>

    Each panel shows the quantity to predict and the four cutoffs separating letters.
    The filled point is the median and the small points show the training seeds. The
    coverage panel has one deterministic result. The scales differ so you can see both
    small changes in accuracy and large drops in recall.

    </details>

    ### What this quiz tested

    - Use family coverage to explain why memorized labels transfer to some views.
    - Predict which changes to data coverage help a position-sensitive learner.
    - Explain a model failure by identifying which evidence its windows can collect.

    Try reproducing Q2 with a different seed. Does removing the seam usually change recall
    on the same restricted set? The cell defines `seam` so you can check additional fits.
    ''')
    code('''
    quiz_seeds = (101, 103, 107)
    quiz_values = {qid: [] for qid in ("Q1", "Q2", "Q3", "Q4", "Q5")}
    window_inside = (
        (test_rows[:, :-2] == 0) & (test_rows[:, 1:-1] == 1) & (test_rows[:, 2:] == 2)
    ).any(axis=1)
    seam = ring_label(test_rows) & ~window_inside
    assert seam.dtype == np.bool_ and seam.shape == test_views_truth.shape
    assert seam.sum() == 380 and test_views_truth[seam].all()

    _, covered = lookup_predictions(rings[:32], random_labels[:32], np.roll(rings[:80], -3, axis=1))
    quiz_values["Q3"] = [covered.mean()]
    for seed in quiz_seeds:
        augmented = correct_on_test(fit(32, METHODS["Flat · rotate"], seed)).mean()
        repeated = correct_on_test(fit(32, METHODS["Flat · repeat"], seed)).mean()
        quiz_values["Q1"].append(augmented - repeated)
        shared = fit(64, METHODS["Shared · repeat"], seed)
        with torch.no_grad():
            wrap_recall = (shared(test_x[seam]) > 0).float().mean().item()
            trim_recall = (shared(test_x[seam], wrap=False) > 0).float().mean().item()
        quiz_values["Q2"].append(wrap_recall - trim_recall)
        quiz_values["Q4"].append(correct_on_test(fit(128, (False, [0, 4] * 4, False), seed)).mean())
        quiz_values["Q5"].append(correct_on_test(fit(128, METHODS["Flat · shuffled labels"], seed)).mean())

    edges = {
        "Q1": [0.05, 0.15, 0.30, 0.45],
        "Q2": [0.20, 0.40, 0.55, 0.65],
        "Q3": [0.45, 0.60, 0.75, 0.90],
        "Q4": [0.55, 0.65, 0.70, 0.84],
        "Q5": [0.38, 0.57, 0.67, 0.77],
    }
    metric_names = ["Rotation gain", "Seam recall drop", "Family coverage", "Two-view accuracy", "Shuffled accuracy"]
    medians = {}
    for qid, values in quiz_values.items():
        assert np.isfinite(values).all(), (qid, values)
        medians[qid] = float(np.median(values))
    figure, axes = plt.subplots(5, 1, figsize=(7.5, 7.5), layout="constrained")
    for ax, (qid, values), label in zip(axes, quiz_values.items(), metric_names, strict=True):
        median = medians[qid]
        for edge in edges[qid]:
            ax.axvline(edge, color="#9c9b9b", linestyle="--", linewidth=1)
        ax.scatter(values, [0.38] * len(values), color="#007d93", s=20, label="Seed or deterministic run")
        ax.scatter([median], [0.68], color="#984810", marker="D", s=34, label="Median")
        ax.set(xlim=(max(0, min(median, *edges[qid]) - 0.12), min(1.02, max(*values, *edges[qid]) + 0.09)),
               ylim=(0, 1.05), yticks=[], xlabel=f"{qid} · {label}")
        print(qid, " ".join(f"{value:.3f}" for value in values), f"median {median:.3f}")
    axes[0].legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.32), frameon=False)
    figure.suptitle("New settings tested on the compass-ring task")
    plt.show()
    observed_key = {}
    for qid, value in medians.items():
        assert np.isfinite(value), (qid, value)
        observed_key[qid] = "abcde"[sum(value >= edge for edge in edges[qid])]
    assert observed_key == {qid: item.key for qid, item in quiz.questions.items()}, observed_key
    ''')
    md('''
    ## ☆ Bonus

    **Try a different symmetry.** Define a rule that requires `N E S` specifically at the
    first three positions. Write an assertion that checks whether all eight rotations
    preserve this new label. Design a smaller set of views that preserves the rule, and
    predict which reader will need to change its architecture. Check whether two rotated
    views of a single ring can now supply contradictory targets to the shared reader.

    **Change the evaluation question.** A ring-level test holds out complete cyclic orbits.
    It can still contain many small windows seen during training. Hold out whole families
    that contain a chosen local context, such as a `W` immediately before the `N E S` pattern,
    and keep the class balance in the new test. Will the circular model preserve its
    advantage? State whether you want a shift in the local context or a shift in the label
    rule before drawing a conclusion.

    **What carries over?** Label-preserving views have to match the task you plan to score.
    This task uses one engineered rule and a clean, balanced test set. Other tasks can have
    noisy labels, missing evidence or transformations that change the correct answer. The
    data split, architecture and training budget you choose determine which generalization
    claim your experiment can support.

    Continue with the [CS 312 Generalization handout](https://deep-learning-alchemy.github.io/assets/assignments/a6_generalization.pdf)
    and the [unit quiz](https://deep-learning-alchemy.github.io/quiz-generalization.html).
    ''')
    return cells
