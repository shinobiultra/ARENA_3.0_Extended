"""Grow a trained next-token model and compare where its capacity goes."""

from textwrap import dedent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Build the learner or worked version of the original Capacity companion."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError("kind must be exercises or solutions")
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata))

    def exercise(name, task, hint, stub, answer, test, *, minutes=8, difficulty=2):
        question = dedent(task).strip()
        help_text = dedent(hint).strip()
        red = "🔴" * difficulty + "⚪" * (5 - difficulty)
        md(
            f"### Exercise - {name}\n\n"
            f"> ```yaml\n> Difficulty: {red}\n> Importance: 🔵🔵🔵🔵⚪\n>\n"
            f"> You should spend up to {minutes} minutes on this exercise.\n> ```\n\n"
            f"{question}\n\n<details><summary>Hint</summary>\n\n{help_text}\n\n</details>"
        )
        code(answer if kind == "solutions" else stub, "exercise-definition")
        code(test, "exercise-test")
        if kind == "exercises":
            md(
                f"<details><summary>Solution</summary>\n\n```python\n{dedent(answer).strip()}\n```\n\n</details>"
            )

    md(r"""
    # Capacity in a tiny next-token model

    Give the model the prefix `mode 0, token 2, token 5`. The next symbol is 1.
    Change the mode token to 1 and the next symbol becomes 4. We train a small
    residual network to predict these symbols. Then we give its trained
    checkpoint more capacity. Can you add 150 weights and preserve every
    prediction on the very next forward pass?

    In this section you will:

    - Widen a trained block and insert a new block while preserving the logits.
    - Compare more width, more depth, shared passes and two selectively active experts.
    - Measure one prediction loss under equal token budgets and equal estimated training work.
    - Compress the vocabulary readout and measure which directions its gradient cannot follow.

    ## Content & Learning Objectives

    **Grow the model.** Copy a trained block into a wider layout, insert an
    identity residual block and verify both against unchanged and broken-copy controls.

    **Spend the budget.** Dispatch one expert per prefix, account for stored
    weights and active matrix work, and train matched branches. Read the loss
    curves at both matched budgets.

    **Check the output bottleneck.** Compress the trained vocabulary head and
    separate the immediate loss from its ability to transmit a training signal.

    **Held-out Quiz.** Predict changes to five new capacity comparisons and
    run them on a separate set of prefixes.

    Prerequisites are linear layers and cross-entropy, plus basic PyTorch
    training. Review [ARENA 0.3 Optimization & Hyperparameters](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb).
    The comparisons connect to [CS 312 Capacity, pinned assignment code](https://github.com/deep-learning-alchemy/assignments/tree/d2407116240a41790fa0ff860b96dae3b08b72ec)
    and its [handout](https://deep-learning-alchemy.github.io/assets/assignments/a5_capacity.pdf).
    """)

    md(r"""
    ## Setup code

    Run locally with PyTorch, NumPy and Matplotlib. The complete run, including
    the quiz, takes about ten seconds on one CPU thread and needs no data or model downloads.
    Each prefix is a mode token and two four-bit tokens. We expose their bits
    as input features and predict one of eight output symbols. The two modes
    choose different XOR pairs and a bit to copy. For example, with bits in
    low-to-high order, mode 0 uses `x[0] xor y[1]`, `x[2] xor y[3]` and
    `x[1]` as the three output bits, from highest to lowest.

    We group both modes of each lexical pair into the same split. The model
    sees 144 training pairs. The 40 development pairs are for curves and
    exploration. The 48 test pairs are for the fixed comparisons. The quiz
    uses another 24 pairs. Loss is mean negative log probability in nats
    per next token. Every step draws 48 training prefixes with replacement.

    The encoder is a dense stem plus a residual block. The stem produces 12
    coordinates. Each block maps 12 → 6 → 12 with a tanh between the maps,
    then adds its output to the running state. The vocabulary projection
    reads that final state. This tiny model isolates the capacity changes
    without attention or a learned token embedding.
    """)
    code("""
    import copy
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)

    learner = next(
        p / "infrastructure" / "extension" / "learner"
        for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "infrastructure" / "extension" / "learner" / "quiz.py").is_file()
    )
    sys.path.insert(0, str(learner))
    from quiz import Interval, Quiz

    INPUT_SIZE, WIDTH, INNER, VOCAB = 10, 12, 6, 8
    BATCH, PARENT_STEPS, POST_STEPS, LR = 48, 180, 150, 0.015
    SEEDS = (7, 19)

    def make_splits():
        rng = np.random.default_rng(53)
        partitions = np.split(rng.permutation(16**2), [144, 184, 232])
        splits = {}
        for name, pair_ids in zip(("train", "dev", "test", "quiz"), partitions, strict=True):
            left, right = pair_ids // 16, pair_ids % 16
            x = ((left[:, None] >> np.arange(4)) & 1).repeat(2, axis=0)
            y = ((right[:, None] >> np.arange(4)) & 1).repeat(2, axis=0)
            mode = np.tile([0, 1], len(pair_ids))
            high = np.where(mode == 0, x[:, 0] ^ y[:, 1], x[:, 3] ^ y[:, 0])
            mid = np.where(mode == 0, x[:, 2] ^ y[:, 3], x[:, 1] ^ y[:, 2])
            low = np.where(mode == 0, x[:, 1], y[:, 1])
            inputs = torch.tensor(np.column_stack((np.eye(2)[mode], x, y)))
            labels = torch.tensor(4 * high + 2 * mid + low, dtype=torch.long)
            # Pair-grouped arbitrary assignment. The mode route has equal groups;
            # keep the arbitrary route balanced too because every partition is even.
            arbitrary = rng.permutation(np.arange(len(pair_ids)) % 2).repeat(2)
            splits[name] = (
                inputs, labels, torch.tensor(mode), torch.tensor(arbitrary),
            )
        return splits

    datasets = make_splits()

    class Block(nn.Module):
        def __init__(self, width=WIDTH, inner=INNER):
            super().__init__()
            self.inner = inner
            self.up = nn.Linear(width, inner)
            self.down = nn.Linear(inner, width, bias=False)

        def forward(self, state, routes=None):
            return self.down(self.up(state).tanh())

    class Model(nn.Module):
        def __init__(self, inner=INNER):
            super().__init__()
            self.stem = nn.Linear(INPUT_SIZE, WIDTH)
            self.blocks = nn.ModuleList([Block(inner=inner)])
            self.head = nn.Linear(WIDTH, VOCAB, bias=False)
            self.register_parameter("loop_gate", None)
            self.extra_passes = 0

        def forward(self, inputs, routes):
            state = self.stem(inputs).tanh()
            for block in self.blocks:
                state = state + block(state, routes)
            if self.loop_gate is not None:
                for _ in range(self.extra_passes):
                    state = state + self.loop_gate * self.blocks[0](state, routes)
            return self.head(state)

    def routes_for(data, method):
        if callable(method):
            return method(data)
        if method == "mode":
            return data[2]
        if method == "arbitrary":
            return data[3]
        if method == "single":
            return torch.zeros_like(data[2])
        raise ValueError(f"Unknown route: {method}")

    @torch.no_grad()
    def read_loss(model, data, route="mode"):
        return F.cross_entropy(model(data[0], routes_for(data, route)), data[1]).item()

    def training_batches(seed, steps):
        rng = np.random.default_rng(seed)
        return torch.tensor(rng.integers(len(datasets["train"][0]), size=(steps, BATCH)))

    def train_path(model, batches, *, route="mode", dev_steps=(), saved_steps=()):
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        train = datasets["train"]
        routes = routes_for(train, route)
        dev_loss, saved = {}, {}
        for step in range(len(batches) + 1):
            if step in dev_steps:
                dev_loss[step] = read_loss(model, datasets["dev"], route)
            if step in saved_steps:
                saved[step] = copy.deepcopy(model)
            if step == len(batches):
                break
            indices = batches[step]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(train[0][indices], routes[indices]), train[1][indices])
            loss.backward()
            optimizer.step()
        return dev_loss, saved

    def train_parent(seed):
        torch.manual_seed(seed)
        model = Model()
        train_path(model, training_batches(seed + 500, PARENT_STEPS))
        return model
    """)

    md(r"""
    ## Grow the model without changing its answer

    The checkpoint is already useful. A bad transplant changes what it predicts
    before it learns anything new. For widening, start with one hidden unit that
    adds `v · tanh(w @ x + b)` to the state. If you give the same input to two
    copies, they contribute twice as much unless they split the original outgoing
    vector. Shares of ¾ and ¼ still sum to one. They give the copies different
    gradients once you start training.

    Unit 4 traces gradients through a shortcut in a deep readout.
    Can you use a shortcut to add a block that leaves every prediction
    unchanged on its first pass and still gets a gradient?

    Write the new block as `state + update(state)`. A zero
    output map makes the first forward pass the identity. Random input weights
    let the first backward pass train the output map. You can check which
    gradients arrive before you spend a single update.
    """)
    exercise(
        "widen the trained residual block",
        """
        Implement `widen(block, parents, shares)`. Entry `j` in the new hidden layer
        copies input weights and bias from hidden unit `parents[j]`. Multiply its
        outgoing column by `shares[j]`. For each original unit, its descendants'
        shares sum to one. The new block may have an uneven number of descendants.
        Return a new trainable block and leave the original intact.
        """,
        "PyTorch stores Linear weights as [output, input]. Copies index rows of the first map and columns of the second.",
        """
        def widen(block, parents, shares):
            raise NotImplementedError("Copy the incoming map and split the outgoing vectors.")
        """,
        """
        def widen(block, parents, shares):
            result = Block(width=block.up.in_features, inner=len(parents))
            with torch.no_grad():
                result.up.weight.copy_(block.up.weight[parents])
                result.up.bias.copy_(block.up.bias[parents])
                result.down.weight.copy_(block.down.weight[:, parents] * shares)
            return result
        """,
        """
        torch.manual_seed(480)
        probe_block = Block(width=4, inner=3)
        probe_inputs = torch.tensor([[0.8, -0.5, 0.0, 1.1], [-1.0, 0.2, 0.8, -0.1]])
        parents = torch.tensor([2, 0, 1, 0, 2, 2])
        shares = torch.tensor([0.6, 0.75, 1.0, 0.25, 0.2, 0.2])
        out_before = probe_block(probe_inputs).detach().clone()
        copied = widen(probe_block, parents, shares)
        assert copied.up.out_features == 6 and copied is not probe_block
        assert all(p.requires_grad for p in copied.parameters()), "Keep both maps trainable after the copy."
        torch.testing.assert_close(copied(probe_inputs), out_before, atol=1e-12, rtol=0)
        torch.testing.assert_close(copied.down.weight[:, 1], 0.75 * probe_block.down.weight[:, 0])
        with torch.no_grad():
            copied.up.weight[0].add_(1)
        torch.testing.assert_close(probe_block(probe_inputs), out_before)
        print("Widening passed: reordered copies, unequal shares and independent weights.")
        """,
    )
    exercise(
        "insert a learnable identity block",
        """
        Implement `append_identity(model, seed)`. Deep-copy the model, append
        a new block of inner width `INNER` with a zero output map, and keep
        the usual random incoming weights. Make the random initialization
        reproducible without altering the caller's torch RNG state.
        """,
        "Use copy.deepcopy and torch.random.fork_rng(devices=[]). Only zero the last affine map.",
        """
        def append_identity(model, seed):
            raise NotImplementedError("Append a residual update that starts at zero.")
        """,
        """
        def append_identity(model, seed):
            grown = copy.deepcopy(model)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                block = Block()
            with torch.no_grad():
                block.down.weight.zero_()
            grown.blocks.append(block)
            return grown
        """,
        """
        torch.manual_seed(481)
        probe_model = Model()
        before_rng = torch.random.get_rng_state()
        deeper = append_identity(probe_model, 49)
        torch.testing.assert_close(torch.random.get_rng_state(), before_rng)
        other_seed = append_identity(probe_model, 50)
        with torch.random.fork_rng(devices=[]):
            torch.rand(7)
            replay = append_identity(probe_model, 49)
        torch.testing.assert_close(deeper.blocks[-1].up.weight, replay.blocks[-1].up.weight)
        assert not torch.equal(deeper.blocks[-1].up.weight, other_seed.blocks[-1].up.weight), (
            "The supplied seed should change the incoming map even when all logits match."
        )
        inputs = datasets["dev"][0][:8]
        route = datasets["dev"][2][:8]
        assert len(probe_model.blocks) == 1 and len(deeper.blocks) == 2
        torch.testing.assert_close(deeper(inputs, route), probe_model(inputs, route), rtol=0, atol=1e-12)
        F.cross_entropy(deeper(inputs, route), datasets["dev"][1][:8]).backward()
        assert deeper.blocks[-1].down.weight.grad.norm() > 0
        assert deeper.blocks[-1].up.weight.grad.norm() == 0
        assert all(p.grad is None for p in probe_model.parameters()), "Copy the inherited parameters too."
        print("Depth passed: logits preserved and the new output map gets a gradient.")
        """,
    )
    exercise(
        "Check each transplant against the same parent",
        """
        Implement `logit_drift(parent, variants, inputs, routes)`. Call each model
        on the same prefixes and routes under `torch.no_grad()`. Cache one parent
        forward. For each named model in the `variants` dictionary, report the largest
        absolute logit difference over all examples and output classes. Return a
        dictionary of Python floats. Include the broken transplant in the comparison.
        """,
        "A model can keep the winning token while its other scores change. What would argmax hide?",
        """
        def logit_drift(parent, variants, inputs, routes):
            raise NotImplementedError("Compare the full score arrays before any training.")
        """,
        """
        def logit_drift(parent, variants, inputs, routes):
            with torch.no_grad():
                base = parent(inputs, routes)
                return {name: (branch(inputs, routes) - base).abs().max().item()
                        for name, branch in variants.items()}
        """,
        """
        def test_drift(fn):
            calls = []
            def branch(offset):
                def forward(x, route):
                    assert not torch.is_grad_enabled()
                    calls.append(offset)
                    return torch.stack([x, torch.where(route == 1, offset, 0.)], dim=1)
                return forward
            x = torch.tensor([3., 4.])
            models = {"same": branch(0.), "changed": branch(-2.)}
            result = fn(branch(0.), models, x, torch.tensor([0, 1]))
            assert result == {"same": 0., "changed": 2.}, "The winning token stayed fixed."
            assert sorted(calls) == [-2., 0., 0.], "Reuse a single parent pass."
            print("Detected a logit change on one row with no decision flip.")

        test_drift(logit_drift)
        """,
        minutes=6,
    )
    md("""
    **Make a prediction first:** If you duplicate each trained unit twice without
    dividing its outgoing weights, will the logits still match?
    """)
    code("""
    def wide_copy(model, split=0.75):
        expanded = copy.deepcopy(model)
        parents = torch.arange(model.blocks[0].inner).repeat_interleave(2)
        shares = torch.tensor([split, 1 - split]).repeat(model.blocks[0].inner)
        expanded.blocks[0] = widen(model.blocks[0], parents, shares)
        return expanded

    def shared_copy(model, extra=1):
        repeated = copy.deepcopy(model)
        repeated.extra_passes = extra
        repeated.loop_gate = nn.Parameter(torch.tensor(0.0))
        return repeated

    parents_by_seed = {seed: train_parent(seed) for seed in SEEDS}
    parent = parents_by_seed[SEEDS[0]]
    inputs, _, route, _ = datasets["dev"]
    naive = wide_copy(parent)
    with torch.no_grad():
        naive.blocks[0].down.weight.copy_(parent.blocks[0].down.weight.repeat_interleave(2, dim=1))
    transplants = {
        "Split copies": wide_copy(parent),
        "Identity depth": append_identity(parent, 89),
        "Zero-gated second pass": shared_copy(parent),
        "Unscaled copies": naive,
    }
    for label, difference in logit_drift(parent, transplants, inputs, route).items():
        print(f"{label:23s} maximum logit change {difference:.4g}")
    """)
    md("""
    Which transplant changed the scores even before training?

    <details><summary>Answer</summary>

    The exact surgeries match up to rounding on 80 development prefixes.
    Split copies move a logit by at most `8.9e-16`, and the two depth
    surgeries give exactly zero change. Unscaled copies add twice the old
    block update and move a logit by as much as 6.157. The zero-gated second
    pass reuses the first block and initially adds zero. Its gate can learn
    even though the second pass initially contributes no gradient to the
    shared weights. A preserved forward pass says nothing yet about which
    continuation will learn faster.

    </details>

    **Summary.** Treat the unchanged logits as a test of the transplant
    before comparing the expanded models after training.
    """)

    md(r"""
    ## Compare equal tokens and equal work

    One way to store two blocks without evaluating both is to let the prefix
    choose an expert. Both experts start as copies of the trained parent.
    The mode token is already part of every model's input. The mode route
    gives each expert one rule. An arbitrary route assigns both modes of
    each lexical pair to the same expert, so each expert sees both rules.
    On each split it assigns half the lexical pairs to each expert. The
    route tests task-aligned specialization, with no learned router.

    For a linear `a → b` layer we count `a*b` multiply–accumulates (MACs)
    per prefix. Count the stem, the active block projections, and the head.
    Training uses a matrix-work estimate of one forward plus two
    backward MAC totals, except the stem has no gradient to the input.
    Ignore bias, tanh, activation storage, gate arithmetic, indexing,
    optimizer work and all evaluation passes. A MAC convention of
    two floating-point operations doubles these estimates throughout.
    The sparse implementation really sends each row to just one expert.
    These counts cannot predict throughput when gather overhead matters.
    """)
    exercise(
        "dispatch only the selected expert",
        """
        Implement `sparse_dispatch(experts, state, routes)`. Call each expert
        on the rows selecting it and return the outputs in the original row order.
        The experts share an input and output shape. Do not execute experts
        with no assigned rows. Keep the path differentiable.
        """,
        "Use torch.nonzero(...).flatten() to obtain a row index. Test any empty group before calling the block.",
        """
        def sparse_dispatch(experts, state, routes):
            raise NotImplementedError("Send each row to one expert and restore row order.")
        """,
        """
        def sparse_dispatch(experts, state, routes):
            output = torch.empty_like(state)
            for index, expert in enumerate(experts):
                rows = (routes == index).nonzero().flatten()
                if len(rows):
                    output[rows] = expert(state[rows])
            return output
        """,
        """
        class CountingExpert(nn.Module):
            def __init__(self, factor):
                super().__init__()
                self.factor = nn.Parameter(torch.tensor(float(factor)))
                self.rows = 0
                self.calls = 0

            def forward(self, state):
                self.rows += len(state)
                self.calls += 1
                return self.factor * state

        experts = [CountingExpert(2), CountingExpert(-3), CountingExpert(7)]
        sample = torch.tensor([[2.0], [1.0], [4.0]], requires_grad=True)
        dispatched = sparse_dispatch(experts, sample, torch.tensor([1, 0, 1]))
        torch.testing.assert_close(dispatched, torch.tensor([[-6.0], [2.0], [-12.0]]))
        assert [expert.rows for expert in experts] == [1, 2, 0]
        assert experts[2].calls == 0, "Skip an unused expert entirely."
        dispatched.sum().backward()
        torch.testing.assert_close(sample.grad.flatten(), torch.tensor([-3.0, 2.0, -3.0]))
        torch.testing.assert_close(experts[0].factor.grad, torch.tensor(1.0))
        torch.testing.assert_close(experts[1].factor.grad, torch.tensor(6.0))
        assert experts[2].factor.grad is None
        print("Dispatch passed: row order, active work and gradients checked.")
        """,
    )
    code("""
    class RoutedBlock(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.inner = original.inner
            self.experts = nn.ModuleList([copy.deepcopy(original) for _ in range(2)])

        def forward(self, state, routes):
            return sparse_dispatch(self.experts, state, routes)

    def routed_copy(model):
        result = copy.deepcopy(model)
        result.blocks[0] = RoutedBlock(model.blocks[0])
        return result

    def head_macs(layer):
        if isinstance(layer, nn.Linear):
            return layer.in_features * layer.out_features
        return sum(head_macs(item) for item in layer)
    """)
    exercise(
        "count storage and active work separately",
        """
        Implement `budget(model)`, returning `(stored_parameters, forward_macs,
        train_macs)`. The first counts parameter scalars including biases.
        In the second, count the stem once, each block once, and any extra passes
        through the first shared block. A routed block has the `inner` width of
        one expert. Use `head_macs` for the output. The third uses two stem
        MAC totals and three for everything else. The convention excludes
        nonlinearities and the scalar gate multiply.
        """,
        "Framework parameter iteration deduplicates shared parameters. Your active MAC sum should still count each use separately.",
        """
        def budget(model):
            raise NotImplementedError("Stored parameters and active work answer different questions.")
        """,
        """
        def budget(model):
            stored = sum(p.numel() for p in model.parameters())
            stem = model.stem.in_features * model.stem.out_features
            width = model.stem.out_features
            active_inner = sum(block.inner for block in model.blocks)
            if model.loop_gate is not None:
                active_inner += model.extra_passes * model.blocks[0].inner
            rest = 2 * width * active_inner + head_macs(model.head)
            return stored, stem + rest, 2 * stem + 3 * rest
        """,
        """
        assert budget(parent) == (378, 360, 960)
        assert budget(wide_copy(parent)) == budget(append_identity(parent, 89)) == (528, 504, 1392)
        assert budget(routed_copy(parent)) == (528, 360, 960)
        assert budget(shared_copy(parent, extra=1)) == (379, 504, 1392)
        assert budget(shared_copy(parent, extra=2)) == (379, 648, 1824)
        print("Budget passed: two experts store 528 parameters, but use 360 MACs per prefix.")
        """,
    )
    md("""
    **Make a prediction first:** Widening and adding depth here both cost
    1,392 estimated training MACs per prefix. Mode-routed experts need
    960. At the same post-growth MAC budget, which branch gets the lowest
    loss? Would your answer change if all branches instead saw the same
    number of training tokens?

    Restart Adam for **every** branch, including the narrow continuation.
    Within each seed, they see the same post-growth minibatch sequence,
    stopping at 150 updates for equal tokens or the last complete update
    affordable at the narrow branch's budget. All branches inherit the
    same parent. The plots use development loss. The headline comparisons
    use test loss at the two fixed endpoints averaged across the two
    model seeds.
    """)
    code("""
    ORDER = ("Narrow", "Wider", "Deeper", "Shared pass", "Mode experts", "Arbitrary experts")

    def variants(model, seed):
        return {
            "Narrow": (copy.deepcopy(model), "mode"),
            "Wider": (wide_copy(model), "mode"),
            "Deeper": (append_identity(model, seed + 900), "mode"),
            "Shared pass": (shared_copy(model), "mode"),
            "Mode experts": (routed_copy(model), "mode"),
            "Arbitrary experts": (routed_copy(model), "arbitrary"),
        }

    def run_growth(model, seed, steps=POST_STEPS):
        batch_stream = training_batches(seed + 600, steps)
        train_per_prefix = budget(model)[2]
        shared_budget = steps * BATCH * train_per_prefix
        results = {}
        inputs, _, base_routes, _ = datasets["dev"]
        with torch.no_grad():
            baseline_logits = model(inputs, base_routes)
        for name, (branch, route) in variants(model, seed).items():
            with torch.no_grad():
                torch.testing.assert_close(
                    branch(inputs, routes_for(datasets["dev"], route)),
                    baseline_logits, atol=1e-10, rtol=0,
                )
            parameters, forward, train = budget(branch)
            equal_work = shared_budget // (BATCH * train)
            milestones = set(range(0, steps + 1, 15)) | {steps, equal_work}
            curve, saves = train_path(
                branch, batch_stream, route=route, dev_steps=milestones,
                saved_steps=(equal_work, steps),
            )
            results[name] = {
                "parameters": parameters, "forward": forward, "train": train,
                "work_step": equal_work, "curve": curve,
                "test_work": read_loss(saves[equal_work], datasets["test"], route),
                "test_tokens": read_loss(saves[steps], datasets["test"], route),
            }
        return results

    growth = [run_growth(parents_by_seed[seed], seed) for seed in SEEDS]
    print("Branch              stored  infer MACs  train MACs   work steps   work NLL  token NLL")
    for name in ORDER:
        row = growth[0][name]
        work = np.mean([result[name]["test_work"] for result in growth])
        tokens = np.mean([result[name]["test_tokens"] for result in growth])
        print(
            f"{name:18s} {row['parameters']:6d} {row['forward']:11d} {row['train']:11d} "
            f"{row['work_step']:12d} {work:10.4f} {tokens:10.4f}"
        )

    colors = ("#475569", "#0072B2", "#E69F00", "#9758A6", "#00866A", "#C64740")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for name, color in zip(ORDER, colors, strict=True):
        steps = np.array(list(growth[0][name]["curve"]))
        losses = np.array([list(result[name]["curve"].values()) for result in growth])
        examples = BATCH * steps
        macs = examples * growth[0][name]["train"] / 1e6
        for axis, x in zip(axes, (examples, macs), strict=True):
            axis.plot(x, losses.mean(axis=0), label=name, color=color, linewidth=1.8)
            axis.fill_between(x, losses.min(axis=0), losses.max(axis=0), color=color, alpha=0.09)
    axe = axes[1]
    axe.axvline(POST_STEPS * BATCH * budget(parent)[2] / 1e6, color="#64748B", linestyle="--")
    axes[0].set(xlabel="Next-token training targets after growth", ylabel="Development loss (nats)")
    axe.set(xlabel="Estimated post-growth training work (million MACs)")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("The same trained checkpoint, expanded six ways")
    plt.show()
    """)

    md("""
    Which branches beat the narrow model on test loss only when we match the number of tokens?

    <details><summary>Answer</summary>

    | Branch | Stored parameters | Inference MACs / prefix | Training MACs / prefix | Fixed-work test NLL | Fixed-token test NLL |
    |---|---:|---:|---:|---:|---:|
    | Narrow | 378 | 360 | 960 | 1.160 | 1.160 |
    | Wider | 528 | 504 | 1,392 | 1.256 | 1.142 |
    | Deeper | 528 | 504 | 1,392 | 1.217 | 1.090 |
    | Shared pass | 379 | 504 | 1,392 | 1.249 | 1.175 |
    | Mode experts | 528 | 360 | 960 | 0.959 | 0.959 |
    | Arbitrary experts | 528 | 360 | 960 | 1.420 | 1.420 |

    The mode experts win at both budgets. The arbitrary experts store and
    activate the same number of parameters, but divide examples without
    separating the rules. Their higher loss shows that extra storage alone
    was insufficient in this setup. We'll come back to what else changed
    when we switched routes.

    Both the wider and deeper branches beat the narrow model after 150 updates.
    At the same estimated work as the narrow model, each can afford only 103
    updates and both lose. On the right panel the dashed line marks the narrow
    branch's post-growth cap of 6.912 million MACs.
    Tokens and estimated MACs answer different questions. The bands cover
    the two seed results only. The ordering is conditional on one learning rate and a fixed
    data split.

    </details>

    ### Try it yourself

    The main experiment gives each copy ¾ or ¼ of its original outgoing
    weights. Change `copy_share` to `0.5` and keep the 45 post-growth updates
    fixed. Predict the step-zero logit gap and whether the two copies keep
    identical incoming weights. Both runs use the same parent and batches.
    """)
    code("""
    copy_share = 0.75
    comparison = wide_copy(parent, split=copy_share)
    comparison_inputs, _, comparison_routes, _ = datasets["dev"]
    with torch.no_grad():
        starting_gap = (
            comparison(comparison_inputs, comparison_routes) - parent(comparison_inputs, comparison_routes)
        ).abs().max().item()
    comparison_batches = training_batches(SEEDS[0] + 600, 45)
    comparison_curve, _ = train_path(comparison, comparison_batches, dev_steps=(0, 45))
    incoming = comparison.blocks[0].up.weight.detach().unflatten(0, (-1, 2))
    incoming_gap = (incoming[:, 0] - incoming[:, 1]).norm(dim=1).max().item()
    print(f"Starting maximum logit gap {starting_gap:.3g}")
    print(f"After 45 updates: maximum incoming weight gap {incoming_gap:.3g}")
    print(f"Development loss {comparison_curve[0]:.4f} to {comparison_curve[45]:.4f} nats")
    """)
    md("""
    What happened to the gap between copies after you changed the split?

    <details><summary>Answer</summary>

    Both splits preserve the initial logits to within `1.4e-15` on the
    development pairs. After 45 updates, the largest incoming weight gap is
    `0.158` with the ¾ split and `0` with equal shares. Equal copies get equal
    gradients and stay equal here. The unequal shares give the copies
    different gradients, so widening can create distinct features. At this
    endpoint their development losses are close, `1.3853` and `1.3848` nats.

    </details>

    **Summary.** A wider branch and a sparse branch can hold the same number
    of weights. The wider branch uses all of them at each prediction. Shared
    repetition spends more work to reapply almost the same stored model.
    The budget tells you which counterfactual you measured.
    """)

    md(r"""
    ## Check the vocabulary bottleneck

    Suppose the hidden state goes straight through an eight-output linear
    head. That head can use at most eight independent directions in logit
    space. A rank-two factorization permits only two. Approximate a
    trained head by taking the top singular directions instead of training
    from scratch. Two smaller linear maps implement that approximation.
    Their parameter and MAC costs can be larger than the original if the
    rank is too high.

    A vocabulary cross-entropy gradient is `softmax(logits) - one_hot(target)`.
    Holding the head fixed on this step, changing the hidden state can only
    move logits within the head's column space. Take the squared gradient
    outside that space and divide by the total squared gradient across
    rows. This checks a local gradient constraint of the frozen head. During
    training, changing the head's weights can rotate its column space.
    """)
    exercise(
        "factor a trained head",
        """
        Implement `truncate_head(head, rank)` for a bias-free linear head.
        Return two bias-free Linear layers in an `nn.Sequential`. Their
        product must equal the rank-`rank` truncation of the original
        weight matrix. Split each retained singular value evenly in log-scale
        between both factors.
        """,
        "If W ≈ U_r S_r V_rᵀ, use sqrt(S_r) @ V_rᵀ for the first map and U_r @ sqrt(S_r) for the second.",
        """
        def truncate_head(head, rank):
            raise NotImplementedError("Use the top singular directions of the trained head.")
        """,
        """
        def truncate_head(head, rank):
            left, values, right = torch.linalg.svd(head.weight.detach(), full_matrices=False)
            root = values[:rank].sqrt()
            first = nn.Linear(head.in_features, rank, bias=False)
            second = nn.Linear(rank, head.out_features, bias=False)
            with torch.no_grad():
                first.weight.copy_(root[:, None] * right[:rank])
                second.weight.copy_(left[:, :rank] * root)
            return nn.Sequential(first, second)
        """,
        """
        head = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[0.0, 4.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
        truncated = truncate_head(head, 2)
        expected = torch.tensor([[0.0, 4.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        first, second = truncated
        assert first.out_features == 2 and first.bias is None and second.bias is None
        torch.testing.assert_close(truncated(torch.eye(3)).T, expected)
        # Both maps should give the same scale to each hidden direction, in any basis.
        torch.testing.assert_close(first.weight @ first.weight.T, second.weight.T @ second.weight)
        print("Factorization passed: keeps the top two directions and balances the factor scales.")
        """,
    )
    exercise(
        "measure gradient energy outside the head",
        """
        Implement `offspace(logits, targets, weight, rank)`. Use the first
        `rank` left singular vectors of `weight` as a column basis.
        Return the fraction of total squared cross-entropy gradient energy
        outside that basis. Each gradient is a row. Do not average per-row
        fractions because rows have different gradient norms.
        """,
        "Subtract (gradient @ basis) @ basis.T from the gradient. Then take the ratio of sums of squares.",
        """
        def offspace(logits, targets, weight, rank):
            raise NotImplementedError("Project each categorical gradient into the output subspace.")
        """,
        """
        def offspace(logits, targets, weight, rank):
            basis = torch.linalg.svd(weight, full_matrices=False).U[:, :rank]
            residual = logits.softmax(dim=1) - F.one_hot(targets, logits.shape[1])
            outside = residual - (residual @ basis) @ basis.T
            return (outside.square().sum() / residual.square().sum()).item()
        """,
        """
        logits = torch.log(torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]]))
        labels = torch.tensor([0, 1])
        basis_test = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
        # Gradients [-.5,.25,.25] and [.1,-.8,.7] leave only .25 and .7 outside.
        total = 0.5**2 + 2 * 0.25**2 + 0.1**2 + 0.8**2 + 0.7**2
        assert np.isclose(offspace(logits, labels, basis_test, 2), (0.25**2 + 0.7**2) / total)
        assert np.isclose(offspace(logits, labels, basis_test, 3), 0.0)
        # Here the leading left singular vector selects the second output coordinate.
        rectangular = torch.tensor([[0., 0, 2, 0], [3, 0, 0, 0], [0, 1, 0, 0]])
        retained = 0.25**2 + 0.8**2
        assert np.isclose(offspace(logits, labels, rectangular, 1), 1 - retained / total)
        print("Gradient projection passed: both held-out rows enter the same denominator.")
        """,
    )
    md("""
    **Make a prediction first:** With the body and all prefixes held fixed,
    will the rank-four head always be cheaper than the original linear head,
    and how much next-token loss will you pay immediately?
    """)
    code("""
    def compress(model, rank):
        replacement = copy.deepcopy(model)
        replacement.head = truncate_head(model.head, rank)
        return replacement

    ranks = (2, 4, 8)
    readout_results = []
    test_data = datasets["test"]
    with torch.no_grad():
        source_logits = parent(test_data[0], test_data[2])
        for rank in ranks:
            changed = compress(parent, rank)
            outside = offspace(source_logits, test_data[1], parent.head.weight, rank)
            loss = read_loss(changed, test_data)
            readout_results.append((rank, head_macs(changed.head), loss, outside))
            print(f"Rank {rank}: head MACs {head_macs(changed.head)}, NLL {loss:.4f}, outside {outside:.3f}")
    print(f"Dense head: head MACs {head_macs(parent.head)}, NLL {read_loss(parent, test_data):.4f}")

    rank_values, cost, losses, outside = zip(*readout_results, strict=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.3), layout="constrained")
    axes[0].plot(cost, losses, "o-", color="#0072B2", label="Factorized head")
    axes[0].scatter(head_macs(parent.head), read_loss(parent, test_data),
                    color="#C64740", marker="D", label="Original head")
    for rank, x, y in zip(rank_values, cost, losses, strict=True):
        axes[0].annotate(f"r={rank}", (x, y), xytext=(4, 5), textcoords="offset points")
    axes[0].margins(x=0.16, y=0.14)
    axes[0].set(xlabel="Head work (MACs per prefix)", ylabel="Test loss (nats)")
    axes[0].legend(fontsize=8)
    axes[1].plot(rank_values, outside, "o-", label="Trained head subspace", color="#00866A")
    axes[1].plot(rank_values, 1 - np.array(rank_values) / VOCAB, "s--",
                 label="Isotropic random-space expectation", color="#475569")
    axes[1].set(xlabel="Retained rank", ylabel="Fraction of gradient energy outside")
    axes[1].legend(fontsize=8)
    fig.suptitle("Compressing the trained vocabulary head")
    plt.show()
    """)
    md("""
    Can you buy back more gradient directions while spending fewer head MACs than the dense readout?

    <details><summary>Answer</summary>

    | Readout on the seed-7 checkpoint | Head MACs / prefix | Test NLL | Gradient energy outside |
    |---|---:|---:|---:|
    | Rank 2 | 40 | 1.4960 | 84.3% |
    | Rank 4 | 80 | 1.4914 | 51.6% |
    | Rank 8 | 160 | 1.4807 | 0.0% |
    | Original dense | 96 | 1.4807 | 0.0% |

    Rank four saves 16 head MACs and costs about 0.011 nats on this
    96-prefix test set before any further training. Rank eight recovers
    the original logits to numerical precision and spends more work.
    More than half the gradient energy lies outside the rank-four span,
    even though the immediate loss changes little.

    The random-space line shows the expectation for an independently
    oriented rank-r subspace in the eight-output space. The gradients
    come from the original frozen checkpoint in every row of the chart.
    This diagnostic says which logit changes the retained basis can express
    from the hidden state. It does not measure learned recovery after
    fine-tuning.

    </details>

    **Summary.** Storing fewer parameters in the readout can constrain
    logit changes even when you keep the trunk wide. Immediate compression
    damage, gradient geometry and loss after training are different tests.
    """)

    md(r"""
    ### Exercise · Is the arbitrary route perfectly matched? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    The mode route sends each expert one member of every training pair.
    The arbitrary route assigns both members of half the pairs to each expert.
    Count the distinct lexical pairs and available prefixes per expert for
    each route. Design a control that matches pair coverage while mixing
    the two modes.

    <details><summary>Hint</summary>

    Try giving each expert exactly one mode of every pair. Does it have to be the same mode for every pair?

    </details>

    <details><summary>Solution</summary>

    There are 144 training pairs. The mode route gives each expert 144 pairs
    and 144 prefixes. The arbitrary route gives each expert 72 pairs and 144
    prefixes. Split each pair between experts but flip their assignment using
    a fixed, balanced random bit per pair. Fix the routing rule on new pairs
    before testing. This separates consistent mode assignment from the number
    of distinct lexical pairs an expert can see.

    </details>
    """)
    md("""
    Let's run an exploratory check on the development set (DEV). We'll
    swap the experts wherever the arbitrary route's bit is 1. For each
    seed we'll reuse the parent and replay the same 150 batches of 48
    prefixes. Each loss averages all 80 DEV prefixes (40 pairs × 2 modes).

    **Make a prediction first:** Once each expert gets one prefix from
    every pair, will routing by mode still beat the mixed route on both seeds?
    """)
    code("""
    def mixed_route(data):
        return data[2] ^ data[3]  # mode XOR the fixed bit for this pair

    for split in ("train", "dev"):
        data = datasets[split]
        assigned = mixed_route(data)
        assert (assigned[::2] != assigned[1::2]).all()  # adjacent rows form a pair
        for expert in (0, 1):
            modes = data[2][assigned == expert]
            counts = torch.bincount(modes, minlength=2)
            assert counts[0] == counts[1]
            print(f"{split} expert {expert}: {len(modes)} pairs, prefixes by mode {counts.tolist()}")

    print(f"DEV loss (nats per token) after {POST_STEPS} updates")
    print("seed    mode   arbitrary   mixed   mixed - mode")
    for seed, result in zip(SEEDS, growth, strict=True):
        branch = routed_copy(parents_by_seed[seed])
        batches = training_batches(seed + 600, POST_STEPS)
        curve, _ = train_path(branch, batches, route=mixed_route, dev_steps=(POST_STEPS,))
        by_mode = result["Mode experts"]["curve"][POST_STEPS]
        arbitrary = result["Arbitrary experts"]["curve"][POST_STEPS]
        mixed = curve[POST_STEPS]
        print(f"{seed:4d}  {by_mode:.4f}      {arbitrary:.4f}  {mixed:.4f}        {mixed - by_mode:+.4f}")
    """)
    md("""
    <details><summary>Expected output</summary>

    <pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">train expert 0: 144 pairs, prefixes by mode [72, 72]
    train expert 1: 144 pairs, prefixes by mode [72, 72]
    dev expert 0: 40 pairs, prefixes by mode [20, 20]
    dev expert 1: 40 pairs, prefixes by mode [20, 20]
    DEV loss (nats per token) after 150 updates
    seed    mode   arbitrary   mixed   mixed - mode
       7  0.9465      1.4386  1.4734        +0.5269
      19  1.1728      1.7549  1.6852        +0.5124</pre>

    </details>

    <details><summary>Help - how should I interpret this?</summary>

    Yes. Mixing the rules costs 0.5269 nats per token at seed 7 and
    0.5124 at seed 19. Each expert still has 144 training pairs available,
    so pair coverage alone can't explain the mode advantage here. The
    mixed and arbitrary routes even swap places between seeds.

    The counts describe available prefixes. Sampling with replacement
    gives the experts different loads in individual batches. Both seeds
    share one data split and one set of random swaps.

    </details>

    **What did we establish?** Logit drift tests the initial transplant.
    Fixed-work loss tests the training budget. Matching pair coverage lets
    us compare which rules each expert learns from. The head projection
    describes one frozen checkpoint.
    """)
    md("## 🎯 Held-out Quiz")
    md("""
    Allow 25 minutes. For each question choose one interval and write one
    sentence connecting your prediction to a result from the lesson. The quiz
    uses seed 47 and 24 lexical pairs that neither trained nor evaluated the
    earlier branches. Analytic comparisons here also run on that checkpoint.

    **Q1 · Easy. Uneven widening.**

    **From the lesson.** In `wide_copy`, each hidden unit gets two copies
    with a 75/25 split of its outgoing weight.

    **This question changes.** Make three copies of each of the first
    three units and two of each remaining unit. Split each unit's
    outgoing weight equally among its own copies.

    ```diff
    - parents = torch.arange(model.blocks[0].inner).repeat_interleave(2)
    - shares = torch.tensor([split, 1 - split]).repeat(model.blocks[0].inner)
    - expanded.blocks[0] = widen(model.blocks[0], parents, shares)
    + counts = torch.tensor([3, 3, 3, 2, 2, 2])
    + source_units = torch.arange(INNER).repeat_interleave(counts)
    + shares = (1.0 / counts).repeat_interleave(counts)
    + uneven.blocks[0] = widen(quiz_model.blocks[0], source_units, shares)
    ```

    What is the maximum absolute change in any logit just after widening?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 1e-10 | 1e-10 to 1e-5 | 1e-5 to 0.01 | 0.01 to 1 | 1 or more |

    **Q2 · Medium. Four shared passes.**

    **From the lesson.** A second pass through the same block costs
    fewer stored parameters than a second independent block.

    **This question changes.** Run the same block four times in total.

    ```diff
    - budget(shared_copy(parent, extra=1))
    + budget(shared_copy(quiz_model, extra=3))
    ```

    What is the ratio of forward MACs to those of the original narrow model?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below 1.1 | 1.1 to 1.4 | 1.4 to 1.8 | 1.8 to 2.7 | 2.7 or more |

    **Q3 · Medium. Rank three.**

    **From the lesson.** You tried ranks 2, 4 and 8. The first two
    reduced the matrix cost of the vocabulary head.

    **This question changes.** Try the rank between 2 and 4 on the quiz
    checkpoint. Leave the new factors exactly as the SVD gives them.

    ```diff
    - changed = compress(parent, rank)
    + quiz_compact = compress(quiz_model, 3)
    ```

    What is the compressed head loss minus the dense head loss, in nats?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below −0.07 | −0.07 to −0.01 | −0.01 to 0.01 | 0.01 to 0.07 | 0.07 or more |

    **Q4 · Hard. One expert gets everything.**

    **From the lesson.** You compared routing by mode with a mixed route
    after 150 updates. Each branch started with two copies of the same block.

    **This question changes.** Give both branches the same 60 batches.
    Keep the mode route in one and send every prefix to the first expert
    in the other. Keep each branch's route when you score it.

    ```diff
    - batches = training_batches(seed + 600, POST_STEPS)
    - curve, _ = train_path(branch, batches, route=mixed_route, dev_steps=(POST_STEPS,))
    + batch_stream = training_batches(quiz_seed + 600, 60)
    + train_path(mode_experts, batch_stream, route="mode")
    + train_path(one_expert, batch_stream, route="single")
    ```

    What is single-route loss minus mode-route loss on the quiz prefixes, in nats?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below −0.20 | −0.20 to −0.08 | −0.08 to 0.00 | 0.00 to 0.07 | 0.07 or more |

    **Q5 · Hard. Charge for the parent too.**

    **From the lesson.** In `run_growth` the wider branch inherited 180
    narrow updates. You compared branches at the cost of 150 more narrow steps.

    **This question changes.** Allow the widened model the cost of just
    57 more narrow steps. Give a fresh wide model the total work actually
    spent on the parent and its widened copy. Count only complete updates.
    Both paths start with the same ordered stream of minibatches.

    ```diff
    - run_growth(parents_by_seed[seed], seed)
    + short_narrow_steps = 57
    + warm_steps = short_narrow_steps * narrow_work // wide_work
    + total_work = PARENT_STEPS * narrow_work + warm_steps * wide_work
    + fresh_steps = total_work // wide_work
    + train_path(warm, training_batches(quiz_seed + 600, warm_steps))
    + train_path(fresh, common_prefix[:fresh_steps])
    ```

    What is fresh wide loss minus warmed wide loss, in nats?

    | a | b | c | d | e |
    |---|---|---|---|---|
    | below −0.15 | −0.15 to 0.02 | 0.02 to 0.25 | 0.25 to 0.50 | 0.50 or more |

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    """)
    code("""
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    """)
    md("The answer key is in the next cell. Finish your predictions before opening it.")
    code("""
    quiz = Quiz({
        "Q1": Interval("a", points=1),
        "Q2": Interval("d", points=1),
        "Q3": Interval("b", points=1),
        "Q4": Interval("e", points=1),
        "Q5": Interval("c", points=1),
    })
    quiz.score(my_answers)
    """)
    md(r"""
    <details><summary>Reveal Q1</summary>

    **a ·** The largest change is `8.9e-16` logits. Like the equal-width
    split, each group's outgoing shares still sum to one. If you chose a
    positive drift interval, check the sum separately for every source
    unit rather than counting all of the new units together.

    </details>

    <details><summary>Reveal Q2</summary>

    **d ·** The ratio is 2.2. The new forward count is
    $120 + 4 \times 144 + 96 = 792$ MACs, against the original 360.
    Shared parameters in the lesson did not make their repeated
    evaluations free. If you chose 4 or larger, the stem and vocabulary
    head are still computed only once.

    </details>

    <details><summary>Reveal Q3</summary>

    **b ·** Rank three changes loss by −0.0286 nats on these prefixes.
    The main readout result showed that compression can move the loss
    only a little even when geometry changes substantially. A truncated
    SVD minimizes a matrix error, not cross-entropy, so losses do not
    have to increase on a finite sample. If you chose a positive
    interval, consider how removing poorly calibrated logits can help
    some targets.

    </details>

    <details><summary>Reveal Q4</summary>

    **e ·** The one-expert route has 0.1076 higher loss. The lesson's
    arbitrary route already showed that two stored experts fail to
    guarantee a useful specialization. Here the second expert has
    no active rows at all. If you expected the same performance
    because the parameter count is constant, compare the data each
    expert can learn from.

    </details>

    <details><summary>Reveal Q5</summary>

    **c ·** Fresh wide loses by 0.1351 nats at this short budget.
    Widening gets 39 further updates after its 180 narrow updates.
    The fresh wide model gets 163 updates at approximately the
    same summed matrix work. The transplanted function in the lesson
    starts closer to a trained predictor, and each narrow training
    target was cheaper. If you expected the fresh model to win
    automatically, equal total work still permits different numbers
    of training targets and different learning trajectories.

    </details>

    <details><summary>Help - how should I read this figure?</summary>

    Each panel has its own units. Q1–Q2 measure the transplant and
    the work of reusing a block. Q3–Q5 measure signed paired loss
    differences, so a bar below zero favors the first named condition.
    Compare signs or intervals within a panel. Bar heights across
    panels do not share a scale.

    </details>

    **What this quiz tested**

    - Separating parameter reuse from repeated arithmetic.
    - Identifying when additional stored weights remain idle.
    - Comparing warm expansion and a fresh model after charging for pretraining.

    **Try it yourself.** Change the narrow-equivalent endpoint in Q5 on
    development pairs and plot the fresh-minus-warmed gap at three budgets.

    """)
    code("""
    quiz_seed = 47
    quiz_model = train_parent(quiz_seed)
    held = datasets["quiz"]

    uneven = copy.deepcopy(quiz_model)
    counts = torch.tensor([3, 3, 3, 2, 2, 2])
    source_units = torch.arange(INNER).repeat_interleave(counts)
    shares = (1.0 / counts).repeat_interleave(counts)
    uneven.blocks[0] = widen(quiz_model.blocks[0], source_units, shares)
    with torch.no_grad():
        q1 = (uneven(held[0], held[2]) - quiz_model(held[0], held[2])).abs().max().item()
    q2 = budget(shared_copy(quiz_model, extra=3))[1] / budget(quiz_model)[1]

    quiz_compact = compress(quiz_model, 3)
    q3 = read_loss(quiz_compact, held) - read_loss(quiz_model, held)

    mode_experts = routed_copy(quiz_model)
    one_expert = routed_copy(quiz_model)
    batch_stream = training_batches(quiz_seed + 600, 60)
    train_path(mode_experts, batch_stream, route="mode")
    train_path(one_expert, batch_stream, route="single")
    q4 = read_loss(one_expert, held, "single") - read_loss(mode_experts, held, "mode")

    # The unexpanded checkpoint also consumed training work.
    narrow_work = budget(quiz_model)[2]
    warm = wide_copy(quiz_model)
    wide_work = budget(warm)[2]
    short_narrow_steps = 57
    warm_steps = short_narrow_steps * narrow_work // wide_work
    total_work = PARENT_STEPS * narrow_work + warm_steps * wide_work
    fresh_steps = total_work // wide_work
    train_path(warm, training_batches(quiz_seed + 600, warm_steps))
    torch.manual_seed(quiz_seed)
    fresh = Model(inner=2 * INNER)
    common_prefix = torch.cat((
        training_batches(quiz_seed + 500, PARENT_STEPS),
        training_batches(quiz_seed + 600, warm_steps),
    ))
    train_path(fresh, common_prefix[:fresh_steps])
    q5 = read_loss(fresh, held) - read_loss(warm, held)

    values = (q1, q2, q3, q4, q5)
    print("Quiz measurements:", [f"{value:.5g}" for value in values])
    print("Quiz fresh/warm steps:", fresh_steps, warm_steps)

    fig, axes = plt.subplots(1, 5, figsize=(11, 2.4), layout="constrained")
    labels = ("Logit drift", "Forward cost ratio", "Rank-3 minus dense",
              "Single minus routed", "Fresh minus widened")
    units = ("logits", "× original", "nats", "nats", "nats")
    for number, (ax, value, label, unit) in enumerate(zip(axes, values, labels, units, strict=True), 1):
        ax.bar([f"Q{number}"], [value], color="#0072B2", width=0.45)
        ax.axhline(0, color="#475569", linewidth=0.8)
        ax.set(title=label, ylabel=unit)
    fig.suptitle("Five held-out capacity comparisons")
    plt.show()

    edges = (
        (1e-10, 1e-5, 0.01, 1.0),
        (1.1, 1.4, 1.8, 2.7),
        (-0.07, -0.01, 0.01, 0.07),
        (-0.20, -0.08, 0.0, 0.07),
        (-0.15, 0.02, 0.25, 0.50),
    )
    assert np.isfinite(values).all(), values
    computed = {
        f"Q{i}": "abcde"[sum(value >= edge for edge in boundaries)]
        for i, (value, boundaries) in enumerate(zip(values, edges, strict=True), 1)
    }
    assert computed == {name: answer.key for name, answer in quiz.questions.items()}, computed
    """)
    md("""
    ## ☆ Bonus

    A frozen mode token makes routing easy here. For a stronger test, replace
    the route with a learned gate and measure expert load, dropped examples
    and total work together. Keep an arbitrary-route control with the same
    active budget. Before crediting extra expert weights, compare with a
    wider dense model at the same measured deployment latency.

    A transformer also changes attention cost, embeddings and activation
    memory when you change its dimensions. The small residual model only
    supports the fixed-feature matrix-work accounting used here. If you
    extend this comparison, report training, inference and storage budgets
    separately and repeat the central comparison across data splits and
    learning rates.

    Read the [CS 312 Capacity handout](https://deep-learning-alchemy.github.io/assets/assignments/a5_capacity.pdf)
    for richer controls on depth and width, output bottlenecks, expert
    routing and shared depth. The course's [pinned code](https://github.com/deep-learning-alchemy/assignments/tree/d2407116240a41790fa0ff860b96dae3b08b72ec)
    has experiments on a full transformer and text corpus.
    """)
    return cells
