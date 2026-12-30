"""Build the marked-bit recall companion for Alchemy's Architecture unit."""

from textwrap import dedent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Return deterministic, self-contained exercises or solutions cells."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError(f"Unknown notebook kind {kind!r}")
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata))

    def exercise(title, instructions, stub, answer, test, hint, *, time, difficulty):
        hard_break = "  "
        md(f"### Exercise — {title}")
        md(f"""
        > Difficulty {difficulty}{hard_break}
        > Importance 🔵🔵🔵⚪⚪{hard_break}
        > You should spend up to {time} minutes on this exercise.
        """)
        md(instructions)
        md(f"<details>\n<summary>Hint</summary>\n\n{hint}\n\n</details>")
        code(answer if kind == "solutions" else stub, "exercise-definition")
        code(test, "exercise-test")
        if kind == "exercises":
            md(
                f"<details>\n<summary>Solution</summary>\n\n```python\n{dedent(answer).strip()}\n```\n\n</details>"
            )

    md(r"""
    # Architecture 1 · Gradient transport and marked-bit recall

    A stream carries the bits `− + − − +`. Put a box around the first `−`, then ask the
    model to say **minus** at the end. Now add six more unmarked bits. Did you make the
    task harder, or give the model a different amount of time to do its computation?

    We'll train a small recurrent network on synthetic marked-bit streams. At initialization
    we'll compare the first and last states' gradient norms. Will the route with the best
    initial gradient also be the one that remembers the bit after a longer delay?

    In this section you will:

    - construct paired streams whose only label-changing token is the marked bit;
    - build separate identity routes along a recurrent timeline and a deep readout;
    - measure downstream logit derivatives at every state on both routes;
    - train a crossed four-model experiment and use cue erasure to check what the scores mean.

    **Prerequisites** Basic PyTorch modules, cross-entropy, and the chain rule. Review
    [ARENA's optimization chapter](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter0_fundamentals/instructions/pages/03_%5B0.3%5D_Optimization.md)
    and [PyTorch autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
    as needed. Allow about an hour plus the last prediction quiz. The code uses CPU PyTorch,
    NumPy and Matplotlib and trains eight small networks in seconds on one thread.
    """)
    md(r"""
    ## 1 · Make a sequence where a single token answers

    Every token has three numbers, its signed bit, a marker flag, and a noise coordinate.
    Each world contributes two rows with identical distractors and noise. At the same marked
    position one row has `−1` and label `0`, and its twin has `+1` and label `1`. For the example
    above the twin begins with a boxed `+` and leaves all four following bits untouched.

    Treat a noise world as the independent unit. If you erase the marked bit in both rows and
    leave the marker flag on, the rows become identical. A deterministic classifier can then
    get exactly one out of the two answers right. This gives us a control with precisely 50%
    row accuracy and zero worlds in which it gets both twins right.
    """)
    code(r"""
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import nn

    torch.set_num_threads(1)
    ROOT = next(
        (p for p in (Path.cwd(), *Path.cwd().parents)
         if (p / 'infrastructure/extension/learner/quiz.py').is_file()),
        None,
    )
    if ROOT is None:
        raise RuntimeError('Start this notebook inside the ARENA checkout.')
    sys.path.insert(0, str(ROOT / 'infrastructure/extension/learner'))
    from quiz import Interval, Quiz

    WIDTH, DEPTH, STEPS, TRAIN_LENGTH = 20, 6, 120, 14
    SEEDS = (31, 59)
    ARMS = {'Plain': (1.0, 0.0), 'Carry only': (0.25, 0.0),
            'Depth skip only': (1.0, 0.25), 'Carry and skip': (0.25, 0.25)}
    COLORS = dict(zip(ARMS, ('#8C472D', '#1B796D', '#7165A0', '#2865A3'), strict=True))
    """)
    exercise(
        "generate matched worlds",
        r"""
        Return `tokens` of shape `(2 * worlds, length, 3)` and alternating integer labels.
        Draw the unmarked bits uniformly from `−1` and `+1` and the noise from a Normal
        distribution with standard deviation 0.35. To reproduce the seeded panels, draw
        `torch.randint(0, 2, (worlds, length), generator=rng)` first, including the cue slot,
        then `torch.randn(worlds, length, generator=rng)`. Rescale both draws as above.
        Set the middle column to one only at `cue`. Pair adjacent rows so the marked bit is
        the only feature whose value changes within a pair.
        """,
        """
        def make_batch(worlds, length, cue, rng):
            raise NotImplementedError('Draw one context and make two matched twins for it.')
        """,
        """
        def make_batch(worlds, length, cue, rng):
            bits = 2 * torch.randint(0, 2, (worlds, length), generator=rng) - 1
            noise = 0.35 * torch.randn(worlds, length, generator=rng)
            tokens = torch.stack((bits.float(), torch.zeros_like(noise), noise), dim=-1)
            tokens[:, cue, 1] = 1
            tokens = tokens.repeat_interleave(2, dim=0)
            labels = torch.arange(2).repeat(worlds)
            tokens[:, cue, 0] = 2 * labels - 1
            return tokens, labels
        """,
        """
        a, y = make_batch(8, 5, 2, torch.Generator().manual_seed(7))
        b, y_b = make_batch(8, 5, 2, torch.Generator().manual_seed(7))
        assert a.shape == (16, 5, 3)
        torch.testing.assert_close(y, torch.arange(2).repeat(8))
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(y, y_b)
        # Reversing the draws is reproducible too, but gives a different quiz panel.
        replay = torch.Generator().manual_seed(7)
        bits = 2 * torch.randint(0, 2, (8, 5), generator=replay) - 1
        keep = [0, 1, 3, 4]
        torch.testing.assert_close(a[::2, keep, 0], bits[:, keep].float())
        torch.testing.assert_close(a[::2, :, 2], 0.35 * torch.randn(8, 5, generator=replay))
        torch.testing.assert_close(a[:, 2, 0], (2 * y - 1).float())
        torch.testing.assert_close(a[0, :, 1], torch.tensor([0., 0., 1., 0., 0.]))
        assert torch.all(a[:, :, 1] == a[:1, :, 1])
        difference = a[1::2] - a[::2]
        expected = torch.zeros_like(difference)
        expected[:, 2, 0] = 2
        torch.testing.assert_close(difference, expected)
        assert (a[:, :, 0].abs() == 1).all() and a[::2, :, 2].std() > 0.15
        assert not torch.equal(a[0, :, 2], a[2, :, 2])
        print('Each matched pair differs at one scalar.')
        """,
        "Draw the worlds first, then use `repeat_interleave(2, dim=0)` to place twins next to each other.",
        time=8,
        difficulty="🔴🔴⚪⚪⚪",
    )
    md("""
    ### Summary

    A matched cue swap changes the target while leaving the context fixed. Erasure gives an
    exact chance control even when predictions vary with distractors.
    """)
    md(r"""
    ## 2 · Build one shortcut through time and one through depth

    The recurrent cell proposes a new state at each token. With full replacement it has to
    recode yesterday's state along with today's input. With carry it keeps three quarters
    of the old state and puts a quarter of the proposal on top. The final state then crosses
    six separate readout layers. Each depth skip adds a small nonlinear update to its input.
    We can turn either path on while keeping the other fixed.

    With token drive $d_t$, recurrence matrix $R$, and write fraction $\alpha$,
    $h_t = (1-\alpha)h_{t-1} + \alpha \tanh(Rh_{t-1}+d_t)$.
    We apply either $z_{j+1} = \tanh(W_jz_j+b_j)$ or
    $z_{j+1} = z_j + \gamma\tanh(W_jz_j+b_j)$ at every readout layer. The temporal update
    is a blend. The depth update with a skip is additive. In each case the identity path is
    only one term in the derivative. The learned nonlinear branch can reinforce or oppose it.
    """)
    exercise(
        "implement both state updates",
        r"""
        Implement the two equations with batched row vectors. `carry_step` sees an already
        projected `drive`, the recurrent weight matrix and the write fraction `alpha`.
        `depth_step` calls a supplied affine `layer` and uses its tanh output. For `gamma=0`,
        use the plain replacement update. For positive `gamma`, keep the full identity path.
        """,
        """
        def carry_step(state, drive, recurrent, alpha):
            raise NotImplementedError('Blend the recurrence proposal into the old state.')

        def depth_step(state, layer, gamma):
            raise NotImplementedError('Replace the state or add a scaled proposal.')
        """,
        """
        def carry_step(state, drive, recurrent, alpha):
            proposal = torch.tanh(drive + torch.nn.functional.linear(state, recurrent))
            return torch.lerp(state, proposal, alpha)

        def depth_step(state, layer, gamma):
            proposal = torch.tanh(layer(state))
            return state + gamma * proposal if gamma else proposal
        """,
        """
        state = torch.tensor([[2., -1.], [0.5, 1.]])
        drive = torch.tensor([[0.75, -1.], [-0.75, 0.]])
        recurrent = torch.tensor([[0., 0.5], [1., 0.]])
        proposal = torch.tanh(torch.tensor([[0.25, 1.], [-0.25, 0.5]]))
        torch.testing.assert_close(carry_step(state, drive, recurrent, 1.0), proposal)
        torch.testing.assert_close(carry_step(state, drive, recurrent, 0.25), 0.75 * state + 0.25 * proposal)
        torch.testing.assert_close(carry_step(state, drive, recurrent, 0.0), state)
        layer = lambda z: z + 0.5
        torch.testing.assert_close(depth_step(state, layer, 0.0), torch.tanh(state + 0.5))
        torch.testing.assert_close(depth_step(state, layer, 0.25), state + 0.25 * torch.tanh(state + 0.5))
        print('Replacement, carry and depth addition agree with the hand calculation.')
        """,
        "`torch.nn.functional.linear(state, recurrent)` computes `state @ recurrent.T` for row inputs.",
        time=8,
        difficulty="🔴🔴⚪⚪⚪",
    )
    code("""
    class Relay(nn.Module):
        def __init__(self, alpha, gamma, seed, depth=DEPTH):
            super().__init__()
            self.alpha, self.gamma = alpha, gamma
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.input = nn.Linear(3, WIDTH)
                self.recurrent = nn.Parameter(torch.empty(WIDTH, WIDTH))
                self.blocks = nn.ModuleList(nn.Linear(WIDTH, WIDTH) for _ in range(depth))
                self.read = nn.Linear(WIDTH, 2)
                nn.init.orthogonal_(self.recurrent, gain=0.7)
                for block in self.blocks:
                    nn.init.orthogonal_(block.weight, gain=0.7)
                    nn.init.zeros_(block.bias)

        def forward(self, tokens):
            h = tokens.new_zeros(tokens.shape[0], WIDTH)
            time_states = []
            for drive in self.input(tokens).unbind(dim=1):
                h = carry_step(h, drive, self.recurrent, self.alpha)
                time_states.append(h)
            depth_states = [h]
            for block in self.blocks:
                h = depth_step(h, block, self.gamma)
                depth_states.append(h)
            return self.read(h), time_states, depth_states

    models = {seed: {name: Relay(*params, seed) for name, params in ARMS.items()} for seed in SEEDS}
    for arms in models.values():
        reference = arms['Plain'].state_dict()
        for model in arms.values():
            assert all(torch.equal(value, reference[name]) for name, value in model.state_dict().items())
    print(f'{sum(p.numel() for p in models[SEEDS[0]]["Plain"].parameters()):,} trainable parameters in each arm.')
    """)
    md("""
    ### Summary

    Time steps reuse a weight matrix. Depth layers each have their own. Within each seed,
    all four models start with equal parameter tensors, so we can compare the identity routes
    without changing the model width or parameter count.
    """)
    md(r"""
    ## 3 · Watch a gradient cross each route

    Think of tugging on the two output logits in opposite directions and asking which
    earlier states feel the tug. Use the raw plus-minus logit margin (logit 1 minus logit 0),
    without multiplying by whether the answer is right. Cross-entropy gradients also
    depend on how confidently the model already predicts the label. The margin gradient
    keeps that loss-dependent factor out of the comparison.

    For each state, sum squared gradient coordinates within a row, average across rows,
    and take the square root. Divide the time profile by its last state's RMS norm.
    Divide the depth profile by the RMS norm after the last block. Each curve ends at 1.
    Compare early positions within a curve. This is a relative local sensitivity measure.
    A model can have a large ratio even when very little useful input gets written into
    that early state.

    At initialization the recurrent weight has operator norm 0.7 and the derivative of
    `tanh` has norm at most one. A plain 13-step path can transmit at most $0.7^{13}$ of
    the final-state gradient. The carry route loosens the local bound to
    $(1-\alpha)+0.7\alpha$ per step. The actual derivative can be much smaller, depending
    on the directions and activations in the chain.
    """)
    exercise(
        "measure per-state gradient transport",
        r"""
        Implement `state_gradients(margins, states)`, returning one scalar RMS Euclidean
        norm per state, in input order. Each state has shape `(batch, width)` and margins
        has shape `(batch,)`. Use `torch.autograd.grad` on the sum of margins. The model
        processes examples independently, so each row receives its own margin gradient.
        """,
        """
        def state_gradients(margins, states):
            raise NotImplementedError('Differentiate the summed signed margin.')
        """,
        """
        def state_gradients(margins, states):
            gradients = torch.autograd.grad(margins.sum(), states)
            return torch.stack([g.square().sum(dim=-1).mean().sqrt() for g in gradients])
        """,
        """
        first = torch.ones(2, 2, requires_grad=True)
        middle = first * 2
        final = middle * torch.tensor([[1.0], [3.0]])
        margins = final[:, 0] - 2 * final[:, 1]
        # Per-row final norm sqrt(1 + 4), middle norms sqrt(5) and 3*sqrt(5).
        expected = torch.tensor([10.0, 5.0, 5.0**0.5])
        torch.testing.assert_close(state_gradients(margins, [first, middle, final]), expected)
        assert first.grad is None
        print('Gradient transport agrees with the analytical two-row example.')
        """,
        "Sum margins before differentiating and mean over rows only after computing the squared Euclidean norm per row.",
        time=10,
        difficulty="🔴🔴🔴⚪⚪",
    )
    code("""
    def gradient_paths(model, x):
        logits, states, depth = model(x)
        # The last time state is also the first depth state. Differentiate it once.
        norms = state_gradients(logits[:, 1] - logits[:, 0], states + depth[1:])
        time = norms[:len(states)]
        readout = norms[len(states) - 1:]
        return (time / time[-1]).numpy(), (readout / readout[-1]).numpy()

    def panel(length, cue=0, seed=None):
        # Different from every training stream. All arms at a given length share this panel.
        rng = torch.Generator().manual_seed(2501 + length if seed is None else seed)
        return make_batch(128, length, cue, rng)

    diagnostic_x, _ = panel(TRAIN_LENGTH)
    """)
    md("""
    **Make a prediction first:** With the depth architecture fixed, which time update will
    send a larger gradient to the first token's state at initialization? With the time
    update fixed, which depth architecture will send a larger gradient back to the RNN?
    """)
    code("""
    def collect_paths(models, x):
        return {name: [gradient_paths(models[seed][name], x) for seed in SEEDS] for name in ARMS}

    def plot_paths(paths, title):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout='constrained')
        for axis, coordinate in enumerate(('Time state after token', 'Depth blocks applied')):
            ax = axes[axis]
            for name, runs in paths.items():
                values = np.stack([run[axis] for run in runs])
                position = np.arange(values.shape[1]) + (1 if axis == 0 else 0)
                ax.plot(position, values.mean(axis=0), color=COLORS[name], label=name)
                ax.fill_between(position, values.min(axis=0), values.max(axis=0), color=COLORS[name], alpha=0.15)
            ax.axhline(1.0, color='#606060', linestyle=':', linewidth=1)
            ax.set(xlabel=coordinate, ylabel='RMS gradient / last state', yscale='log')
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle(title)
        plt.show()

    initial_paths = collect_paths(models, diagnostic_x)
    plot_paths(initial_paths, 'A separate identity path changes each gradient profile at initialization')
    """)
    md("""
    Which denominator is different between the two panels?

    <details><summary>Answer</summary>

    Each line is a two-seed mean and the shading spans the two runs. For seed 31, the first
    temporal state's ratio is 0.0012 when both axes are plain and 0.094 with carry alone.
    With a plain time update, adding depth skips raises the first depth state's ratio from
    0.106 to 1.046. The separate denominators explain why changing one axis can leave the
    other curve roughly similar. Changing the depth map can still change which directions
    in the time state get differentiated through. These are finite input-conditioned
    gradients, so an identity addition gives no general guarantee of a ratio of one.

    </details>

    ### Summary

    With a fixed signed readout, you can measure gradients along the two paths separately.
    The separately normalized curves compare how much each path preserves from its own end.
    """)
    md(r"""
    ## 4 · Train the crossed models on the same stream

    Here are the four comparisons. Within a seed, each arm sees the same sequence of
    120 minibatches of 32 worlds, two rows per world. Every training sequence has 14 tokens
    and the marker comes first. The objective is the final two-class cross-entropy, using
    Adam at learning rate 0.004. Every arm makes the same number of updates to the same
    number of parameters. The carry and additive skip change the update equations and add
    a few operations. This is a fixed-recipe comparison.

    We use initialization seeds 31 and 59 with stream seeds 1031 and 1059. Diagnostic
    streams use 2501 plus sequence length with 128 worlds per length. Each diagnostic
    length has a fresh panel. We compare arms on matched worlds within a length. These
    choices set the data and training budget before evaluating the variants.
    """)
    exercise(
        "train one minibatch without mixing steps",
        r"""
        Write `take_step`. Clear the gradients, compute the mean final-token
        cross-entropy from the raw two-class logits, backpropagate, and make one optimizer
        update. Return a Python float for the training trace. The optimizer already owns the
        model parameters and states. Use the same `take_step` in every arm.
        """,
        """
        def take_step(model, tokens, labels, optimizer):
            raise NotImplementedError('Take one step on the final answer loss.')
        """,
        """
        def take_step(model, tokens, labels, optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(tokens)[0], labels)
            loss.backward()
            optimizer.step()
            return loss.detach().item()
        """,
        """
        class TinyReadout(nn.Module):
            def __init__(self):
                super().__init__()
                self.read = nn.Linear(1, 2, bias=False)
                nn.init.zeros_(self.read.weight)

            def forward(self, tokens):
                return self.read(tokens), [], []

        fixture = TinyReadout()
        opt = torch.optim.SGD(fixture.parameters(), lr=1.0)
        fixture.read.weight.grad = torch.ones_like(fixture.read.weight)
        initial_loss = take_step(fixture, torch.tensor([[-2.0], [1.0]]), torch.tensor([0, 1]), opt)
        assert isinstance(initial_loss, float) and abs(initial_loss - np.log(2)) < 1e-6
        torch.testing.assert_close(fixture.read.weight, torch.tensor([[-0.75], [0.75]]))
        print('The optimizer update matches the gradient from this minibatch alone.')
        """,
        "Pass raw logits to `torch.nn.functional.cross_entropy`. Clear stale gradients before calling backward.",
        time=6,
        difficulty="🔴🔴⚪⚪⚪",
    )
    md("""
    **Make a prediction first:** The plain network's first states barely affect its logits
    at initialization. Can the plain network still learn the original 14-token task within
    this update budget? Compare the training loss and the trained gradient profiles.
    """)
    code("""
    def fit_recall(model, seed, steps=STEPS):
        rng = torch.Generator().manual_seed(seed + 1000)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
        losses = []
        for _ in range(steps):
            x, y = make_batch(32, TRAIN_LENGTH, 0, rng)
            losses.append(take_step(model, x, y, optimizer))
        return np.asarray(losses)

    # Start clean each time this cell runs, so rerunning analysis cannot silently add training.
    models = {seed: {name: Relay(*params, seed) for name, params in ARMS.items()} for seed in SEEDS}
    training_losses = {
        name: [fit_recall(models[seed][name], seed) for seed in SEEDS] for name in ARMS
    }
    trained_paths = collect_paths(models, diagnostic_x)
    plot_paths(trained_paths, 'A vanishing initial gradient can grow during training')
    for seed, loss, path in zip(SEEDS, training_losses["Plain"], trained_paths["Plain"], strict=True):
        print(f"Plain seed {seed}, last ten losses averaged {loss[-10:].mean():.4f}, "
              f"first / last time gradient {path[0][0]:.2f}")
    """)
    md("""
    Did the plain network stay insensitive to its first state after training?

    <details><summary>Answer</summary>

    The plain model learns too. Its final ten training losses average 0.0110 for seed 31
    and 0.0013 for seed 59. Each plain model starts with a first-to-last time ratio below
    0.002. After training the ratios rise to 16.46 and 4.31. That is a large local
    derivative relative to the final state's derivative, even though the loss is small.
    The training task measures one delay. We'll change that delay while holding weights
    fixed to see whether a checkpoint still uses the marked bit reliably.

    </details>

    ### Summary

    Better initial gradient transport can change how training proceeds. The original task
    can still be learned when that derivative is small. Forward accuracy and local gradients
    answer different questions about the learned computation.
    """)
    md(r"""
    ## 5 · Test the trained memory at new delays

    Keep the marker at the beginning and read the model at different times. Report row
    accuracy and the fraction of noise worlds in which the model gets **both** twins right.
    A model can earn half the rows by predicting the same label for both twins. It earns
    zero worlds on those pairs. Erase the marked payload as a separate matched control.
    """)
    exercise(
        "evaluate intact, twin, and erased accuracy",
        r"""
        Return three Python floats from `evaluate(model, x, y, cue)`.
        The first is accuracy over all intact rows. The second is accuracy over worlds,
        requiring both adjacent twin rows to be correct. The third is accuracy after
        setting channel 0 of the marked position to zero. Run the model on the edited
        rows even though you can predict the score by symmetry. Leave the marker flag,
        distractors and noise intact and preserve `x` and `y`.
        """,
        """
        @torch.no_grad()
        def evaluate(model, x, y, cue):
            raise NotImplementedError('Score intact pairs and matched cue erasure.')
        """,
        """
        @torch.no_grad()
        def evaluate(model, x, y, cue):
            right = model(x)[0].argmax(dim=-1) == y
            erased = x.clone()
            erased[:, cue, 0] = 0
            erased_right = model(erased)[0].argmax(dim=-1) == y
            return (right.float().mean().item(),
                    right.reshape(-1, 2).all(dim=1).float().mean().item(),
                    erased_right.float().mean().item())
        """,
        """
        class MixedFixture(nn.Module):
            def __init__(self):
                super().__init__()
                self.inputs = []

            def forward(self, tokens):
                self.inputs.append(tokens.detach().clone())
                cue_bit = tokens[:, 2, 0]
                signed_margin = torch.where(tokens[:, 0, 2] > 0, 1.0, cue_bit + 0.25)
                return torch.stack((-signed_margin, signed_margin), dim=-1), [], []

        fixture_x, fixture_y = make_batch(2, 5, 2, torch.Generator().manual_seed(7))
        fixture_x[:, 0, 2] = torch.tensor([-1., -1., 1., 1.])
        fixture_before = fixture_x.clone()
        labels_before = fixture_y.clone()
        fixture = MixedFixture()
        assert evaluate(fixture, fixture_x, fixture_y, 2) == (0.75, 0.5, 0.5)
        torch.testing.assert_close(fixture_x, fixture_before)
        torch.testing.assert_close(fixture_y, labels_before)
        # A constant answer or erasing the full token also gives 50% on every twin panel.
        # Check the intervention itself, allowing shared batches and duplicate removal.
        erased = fixture_before.clone()
        erased[:, 2, 0] = 0
        observed = torch.cat(fixture.inputs)
        for row in torch.cat([fixture_before, erased]):
            assert (observed == row).all(dim=(1, 2)).any(), "Run both inputs. Erase only the marked bit."
        print('Intact and erased inputs verified. One world has two correct answers.')
        """,
        "Use the same labels for the erased run. `reshape(-1, 2)` keeps the worlds separate.",
        time=9,
        difficulty="🔴🔴⚪⚪⚪",
    )
    md("""
    **Make a prediction first:** If all four architectures can recognize the original length,
    will every variant's recall decline as you add more unmarked tokens? Estimate where the
    strongest difference between the two time updates will show up.
    """)
    code("""
    def recall_curves(models, lengths, cue=0):
        comparisons = {name: [] for name in ARMS}
        for length in lengths:
            x, y = panel(length, cue)
            for name in ARMS:
                comparisons[name].append([evaluate(models[seed][name], x, y, cue) for seed in SEEDS])
        return {name: np.asarray(values) for name, values in comparisons.items()}

    lengths = [4, 8, TRAIN_LENGTH, 20, 28]
    curves = recall_curves(models, lengths)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for name in ARMS:
        loss = np.stack(training_losses[name]).reshape(len(SEEDS), -1, 10).mean(axis=-1)
        steps = np.arange(10, STEPS + 1, 10)
        axes[0].plot(steps, loss.mean(axis=0), color=COLORS[name], label=name)
        axes[0].fill_between(steps, loss.min(axis=0), loss.max(axis=0), color=COLORS[name], alpha=0.14)
        intact = curves[name][..., 0]
        axes[1].plot(lengths, intact.mean(axis=1), color=COLORS[name], marker='o', label=name)
        axes[1].fill_between(lengths, intact.min(axis=1), intact.max(axis=1), color=COLORS[name], alpha=0.14)
    axes[0].set(xlabel='Optimizer steps', ylabel='Ten-step mean train loss (nats)', yscale='log')
    erased_scores = np.stack([values[..., 2] for values in curves.values()])
    np.testing.assert_allclose(erased_scores, 0.5, err_msg="Check the pairs and the erasure.")
    axes[1].plot(lengths, erased_scores.mean(axis=(0, 2)), color='#606060', linestyle=':',
                 label='Erased cue, all arms')
    axes[1].axvline(TRAIN_LENGTH, color='#909090', linestyle='--', label='Training length')
    axes[1].set(xlabel='Length at evaluation (tokens)', ylabel='Intact row accuracy', ylim=(-0.03, 1.04))
    axes[1].set_xticks(lengths)
    axes[1].legend(frameon=False, loc='lower right', fontsize=7)
    fig.suptitle('Training success at one length can hide a timing dependence')
    plt.show()

    print('Arm                      row accuracy at 14 / 20 / 28 by seed     erased range')
    for name, values in curves.items():
        rows = [', '.join(f'{v:.1%}' for v in values[2:, i, 0]) for i in range(len(SEEDS))]
        erased = values[..., 2]
        print(f'{name:24s} {"  |  ".join(rows):45s} {erased.min():.1%}–{erased.max():.1%}')
    print('Plain at length 20, both twins correct by seed:', curves['Plain'][lengths.index(20), :, 1])
    """)
    md("""
    Which length would make a misleading stopping point for this comparison?

    <details><summary>Answer</summary>

    At the training length every arm gets 100% on its fresh panel. For seed 31 the plain
    network drops to 19.1% at length 20 and returns to 100% at length 28. At length 20 it
    gets both members right in zero of 128 worlds. Some individual worlds still yield a
    correct row. This failure is consistent with the checkpoint using elapsed time in its
    decision. The curve alone leaves open which state dynamics cause it. Carry makes both
    seeds much more reliable at the two longer delays tested here. Even those models can
    struggle with short streams. The two-seed shading describes these runs. Use more
    independent initializations and a denser schedule of delays for a population claim.

    </details>

    **Try it yourself.** Set `cue_to_try=1` and compare the two seeds for the plain arm.
    At the same length, the panel uses the same underlying random bits and noise. The
    marker flag and which position carries the target both move. Try index 2 next.
    """)
    code("""
    cue_to_try = 1
    moved = recall_curves(models, [TRAIN_LENGTH], cue=cue_to_try)
    for name, values in moved.items():
        print(f'{name:16s} both twins right at length 14, cue {cue_to_try}: '
              f'{values[0, 0, 1]:.1%} / {values[0, 1, 1]:.1%}')
    """)
    md("""
    Which models can still get both twins right after the mark moves by just one token?

    <details><summary>Answer</summary>

    At index 1 both plain runs and both depth-only runs get zero pairs right.
    The carry arms retain some successes in both seeds. The second carry-only run
    drops much further than the first. Even equivalent expressions for the carry
    update can change that percentage through rounding during training. Compare
    your two runs before drawing a conclusion about robustness.

    </details>

    ### Summary

    New delays can separate models with identical original-length scores. The erased-cue
    and paired-world checks help distinguish accuracy from consistent use of the target bit.
    """)
    md(r"""
    ### Exercise · Did the plain model ignore the mark? (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    At length 20 the plain seed-31 checkpoint got 49 of 256 rows right and
    zero complete twin pairs. Each pair can be both right, both wrong, or get
    one answer right. How many of the 128 pairs fall in each category? Could a
    classifier that completely ignores the marked bit do this?

    <details><summary>Hint</summary>

    For a binary task, what labels must the model give if it gets both twins wrong?

    </details>

    <details><summary>Solution</summary>

    There are zero successes, 49 pairs with one correct row and 79 pairs with
    both labels reversed. A classifier that ignored the mark would give both
    twins the same answer and get one right in every pair. In 79 worlds the
    model changes its answer in the wrong direction when only the bit changes.
    The aggregates constrain its behavior without identifying a mechanism.

    </details>

    **What did we establish?** The gradient plot measures local sensitivity. The length sweep measures recall. The paired inputs reveal reversals that counting correct rows alone can hide.
    """)
    md("## 🎯 Held-out Quiz")
    md(r"""
    Set aside about 25 minutes. For each unseen setting, pick one interval and write a
    sentence that names evidence from your run. Where a question uses both seeds, keep both
    until you have computed the quantity asked for.

    The `-` lines show calls from the lesson with loop variables filled in.

    **Q1 · Easy — Erasure at a new length**

    **From the lesson.** You erased the marked bit in both twins. Keep the trained
    carry-and-skip model from seed 31.

    **This question changes** the length and the panel seed.

    ```diff
    - panel(14)
    + panel(18, seed=4501)
    ```

    What percentage of rows will the model get right after erasure?

    **Q2 · Medium — An intermediate carry rate**

    **From the lesson.** You traced gradients back through time with write fractions of 0.25 and 1.

    **This question changes** the write fraction, initialization seed and test panel.
    Keep the depth skips.

    ```diff
    - Relay(0.25, 0.25, seed=31)
    - panel(14)
    + Relay(0.50, 0.25, seed=113)
    + panel(18, seed=4501)
    ```

    At initialization, what is the ratio of the first time state's gradient norm to the last one's?

    **Q3 · Hard — Agreement about a benefit**

    **From the lesson.** You compared the trained plain and carry-and-skip models at
    lengths 20 and 28, keeping the cue first.

    **This question changes** the length and draws a fresh panel.

    ```diff
    - panel(20, cue=0)
    + panel(24, cue=0, seed=4501)
    ```

    For each training seed, subtract plain row accuracy from carry-and-skip row accuracy
    on the intact twins. How many percentage points apart are those two gains?

    **Q4 · Hard — Write close to the answer**

    **From the lesson.** You moved the cue to index 1 in a 14-token stream.

    **This question changes** the length, cue position and panel seed. Only two
    distractors follow the mark.

    ```diff
    - panel(14, cue=1)
    + panel(22, cue=19, seed=4501)
    ```

    What is the mean intact row accuracy of the frozen carry-and-skip models across
    the two training seeds?

    **Q5 · Medium — More depth layers**

    **From the lesson.** You compared six readout layers with and without depth skips
    at initialization. Keep the write fraction at 0.25 in both models.

    **This question changes** the depth, initialization seed and panel seed.

    ```diff
    - Relay(0.25, 0, seed=31, depth=6)
    - Relay(0.25, 0.25, seed=31, depth=6)
    - panel(14)
    + Relay(0.25, 0, seed=113, depth=10)
    + Relay(0.25, 0.25, seed=113, depth=10)
    + panel(14, seed=4501)
    ```

    At initialization, divide the first depth state's normalized gradient with skips
    by its counterpart without skips. How large is this factor?

    | Question | a | b | c | d | e |
    | --- | --- | --- | --- | --- | --- |
    | Q1 · Accuracy (%) | < 25 | 25–35 | 35–42.5 | 42.5–57.5 | ≥ 57.5 |
    | Q2 · Time gradient ratio | < 0.015 | 0.015–0.04 | 0.04–0.08 | 0.08–0.20 | ≥ 0.20 |
    | Q3 · Gap between gains (percentage points) | < 10 | 10–25 | 25–40 | 40–60 | ≥ 60 |
    | Q4 · Accuracy (%) | < 40 | 40–60 | 60–75 | 75–90 | ≥ 90 |
    | Q5 · Depth gradient factor | < 5 | 5–20 | 20–60 | 60–150 | ≥ 150 |

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    """)
    code("""
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    """)
    md("The next code cell contains the key. Fill in your predictions before you open it.")
    code("""
    quiz = Quiz({
        "Q1": Interval("d", points=1),
        "Q2": Interval("a", points=1),
        "Q3": Interval("e", points=1),
        "Q4": Interval("b", points=1),
        "Q5": Interval("c", points=1),
    })
    quiz.score(my_answers)
    """)
    md("""
    <details>
    <summary>Reveal Q1 · Erasure</summary>

    **d.** At seed 31 the 18-token panel gives exactly 50% erased row accuracy. Erasure
    leaves two identical inputs with one label of each sign. If you guessed below chance,
    recall that the model must make the same mistake on exactly one member of each pair.

    </details>

    <details>
    <summary>Reveal Q2 · Intermediate carry</summary>

    **a.** At seed 113 the ratio is 0.00805. A write fraction of 0.50 keeps only half of
    the old state explicitly at each step. If you expected the average of the earlier
    ratios, remember that derivatives compose across steps and the sequence here is longer.

    </details>

    <details>
    <summary>Reveal Q3 · Benefit across seeds</summary>

    **e.** Seed 31 gains 8.20 points and seed 59 gains 80.08 points. Their difference
    is 71.88 points. If you expected a small gap because both plain arms solved length 14,
    compare their divergent outcomes at 20 tokens in the lesson. The matched delay change
    keeps the test cases fixed while exposing variation in learned timing.

    </details>

    <details>
    <summary>Reveal Q4 · Moving the marker</summary>

    **b.** Both seeds reach exactly 50% row accuracy on this late-marker panel. The models
    trained with the cue always first and 13 unmarked tokens afterward. If you predicted
    that a shorter retention interval would help, inspect what else changed. The new
    write happens in a state that already saw 19 distractors, and the model has only two
    further time steps to incorporate the mark. This combined change leaves open which
    of the two differences matters more.

    </details>

    <details>
    <summary>Reveal Q5 · Ten depth layers</summary>

    **c.** At seed 113 the normalized gradients are about 1.056 with skips and 0.0259 with
    plain depth, giving a factor of about 40.8. If you predicted a single-digit gain from
    the per-layer skip size, trace how a plain tanh stack multiplies its local derivatives
    ten times. The factor compares the two complete paths.

    </details>

    <details>
    <summary>Help - how should I read this figure?</summary>

    Each panel shows the measured quantities that give one answer. The difference between
    the two bars in Q3 is the quiz value. In Q5 divide the skip bar by the plain bar. The
    axes are scaled separately to make the individual effects legible.

    </details>

    ### What this quiz tested

    - A matched baseline can make a prediction exact even at a new sequence length.
    - Small per-step changes to signal transport compose across time and depth.
    - A checkpoint can fit one timing scheme and fail when the same cue appears at a new step.
    """)
    code("""
    quiz_seed = 4501
    both = 'Carry and skip'
    plain = 'Plain'
    quiz_18_x, quiz_18_y = panel(18, seed=quiz_seed)
    erased_18 = evaluate(models[31][both], quiz_18_x, quiz_18_y, 0)[2]
    intermediate = gradient_paths(Relay(0.50, 0.25, seed=113), quiz_18_x)[0][0]

    x_24, y_24 = panel(24, seed=quiz_seed)
    gains = [evaluate(models[s][both], x_24, y_24, 0)[0] - evaluate(models[s][plain], x_24, y_24, 0)[0]
             for s in SEEDS]
    x_late, y_late = panel(22, cue=19, seed=quiz_seed)
    late_accuracy = [evaluate(models[s][both], x_late, y_late, 19)[0] for s in SEEDS]
    x_depth, _ = panel(14, seed=quiz_seed)
    plain_depth = gradient_paths(Relay(0.25, 0, seed=113, depth=10), x_depth)[1][0]
    skip_depth = gradient_paths(Relay(0.25, 0.25, seed=113, depth=10), x_depth)[1][0]
    values = (100 * erased_18, intermediate, 100 * np.ptp(gains),
              100 * np.mean(late_accuracy), skip_depth / plain_depth)

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.4), layout='constrained')
    charts = [
        ('Q1 · Erased recall', ['Erased'], [100 * erased_18], 'Row accuracy (%)'),
        ('Q2 · Time transport', ['Write 0.5'], [intermediate], 'First / last gradient'),
        ('Q3 · Recall gains', ['Seed 31', 'Seed 59'], 100 * np.asarray(gains), 'Accuracy gain (points)'),
        ('Q4 · Late cue', ['Seed 31', 'Seed 59'], 100 * np.asarray(late_accuracy), 'Row accuracy (%)'),
        ('Q5 · Depth transport', ['Plain', 'Skip'], [plain_depth, skip_depth], 'First / last gradient'),
    ]
    for ax, (title, names, data, ylabel) in zip(axes, charts, strict=True):
        ax.bar(names, data, color=['#2865A3', '#1B796D'][:len(names)], width=0.55)
        ax.set(title=title, ylabel=ylabel)
    for i in (0, 3):
        axes[i].set_ylim(0, 100)
        axes[i].axhline(50, color='#606060', linestyle=':', linewidth=1)
    plt.show()

    edges = [(25, 35, 42.5, 57.5), (0.015, 0.04, 0.08, 0.20), (10, 25, 40, 60),
             (40, 60, 75, 90), (5, 20, 60, 150)]
    measured = {}
    for i, (value, cutoffs) in enumerate(zip(values, edges, strict=True), start=1):
        assert np.isfinite(value), (f"Q{i}", value)
        letter = 'abcde'[sum(value >= edge for edge in cutoffs)]
        measured[f'Q{i}'] = letter
        print(f'Q{i}   {value:.5g}   interval {letter}')
    assert measured == {name: item.key_text for name, item in quiz.questions.items()}, measured
    """)
    md("""
    ## ☆ Bonus

    The fixed time carry increases persistence and reduces the weight given to each new
    proposal. A learned gate can balance writing and retaining differently for different
    tokens. Try a scalar gate driven by the marker and compare it with a gate driven only by
    the noise coordinate. Budget the extra parameters and evaluate at more cue positions.

    The normalized margin gradient measures the response along one output direction.
    Estimating the worst-case response would require the sequence Jacobian's spectral norm.
    The two initializations show delay-sensitive failure on this task. To investigate its cause, map the
    signed cue response at every delay, then ask whether it keeps alternating under
    intervening unmarked inputs with the same noise clamped throughout.

    Explore the original [CS 312 Architecture assignment at its pinned release](https://github.com/deep-learning-alchemy/assignments/tree/4be74a55db2c9d87df59c637c9795377f3320b9b),
    [Architecture handout](https://deep-learning-alchemy.github.io/assets/assignments/a4_architecture1.pdf)
    and [stability quiz](https://deep-learning-alchemy.github.io/quiz-stability.html).
    """)
    return cells
