"""Notebook master for tuning a tiny causal language model on a synthetic language."""

from inspect import cleandoc
from textwrap import dedent

import nbformat as nbf


def build_cells(kind: str) -> list:
    """Build the exercises or solutions notebook, in execution order."""
    if kind not in {"exercises", "solutions"}:
        raise ValueError(f"Unknown notebook kind {kind!r}")
    cells = []

    def md(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source, tag=None):
        metadata = {"tags": [tag]} if tag else {}
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), metadata=metadata))

    def exercise(name, difficulty, importance, minutes, task, hint, stub, answer, test):
        answer = dedent(answer).strip()
        md(
            f"### Exercise — {name}\n\n"
            f"> ```yaml\n> Difficulty: {difficulty}\n> Importance: {importance}\n>\n"
            f"> You should spend up to {minutes} minutes on this exercise.\n> ```\n\n"
            f"{cleandoc(task)}"
        )
        code(answer if kind == "solutions" else stub, "exercise-definition")
        code(test, "exercise-test")
        md(
            f"<details><summary>Hint</summary>\n\n{cleandoc(hint)}\n\n</details>\n\n"
            f"<details><summary>Solution</summary>\n\n```python\n{answer}\n```\n\n</details>"
        )

    md('''
    # Learning-rate tuning across widths in a tiny language model

    The next token in `| oak red` is `OAK`. Replace `red` with `blue` and the answer stays
    `OAK`. You'll train a one-block causal Transformer to learn this toy language. It also has
    to predict the next random tree and color. Would you spend a fixed amount of training
    work on a wider model, more updates of a narrow model, or a fresh learning-rate sweep?
    We'll separate the cost of each training run from the cost of choosing it.

    In this section you will:

    - build and check a next-token language model using a test that changes only future tokens;
    - draw a learning-rate sweep and check whether the preferred rate changes with the deadline;
    - transfer a tuned rate to a wider model and compare with retuning on validation;
    - measure scaling at equal updates and at a matched estimate of training work, alongside
      no-update and high-rate controls.

    **Prerequisites.** Python, PyTorch tensors, cross-entropy and
    [ARENA 0.3 Optimization & Hyperparameters](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter0_fundamentals/exercises/part3_optimization/0.3_Optimization_exercises.ipynb).
    We'll build the attention mask together. Later,
    [ARENA 1.1 Transformers from scratch](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/73fbd6fa98173775dbdb33a63a1c298677aefbe1/chapter1_transformer_interp/exercises/part1_transformer_from_scratch/1.1_Transformer_from_Scratch_exercises.ipynb)
    takes you through the whole model.
    ''')
    md('''
    ## Content & Learning Objectives

    ### 1. Build a language model with a known loss floor

    A short grammar lets you tell which errors could disappear with better training and which
    are irreducible. You'll implement the grammar, causal mixing and the next-token objective.

    - Encode distinct strings and partition them before training.
    - Test that future tokens cannot leak through the attention mask.
    - Measure per-token negative log-likelihood on targets shifted by one position.

    ### 2. Tune a rate for a budget

    A learning rate is a choice about a training run. Compare matched trajectories and decide
    which run to take forward at each budget using validation alone.

    - Match initialization and minibatch draws across learning rates.
    - Select a rate by validation loss under a fixed update budget.
    - Compare direct transfer and fresh tuning under two definitions of matching a budget.

    ### 🎯 Held-out Quiz

    Predict five measurements on fresh model seeds and unseen strings.

    - Reuse the loss floor and the sweep to predict a new regime.
    - Check changes in both directions and explain the biggest surprise.

    ### ☆ Bonus

    Explore batch size, compute accounting and why two widths cannot establish a scaling law.
    ''')
    md('''
    ## Setup code

    Use a local Python environment with PyTorch, NumPy and Matplotlib. The notebook runs in about 25 seconds on one
    CPU thread on a workstation. There are no downloads. Exercise time and the quiz are separate.
    ''')
    code('''
    import math
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    root_dir = next(
        p for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "infrastructure" / "extension" / "learner" / "quiz.py").is_file()
    )
    plt.rcParams.update({"figure.dpi": 105, "axes.grid": True, "grid.alpha": 0.25})

    VOCAB, CLAUSES, ROW_LENGTH = 25, 4, 16
    BATCH, STEPS = 24, 72
    MAIN_SEEDS = (3, 7, 11)
    WIDTHS = (12, 36)
    RATES = (0.0, 0.0003, 0.001, 0.005, 0.02, 0.08, 0.32)
    ''')
    md(r'''
    ## 1. Build a language model with a known loss floor

    A row is four clauses. Each has a separator (`0`), one of eight keys (`1` to `8`), an
    independently drawn color (`9` to `16`), and the key's alias (`17` to `24`). For example,
    `0 1 11 17 | 0 3 10 19` is two clauses with aliases for keys 1 and 3. Treat each key–color
    pair as a base-64 digit: `digit = 8 * key_index + color_index`, numbering each from 0 to 7.
    Four digits in left-to-right order uniquely identify a row.

    We're predicting every token after the first separator. Eight of the fifteen targets
    (four keys and four colors) each have eight equally likely outcomes under the generator.
    The aliases and remaining separators are deterministic once the prefix is known. So a
    predictor that knows the grammar and guesses uniformly at each genuinely random position
    gets $(8/15)\log 8$ nats per target in expectation. This is a reference for the generating
    distribution, not a guarantee about loss on a finite panel of rows.
    ''')
    exercise(
        "Decode row IDs into token sequences",
        "🔴🔴⚪⚪⚪",
        "🔵🔵🔵🔵⚪",
        8,
        '''Implement `encode_rows(row_ids)`. Input is a one-dimensional array of distinct valid
        integers in `[0, 64**CLAUSES)`. Return a `torch.long` tensor shaped `[rows, ROW_LENGTH]`.
        The most significant digit supplies the first clause. Keep the four clauses distinct
        even if some of the digits happen to match.''',
        '''Use integer division by `64**position`, then remainder modulo 64 to get a digit.
        Quotient and remainder by 8 select the key and color.''',
        '''
        def encode_rows(row_ids):
            raise NotImplementedError("Decode the four base-64 digits into four clauses.")
        ''',
        '''
        def encode_rows(row_ids):
            powers = 64 ** np.arange(CLAUSES - 1, -1, -1)
            digits = np.asarray(row_ids)[:, None] // powers % 64
            keys, colors = np.divmod(digits, 8)
            clauses = np.stack((np.zeros_like(keys), keys + 1, colors + 9, keys + 17), axis=-1)
            return torch.as_tensor(clauses.reshape(-1, ROW_LENGTH), dtype=torch.long)
        ''',
        '''
        def test_encode_rows(fn):
            mixed = 64**3 * 9 + 64**2 * 63 + 64 * 24 + 6
            result = fn(np.array([0, mixed, 64**4 - 1]))
            expected = torch.tensor([
                [0, 1, 9, 17] * 4,
                [0, 2, 10, 18, 0, 8, 16, 24, 0, 4, 9, 20, 0, 1, 15, 17],
                [0, 8, 16, 24] * 4,
            ])
            assert result.dtype == torch.long
            torch.testing.assert_close(result, expected)
            print("Four-clause order, token offsets and alias rule passed.")

        test_encode_rows(encode_rows)
        ''',
    )
    code('''
    rng = np.random.default_rng(1238)
    row_ids = rng.choice(64**CLAUSES, size=4096 + 3 * 256, replace=False)
    train, validation, test, quiz_rows = map(encode_rows, np.split(row_ids, (4096, 4352, 4608)))
    assert len(torch.unique(torch.cat((train, validation, test, quiz_rows)), dim=0)) == len(row_ids)
    GRAMMAR_LOSS = 8 / (ROW_LENGTH - 1) * math.log(8)
    print(f"One row: {train[0].tolist()}. Grammar reference: {GRAMMAR_LOSS:.3f} nats/token.")
    ''')
    md('''
    The rows are distinct across train, validation, test and quiz. Individual clauses and the
    rule that produces aliases are shared, so the task is generalizing to new strings from
    the same grammar. We train on sampled batches from `train`, choose rates on `validation`,
    compare selected settings on `test`, and reserve `quiz_rows` for the final cell.

    Attention lets the prediction made at a color token use the earlier key. Picture each
    query position distributing one unit of weight among the positions it can see. Its query
    is a vector describing what to look for. Each position offers a key to match against
    and a value to read. A larger query–key dot product gives that value more weight.
    At row 0
    all that weight goes to position 0. At row 2 it can be shared over positions 0, 1 and 2.
    A plausible-looking low loss is meaningless if that row can read the future alias.
    ''')
    exercise(
        "Mix values with causal attention",
        "🔴🔴🔴⚪⚪",
        "🔵🔵🔵🔵🔵",
        12,
        r'''Implement `causal_mix(q, k, v)` with four-dimensional tensors
        `[batch, heads, positions, head_width]`. Compute scaled dot products
        $q_i k_j^\top/\sqrt{d_\text{head}}$ and mask entries $j>i$ before normalizing over the
        source positions. Return the weighted sum of values at each query position.
        Use explicit PyTorch operations so you can inspect the mask.''',
        '''Use `k.transpose(-1, -2)` for the dot products. The forbidden entries are
        strictly above the diagonal in the query-by-source matrix.''',
        '''
        def causal_mix(q, k, v):
            raise NotImplementedError("Normalize over visible source positions and mix their values.")
        ''',
        '''
        def causal_mix(q, k, v):
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
            future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(diagonal=1)
            return scores.masked_fill(future, -torch.inf).softmax(dim=-1) @ v
        ''',
        '''
        def test_causal_mix(fn):
            rng = torch.Generator().manual_seed(33)
            q, k, v = [torch.randn(2, 3, 5, 4, generator=rng) for _ in range(3)]
            output = fn(q, k, v)
            oracle = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.testing.assert_close(output, oracle)
            v[:, :, 3:] *= -15
            torch.testing.assert_close(fn(q, k, v)[:, :, :3], output[:, :, :3])
            assert not torch.allclose(fn(q, k, v)[:, :, 3:], output[:, :, 3:])
            print("Causal oracle and future-value intervention passed.")

        test_causal_mix(causal_mix)
        ''',
    )
    code('''
    class TinyLM(nn.Module):
        """One pre-norm causal Transformer block, four heads and a twofold MLP."""

        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(VOCAB, width)
            self.position = nn.Embedding(ROW_LENGTH - 1, width)
            self.attn_norm = nn.LayerNorm(width)
            self.qkv = nn.Linear(width, 3 * width, bias=False)
            self.project = nn.Linear(width, width, bias=False)
            self.mlp_norm = nn.LayerNorm(width)
            self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            self.read_norm = nn.LayerNorm(width)
            self.read = nn.Linear(width, VOCAB)

        def forward(self, tokens):
            batch, positions = tokens.shape
            x = self.embed(tokens) + self.position(torch.arange(positions, device=tokens.device))
            q, k, v = self.qkv(self.attn_norm(x)).reshape(batch, positions, 3, 4, -1).unbind(dim=2)
            heads = causal_mix(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            x = x + self.project(heads.transpose(1, 2).reshape(batch, positions, -1))
            x = x + self.mlp(self.mlp_norm(x))
            return self.read(self.read_norm(x))


    def init_model(width, seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return TinyLM(width)


    def param_count(width):
        return sum(parameter.numel() for parameter in init_model(width, 0).parameters())


    model = init_model(12, 0)
    x = train[:4, :-1].clone()
    changed = x.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % VOCAB
    with torch.no_grad():
        torch.testing.assert_close(model(x)[:, :8], model(changed)[:, :8])
    print("The whole model gives identical early logits when we replace the suffix.")
    ''')
    exercise(
        "Score next-token predictions in nats per token",
        "🔴🔴⚪⚪⚪",
        "🔵🔵🔵🔵🔵",
        8,
        '''Implement `next_token_nll(model, rows)`. Run the model on the first `length-1`
        positions. Use the hard target at the following position, including the last alias
        in the row. Return the cross-entropy averaged over every predicted token. The result
        must be a scalar tensor with gradients when the model is trainable.''',
        '''For row `[a, b, c]`, `logits` for inputs `[a,b]` should be scored against `[b,c]`.
        `F.cross_entropy` takes logits before softmax.''',
        '''
        def next_token_nll(model, rows):
            raise NotImplementedError("Shift inputs and targets in opposite directions.")
        ''',
        '''
        def next_token_nll(model, rows):
            inputs, targets = rows[:, :-1], rows[:, 1:]
            logits = model(inputs)
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        ''',
        '''
        def test_next_token_nll(fn):
            rows = torch.tensor([[0, 1, 2], [1, 2, 0]])
            logits = torch.tensor([[[0., 2., 0.], [1., 0., 3.]],
                                   [[0., 0., 1.], [4., 1., 1.]]], requires_grad=True)

            def model(inputs):
                torch.testing.assert_close(inputs, torch.tensor([[0, 1], [1, 2]]))
                return logits

            answer = fn(model, rows)
            expected = (math.log(1 + 2 * math.exp(-2)) + math.log(1 + math.exp(-2) + math.exp(-3))
                        + math.log(1 + 2 * math.exp(-1)) + math.log(1 + 2 * math.exp(-3))) / 4
            assert answer.ndim == 0 and math.isclose(answer.item(), expected, rel_tol=1e-6)
            answer.backward()
            targets = rows[:, 1:].unsqueeze(-1)
            assert (logits.grad.gather(-1, targets) < 0).all()
            assert (logits.grad > 0).sum() == 8
            print("Hand-computed loss and derivative directions passed.")

        test_next_token_nll(next_token_nll)
        ''',
    )
    md('''
    ### Summary

    A causal language model predicts a distribution at every position using its prefix. A
    low loss has to come from learning the distribution or its predictable parts. The grammar
    reference tells you how much improvement is available, and the shifted loss and suffix
    check rule out two ways to get misleadingly low loss.
    ''')
    md('''
    ## 2. Tune a rate for a budget

    A small rate can leave a model near initialization at the deadline. A very large rate can
    jump past useful parameters. Each time you compare rates, keep the initial weights and the
    batch order fixed per width and seed, including for the zero-rate control. We compare three
    paired seeds. Changing width changes parameter shapes, so seed matching across widths pairs
    the batch order but cannot give identical starting weights.

    Use validation loss after exactly the allotted updates. Picking the smallest loss anywhere
    along the trajectory would give the experiment an extra checkpoint-selection rule. We
    sweep the same seven rates at each width, including `0` and `0.32`, using AdamW without
    weight decay. Dots on the next plot are individual seeds, rather than confidence bounds.
    ''')
    code('''
    @torch.no_grad()
    def panel_nll(model, panel):
        model.eval()
        return next_token_nll(model, panel).item()


    def minibatch_indices(n_rows, batch, steps, seed):
        generator = torch.Generator().manual_seed(seed + 1000)
        return torch.randint(n_rows, (steps, batch), generator=generator)
    ''')
    exercise(
        "Record losses at fixed training checkpoints",
        "🔴🔴🔴⚪⚪",
        "🔵🔵🔵🔵🔵",
        12,
        '''Implement `fit_trace(model, train_rows, eval_rows, indices, lr, checkpoints)`.
        `indices[step]` is the row index vector for update `step + 1`. Use AdamW with the given
        rate and zero weight decay. Return a dictionary from requested update number to loss
        on `eval_rows`. A request for step zero measures the initial state. Call `model.train()`
        before updates because `panel_nll` switches to evaluation mode. Assume the checkpoint
        numbers lie between zero and `len(indices)`, inclusive.''',
        '''Zero parameter gradients before each backward call. Measure a positive checkpoint
        just after applying that update. Do not pass evaluation rows to an optimizer update.''',
        '''
        def fit_trace(model, train_rows, eval_rows, indices, lr, checkpoints):
            raise NotImplementedError("Train on the prescribed minibatches and record evaluations.")
        ''',
        '''
        def fit_trace(model, train_rows, eval_rows, indices, lr, checkpoints):
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
            history = {0: panel_nll(model, eval_rows)} if 0 in checkpoints else {}
            for step, batch in enumerate(indices, start=1):
                model.train()
                optimizer.zero_grad()
                loss = next_token_nll(model, train_rows[batch])
                loss.backward()
                optimizer.step()
                if step in checkpoints:
                    history[step] = panel_nll(model, eval_rows)
            return history
        ''',
        '''
        def test_fit_trace(fn):
            train_rows, eval_rows = train[:12], validation[:5]
            order = torch.tensor([[2, 1, 2], [4, 8, 3], [9, 6, 8]])
            model, oracle = init_model(12, 6), init_model(12, 6)
            initial = panel_nll(oracle, eval_rows)
            reference = torch.optim.AdamW(oracle.parameters(), lr=0.01, weight_decay=0.0)
            for step, row in enumerate(order, start=1):
                oracle.train()
                reference.zero_grad()
                logits = oracle(train_rows[row, :-1])
                F.cross_entropy(logits.transpose(1, 2), train_rows[row, 1:]).backward()
                reference.step()
                if step == 1:
                    after_one = panel_nll(oracle, eval_rows)
            # The first evaluation puts the model in eval mode. Check each backward pass.
            def check_mode(grad):
                assert model.training, "Call model.train() before updating after an evaluation."

            hook = model.read.weight.register_hook(check_mode)
            history = fn(model, train_rows, eval_rows, order, 0.01, (0, 1, 3))
            hook.remove()
            assert set(history) == {0, 1, 3}
            assert math.isclose(history[0], initial, abs_tol=1e-6)
            assert abs(history[1] - after_one) < 1e-6, "Measure step 1 just after the first update."
            assert abs(history[3] - panel_nll(oracle, eval_rows)) < 1e-6
            for param, expected in zip(model.parameters(), oracle.parameters(), strict=True):
                torch.testing.assert_close(param, expected, rtol=0, atol=1e-6)
            fixed = fn(init_model(12, 6), train_rows, eval_rows, order, 0.0, (0, 1, 3))
            assert set(fixed) == {0, 1, 3}
            assert all(math.isclose(value, initial, abs_tol=1e-6) for value in fixed.values())
            print("Exact update order, held-out evaluation and zero-rate control passed.")

        test_fit_trace(fit_trace)
        ''',
    )
    exercise(
        "Select a rate on validation at the requested budget",
        "🔴🔴⚪⚪⚪",
        "🔵🔵🔵🔵⚪",
        6,
        '''Implement `select_rate(curves, budget)`. The input maps each rate to a list of seed
        histories. Each history maps an update number to validation NLL. Return the rate with
        the lowest mean loss at the given budget; break ties in favor of the smaller rate.
        You may assume every history contains the requested budget and all losses are finite.''',
        '''Extract the loss at the requested key from every seed history. Compare tuples
        `(mean_loss, rate)` so the tie rule is independent of the order of the dictionary.''',
        '''
        def select_rate(curves, budget):
            raise NotImplementedError("Choose using the requested validation checkpoint.")
        ''',
        '''
        def select_rate(curves, budget):
            return min(curves, key=lambda lr: (np.mean([seed[budget] for seed in curves[lr]]), lr))
        ''',
        '''
        def test_select_rate(fn):
            curves = {0.1: [{2: 1.0, 9: 2.0}, {2: 2.0, 9: 2.0}],
                      0.02: [{2: 0.5, 9: 1.5}, {2: 3.5, 9: 1.5}],
                      0.01: [{2: 2.4, 9: 1.2}, {2: 2.4, 9: 1.8}]}
            assert fn(curves, 2) == 0.1
            assert fn(curves, 9) == 0.01
            print("Checkpoint selection, mean across seeds and rate tie-break passed.")

        test_select_rate(select_rate)
        ''',
    )
    code('''
    def run(width, lr, budget, seed, panel, checkpoints=None, batch=BATCH):
        indices = minibatch_indices(len(train), batch, budget, seed)
        checkpoints = (budget,) if checkpoints is None else checkpoints
        return fit_trace(init_model(width, seed), train, panel, indices, lr, checkpoints)


    PARAMS = {width: param_count(width) for width in WIDTHS}
    narrow, wide = WIDTHS
    PROXY_STEPS = STEPS * PARAMS[narrow] // PARAMS[wide]
    CHECKPOINTS = tuple(sorted({0, 8, 24, STEPS, PROXY_STEPS}))
    print(f"Parameter counts: {PARAMS}. Wide proxy-matched budget: {PROXY_STEPS} updates.")
    ''')
    md('''
    **Make a prediction first:** at width 36, will the best rate at update 8 still win at
    update 72? Will `0.32` beat the zero-rate model at the earlier checkpoint?
    ''')
    code('''
    sweep = {}
    for width in WIDTHS:
        sweep[width] = {
            rate: [run(width, rate, STEPS, seed, validation, CHECKPOINTS) for seed in MAIN_SEEDS]
            for rate in RATES
        }
        winners = {step: select_rate(sweep[width], step) for step in (8, 24, STEPS)}
        print(f"width {width}, selected rates at updates 8, 24, {STEPS}: {winners}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, layout="constrained")
    for width, ax in zip(WIDTHS, axes, strict=True):
        for step, marker in ((8, "o"), (STEPS, "s")):
            samples = np.array([[history[step] for history in sweep[width][rate]] for rate in RATES])
            line, = ax.plot(range(len(RATES)), samples.mean(axis=1), marker=marker, label=f"{step} updates")
            ax.scatter(np.repeat(np.arange(len(RATES)), len(MAIN_SEEDS)), samples.ravel(),
                       alpha=0.28, s=12, color=line.get_color())
        ax.axhline(GRAMMAR_LOSS, color="0.45", linestyle="--", label="Grammar reference")
        ax.set(title=f"Width {width}", xlabel="AdamW learning rate (categorical)")
        ax.set_xticks(range(len(RATES)), labels=[f"{rate:g}" for rate in RATES], rotation=30)
    axes[0].set_ylabel("Validation NLL (nats/token)")
    axes[1].legend()
    fig.suptitle("Learning-rate sweeps at two training budgets")
    plt.show()
    ''')
    md('''
    Which early failure recovers by the later deadline? Does the winning rate change?

    <details><summary>Answer</summary>

    At widths 12 and 36 the same rate wins at updates 8 and 72, but the winning rate is
    different across widths (`0.08` versus `0.02`). With width 36 the `0.32` rate gets
    6.047 nats at update 8, worse than zero updates (3.410). Its loss falls to 2.406 by
    update 72, so the early failure does not diagnose permanent divergence. At width 36,
    `0.005` falls from 2.487 to 1.131, almost matching the late winner's 1.126 even though
    it was well behind at update 8. Comparing the same fixed grid at a longer duration can
    therefore narrow or reverse some gaps without changing the winning rate.

    </details>

    ### Which budget did you hold fixed?

    Running both widths for 72 updates gives them the same number of training targets, but
    a wider model uses more work for each token. We'll also match `parameters × training
    targets`, a simple proxy for work, by keeping the smaller model at 72 and rounding the
    wide model's budget down to fit. This proxy includes embedding parameters and omits the
    cost of attention scores, memory traffic and evaluation. Use it as an accounting choice,
    not as measured FLOPs or wall time. Compare both views before saying wider is better.

    ''')
    exercise(
        "Compare rates and controls on matched seeds",
        "🔴🔴🔴⚪⚪",
        "🔵🔵🔵🔵🔵",
        9,
        '''Implement `compare_runs(settings, seeds, panel, run_one)`. Each label in
        `settings` maps to a frozen `(width, rate, updates)`. Use the same seeds in the
        same order for each arm, including the zero-rate control. For each combination
        call `run_one(width, rate, updates, seed, panel)` once and read the requested
        endpoint from its history. Return one NumPy vector per label in a dictionary.
        No choosing rates, seeds or checkpoints on this panel.''',
        '''One seed can train badly. Which comparison becomes impossible if you
        average the seeds before returning or sort each arm by loss?''',
        '''
        def compare_runs(settings, seeds, panel, run_one):
            raise NotImplementedError("Keep the per-seed endpoints of every arm.")
        ''',
        '''
        def compare_runs(settings, seeds, panel, run_one):
            scores = {}
            for label, (width, rate, updates) in settings.items():
                scores[label] = np.array([
                    run_one(width, rate, updates, seed, panel)[updates] for seed in seeds
                ])
            return scores
        ''',
        '''
        def test_compare_runs(fn):
            calls, panel = [], object()

            def trace(width, rate, updates, seed, data):
                assert data is panel, "Use the supplied panel in every arm."
                calls.append((width, rate, updates, seed))
                return {0: -1., updates: width + seed - rate * updates}

            arms = {"base": (8, 0., 4), "new": (12, 0.25, 2)}
            scored = fn(arms, (5, 2), panel, trace)
            assert set(scored) == set(arms)
            for vector in scored.values():
                assert isinstance(vector, np.ndarray) and vector.shape == (2,), "Return one NumPy vector per arm."
            np.testing.assert_allclose(scored["base"], [13., 10.])
            np.testing.assert_allclose(scored["new"], [16.5, 13.5])
            assert sorted(calls) == sorted((*args, s) for args in arms.values() for s in (5, 2))
            print("Both arms used the same seeds and the requested endpoints.")

        test_compare_runs(compare_runs)
        ''',
    )
    md('''
    **Make a prediction first:** if the wide model gets fewer updates under the proxy-matched
    budget, can retuning still make it catch the narrow model on test loss?
    ''')
    code('''
    narrow_rate = select_rate(sweep[narrow], STEPS)
    wide_rate = select_rate(sweep[wide], STEPS)
    wide_proxy_rate = select_rate(sweep[wide], PROXY_STEPS)
    settings = {
        "Narrow · tuned": (narrow, narrow_rate, STEPS),
        "Wide · transfer": (wide, narrow_rate, STEPS),
        "Wide · tuned": (wide, wide_rate, STEPS),
        "Wide · matched proxy": (wide, wide_proxy_rate, PROXY_STEPS),
        "Wide · high rate": (wide, 0.32, STEPS),
        "Wide · no update": (wide, 0.0, STEPS),
    }
    test_scores = compare_runs(settings, MAIN_SEEDS, test, run)
    for label, (width, lr, budget) in settings.items():
        losses = test_scores[label]
        work = PARAMS[width] * budget * BATCH * (ROW_LENGTH - 1)
        print(f"{label:23} rate={lr:7.4f} updates={budget:2} proxy={work / 1e6:6.1f}M"
              f"  test={losses.mean():.3f}  seeds={np.round(losses, 3)}")

    fig, ax = plt.subplots(figsize=(8, 3.9), layout="constrained")
    for index, (label, scores) in enumerate(test_scores.items()):
        ax.scatter(scores, [index] * len(scores), alpha=0.52, color="tab:blue")
        ax.scatter(scores.mean(), index, marker="D", s=38, color="tab:orange")
    ax.axvline(GRAMMAR_LOSS, color="0.45", linestyle="--", label="Grammar reference")
    ax.scatter([], [], color="tab:blue", label="Initialization/order seed")
    ax.scatter([], [], color="tab:orange", marker="D", label="Mean of seeds")
    ax.set(yticks=list(range(len(test_scores))), yticklabels=list(test_scores),
           xlabel="Test NLL (nats/token)", title="Rate transfer and width under two budgets")
    ax.invert_yaxis()
    ax.legend(loc="upper right")
    plt.show()
    ''')
    md('''
    Which comparison reverses when you charge for the width of each update?

    <details><summary>Answer</summary>

    At 72 updates the validation-selected wide model scores 1.128 nats/token on test,
    compared with 1.188 for the tuned narrow model. Direct transfer of `0.08` to width
    36 lands at 1.376 on the same batches. The same seed-7 wide model is close under both
    rates (1.142 versus 1.140), so the mean transfer penalty does not describe every seed.
    Under the matched proxy, the wide model gets 11 updates (51.7 million proxy units against
    53.5 million for the narrow model) and is still at 1.627. Both comparisons use rates
    selected for the actual budget. The reversal depends on how you count the budget.
    The high-rate and no-update controls score 2.409 and 3.420 nats/token.

    **If your values differ**, first check the initial loss, the batch indices and the gradients.
    Even equivalent reductions can accumulate different rounding errors across updates. Keeping
    the same seeds and scoring the same wide transfer with cross-entropy over transposed logits
    instead of flattened rows gave 1.454 here. Compare your paired differences before inferring
    that a small gap on one seed will recur. Quiz reveals use the worked implementation.

    </details>

    ### Summary

    Specify what you held fixed before comparing widths. A rate is selected for a width,
    optimizer and budget, and the ranking at one deadline need not persist at another.
    Comparing rates on validation keeps the test rows available for a separate report.

    ### Try it yourself

    The code below compares two validation losses at width 36. Both runs process the same
    number of target tokens. Change `other_batch` and compare against the original batch size.
    The loss difference also includes a change in the number of optimizer updates, so it
    cannot isolate gradient noise by itself.
    ''')
    code('''
    other_batch = 48
    token_budget_in_rows = BATCH * STEPS
    assert token_budget_in_rows % other_batch == 0
    other_steps = token_budget_in_rows // other_batch
    control = sweep[wide][wide_rate][0][STEPS]
    changed = run(wide, wide_rate, other_steps, MAIN_SEEDS[0], validation, batch=other_batch)[other_steps]
    print(f"Batch {BATCH}, {STEPS} updates: {control:.3f}. "
          f"Batch {other_batch}, {other_steps} updates: {changed:.3f} nats/token.")
    ''')
    md(r"""
    ### Exercise · Price the sweep (no code)

    > ```yaml
    > Difficulty: 🔴🔴🔴⚪⚪
    > Importance: 🔵🔵🔵🔵⚪
    >
    > You should spend up to 5 minutes on this exercise.
    > ```

    Two reports each show a wide model trained for 72 updates. One copies an
    already known narrow rate. The other chooses from seven wide rates using
    three seeds each. Suppose you then rerun the chosen wide rate on all three
    seeds for test in either report. How many training updates does each strategy
    pay for? Count the zero-rate pass, ignore evaluation and treat the narrow
    search as already paid. What does the loss plot leave out?

    <details><summary>Hint</summary>

    How many distinct model trajectories does choosing a rate require?

    </details>

    <details><summary>Solution</summary>

    Copying costs $3 × 72 = 216$ updates. Searching then rerunning costs
    $(7 + 1) × 3 × 72 = 1{,}728$. The zero-rate run still computes gradients.
    Keeping the winning checkpoints could avoid the last 216 updates. The loss
    plot charges the budget of one candidate. A choice under a total training
    budget would also have to pay for search.

    </details>

    **What did we establish?** The paired transfer measures a rate choice at fixed width and updates. The proxy comparison changes both width and updates.
    """)
    md('## 🎯 Held-out Quiz')
    md('''
    Allow 20–25 minutes. Use the sweep, loss floor and budget comparison to make each
    prediction. All questions use the same training corpus and batch size as the lesson,
    but initialization/order seeds 19, 23 and 29 and 256 previously unseen quiz rows.
    Score the mean across those paired seeds. All losses and loss differences are in
    nats per target token. The code below the answer cell reveals the key and live runs.

    ### Q1 · Easy — learn versus stand still

    **From the lesson:** the zero-rate control shares the start and batch order with each
    trained model. **This question changes** the width, rate and deadline.

    ```diff
    - width=36, lr=0.0, budget=72, panel=test
    + width=24, lr=0.0 or 0.009, budget=18, panel=quiz_rows
    ```

    How much lower is the mean loss at `0.009` than at `0.0`? Compute loss at `0.0` minus loss
    at `0.009`.

    ### Q2 · Hard — can the oversized step still help?

    **From the lesson:** high rates can fare poorly even when a wider model trains well at
    another rate. **This question changes** the width and compares two new rates.

    ```diff
    - width=36, lr=0.32 or wide_rate, budget=72, panel=test
    + width=48, lr=0.16 or 0.012, budget=33, panel=quiz_rows
    ```

    What is mean loss at `0.16` minus mean loss at `0.012`?

    ### Q3 · Medium — estimate an absolute loss

    **From the lesson:** loss includes random targets, and a short run may be far from the
    grammar reference. **This question changes** the width, rate and checkpoint.

    ```diff
    - width=12, lr=0.005, budget=24, panel=validation
    + width=24, lr=0.003, budget=27, panel=quiz_rows
    ```

    What is the mean quiz loss?

    ### Q4 · Medium — a longer run at the same rate

    **From the lesson:** the two deadlines in the sweep showed different regions of the
    same trajectories. **This question changes** the width, rate and deadlines.

    ```diff
    - width=36, lr=0.005, budget=8 or 72, panel=validation
    + width=24, lr=0.009, budget=9 or 63, panel=quiz_rows
    ```

    What is mean loss at update 9 minus mean loss at update 63?

    ### Q5 · Hard — move far up the right side of the sweep

    **From the lesson:** the far-right rate is a failure control on test. **This question
    changes** the width, deadline and the rate used as the control.

    ```diff
    - width=36, lr=0.32 or wide_rate, budget=72, panel=test
    + width=24, lr=0.25 or 0.02, budget=54, panel=quiz_rows
    ```

    What is mean loss at `0.25` minus mean loss at `0.02`?

    Choose one interval for each question. `[-∞, x)` and `[x, ∞)` include all finite
    values on their open-ended side.

    | Question | a | b | c | d | e |
    |---|---|---|---|---|---|
    | Q1 | [−∞, 0.45) | [0.45, 0.90) | [0.90, 1.30) | [1.30, 1.90) | [1.90, ∞) |
    | Q2 | [−∞, 1.05) | [1.05, 1.30) | [1.30, 1.60) | [1.60, 2.00) | [2.00, ∞) |
    | Q3 | [−∞, 1.50) | [1.50, 2.00) | [2.00, 2.50) | [2.50, 3.00) | [3.00, ∞) |
    | Q4 | [−∞, 0.20) | [0.20, 0.45) | [0.45, 0.65) | [0.65, 0.95) | [0.95, ∞) |
    | Q5 | [−∞, 0.50) | [0.50, 1.10) | [1.10, 1.45) | [1.45, 1.80) | [1.80, ∞) |

    **On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.
    ''')
    code('''
    my_answers = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    my_reasons = {"Q1": "", "Q2": "", "Q3": "", "Q4": "", "Q5": ""}
    ''')
    md(
        'The next cell contains the key. Fill in one letter and a sentence of reasoning per question before you open it.'
    )
    code('''
    sys.path.insert(0, str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz

    quiz = Quiz({
        "Q1": Interval("d", points=1),
        "Q2": Interval("a", points=1),
        "Q3": Interval("c", points=1),
        "Q4": Interval("e", points=1),
        "Q5": Interval("b", points=1),
    })
    quiz.score(my_answers)
    ''')
    md('''
    Paired values below are listed in seed order 19, 23, 29.

    <details><summary>Reveal Q1</summary>

    **d.** The loss improvements were 1.533, 1.671 and 1.462, for a mean of **1.555**.
    The early sweep shows that several positive rates rapidly improve on the fixed model.
    Learning deterministic parts of the grammar and narrowing the vocabulary for the
    random parts both leave room to gain even before the alias rule is perfect.
    If you chose e, you may have assumed these runs had already reached the grammar reference.

    </details>

    <details><summary>Reveal Q2</summary>

    **a.** The differences were 0.648, 0.943 and 0.736, for a mean of **0.776**.
    The high rate is worse, but it recovers substantial progress. Recall how the width-36
    extreme run fell from 6.047 at update 8 to 2.406 by update 72.
    If you chose d or e, you may have used its early failure to predict a lasting blow-up.

    </details>

    <details><summary>Reveal Q3</summary>

    **c.** The quiz losses were 2.188, 2.261 and 2.254, for a mean of **2.235**.
    The slow side of the sweep stayed far above the 1.109 grammar reference even when
    a higher rate had already learned most of the predictable structure.
    If you chose a, you may have used the grammar's best expected loss as a deadline prediction.

    </details>

    <details><summary>Reveal Q4</summary>

    **e.** The differences were 1.129, 1.171 and 1.087, for a mean of **1.129**.
    The long run had room to improve because the early loss was still high. In the width-36
    sweep `0.005` made a large gain between the two plotted checkpoints as well.
    If you chose b or c, you may have expected nine steps to capture most of the available improvement.

    </details>

    <details><summary>Reveal Q5</summary>

    **b.** The differences were 0.961, 0.619 and 0.624, for a mean of **0.735**.
    The sweep's far-right setting hurt both widths at the long budget, although each run
    had room to improve over the initial model. The same pattern survives at the new settings.
    If you chose a, you may have read the late recovery in the high-rate control as convergence
    all the way to the tuned result.

    </details>

    <details><summary>Help - how should I read this figure?</summary>

    The dots are the three seed-specific losses or paired loss differences. A line marks
    the mean you had to predict. The shaded band marks the corresponding answer interval
    within the plotted range. A paired difference subtracts losses computed with the same
    order and initial parameters for the two settings, so the two members of a pair share
    sources of variation. Seed spread here is descriptive.

    **If your mean crosses an edge**, keep both results. For Q5, a second solution that multiplies
    by the inverse square root in attention and flattens the targets measured 1.166 instead of
    0.735. At a large learning rate, even rounding differences can change the fitted model.
    Rerun one seed with the same weights and batch order, changing only one operation.
    Compare losses at the first update and the last. A gap on the first forward pass that
    exceeds rounding error calls for checking the mask, targets and loss reduction first.

    </details>

    **What this quiz tested**

    - Separate progress from the loss that is unavailable to learning.
    - Compare rates at the same update budget and think about how rankings can change with width.
    - Use matched comparisons to interpret loss differences across variants.

    ### Try it yourself - reproduce one result

    After predicting, you can rerun one seed from Q3 before the live check below. Change
    `reproduce` to `True` to see that seed's loss on the shared quiz rows.
    ''')
    code('''
    reproduce = False
    if reproduce:
        print(run(24, 0.003, 27, 19, quiz_rows)[27])
    ''')
    code('''
    from statistics import mean as exact_mean

    quiz_seeds = (19, 23, 29)
    quiz_settings = {
        "Q1": ((24, 0.0, 18), (24, 0.009, 18)),
        "Q2": ((48, 0.16, 33), (48, 0.012, 33)),
        "Q3": ((24, 0.003, 27),),
        "Q4": ((24, 0.009, 9), (24, 0.009, 63)),
        "Q5": ((24, 0.25, 54), (24, 0.02, 54)),
    }
    quiz_edges = {
        "Q1": (0.45, 0.90, 1.30, 1.90),
        "Q2": (1.05, 1.30, 1.60, 2.00),
        "Q3": (1.50, 2.00, 2.50, 3.00),
        "Q4": (0.20, 0.45, 0.65, 0.95),
        "Q5": (0.50, 1.10, 1.45, 1.80),
    }
    by_question = {}
    for question, settings_for_question in quiz_settings.items():
        runs = [np.array([run(width, lr, steps, seed, quiz_rows)[steps] for seed in quiz_seeds])
                for width, lr, steps in settings_for_question]
        scores = runs[0] - runs[1] if len(runs) == 2 else runs[0]
        by_question[question] = scores
        print(f"{question}: per-condition losses {np.round(runs, 3).tolist()}. "
              f"Paired result or loss {np.round(scores, 3).tolist()}, mean {exact_mean(map(float, scores)):.3f}.")

    fig, axes = plt.subplots(5, 1, figsize=(7.8, 7.7), layout="constrained")
    for ax, (question, scores) in zip(axes, by_question.items(), strict=True):
        edges = quiz_edges[question]
        lower, upper = min(scores.min(), edges[0]), max(scores.max(), edges[-1])
        pad = (upper - lower) * 0.08
        x_min, x_max = lower - pad, upper + pad
        band = (x_min, *edges, x_max)
        slot = "abcde".index(quiz.questions[question].key_text)
        ax.axvspan(band[slot], band[slot + 1], color="tab:blue", alpha=0.12)
        ax.axvline(exact_mean(map(float, scores)), color="tab:orange", label="Mean")
        ax.scatter(scores, [0.85, 1, 1.15], zorder=3, label="Seed")
        ax.set(xlim=(x_min, x_max), ylim=(0.6, 1.4), xticks=edges, yticks=[], ylabel=question)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Loss or paired loss difference (nats/token)")
    fig.suptitle("Five predictions on new strings and training seeds")
    plt.show()

    # Check the written answers against the means in the reveals before comparing your own run.
    worked_means = {"Q1": 1.555, "Q2": 0.776, "Q3": 2.235, "Q4": 1.129, "Q5": 0.735}
    for question, scores in by_question.items():
        edges = quiz_edges[question]
        assert np.isfinite(scores).all(), (question, scores)
        written = quiz.questions[question].key_text
        assert "abcde"[sum(worked_means[question] >= edge for edge in edges)] == written
        # Keep identical seeds on their shared edge even when a floating-point sum would round down.
        observed_mean = exact_mean(map(float, scores))
        live_key = "abcde"[sum(observed_mean >= edge for edge in edges)]
        if live_key != written:
            print(f"{question} landed in {live_key} on your run and {written} in the worked run. "
                  "Keep the original score. Compare the three paired results before changing code.")
    ''')
    md('''
    ## ☆ Bonus

    **Track where the remaining loss lives.** Measure per-position losses after training.
    Group them by random keys and colors versus deterministic separators and aliases. How
    much of the gap above the grammar reference remains in the deterministic positions?
    Compare the same groups for a model trained with a very high rate.

    **Compare more than two widths.** Hold the grammar, optimizer, split and selection rule
    fixed and add two widths. Compare the validation-selected rates on the original budgets.
    Two tiny widths and one synthetic distribution cannot establish a learning-rate or
    language-model scaling law. Parameter count times token count doesn't account for
    context-dependent work. If you also time the runs, separate training time from evaluation
    time and record your hardware.

    **Further reading.** See the [CS 312 Basics assignment at its pinned revision](https://github.com/deep-learning-alchemy/assignments/tree/baafc3f2d364e5ddbba75f0fe8d1cb29326920e5)
    and [Scaling Laws for Neural Language Models, v1](https://arxiv.org/abs/2001.08361v1).
    ''')
    return cells
