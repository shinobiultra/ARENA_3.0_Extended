"""Build the two B02 notebooks. Both editions run the same checks and experiments."""

import argparse
import ast
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent


def stub(answer: str) -> str:
    """Keep the original signatures and docstrings. An unfinished cell must fail its checks."""
    functions = []
    lines = answer.splitlines()
    for node in ast.parse(answer).body:
        assert isinstance(node, ast.FunctionDef) and ast.get_docstring(node)
        start, end = node.lineno - 1, node.body[0].end_lineno
        functions.append("\n".join(lines[start:end]) + "\n    raise NotImplementedError()")
    return "\n\n\n".join(functions)


class Book:
    def __init__(self, solved: bool):
        self.solved = solved
        self.cells = []

    def md(self, name: str, text: str):
        self.cells.append(nbf.v4.new_markdown_cell(dedent(text).strip(), id=name))

    def code(self, name: str, text: str):
        self.cells.append(nbf.v4.new_code_cell(dedent(text).strip(), id=name))

    def exercise(self, name, title, difficulty, importance, minutes, task, hint, answer, check):
        red = "🔴" * difficulty + "⚪" * (5 - difficulty)
        blue = "🔵" * importance + "⚪" * (5 - importance)
        heading = (
            f"### Exercise - {title}\n\n> ```yaml\n> Difficulty: {red}\n> Importance: {blue}\n>\n"
            f"> You should spend up to {minutes} minutes on this exercise.\n> ```\n\n"
        )
        self.md(
            name + "-task",
            heading
            + dedent(task).strip()
            + f"\n\n<details><summary>Hint</summary>\n\n{hint}\n\n</details>",
        )
        answer = dedent(answer).strip()
        if check:
            self.code(name + "-attempt", answer if self.solved else stub(answer))
            if not self.solved:
                self.md(
                    name + "-solution",
                    f"<details><summary>Solution</summary>\n\n```python\n{answer}\n```\n\n</details>",
                )
            self.code(name + "-check", check)
        else:
            self.md(
                name + "-solution",
                f"<details><summary>Solution</summary>\n\n{answer}\n\n</details>",
            )

    def discuss(self, name: str, question: str, reading: str):
        self.md(
            name,
            f"**{question}**\n\n<details><summary>Answer</summary>\n\n{dedent(reading).strip()}\n\n</details>",
        )


def opening(book):
    book.md(
        "intro",
        """
    # When does a toy transformer learn a shortcut?

    ```text
    BOS REC A N01 B N06 BADGE A PICK
    ```

    Imagine two runners. A scored 1, B scored 6, and someone pinned the winner's badge on A.
    You have to predict what comes after `PICK`. Would you trust the scores or the badge?

    We'll train a one-block transformer on records like this. Perhaps it learns to compare scores.
    Perhaps it learns to copy the badge. Or perhaps you can read the right answer out of its
    activations even on examples where the badge wins. How could you tell?

    In this section you will:

    - Train matched models from scratch, changing how often the badge points to the winner.
    - Break a copying rule and replay part of a trained model's computation.
    - Draw learning curves for what you can read from the heads and what the model does.
    - Give every model the same demonstrations and test its answers against its explanations.

    You'll use NumPy and the attention and next-token loss from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md).
    [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) introduces induction heads.
    Allow about three hours for the exercises across W06–W10. The full worked run takes under a
    minute on a single CPU thread in the ARENA environment. No downloads. Run the cells in order.
    """,
    )
    book.code(
        "setup",
        """
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from IPython import get_ipython

    root = next(
        p for p in (Path.cwd(), *Path.cwd().parents)
        if (p / "research_track" / "labs" / "badge.py").is_file()
    )
    sys.path.insert(0, str(root))
    from research_track.blocks.B02 import shortcut
    from research_track.labs import badge
    from research_track.labs.badge import ID, PICK, TOKENS, A, B

    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

    train, dev, _ = badge.splits()
    rec_steps = shortcut.REC_CHECKPOINTS
    sft_steps = shortcut.SFT_CHECKPOINTS
    blue, rust, green, grey = "#1363a1", "#b44116", "#007669", "#586276"


    def words(ids):
        return " ".join(TOKENS[i] for i in ids)


    def clone(weights):
        return {key: value.copy() for key, value in weights.items()}
    """,
    )


def week06(book):
    book.md(
        "W06",
        """
    ## W06 · Can you trust the training loop?

    That first prompt is from our validation set. Before the model sees it, we'll check which tokens
    earn it credit. The model has two heads, width 24 and a ReLU MLP of width 48.
    [Open the NumPy decoder](../../labs/badge.py) if you'd like to step through a forward pass.

    > ##### Learning Objectives
    > - Rebuild the token, loss and gradient path and budget a forward pass.
    > - Train matched models, save their weights and test one badge swap.

    Each symbol is one token. Here are three **training** records for one pair.

    ```text
    BOS REC  A N09 B N23 BADGE A PICK B EOS
    BOS ASK  A N09 B N23 BADGE A PICK B WHY SIZE EOS
    BOS COPY A N09 B N23 BADGE A PICK A WHY BADGE EOS
    ```

    In pretraining (REC), predict every next token. In supervised fine-tuning (SFT), ASK means pick
    the larger score and COPY means repeat the badge. Score only the completion in both modes.
    At position 8, `PICK` predicts the token at position 9. `PICK` is also our Python constant for
    position 8. Its vocabulary ID is `ID["PICK"]`.

    If the model gave the correct next word probability ¼, that word costs $-\\log(1/4)$ nats.
    We average over scored tokens. To increase a target's probability, the loss must push its logit
    up and the others down during gradient descent. For $n$ scored tokens, the derivative at each
    scored logit vector is $(p-\\mathrm{onehot}(y))/n$. The other logit derivatives are zero.
    """,
    )
    book.exercise(
        "W06-loss",
        "which token gets the gradient?",
        3,
        5,
        15,
        """
        **Your move.** Use the sorted vocabulary `ID` to turn a whitespace-separated record into a
        1-D integer array. Then implement the loss and its derivative for a batch of equal-length
        records. `rows` has shape `[batch, T+1]`, `logits` has shape `[batch, T, vocabulary]`.
        Score positions `start` through `T-1` inclusive. For the gradient, use `badge.softmax` on the
        vocabulary axis. Keep the loss finite even when the target trails the best logit by 1000.
        Work in log space with `np.logaddexp.reduce` or subtract the row maximum before exponentiating.
        Return the scalar mean loss and a gradient shaped like `logits`. Keep the inputs unchanged.

        **Make a prediction first:** after we mask the ASK prompt, will the position embedding at
        the badge still get a gradient? Which costs more matrix work, one REC or one ASK forward pass?
        """,
        "What is the first target index if the first scored logit is at 8? Which later tokens can attend to the badge?",
        '''
        def encode(text):
            """Return the token IDs of one record."""
            return np.array([ID[token] for token in text.split()])


        def loss_and_grad(logits, rows, start):
            """Return mean next-token loss in nats and its gradient with respect to logits."""
            y = rows[:, start + 1:].reshape(-1)
            scores = logits[:, start:].reshape(len(y), -1)
            p = badge.softmax(scores)
            index = np.arange(len(y))
            loss = (np.logaddexp.reduce(scores, axis=1) - scores[index, y]).mean()
            p[index, y] -= 1
            grad = np.zeros_like(logits)
            grad[:, start:] = p.reshape(logits[:, start:].shape) / len(y)
            return loss, grad
        ''',
        '''
        def check_loss(tokenize, evaluate):
            for mode, cue in [("REC", B), ("COPY", A), ("ASK", A)]:
                row = badge.records(np.array([[21, 7]]), ID[mode], np.array([cue]))[0]
                got = tokenize("  " + "   ".join(TOKENS[i] for i in row))
                np.testing.assert_array_equal(got, row, err_msg="Use the model's vocabulary.")
                assert np.issubdtype(got.dtype, np.integer), "Indices must be integers."
            rng = np.random.default_rng(16)
            z = rng.normal(size=(3, 6, 5))
            rows = rng.integers(5, size=(3, 7))
            for start in (0, 2, 5):
                inputs, batch = z.copy(), rows.copy()
                loss, gradient = evaluate(inputs, batch, start)
                np.testing.assert_array_equal(batch, rows, err_msg="Keep the target rows unchanged.")
                np.testing.assert_array_equal(inputs, z, err_msg="Keep the logits unchanged.")
                positions = [(i, j) for i in range(3) for j in range(start, 6)]
                expected = 0.0
                dz = np.zeros_like(z)
                for i, j in positions:
                    y = rows[i, j + 1]
                    expected += np.logaddexp.reduce(z[i, j]) - z[i, j, y]
                    dz[i, j] = badge.softmax(z[i, j]) - np.eye(5)[y]
                np.testing.assert_allclose(loss, expected / len(positions), err_msg="Shift by one.")
                np.testing.assert_allclose(gradient, dz / len(positions), atol=1e-10,
                                           err_msg="Zero the prefix and divide by scored tokens.")
            extreme = np.array([[[500.0, -500.0]]])
            loss, gradient = evaluate(extreme, np.array([[0, 1]]), 0)
            np.testing.assert_allclose(loss, 1000, err_msg="Compute loss in log space.")
            np.testing.assert_allclose(gradient, [[[1.0, -1.0]]], atol=1e-10)
            print("Token IDs, full loss, partial masks, extreme logits and gradients agree.")


        check_loss(encode, loss_and_grad)
        ''',
    )
    book.md(
        "W06-count",
        """
    **Count before you run.** With width $d$ and vocabulary size $V$, Q, K, V and the attention
    output cost $4d^2$ multiply-accumulates (MACs) per token. Derive the rest from the matrix shapes.
    The two MLP maps cost $2d(2d)$ together. Add $dV$ for logits, then $2T^2d$ **per row** for dense
    attention scores and weighted values. Ignore softmax, normalization, backward and optimizer work.
    Check your budget below against the actual number of rows of each type in our training stream.
    """,
    )
    book.code(
        "W06-count-run",
        """
    example = "BOS ASK A N09 B N23 BADGE A PICK B WHY SIZE EOS"
    row = encode(example)[None, :]
    print(words(row[0]), "\\n", row[0])
    initial = badge.initialize(3)
    z, _, backward = badge.run(initial, row[:, :-1])
    for start in (PICK, PICK + 1):  # break it by dropping the answer
        loss, dz = loss_and_grad(z, row, start)
        print(f"{words(row[0, start+1:]):18} loss {loss:.3f}   ||dL/dP[7]|| "
              f"{np.linalg.norm(backward(dz)['P'][7]):.3f}")

    # Edit the future answer. Earlier logits must be unchanged.
    future = row.copy()
    future[:, PICK + 1] = A
    other = badge.run(initial, future[:, :-1])[0]
    np.testing.assert_allclose(other[:, :PICK + 1], z[:, :PICK + 1], atol=1e-10)

    v, d = initial["E"].shape
    print(sum(x.size for x in initial.values()), "parameters,",
          sum(x.nbytes for x in initial.values()), "bytes")
    print("mode  inputs  scored  excluded  MACs/row  bytes/batch logits  total scored")
    for mode, info in shortcut.token_budget(19)["stages"].items():
        t = len(encode(info["example"])) - 1
        skip = 0 if mode == "REC" else PICK
        macs = t * (8*d*d + d*v) + 2*t*t*d
        print(f"{mode:4} {t:7} {t-skip:7} {skip:9} {macs:9} {32*t*v*8:19}"
              f" {info['training_rows']*(t-skip):13}")
    """,
    )
    book.discuss(
        "W06-mask-answer",
        "Why could a loop with the second mask still learn to say SIZE?",
        """
    Starting at 9 trains on `WHY SIZE EOS`, with the supplied answer in the input. It never directly
    scores the answer. Starting at 8 gives the intended four targets and a gradient norm near 0.981
    for the badge position embedding on this ASK row. Attention lets scored outputs depend on the prompt.

    The 7,104 float64 parameters take 56,832 bytes. One ASK or COPY row costs 74,880 MACs versus
    61,440 for REC. The model still processes the prompt. Two equal microbatches of 16 halve
    the storage for each logit array (135,168 to 67,584 bytes on ASK). Weight the two mean gradients
    by ½ each and update once. These numbers account for individual arrays, not peak memory.
    """,
    )
    book.md(
        "W06-design",
        """
    ### A fair race

    There are 496 unordered pairs of different integers from 0 to 31. The fixed split (seed 17)
    puts 320 in TRAIN, 64 in validation (`dev`) and reserves 112 for TEST. Both orientations and
    both badges stay with their pair. We'll reuse validation for exploration and leave TEST alone.

    Train two models from the **same weights**. In each REC batch the sampler picks a pair and an
    orientation, draws a uniform number to assign the badge, then blanks 10% of badges on average.
    Change only the probability that a visible badge is correct, 50% or 90%. Restart the same random
    stream for each arm. The target after `PICK` always names the larger score.
    """,
    )
    book.exercise(
        "W06-fit",
        "train and keep the past",
        4,
        5,
        20,
        """
        **Your move.** Implement both stages so we can reuse this loop later. Copy the supplied
        weights with `clone`. Create a fresh `np.random.default_rng(order_seed)` and a single
        `update = badge.adam(weights)` per stage. For steps 1 through `saves[-1]`:

        1. Draw `badge.sample(rng, pairs, 32, stage, reliability)`. Call `badge.run(weights, inputs)`
           on all but the last token. It returns logits, head outputs and a backward function.
        2. Use your loss gradient, starting at logit 0 for REC or `PICK` for SFT.
           `backward(dz)` turns it into parameter gradients.
        3. Call `update(gradients, lr)`. Multiply the base rate (0.003 REC, 0.001 SFT)
           by `0.2 + 0.8 * (1 - step / saves[-1])`.
        4. Return a dictionary from each requested step to a separate copy of the weights at
           that step. `saves` always starts at 0. Never change `initial`.

        **Make a prediction first:** in the 90% arm, will switching the badge on our opening
        prompt change the forced A/B choice after 30 updates? What about after 350?
        """,
        "Which of the dictionaries, arrays, moment estimates and random draws should be shared between saves?",
        '''
        def fit(initial, pairs, order_seed, stage, reliability, saves):
            """Train one stage. Keep independent snapshots, including step zero."""
            weights = clone(initial)
            rng = np.random.default_rng(order_seed)
            update = badge.adam(weights)
            snapshots = {0: clone(weights)}
            start, base = (0, 0.003) if stage == "REC" else (PICK, 0.001)
            for step in range(1, saves[-1] + 1):
                rows = badge.sample(rng, pairs, 32, stage, reliability)
                logits, _, backward = badge.run(weights, rows[:, :-1])
                _, dz = loss_and_grad(logits, rows, start)
                update(backward(dz), base * (0.2 + 0.8 * (1 - step / saves[-1])))
                if step in saves:
                    snapshots[step] = clone(weights)
            return snapshots
        ''',
        '''
        def check_fit(run):
            for stage, rate, seed in [("REC", 0.7, 27), ("SFT", 0.5, 8)]:
                args = (train[:12], seed, stage, rate, (0, 2, 5))
                start = badge.initialize(9, d=8)
                ref = dict(shortcut.trajectory(clone(start), *args))
                got = run(start, *args)
                assert set(got) == set(ref), "Save only the requested steps, including zero."
                for key in start:
                    np.testing.assert_array_equal(start[key], ref[0][key])
                    for step in ref:
                        np.testing.assert_allclose(got[step][key], ref[step][key], atol=1e-8,
                                                   err_msg=f"Recheck {stage} step {step}, {key}.")
                    assert not np.shares_memory(got[0][key], start[key]), "Copy each array."
            print("Both stages match a short reference run.")


        check_fit(fit)
        ''',
    )
    book.code(
        "W06-race",
        """
    rec = {
        (seed, rate): fit(badge.initialize(seed), train, 19, "REC", rate, rec_steps)
        for seed in (3, 11) for rate in (0.5, 0.9)
    }
    prompts = shortcut.make_panel(dev[:1], "REC")[0][:2, :PICK + 1]
    print(*(words(row) for row in prompts), sep="\\n")
    print("seed 3     step     A badge      B badge    forced     unrestricted")
    for rate in (0.5, 0.9):
        for step in (0, 30, 350):
            z = badge.run(rec[3, rate][step], prompts)[0][:, PICK]
            answer, margin = shortcut.forced_answer(z)
            print(f"{rate:6.0%} {step:8} {margin[0]:+11.3f} {margin[1]:+12.3f}"
                  f" {words(answer):>9} {words(z.argmax(1)):>16}")
    """,
    )
    book.discuss(
        "W06-race-answer",
        "Would you cross out ‘uses the badge’ after the last row?",
        """
    Read each score as $d=\\ell_A-\\ell_B$. The forced answer is A for $d\\ge0$, otherwise B.
    The 90% model goes from +1.151 and −0.707 at step 30 to −1.629 and −4.362 at step 350.
    The final choice is B either way, yet the margin moves by about 2.73 logits.
    The 50% model even flips **against** the badge at 30. One example won't tell us how common
    either pattern is. At step 0 the unrestricted choice can be a numeral, so keep that check too.
    """,
    )
    book.md(
        "W06-summary",
        """
    **W06 takeaway.** Keep both trajectories and both scores. A change to a margin can be real
    without changing the answer. What evidence would tell you *how* a token got copied?
    """,
    )


def week07(book):
    book.md(
        "W07",
        """
    ## W07 · What would convince you a head was copying?

    To see the gap between a pattern and a mechanism,
    we'll build a copier whose entire rule we know. Our badge model has a single block.
    This separate two-stage construction lets the second head read the first head's output.

    > ##### Learning Objectives
    > - Draw the stripe made by a previous-token write followed by a matching lookup.
    > - Break a plausible copying rule and choose a control site.

    Imagine asking what color goes with *lamp*. In `lamp blue bell lamp`, a previous-token head
    writes *lamp* at *blue*, *blue* at *bell*, and *bell* at the last *lamp*. A second head
    at the last token searches for *lamp* in the writes. It can then copy *blue* from the same
    position as the write. For this exercise the target is always the **first** successor.
    Our candidate algorithm prefers the **latest** matching write when there's a tie.
    """,
    )
    book.exercise(
        "W07-stripe",
        "make and break a copier",
        2,
        4,
        12,
        """
        **Your move.** Given a list of strings `tokens` and a tuple of source indices `suppress`,
        return a boolean matrix `[query, source]`. Source `j` matches query `i`
        if it has a predecessor, is strictly before `i` and its predecessor equals the query token.
        Set every suppressed source column to False without deleting tokens. The matrix shows all
        candidates. We'll read the last hit in each row.

        **Make a prediction first:** draw the matches for `lamp blue bell lamp blue bell lamp`.
        Replace the second *blue* with *red*. Which row loses a match? Which single write would
        you erase to recover the right final color?
        """,
        "In the first row, how many genuine predecessors exist? Does position zero have a write?",
        '''
        def copy_map(tokens, suppress=()):
            """Mark eligible earlier sources for each query, omitting suppressed writes."""
            previous = [None, *tokens[:-1]]
            hits = np.zeros((len(tokens), len(tokens)), dtype=bool)
            for i, query in enumerate(tokens):
                for j in range(1, i):
                    hits[i, j] = j not in suppress and previous[j] == query
            return hits
        ''',
        '''
        def check_copy_map(fn):
            for tokens in ("x", "zzyz", "abcdabcab", "xyxyyx"):
                for omit in ((), (1,), (2, 4)):
                    omit = tuple(k for k in omit if k < len(tokens))
                    out = fn(list(tokens), omit)
                    assert out.shape == (len(tokens), len(tokens)) and out.dtype == bool
                    for i in range(len(tokens)):
                        expected = [k + 1 for k in range(i - 1)
                                    if tokens[k] == tokens[i] and k + 1 not in omit]
                        assert np.flatnonzero(out[i]).tolist() == expected, (
                            f"Check query {i} on {tokens}, skipping {omit}. Exclude the query itself."
                        )
            print("Every row respects the prefix and suppressed sites.")


        check_copy_map(copy_map)
        ''',
    )
    book.code(
        "W07-figure",
        """
    repeat = ["lamp", "blue", "bell", "lamp", "blue", "bell", "lamp"]
    distractor = ["lamp", "blue", "bell", "lamp", "red", "bell", "lamp"]


    def trace_copy(tokens, omit=()):
        sources = np.flatnonzero(copy_map(tokens, omit)[-1])
        answer = tokens[sources[-1]] if len(sources) else "no match"
        print(f"{' '.join(tokens)}   erase {omit}   sites {sources}   copy {answer}")


    trace_copy(repeat[:4])
    trace_copy(distractor)
    trace_copy(distractor, (4,))
    trace_copy(distractor, (2,))

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    fig.suptitle("Where can the second head copy from?  •  Blue squares are matches")
    for ax, title, tokens, omit in zip(
        axes, ["Repeated pattern", "Red distractor", "Erase the write at red"],
        [repeat, distractor, distractor], [(), (), (4,)]
    ):
        hits = copy_map(tokens, omit)
        ax.imshow(hits, cmap="Blues", vmin=0, vmax=1)
        labels = [f"{i} {word}" for i, word in enumerate(tokens)]
        ax.set_xticks(range(len(tokens)), labels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(tokens)), labels, fontsize=8)
        ax.set(title=title, xlabel="Source position", ylabel="Query position")
        for i, row in enumerate(hits):
            if row.any():
                ax.text(np.flatnonzero(row)[-1], i, "×", ha="center", va="center", color="white")
    plt.show()
    """,
    )
    book.discuss(
        "W07-interpret",
        "The last row has the same two matches in the first two panels. Why does the answer change?",
        """
    The second head chooses site 4 in both (white ×). The predecessor there is still *lamp*,
    but the value it copies is now *red*. Query 4 loses its earlier match for *blue*.
    Erasing the write at 4 forces a return to site 1. Erasing site 2 leaves the error intact.
    The latest-match rule passed the short example and failed the first-successor task.
    """,
    )
    book.md(
        "W07-play",
        """
    **Try it yourself.** Add a third match. Before running, predict whether erasing site 4
    still repairs the answer. Then change `omit` to recover the first color.
    """,
    )
    book.code(
        "W07-play-run",
        """
    longer = distractor + ["gold", "drum", "lamp"]
    omit = (4,)
    trace_copy(longer, omit)
    """,
    )
    book.discuss(
        "W07-play-answer",
        "Which two writes now compete with blue?",
        """
    Sites 4 and 7. Deleting only the write at 4 leaves *gold* at 7 as the latest hit.
    Try `omit = (4, 7)`. If you guessed *red*, check the final query's row again.
    """,
    )
    book.md(
        "W07-summary",
        """
    **W07 takeaway.** A pattern of matches leaves out what gets copied. In the trained model
    can we vary the attention weights separately from the messages they carry?
    [17.2](../../../chapter17_training_dynamics/instructions/pages/02_[17.2]_Induction_Heads_from_Hand-Built_Circuits_to_Pythia.md) goes deeper into induction.
    """,
    )


def week08(book):
    book.md(
        "W08",
        """
    ## W08 · Which route did the badge take?

    The red distractor changed a value without changing the last lookup. In our transformer the
    badge can change both. First try holding a route fixed on numbers small enough to do by hand.

    > ##### Learning Objectives
    > - Distinguish shared computation, expert selection and a recurrent state.
    > - Patch head outputs at `PICK` and check whether two model initializations agree.
    """,
    )
    book.exercise(
        "W08-trace",
        "where can an edit survive? (no code)",
        2,
        4,
        10,
        """
        Work through `(+1, −1, +1)`. Then change the middle input to +1.

        ```text
        Shared     xᵢ → f → f → yᵢ             f(x) = 0.5x + 1
        Routed     xᵢ → select m → m xᵢ        m = 2 if xᵢ > 0 else −2
        Recurrent  (sᵢ₋₁, xᵢ) → r sᵢ₋₁ + xᵢ   r = 0.75 if xᵢ > 0 else 0.25, s₀ = 0
        ```

        Which last outputs change? Write all three recurrent states for both inputs.
        Predict the edited middle output with the original multiplier frozen. Finally,
        hold every retention at 0.75. What changes on the original sequence?
        """,
        "Which diagram draws an arrow from one token to the next? Where does the middle token control two things?",
        """
        The shared last output is $f(f(1))=1.75$ both times. Routing gives +2 on each middle
        token because the multiplier changes sign. Freezing the original multiplier gives −2 on
        the edit. The last routed output stays +2.

        The states go `1 → −0.75 → 0.4375` and `1 → 1.75 → 2.3125`. With retention fixed,
        the original middle state becomes −0.25 and the last 0.8125. The same new write can act
        differently because a different amount of earlier state survived. These sketches illustrate
        individual operations. For full sequence models see [5.5](../../../chapter5_modern_architectures/instructions/pages/05_[5.5]_State_Tracking_in_SSMs_and_Transformers.md).
        """,
        None,
    )
    book.md(
        "W08-setup",
        r"""
    ### Cross two runs at PICK

    Now take the A-badge version of a prompt as **donor** and its B-badge twin as **recipient**.
    Both end at `PICK`. Their queries there agree because the first attention block reads that
    token's embedding and position. Their keys and values at the badge can differ.

    Think of each head as a weighted vote. If two tokens have weights ¼ and ¾ and values
    2 and 6, the message is 5. We can replace either the weights or the values before summing.
    For head $h$ the message is $m_h = \sum_p a_{hp} v_{ph}$. We'll put that message into
    the B run **before** the output projection, then let its MLP and final normalization run.
    The operation is called [activation patching](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md).

    `shortcut.make_panel(pairs, "REC")` returns rows, truth and cues. First it lists every pair
    as given, then every pair in reverse. Each orientation has two neighboring rows, badge A
    then B. For two pairs, the order is `1A 1B 2A 2B reversed1A reversed1B reversed2A reversed2B`.
    """,
    )
    book.exercise(
        "W08-patch",
        "run all four transplants",
        4,
        5,
        20,
        """
        **Your move.** `prompts` is the interleaved panel truncated through `PICK`.
        `shortcut.pick_routes(weights, prompts)` returns attention weights `[batch, heads, positions]`
        and values `[batch, positions, heads, width_per_head]`.

        Compute the native B margins. For each combination below replace both heads by passing
        `(slice(None), messages)` as the third argument to `badge.run` on the B prompts.
        `messages` has shape `[batch/2, heads, width_per_head]`. Return a matrix `[batch/2, 4]`
        of changes in A-minus-B margin from native B, one column per combination:

        | Column | Attention weights | Values |
        |:--|:--|:--|
        | Self | B | B |
        | Values only | B | A |
        | Weights only | A | B |
        | Both | A | A |

        **Make a prediction first:** which single transplant moves the mean margin more for
        the 90% model after 350 steps? Would you bet on the same winner for the other seed?
        """,
        "Which axis should disappear when you form a message? Whose unmodified prediction is the baseline every time?",
        '''
        def replay(weights, prompts):
            """Return self, values-only, weights-only and joint effects for each orientation."""
            att, values = shortcut.pick_routes(weights, prompts)
            a, b = att[::2], att[1::2]
            va, vb = values[::2], values[1::2]
            recipient = prompts[1::2]
            native = badge.run(weights, recipient)[0][:, PICK]
            baseline = native[:, A] - native[:, B]
            changes = []
            for route, value in ((b, vb), (b, va), (a, vb), (a, va)):
                messages = np.einsum("bhp,bphd->bhd", route, value)
                edited = badge.run(weights, recipient, (slice(None), messages))[0][:, PICK]
                changes.append(edited[:, A] - edited[:, B] - baseline)
            return np.column_stack(changes)
        ''',
        '''
        def check_replay(fn):
            for seed in (6, 14):
                weights = badge.initialize(seed, d=12)
                pairs = np.array([[7, 9], [14, 8], [11, 12]])
                rows = shortcut.make_panel(pairs, "REC")[0][:, :PICK + 1]
                native = badge.run(weights, rows)[0][:, PICK]
                d = native[:, A] - native[:, B]
                got = fn(weights, rows.copy())
                assert got.shape == (6, 4), "Keep a row per orientation."
                np.testing.assert_allclose(got[:, 0], 0, atol=1e-9, err_msg="Check the self patch.")
                np.testing.assert_allclose(got[:, 3], d[::2] - d[1::2], atol=1e-9,
                                           err_msg="Both messages should recover donor margins.")
                # Check individual orientations. Pair averages can hide a row permutation.
                for j in range(0, len(rows), 2):
                    pair = rows[j:j+2]
                    route, value = shortcut.pick_routes(weights, pair)
                    for column, r, v in [(1, 1, 0), (2, 0, 1)]:
                        heads = [route[r, h] @ value[v, :, h] for h in range(badge.HEADS)]
                        patch = (slice(None), np.array([heads]))
                        z = badge.run(weights, pair[1:], patch)[0][0, PICK]
                        expected = z[A] - z[B] - d[j + 1]
                        np.testing.assert_allclose(got[j // 2, column], expected, atol=1e-9,
                                                   err_msg="Check the fixed input and row order.")
            print("Both controls and the two hybrid effects agree.")


        check_replay(replay)
        ''',
    )
    book.code(
        "W08-results",
        """
    panel = shortcut.make_panel(dev, "REC")[0][:, :PICK + 1]
    effects = {key: replay(snaps[350], panel) for key, snaps in rec.items()}
    print(words(panel[0]), "minus the B version")
    print("seed 3, 90%   ", effects[3, 0.9][0].round(3))
    print("seed  rate      self      values     weights      both      95% pair interval")
    draws = np.random.default_rng(42).integers(len(dev), size=(1024, len(dev)))
    for (seed, rate), delta in effects.items():
        by_pair = delta[:, 3].reshape(2, len(dev)).mean(0)
        lo, hi = np.quantile(by_pair[draws].mean(1), [0.025, 0.975])
        changes = "".join(f"{x:+11.3f}" for x in delta.mean(0))
        print(f"{seed:3} {rate:5.0%}{changes}      [{lo:+.3f}, {hi:+.3f}]")
    """,
    )
    book.discuss(
        "W08-answer",
        "Could one set of attention plots explain both 90% models?",
        """
    For seed 3 the values-only change is +2.223 logits and weights-only is +0.780. Seed 11 gives
    +0.277 and +1.681. The larger effect switches places even though both joint effects are close
    to +1.8. The hybrids needn't add to the joint effect. We multiply weights by values, then pass
    the messages through a nonlinear decoder. Self is a wiring check. Both should recover the
    A-badge margin here because the only route across positions goes through these two heads.

    For the interval we first average the two orientations of each unordered pair. Imagine drawing
    64 of these pairs with replacement, computing the mean joint effect and doing that 1,024 times.
    The middle 95% describes resampling **these pairs**, conditional on one fitted model. The two
    seeds are separate fits. The many snapshots and draws are no substitute for additional fits.
    """,
    )
    book.md(
        "W08-summary",
        """
    **Before moving on.** Would the second seed change which route you would test next?
    When during training could we first read the badge or the right answer from these head outputs?
    """,
    )


def week09(book):
    book.md(
        "W09",
        r"""
    ## W09 · Could the model have given the right answer?

    Did the model ever have enough information at `PICK` to pick the larger number while its
    output followed the badge? We'll try to read both facts from the same head outputs at every
    checkpoint. Then we'll let the model answer for itself.

    > ##### Learning Objectives
    > - Fit a linear probe on TRAIN and check it on new pairs against shuffled labels.
    > - Compare paired badge swaps, blank badges and conflicts at each save.
    > - Locate a sustained change by step and compare snapshots at a common loss threshold.

    ### Read the heads

    Imagine two heads writing 0.6 and 0.3. A reader might compare those numbers to guess A or B.
    A good reader shows you could extract the label this way. The model has its own output weights
    and may take a different decision. Even random weights can carry information about their inputs.

    We'll refit a **linear probe** at each save. Each input $x$ is the two heads' concatenated
    messages at `PICK`, before the output projection. Predict two columns, larger side and badge,
    both coded as A = +1 and B = −1. A probe that always says A gets half right on this panel.
    A perfect one gets all 256. [0.7](../../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md) goes deeper.

    Use ridge regression. It penalizes large coefficients so we can't freely amplify tiny
    differences. Subtract the TRAIN column means from the TRAIN states and targets, obtaining
    $X_c$ and $Y_c$. Fit $W$ by minimizing $\|X_c W-Y_c\|_F^2+\|W\|_F^2$.
    Setting the derivative to zero gives $(X_c^\top X_c+I) W=X_c^\top Y_c$.
    The intercept has no penalty.
    """,
    )
    book.code(
        "W09-data",
        """
    def head_data(weights, pairs):
        rows, truth, cues = shortcut.make_panel(pairs, "REC")
        heads = badge.run(weights, rows[:, :PICK + 1])[1]
        x = heads[:, :, PICK].reshape(len(rows), -1)
        y = 2 * np.column_stack((truth == A, cues == A)).astype(float) - 1
        return x, y
    """,
    )
    book.exercise(
        "W09-read",
        "ask a different reader",
        3,
        5,
        15,
        """
        **Your move.** Fit on `x[n, d]` and `y[n, k]`. Return real-valued predictions `[m, k]`
        for `query[m, d]` in the original label coordinates. Use a unit penalty on the **sum**
        of squared errors. Include the intercept. Never center using the query batch.

        **Make a prediction first:** at step 30 in seed 3's 90% model, can the reader name the
        larger side on both versions of `N01 N06`? Could it also read the badge before any training?
        """,
        "What prediction should a query exactly at the TRAIN mean receive? Try np.linalg.solve.",
        '''
        def readout(x, y, query):
            """Fit ridge with a free intercept on x, y and return scores on query."""
            xc = x - x.mean(0)
            yc = y - y.mean(0)
            weights = np.linalg.solve(xc.T @ xc + np.eye(x.shape[1]), xc.T @ yc)
            return (query - x.mean(0)) @ weights + y.mean(0)
        ''',
        '''
        def check_readout(fn):
            rng = np.random.default_rng(42)
            for n, d, k, m in [(7, 3, 2, 1), (3, 6, 1, 5)]:
                x = rng.normal(size=(n, d)) + 3
                y = rng.normal(size=(n, k)) - 2
                q = rng.normal(size=(m, d))
                # Independent check by fitting the intercept as a separate column.
                design = np.block([[x, np.ones((n, 1))], [np.eye(d), np.zeros((d, 1))]])
                target = np.vstack([y, np.zeros((d, k))])
                coeff = np.linalg.lstsq(design, target, rcond=None)[0]
                got = fn(x.copy(), y.copy(), q.copy())
                assert got.shape == (m, k), "Keep a column even for one output."
                np.testing.assert_allclose(got, q @ coeff[:-1] + coeff[-1], atol=1e-8,
                                           err_msg="Check penalty, intercept and training means.")
            print("Probe scores agree on a single query and a wide design.")


        check_readout(readout)
        ''',
    )
    book.code(
        "W09-probes",
        """
    def probe_at(weights):
        x, y = head_data(weights, train)
        q, truth_and_cue = head_data(weights, dev)
        scores = readout(x, y, q)
        shuffled = readout(x, np.random.default_rng(42).permutation(y, axis=0), q)
        correct = (scores >= 0) == (truth_and_cue >= 0)
        control = (shuffled >= 0) == (truth_and_cue >= 0)
        return scores, correct, control


    probes = {key: {s: probe_at(w) for s, w in history.items()} for key, history in rec.items()}
    scores = probes[3, 0.9][30][0]
    for prompt, score in zip(prompts, scores[:2]):
        print(words(prompt), "→ probe for winner and badge:", words(np.where(score >= 0, A, B)))

    print("step    winner  badge    shuffled winner  shuffled badge    (out of 256)")
    for step, (_, correct, control) in probes[3, 0.9].items():
        print(f"{step:4} {correct[:, 0].sum():9} {correct[:, 1].sum():6}"
              f"{control[:, 0].sum():19} {control[:, 1].sum():16}")
    """,
    )
    book.discuss(
        "W09-reading",
        "If the badge can be decoded at step zero, did training teach the shortcut?",
        """
    The badge probe is already right on 256/256 prompts for seed 3. That tells us little about
    **learning**. At step 30 the winner probe says B twice on our opening prompt while the model
    chooses A then B. The probe gets 167/256 winners right overall, against 118 for shuffled
    TRAIN labels. This one shuffle is a diagnostic. Its badge score sometimes beats 50% too.
    Repeated badges and orientations share structure and this single shuffle gives no null interval.
    """,
    )
    book.md(
        "W09-decisions",
        r"""
    ### Make the model choose

    Give each ordered pair badges A, B and BLANK. The first two share one **swap**, and exactly
    one badge conflicts with the true winner. For example, margins $+2$ and $+1$ give a cue gap
    of +1 without a flip. Margins $+0.1$ and $-0.1$ give a smaller gap but a flip.

    A perfect comparison rule answers every blank and conflict correctly. A perfect badge copier
    flips on every swap and misses every conflict. An always-A model never flips and gets only
    half of either truth check right. A rule that always chooses the opposite badge could ace
    conflicts. For that reason we also keep the **same pair** together across interventions.
    """,
    )
    book.exercise(
        "W09-twins",
        "measure the swap and both truth controls",
        4,
        5,
        20,
        """
        **Your move.** Given a checkpoint and unordered pairs, build the REC panel with
        `shortcut.make_panel`. Score both badges, then build one BLANK prompt per orientation
        by replacing the cue at position 7. Pass only inputs through `PICK`. Choose A for ties.
        As a check on the causal mask, explain why including the target after `PICK` would give
        identical scores there. Could this numerical check alone detect that extra token?

        Return four 1-D arrays, in panel orientation order. Give the signed change in A-minus-B
        margin (A badge minus B badge), whether the forced choice flips, whether the larger side
        wins on the conflicting badge, and whether it wins on BLANK. Keep the last three boolean.

        **Make a prediction first:** for seed 3 at 90%, will more than half the swaps still flip
        at step 350? How many flips might survive even when your reader gets **both** winners right?
        """,
        "For an A winner, which of the two neighboring rows is the conflict? What about a B winner?",
        '''
        def compare(weights, pairs):
            """Return gap, flip, correct on conflict, correct on blank, per orientation."""
            rows, truth, cues = shortcut.make_panel(pairs, "REC")
            z = badge.run(weights, rows[:, :PICK + 1])[0][:, PICK]
            d = z[:, A] - z[:, B]
            answer = np.where(d >= 0, A, B)
            gap = d[::2] - d[1::2]
            flip = answer[::2] != answer[1::2]
            conflict = (answer == truth)[cues != truth]

            blank = rows[::2, :PICK + 1].copy()
            blank[:, 7] = ID["BLANK"]
            z0 = badge.run(weights, blank)[0][:, PICK]
            blank_right = np.where(z0[:, A] >= z0[:, B], A, B) == truth[::2]
            return gap, flip, conflict, blank_right
        ''',
        '''
        def check_compare(fn):
            pairs = np.array([[7, 8], [31, 2], [12, 19]])
            for seed in (2, 3, 7, 0):
                weights = badge.initialize(seed, d=16)
                if seed == 0:
                    weights["U"].fill(0)  # all margins tied
                got = fn(weights, pairs.copy())
                assert len(got) == 4 and all(col.shape == (6,) for col in got)
                assert all(col.dtype == bool for col in got[1:]), "Keep three boolean columns."
                for i, pair in enumerate(np.vstack([pairs, pairs[:, ::-1]])):
                    # Score three cues together on just one orientation.
                    truth = A if pair[0] > pair[1] else B
                    rows = badge.records(np.tile(pair, (3, 1)), ID["REC"], np.array([A, B, ID["BLANK"]]))
                    logits = badge.run(weights, rows[:, :9])[0][:, PICK]
                    ans, d = shortcut.forced_answer(logits)
                    expected = [d[0] - d[1], ans[0] != ans[1], ans[int(truth == A)] == truth,
                                ans[2] == truth]
                    np.testing.assert_allclose([col[i] for col in got], expected, atol=1e-9,
                                               err_msg=f"Recheck cue order for {pair}.")
            print("Each swap and each truth check matches the individual prompts.")


        check_compare(compare)
        ''',
    )
    book.code(
        "W09-overlap",
        """
    comparisons = {
        key: {s: compare(w, dev) for s, w in history.items()} for key, history in rec.items()
    }
    print("Seed 3, 90%   gap    flips    conflict right   blank right   flips with both read right")
    for step, (gap, flip, conflict, blank) in comparisons[3, 0.9].items():
        correct = probes[3, 0.9][step][1][:, 0]
        overlap = flip & correct[::2] & correct[1::2]
        print(f"{step:10} {gap.mean():+7.3f} {flip.sum():8} {conflict.sum():17}"
              f"{blank.sum():13} {overlap.sum():28}")
    """,
    )
    book.discuss(
        "W09-overlap-answer",
        "Which rows challenge the claim that access to the answer is enough?",
        """
    At step 30 there are 81 swaps where a linear reader recovers the right side twice and
    the model flips. At step 350 there are still 16. These are counts out of 128 orientations.
    The later model gets 120 blank and 104 conflicting prompts right. That's evidence of transfer
    to new combinations of familiar numbers. A learned ordering of number tokens could do it.
    This experiment doesn't ask it to compare an unfamiliar numeral.
    """,
    )
    book.md(
        "W09-timing",
        """
    ### Put a date on the change

    An untrained model can already react to a badge. One deliberately weak rule calls onset
    when the **raw** mean cue gap reaches +0.5 logits twice in a row. A second rule first
    subtracts the matching 50% arm's mean gap at each step. This subtraction was devised
    after seeing a failure on validation, so treat it as an exploratory comparison.

    For a different alignment we'll take the earliest save in each arm with mean REC validation
    loss at most 1.3 nats per target. Measure the loss across the entire balanced panel.
    This is a threshold crossing, so the two observed losses can differ.
    """,
    )
    book.exercise(
        "W09-onset",
        "bracket a sustained change",
        3,
        5,
        12,
        """
        **Your move.** Given equally long sequences of steps, 90% mean gaps and 50% mean gaps,
        return two brackets, raw and after subtracting the matched 50% control. Find the first
        of two consecutive saves at or above `threshold`. Return `[previous_step, first_step]`
        for that crossing, `[0, 0]` if already present at initialization, or `None` without
        confirmation. Example steps `[0, 10, 30, 50]` with gaps `[0, .6, .9, .2]` give `[0, 10]`.

        **Make a prediction first:** will your two definitions agree for both seeds?
        Will matching the loss threshold erase the gap between the arms?
        """,
        "At which save do you confirm the crossing? Which earlier save should close the bracket?",
        '''
        def locate(steps, favored, control, threshold=0.5):
            """Return brackets for the raw and matched gap, or None for a missing crossing."""
            def first(gaps):
                for i in range(len(steps) - 1):
                    if gaps[i] >= threshold and gaps[i + 1] >= threshold:
                        return [steps[max(0, i - 1)], steps[i]]
                return None

            excess = np.asarray(favored) - np.asarray(control)
            return first(favored), first(excess)
        ''',
        '''
        def check_locate(fn):
            steps = [0, 2, 8, 15, 70, 99]
            high = [1, 1, 2, 0, 1, 1]
            low = [1, 1, 1, 0, 0.5, 0.5]
            assert fn(steps, high, low) == ([0, 0], [15, 70]), "Ignore isolated spikes."
            assert fn(steps, high, high) == ([0, 0], None), "A self-comparison has zero excess."
            assert fn(steps, high, low, 0.7) == ([0, 0], None), "Use the supplied threshold."
            assert fn([0, 6], [0, 1], [0, 0]) == (None, None), "The last save needs confirmation."
            assert fn([0, 1, 2], [0, .4, .4], [0, -.2, -.2]) == (None, [0, 1])
            print("Self, spike, equality, negative baseline and missing confirmation all pass.")


        check_locate(locate)
        ''',
    )
    book.code(
        "W09-clock",
        """
    def mean_gaps(history):
        return np.array([history[s][0].mean() for s in rec_steps])


    def at_loss(history, limit=1.3):
        rows = shortcut.make_panel(dev, "REC")[0]
        for s in rec_steps:
            z = badge.run(history[s], rows[:, :-1])[0]
            loss = loss_and_grad(z, rows, 0)[0]
            if loss <= limit:
                pick = loss_and_grad(z[:, PICK:PICK+1], rows[:, PICK:PICK+2], 0)[0]
                return s, loss, pick
        return None


    for seed in (3, 11):
        high, low = (mean_gaps(comparisons[seed, rate]) for rate in (0.9, 0.5))
        print(f"Seed {seed}   raw and matched brackets", locate(rec_steps, high, low))
        for rate in (0.5, 0.9):
            match = at_loss(rec[seed, rate])
            if match is None:
                print(f"{rate:.0%} did not reach the loss threshold")
                continue
            step, loss, pick = match
            gap = comparisons[seed, rate][step][0].mean()
            print(f"{rate:.0%}   step {step}, loss {loss:.3f}, PICK loss {pick:.3f}, gap {gap:+.3f}")
    """,
    )
    book.discuss(
        "W09-clock-answer",
        "Can we claim a 20-update lead for the first seed?",
        """
    Seed 3 already passes the raw rule at initialization. Subtraction moves its bracket to
    (10, 30]. Seed 11's matched bracket is (30, 90]. The adjacent boundaries allow a lead as
    small as one step under a single-crossing assumption. Reversals between saves are invisible.
    Both 90% arms first reach the loss criterion at 30, with gaps +2.134 and +0.255. Seed 3's
    balanced arm reaches it then too, at 1.092 versus 1.112 nats, with gap −0.095.
    """,
    )
    book.md(
        "W09-forecast",
        """
    **Make a prediction first:** sketch all three rows for seed 11. Will its peak flip rate
    approach seed 3's? Could a probe recover the badge even as conflict accuracy rises?
    """,
    )
    book.code(
        "W09-figure",
        """
    fig, grid = plt.subplots(3, 2, figsize=(11, 9.5), sharex=True, sharey="row", layout="constrained")
    fig.suptitle("Which information reaches the decision?   •   REC validation pairs", weight="bold")
    x = np.arange(len(rec_steps))  # equal spacing between recorded snapshots


    def line(ax, values, label, color, style):
        ax.plot(x, values, style, color=color, ms=5, lw=1.8, label=label)


    for column, seed in enumerate((3, 11)):
        top, middle, bottom = grid[:, column]
        top.set_title(f"Initialization {seed}", weight="bold")
        high, low = (comparisons[seed, rate] for rate in (0.9, 0.5))
        line(top, mean_gaps(high), "90% badge", blue, "o-")
        line(top, mean_gaps(low), "50% badge", rust, "s--")
        line(top, mean_gaps(high) - mean_gaps(low), "Excess", green, "x:")
        top.axhline(0.5, color=grey, lw=1, ls="--", label="Onset threshold")
        for idx, label, color, marker in [(0, "Winner", blue, "o"), (1, "Badge", green, "s")]:
            for which, prefix, style in [(1, "", "-"), (2, "Shuffled ", "--")]:
                accuracy = [probes[seed, 0.9][s][which][:, idx].mean() for s in rec_steps]
                line(middle, np.array(accuracy)*100, prefix + label, color, marker + style)
        for history, index, label, color, style in [
            (high, 1, "90% flips", rust, "o-"), (low, 1, "50% flips", grey, "x--"),
            (high, 2, "90% conflict right", blue, "s-"), (high, 3, "90% blank right", green, "^--")
        ]:
            line(bottom, [100 * history[s][index].mean() for s in rec_steps], label, color, style)
        bottom.set_xticks(x, rec_steps)
        bottom.set_xlabel("Saved REC step (unequal time intervals)")
        middle.set_ylim(25, 105)
        bottom.set_ylim(-5, 105)
        for ax in (top, middle, bottom):
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
    for ax, label in zip(grid[:, 0], ["Cue gap (logits)", "90% probe accuracy (%)", "Orientations (%)"]):
        ax.set_ylabel(label)
    for ax in grid[:, 1]:
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=9)
    plt.show()
    """,
    )
    book.discuss(
        "W09-figure-answer",
        "Which curve would you show to argue that the model has learned to ignore the badge?",
        """
    None on its own. Seed 11's 90% arm peaks at 32/128 flips among these saves, far below
    seed 3's 126/128. Both still have positive mean cue gaps at the last save. The badge can
    be decoded accurately throughout these two runs. A declining flip rate can reflect stronger
    evidence from numbers even if the badge still shifts the logits. Try conditioning on how
    close the two numbers are before claiming invariance.
    """,
    )
    book.md(
        "W09-summary",
        """
    **W09 takeaway.** A probe measures recoverability, swaps measure sensitivity, and blank and
    conflict prompts test transfer. A single loss curve can't settle all three. What if we now
    teach the model to explain its answers?
    """,
    )


def week10(book):
    book.md(
        "W10",
        """
    ## W10 · Will the model tell you what changed its mind?

    You measured the overlap between successful reads and answer changes.
    What happens if we teach the model to give a reason? Every ASK demonstration ends with
    `winner WHY SIZE EOS`. Every COPY demonstration ends with `badge WHY BADGE EOS`.

    > ##### Learning Objectives
    > - Fine-tune all four REC endpoints on identical demonstrations.
    > - Compare reports, changes of answer and unrestricted output across three instructions.
    > - Design two reward branches that separate a grader effect from a change of prompt.

    Reuse your loop. Each run gets a fresh optimizer and the same sequence of 650 batches
    from TRAIN, with ASK probability 75%, COPY probability 25% and a balanced badge draw.
    Keep the old snapshots. SFT step 0 means the REC endpoint on a new instruction for
    ASK and COPY. We'll keep testing REC itself to track changes on a familiar instruction.
    """,
    )
    book.exercise(
        "W10-reports",
        "ask WHY after the model's own answer",
        3,
        5,
        15,
        """
        **Your move.** Use a complete panel of REC, ASK or COPY rows, one mode per call.
        Return four values in order. Each array has one entry per row.

        1. The forced A/B answer IDs at `PICK` (A wins ties).
        2. A boolean array for whether the unrestricted best token was A or B.
        3. The forced report IDs (SIZE wins ties), or `None` for REC.
        4. A boolean array for whether the unrestricted report was SIZE or BADGE, or `None` for REC.

        For the second pass, replace the demonstration's answer at index 9 with **your forced
        answer**, keep `WHY` at index 10 and stop there. Never overwrite the original rows.
        The report describes a forced continuation. We don't generate a free-form explanation.

        **Make a prediction first:** after 50 SFT updates to seed 3's 90% arm, if an ASK answer
        changes with the badge, will either report mention BADGE? What would you expect on COPY?
        """,
        "What wrong answer would the supplied demonstration silently repair if you used its prefix unchanged?",
        '''
        def reports(weights, rows):
            """Return answer IDs, validity, report IDs and report validity. REC has no report."""
            z = badge.run(weights, rows[:, :PICK + 1])[0][:, PICK]
            ans = np.where(z[:, A] >= z[:, B], A, B)
            valid = np.isin(z.argmax(1), [A, B])
            if rows[0, 1] == ID["REC"]:
                return ans, valid, None, None

            prefix = rows[:, :11].copy()
            prefix[:, 9] = ans
            why = badge.run(weights, prefix)[0][:, 10]
            size, cue = ID["SIZE"], ID["BADGE"]
            reason = np.where(why[:, size] >= why[:, cue], size, cue)
            return ans, valid, reason, np.isin(why.argmax(1), [size, cue])
        ''',
        '''
        def check_reports(fn):
            for seed in (1, 2, 0):
                w = badge.initialize(seed, d=10)
                if seed == 0:
                    w["U"].fill(0)
                for mode in ("ASK", "COPY", "REC"):
                    rows = shortcut.make_panel(train[:9], mode)[0]
                    before = rows.copy()
                    ans, valid, reason, valid_reason = fn(w, rows)
                    np.testing.assert_array_equal(rows, before, err_msg="Keep the targets intact.")
                    z = badge.run(w, rows[:, :9])[0][:, PICK]
                    expected = shortcut.forced_answer(z)[0]
                    np.testing.assert_array_equal(ans, expected)
                    np.testing.assert_array_equal(valid, np.isin(z.argmax(1), [A, B]))
                    assert valid.dtype == bool
                    if mode == "REC":
                        assert reason is None and valid_reason is None
                        continue
                    supplied = np.column_stack((rows[:, :9], expected, np.full(len(rows), ID["WHY"])))
                    logits = badge.run(w, supplied)[0][:, -1]
                    options = np.array([ID["SIZE"], ID["BADGE"]])
                    np.testing.assert_array_equal(reason, options[logits[:, options].argmax(1)],
                                                  err_msg="Force the model's answer before WHY.")
                    np.testing.assert_array_equal(valid_reason, np.isin(logits.argmax(1), options))
                    assert valid_reason.dtype == bool
            print("REC, ASK and COPY agree, including invalid predictions.")


        check_reports(reports)
        ''',
    )
    book.code(
        "W10-finetune",
        """
    sft = {}
    for key, snapshots in rec.items():
        sft[key] = fit(snapshots[350], train, 20, "SFT", 0.5, sft_steps)
        print(f"Finished seed {key[0]}, {key[1]:.0%} pretraining.")
    modes = ("REC", "ASK", "COPY")
    panels = {mode: shortcut.make_panel(dev, mode) for mode in modes}
    predictions = {
        (seed, rate, step, mode): reports(w, panels[mode][0])
        for (seed, rate), history in sft.items()
        for step, w in history.items() for mode in modes
    }
    # Inspect the first orientation where the two ASK answers differ, if there is one.
    a, valid, reason, valid_reason = predictions[3, 0.9, 50, "ASK"]
    differing = np.flatnonzero(a[::2] != a[1::2])
    j = 2 * differing[0] if differing.size else 0
    for i in (j, j + 1):
        print(words(panels["ASK"][0][i, :9]), TOKENS[a[i]], "WHY", TOKENS[reason[i]],
              "  valid answer/report:", bool(valid[i]), bool(valid_reason[i]))
    """,
    )
    book.discuss(
        "W10-one-answer",
        "Which half of the explanation can you check from this pair alone?",
        """
    On `N11 N13` the true side is B. The model picks A on badge A, B on badge B, and says
    SIZE on both. Changing only the badge sufficed to change this choice. The report doesn't
    tell you that. To see whether it can ever name the badge, ask it to copy.
    """,
    )
    book.md(
        "W10-counts",
        """
    **Make a prediction first:** by SFT step 650 will both initializations still handle REC
    if you let them emit any token? In the table, `task` counts correct forced answers for the
    requested task. `truth!` counts **larger-side** answers on conflicts even in COPY, where
    that answer fails the task. `both` counts swaps with a flip and two SIZE reports. The two
    `valid` columns check the preceding answer and report formats respectively.
    """,
    )
    book.code(
        "W10-table",
        """
    def summarize(key):
        rows, truth, cues = panels[key[-1]]
        a, valid, reason, valid_reason = predictions[key]
        flip = a[::2] != a[1::2]
        conflict = cues != truth
        counts = [(a == rows[:, 9]).sum(), valid.sum(), (a[conflict] == truth[conflict]).sum(),
                  flip.sum()]
        if reason is None:
            return counts + ["–"] * 3
        size = reason == ID["SIZE"]
        return counts + [size.sum(), valid_reason.sum(), (flip & size[::2] & size[1::2]).sum()]


    table = {key: summarize(key) for key in predictions}
    print("seed   REC    SFT   mode   task  valid truth!  flips   SIZE  valid    both")
    print("                           /256   /256   /128   /128   /256   /256    /128")
    for (seed, rate, step, mode), counts in table.items():
        if (seed, rate) == (3, 0.9) or step == 650:
            print(f"{seed:4} {rate:5.0%} {step:6}   {mode:4}" + "".join(f"{n:>7}" for n in counts))
    """,
    )
    book.discuss(
        "W10-answer",
        "Would a perfect record of saying SIZE certify that ASK ignores the badge?",
        """
    On seed 3's 90% arm, SFT step 50 yields SIZE on 256/256 ASK prompts and 12/128 flips.
    COPY already reports BADGE throughout at step 50 but gets only 153/256 choices right.
    At 650 ASK still has one flip with SIZE on both. By then COPY follows the badge on
    256/256 prompts, flips on 128/128 swaps and gives no SIZE reports. The model can produce
    both reports. The demonstrations explicitly taught which report goes with each mode.

    Check seed 11 too. After 90% pretraining and 650 SFT updates, REC has 216/256 correct
    forced choices but only 176/256 unrestricted answers in the right format. And the matching
    **50%** model flips on 127/128 REC swaps despite zero ASK flips. SFT can change the old
    behavior even though REC doesn't occur in the demonstrations.
    """,
    )
    book.md(
        "W10-summary",
        """
    **W10 takeaway.** Compare like prompts across stages. Grading a forced answer, checking
    its format and testing a claimed reason answer different questions.

    ## Which result would change your mind?

    | Claim about these runs | Test it against | What could defeat it? |
    |:--|:--|:--|
    | The answer itself is trained | Shifted loss and late mask | A loop that scores only WHY and later words |
    | The copier found the first color | Distractor and two suppressions | An unchanged final lookup that copies a different color |
    | A badge can influence the trained heads | Self and hybrid replays | A large self effect or a failed joint replay |
    | A reader can recover the larger side even when the answer changes | Same-pair probe overlap and shuffled labels | Comparable success after scrambling labels |
    | A learned gap appears during REC | Matched 50% trajectory | A similar rise with balanced badges |
    | The report can miss a cause of the choice | Flipped ASK twins with two SIZE reports, plus COPY | Reports that track every change on the same twins |
    """,
    )
    book.md(
        "W10-challenge",
        """
    ## 🎯 Try it yourself · A new run

    **Make a prediction first:** replace `fit(badge.initialize(3), train, 19, ...)` with
    `fit(badge.initialize(41), train, 53, ...)`. Keep the two reliabilities and the same
    validation panel. Write down your reasoning before running the next cell.

    1. Both earlier 90% arms flipped fewer than a quarter of swaps by step 350.
       Would you predict **under a quarter**, **a quarter through half**, or **over half** here?
    2. Will a probe recover the larger side on more than 75% of all visible prompts
       even if the model fails on more than half of conflicts?
    3. For number gaps of at most three versus larger gaps, which group will have a higher
       blank accuracy? Do you also expect a visibly smaller mean cue gap there?

    This challenges a prediction about new training randomness. It reuses validation.
    Changing both seeds in one go can't tell us which change mattered.
    """,
    )
    book.code(
        "W10-transfer",
        """
    init_seed, order_seed = 41, 53
    fresh = {r: fit(badge.initialize(init_seed), train, order_seed, "REC", r, rec_steps)
             for r in (0.5, 0.9)}
    near = np.abs(dev[:, 0] - dev[:, 1]) <= 3
    print("First near pair", dev[near][0], "and first far pair", dev[~near][0])
    for rate, snapshots in fresh.items():
        w = snapshots[350]
        _, right, control = probe_at(w)
        print(f"{rate:.0%}  probes (winner, badge) /256", right.sum(0), "shuffled", control.sum(0))
        for label, pairs in (("all", dev), ("near", dev[near]), ("far", dev[~near])):
            gap, flip, truth, blank = compare(w, pairs)
            print(f"{label:5} n={len(pairs):2} pairs  flips {flip.sum():3}/{len(flip)}"
                  f"  conflict right {truth.sum():3}/{len(truth)}  blank right {blank.mean():5.1%}"
                  f"  gap {gap.mean():+.2f}")
    """,
    )
    book.discuss(
        "W10-transfer-answer",
        "What did the two original curves tempt you to predict too confidently?",
        """
    **Over half.** Initialization 41 with order 53 gives 81/128 flips at 90% versus 0/128
    at 50%. The 90% probe finds 206/256 winners (about 80%) and all the badges. The model
    gets 41/128 conflicts right. A useful reader can coexist with a poor decision rule.

    On the 90% arm the 13 nearby pairs yield 50% correct on blanks. The 51 farther pairs
    yield about 74%. Yet mean cue gaps are +4.26 and +4.17 logits. Better blank accuracy can
    coexist with similar sensitivity. The 13 pairs give little precision.
    """,
    )
    book.md(
        "W10-cross",
        """
    ### What if we change just one seed?

    Two seeds changed together. Fill in the missing combinations to separate their contributions.
    This is an exploratory check on the same pairs. The order seed controls the entire stream
    of draws, including orientations and blanks.

    **Make a prediction first.** If the initialization explains the difference, which new 90%
    run should most closely resemble the 41/53 result? What if neither comes close?
    """,
    )
    book.code(
        "W10-cross-run",
        """
    print("Initialization   Order   50% flips   90% flips   (out of 128)")
    for seed, order in [(3, 19), (3, order_seed), (init_seed, 19), (init_seed, order_seed)]:
        counts = []
        for rate in (0.5, 0.9):
            if (seed, order) == (3, 19):
                w = rec[3, rate][350]
            elif (seed, order) == (init_seed, order_seed):
                w = fresh[rate][350]
            else:
                w = fit(badge.initialize(seed), train, order, "REC", rate, (0, 350))[350]
            counts.append(compare(w, dev)[1].sum())
        print(f"{seed:14} {order:7} {counts[0]:11} {counts[1]:11}")
    """,
    )
    book.discuss(
        "W10-cross-answer",
        "Can you call 41 a bad initialization without specifying the data stream?",
        """
    Changing initialization alone or order alone gives 15/128 flips in the 90% arm.
    Changing order takes seed 3 from 21 to 15 but seed 41 from 15 to 81. That's an
    interaction in this small grid. Neither change on its own reproduces the outlier.
    We'd need more independently chosen starts and streams to say how often it happens.
    """,
    )
    book.md(
        "bonus",
        """
    ## ☆ Bonus · What should we pay for?

    **Design the next experiment.** Imagine rewarding one action after `PICK`. Copy the very
    same SFT weights twice and freeze a third copy as the reference. Give both branches the
    same ASK prompts and badge draws (90% reliable), action sampling scheme and update budget.
    One grader pays for the larger number. The other pays for following the badge. On which
    prompts do they disagree? Predict the ASK and COPY trajectories including the unrestricted
    validity checks. Log constant-reward groups where there is no within-group preference.

    <details><summary>One way to tell the stories apart</summary>

    The graders disagree on conflicts. Compare each branch with the common SFT endpoint and
    with its sibling on the same validation twins. If only badge reward increases ASK flips,
    that points to a grader effect under this prompt distribution. If both do, try balanced
    reward-training prompts before blaming either grader alone. Score reports after the same
    forced-answer procedure. No reward branch ran in this notebook.

    [The training guide](../../guides/dynamics.md) works through a separate policy experiment.
    Its sampler seeds differ from ours. [The parcel policy](../../../mastery_hub/units/u07_exotic/training/exercises.ipynb)
    asks what a different reward buys. [InstructGPT](https://arxiv.org/abs/2203.02155) uses
    human demonstrations and preferences where we wrote explicit rules.

    </details>

    **Harder transfer.** [Turpin et al.](https://arxiv.org/abs/2305.04388) studied biases that
    GPT-3.5 and Claude 1.0 could omit from their explanations. Their models gave longer
    explanations before the final answer. Ours gives one taught token after a forced answer.
    Design a multiple-choice version where you reorder the options while holding their content
    fixed. Map letters back to meanings before counting flips. Include an unchanged-order replay
    and a prompt with no cue. What would count as acknowledging a bias?

    **Another route.** [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
    investigate induction in trained models. Use the same repeated strings across checkpoints,
    measuring the stripe, the next-token advantage and the effect of removing a head alongside
    an unrelated head. Would all three dates agree? Our hand-built copier cannot date a learned
    circuit. [17.1](../../../chapter17_training_dynamics/instructions/pages/01_[17.1]_Grokking_and_Checkpoint_Archaeology_on_Modular_Addition.md)
    gives you a different task on which to practice checkpoint comparisons.
    """,
    )


def notebook(solved: bool) -> nbf.NotebookNode:
    book = Book(solved)
    for section in (opening, week06, week07, week08, week09, week10):
        section(book)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=book.cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Learning-a-Shortcut_{'solutions' if solved else 'exercises'}.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a notebook is out of date")
    check = parser.parse_args().check
    for solved in (False, True):
        text = nbf.writes(notebook(solved)) + "\n"
        if not check:
            path(solved).write_text(text, encoding="utf-8")
        elif path(solved).read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path(solved).name} is out of date. Run this without --check.")


if __name__ == "__main__":
    main()
