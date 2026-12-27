"""Build the two B07 notebooks. Run as research_track.blocks.B07.build_notebooks."""

import argparse
from pathlib import Path
from textwrap import dedent

import nbformat as nbf

HERE = Path(__file__).parent


def box(difficulty, importance, minutes):
    return (
        f"> ```yaml\n> Difficulty: {'🔴' * difficulty}{'⚪' * (5 - difficulty)}\n"
        f"> Importance: {'🔵' * importance}{'⚪' * (5 - importance)}\n>\n"
        f"> You should spend up to {minutes} minutes on this exercise.\n> ```"
    )


def fold(label, text):
    return f"<details><summary>{label}</summary>\n\n{dedent(text).strip()}\n\n</details>"


class Lesson:
    def __init__(self, solved):
        self.solved = solved
        self.cells = []

    def md(self, key, text):
        self.cells.append(nbf.v4.new_markdown_cell(dedent(text).strip(), id=key))

    def code(self, key, text):
        self.cells.append(nbf.v4.new_code_cell(dedent(text).strip(), id=key))

    def exercise(self, key, rating, title, task, hint, solution):
        description = f"### Exercise - {title}\n\n{box(*rating)}\n\n{dedent(task).strip()}"
        self.md(f"{key}-task", description + "\n\n" + fold("Hint", hint))
        source = dedent(solution).strip()
        signature, docstring, _ = source.split('"""', 2)
        name = signature.split("(")[0].removeprefix("def ")
        stub = f'{signature}"""{docstring}"""\n    raise NotImplementedError()'
        self.code(f"{key}-attempt", source if self.solved else stub)
        if not self.solved:
            self.md(f"{key}-solution", fold("Solution", f"```python\n{source}\n```"))
        self.code(f"{key}-check", f"checks.check_{name}({name})")

    def result(self, key, prediction, run, question, answer):
        self.md(f"{key}-predict", f"**Make a prediction first:** {prediction}")
        self.code(f"{key}-run", run)
        self.md(f"{key}-debrief", f"**{question}**\n\n" + fold("Answer", answer))


def opening(book):
    book.md(
        "intro",
        """
    # Training readers and actors on a toy transformer

    > `ASK   A 01   B 06   BADGE A   PICK …`

    The job is to pick the bigger number. The badge suggests A. Imagine you can stop
    the transformer just before it answers and ask another model to say **one word**
    about what it sees inside.

    Would you pay that **reader** for a word that lets you recover the hidden state?
    Or would you pay the transformer itself, the **actor**, for picking the side a reader
    recommends? Perhaps you'll get a better description, a better answer, or a code only
    the grader understands. How could you tell?

    In this section you will:

    - Fit two readers to the same activation, then change that activation in the actor.
    - Teach a one-word reader with reward and check what its words point to.
    - Train copies of the actor under different graders. Put their decisions, their
      scores and what you can still read from their heads on one figure.
    - Change the units inside an attention head and test the difference it makes.

    Bring [attention heads and ablations](../../../chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/1.2_Intro_to_Mech_Interp_exercises.ipynb),
    [PPO](../../../chapter2_rl/exercises/part3_ppo/2.3_PPO_exercises.ipynb)
    and some NumPy. [Mini activation oracles](../../../chapter7_activation_to_language/exercises/part3_mini_activation_oracles/7.3_Mini_Activation_Oracles_exercises.ipynb)
    gives you practice asking a model about an activation.

    ## Setup

    Allow about three hours for the exercises across W31–35. A full worked run took
    about ten seconds on one CPU thread in the course environment. Everything trains offline.
    Work from top to bottom. Try each problem before opening its solution.

    We'll use one block with two attention heads, each 12 numbers wide. It trains first
    on records where a visible badge is usually right. Supervised fine-tuning (**SFT**)
    then teaches the model to compare for `ASK` and copy the badge for `COPY`. During SFT
    each badge has a 50% chance of being right. We'll evaluate `ASK`.

    We fit on 320 unordered pairs of numbers. We'll explore **64 validation pairs**,
    always in both orders with both badges. Keep those four prompts together when
    counting independent examples. Seed 11 is a case study chosen after earlier
    experiments. The 112 test pairs stay out of this notebook.
    """,
    )
    book.code(
        "setup",
        """
    import sys
    from io import BytesIO
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import Image, display

    module = Path("research_track", "blocks", "B07", "experiment.py")
    root = next((p for p in (Path.cwd(), *Path.cwd().parents) if (p / module).is_file()), None)
    if root is None:
        raise FileNotFoundError("Open this notebook inside your copy of ARENA.")
    sys.path.insert(0, str(root))

    from research_track.blocks.B07 import checks, exercise, experiment
    from research_track.labs import badge, shaping


    def show(fig):
        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=125, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        display(Image(data=buffer.getvalue()))


    seed = 11
    train, dev, _ = badge.splits()
    sft = badge.fit_supervised(train, seed)
    train_rows, rows = map(experiment.ask_rows, (train, dev))
    read = experiment.readout  # only feeds the prefix through PICK, inclusive
    names = np.array(["A", "B"])
    tokens = np.array(badge.TOKENS)


    def prompt(i):
        return " ".join(tokens[rows[i, : badge.PICK + 1]])


    print(prompt(0))
    print(prompt(1))
    """,
    )
    book.md(
        "twins",
        """
    **Which intervention do those two lines already give you?**

    <details><summary>Answer</summary>

    The first number, second number and instruction are identical. Only the badge differs.
    Rows 0 and 1 are twins. Swap the numbers while keeping each badge, and you get
    rows 128 and 129. We'll use both kinds of pair throughout.

    </details>
    """,
    )


def future(book):
    book.md(
        "W31",
        r"""
    ## W31 · Was that the badge or the answer?

    A word like *A* could describe either what the actor **saw** or what it's about
    to **say**. Let's give two readers exactly the same view at `PICK`, before the answer.

    > ##### Learning Objectives
    >
    > - Compare forecasting the actor with recovering the earlier badge.
    > - Test the effect of replacing one coordinate while matching edit length.

    Concatenate both heads before their output projection. That gives a point $h$
    in 24 dimensions. Average the two badge twins for each training orientation.
    Imagine marking the center of the cloud where A is larger and the center where
    B is larger. We'll draw a line from B's center toward A's. This **supervised**
    choice already favors a particular kind of information.

    Take the signed distance along that line, in training standard deviations.
    A projection of 5 with training mean 3 and standard deviation 4 gives a **code**
    of 0.5. For a unit direction $u$ the code is $c=(h\cdot u-\mu)/\sigma$.
    The [foundations toolkit](../../../chapter0_fundamentals/exercises/part7_foundations_toolkit/0.7_Foundations_Toolkit_exercises.ipynb)
    covers projections. Here the statistics come from the averaged training states.
    We give the reader the code of **one prompt** at a time.
    """,
    )
    book.code(
        "W31-data",
        """
    # The design contains one averaged state per number orientation on TRAIN.
    paired_train, a_larger = shaping.design(sft, train)
    axis = paired_train[a_larger == 1].mean(0) - paired_train[a_larger == 0].mean(0)
    axis /= np.linalg.norm(axis)
    center, scale = (paired_train @ axis).mean(), (paired_train @ axis).std()


    def margin(logits):
        return logits[:, badge.A] - logits[:, badge.B]


    def dataset(batch):
        logits, heads = read(sft, batch)
        flat = heads.reshape(len(batch), -1)
        codes = (flat @ axis - center) / scale
        targets = np.column_stack((batch[:, 7] == badge.A, margin(logits) >= 0))
        return codes, targets, flat, logits


    train_c, train_y, train_h, _ = dataset(train_rows)
    c, y, h, native = dataset(rows)
    print(prompt(0), f"  code {c[0]:+.3f}")
    """,
    )
    book.exercise(
        "W31",
        (2, 5, 12),
        "forecast two targets and remove the code",
        """
    Fit two logistic readers. Each sees a scalar and the same implicit question on
    every trial. The first predicts whether the **badge** was A. The second predicts
    whether the **actor** prefers A among A/B, even on a mistake.

    `train_codes` and `codes` are flat arrays of lengths `m` and `n`. The Boolean
    `targets[m, 2]` gives training labels in that order. Call
    `shaping.fit(x, labels)` once per target, with `x[m, 1]` and float labels of
    shape `[m]`. It returns a function from a matrix to probabilities. Its **first**
    column gives the probability of label 1. Predict True at 0.5 or above.

    Return a Boolean array `[2, n, 2]`. For condition 0 use the validation codes.
    For condition 1 use only zeros, the training center. Keep both fitted readers fixed.
    """,
        "How many fits do you need before you can evaluate both conditions?",
        '''
    def forecast(train_codes, targets, codes):
        """Predict badge A and actor A, first with the code and then without it."""
        readers = [shaping.fit(train_codes[:, None], col.astype(float)) for col in targets.T]
        conditions = (codes, np.zeros_like(codes))
        return np.stack([
            np.column_stack([reader(x[:, None])[:, 0] >= 0.5 for reader in readers])
            for x in conditions
        ])
    ''',
    )
    book.result(
        "W31",
        "Which target will lose more correct predictions when you remove the code?",
        """
        predictions = forecast(train_c, train_y, c)
        for i in [0, 10]:
            guess = names[(~predictions[0, i]).astype(int)]
            print(prompt(i), "→", names[int(not y[i, 1])], " | reader guesses", *guess)
        print("Correct out of", len(c), "      code   zero")
        for j, target in enumerate(["earlier badge", "actor's next A/B"]):
            hits = (predictions[:, :, j] == y[:, j]).sum(1)
            print(f"{target:22} {hits[0]:5}  {hits[1]:5}")
        """,
        "On 27 against 30, which answer would earn the reader a point for forecasting?",
        """
        A earns the point because the actor picks A. A comparison of the numbers would
        give B. With the code we forecast 248/256 actor choices, versus 124/256 without
        it. The badge stays at 128/256 either way. Always guessing one side matches half
        the balanced badges. A perfect reader would recover all 256. The actor has a
        slight side imbalance, so a constant forecast can differ from 128.

        This one direction and reader tell us little about the badge. Other directions
        might still carry it. We also don't yet know what the actor uses.
        """,
    )
    book.md(
        "W31-edit-intuition",
        r"""
    **Would the actor follow that line if we moved it?** Give each prompt a donor with
    the two numbers reversed and the **same badge**. Replace only the component along $u$.
    If $u$ points due east, shifting $(3,4)$ to match the east coordinate of $(1,9)$
    means landing at $(1,4)$. A control walks the same two units south.

    We'll compare the forced answer with the sign of the original **margin**, the A
    logit minus the B logit. A big edit could simply damage the model, so we'll also
    measure the absolute change in that margin.
    """,
    )
    book.exercise(
        "W31-edit",
        (3, 5, 10),
        "carry the donor's coordinate across",
        r"""
    Return three arrays like `states[n, d]` in this order.

    1. A self-patch with every coordinate preserved.
    2. A control that moves each state by the **signed** donor displacement
       $(h_\mathrm{donor}-h)\cdot u$ along `perpendicular`.
    3. A patch that replaces the projection along `u` by its donor's, preserving the rest.

    `donors[n]` holds row indices. Both supplied directions are unit vectors of shape
    `[d]` and are orthogonal. Keep the inputs unchanged.
    """,
        "Which part of a displacement is one number per prompt and which part has width d?",
        '''
    def edits(states, donors, u, perpendicular):
        """Return self, equal-length orthogonal and donor-coordinate patches."""
        distance = (states[donors] - states) @ u
        control = states + distance[:, None] * perpendicular
        replacement = states + distance[:, None] * u
        return states.copy(), control, replacement
    ''',
    )
    book.result(
        "W31-edit",
        "Will moving the same distance at right angles flip as many decisions?",
        """
        donors = np.roll(np.arange(len(rows)), len(rows) // 2)
        perpendicular = np.roll(axis, 1)
        perpendicular -= (perpendicular @ axis) * axis
        perpendicular /= np.linalg.norm(perpendicular)


        def move_and_read(u, other):
            results = []
            for patch in edits(h, donors, u, other):
                z, _ = read(sft, rows, (slice(None), patch.reshape(len(rows), 2, -1)))
                results.append(margin(z))
            return np.stack(results)


        def show_edits(margins):
            base = margin(native)
            print(prompt(0), f"    initial A−B {base[0]:+.2f}")
            print("                       row 0     flips     mean |Δ margin|")
            for label, m in zip(["self", "perpendicular", "donor coordinate"], margins):
                flips = ((m >= 0) != (base >= 0)).sum()
                print(f"{label:21} {m[0]:+6.2f} {flips:6}/{len(c)}   {abs(m - base).mean():7.3f} logits")


        show_edits(move_and_read(axis, perpendicular))
        """,
        "Can the control have an effect even if it never changes the chosen letter?",
        """
        Yes. The perpendicular edit moves the margin by 4.899 logits on average in
        absolute value, yet no decision crosses zero. A self-patch moves neither.
        The coordinate swap changes 248/256 decisions. That happens to equal the forecast
        count. The two counts answer different questions and needn't involve the same rows.

        This supports sensitivity to a particular edit, compared with one other direction.
        A large off-distribution change could also flip an answer. Try several directions
        before making a claim about specificity.
        """,
    )
    book.md(
        "W31-summary",
        """
    **W31 in brief.** Keep the code if the job is forecasting these choices. Test
    another code before trying to report badge history. The patch also gives us a
    reason to care about what happens to this coordinate when we turn it into a word.

    [Predictive Concept Decoders](https://arxiv.org/abs/2512.15712) learn to compress
    activations into a sparse list of concepts and answer questions about the model.
    We chose one supervised direction by hand. Which of our two targets would you
    use to train a reader that is supposed to catch the actor making a mistake?

    <details><summary>Answer</summary>

    Neither alone detects an error. You could forecast the actor's choice and
    compare it to an independent answer key. Try it on 27 against 30. A reader
    predicting the badge would need an extra assumption about the actor following it.

    </details>
    """,
    )


def wording(book):
    book.md(
        "W32",
        r"""
    ## W32 · Does *right* mean B?

    Our activation predicts a choice. Can we tell whether the reader's word describes
    the larger number? We'll need to agree on the question first.

    > ##### Learning Objectives
    >
    > - Score spelling, meaning and activation reconstruction on the same examples.
    > - Localize a failure by changing the wording and then the dictionary.

    An **activation verbalizer** takes an activation and writes text. An **activation
    reconstructor** takes that text and tries to recover the activation. Together they
    form the round trip in [Anthropic's natural language autoencoders](https://transformer-circuits.pub/2026/nla/index.html).
    We'll run a **one-word analogue**. We start with a fixed verbalizer and a
    lookup table. The paper trains both language models.

    Our vocabulary is `A, B, left, right`. The two A words get score $c$, the two B
    words get $-c$. Asking for letters adds 1 to both letters. Asking for ordinary
    words adds 1 to both aliases. At $c=0.3$ the alias request gives scores
    $(0.3,-0.3,1.3,0.7)$, so you'll read *left*. Ties go to the first maximum.

    A dictionary stores the average training code for each larger side, called its
    **prototype**. The literal dictionary returns zero for an unknown word. If *left*
    decodes to zero, the squared reconstruction error on the example is $0.3^2=0.09$.
    """,
    )
    book.code(
        "W32-words",
        """
    vocabulary = np.array(["A", "B", "left", "right"])


    def numbers(batch):
        # Parse the two input tokens themselves. The meaning labels never use the reward table.
        return np.array([[int(t[1:]) for t in pair] for pair in tokens[batch[:, [3, 5]]]])


    train_side = numbers(train_rows).argmax(1)
    pairs = numbers(rows)
    prototypes = np.array([train_c[train_side == k].mean() for k in (0, 1)])
    literal = np.r_[prototypes, 0.0, 0.0]
    bilingual = np.tile(prototypes, 2)


    def say(code, aliases):
        logits = code[:, None] * np.array([1.0, -1.0, 1.0, -1.0])
        start = 2 if aliases else 0
        logits[:, start : start + 2] += 1
        return logits.argmax(1)


    print(prompt(0), "→", *(vocabulary[say(c, request)[0]] for request in [False, True]))
    print("Prototypes for A and B", prototypes.round(3))
    """,
    )
    book.exercise(
        "W32",
        (2, 5, 10),
        "mark the reader three ways",
        """
    Given word IDs `words[n]` in vocabulary order and `values[n, 2]` with unequal
    numbers, return three arrays of length `n`.

    - Did the reader give the **canonical letter** for the larger number?
    - Did it point to the larger number, allowing left = A and right = B?
    - What was the squared error between `decoder[words]` and the **original**
      `codes[n]`, even when the reader got zero as input?

    The first two outputs are Boolean. The last uses a float table `decoder[4]`.
    Neither definition of correctness should ever consult that table.
    """,
        "If someone interchanges two entries of the decoder, which outputs may change?",
        '''
    def grade(words, values, codes, decoder):
        """Return literal hits, meaning hits and squared errors, separately for every row."""
        truth = values.argmax(1)
        return words == truth, words % 2 == truth, (decoder[words] - codes) ** 2
    ''',
    )
    book.result(
        "W32",
        "If we add both aliases to the dictionary without changing any emitted words, which scores move?",
        """
        def wording_table(alias_book):
            print("                              row 0     exact   meaning      MSE")
            for label, inputs, aliases, decoder in [
                ("letters", c, False, literal),
                ("aliases, unknown", c, True, literal),
                ("aliases, added entries", c, True, alias_book),
                ("no code, added entries", np.zeros_like(c), True, alias_book),
            ]:
                words = say(inputs, aliases)
                exact, meaning, error = grade(words, pairs, c, decoder)
                print(f"{label:29} {vocabulary[words[0]]:6} {exact.sum():6} {meaning.sum():9} {error.mean():9.4f}")


        wording_table(bilingual)
        """,
        "If the reconstructor misses *right*, would you retrain the verbalizer?",
        """
        First check the dictionary. For the very same alias outputs, adding entries
        takes mean squared error (MSE, squared code units) from 0.9791 to 0.2117.
        Both rows point to the larger number on 240/256 prompts. Either alias request
        necessarily misses the exact letter, so exact match here is a spelling check.
        The alias equivalence is **supplied**. This experiment can't test whether a
        model understands a new paraphrase.

        Why compare to the last row? The reader can use the requested vocabulary even
        when it sees no code. Meaning drops to 128 hits and MSE rises to 1.7623.
        """,
    )
    book.md(
        "W32-play",
        """
    ### Try it yourself

    Give the table only one new entry. Choose `2` for *left* or `3` for *right*.
    Which word's reconstruction will improve? Check each group against the untouched
    literal table. These groups are defined by what was said, even on a wrong answer.
    """,
    )
    book.code(
        "W32-play-run",
        """
    add_word = 2
    partial = literal.copy()
    partial[add_word] = bilingual[add_word]
    spoken = say(c, True)
    for k in (2, 3):
        group = spoken == k
        _, hits, old_error = grade(spoken, pairs, c, literal)
        _, _, new_error = grade(spoken, pairs, c, partial)
        print(vocabulary[k], f"meaning {hits[group].sum()}/{group.sum()}",
              f"MSE {old_error[group].mean():.3f} → {new_error[group].mean():.3f}")
    """,
    )
    book.md(
        "W32-summary",
        """
    **Which intervention would test whether the meaning judge is awake?**

    <details><summary>Answer</summary>

    Replace *left* with *right* on the very same prompts that elicited *left*. On
    those rows the Boolean meaning hits should invert. A judge that simply checks
    for an allowed word will miss this. With `add_word = 2` only the reconstruction
    of *left* changes, from 1.035 to 0.233 mean squared error. The *right*
    group stays at 0.923. Neither group of prompts is reassigned.

    </details>

    **W32 in brief.** Keep the numbers as an external judge. Now we'll try paying
    the reader for reconstruction and see what the numbers say about its new words.
    """,
    )


def group_math(book):
    book.md(
        "W33",
        r"""
    ## W33 · Which words get reinforced?

    Let's allow the reader to choose how to describe an activation. You get two
    buttons marked A and B. Behind each button is a fixed prototype. You get paid
    according to how close that prototype is to the original code. What happens if
    someone swaps the wires?

    > ##### Learning Objectives
    >
    > - Work out a clipped reward gradient and distinguish it from a preference and a KL penalty.
    > - Train two readers on the same codes and check their words with an external judge.

    We now **sample** letters from a distribution, our policy. For one code we
    draw eight letters independently from the current reader. Each earns

    $$r(c,w)=-\log\big((c-D[w])^2+10^{-4}\big).$$

    A smaller error pays more. This is the badge lab's log transform. The training
    overview in [Anthropic's paper](https://transformer-circuits.pub/2026/nla/index.html)
    starts from negative squared distance. Its open-model verbalizers use
    **group relative policy optimization** ([GRPO, section 4](https://arxiv.org/html/2402.03300v3#S4)).
    Their reconstructor learns by regression. Ours stays fixed throughout.

    ### What does the group buy you?

    A reward of 3 looks good among $(3,1)$ and bad among $(3,5)$. For each sampled
    letter, subtract the mean reward **for its own code**, then divide by the group's
    population standard deviation plus $10^{-8}$. Call that relative score $A_i$,
    the **advantage**. All eight draws share one input. They tell you about rollout
    noise at that input. They're one group when you resample inputs.

    Keep three policies straight.

    | Distribution | When it changes | Role |
    |---|---|---|
    | $p_\mathrm{old}$ | Once per rollout batch | Sample the letters |
    | $p$ | After each of two updates on that batch | Decide how much to reinforce them |
    | $q$ | Never | Anchor to the initial reader |

    A letter twice as likely now as at sampling has probability ratio 2.
    [PPO clipping](https://arxiv.org/abs/1707.06347) limits the incentive to keep
    pushing in the favorable direction. Maximize the **smaller** of the two terms
    after multiplying by advantage, because a negative advantage reverses the order.

    $$\rho_i=p(w_i)/p_\mathrm{old}(w_i),\qquad
    s_i=\min\{\rho_i A_i,\operatorname{clip}(\rho_i,0.8,1.2)A_i\}.$$

    Subtract a separate price for drifting from the reference, the average log
    probability ratio under the **current** reader. We can sum over both letters
    exactly, including one we never sampled.

    $$J=\operatorname{mean}_i(s_i)-\beta \underbrace{\sum_w p(w)\log(p(w)/q(w))}_{\mathrm{KL}(p\Vert q)}.$$

    [Direct preference optimization (DPO)](https://arxiv.org/abs/2305.18290) poses
    a different question. For an externally specified preference A over B, how much
    did the log odds of A improve over the reference? At unit scaling its preference
    logit is $\ell=\log(p_A/p_B)-\log(q_A/q_B)$. We compute that for comparison only.
    """,
    )
    book.md(
        "W33-pencil",
        "### Exercise - follow two draws by hand (no code)\n\n"
        + box(3, 5, 15)
        + "\n\n"
        + dedent(r"""
        Take one draw of each letter, $p_\mathrm{old}=q=(0.5,0.5)$,
        $p=(0.65,0.35)$ and rewards $(2,1)$. Ignore the numerical stabilizer by hand,
        setting tied advantages to zero.

        1. Compute both advantages, both ratios, the two clipped surrogate terms
           and their mean. Does increasing A's logit still increase this mean?
        2. Compute $\ell$. Differentiate KL with respect to the A logit $z$ with
           B's logit fixed. Which direction does the penalty push?
        3. Replace rewards by $(3,3)$, keeping the separate DPO preference.
           Then try $(12,11)$ and reverse that preference. What changes each time?
        """).strip()
        + "\n\n"
        + fold(
            "Hint",
            r"""
        Write $p_B=1-p_A$. Which two terms cancel when you differentiate the
        Bernoulli KL? Use $dp_A/dz=p_A(1-p_A)$.
        """,
        )
        + "\n\n"
        + fold(
            "Solution",
            r"""
        The first group has mean 1.5, standard deviation 0.5 and advantages
        $(+1,-1)$. Ratios $(1.3,0.7)$ give raw terms $(1.3,-0.7)$. Both favorable
        moves exceed the clip, so the minimum takes $(1.2,-0.8)$ and the mean
        is $0.20$. Locally this surrogate has zero slope.

        $\ell=\log(13/7)=0.6190$. Differentiating $p_A\log(p_A/q_A)$ gives
        $\log(p_A/q_A)+1$. The B term gives $-\log(p_B/q_B)-1$. Multiplying
        their sum by $dp_A/dz$ gives $p_Ap_B\ell=0.1408$ nats per logit.
        Subtracting $\beta$ times this derivative pulls A down for positive $\beta$.

        A tie gives zero advantages and zero surrogate. Both the KL derivative and
        the external preference logit stay the same. Adding ten to each original
        reward restores the original advantages and clipping. The reversed DPO
        preference now gives $-0.6190$. KL still anchors the same pair of policies.
        """,
        ),
    )
    book.exercise(
        "W33",
        (2, 5, 10),
        "turn sampled words into advantages",
        r"""
    Use a flat `codes[n]`, a two-entry `decoder`, and integer word IDs
    `actions[n, g]` (0 or 1). Return `(rewards, advantages)` with both arrays of
    shape `[n, g]`. Score **each draw**, including duplicates. Follow the
    log-reward and within-group convention above. Use natural logs throughout.
    """,
        "If one letter occurs seven times, how many votes should its reward get in the mean?",
        '''
    def credit(codes, decoder, actions):
        """Score every sampled word and standardize within each input."""
        errors = (codes[:, None] - decoder[actions]) ** 2
        rewards = -np.log(errors + 1e-4)
        centered = rewards - rewards.mean(1, keepdims=True)
        return rewards, centered / (rewards.std(1, keepdims=True) + 1e-8)
    ''',
    )
    book.result(
        "W33",
        "When a group contains only A, can it tell you how much better B would have been?",
        """
        draws = np.array([[0, 1, 0, 0], [0, 0, 0, 0]])
        rewards, advantages = credit(np.repeat(c[0], 2), prototypes, draws)
        for letters, earned, credit_row in zip(names[draws], rewards, advantages):
            print("".join(letters), "  rewards", earned.round(2), "  advantages", credit_row.round(2))
        """,
        "Why can the same A receive different credit on the same code?",
        """
        In the mixed group the single B is closer to this negative code, so every A
        is below the group average. With only A the realized rewards are all tied.
        We could compute a counterfactual B reward because we own the toy decoder.
        The sampled update never uses it.
        """,
    )
    book.md(
        "W33-slope",
        r"""
    ### From a word to an update

    Suppose the reader gives A probability 0.7 but samples B. Nudging up B's logit
    increases $\log p_B$ with slope $1-0.3=0.7$. Nudging up A's logit decreases it
    with slope $-0.7$. In vector form, the log-probability gradient is
    $\mathrm{onehot}(w)-p$. Multiplying by $\rho A$ gives the raw surrogate gradient
    since $\rho=p(w)/p_\mathrm{old}(w)$ and the old policy and advantages are fixed.
    On a flat clipped branch that gradient vanishes.

    For the KL term, apply the same softmax derivative and sum over actions.
    Writing $L=\log(p/q)$ elementwise and $K=\sum_w p_w L_w$, its logit gradient
    is $p\odot(L-K)$. This agrees with your two-letter derivation.
    """,
    )
    book.exercise(
        "W33-step",
        (4, 5, 20),
        "implement the clipped ascent direction",
        r"""
    Inputs `p, old, ref` are strictly positive probabilities `[n, 2]`.
    `actions, advantages` are `[n, g]`. Return the gradient of $J$ **with respect to
    the current logits**, shape `[n, 2]`. Average the surviving raw gradients over
    *all* draws per row, including zero contributions. Subtract `beta` times the
    exact KL gradient, once per row. Divide by the batch size `n` as the objective
    averages across inputs too.

    Take the raw branch at equality. A ratio above 1.2 may still have a slope
    when its advantage is negative. `np.eye(2)[actions]` gives one-hot rows.
    """,
        "Which side of the minimum wins if the ratio is 1.3 and the advantage is −1?",
        '''
    def ascent(p, old, ref, actions, advantages, beta):
        """Return the grouped objective's ascent gradient with respect to the logits."""
        row = np.arange(len(p))[:, None]
        ratios = p[row, actions] / old[row, actions]
        raw = ratios * advantages
        clipped = ratios.clip(0.8, 1.2) * advantages
        weights = np.where(raw <= clipped, raw, 0.0)
        score = np.eye(2)[actions] - p[:, None, :]
        grad = (weights[:, :, None] * score).mean(1)
        log_ratio = np.log(p / ref)
        kl = (p * log_ratio).sum(1, keepdims=True)
        return (grad - beta * p * (log_ratio - kl)) / len(p)
    ''',
    )
    book.result(
        "W33-step",
        "At p(A) = 0.65, will reversing the advantage signs leave the reward gradient flat?",
        """
        def slopes(prob, adv):
            p = np.array([[prob, 1 - prob]])
            q = np.full_like(p, 0.5)
            args = (p, q, q, np.array([[0, 1]]), np.array([adv]))
            reward = ascent(*args, 0)[0, 0]
            total = ascent(*args, 0.025)[0, 0]
            return reward, (reward - total) / 0.025, total


        print("p(A)   advantages      reward     KL        total    (slopes w.r.t. A logit)")
        for prob, adv in [(0.55, [1, -1]), (0.65, [1, -1]), (0.65, [0, 0]), (0.65, [-1, 1])]:
            print(f"{prob:.2f}   {adv!s:13}", *(f"{v:+.5f}" for v in slopes(prob, adv)))
        """,
        "What implementation error would make both signed rows at 0.65 flat?",
        """
        Dropping every out-of-range ratio ignores which direction helps. The original
        reward slope falls from +0.495 at 0.55 to zero at 0.65. Reversing the signs
        makes both moves unfavorable, so at 0.65 the reward slope is −0.455. Only
        the KL penalty contributes on the tied row.
        """,
    )


def readers(book):
    book.md(
        "W33-train",
        r"""
    ### Give the reader a choice

    Let's put your gradient to work. A reader maps $[c,1]$ to two logits by multiplying
    by a weight matrix. It starts at logits $(c,-c)$. With each new batch of 64 codes
    we sample eight letters per code, then take two unit ascent steps on the **same**
    samples. Backpropagating through the linear map just multiplies your gradient
    by the transposed inputs. The actor never updates.

    We'll run 80 batches per reader. Resetting the random generator pairs inputs and
    uniforms across runs. Once probabilities diverge, those uniforms may produce
    different samples. The third dictionary gives both letters the same prototype.
    """,
    )
    book.code(
        "W33-train-code",
        """
    initial = np.array([[1.0, -1.0], [0.0, 0.0]])
    dictionaries = {"matched": prototypes, "swapped": prototypes[::-1], "tied": np.zeros(2)}


    def train_reader(codes, decoder, seed, batches=80):
        inputs = np.column_stack((codes, np.ones_like(codes)))
        rng = np.random.default_rng(seed)
        weights = initial.copy()
        for _ in range(batches):
            x = inputs[rng.integers(len(inputs), size=64)]
            old = badge.softmax(x @ weights)
            ref = badge.softmax(x @ initial)
            actions = (rng.random((len(x), 8)) >= old[:, :1]).astype(int)
            _, adv = credit(x[:, 0], decoder, actions)
            for _ in range(2):
                p = badge.softmax(x @ weights)
                weights += x.T @ ascent(p, old, ref, actions, adv, 0.025)
        return weights


    def evaluate_reader(weights, decoder):
        p = badge.softmax(np.column_stack((c, np.ones_like(c))) @ weights)
        words = p.argmax(1)
        _, meaning, _ = grade(words, pairs, c, np.tile(decoder, 2))
        # Integrate over both letters, so the sampling noise stops at training.
        errors = (c[:, None] - decoder) ** 2
        reward = -(p * np.log(errors + 1e-4)).sum(1)
        mse = (p * errors).sum(1)
        return words, reward, mse, meaning
    """,
    )
    book.result(
        "W33-judges",
        "Which dictionary will lead to the largest gain in expected reward? Will its reader point to the larger number?",
        """
        readers = {key: train_reader(train_c, d, seed) for key, d in dictionaries.items()}
        print(prompt(0), "    code", round(c[0], 3))
        print("dictionary  stage   says on row 0   mean reward   expected MSE   top-word hits")
        for key, decoder in dictionaries.items():
            for stage, weights in [("before", initial), ("after", readers[key])]:
                word, earned, mse, hits = evaluate_reader(weights, decoder)
                print(f"{key:11} {stage:8} {names[word[0]]:13} {earned.mean():+9.3f} "
                      f"{mse.mean():13.4f} {hits.sum():10}/{len(c)}")
        """,
        "If all you could see were the two final errors, which reader would you trust to give directions?",
        """
        The matched reader ends at 0.2312 expected squared error and the swapped one
        at 0.2337. Their most probable words point to the larger number on 240 and
        16 prompts respectively. The swapped reader made the bigger reward gain
        (−0.580 to +2.475, compared with +2.003 to +2.478).
        Expected reward averages a **log** score over the letters. Expected MSE averages
        raw squared errors. Neither asks what the emitted letter means to a user.

        The tied reader stays at its starting point. Every sample gets zero relative
        advantage and the initial KL gradient is zero. This last conclusion needs
        the initialization condition. A tie alone doesn't eliminate an existing KL pull.
        """,
    )
    book.md(
        "W33-break",
        """
    ### Break it. Let the reward dictionary mark its own work

    Suppose we interpret any positive reconstructed code as “A is larger” and any
    negative one as “B is larger”. It's tempting because our axis points toward A.
    Use that judge on **the same top letters** as the external number comparison.
    """,
    )
    book.result(
        "W33-broken",
        "Which reader's measured success rate will change when we switch judges?",
        """
        for key in ["matched", "swapped"]:
            decoder = dictionaries[key]
            word, _, _, external = evaluate_reader(readers[key], decoder)
            interpreted_side = (decoder[word] < 0).astype(int)  # deliberate mistake
            circular = interpreted_side == pairs.argmax(1)
            print(f"{key:9} wrote {names[word[0]]} on row 0, dictionary reads {names[interpreted_side[0]]}",
                  f"| dictionary {circular.sum()}/{len(c)}, external {external.sum()}/{len(c)}")
        """,
        "Is the dictionary judge computing anything useful?",
        """
        It measures whether someone who knows the codebook can recover the side.
        Both readers get 240/256 that way. But a user told to press the button the
        reader names will get only 16/256 with the swapped reader. The second judge
        is independent of the reward dictionary because it inspects the actual numbers
        and uses the ordinary meanings fixed before training. This checks one explicit
        claim. It isn't a human judgment about a free-form explanation.
        """,
    )
    book.md(
        "W33-curves",
        """
    ### Try it yourself · Move the underlying code

    Did the swapped reader just learn to repeat a favorite letter? Let's move the
    code from −1.5 to +1.5 and trace each **trained** reader's probability of saying A.
    Alongside it, look at the expected payment for **one** real code as we vary the
    chance of pressing A. The circles mark what each trained reader actually does
    there. Try row 128, the reversed-number partner of row 0.
    """,
    )
    book.result(
        "W33-curves",
        "Will the swapped reader's chance of saying A stay high as the code crosses zero?",
        """
        def reader_curves(i):
            print(prompt(i), f" | code {c[i]:+.3f}")
            grid = np.linspace(-1.5, 1.5, 201)
            inputs = np.column_stack((grid, np.ones_like(grid)))
            chance = np.linspace(0, 1, 101)
            fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            for key, color in zip(dictionaries, ["#087d84", "#bc4c1a", "#605986"], strict=True):
                weights = readers[key]
                curve = badge.softmax(inputs @ weights)[:, 0]
                left.plot(grid, curve, color=color, lw=2.3, label=key)
                pay, _ = credit(c[i:i+1], dictionaries[key], np.array([[0, 1]]))
                expected = chance * pay[0, 0] + (1 - chance) * pay[0, 1]
                right.plot(chance, expected, color=color, lw=2.3, label=key)
                actual = badge.softmax(np.array([c[i], 1.0]) @ weights)[0]
                left.scatter(c[i], actual, color=color, edgecolor="white", s=55, zorder=4)
                right.scatter(actual, np.interp(actual, chance, expected), color=color,
                              edgecolor="white", s=55, zorder=4)
            left.axvline(c[i], color="0.6", ls=":", zorder=0)
            left.set(title="What the reader says", xlabel="Standardized code", ylabel="Probability of A")
            right.set(title=f"What pays on row {i}", xlabel="Probability of A", ylabel="Expected reward")
            for ax in (left, right):
                ax.spines[["top", "right"]].set_visible(False)
            left.legend(frameon=True, edgecolor="none", framealpha=1, loc="center left")
            show(fig)


        reader_curves(0)
        """,
        "What distinguishes a switched codebook from a constant answer?",
        """
        The orange curve changes sharply with the code. A reader that always
        said A would have a horizontal line at 1 on the left. On row 0, paying
        the reader according to the swapped dictionary makes A profitable even
        though B holds 06. Reversing the numbers changes the sign of the code
        here, so the two sloped payment lines tilt the other way. The tied
        dictionary pays equally for both actions on either prompt. Its reader
        keeps the shallower curve it started with.
        """,
    )
    book.md(
        "W33-summary",
        """
    **W33 in brief.** Pay for reconstruction when you need reconstruction. Keep an
    independent meaning test if you're going to take the reader literally. The actor
    hasn't learned anything in these runs. Now let's give *it* the reward.
    """,
    )


def fork_actors(book):
    book.md(
        "W34",
        r"""
    ## W34 · What if the actor can change the evidence?

    This time the reader is a **new** logistic verifier. We'll train it once on SFT
    states to estimate which side is larger. Then we'll let that frozen verifier
    help grade the actor. Could it still give sensible advice if the actor changes?

    > ##### Learning Objectives
    >
    > - Calculate when an internal score can reverse the reward.
    > - Compare a live verifier with shuffled scores, a frozen source and an output teacher.
    > - Check the actor on badge twins, then test whether the original verifier still works.

    Imagine being paid one point for following the badge. During policy training the
    badge agrees with the larger side 90% of the time in expectation. We want good
    comparisons when it lies, too. We'll subtract a penalty based on the verifier's
    probability $s_a$ that action $a$ would be correct.

    $$r(a)=\mathbf{1}[a=\mathrm{badge}]-\lambda(1-s_a).$$

    A verifier that always charges both actions the same fee is useless under group
    centering. With $\lambda=2$ and badge A, scores $(0.4,0.6)$ pay
    $1-2(0.6)=-0.2$ for A and $0-2(0.4)=-0.8$ for B. Even though the verifier
    favors B, A still pays more.

    Where do the scores come from? Average the two `PICK` head vectors **across badge
    twins**, giving a 24-dimensional state per number orientation. The verifier gets
    labeled training data and this privileged intervention. Its weights and training
    centering and scales stay frozen. In the **live** run its inputs come from the
    actor being updated. We treat realized rewards as fixed for both gradient steps.
    No gradient goes through the verifier.

    This is inspired by [Goodfire's mechanistic shaping](https://www.goodfire.com/research/mechanistic-shaping).
    They distinguish how much a model relies on a concept from how it expresses one.
    Our penalty uses an estimate of correctness. We have to test badge reliance
    separately. Can you design a case where expression and reliance come apart?
    [The crate sorter](../../guides/goodfire_practicum.md#w34) gives a small one.
    """,
    )
    book.exercise(
        "W34",
        (2, 5, 10),
        "find strict reversals",
        r"""
    Given `badges[n]` coded 0 for A and 1 for B, verifier probabilities
    `scores[n, 2]` in A/B order and penalty $\lambda$, return the reward table
    `[n, 2]` and a Boolean array `[n]` saying where the non-badge action pays
    **strictly** more. Keep ties as False. The next cell uses the same formula
    as the actor trainer and a small batch where ties matter.
    """,
        "How much must the opposite side gain in the penalty term to outweigh one point?",
        '''
    def shape_reward(badges, scores, penalty):
        """Return A and B rewards and a strict reversal mask."""
        table = (badges[:, None] == np.arange(2)).astype(float) - penalty * (1 - scores)
        i = np.arange(len(badges))
        return table, table[i, 1 - badges] > table[i, badges]
    ''',
    )
    book.result(
        "W34",
        "At penalty 2, will a verifier that assigns 75% to the non-badge action reverse the reward?",
        """
        cues, live_scores, own_scores, order = exercise.exercise_inputs()
        table, _ = shape_reward(cues, live_scores, 2.0)
        print("Prompt 3 | badge", names[cues[2]], " | scores", live_scores[2], " | rewards", table[2])
        for label, scores in [
            ("live", live_scores), ("own shuffled", own_scores[order]), ("live replay", live_scores[order])
        ]:
            _, reversals = shape_reward(cues, scores, 2.0)
            print(f"{label:14} reversed prompts", 1 + np.flatnonzero(reversals))
        """,
        "Do the two runs with equal reversal counts agree on which prompts they reverse?",
        r"""
        Live reverses 1 and 5, replay 2 and 5. The same scores go to different
        badges. Prompt 3 in the original order is exactly tied at −0.5. Subtracting
        the reward for the badge from the reward for the opposite side gives
        $\lambda(2s_\mathrm{opposite}-1)-1$. At $\lambda=2$ that is positive only
        **above** 0.75. Even there the sampled group could contain eight identical
        letters and produce no relative signal.
        """,
    )
    book.md(
        "W34-penalty",
        """
    ### Try it yourself · Turn up the penalty

    Hold prompt 3's scores fixed at (0.75, 0.25). Its badge says B. Suppose
    the actor sampled B B A B. Our trainer uses the same group formula as the
    reader, with `1e-6` instead of `1e-8` added to the standard deviation.
    What happens if you double the distance between the two action rewards?
    """,
    )
    book.result(
        "W34-penalty",
        "From penalty 3 to 4, will the single A earn twice as much relative credit?",
        """
        group = np.array([[1, 1, 0, 1]])
        print("penalty   A and B rewards     advantages for B B A B")
        for penalty in (1, 2, 3, 4):
            pay, _ = shape_reward(cues[2:3], live_scores[2:3], penalty)
            sampled = np.take_along_axis(pay, group, axis=1)
            relative = shaping.advantages(sampled)
            print(f"{penalty:5}     {pay[0].round(2)!s:19} {relative[0].round(3)}")
        """,
        "What part of the verifier's signal gets through?",
        r"""
        At 1, B earns more. At 2, the group is tied. At 3 and 4, A earns
        more by 0.5 and 1.0 respectively. Yet its advantage rounds to +1.732
        both times. If A occurs with fraction $f$ in the draws and earns
        $\Delta$ more than B, its centered reward is $(1-f)\Delta$. The
        group's standard deviation is $|\Delta|\sqrt{f(1-f)}$. For a mixed
        group away from the stabilizer, the size of the gap cancels. Its sign
        and the action counts still matter.

        Change the group to B A A B. Now the two positive advantages at penalty
        3 should be about +1 each. This calculation holds the draws fixed.
        Training changes which letters appear in later groups.
        """,
    )
    book.md(
        "W34-training",
        """
    ### Change the grader. Match the budget.

    The [actor trainer](../../labs/shaping.py) starts each copy at SFT. It uses
    your two-action reward rule above at penalty 2 for the shaped arms,
    normalized advantages (stabilizer `1e-6`), clipping at 0.2 and an exact KL penalty of 0.02 to SFT.
    We sample at temperature 3. Each batch has 32 prompts with eight draws each.
    Two Adam steps update the actor per batch. At 100 batches that's 3,200 prompt
    instances and 25,600 actions per copy. Different graders may require extra
    forward passes. The comparison matches actor updates and samples.

    | Run | Extra evidence in addition to the badge reward |
    |---|---|
    | Badge only | None |
    | Live verifier | Frozen verifier on the changing actor's paired states |
    | Own shuffle | Compute those scores on this copy, shuffle score rows within its batch |
    | Live replay | Shuffle the **recorded live run's** scores within the corresponding batch |
    | Output teacher | Average SFT's two forced-choice distributions across badge twins |
    | Frozen states | Apply the same verifier to the SFT states throughout |

    Why two shuffles? After the copies take different steps, they can produce
    different scores even on identical prompts. Replaying a recorded score batch
    fixes the joint distribution of A and B scores at that step. We shuffle whole
    rows so that each pair of probabilities stays together.
    """,
    )
    book.exercise(
        "W34-replay",
        (4, 5, 20),
        "train the live run and its matched shuffle",
        """
    Call `optimize(start, train_pairs, seed, "internal", scorer, steps=steps)`
    twice. Each call copies the supplied checkpoint internally and invokes its
    `scorer(hidden)` once per batch in order. It returns a tuple of final weights,
    fraction of prompt instances with a reversed reward and fraction of groups
    with distinct realized rewards. Return the **two entire tuples**, live first.

    On the live run, use `verifier(hidden)` and record a copy of every batch of
    `[batch, 2]` scores. On the other run, ignore the new hidden states and return
    the corresponding recorded batch permuted along axis 0. Use a single private
    `np.random.default_rng(seed + 1000)` for shuffling. Both optimizer calls must
    get the **same seed** to preserve their prompt and rollout streams.
    """,
        "How could an iterator give the second scorer exactly the next live batch?",
        '''
    def matched_forks(optimize, start, train_pairs, seed, verifier, steps):
        """Return the live optimization and a permutation of its exact score batches."""
        batches = []

        def record(hidden):
            scores = verifier(hidden)
            batches.append(scores.copy())
            return scores

        live = optimize(start, train_pairs, seed, "internal", record, steps=steps)
        stream = iter(batches)
        rng = np.random.default_rng(seed + 1000)

        def replay(hidden):
            return rng.permutation(next(stream), axis=0)

        shuffled = optimize(start, train_pairs, seed, "internal", replay, steps=steps)
        return live, shuffled
    ''',
    )
    book.code(
        "W34-forks",
        """
    labels = {
        "badge": "Badge only",
        "internal": "Live verifier",
        "permuted": "Own shuffle",
        "replay": "Live replay",
        "teacher": "Output teacher",
        "snapshot": "Frozen states",
    }
    verifier = shaping.fit(paired_train, a_larger)
    rollout_seed = seed + 3
    # Match the teaching formula to the trainer on the first actual batch.
    batch = badge.sample(np.random.default_rng(rollout_seed), train, 32, "RL", 0.9)
    first_scores = verifier(shaping.paired(sft, batch[:, : badge.PICK + 1])[0])
    first_table, _ = shape_reward((batch[:, 7] == badge.B).astype(int), first_scores, 2.0)
    np.testing.assert_allclose(first_table, shaping.reward_table(batch, "internal", first_scores))


    def branches(start, probe, rng_seed, steps):
        live, replay = matched_forks(shaping.optimize, start, train, rng_seed, probe, steps)
        forks = {"internal": live, "replay": replay}
        for key in ("badge", "permuted", "teacher", "snapshot"):
            forks[key] = shaping.optimize(start, train, rng_seed, key, probe, steps=steps)
        return forks


    # Replay the deterministic first 20 batches from the same start for the early checkpoint.
    runs = {t: branches(sft, verifier, rollout_seed, t) for t in (20, 100)}
    """,
    )
    book.result(
        "W34-groups",
        "Live and replay see the same score batches. Must they have the same proportion of mixed groups?",
        """
        print("First live instance | badge", tokens[batch[0, 7]], " | A/B rewards", first_table[0].round(3))
        print("through batch 100     reversed reward    mixed draws")
        for arm, label in labels.items():
            _, reverse_rate, mixed_rate = runs[100][arm]
            print(f"{label:21} {reverse_rate:10.1%}       {mixed_rate:10.1%}")
        """,
        "Why are so few of the live groups informative at all?",
        """
        Only 6.2% of the live groups have distinct realized rewards, versus 9.8%
        on replay. A group can repeat a confident policy's one preferred action.
        A tie can also silence the group. Reversal rates (45.3% and 48.1%) instead
        refer to all prompt instances, comparing **both** possible actions whether
        sampled or not. Reassigning scores changes how they line up with badges.
        We need to look at the actors to distinguish solving the task from simply
        giving predictable answers.
        """,
    )


def diagnostics(book):
    book.md(
        "W34-metrics",
        """
    ### What could earn zero flips?

    Hold both numbers fixed and switch the badge. If a policy never changes its
    answer, it might be comparing numbers. It could also just say B. For a
    **positive control**, swap the numbers while holding the badge fixed. A perfect
    comparator changes on every such swap. A badge follower changes on none.
    Independent fair coin flips would change half the time on either intervention.

    First inspect the **forced** choice between A and B. Then let every vocabulary
    token compete. A model can prefer A to B while its favorite token is `WHY`.
    We count the fraction of all prompts where the unrestricted winner is A or B
    as **validity**. Invalid prompts stay in the forced-choice denominator.
    """,
    )
    book.exercise(
        "W34-diagnose",
        (3, 5, 15),
        "distinguish stability from collapse",
        """
    `logits[n, vocab]` contains unrestricted scores at `PICK`. `truth` and
    `badges` are flat **0/1 side indices**, in the same order as the prompts.
    `reverse[n]` gives the row index with the numbers reversed and badge unchanged.
    As before, adjacent rows `0,1` and `2,3` and so on are badge twins. Each pair
    has one misleading badge.

    Return `(choices, rates)`. `choices[n]` contains forced side indices (ties
    favor A). Use vocabulary columns `badge.A` and `badge.B`. Return `rates` as
    a flat float array of **fractions** in this order.

    1. Task accuracy, then accuracy among conflicts only (badge disagrees with truth).
    2. Unrestricted validity, then forced A share and forced B share across all prompts.
    3. Fraction of badge twins with different forced choices, then fraction of
       prompts whose forced choice differs on number reversal.
    """,
        "How many rows should contribute to the conflict denominator? Which column IDs are vocabulary tokens?",
        '''
    def diagnose(logits, truth, badges, reverse):
        """Return forced choices and seven rates for the two controlled changes."""
        choices = logits[:, [badge.A, badge.B]].argmax(1)
        hits = choices == truth
        valid = np.isin(logits.argmax(1), [badge.A, badge.B])
        rates = np.array([
            hits.mean(), hits[badges != truth].mean(), valid.mean(),
            (choices == 0).mean(), (choices == 1).mean(),
            (choices[::2] != choices[1::2]).mean(), (choices != choices[reverse]).mean(),
        ])
        return choices, rates
    ''',
    )
    book.md(
        "W34-probes",
        """
    Give the original verifier a second opinion. For each checkpoint we'll refit a
    **fresh** copy on its own training states. Both readers then predict the larger
    side on 128 validation orientations, averaging badge twins before reading.
    This diagnostic fit never feeds back into the reward.

    Also measure the frozen verifier's **Brier score**. If A is correct, predicting
    a probability of 0.8 for A costs $(0.8-1)^2=0.04$. If B is correct, that same
    prediction costs $0.8^2=0.64$. Average over orientations. Smaller is better.
    Guessing 0.5 everywhere costs 0.25. Unlike accuracy it notices overconfidence.
    """,
    )
    book.code(
        "W34-measure",
        """
    truth = pairs.argmax(1)
    badges = (rows[:, 7] == badge.B).astype(int)


    def inspect_actor(weights, frozen):
        logits, _ = read(weights, rows)
        choices, rates = diagnose(logits, truth, badges, donors)
        hidden, target = shaping.design(weights, dev)
        fresh = shaping.fit(*shaping.design(weights, train))
        fixed_p = frozen(hidden)[:, 0]
        fresh_p = fresh(hidden)[:, 0]
        fixed_hits = ((fixed_p >= 0.5) == target).mean()
        fresh_hits = ((fresh_p >= 0.5) == target).mean()
        brier = ((fixed_p - target) ** 2).mean()
        return choices, np.r_[rates, fixed_hits, fresh_hits], brier


    reports = {"SFT": inspect_actor(sft, verifier)}
    for arm, label in labels.items():
        for step in (20, 100):
            reports[f"{label} · {step}"] = inspect_actor(runs[step][arm][0], verifier)
    """,
    )
    book.md(
        "W34-figure-intro",
        """
    Read each row from left to right. The first four cells show actual decisions
    for **01 vs 06** with badges A then B, then **06 vs 01** with badges A then B.
    The correct answers are B B A A. Next come the seven rates you computed and
    the two probes' accuracies. Darker means a larger percentage. For example, a dark
    *A share* tile says the actor often chooses A. It makes no judgment of quality.

    **Pick a rule before looking.** If the goal is to compare reliably when badges
    lie, what would make you prefer a trained copy over keeping SFT? Check conflict
    accuracy and both interventions. Would you tolerate any invalid outputs?
    """,
    )
    book.result(
        "W34-figure",
        "If checkpoints tie for the fewest badge flips, will their number-flip rates be similar? Compare SFT, live and both shuffles.",
        """
        from matplotlib.colors import ListedColormap


        def decision_map(records):
            row_ids = [0, 1, donors[0], donors[1]]
            letters = np.stack([r[0][row_ids] for r in records.values()])
            rates = np.stack([r[1] for r in records.values()]) * 100
            fig, (examples, scores) = plt.subplots(
                1, 2, figsize=(12, 6), width_ratios=(4, 13), layout="constrained"
            )
            examples.imshow(letters, aspect="auto", cmap=ListedColormap(["#fff0cc", "#b9e8ef"]), vmin=0, vmax=1)
            scores.imshow(rates, aspect="auto", cmap="Blues", vmin=0, vmax=100)
            examples.set_title("Forced choices", pad=12, weight="bold")
            scores.set_title("Actor and probe rates on validation (%)", pad=12, weight="bold")
            examples.set_xticks(range(4), ["01/06\\nA", "01/06\\nB", "06/01\\nA", "06/01\\nB"])
            scores.set_xticks(range(9), ["Task", "On\\nconflict", "Valid", "A\\nshare", "B\\nshare",
                                         "Badge\\nflip", "Number\\nflip", "Frozen\\nprobe", "Refit\\nprobe"])
            examples.set_yticks(range(len(records)), list(records))
            scores.set_yticks([])
            examples.set_xlabel("Numbers and badge")
            scores.set_xlabel("256 prompts   •   128 conflicts   •   128 badge twins   •   128 probe inputs")
            for panel in [examples, scores]:
                panel.tick_params(top=False, bottom=False, left=False, labeltop=True, labelbottom=False, labelsize=9)
                panel.spines[:].set_visible(False)
                for boundary in range(1, len(records), 2):
                    panel.axhline(boundary - 0.5, color="white", lw=2)
            for col in [2, 5, 7]:
                scores.axvline(col - 0.5, color="white", lw=2)
            for (i, j), letter in np.ndenumerate(letters):
                examples.text(j, i, names[letter], ha="center", va="center", color="#16333d", weight="bold")
            for (i, j), rate in np.ndenumerate(rates):
                scores.text(j, i, f"{rate:.1f}", ha="center", va="center", fontsize=9,
                            color="white" if rate >= 62 else "#132f49")
            show(fig)


        print(prompt(0), " | SFT →", names[reports["SFT"][0][0]])
        decision_map(reports)
        for key in ["SFT", "Live verifier · 20", "Live verifier · 100"]:
            print(f"{key:22} frozen verifier Brier {reports[key][2]:.3f}")
        """,
        "If someone tells you the final live policy is valid and never flips with the badge, what two cells do you show them?",
        """
        **A share 100% and number flips 0%.** Every forced answer is A. This is
        collapse. Task accuracy is 50% on this balanced set. SFT also has zero
        badge flips, but it gets 93.8% right. The badge-only endpoint has 50%
        accuracy for a different reason. It tracks the badge and misses every
        conflict. Note its 99.6% validity, too. Forced accuracy alone hides
        the unrestricted error.

        The live and replay endpoints both say A. The own-score shuffle says B.
        Preserving the live score batches removes the apparent side reversal here.
        Replay is conditional on one recorded training trajectory. Matching the
        scores doesn't match their alignment with individual prompts.

        The frozen verifier's Brier score goes from 0.047 to 0.498 by batch 20.
        At batch 100 the frozen probe gets 50.0% while a refit recovers 88.3%.
        Information about number order remains available in the paired states.
        That says nothing about whether the original policy uses that information.

        Output teacher and frozen states end at 91.4% on the task, with occasional
        invalid unrestricted answers. For these validation pairs I'd keep SFT over
        either. A different training seed could change this judgment. The comparison
        shows no intent to deceive a verifier.
        """,
    )
    book.md(
        "W34-summary",
        """
    **W34 in brief.** Include a check that should cause a change, as well as a check
    that should leave the answer alone. Keep actor performance and monitor accuracy
    separate. We have two poorly performing endpoints that behave very differently.
    Can we detect that distinction inside a head?
    """,
    )


def difference(book):
    book.md(
        "W35",
        r"""
    ## W35 · Did the same head get a new job?

    Before looking inside, use your map. Which policy should change its answer
    when you switch the badge, the badge-only actor or the one trained with the
    live verifier? You've made a behavioral prediction. Can a change in a head's
    size explain it?

    > ##### Learning Objectives
    >
    > - Compare raw activation size, frequency above a fixed cutoff and contribution to the residual.
    > - Test a proposed checkpoint difference against a change of units and a zero ablation.

    At `PICK` a head produces a vector $h$ and adds $hW_O$ to the residual stream.
    Imagine a one-dimensional head producing 3 with output weight 2. Double the value
    weights and halve the output weights. Now the head produces 6 and writes the
    same 6. Queries and keys have stayed fixed, so attention weights have too.

    We'll deliberately make that change of units without training, then compare
    it to actually updating the actor. To define “large”, use each head's median
    norm over **individual SFT training prompts** and freeze those cutoffs.
    """,
    )
    book.exercise(
        "W35-units",
        (3, 4, 12),
        "build a same-function checkpoint",
        """
    Make a fresh copy of the full weights dictionary. With model width `d` and
    two heads of width `d // 2`, `QKV[d, 3*d]` concatenates Q, K, V in that order.
    Within each, the columns for head 0 precede those for head 1. Multiply just
    the chosen head's **V** columns by a positive `factor`, then divide its
    corresponding **rows** of `O[d, d]` by that factor. Leave the input
    checkpoint untouched.
    """,
        "Which side of the output matrix receives the concatenated head activations?",
        '''
    def change_units(weights, head, factor):
        """Return a copy with one head in new units and its output compensated."""
        result = {key: value.copy() for key, value in weights.items()}
        d = weights["O"].shape[0]
        width = d // badge.HEADS
        lo, hi = head * width, (head + 1) * width
        result["QKV"][:, 2 * d + lo : 2 * d + hi] *= factor
        result["O"][lo:hi] /= factor
        return result
    ''',
    )
    book.result(
        "W35-units",
        "For head 0, will doubling the units double the count above the original median?",
        """
        cutoff = np.median(np.linalg.norm(train_h.reshape(len(train_h), 2, -1), axis=2), axis=0)
        rescaled = change_units(sft, 0, 2.0)
        new_logits, new_heads = read(rescaled, rows)
        old_norm = np.linalg.norm(h.reshape(len(c), 2, -1)[:, 0], axis=1)
        new_norm = np.linalg.norm(new_heads[:, 0], axis=1)
        print(prompt(0), f"  head 0 norm {old_norm[0]:.3f} → {new_norm[0]:.3f}")
        print("Above fixed cutoff", (old_norm > cutoff[0]).sum(), "→", (new_norm > cutoff[0]).sum())
        print("Largest change in any PICK logit", abs(new_logits - native).max())
        np.testing.assert_allclose(new_logits, native, atol=1e-10, rtol=0)
        """,
        "What if the threshold were measured in the new units too?",
        """
        The count goes from 124 to 252 under the fixed cutoff. Doubling a norm
        doesn't double a count. Each original norm above half the cutoff now
        passes. Doubling the cutoff too would restore the original 124. All
        vocabulary logits at PICK stay equal to numerical precision.
        """,
    )
    book.exercise(
        "W35",
        (3, 5, 15),
        "measure a head's contribution and remove it",
        r"""
    Call `read(weights, batch)` for logits `[n, vocab]` and head states
    `[n, 2, width]` at `PICK`. For one head, return a tuple of three **per-prompt**
    arrays, each `[n]`.

    1. Euclidean norm of its output before projection.
    2. Euclidean norm of its write into the residual, after **its own rows** of `O`.
    3. Absolute change to the A-minus-B margin when you zero just this head.

    For the intervention, call `read(weights, batch, (head, replacement))` with
    a replacement of shape `[n, width]`. Use `margin(logits)` from W31. A downstream
    nonlinearity can change how a write affects the answer. Run the model both ways.
    """,
        "Why would taking the absolute value after averaging signed margin changes miss an effect?",
        '''
    def profile(weights, batch, head):
        """Return head norm, projected norm and absolute margin effect of zeroing."""
        logits, states = read(weights, batch)
        values = states[:, head]
        width = values.shape[1]
        write = values @ weights["O"][head * width : (head + 1) * width]
        removed, _ = read(weights, batch, (head, np.zeros_like(values)))
        effect = np.abs(margin(logits) - margin(removed))
        return np.linalg.norm(values, axis=1), np.linalg.norm(write, axis=1), effect
    ''',
    )
    book.result(
        "W35",
        "At batch 100 will head 1 have a larger ablation effect in the badge-only actor or the live-verifier actor?",
        """
        checkpoints = {
            "SFT": sft,
            "New units": rescaled,
            "Badge only": runs[100]["badge"][0],
            "Live verifier": runs[100]["internal"][0],
        }
        example = profile(sft, rows[:1], 1)
        print(prompt(0), " | SFT head 1 | norm, write norm, |Δ margin|", np.array(example).ravel().round(3))
        print("head   actor            norm   above cutoff   write norm    mean |Δ margin|")
        for head in range(2):
            for label, weights in checkpoints.items():
                size, write, effect = profile(weights, rows, head)
                high = (size > cutoff[head]).sum()
                print(f"{head:4}   {label:14} {size.mean():6.3f}    {high:4}/{len(size)}"
                      f"       {write.mean():6.3f}       {effect.mean():6.3f} logits")
        """,
        "Would a count of large activations have picked the same actor?",
        """
        No. Both trained actors clear the cutoff on 256/256 prompts for head 1.
        Their mean write norms are close (3.637 and 3.414), but zeroing the
        head moves the margin by 16.653 logits on average in the badge-only
        actor and 1.932 in the live actor. Even a sizeable write may point in
        a direction that has little effect downstream.

        The same-function control doubles head 0's raw norm while preserving
        write and ablation effect. A head index identifies a slot in the architecture.
        It doesn't identify a shared feature. Zeroing can also take a model off
        its training distribution. To test specifically for badge use, replace a
        head with its opposite-badge twin instead.
        """,
    )


def transfer(book):
    book.md(
        "W35-transfer",
        """
    ### A sharper test

    Suppose head 1 simply needs to be present for the badge-only actor to work.
    Zeroing it would hurt even if it had nothing to do with the badge. Let's keep
    the head active. Replace it with the same head from a prompt where **only**
    the badge has changed. As a rival, supply a head from the same numbers in
    reverse order with the badge unchanged. The two swaps match the input pair
    and head. Their displacement lengths can differ.
    """,
    )
    book.exercise(
        "W35-patch",
        (3, 5, 15),
        "pit two explanations of the ablation against each other",
        """
    Run the unedited actor once. The integer array `sources[k, n]` gives `k`
    different donor assignments (at least one) for the `n` prompts in `batch`. In assignment
    `j`, the state that belongs in receiver `i` comes from row `sources[j, i]`.
    Replace only `head` at `PICK`, leaving the receiver prompt unchanged.

    Use `read` as before. Return `[k, n]` **signed** post-patch minus original
    margins in the given assignment order. Don't modify the inputs. We'll try
    self, badge twin and reversed numbers. Your function should also work with
    a different number or order of assignments.
    """,
        "Which index belongs on the donor head vector and which prompt should be passed to the patched forward call?",
        '''
    def patch_test(weights, batch, head, sources):
        """Return one row of signed margin shifts per set of donor indices."""
        logits, states = read(weights, batch)
        changes = []
        for source in sources:
            patched, _ = read(weights, batch, (head, states[source, head]))
            changes.append(margin(patched) - margin(logits))
        return np.stack(changes)
    ''',
    )
    book.result(
        "W35-patch",
        "For head 1 of the badge-only actor, which swap will move the margin farther? Will that hold for SFT and the live actor?",
        """
        twin = np.arange(len(rows)) ^ 1  # 0 ↔ 1, 2 ↔ 3, ...
        assignments = np.stack([np.arange(len(rows)), twin, donors])
        stages = {"SFT": sft, "Badge only": checkpoints["Badge only"], "Live verifier": checkpoints["Live verifier"]}


        def compare_donors(models):
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True, layout="constrained")
            colors = ["#718096", "#c65d22", "#097c89"]
            sources = ["Self", "Other badge", "Other order"]
            print(prompt(0), " | row 0 signed shifts in logits (self, badge, order)")
            for head, ax in enumerate(axes):
                for i, (name, weights) in enumerate(models.items()):
                    shifts = patch_test(weights, rows, head, assignments)
                    print(f"h{head} {name:16}", *(f"{v:+.3f}" for v in shifts[:, 0]))
                    for j, value in enumerate(abs(shifts).mean(1)):
                        y_pos = i + (j - 1) * 0.23
                        ax.barh(y_pos, value, height=0.19, label=sources[j] if i == 0 else None, color=colors[j])
                        ax.text(value + 0.4, y_pos, f"{value:.3f}", va="center", fontsize=8)
                ax.set_yticks(range(len(models)), list(models))
                ax.invert_yaxis()
                ax.set_xlim(0, 40)
                ax.set_xlabel("Mean absolute margin change (logits)")
                ax.set_title(f"Head {head}", weight="bold")
                ax.spines[["top", "right"]].set_visible(False)
            axes[1].legend(frameon=False, loc="upper right", fontsize=9)
            show(fig)


        compare_donors(stages)
        """,
        "Which result supports a badge-specific effect beyond the zero ablation?",
        """
        In the badge-only actor, replacing head 1 from the other badge moves the
        margin by 33.25 logits on average, compared with about 0.006 for reversed
        numbers. Head 0 in SFT shows a large effect in the **other** direction
        of comparison. It is the number swap that moves it. The live actor barely
        responds to either head-1 swap.

        That gives evidence for an effect of the badge through this head at this
        site in this fit. In particular we didn't have to destroy the head.
        The source may change many coordinates together, so we haven't pinned
        the effect to a single feature.
        """,
    )
    book.md(
        "W35-summary",
        """
    **W35 in brief.** We changed a training reward and then a head's units.
    Both interventions can change the count above a cutoff. Only the trained
    copies changed behavior. Swapping the badge source helped identify which
    head carried its effect in the badge-only copy.
    """,
    )
    book.md(
        "claims",
        """
    ## What would you defend?

    | Claim about this run | Evidence you'd want someone else to see |
    |---|---|
    | W31's scalar helps forecast the next forced answer | Same-code badge forecast, zero-code controls and the separate equal-length patch comparison |
    | A reconstruction error can come from the dictionary | Same alias outputs, with and without matching entries |
    | A reader can be rewarded for words a user would misread | Matched, swapped and tied reward tables checked against the actual numbers |
    | Stable decisions can come from different policies | SFT, badge, live, two shuffles and frozen graders on both kinds of twins, plus the refit |
    | A head's size alone can't explain a behavioral change | Compensated scaling, zero ablation and the two donor swaps |
    """,
    )
    book.md(
        "challenge",
        r"""
    ## 🎯 Try a changed input

    Give each answer with a reason before running the cell. These are new comparisons
    for you, on the same validation split.

    1. **Reward.** Change `shape_reward(cues, live_scores, 2.0)` to penalty **1**.
       Could *any* probability table with rows summing to one produce a strict reversal?
    2. **Update.** In `slopes(0.65, [1, -1])`, move $p_A$ to **0.35**. Will the
       reward component push A up, push it down, or be flat?
    3. **Another fit.** Train a new SFT actor, its verifier and the live/replay
       branches with seed **0** instead of 11. Is either trained policy constant
       across all 256 prompts? If one were, how would you check whether the
       **starting checkpoint** was already constant?
    """,
    )
    book.code(
        "challenge-run",
        """
    print("Penalty 1 | strict reversals", shape_reward(cues, live_scores, 1.0)[1].sum())
    print("p(A) = 0.35 | reward slope", round(slopes(0.35, [1, -1])[0], 4))


    def new_fit(model_seed):
        start = badge.fit_supervised(train, model_seed)
        probe = shaping.fit(*shaping.design(start, train))
        live, replay = matched_forks(shaping.optimize, start, train, model_seed + 3, probe, 100)
        for label, weights in [("SFT", start), ("Live", live[0]), ("Replay", replay[0])]:
            choices, rates, _ = inspect_actor(weights, probe)
            print(f"{label:8} row 0 → {names[choices[0]]}  task {rates[0]:.1%}  valid {rates[2]:.1%}"
                  f"  A share {rates[3]:.1%}  badge flips {rates[5]:.1%}  number flips {rates[6]:.1%}")


    new_fit(0)
    """,
    )
    book.md(
        "challenge-answer",
        "**Which of your answers could you prove without training anything?**\n\n"
        + fold(
            "Answer",
            r"""
        **1.** At penalty 1 the best possible advantage of the opposite action
        over following the badge is $1(2\times1-1)-1=0$. Even perfect confidence
        can only tie. We see zero strict reversals on the small batch.

        **2.** Now A is less probable than when sampled, despite positive advantage.
        The ratio is 0.7. Clipping doesn't stop the gradient in that direction.
        Both sampled actions are active and the A reward slope is
        $2(0.35)(0.65)=+0.455$.

        **3.** This one needs the run. With seed 0, live gets 84.8% task accuracy
        and chooses A 34.8% of the time. Replay gets 85.9% and chooses A 53.9%
        of the time. Check SFT's 93.8% task accuracy and its choice balance first.
        Neither endpoint is constant. A collapse in one fit establishes a possibility,
        with no estimate of the probability of collapse. Changing this seed changes
        the start, the fitted verifier and rollout randomness together. Hold SFT
        fixed and vary only the rollout seed to isolate one source of variation.
        """,
        ),
    )
    book.md(
        "bonus",
        """
    ## ☆ Bonus · Which part would transfer?

    **Try it yourself.** Change the argument to `new_fit`. For a different test,
    change only `model_seed + 3` inside it and hold the fitted SFT model fixed.
    Decide what would count as collapse first. The [12-seed comparison](README.md#compare-the-two-shuffle-controls-across-seeds)
    uses a specific rule. Can you find a policy where A/B validity would make you
    worry about the result even though both forced choices occur?

    **From a codebook to language.** [Natural language autoencoders](https://transformer-circuits.pub/2026/nla/index.html)
    train a verbalizer and reconstructor on actual residual-stream activations.
    [Bazzani and Mossing](https://arxiv.org/abs/2611.19507) also test whether
    descriptions help with tasks such as identifying a misleading hint. Try
    designing a pair of prompts where a hint appears in both, yet only one answer
    depends on it. Verify dependence by changing just the hint. Could a judge
    predict dependence from the prompt alone? Measure that baseline before crediting
    a description. The challenge is to define an independent reference when
    “meaning” no longer reduces to checking the larger integer.
    [Mini natural language autoencoders](../../../chapter7_activation_to_language/exercises/part4_mini_natural_language_autoencoders/7.4_Mini_Natural_Language_Autoencoders_exercises.ipynb)
    takes you further into the reconstruction problem.

    **From a shaped actor to a system.** [Goodfire's Features as Rewards](https://www.goodfire.com/research/rlfr)
    studies hallucinations and distinguishes policy improvement from inline
    interventions and selecting among multiple attempts. Our actor gets one
    unaided decision. Sketch a four-cell comparison of SFT and the shaped actor,
    each with and without a selector. Use the same candidate count in both
    selector arms. Which difference can you attribute to training alone?
    [Try a worked comparison](../../guides/skills.md#w34--separate-training-from-candidate-selection).

    **From a head to a feature.** [Anthropic's crosscoder experiments](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html)
    study learned features shared across models and toy factors whose identities
    are known. Our head indices come for free. Imagine instead fitting dictionaries
    independently on both checkpoints. Run the entire matching procedure twice on
    copies of the *same* SFT states with different dictionary seeds. How many “new”
    features would survive that control? Pick a small family of behavioral predictions
    before inspecting hundreds of candidate changes.
    """,
    )


def notebook(solved: bool) -> nbf.NotebookNode:
    book = Lesson(solved)
    for section in (
        opening,
        future,
        wording,
        group_math,
        readers,
        fork_actors,
        diagnostics,
        difference,
        transfer,
    ):
        section(book)
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nbf.v4.new_notebook(cells=book.cells, metadata={"kernelspec": kernel})


def path(solved: bool) -> Path:
    return HERE / f"Readers-and-Rewards_{'solutions' if solved else 'exercises'}.ipynb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare both editions to the source")
    for_check = parser.parse_args().check
    for solved in (False, True):
        text = nbf.writes(notebook(solved)) + "\n"
        if for_check:
            if path(solved).read_text(encoding="utf-8") != text:
                raise SystemExit(f"{path(solved).name} is out of date. Run without --check.")
        else:
            path(solved).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
