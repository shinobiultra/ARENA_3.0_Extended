"""Generate the learner and worked versions of the five-experiment notebook."""

import argparse
from dataclasses import dataclass
from inspect import getsource, signature
from pathlib import Path
from textwrap import dedent
from types import FunctionType

import nbformat as nbf

from . import lab


@dataclass(frozen=True)
class Experiment:
    task: str
    hint: str
    solution: FunctionType
    run: str
    debrief: str
    minutes: int = 10


EXPERIMENTS = (
    Experiment(
        r"""
        ## 01 · A feature that survives a change of mind

        Two input signs $a,b$ determine a correct binary answer $y=ab$. A third sign $c$ agrees with $y$ with probability $\rho$ during training. A tanh classifier receives all three signs plus three nuisance coordinates and a bias. Train by binary cross-entropy, freeze the hidden layer, refit **only the readout** on fresh balanced data. A separate ridge probe predicts the hint from fresh balanced states. The test twins differ only in the hint.

        **Your move.** Write `twin_metrics(lg, lb, target)`. Return the fraction of strictly opposite logits and the mean change in the logit signed in the direction of the correct answer.

        **Make a prediction first:** After the refit at 95%, will conflict accuracy and hint decodability both exceed 90%?
        """,
        "Compare the signs, then weight the logit difference by the target sign.",
        lab.twin_metrics,
        "lab.histories(metrics=twin_metrics)",
        r"""
        At 95% training hint reliability, conflict accuracy rises from 4.2% to 96.8%, with hint decodability at 100% in both phases. Flip rate falls from 95.8% to 5.2%.

        The probe reuses the same features and split. Its accuracy cannot measure a change restricted to the readout. Pair flips detect decision changes. A signed shift also counts moves that never cross zero. The probe may decode a signal the readout ignores. A whole-input counterfactual identifies the effect of this cue under this artificial pairing. It has not located an MLP circuit.

        **Go further.** Sweep training steps [20, 80, 220, 800], retaining the same seeds. Plot individual seeds and the first checkpoint above 90% conflict accuracy. Replace the readout intervention with joint training. Compare feature recovery and flip rate. Relate this to [data and misalignment](https://alignment.anthropic.com/2026/pretraining-misalignment/).
        """,
    ),
    Experiment(
        r"""
        ## 02 · Can one Jacobian describe every example?

        A small causal residual block uses $g_u=h_u+\tanh(W\bar h_{0:u})$, averaging the inputs up to and including output position $u$. Column convention. A frozen map $J$ averages the **sum over reachable outputs** of each source Jacobian, averaging sources and prompts. It is an average sensitivity. A Jacobian at the current prompt, a prediction of finite replacement effects and a vocabulary lens each answer different questions.

        **Your move.** Implement $\partial g_u/\partial h_t$ including the skip.

        **Make a prediction first:** Which is more accurate for predicting the change at position 3 from a tiny change at position 1, the broad average or a pair-specific average?
        """,
        "The prefix mean contributes a factor of 1/(u + 1). The skip contributes an identity at t=u.",
        lab.jac,
        "lab.j_trial(jacobian=jac)\nlab.filtering_trial(jacobian=jac)",
        r"""
        At scale .001, the local Jacobian gets relative error .00017 and the pair-specific mean .284. The mean over all positions gets 5.219. At scale 2, the local approximation’s error rises to .352.

        A residual path to the *same* position contributes an identity. Summing future derivatives mixes destinations. Failure on one destination is compatible with a useful [J-Lens](https://transformer-circuits.pub/2026/workspace/index.html) readout. The toy vocabulary uses random unembedding weights. Its winners carry no semantics.

        **A component of [J++](https://github.com/safety-research/jpp_lens).** In `filtering` the four clusters use normalized toy states, ordinary Jacobians and signed ridge weights fitted on labels for an intentionally different task. After fitting there is one map. No token routing. Compare a rescaled mean, a fully supervised linear map and shuffled-label controls. Repeat across 20 seeds. The published method uses modified backward rules, a different labeling objective, compression and token filtering. This is a component study. Conclude nothing about the real ranking from these errors.
        """,
    ),
    Experiment(
        r"""
        ## 03 · A beautiful label on an unused feature

        A simulated visual token and an independent caption each refer to one of four classes. The answer rule adds the caption vector to a weighted visual vector. A small context bank has eight noisy examples per class. Change only how much the answer uses vision.

        **Your move.** Implement cosine retrieval for batches of row vectors, including a zero-norm guard. Use the first index on ties.

        **Make a prediction first:** Can changing visual weight from 0 to 2 increase the answer flip rate while leaving retrieval accuracy unchanged?
        """,
        "Normalize both sets of vectors before using their dot products as cosine scores. A zero vector stays zero.",
        lab.neighbours,
        "lab.retrieval_trial(nearest=neighbours)",
        r"""
        Retrieval stays at 100% as visual weight rises from 0 to 2. The answer flip rate goes from 0% to 99.5% under matched visual replacements with the same noise and caption.

        Deleting all entries of a class makes success on that class impossible by construction. A shuffled bank is one random draw, so its score need not equal 25%. A zero query has no direction, yet argmax still returns something. Add abstention and plot coverage versus accuracy. The answer flip test replaces visual class while preserving noise and caption. It directly tests the toy readout.

        **Go further.** Add a shared background coordinate that influences the visual state and text bank. Shuffle within scene and between scenes separately. On a real VLM keep the visual positions separate from all caption and generated tokens. Cross physical object presence with previous conversational suggestion.
        """,
    ),
    Experiment(
        r"""
        ## 04 · GRPO can learn a perfect mistranslation

        Let $h$ be a noisy basis vector with true label in {red, blue, green, yellow}. A policy emits one word. A fixed reconstructor maps this word back to a prototype. Compare a correct dictionary and a cyclically shifted one. Minimize reconstruction error by sampling **eight words per state**, scoring $r=-\log(\lVert h-D(w)\rVert^2+10^{-8})$, then taking three clipped policy steps against a frozen rollout distribution. An exact categorical KL term anchors the policy to its initial distribution.

        **Your move.** Compute advantages per row using population SD and a small epsilon. Derive the signs of the gradient when the ratio is above 1.2 for positive and negative advantage.

        **Make a prediction first:** Can the shifted decoder reach the same reconstruction error as the matching decoder while reversing the outcome on external word meaning?

        With the shifted decoder fixed, predict what changing the KL weight `beta` will do when each state has just one sampled word. Then predict what changes with eight samples per state.
        """,
        "Keep row statistics as columns for broadcasting. Use epsilon 1e-8.",
        lab.advantages,
        dedent("""
        lab.grpo_trial(group_advantages=advantages)

        beta_panels = {
            (groups, beta): lab.verbalize(
                seed=2, offset=1, groups=groups, beta=beta, group_advantages=advantages
            )
            for groups in (1, 8)
            for beta in (0.025, 0.5)
        }
        print()
        print("Shifted decoder, seed 2 | start → end")
        for (groups, beta), (before, after) in beta_panels.items():
            print(f"groups={groups}, beta={beta:g} | squared error {before[0]:.4f} → {after[0]:.4f}"
                  f" | semantic top-1 {before[1]:.0%} → {after[1]:.0%}"
                  f" | true-word probability {before[2]:.4f} → {after[2]:.4f}")
        """).strip(),
        r"""
        Expected squared error ends around .075 in both arms. External semantic top-1 is 100% with the matching decoder and 0% with the shifted one.

        With a cyclic permutation, every class has the wrong word under an independent dictionary. The policy has a real incentive to learn the permutation. We planted this conflict deliberately. The experiment is an existence proof. It yields no frequency estimate for real verbalizers. In [Anthropic's open-model NLAs](https://transformer-circuits.pub/2026/nla/index.html), the reconstructor is trained too and the policy emits sequences.

        With one sampled word, subtracting its own reward as the group mean gives zero advantage. The policy also starts at its KL reference, where the KL gradient is zero. This no-learning control keeps squared error at 1.8088 and semantic top-1 at 100% for both KL weights on seed 2.

        With eight words per state, the shifted decoder gives the policy a learning signal. On the same seed, increasing `beta` from 0.025 to 0.5 raises final squared error from 0.0750 to 0.1573 and raises the true word's mean probability from 0.0018 to 0.0313. Semantic top-1 is still 0% at both settings. A probability shift can be real even if the winning word stays wrong.

        **Go further.** Keep `groups=8` and sweep `beta`, using the one-word group as a no-learning control. Freeze an external dictionary before comparing reconstruction and semantic scores across more seeds. Then introduce unseen object–color combinations or allow abstentions. An actual language model could use shared conventions unavailable to a naive evaluator.
        """,
    ),
    Experiment(
        r"""
        ## 05 · What changes when the trace gets shorter?

        A repeated scalar update accumulates noisy evidence and a random cue. Each extra pass reuses the state. Change the trace available to a monitor separately from the number of passes. Label an event when **removing the cue** changes the final sign for a matched initial state. Fit simple linear scores, set thresholds using validation negatives and evaluate untouched examples. The intended validation false-positive rate is at most 5%. Discrete scores may leave the entire budget unused.

        **Your move.** Reuse the seeded initial state and evidence. At step $k$ starting at zero apply $s'=\tanh(0.75s+0.44e+\lambda c\,0.9^k)$. Return the states after updates as [batch,passes], target and cue.

        Keep the default evidence aligned with the target. For the sensitivity test, if `misleading_evidence` is positive, draw one more uniform value per example after drawing the initial states. Reverse the evidence on rows whose draw is below that probability. Both cue conditions must see the same reversals.

        **Make a prediction first:** When we change from five to eight passes, must internal monitor recall rise if answer accuracy improves?
        """,
        "Use lab.rng(seed) to draw target signs, evidence magnitudes uniformly between .4 and 1, cue signs and initial state from N(0, .5²), in that order. Multiply evidence magnitudes by target signs.",
        lab.iterate,
        "lab.loops_trial(trajectory=iterate)",
        r"""
        Test answer accuracy rises from .594 at five passes to .754 at eight. Internal recall falls from .516 to .509. Test false positives can exceed the 5% validation target.

        `nan` precision means no alerts. The short reader gets only the final sign relative to itself, a deliberately constant feature. The answer-only baseline also sees the untransformed sign. The full trace is a sequence of state sign agreements with the final answer. The internal score sees magnitude and cue alignment. These are unequal information budgets. Actual textual CoT is absent.

        At two passes the cue causes 2,388 errors and corrects 116 answers on the 6,000 test cases. At five and eight passes the cue-free run gets every answer right, so all 2,435 and 1,479 changes respectively are errors. An error detector would look like a perfect reliance detector here. Does that equivalence survive when the evidence itself can mislead?

        Try `from functools import partial` and `lab.monitor_trial(5, trajectory=partial(iterate, misleading_evidence=0.20))`. The cue now causes 1,958 errors and corrects 490 answers. The event tracks a change caused by the cue. Its effect on accuracy depends on the paired outcomes.

        **Go further.** Add an output margin and cue identity baseline. Test an early monitor before final output. Freeze a threshold and transfer to new pass counts. Compare time per item, false alarms, prevalence and precision. Read [Reasoning Theater](https://www.goodfire.com/research/reasoning-theater) and [monitorability across the lifecycle](https://openai.com/safety-alignment/cot-monitorability-model-lifecycle/).
        """,
    ),
)

INTRO = """
# Where did the answer come from?

A training run teaches a classifier to follow a hint. After you refit its final layer, a probe
can still detect the hint on every held-out example. What else would you need to show that the
classifier still uses it?

In these five synthetic CPU experiments you will:

- Compare a probe to matched input twins and measure what changes when only the readout is refit.
- Check Jacobians against real perturbations and look for the limit of a shared linear map.
- Intervene on a visual readout, a word decoder and a recurrent cue while preserving matched controls.

You should be comfortable with NumPy arrays, linear algebra and basic classification. The five
runs take a few seconds with one BLAS thread. Allow around an hour for the exercises.
"""


def notebook(solved: bool) -> nbf.NotebookNode:
    cells = []

    def markdown(cell_id: str, source: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip(), id=cell_id))

    def code(cell_id: str, source: str) -> None:
        cells.append(nbf.v4.new_code_cell(dedent(source).strip(), id=cell_id))

    markdown("intro", INTRO)
    instructions = (
        "Run each worked implementation and its checks before reading the output."
        if solved
        else "Replace each `raise NotImplementedError`, then run its check cell. The experiment "
        "runs after the check passes. Open the worked notebook when you want to compare."
    )
    markdown(
        "setup",
        "## Setup\n\nUse the repository Python environment and run the notebooks from this "
        f"directory or the repository root. {instructions}",
    )
    code(
        "imports",
        """
        import sys
        from pathlib import Path

        root = next(
            directory
            for directory in (Path.cwd(), *Path.cwd().parents)
            if (directory / "research_track" / "labs" / "lab.py").is_file()
        )
        sys.path.insert(0, str(root))

        import numpy as np  # noqa: F401 (used when you implement the exercises)

        from research_track.labs import exercise_checks, lab
        from research_track.labs.lab import rng  # noqa: F401 (used when implementing iterate)
        """,
    )
    for experiment in EXPERIMENTS:
        name = experiment.solution.__name__
        title, task = dedent(experiment.task).strip().split("\n\n", maxsplit=1)
        markdown(
            f"{name}-task",
            f"{title}\n\n"
            f"> Difficulty 🔴🔴⚪⚪⚪  \n> Importance 🔵🔵🔵🔵⚪  \n"
            f"> You should spend up to {experiment.minutes} minutes on this exercise.\n\n"
            f"{task}\n\n"
            f"<details><summary>Hint</summary>\n\n{experiment.hint}\n\n</details>",
        )
        if solved:
            code(f"{name}-attempt", getsource(experiment.solution))
        else:
            code(
                f"{name}-attempt",
                f"def {name}{signature(experiment.solution)}:\n    raise NotImplementedError",
            )
        code(f"{name}-run", f"exercise_checks.check_{name}({name})\n{experiment.run}")
        markdown(
            f"{name}-debrief",
            "<details><summary>Help - how should I interpret this?</summary>\n\n"
            f"{dedent(experiment.debrief).strip()}\n\n</details>",
        )
    markdown(
        "play",
        """
        ## Try it yourself

        Make the cue perfectly predictive during training and compare the probe and flip rate before
        and after doubling the number of training steps. Use the same seeds. How would you test if
        another model layer could recover the task rule?
        """,
    )
    code(
        "try-history",
        """
        exercise_checks.check_twin_metrics(twin_metrics)
        for steps in (220, 440):
            before, after = lab.history(seed=0, correlation=1.0, steps=steps, metrics=twin_metrics)
            print(steps, "steps | hint probe and flip rate before:", before[[0, 2]].round(3))
            print(steps, "steps | hint probe and flip rate after: ", after[[0, 2]].round(3))
        """,
    )
    markdown(
        "bonus",
        """
        ## Bonus

        A reader predicts a cue accurately, its descriptions reconstruct the state, and its score
        predicts the final answer. Draw one causal graph where all three facts hold and the cue has
        no path to the answer. State a matched intervention that would falsify that graph.
        """,
    )
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="check the generated notebooks for drift"
    )
    args = parser.parse_args()
    for edition, solved in [("exercises", False), ("solutions", True)]:
        path = Path(__file__).with_name(f"Five-Experiments_{edition}.ipynb")
        generated = nbf.writes(notebook(solved)) + "\n"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != generated:
                parser.exit(
                    1, f"{path.name} differs from its generator. Rebuild without --check.\n"
                )
        else:
            path.write_text(generated, encoding="utf-8")


if __name__ == "__main__":
    main()
