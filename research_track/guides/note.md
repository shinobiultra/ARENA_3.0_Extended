# Experiment notes and spaced returns

Keep one small note per experiment. For a quick reading, one sentence about the evidence and one sentence about a control can be enough.

- **Question and control.** Name the figure or comparison, the experimental unit and split, the main effect you expect and one rival explanation.
- **Evidence.** Write the result and its uncertainty, including missing cases and one disagreement you can replay. Record the model and tokenizer revision, hook location, index convention, threshold and exact data available to each reader if those details affect the comparison.
- **Decision.** State the narrowest claim the result supports and the smallest next change that could disprove it. Name the examples that helped you choose the claim. They can't test it any more. Say which parts of a published experiment you matched and which changed. If a public review altered your interpretation, point to the objection and show what changed.

## Come back on a different day

Use the [track reader](../README.md) to find the return already scheduled for a topic. Try the prompt before opening its answer. An answer you recognize after opening the dropdown tells you less than one you can generate yourself.

| Return | What to retrieve | When |
|---|---|---|
| First | The mechanism, result and decisive control from memory | A different day in the reading week, ideally 2–4 days later |
| Second | What changes under a different assumption or condition | Two active weeks later. Week 58 returns in Week 59. |
| Third | A new application with a metric and control | Eight active weeks later for Weeks 1–48, with later topics concentrated in Weeks 56–60 |

The reading starts the cycle at zero returns. Count the first return on a later day, when you can give the mechanism and a control from memory. The five-minute statistics decision and its short variants already fit into the weekly review.

## Follow an idea into a different experiment

Pick a trace and reconstruct the three comparisons before you open it. Keep the question that survived as the setting changed.

<details>
<summary>W28 → W30 → W36 | Selection changes what you measure</summary>

- **W28, later that week.** Reconstruct why a lens given seven chances can report better recall than one given a single layer. Compare a layer fixed on validation with the best of seven, on the same prompts with the same vocabulary and acceptable answers. [J++ Lens guide](lenses.md#j-plus-plus)
- **W30, change the assumption.** Now let the reader abstain. A lower error rate among answered items can come from answering an easier subset. Compare at the same coverage, then freeze the validation threshold and report coverage and errors per original item on the transferred task.
- **W36, transfer.** Imagine seven ways to rank influential training examples. A winning list on a small development sample is a hypothesis. Freeze the ranking rule, refit after deleting its top example and a matched lower-ranked one, and measure badge-induced flips on untouched examples. Keep a separate outcome that should survive both deletions.

</details>

<details>
<summary>W39 → W41 → W47 | Predicting a choice and changing it</summary>

- **W39, later that week.** Reconstruct a case where an early answer predicts the final answer well but stopping early loses accuracy. In the toy run, the two answers agreed 94.47% of the time and the late reading added 4.88 percentage points of accuracy. Score eventual agreement and correctness separately.
- **W41, change the assumption.** Give the same input more internal passes while keeping the one-word readout fixed. Compare a loop that carries its state from pass to pass with one that starts over every time. Predict which result would support the claim that the extra passes use the carried state.
- **W47, transfer.** On matched images, predict separately whether a pre-answer patch readout matches the local object or the later reported noun. Swap only the caption, then only the object, and score answer changes separately from mentions. Use a same-image displaced patch to test localization and keep all comparisons from one scene together. [Matched visual scenes](scenes.md)

</details>

## Keep it to one output

If you miss a return, resume in the current active week. Pick one fragile idea that matters to the current experiment and retry it with a fresh example. Leave skipped prompts behind and reduce new reading when review time runs short.

An article draft can replace that week's write-up and count as a third return. Start with a blank page and reconstruct the principle, one prediction in the new setting and a control that could overturn it before reopening notes, plots or papers. Then verify the facts and label the evidence. Keep it as a private note if that serves the same purpose.
