# Would you sign the figure?

A chart reader loses its legend. An assistant’s draft says that restoring a single internal update recovers **79.2%** of the lost score. All four submitted tests pass. Before you spend a week collecting more data, can you decide whether this figure should appear in a paper?

[Start the closed-book notebook](01-Referee.ipynb) · [Worked review](01-Referee-solutions.ipynb) · [Local evidence checker](evidence.py)

**Week 10 · 110–145 minutes · one CPU thread.** Bring array indexing, dot products and ordinary Python assertions. No GPU, network, model download or subscription is needed. The draft, results and model traces are deliberately constructed for teaching. They do not measure the performance of any AI product.

**Before opening the notebook.** In [the study desk](../../STUDY.html), use **Experiment → Build a counterexample**. Spend five minutes constructing evidence that a claimed guarantee fails, while preserving all of its reported averages. Say what assertion would catch the mistake. All four miniature cases are synthetic.

## Start here

Use the [Studio environment](../requirements.txt). Keep this directory together. From this folder, run `python evidence.py` to check the case files, then open the exercise in a fresh Python kernel. The script’s default mode reveals no answers. In the first pass, leave the worked notebook and the inside of the script closed.

| Time | Deliverable | Rule |
|---|---|---|
| 0–15 min | Forecast and claim in your own words | Separate the trial, chart, answer and score. |
| 15–50 min | Four failing tests with hand-checked fixtures | Preserve the first test suite before making repairs. |
| 50–80 min | Four repairs and eight deliberately wrong alternatives | Accept valid implementations too. An indiscriminate rejection earns no credit. |
| 80–100 min | A stress test across 256 valid file orders | Verify invariance question by question. Account for undefined results. |
| 100–130 min | Intervention accounting and a precision witness | Reconstruct the score by another route. Show when the available evidence cannot determine a sign. |
| Last 10 min | Six-sentence referee note | Sign the note before revealing the exact check. |

For a shorter two-meeting version, stop at the four red tests and reconvene with the same test suite. For the final check, run `python evidence.py --reveal`. It replays every cumulative repair and all 256 file orders with Python’s exact fractions. It uses scalar product expansions and signed squared comparisons for the selector. It imports no notebook code. Both routes rely on the same measurement contract, so agreement cannot establish that the contract answers a deployment question.

### What the archive means

- [charts.csv](charts.csv) defines 16 synthetic charts and a fixed development or exam assignment per chart. Each has two text queries, one for Ash and one for Elm. The two colored lines move in opposite directions. The legend specifies which line belongs to Ash. Elm takes the other. The answer is the sign of the later reading minus the earlier one.
- [clear.csv](clear.csv) and [hidden.csv](hidden.csv) give states before and after a residual write for the same 32 questions. Each row has three incoming and three outgoing scalar values, ordered trend, binding and offset. The query has already entered the state. The visible branch names are hypotheses about function. The chart and gauge together identify the input.
- The states were chosen by hand to distinguish measurement rules. They are small multiples of one eighth. The plotted chart illustrates the input. The supplied states and a frozen mathematical reader specify the system on these finite examples. There is no model claiming to map arbitrary pixels to those states.
- The case loader checks exact source digests after normalizing line endings. These checks detect unintended changes to the teaching fixture. The script and data come from one author. A real research archive also needs provenance independent of its own assertions.
- All students receive all files. The split exists to test whether a **computation** depends on held-out results. It cannot provide a blinded assessment of your own research choices. In a real study, restrict access to the final panel, freeze the analysis and record which alternatives were inspected.

## Assessment

Give each row up to two points. Award one for an accurate verbal explanation and a second for an independent executable check or a specific observation that would reverse the claim. A passing test that merely repeats the candidate’s formula earns no second point.

| Two points each | What a strong answer shows |
|---|---|
| Identity | Correct pairing survives arbitrary record order and rejects changes in multiplicity. |
| Intervention | A genuine null and a nonzero transfer discriminate a write from a whole state. |
| Selection | Unavailable outcomes cannot change a choice, including through preprocessing. |
| Measurement | The same query roster and tie convention survive the whole comparison. |
| Counterevidence | Alternative bugs fail. A different correct algorithm still passes. |
| Scientific limits | The student explains both the interaction and a case of irreversible information loss. |
| Judgment | The signed memo names a weaker defensible claim and a falsifying control. |

**For the seminar chair.** Ask for a revision whenever identity, intervention, selection or measurement lacks an executable witness. Then ask which one of those defects the original tests would have caught. An articulate repair without a discriminating test is unfinished.

## Working with an assistant after the first pass

A useful division of labor depends on who can independently check an answer. Keep an audit trail with the committed claim, assistant or tool version if used, permitted inputs, suggested change, deciding test and final wording. Do not copy private logs into a hosted service.

| Candidate delegation | Researcher’s responsibility |
|---|---|
| Generate small artificial inputs and alternative implementations | Specify what must remain invariant. Derive a few expected outputs by hand, including undefined cases. |
| Refactor the calculation or accelerate a replay | Compare signed per-example outputs against a simple independent implementation. Verify precision near decisions. |
| Summarize a table or suggest a rival explanation | Reopen the primary source and verify the split, unit, exclusions and exact intervention. Decide which observation would change the interpretation. |
| Draft a methods paragraph or figure caption | Retain failed runs and inconclusive results. Reconcile all denominators and personally sign the claim. |

A small prompt for a second reviewer is enough. “Using this mathematical contract and fictional two-row fixture, propose two plausible wrong implementations and a differently structured correct one. For each, predict the smallest input that distinguishes it. Leave the held-out results out of the conversation.” Read proposed code before executing it in an isolated offline session. Keep the tests written before the critique. Record new tests separately.

## Three primary readings after your defense

The published figures below are author reports. They provide tests of your reasoning about the exercise. The exercise archive contains none of their evaluation data.

**1 · Who checks the reference?** In [Liu et al., EvalPlus v3, pp. 6–7, Tables 2–3](https://arxiv.org/pdf/2305.01210v3#page=6), compare the greedy column with the columns selected over temperatures. On the GPT-4 row the greedy pass rate changes from 88.4% to 76.2%. That is a 12.2-point decline. On [p. 9, the discussion of incorrect ground truth](https://arxiv.org/pdf/2305.01210v3#page=9), the authors describe 18 defects among the 164 original reference solutions, including three performance issues. The reference solutions themselves were reviewed and changed. Explain why the two headline percentages alone cannot isolate the effect of adding more tests. Distinguish mutating **test inputs** on p. 4 from mutating **programs** on p. 5 and in this practicum.

<details><summary>One final audit of a published table</summary>

Cover the caption of [Table 4 on p. 8](https://arxiv.org/pdf/2305.01210v3#page=8). Copy the average number of HumanEval+ tests from Table 2 on p. 6. Now reveal the caption. Which count should you rely on?

In this edition the table prints **764.1** while the caption cites Table 2 and gives **774.8**. Adding the published HumanEval average of 9.6 to 764.1 gives 773.7, leaving a discrepancy of 1.1. Rounding three one-decimal quantities could explain at most .15. Neither the cause nor the correct denominator is established by the text. Request the versioned task manifest and the rule for including base cases. Keep this count question separate from the observed pass-rate comparison.

</details>

**2 · When does a changed metric change the circuit?** In [Zhang and Nanda v2, pp. 4–5, Table 1](https://arxiv.org/pdf/2309.16042v2#page=5), fix the Gaussian noise corruption and compare the Name Mover column. The reported counts are 0/3 detected under probability and 1/3 under logit difference. Ask which other choices, including the detection rule, are still involved. Return to this case and distinguish a signed margin, a strict answer and a statement that a branch is necessary. For a transfer to a trained image model, continue to [Binding 02](../Binding/02-Patching.ipynb).

**3 · Did help save time?** In [Becker et al. v2, Figure 1 and §§2.3–3.1](https://arxiv.org/pdf/2507.09089v2#page=2), 16 experienced developers completed 246 issues. The developers forecast 24% less time with AI assistance, whereas the study estimated 19% more time when AI was allowed. Check the time estimand on p. 6 and the distinction between adjusted and raw estimates on p. 8. This is a result for the studied tasks and early-2025 tools. To evaluate your own review workflow, randomly assign comparable unseen cases to unaided and assisted conditions. Record time through final verification, missed defects and false accusations. Repeating this same case with an assistant would mix assistance with prior exposure.

## Return without the answer key

- **Tomorrow**, construct one legitimate implementation unlike your own. Which parts of your test suite determine mathematical output and which merely enforce coding style?
- **Next week**, suppose a collaborator re-exports every chart with a new filename and keeps one version in each fold. A unique-key test still passes. Name the source-level grouping record you need before claiming a fresh evaluation. Revisit [selection under a finite null](../Inference/02-Selection.ipynb).
- **At the next project pitch**, bring a claim that would survive a different metric and one that would fail. State why either result matters. Try [the research defense](../Research/Defense.md) with a peer playing the skeptical author.
