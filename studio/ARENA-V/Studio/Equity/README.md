# Equity · Which occupation gets a vote?

[Start the lab](01-Markers.ipynb) · [Paper walk](Walk.md) · [Worked notebook](01-Markers-solutions.ipynb) · [Optional finale](Six.md) · [Provenance](Sources.md)

A historical text-to-image study reports the same system ordering under two automatic readers. If we pooled marked descriptions across occupations separately for each reader, would the ordering survive for both? You have the published percentages and no access to the images. Make the strongest claim you can defend.

Start with stops 1–2 of the paper walk. Write three predictions before opening the worked notebook. Allow roughly 150–190 minutes for the nine exercises, plus 35–40 minutes for the reading. You need conditional probability and basic NumPy. The optimization arguments are developed in the lab.

| Stage | What to bring to review |
|---|---|
| 1–2 · 30 minutes | A table audit and a two-job counterexample with the same overall coverage |
| 3–4 · 45 minutes | Sharp limits, a proof using a price for marked texts and a sensitivity curve in total variation |
| 5–7 · 55 minutes | A falsifiable counting hypothesis and a multiple-choice knapsack recurrence for the pooled fraction |
| 8 · 25 minutes | Certificates, a figure caption with explicit assumptions and a design for testing the reader itself |
| 9 and defense · 15 minutes | A stronger test that uses every VQA column, including the grand averages |
| [Optional finale](Six.md) · 15 extra minutes | A constructive test of what exact system totals and unrounded job shares would tell you |

**Short route.** Stop after exercise 3. Prove the bound and explain what the actual study would need to report to remove the ambiguity. For a second session, use 4 and 5–9 to challenge the plausibility of the extreme allocations in two different ways.

## Run locally

Use a fresh Python kernel with the [Studio requirements](../requirements.txt). Open the notebook from this directory, Studio or the project root. Final notebook outputs are cleared. The lab runs offline on one CPU thread. The only required inputs are the three small local CSV files. No images, prompts, biographies or model calls enter the computations.

After defending your answers, run the independent exact check from this folder.

```bash
python certify.py
```

The Python standard library suffices. The check verifies the frozen records, recomputes the continuous limits from scalar bounds, establishes one total variation threshold and verifies twelve finite endpoints across two scenarios by a different algorithm. The [source ledger](Sources.md) explains how to replay the transcription against a local copy of the exact paper edition. The paper walk includes a [proof guide](Walk.md#check-a-proof-without-rerunning-the-optimizer).

For the [optional finale](Six.md), run `python check_orders.py` from the same directory. This [independent verifier](check_orders.py) checks each proposed allocation directly, with no optimization or external packages.

<details><summary>Instructor checkpoints after the predictions</summary>

* An equal-weight mean over supported occupations recovers all six system-level marker fractions. One common complementary averaging rule cannot explain the printed VQA average row.
* In the continuous scenario, the worst caption gap between Stable Diffusion V1.4 and V2 remains positive by 1.677 points. A shift of about 3.335% of marked-job probability mass per system suffices for a VQA tie under independent reweighting.
* The hypothetical 210-trial counting design fails in 11 caption cells. Under this counting model for VQA, one DALL-E 2 schedule gives 13.680% pooled F and another 44.375%. Both round to a 21.95% equal-job F mean. Under a stricter disjoint-answer scenario, each of the three systems can rank first or last while reproducing all VQA entries if mixed grand-average conventions are allowed. The actual counts remain unknown.
* The finale constructs **all six pooled VQA orders** at one fixed set of hypothetical marked totals under that stricter scenario. Every exact conditional job share stays unchanged. Even releasing those totals and shares could leave the ranking unresolved because the job-level marked counts supply the missing weights.
* The study concerns lexical behavior on historical generated scenes. It cannot identify personal identity, a generator's internal mechanism, discrimination against real people or current system behavior.

</details>

## Come back without notes

| Day | Problem | Credit requires |
|---|---|---|
| 1 | Why can 0/0 and 0/100 change an audit in different ways? | A concrete denominator and the effect on both macro and pooled targets |
| 7 | Prove why a shared upper bound on marker coverage per job limits the worst possible shift. | A feasible allocation and a matching price bound |
| 30 | Can a table match every occupation percentage yet give no feasible overall count? | An invented pair of menus and a global total that fails reachability |
| 90 | A speech recognizer changes the occupational terms in its transcripts after an intervention. What must be preserved? | A matched recording design, paired transitions, a coverage endpoint and an independent comparator |

For the related distinction between a judge's calibration and the population to which it is applied, see [Disparities](../Disparities/README.md). For a test of causal pathways, see [Fairness](../Fairness/README.md).
