# The first six hours

**Open [the eight-page workbook](ARENA-First-Week.pdf) beside [the study desk](../STUDY.html).** Work through sessions 1 to 5 before opening the answers on page 6. In session 6, practice defending the figure on page 7. Save a separate local copy if filling the fields. No study history is prefilled.

| Session | Minutes | What to bring to a meeting |
|---|---:|---|
| 1 · Intervene in CLIP | 45 | Three predicted changes in the logit margin and a non-additive explanation |
| 2 · Differentiate a modern block | 75 | A shape-correct RMSNorm backward pass with a boundary check |
| 3 · Inspect the four scores | 45 | One average that passes and one display that fails |
| 4 · Read a refusal lineage | 75 | Two conflicting differences and the missing records that would settle them |
| 5 · Audit unwanted exposure | 60 | Three rates and a bound on the unobserved gap |
| 6 · Defend a claim | 60 | One forecast, a figure, a rival and a meeting note |

**Optional return, 45 minutes a week later.** For a blind attempt, do [Labels](Labels.ipynb) through §2 before looking at page 8. You can then score your original predictions in §3. If you have already seen page 8, label this step a reconstruction. Reserve a new prediction for [the order test](Order-design.md). The [key](Labels-solutions.ipynb) has five completed functions. [Oral](Oral.md) gives a hand calculation. [Results](Results.md) reports the actual measurements from both extensions. This is a separate workbook pair outside the 98 indexed Studio labs. Use NumPy in the [same Jupyter environment](../Studio/README.md).

## Check the evidence

Inside this directory, the following commands run on the supplied data without a model download.

```bash
python recover.py
python audit.py
python order_audit.py
python checks.py
```

The first command compares the fitted axis to [the original measurement](../Studio/Visibility/v500.npz) and recomputes the 96 points on page 7. Use `--csv page7.csv` to save a new table. The other scripts check two subsequent measurements on disjoint layouts. Everything needed for those checks is in this directory.

[Forecast](Forecast.md) and [the second design](Order-design.md) were written before the corresponding measurements. The two text records show local clock readings and digests, with no external timestamping authority. The notebook and numerical analyses were completed after the designs. The original prediction calls a perfect-layout target “stronger.” It measures consistency, and neither event implies the other. The counterexamples in the notebook matter.

### Optional new forward passes

The computed arrays suffice for the entire workbook. To reproduce them from pixels use the [Visibility setup](../Studio/Visibility/README.md). These commands download the pinned unmodified SmolVLM-500M-Instruct files if absent. For a fully local run append `--weights DIRECTORY` pointing to the model snapshot. The recorded CPU runs used the thread counts below. The capture scripts require new output filenames. Run with assertions enabled.

```bash
python replicate.py 500 fresh-local.npz --threads 3
python audit.py fresh-local.npz
python replicate_order.py 500 order-local.npz --threads 1
python order_audit.py order-local.npz
```

The recorded OS was Linux with Python 3.12, torch 2.16.0+cpu, transformers 4.57.3, Pillow 13.0.0 and NumPy 2.3.5. Local replay may differ by device and implementation. Compare literal winners and signed gaps before comparing summary counts. A changed sign near zero should trigger a precision check. Model outputs here refer to a single next token after the specified prefix. No free generation or safety filter was tested.

### A closed-book schedule

- **Day 1.** Derive $x^\top \nabla_x L$ for RMSNorm. Explain why the gradient need not be orthogonal to the input when epsilon is positive.
- **Day 7.** Recover the two ways of counting a perfect result in `Labels.ipynb`. Pick a counterexample to using either as a substitute for the other.
- **Day 30.** Derive the even and odd effects of an answer-key exchange. Does a constant shift of one letter cancel in a readout that takes the largest alternative on each request?
- **Day 90.** Move this design to an appropriate-abstention or fairness question. Name the unit of inference, the protected comparison, how withholding enters the denominator and one control for the way the model has to express its choice.

Add R01 to **Review → Landmark papers** for a separate, automatically scheduled sequence on the single-direction refusal paper.

## Tutor notes for the six sessions

- **On gradients.** The first term in the backward pass treats the normalization scale as constant. The second follows its dependence on every input. For $d=1$, $x\ne0$ and zero epsilon they cancel exactly, an excellent check for an omitted path.
- **On extra information.** The fitted question offset uses the known question and a training estimate. Removing the mean question effect separately in each held scene consumes counterfactual requests. Compare [what each observer sees](../Studio/Visibility/Offset.md).
- **On the reading.** Arditi et al. §5 studies **one** adversarial example across 128 requests in its focused analysis. A fresh adversarial example tests variation in the modification. More requests for the same modification answer another question. See [meeting 3](../Studio/Refusal/Lineage.md) for the comparison and [the release audit](../Studio/Refusal/Scorecard.md) for the two GPQA entries.
- **On missing evidence.** The workbook bounds assign the withheld candidates every compatible binary status. The delivered estimates are fixed only for that arithmetic exercise. A real study also propagates uncertainty in those estimates.
- **On correlation.** Both within-color correlations on page 7 are negative. Color alone cannot account for all association in this finite sample. Layout and color can still account for much of the pooled correlation. Resampling scenes separately would break the pairing and imply more independent layouts than the design supplied.
- **On the largest competitor.** Adding a constant to the hidden logit leaves its contrast unchanged. Adding a constant to one of two color logits can change which color wins on individual trials. The contrast of a maximum need not equal the maximum of the contrasts.
