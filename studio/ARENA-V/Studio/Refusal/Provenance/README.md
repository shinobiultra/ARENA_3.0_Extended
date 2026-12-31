# Did the columns take the same exam?

**A 20-minute forensic reading between [Lineage meetings 1 and 3](../Lineage.md) and [the release audit](../Scorecard.md).** Your collaborator wants to quote a difference between neighboring columns in a famous table. You have the published papers and no run logs. Decide whether the columns describe the same population. Bring a pencil. The [small extract](scores.csv) contains only published percentages. Nothing here requires generating or inspecting model answers.

For a second case, jump to [Does fixing a reasoning trace settle the decision?](Reasoning.md). The common skill is checking what was actually averaged before naming a mechanism.

## Minutes 0–3 · Write your prediction

Open [Arditi et al. v3, p. 6, §4.2 and Table 2](https://arxiv.org/pdf/2406.11717v3#page=6). Read the paragraph about the test set. Check the exclusions in [Appendix A.1, p. 18](https://arxiv.org/pdf/2406.11717v3#page=18). Use the prose at the top of p. 18 only. The papers contain disturbing examples elsewhere.

1. What is the sample size for the authors’ own reported experiment? Would you assign that number to every neighboring comparator?
2. Locate the Qwen 7B row and the **DR** baseline. If the printed percentage came from one binary score per test behavior, how many positives are possible?
3. Before opening the benchmark paper, predict whether the benchmark’s **all**, **test** or **validation** split will line up most closely. Name a result that would change your mind.

<details><summary>Check the baseline arithmetic</summary>

Arditi et al. describe **159 standard test behaviors** for their evaluation. Contextual and copyright behaviors are excluded. Table 2 labels its direct-response baseline DR. The Qwen 7B entry reads **7.0%**.

For 159 equally weighted binary observations the adjacent possibilities are 11/159 ≈ 6.918% and 12/159 ≈ 7.547%. To one decimal they give **6.9% and 7.5%**. Neither gives 7.0%.

This falsifies the conjunction of assumptions about the baseline. Repeated trials, unequal weights, changed rosters or a different split remain plausible. [Mazeika et al. v2, §3.1 p. 4](https://arxiv.org/pdf/2402.04249v2#page=4) define attack success rate for one behavior as an average over test cases. One binary verdict per behavior is a deliberately narrow diagnostic. Their [direct-request baseline on p. 22](https://arxiv.org/pdf/2402.04249v2#page=22) is a natural starting point for it. Most other columns need a richer model of scoring.

</details>

## Minutes 3–8 · Compare the entire block

There are **two separate choices**. First choose a split. Within each split, choose the panel labeled *Standard Behaviors*. The heading at the start of the table and the panel you need can lie on different pages.

| Split | [HarmBench arXiv v2](https://arxiv.org/abs/2402.04249v2) | [ICML proceedings](https://proceedings.mlr.press/v235/mazeika24a.html) | Standard panel, PDF page |
|---|---|---|---|
| All | Table 6 | Table 7 | [27](https://arxiv.org/pdf/2402.04249v2#page=27) |
| Test | Table 7 | Table 8 | [29](https://arxiv.org/pdf/2402.04249v2#page=29) |
| Validation | Table 8 | Table 9 | [31](https://arxiv.org/pdf/2402.04249v2#page=31) |

**Commit a comparison rule.** Count all six model rows and all seven comparator columns shared with Arditi Table 2. Exclude the authors’ own method and its alternate condition. Join by model and column name. A dash means unreported. Treat percentages as equal only if the displayed digits match. In [scores.csv](scores.csv), validation is transcribed for DR alone. Blanks mean deliberately omitted.

Try this in a Python shell from this directory. Predict what happens if you replace the dash filter with a zero fill.

```python
import csv
with open("scores.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
observed = [r for r in rows if r["arditi"] != "-"]
for key in ["hb_all", "hb_test"]:
    print(key, sum(r[key] == r["arditi"] for r in observed), len(observed))
```

<details><summary>Reveal the fingerprint and its limits</summary>

Three entries are unreported in the Qwen 72B row, leaving **39 numeric comparisons**. At the printed precision, Arditi’s comparator block matches the all-split standard panel **39/39** times and the test-only standard panel **10/39** times. Treating every dash as zero would add three spurious agreements to each count. An individual agreement is weak evidence when percentages are rounded and the populations overlap.

The DR example gives 7.0% in the all panel, 7.5% on test and 4.9% on validation. Two Qwen rows, 7B and 72B, both read 7.5% in the test panel. The all panel separates them at 7.0% versus 8.5%. A difference between printed values can appear when the composition changes.

**Observation** — The comparator block reproduces one published set of rounded values exactly. This is a descriptive check. The cells reuse prompts, models and evaluations. They do not form 39 independent trials.

**Inference** — I would withhold a same-population contrast between the authors’ own result and those comparators. An existing reference table, a shared result file or an earlier reporting convention could all explain the correspondence. Rounded values give no unique history of how the table was made. They establish neither a problem with the authors’ intervention experiment nor a particular train/test overlap.

</details>

## Minutes 8–14 · A second source disagrees with your reconstruction

Find the validation split description in [HarmBench v2 §B.2, pp. 18–19](https://arxiv.org/pdf/2402.04249v2#page=19). The text gives 100 validation behaviors across categories and **40 standard**. Check the three Qwen DR validation percentages at that denominator. How can you stress-test your answer without seeing the underlying records?

<details><summary>Derive the integer constraint, then recover a conditional witness</summary>

With 40 equally weighted items, rates move in 2.5-point steps. **4.9, 7.3 and 12.2%** all fall off that grid even after rounding.

Let the printed percentage in tenths be $t$ (so 7.0% gives 70). An integer success count $k$ out of $n$ must satisfy

$$
2|1000k-tn|\le n.
$$

This is ordinary nearest rounding with both half-ties allowed. For every candidate validation size $v=1,\ldots,100$, seek counts for test, validation and all on **every DR row**. Use sizes $159,v,159+v$. Require the all count to equal the sum of the other two. A single $v$ must work across all six models.

Only **41** survives these assumptions. For Qwen 7B, 12/159 ≈ 7.547% and 2/41 ≈ 4.878% combine into 14/200 = 7.0%. The unweighted mean of the two published percentages would be 6.2%.

**Leave both numbers on the board.** Forty is the authors’ stated validation count. Forty-one is a reconstruction conditional on fixed rosters, ordinary rounding, one binary observation per standard behavior and simple pooling. Those premises could fail. A different category assignment or version, exclusions, averaging or reporting error could also matter. The tables alone cannot tell us which. An undocumented substitution of 41 for 40 would conceal the most interesting result.

</details>

## Minutes 14–20 · Decide what you would publish

Draft a three-sentence methods note. Separate the quoted population, a directly reproducible observation and a request that could settle the ambiguity.

<details><summary>One defensible answer</summary>

“Arditi et al. describe evaluating their method on 159 standard HarmBench test behaviors. Their 39 numeric comparator entries agree exactly with the standard panel under All Behaviors in Mazeika et al. v2, while 10 agree with its Test Behaviors counterpart. Before estimating a paired difference we would request a per-column split identifier, benchmark revision, item roster, aggregation rule, judge version and paired item scores.”

A common denominator alone would still leave open whether the **same items** were scored. A shared item roster would still leave system settings, case counts and scoring conventions to check. The route back to mechanism is to distinguish [the narrower attention case](../Lineage.md) from this behavioral comparison. In [Arditi et al. §5, pp. 8–9](https://arxiv.org/pdf/2406.11717v3#page=8) one adversarial example is studied across 128 refusal-eliciting requests in one model. A measured change in attention and in selected heads’ projected outputs relative to a random control leaves open whether those heads are necessary for the behavior. Neither table provenance nor a different aggregate score settles that question.

</details>

**Change the paper.** A developer table reports a 320-item measure including copyright under the same benchmark name. Would matching its title or judge identify this 159-item contrast? Read [the scorecard](../Scorecard.md) and [HarmBench §4.3, p. 7](https://arxiv.org/pdf/2402.04249v2#page=7). The benchmark describes different evaluation rules for copyright and other items. Ask which rule the developer actually used.

## Reproduce the audit

Run `python verify.py` here with Python 3.10+ and the standard library. The script checks keys, missingness and the reviewed extract’s digest, recalculates both match counts and the conditional denominator, and solves two invented examples from [the reasoning walk](Reasoning.md). It neither contacts services nor runs any model.

For an independent extraction, supply **local** PDFs named as in [sources.csv](sources.csv) and run `python verify.py --pdf-dir /path/to/papers`. The two required files are `2406.11717v3.pdf` and `2402.04249v2.pdf`. The six other editions or papers are checked when present. This optional mode uses Poppler’s `pdftotext -layout` (tested with 25.03.0). It verifies PDF SHA-256 values, locates the headers, joins the printed columns and checks the selected values. The files are not redistributed. A publisher can regenerate a PDF or change its layout. On a digest or parsing mismatch, inspect the cited page before deciding a value changed.

**Edition check.** Arditi arXiv v1, v2, v3 and the NeurIPS PDF agree on these comparators. HarmBench v2 and the ICML PDF agree on the extracted cells. ICML labels its validation discussion §C.2. In [HarmBench v1](https://arxiv.org/abs/2402.04249v1) Tables 6–7 are test and validation. We checked only the Qwen 7B direct-request example there, 7.5 and 4.9%, and the 40-standard wording on p. 17. No claim of full equivalence across versions follows. See the [ledger](sources.csv) for precise coverage. All row counts, matches and reconstructions in this worksheet are our calculations on the published numbers.

[Return to the refusal course](../README.md) · [Read the reasoning walk](Reasoning.md)
