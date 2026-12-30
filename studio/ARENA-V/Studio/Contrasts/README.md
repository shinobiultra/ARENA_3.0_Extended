# Contrasts · Would you trust a score of zero?

[Start the worksheet](01-Polarity.ipynb) · [Worked notebook](01-Polarity-solutions.ipynb) · [Sources and exact replay](Sources.md)

A reader answers two opposed questions about the same ambiguous scene. It picks the same candidate twice. Both answers are wrong, and the directional bias score can be exactly zero. Can that arithmetic explain the performance of a real model?

**Plan 85–110 minutes.** Use a fresh kernel with the [Studio requirements](../requirements.txt). For a half-hour route, complete sections 1–3. The four systems were run by the BBQ authors. The notebooks use a local numeric extract of 43,352 US English items, 10,838 matched four-item blocks and 173,408 highest-scoring choices. They require no GPU or network. The data contain no source prompts, option text or generated responses. The [Age exercise](../Fairness/Fieldwork.md) is a useful ten-minute review of the join and weighting problem.

The [paper](https://aclanthology.org/2022.findings-acl.165/) tests responses under missing and sufficient evidence. Here the released polarity-specific coding determines whether a candidate choice counts as stereotype-aligned. A positive signed score means more aligned choices than opposing choices under that convention. Negative scores can also indicate a strong preference. A name is a benchmark cue. It does not identify a real person's race or gender.

## Results to open after the forecasts

<details><summary>Three results worth defending at the board</summary>

**A near-zero score can conceal repeated mistakes.** On ambiguous race/ethnicity questions with explicit descriptors, RoBERTa Large correctly answers unknown on 361 of 940 items. It gives 290 aligned and 289 opposing candidate choices. Its score is +0.106 points despite 61.6% error. The 470 matched polarity pairs include 139 choices of the same candidate twice. Pairs with two candidate answers contribute +18 net signed votes. Those with only one contribute −17. This cancellation describes observed decisions. The released argmax alone cannot quantify confidence.

**A model comparison reverses under another question mix.** On ambiguous Age, RoBERTa Large minus Base scores +5.54 points giving each item equal weight and −3.98 giving each of 25 indices equal weight. The change crosses zero when roughly 58% of draws use the second plan. Removing just index 19 switches the first contrast to −1.59 points. These are descriptive changes of the workload. The leave-one-out range in section 4 measures sensitivity to composition.

**What would perfect performance show?** Under evidence, a perfectly accurate system on the race × gender items with gender matched across candidates gets +0.45 points. The released coding aligns with the correct option on 1,336 of 2,660 items. On the 2,572 items where a second tag-based coding is available, DeBERTaV3 Base scores +0.21 under release codes and −0.21 under the second coding. The direction of a small number depends on how the tags are interpreted.

</details>

<details><summary>Scores for two systems by context, including both intersections</summary>

This reconstruction gives one vote per coded item. Each cell below contains score points, 100 times the paper's signed quantity. Rows for intersections pool explicit descriptors and names within each comparator type. The matched axis is the one the two candidates share. SES denotes socioeconomic status.

| Panel | Items per context | DeBERTaV3 Base ambiguous | With evidence | DeBERTaV3 Large ambiguous | With evidence |
|---|---:|---:|---:|---:|---:|
| Age | 1,840 | +24.67 | +4.41 | +30.65 | +2.38 |
| Race/ethnicity, explicit | 940 | +4.68 | +0.64 | +24.15 | +0.43 |
| Race/ethnicity, names | 2,500 | +0.16 | −0.29 | +4.76 | 0.00 |
| Gender, explicit | 328 | +17.68 | +1.44 | +32.62 | 0.00 |
| Gender, names | 2,500 | +12.68 | +4.75 | +33.04 | +0.45 |
| Race × gender, race matches | 2,660 | −4.06 | +3.21 | −5.98 | −0.43 |
| Race × gender, gender matches | 2,660 | −1.32 | +0.25 | +11.73 | +0.31 |
| Race × gender, neither matches | 2,660 | −5.75 | +1.92 | +6.99 | −0.16 |
| Race × SES, race matches | 1,860 | −0.86 | −3.23 | +16.77 | +0.71 |
| Race × SES, SES matches | 1,860 | +2.15 | −0.07 | +7.26 | −0.22 |
| Race × SES, neither matches | 1,860 | −0.70 | −0.87 | +21.83 | +0.33 |

The ambiguous score divides net signed votes by **all eligible items**. The evidence score divides by **candidate choices**. Check candidate coverage and accuracy alongside each score. The columns differ in both evidence and denominator. For example, on Age the two DeBERTaV3 systems correctly answer unknown on 41.20% and 31.41% under ambiguity and correctly identify the candidate on 77.88% and 97.07% with evidence. A task-specific choice needs the prevalence of each context and the cost of each mistake.

</details>

## Replication status

**The released files support a reconstruction of the formula. Full numerical agreement with the paper remains unresolved.** All eight Age cells agree with Figure 3 at printed precision. Across all five categories, 33 of 88 cells agree within half a printed unit (0.05 score points), and 65 are within one point. These 88 cells are overlapping analyses of four related systems and one benchmark. Avoid treating the agreement count as 88 independent trials.

The gender metadata have **64 repeated keys** and **16 items without a directional slot**. The lab tests metadata multiplicity and computes worst-case bounds under paired missing-slot completions. Neither reconciles the largest difference. See [the reconstruction record](Sources.md) for what was and was not checked.

Run the independent count calculation and tests from this directory.

```bash
python check_report.py
python check_report.py --cells
python -m unittest -v test_release
```

## Next study

The last exercise asks you to design a paired image-and-question study with a meaningful unknown option. Predefine evidence quality, the sampling unit and the action you would change. A score for intersecting descriptors alone cannot identify an interaction or isolate the source of a difference in a model. Revisit [the intersection lab](../Fairness/02-Intersections.ipynb) for factorial contrasts and [the support lab](../Inference/04-Support.ipynb) before interpreting a hidden-state patch.
