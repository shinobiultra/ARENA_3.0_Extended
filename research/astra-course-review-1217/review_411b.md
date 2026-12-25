# 8.7 Circuit Tracing with Attribution Graphs — 8/10

**Recommendation: merge after named small fixes.** A substantial improvement over 5/10. The central experiment now teaches something genuinely surprising about mechanistic interpretability.

**Signature figure: yes, genuine WOAH.** I inspected all six PNGs. The paired arrows in `attribution_graphs_signature_result.png` make the failure immediately visible. Freezing attention improves Tokyo's correlation from **0.29 to 0.75**, while greater-than collapses from **0.54 to −0.04**. One intervention flips from **−0.72 to +2.19**. The subsequent replacement-model scatter is an excellent second payoff.

The lesson now has a compelling experimental narrative, useful exercises, collapsed solutions and predictions before the important results.

## Earlier findings

All abbreviated `M` references below refer to `master_8_7.py`.

| Finding | Status | Evidence |
|---|---|---|
| Replacement-model validation | **Fixed** | `M:1085–1093,1141–1162`. Subtracts decoder writes from native GPT-2 MLP outputs. Downstream MLPs respond normally. |
| Weak random comparator | **Partly fixed** | `M:1260–1290,1322–1341,1388–1417`. Adds same-site, same-cardinality, nearest-activation and norm-matched comparisons. Actual activation balance remains poor. |
| Unsupported mechanism claims | **Partly fixed** | `M:1428–1430,2426–2428` explicitly acknowledges the Japan ambiguity. `M:1777–1786` still overinterprets the freezing experiment. |
| Metric and rectangular matrix | **Fixed** | `M:599–603,751–753,791–805`. Distinguishes logits from 8.1's probabilities, includes ties correctly and restricts powers to the square feature block. |
| Intervention supplied | **Fixed** | `M:1101–1168,1251–1297,1450–1502`. Learners implement the intervention, matching and paired bootstrap. |
| Signature upgrade | **Fixed** | `M:1509–1622`. The reversal is now central, with uncertainty, direct-only comparisons and additional prompts. |

## Remaining problems, most serious first

### 1. The four-world experiment still overclaims causality

`M:1714–1715,1759–1788,2259–2262`

The text concludes that the graph's route carries essentially nothing and that two other mechanisms explain the observed effect. The measured values actually demonstrate **interaction**:

\[
-0.72-(-4.05)-2.19+0.03=+1.17.
\]

That interaction exceeds the magnitude of the original effect. The near-zero jointly frozen result also permits cancellation between surviving routes. Teach this explicitly. It makes the experiment more interesting.

### 2. Important wrong solutions pass the exercise tests

**Verified through CPU mutations.**

| Accepted wrong implementation | Missing test |
|---|---|
| Remove only the first feature of each supernode | `tests.py:126–141`. Every tested removal is a singleton. On real greater-than, this corrupts **67/83 predictions**. |
| Replace signed adjacency with absolute values, or propagate only one hop | `tests.py:126–141`. Add an inhibitory source and three-layer chain. |
| Freeze only the final LayerNorm scale | `tests.py:208–211`. The joint-freeze test removes a final-layer feature. Earlier scales cannot matter there. |
| Ignore `keep` when grouping | `tests.py:118–123`. The subset assertion checks keys alone. |
| Measure minimality by deleting only the last edge | `tests.py:68–85`. Reorder the padded circuit to expose it. |

Add these mutations to `test_lesson_8_7_attribution_graphs_oracles.py:222–254`.

### 3. “Exact” and “has no bug” exceed the evidence

`M:1803–1805,1870–1897`

Tokyo's replacement slope is 0.97. Rounded correlation 1.00 cannot establish exactness.

I reran the tiny-model oracle at the lesson's 2% dose. One prediction was **41.24 versus 46.39** per unit dose, with four downstream ReLU switches, despite correlation 0.99898. At 0.2%, no gates switched and agreement returned. This would make an excellent teaching example.

### 4. Two quantitative interpretations need correcting

- `M:896–919,963–965`. The reported 21.2% includes kept features in the denominator. My CPU reconstruction gives **47.0%** among leaves alone.
- `M:1240–1243,1304–1306,1408–1414`. Median selected/control total activation ratio was **3.18×**, reaching 22.79×. Call these nearest available matches and report balance. The equal-norm comparison remains valuable.

## Quiz

All keys agree with both saved executions (`*_solutions.ipynb:2780–2786`).

| Question | Result | Key |
|---|---:|---|
| Q1 | 0.280 | b |
| Q2 | 0.474 | d |
| Q3 | −0.281 | c |
| Q4 | 0.213 | a |
| Q5 | 0.775 | e |
| Q6 | −0.035 < 0.465 < 0.636 < 0.747 | B < A < D < C |

**R7 passes.** Best constant letter earns **3/14 = 21.4%**. Exact intervals only. The builder's repeated-number result is correct: any number in `[−0.5,−0.1)` earns 6/14 by selecting different letters. This is outside R7 and hardly a meaningful strategy across different quantities.

No earlier page text directly reveals a held-out result. Q3 supplies the graph prediction, but recognizing why it becomes exact is the intended reasoning. Answer/key separation is correct (`07_[8.7]_Circuit_Tracing_with_Attribution_Graphs.md:1822–1867`).

## Before merge

**Required:** correct the causal, exactness and denominator claims, disclose matching quality, and strengthen the mutation tests above.

**Optional, highest learning value:** extend Q5's reveal (`M:2250–2253`). My CPU run found that excluding layer 0 gives **0.7747 free versus 0.7751 frozen**. The entire spectacular correlation reversal practically disappears. Show both numbers and ask why. Add the missing wrong-answer feedback.

**Verification:** 36 lesson tests and 42 quiz checks passed, with a read-only fixture substitution for one scorer test. Preservation passed across 500 files. I independently reproduced Q1–Q5 and the greater-than graph on CPU. Tokyo intervention and Q6 results were checked against saved executions. No fresh-kernel GPU run, training or checkout changes.