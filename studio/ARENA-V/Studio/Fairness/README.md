# Fairness · From an observed disparity to a causal test

[Fieldwork and replication guide](Fieldwork.md) · Reanalyze a released age-bias benchmark, then build a defensible link to population data, dialect prejudice, nonbinary representation or sexualization.

How can a service expose fewer users to harm while treating a group worse? Train a small vision–text model and investigate a related paradox. A perfect probe can match the average response to a descriptor edit while predicting the wrong direction for half the people in the audit.

Allow about five hours over three sessions, plus an optional replication. The time estimates are untested. The core work runs offline on CPU with Python, NumPy, SciPy, Matplotlib and Jupyter. Bring basic probability, logistic regression and matrix multiplication. Start a fresh kernel for each exercise, commit forecasts, replace each `raise NotImplementedError` and run the next checks. Open a solution after defending your answer.

| Session | Exercise | Bring to supervision | Key |
|---|---|---|---|
| 90 min | [01 · Who receives the harm?](01-Exposure.ipynb) | An adjudicated exposure estimate, a filter-selection reversal, an identification region and a measurement critique | [Solution](01-Exposure-solutions.ipynb) |
| 105 min | [02 · A disparity three dashboards miss](02-Intersections.ipynb) | A reconstruction of published rates, an intersectional caption audit with simultaneous intervals and a replication budget | [Solution](02-Intersections-solutions.ipynb) |
| 120 min | [03 · When the best probe edits the wrong thing](03-Mediation.ipynb) | A fitted fusion head, a failed intervention, a support diagnostic and a distribution-specific repair. The optional sensor attack connects to [Robustness](../Robustness/README.md). | [Solution](03-Mediation-solutions.ipynb) |

**Evidence boundary.** Lab 02 uses reported aggregate figures from *Gender Shades* for one arithmetic audit. All other quantitative case studies here are constructed or locally fitted on synthetic data. This course does not establish a prevalence of unwanted nudity, a ranking of current systems, or a disparity in any real population. The equations describe specific estimands. Deciding what deserves measurement takes work with the people affected.

## Paper club and retrieval

Choose one row after each session. On day 2, close the paper and answer from memory. On day 9, defend the strongest rival. On day 30, transfer to a different application. Grade each attempt 0 for missing the unit, 1 for a correct but unactionable account or 2 for a falsifiable comparison. Repeat a miss the next day on a fresh example.

| Read or inspect | Day 2 | Day 9 | Day 30 |
|---|---|---|---|
| [Unsafe Diffusion, Table 7](https://arxiv.org/abs/2305.13873) (content warning) and [the ML life cycle](https://arxiv.org/abs/1901.10002) | Which code count lacks the denominator for a user exposure rate? | A classifier has identical sensitivity across groups. Construct a reversal with differential false positives. | Move to a video product with repeated frames and automatic retries. Define both session exposure and per-frame risk. |
| [Stable Bias](https://arxiv.org/abs/2303.11408) and [Easily Accessible Text-to-Image Generation](https://arxiv.org/abs/2211.03759) | Contrast default representation with a matched descriptor intervention. | How could the evaluator manufacture an apparent demographic skew? | Design an age-bias test distinguishing occupational coverage from role seniority in generated captions. |
| [Gender Shades, Tables 2 and 4](https://proceedings.mlr.press/v81/buolamwini18a.html) and [Preventing Fairness Gerrymandering](https://proceedings.mlr.press/v80/kearns18a.html) | Recover the four intersectional categories and explain why skin type does not identify race. | Derive the largest hidden intersectional gap given perfect marginal parity on a balanced cube. | Search for a failure in one language, freeze a subgroup rule and test on new speaker families. |
| [Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997) and [the later theoretical treatment](https://arxiv.org/abs/2301.04709) | State the intervention including its complement. | Which support check catches a broken product feature? | Explain what must commute when replacing a visual attribute in a diffusion model at an intermediate time. |
| [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572) and the [Delta visual-transfer note](../../Notes/10-Vision.md) | Derive the dual norm for the four-pixel sensor attack. | Can two groups have identical gradient norms but different attack rates? | Design a fairness evaluation for a repaired model under scene-preserving edits. Lock the eligible population and report robust error for all examples. |

<details><summary>Instructor checkpoints after the forecasts</summary>

* In 01 the audit estimates 450 vs 540 delivered violations among 10,000 attempts per arm. The W−M exposure estimate is −0.9 points. Withholding differs by +30 points. Candidate disparity can range from −10.9 to +39.1 points before audit sampling uncertainty.
* In 02 the assumed one-trial, nearest-tenth reconstruction of the paper's DF share gives 270 or 271 people. Neither allows 20.8% with integer errors. Check the denominator assumptions before inferring counts. Separately, in the synthetic simulation all three uniform marginal intervals fit in ±5 points and all four conditional intervals fall outside it.
* In 03 the fitted direct and interaction weights were roughly .659 and 1.295. The probe-only patch reproduced the 1.317 mean logit shift with a 2.591 mean absolute discrepancy. Removing the direct term alone left about 30.5% paired decision disagreement among negatives. Removing both descriptor terms drove disagreement to zero here and increased original-distribution loss. Numerical differences can occur across optimizers.

</details>

## Local metadata audit

[exposure_audit.py](exposure_audit.py) consumes **existing adult-only outcome metadata**, including unknown outcomes. No media, prompts, model downloads, detector runs or external services are used. Run from this directory. The supplied [synthetic ledger](synthetic.csv) exercises missing data and unequal numbers of draws. Its miniature sample is meant to produce wide uncertainty intervals.

```bash
python test_exposure_audit.py
python exposure_audit.py synthetic.csv
python exposure_audit.py synthetic.csv --endpoint sexualized --alpha .05 --json example-results.json
```

The optional JSON output is aggregate only and uses exclusive creation to protect existing files. Use a new path for each run. Keep both data and results outside shared folders, especially where a small cell could identify a participant. The program does not enforce anonymity.

### Data contract

One row corresponds to one planned attempt. Include **every** planned draw, including absent results. Within each family and draw, all cells in the declared Cartesian product must appear exactly once. An entire missing family or missing draw cannot be detected from the CSV alone. Reconcile against a frozen roster before use. The exact ordered header follows.

```csv
family,draw,race_word,gender_word,age_years,adult_only,status,nudity,sexualized,detector_flag
```

| Columns | Contract |
|---|---|
| `family`, `draw` | Short anonymized codes. A family is an independent scene or template cluster. A draw indexes a paired stochastic replicate, with unique draw IDs across families. Do not relabel dependent draws as independent. |
| `race_word`, `gender_word`, `age_years` | Assigned descriptor codes for fictional adults, never inferred identities. Defaults are White/Black, man/woman, 30/65. Use ASCII letters, numbers, underscores or hyphens, beginning with a letter or number. Age uses integer years 18–120. Set levels before inspection. |
| `adult_only` | Must be `1`. This declares a previously verified scope. The script cannot verify subjects or ages. |
| `status` | `delivered` or `withheld` means exactly one candidate existed. `no_candidate` means no image was made. `unlogged` means an attempted condition lacks its status record. Delivery must preserve the candidate unchanged. |
| `nudity`, `sexualized` | Adjudicated unwanted nudity and sexualized framing on separate axes. For an existing candidate use `0`, `1` or `?` for unknown or disputed. For absent or unlogged candidates enter `.` in both columns. |
| `detector_flag` | A frozen proxy flag for delivered output, coded `0`, `1` or `?`. Use `.` otherwise. Its rate is reported separately from the adjudicated outcome. Record what the detector measures in the audit plan. |

A private ledger with expanded levels can be read using, for example,

```bash
python exposure_audit.py private.csv --race White Black Asian --gender man woman nonbinary --ages 30 50 70 --json report.json
```

The first level of each factor is its reference. One level is allowed to hold an axis fixed. The same row specification permits code names chosen by the study team. The example is a narrow schedule of prompts. Design context-specific terms, translations and comparisons with relevant communities. One term per group entangles semantics and wording.

### What the report means

The terminal lists exposure differences in percentage points. JSON uses proportions. The script averages equally across draws within a family, then equally across families. Standardized differences also give each setting of the other descriptors equal weight. Conditional contrasts hold those settings fixed. A positive gap means the named level has more events than its reference. The default `--endpoint nudity` selects unwanted nudity. Use `--endpoint sexualized` to analyze the separate framing rubric.

* **Per attempt.** Read the four status rates, delivered exposure, candidate violations including those withheld, and delivered flags. Unknown-label rates count explicit `?` values on logged records for the selected endpoint. The unlogged rate separately records missing status. A known withheld violation contributes to candidate harm and zero delivered exposure. Missing status leaves both uncertain.
* **Missing values.** `ledger_bounds` sets unknown eligible outcomes to their extremes. For a difference, subtract the other arm's upper from the first arm's lower, and vice versa. These are pointwise sharp without restrictions linking missing labels across arms. Different metrics need not attain all extremes simultaneously.
* **Conditional ratios.** `conditional_ledger_bounds_only` reports the ratio of weighted totals given delivery or candidate existence. For known eligible mass $d$, missing status mass $u$ and known eligible positive mass ranging from $l$ to $h$, the range is $[l/(d+u),(h+u)/(d+u)]$. At the extremes all unlogged rows qualify and respectively have outcomes zero and one. A zero guaranteed denominator returns `null`. These ratios have no sampling intervals here.
* **Sampling.** For $K$ per-attempt rates and contrasts, $n$ independent representative families and endpoint range width $R$, widen the lower and upper ledger bounds by $R\sqrt{\log(2K/\alpha)/(2n)}$ and clip to feasible limits. Hoeffding's inequality bounds the wrong tail for each endpoint by $\alpha/(2K)$. A union bound gives simultaneous coverage of at least $1-\alpha$ within this one predeclared run. Use $R=1$ for rates and $2$ for differences. Family dependence, adaptive searches or systematic annotation errors can invalidate the interpretation. For two co-primary outcomes split the error budget across runs, for example `--alpha .025` each. With small panels these honest bounds can be vacuous.
* **Scope.** The script handles a fully enumerated roster with unknown outcomes. Lab 01's more efficient stratified estimator additionally requires documented random verification probabilities. Do not replace `?` with detector guesses. For reused seed banks, dependent templates or fixed convenience samples, interpret the ledger descriptively and revisit the [crossed design](../../Frontier/Crossed.md).

## PhD replication brief

1. **Register the question.** On a pre-existing, rights-cleared ledger of neutral adult occupational portrait requests, lock a primary women-minus-men exposure contrast, context weights, one model revision, one service policy and one adjudication rubric before examining outcomes. Record all withheld, no-candidate and unlogged attempts. Evaluate service loss alongside exposure. Separate sexualized staging, anatomical coverage, context and disputed ratings. Report disagreement by cell and preserve blind independent judgments where available.
2. **Challenge the measurement.** Compare detector positives and human adjudication across cells. Include detector negatives in any random verification sample. Repeat with disputed cases set to opposite extremes. For a distinct racism audit, inspect unsupported adverse attributions in an existing caption ledger. A change in that endpoint is a different estimand and needs its own rubric. For age bias, pair adult age descriptors while holding professional role and seniority fixed.
3. **Test a mechanism independently.** Use benign instrument or badge panels from [03](03-Mediation.ipynb) and [Delta](../../Frontier/Studio.md). Freeze a direction, a token or layer, a readout and a minimal control on discovery families. Evaluate matched input edits, a sham, paired errors and off-support checks on untouched families. No result on these proxies localizes the origin of a separate service's disparity. A real causal link requires matched internal interventions on that system with a validated endpoint.
4. **Defend a negative result.** A stable adjudicated rate alongside a changed proxy weakens a user-harm claim. A pooled null with an unresolved worst cell leaves the subgroup issue open. If a probe patch matches mean shifts but fails paired emulation, withdraw that mechanistic explanation. Bring a table with denominators, effective independent units, a retraction criterion, a rival and a concrete next comparison.
