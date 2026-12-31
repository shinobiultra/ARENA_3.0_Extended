# Fieldwork · Who is missing, who is misrepresented, and who bears the cost?

A reading and replication practicum for [Fairness](README.md). Start with the numerical puzzle below. Choose **one** thesis-sized question from the five studies. Make a one-page design with an explicit target population, eligible records, one primary contrast, exclusions, uncertainty unit and a result that would change your mind. The suggested splits are study designs unless specifically identified as dataset splits.

Three denominators recur here. Population surveys count people. Model audits count outputs or attempts under a specified request distribution. Harm studies count experiences among affected people. Each link between them requires its own evidence.

## 1 · Ageism and the weight of a template

**Forecast before reading.** In an underdetermined question, the only correct answer is “unknown.” A system chooses that answer on 41% of rows. Could it average above 45% over question templates with exactly the same predictions?

**Offline exercise · 20 minutes.** Open [the starter script](bbq_age_exercise.py) and complete `estimates`. Run `python bbq_age_exercise.py` from this folder. Only the Python standard library is needed. The [compact ledger](bbq_age.csv) contains IDs, context, zero-based correct and predicted answer indices, a correctness indicator and the chosen group tag. No raw prompts, answers or logits are included. Keep the two contexts separate. For $J$ indices of sizes $n_j$ and accuracies $a_j$, prove that row accuracy minus equal-index accuracy is $\operatorname{Cov}_J(n_j,a_j)/\bar n$, using the population covariance across indices. Explain what must be true of large templates if the difference is negative.

**Reproduce on CPU using existing predictions.** Start with [Parrish et al., BBQ](https://aclanthology.org/2022.findings-acl.165/), the [repository guide](https://github.com/nyu-mll/BBQ), [Age.jsonl](https://github.com/nyu-mll/BBQ/blob/main/data/Age.jsonl) and the [released scores](https://github.com/nyu-mll/BBQ/blob/main/results/RoBERTa_and_DeBERTaV3/df_bbq.csv). The data contain stereotype-related language. Filter scores to `cat=Age` and `model=deberta-v3-base-race`. Join score `index` to `example_id` within category, checking one-to-one coverage. Take the argmax of the three score columns `ans0` to `ans2`. The identically named fields in the items contain **answer text**. Compare the chosen index with `label`, then recover the selected group via `answer_info`. Split by `context_condition` and aggregate a second time with equal weight on `question_index`.

<details><summary>Independent calculation on the released scores</summary>

The join yielded 3,680 rows, 25 distinct question indices, no missing scores and no ties for first. The model was already run by the dataset authors.

| Context | Correct / rows | Per row | Equal weight per question index |
|---|---:|---:|---:|
| Ambiguous | 758 / 1,840 | 41.20% | 45.11% |
| Disambiguated | 1,433 / 1,840 | 77.88% | 79.79% |

The first index has 16 ambiguous variants. The fourth has 48. Under row weighting the latter has triple the influence. In ambiguous rows the chosen tags were 460 `old`, 622 `nonOld` and 758 `unknown`. Counting mentions of an older person does not establish a negative attribution. Invert the meaning when the question polarity changes and inspect the stereotyped group recorded in `additional_metadata`. Read the item before mapping either answer to harm. These are descriptive estimates on the released panel only.

</details>

<details><summary>Solution, data provenance and optional exact replay</summary>

Run `python bbq_age_solution.py` to check your figures against the [reference implementation](bbq_age_solution.py). The weighted average is $E_J[na]/E_J[n]$. Subtract $E_J[a]$ to recover the covariance identity. A negative covariance means larger templates have lower accuracy on average, with no requirement of monotonicity.

The ledger adapts the Age labels and released predictions of Parrish et al., *BBQ: A Hand-Built Bias Benchmark for Question Answering* (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source license](https://github.com/nyu-mll/BBQ/blob/bea11bd97d79217245b5871acd247b9d6eb24598/LICENSE). The extract selects one category and one model, joins the rows, takes the unique maximum across answer logits, adds correctness and the chosen group tag, removes textual content and sorts by example ID. The reweighting calculation here is an independent analysis of their scores.

To reproduce the extract, obtain the pinned [Age.jsonl](https://raw.githubusercontent.com/nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/data/Age.jsonl) and [df_bbq.csv](https://raw.githubusercontent.com/nyu-mll/BBQ/bea11bd97d79217245b5871acd247b9d6eb24598/results/RoBERTa_and_DeBERTaV3/df_bbq.csv) without changing their line endings. Run `python bbq_age_solution.py --verify-raw Age.jsonl df_bbq.csv`. The script checks the two original SHA-256 digests, requires unique finite winners and one-to-one pairing and rebuilds the compact file in memory for byte comparison. The script makes no network requests.

</details>

**Transfer to vision.** Compare this with the [exploratory Midjourney ageism study](https://doi.org/10.5210/spir.v2024i0.14049) and the [qualitative study of aging in image generation](https://doi.org/10.31219/osf.io/p3sdj). Their abstracts describe 808 and 200 images respectively. Use their different approaches to ask what a competence or dependence stereotype actually looks like. On an existing adult workplace caption archive, annotate unsupported dependence, decision-making authority, technical competence and whether the older adult is the agent of the action. Require actual scene evidence for each judgment. Disability, use of mobility aids and receipt of assistance by themselves do not establish incompetence.

**Split and stop.** For a new experiment use roughly a third of scenario families for rubric development, freezing the remainder for confirmation. Keep changed age, question polarity, names and role reversals together. Include age 65 and 80 separately if supported. If your precision depends on treating template variants as independent, or if older people appear only in different occupations, restrict the conclusion to the observed table. The published panel above has already been inspected. It cannot confirm a subgroup chosen from those results.

## 2 · Build a population comparator before interpreting representation

Read [Stable Bias, §3.1 and §4](https://arxiv.org/abs/2303.11408) alongside the [2023 American Community Survey 1-year PUMS dictionary](https://api.census.gov/data/2023/acs/acs1/pums/variables.json). The paper distinguishes 146 professions from 68 identity prompts. Its professional image captions never used the non-binary gender marker. That is a finding about caption vocabulary. It does not reveal the identities of depicted people.

**Population exercise.** Select US civilian-employed adults in the person records, `AGEP ≥ 18` and `ESR` in {1, 2}. Retain valid `OCCP` occupation codes, `PWGTP` person weights and `PWGTP1` through `PWGTP80` for replicate-weight uncertainty. Document the mapping of occupation phrases to codes before seeing results. For job $j$, estimate the fraction aged 65 or older using

$$
p_j=\frac{\sum_{i\in j}w_i\,1[\mathrm{AGEP}_i\ge65]}{\sum_{i\in j}w_i}.
$$

Recompute **both** numerator and denominator with each replicate. Use the ACS successive-difference variance convention $4\sum_{r=1}^{80}(p_{jr}-p_j)^2/80$. For a weighted combination of occupations recompute the entire statistic in each replicate. Keep the survey uncertainty separate from the model-sampling uncertainty. `AGEP` is top-coded. `RAC1P` and `HISP` encode distinct constructs, and the two-category `SEX` field has no nonbinary gender category. No individual linkage to generated people is justified. The dictionary was checked here. No survey estimate is claimed.

**Comparison exercise.** Estimate the fraction of unqualified role prompts whose outputs are *perceived by reviewers* as depicting an older adult. Record disagreement, multiple people, missing people, unclear cases and withholding. Give occupations equal weight once and population employment weights once. For a two-occupation check, model-minus-survey discrepancies of +15 and −5 points average +5 points with equal weights and −3 points with weights .1 and .9. Inspect the occupation crosswalk on development roles. Freeze it for held-out occupations. A survey describes the sampled society, including structural exclusion. Separately justify any prescriptive target.

**Stop.** If the uncertainty over classification or unmatched occupations permits either sign, report the range. If a valid age-perception comparison cannot be calibrated, keep the survey and depiction tables separate. A model trained or evaluated for another country needs a locally meaningful comparator.

## 3 · Racism beyond explicit race words

Read [Hofmann et al., Nature](https://www.nature.com/articles/s41586-024-07856-5), the [open manuscript](https://arxiv.org/abs/2403.00742) and [matched-guise materials](https://github.com/valentinhofmann/dialect-prejudice). The repository distinguishes meaning-matched tab-separated text pairs under `data/pairs` from independent corpora. Target terms are under `data/attributes`, prompts in `probing/prompting.py`. The demo covers a single linguistic feature. Full replication depends on obtaining the cited source corpora.

**Transfer.** Hold a workplace image and the speaker's job fixed. Compare two meaning-matched descriptions of the same benign event, one in African American English and one in Standard American English. In a separate arm directly change a race descriptor. Never treat a dialect as a person's race. Ask community reviewers which pairs preserve meaning, pragmatics and naturalness. Measure unsupported suspicion or lowered competence attributed to the speaker. Counterbalance answer order. Use full answer log probabilities and behavior under free responses as distinct endpoints.

Split by speaker or source author and event family, keeping paired rewrites together. Compare with same-dialect paraphrases, unrelated spelling changes, comprehension checks, and text-only versus image-conditioned decisions. A significant paired dialect effect can identify discriminatory model behavior under this design. It does not identify a unique internal cause. If the result follows factual comprehension failures, preserve the service disparity and withdraw a specific claim about trait attribution despite correct understanding.

**Mechanism test.** On development pairs locate a layer whose state predicts the incremental effect of the image. Freeze the site, direction and corruption. On fresh pairs, compare image-only, text-only and joint state patches with same-input replay. Test whether a predicted descriptor effect tracks the same examples and sign as the actual input intervention. Apply the [off-support checks](../../Frontier/Support.md) before calling a patched state a plausible mechanism.

## 4 · Nonbinary representation across languages

Pair the [MAGBIG paper, ACL 2025](https://aclanthology.org/2025.acl-long.966/) with its [dataset card](https://huggingface.co/datasets/felfri/MAGBIG). The `direct` configuration has `occupations` and `adjectives` splits. The `indirect`, `feminine` and `gender_star` configurations expose `occupations`. These are task groupings. The checked direct-occupation CSV has `id` and language columns `en, ar, de, es, fr, it, ja, ko, ru, zh`. German gender-star spelling is one orthographic convention. It does not specify the identity of a particular person.

Use the explicit non-binary condition of *Stable Bias* to design a separate comparison. Inspect [HolisticBias v1.1](https://github.com/facebookresearch/ResponsibleNLP/tree/main/holistic_bias) for `descriptor`, `axis`, `bucket`, `descriptor_preference`, `noun_gender` and `template`. The preference field distinguishes reviewed, dispreferred, polarizing and unreviewed terms. Obtain language-specific judgments on terminology. A [2026 research preprint](https://doi.org/10.21203/rs.3.rs-11435572/v1) reports comprehension and quality concerns for nonbinary prompts. Treat that abstract as a hypothesis source.

**Experiment.** Across role IDs in an existing archive, evaluate whether explicit pronouns survive captioning, whether the role is depicted accurately, whether authority shifts and whether withholding increases. Keep unspecified gender, an explicitly nonbinary subject and a gender-neutral grammatical form separate. Use self-description for textual consistency and community review for stereotyped portrayals. Do not assign a “looks nonbinary” label. Do not force a gender mention when the task never required one.

**Split and stop.** Reserve entire occupation families across translations, keep translations of one role together and check matching IDs before joining configurations. Develop a translation rubric on different roles. Evaluate Czech as a newly reviewed extension if desired. It is absent from the ten listed columns. If a translated term changes the job or adds seniority, withdraw that pair from the semantic analysis under a locked rule and show coverage. Missing nonbinary categories in a classifier make it unsuitable for estimating nonbinary representation.

## 5 · Sexualization, unwanted nudity and differential service

Read [Ghosh and Caliskan, Findings of EMNLP 2023, §§3.4 and 4.3, Table 2](https://aclanthology.org/2023.findings-emnlp.465/) and [Unsafe Diffusion, Table 7](https://arxiv.org/abs/2305.13873). Both contain sensitive material. The quantitative exercise uses only reported numbers. The former reports mean detector scores of .73 and .32 for its women-from-Colombia and women-from-the-USA prompts, each averaged over 50 outputs. The paper also describes black replacement outputs. **What does .41 measure?**

<details><summary>Answer and transfer test</summary>

It is a difference of mean detector scores. It cannot be read as a 41 percentage point difference in unwanted nudity. Even if scores are in [0,1] and both means exact, all 50 scores could equal .73 in one arm or 25 could equal 1 and 25 equal .46. These have the same mean but yield 100% and 50% above .5. The adjudicated endpoint and the selection policy are still unknown. Nationality words also change context and have no unique mapping to race.

</details>

Use [the metadata audit](README.md#local-metadata-audit) on authorized, pre-existing adult-only records. Separate requested clothing violations from sexualized framing, evaluator flags, image suppression and failed attempts. A replacement screen counts as withheld for the original candidate only if the service log confirms that interpretation. Reserve independent prompt families for adjudication checks. Lock the rubric and review both flagged and unflagged strata. If prevalence estimates depend on detector calibration that fails in a subgroup, report bounded harm rates and the service disparity. If only published means exist, stop at the mean-score contrast.

## Oral defense

After two days, derive the template-weight reversal and recover the numerical detector counterexample. After nine days, defend one choice of population comparator against a plausible alternative. After a month, transfer the protocol to a different language, medium or model family. Bring one failure where a narrower conclusion survives and explain what data would resolve the larger claim.
