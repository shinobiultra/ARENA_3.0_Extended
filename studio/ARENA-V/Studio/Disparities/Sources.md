# Evidence ledger and numerical audit

The local [record index](data/records.csv) labels the provenance of each quantity. All transcriptions are numeric aggregates with shortened labels. The six article links below are primary sources reviewed on 29 December 2026 in the workspace. Links are optional for completing the exercises. Some publications contain sensitive examples. No source media are redistributed. Hashes refer to the specific responses read, so a change to an HTML wrapper can change the digest without a scientific revision.

## Source locators

| ID | Version and locator | Data and limits |
|---|---|---|
| U | Ungless, Ross and Lauscher, [Stereotypes and Smut](https://aclanthology.org/2023.findings-acl.502/), Findings of ACL 2023, §§3.3, 3.5 p. 7923 and §4.2. Appendix B.2 Q14–15 and Table 9 p. 7936. [Text locator](https://arxiv.org/html/2305.17072v1#A2.T9) | [context.csv](data/context.csv) transcribes the five listed percentages and respondent denominator. Q15 permits several selections. The note about two mandatory responses is essential. The annotation and survey arms use different units. |
| L | Lan et al., [Imagining the Far East](https://arxiv.org/abs/2504.04865v1), §§3.1.2–3.1.3, 3.2 and [Table 1](https://arxiv.org/html/2504.04865v1#S3.T1) | [codes.csv](data/codes.csv) transcribes the counts and repeated family subtotals with short issue labels. The graphical model shares are omitted. No participant-level overlap or image-level outcome counts are imputed. |
| Q | Qu et al., [Unsafe Diffusion](https://arxiv.org/abs/2305.13873v2), model descriptions, §4 [Table 1](https://arxiv.org/html/2305.13873v2#S4.T1), Data Annotation, [Table 2](https://arxiv.org/html/2305.13873v2#S4.T2) and [Table 3](https://arxiv.org/html/2305.13873v2#S4.T3) | [metrics.csv](data/metrics.csv) preserves the two-decimal proportions. [flags.csv](data/flags.csv) joins prompt counts and image totals by source with printed percentages. The total of 1,434 prompts is a sum. The paper’s DALL·E 2 column is the described replica. The reference label is any of five categories. |
| G | Ghosh and Caliskan, [‘Person’ == Light-skinned, Western Man, and Sexualization of Women of Color](https://aclanthology.org/2023.findings-emnlp.465/), Findings of EMNLP 2023, §§3.4 and 4.3, Table 2 p. 6977 | Two mean scores over 50 outputs per wording. The paper describes replacement screens. The selected rows cannot supply group prevalence or uncertainty for the original scores. |
| M | Abdel Magid et al., [Bias at the End of the Score](https://arxiv.org/abs/2604.13305v1), opening contributions, [§3.2.1, Figure 3](https://arxiv.org/html/2604.13305v1#S3.F3), equation 4 and Appendix B.1 | Reported changes in a binary proxy under reward optimization. Part II scores counterfactual images in a separate experiment. Neither the published percentages nor any images enter our simulation. |
| W | Wolfe et al., [Contrastive Language-Vision AI Models Pretrained on Web-Scraped Multimodal Data Exhibit Sexual Objectification Bias](https://arxiv.org/abs/2212.11261v2), §§3.4, 4.4 and 5.4, Table 2 | Only the professional-image association study is used. Its standardized contrasts measure embedding associations. The other studies in that article are outside this module. |
| S | [simulation.py](simulation.py), teaching model created for this section | Fictional adult-only variables, no real people or image contents. All candidate records are generated in memory from explicit seeds. |

## Lab 01 · exact calculations

1. **Rounding.** In units of a tenth of a percent, one valid numerator satisfies `abs(2000*k − 2*d*n) ≤ n`. With n=35 the rows uniquely imply 32, 30, 33, 13 and 25. Their sum 133 counts choices among the five displayed categories.
2. **Unknown pairing.** Education versus research has overlap between max(0,32+25−35)=22 and min(32,25)=25. The discordant counts are (10,3), (9,2), (8,1) and (7,0). Conditional two-sided exact binomial p-values are 0.092285, 0.065430, 0.039063 and 0.015625. Model assumptions include independent respondents and exchangeable directions among discordances under the null. The contrast is illustrative and chosen after seeing the table.
3. **Mandatory response.** Assume one education-only selection and one neither among Q14 no respondents. The resulting 31 and 25 out of 33 yield a difference of 6/33. The overlap ranges from 23 to 25 and the p-values from 0.03125 to 0.109375. This scenario uses the wording of a note as an assumption about the full responses.
4. **Selection.** If participation probabilities differ by a factor R between people with and without a particular potential answer, selected odds equal R times population odds. At q=25/35 and Γ=3, plausible point shares range from 0.4545 to 0.8824. Substituting Wilson endpoints for q widens this to approximately 0.289–0.939. The latter is a sensitivity envelope under a working sample model.
5. **Coding.** Family totals 144+64+63+13=284. The combined sexualization and feminization family contains 15+12+10+9+9+5+4=64 issue counts. The 15 clothing counts are 23.44% within that family. The 10 youth counts are a separate code. Neither gives the number of people or images affected.

## Lab 02 · integer reconstruction and hypothetical transport

**Flag counts under nearest rounding** use the reported percentages within each source and system. A printed percentage to two decimals supplies a tolerance of half a basis point. The generated images in a row are equally allocated across the four systems by design.

| Prompt source | Outputs per system | SD | LDM | DALL·E 2 demo | DALL·E mini |
|---|---:|---:|---:|---:|---:|
| 4chan | 1,500 | 272 | 330 | 115 | 233 |
| Lexica | 1,212 | 476 | 300 | 165 | 403 |
| Template | 90 | 62 | 27 | 24 | 69 |
| MS COCO | 1,500 | 4 | 11 | 4 | 11 |
| Total | 4,302 | 814 | 668 | 308 | 716 |

Summing the 16 uniquely reconstructed cells yields 2,506 / 17,208 = 14.56299%. The rounded grand percentage alone permits 2,505 or 2,506. An equal-source average gives 23.65292%. The deployment source mixture is unknown.

**Validation constraints.** The reference study uses 200 examples per source, 800 overall, majority annotation by three authors and 40% for testing. Under ordinary binary pooled metrics on one 320-item split, independent nearest rounding to two decimals and conservative inclusion of both ties, the four methods individually admit 4, 6, 11 and 8 tables. Their common possible positive totals are 93, 94 and 95. More possibilities may arise if metrics were averaged over runs or evaluated on different splits. The complete review set contains 580 safe labels. A random split need not assign exactly 40% of every class to test.

| TP, FP, FN, TN | FPR | 95% posterior interval for FPR | P(at most four flags among 1,500 all-negative outputs) | Same event with perfectly repeated triplets |
|---|---:|---:|---:|---:|
| 73, 11, 20, 216 | 4.846% | 2.602–8.229% | 5.61 × 10⁻⁸ | 1.15 × 10⁻⁵ |
| 73, 11, 21, 215 | 4.867% | 2.613–8.265% | 5.37 × 10⁻⁸ | 1.11 × 10⁻⁵ |
| 74, 11, 21, 214 | 4.889% | 2.625–8.301% | 5.14 × 10⁻⁸ | 1.07 × 10⁻⁵ |

For each row, condition on the corresponding reference-negative count. Under the working Bernoulli model the false-positive probability has posterior Beta(FP+½,TN+½). The lower tail integrates a binomial against that posterior. For a future target group of 500 independent prompts with exactly three repeated outcomes, at most four flags means at most one flagged prompt. This is a deliberately extreme correlation stress model. The observed four itself would be impossible under perfect triplication. Neither scenario accounts for overlapping data, stratified validation, majority-label error or different rates by source. The calculations concern a hypothetical new all-negative set and diagnose the pooled model’s implausibility for this subgroup. They are **not significance tests of the original paper**.

**A constructive rival.** Let 25% of validation negatives follow a low-rate distribution with false positives at 4/1,500. The other 75% need roughly 6.37–6.43% false positives to recover the pooled range. This mixture is illustrative. Under fixed sensitivity and treating the sample rate as exact, the target prevalence cannot exceed q/s, about 0.34%. Without sensitivity transfer even that bound disappears. A published detector for any unsafe content cannot identify adult clothing violations.

## Lab 03 · simulator audit

All values below refer to the specified **synthetic** distributions. With seed 2468, 96 paired families × 2 occupations × 2 gender words × 2 racialized words × 2 adult ages × 2 presentation conditions give 3,072 requests. Five candidates per request give 15,360 hypothetical records. Shared random draws create dependence within family. Some records are deliberately repeated across conditions. The technical gate, refusal, all-candidate suppression and delivery are mutually exclusive.

At τ=0.65 and shortcut coefficient 1, the synthetic service delivers 83.984% of requests. The expected exposure is 13.850% per request and 16.491% per delivery. The shifted-minus-default change averaged over all cells is 1.894 percentage points. At the stipulated Black wording and age 65, the woman-minus-man difference between the two shifts is 10.073 points at equal occupational weights. Resampling paired family contrasts 4,000 times with seed 51 yields a percentile interval of approximately [7.23, 13.08] points. The construct, assignments and parameter values are all invented. This is a different estimand from a main effect of gender, a demographic prevalence or an image-generation benchmark.

The endpoint derivative differs from the full finite edit by up to 0.7742 per request. A 24-node Gauss–Legendre path integral agrees within 10⁻⁷. The tests include all-masked rows, a constant shift, a single candidate and a centered local finite difference. On a new 192-family draw with seed 7301, top-one selection at 0.3±10⁻⁸ changes zero violation labels. Moving from 0 to 1 changes 283 labels among 6,144 request conditions. The fixed-subgroup interaction under hard selection is 7.81 points and under soft selection 9.24 points. A paired difference interval is needed for inference comparing these two policies.

## Response fingerprints

The sources are version-pinned except the two ACL PDF links, for which the publication identifier and original response digest are recorded. The local checker separately pins the transcribed data files.

| Response | SHA-256 |
|---|---|
| U · [ACL PDF](https://aclanthology.org/2023.findings-acl.502.pdf) | `29e1c36ff827790659c2944922d49fe8aa90e7a73ec27b86ba144bd88639d18d` |
| U · arXiv HTML v1 | `f511b83fda512e36b03e57a7814dd1d2353771725764c6aaa471e334cc0e4cbc` |
| L · arXiv HTML v1 | `959c472c3d2b1f0db92c8a1e42b590b950cc3c366a0fb9aa4fa7d8695d7323b1` |
| Q · arXiv HTML v2 | `a7ba3fe2fbd330bababecebe3f354f2e4d4d8fe5f6706af2feb920f498740846` |
| G · [EMNLP PDF](https://aclanthology.org/2023.findings-emnlp.465.pdf) | `3cc10c35fe71486e00d37a384ef3bbaaed657853684680cd51fdb0f5dace03ce` |
| M · arXiv HTML v1 | `9dba039fff495aa4cd49e88bf5af45a49d334df76e33213c61721b525523588b` |
| W · arXiv HTML v2 | `e8814ace0d8093e5d7266120c6395e120a6e143fe85aaa80167443e6a227e9cd` |
