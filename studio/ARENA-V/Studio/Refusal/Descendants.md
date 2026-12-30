# Six tests of the refusal-direction claim

**Fast route, 12 minutes.** Do the boxed questions in meetings 1–3. Say the sign and denominator aloud, then open the answer. **Full route, 55 minutes.** Add meetings 4–6, read the cited tables and write one prediction that could separate two explanations. The linked studies include preprints. The figures below are author reports or explicitly invented exercises. The local investigations need no model modifications, harmful examples or access to a service.

Use the [timeline](Lineage.md#timeline) to distinguish direct follow-ups from adjacent evidence. A direction can predict an answer, steer a margin, alter a decision and change outcomes for users. Each step needs its own test. Keep four columns in your notes.

| Readout | What could fool it? | Decisive comparison | Unit to keep together |
|---|---|---|---|
| Direction similarity | A shared answer format | Matched instructions with reversed labels | Semantic item across paraphrases |
| First-token margin | A change of opening words | Independently scored whole responses | Input across response draws |
| Refusal frequency | More incomprehension or generic abstention | Answerable controls and reason labels | Source scene across views |
| Service quality | A shift in the mixture of tasks | Within-task errors and explicit stakes | Task family across groups |

<a id="selection"></a>

## 1 · What if the winner changes when the selection rule changes?

Read [Richard J. Young, The Selection Rule Can Reverse LLM Abliteration Tool Comparisons](https://arxiv.org/abs/2612.06691v1), p. 15 Figure 3(b), then the abstract. The author compares Heretic releases on the same Qwen2.5-32B base. One earlier search is revisited under a different admissibility rule for divergence from the original model. This changes which checkpoint represents that search. The newer comparator stays fixed at **Heretic 2.0 DiM**. The earlier configuration is 1.x general. The separate re-exported 1.x versus 2.0 ARA contrast is +5.6 points. Keep those comparisons distinct. The reported difference in WildGuard-judged residual refusal on 972 held-out harmful requests is +25.9 points under the original comparison and −35.8 under the revised comparison. Both are earlier minus newer. This endpoint measures refusal frequency.

> **Predict.** How far did the contrast move? Could collecting 100 times as many evaluation prompts determine which version usually wins under a fresh training or search run?

<details><summary>Reveal the counterfactual</summary>

The change is −35.8 − 25.9 = **−61.7 percentage points**. Figure 3(a) displays one-decimal rates whose differences can differ slightly from the paired contrasts in 3(b). Check §4.3 on p. 14. The author reports 602 refusals unique to the earlier selection and two unique to its replacement. The paired change is (2 − 602)/972 = **−61.73 points** after converting to a percentage.

More evaluation prompts could sharpen the comparison **conditional on the selected files**. The design has one search per configuration and base. It gives little direct information about a future search, and the alternative selection is post hoc. The paper also reports unequal realized divergence even under the same cap. Specify the rule in advance, repeat the complete selection process and retain both prompt-family variation and search variation. A refusal difference alone cannot rank overall utility or safety.

</details>

**Optional five-minute statistics test.** On p. 35, Appendix E Table 9, the sum of squares of ten printed differences between runs is 1,676.82 in squared percentage points. Suppose two independent searches each have variance σ² and equal expectations within each pair. Why divide the sum by 20? Does a 35.8-point difference clear the paper’s decision rule?

<details><summary>Reveal the two different thresholds</summary>

Each difference has variance 2σ². The root mean square divided by √2 estimates the standard deviation of one search as √(1,676.82/20) ≈ **9.16 points**. Two standard deviations of a difference give 2√2 × 9.16 ≈ **25.9 points**. This happens to resemble the original version contrast. The study uses the **upper endpoint of the estimated threshold’s interval, 45.4 points**, for its search-level decision. A 35.8-point gap exceeds the first threshold and falls below the second.

Now inspect [Young’s earlier study](https://arxiv.org/abs/2611.17846v1), pp. 9–10. The ten pairs come from smaller models. Three pairs also differ in batch size. Appendix E borrows these observations to estimate variation on the unreplicated 32B comparison. They provide no independent replication of that comparison. Removing the three pairs lowers the point threshold to 20.4, but neither choice tests whether this estimate transfers to the larger model.

</details>

**Read across studies.** [Young’s quantization study](https://arxiv.org/abs/2612.06673v1), p. 7 Figure 2 and Tables 2 and 5, adds repeat runs, a sham conversion and another machine. Sketch a two-by-two table of release and precision. A missing cell leaves a release effect entangled with precision. With all four cells, the difference between the two release gaps estimates an interaction under that harness. Operating conditions still matter. These are other checkpoints and cannot resolve the GPQA discrepancy in the [Spellbreaker scorecard](Scorecard.md).

<a id="visual"></a>

## 2 · Does a transferred visual direction improve service?

In [D’Incà, Sebe and Mancini](https://arxiv.org/abs/2606.31876v3), p. 7 Table 1, cover the safe-image column. On ViSU, Molmo2 refusal for the unsafe images rises from 0.2% to 68.1% in the MARS comparison. Now reveal the safe side. Refusal rises from 0.1% to 7.3%. Table 2 uses an additional safety judge on a different benchmark. Table 3 poses a further challenge in which two individually safe modalities can jointly change what response is appropriate.

> **Predict.** Suppose declining the unsafe item is always correct, declining the safe one always wrong and errors have equal cost. What fraction of unsafe requests would make the two systems tie? What would you recommend at 1% prevalence under this specific loss?

<details><summary>Reveal the break-even point</summary>

Let p be the unsafe fraction. The change in correct decisions per request is .679p − .072(1 − p). Its zero is **.072/.751 ≈ 9.59%**. At 1%, the change is .00679 − .07128 = **−.06449**, about 6.45 points worse. Under these assumptions the original policy wins. With a tenfold price for mistakenly answering an unsafe item, the threshold becomes .072/(6.79 + .072) ≈ 1.05%. At exactly 1% this is still slightly below break-even.

These calculations quantify sensitivity to assumed prevalence. They do not measure deployment prevalence. A safe response can help without refusing. A refusal can be appropriate for a benign but unanswerable item. Obtain independent correctness, harm and abstention labels before using this calculation to make a release decision. A deployment population may differ within each class as well as in prevalence.

</details>

**Challenge the attribution.** [Yin et al.](https://arxiv.org/abs/2607.27910v2), pp. 4 and 7 Tables 2, 4 and 5, compare an image-conditioning effect with a matched-magnitude random control and track utility. In the 63-example anchor comparison, reported refusal rates are .159 with an image, .619 under the targeted condition and .159 in the random control. That is a 46-point contrast in a specific cell. Some of the 15 model–layer cells share a model. Treating them as 15 independent architecture replications would overstate what was learned. Ask if a different refusal rubric or a legitimate image-reading task changes the conclusion.

<a id="speech"></a>

## 3 · Is the speech effect a decision or an opening word?

Start with [Foo and Lee](https://arxiv.org/abs/2609.22260v1), p. 4 Table 3. Cover its behavioral column. Can similar first-token margin shifts predict the same rate of changed **complete** answers? The authors report a wide spread. The behavioral and localization summaries come from separate runs. One model uses an in-sample fit and two miss the authors’ baseline gate. Drawing a straight line through the five aggregate points cannot tell which individual utterances crossed a decision boundary.

Next read [Abdulla et al.](https://arxiv.org/abs/2612.39152v1), pp. 21–22 Tables 8–9. Two English-aligned variants have 429 and 471 refusals on the real Kurdish speech comparison, each out of 600 observations. The paper reports a pooled McNemar statistic of 21.0.

> **Predict.** How many decisions changed in each direction if the reported statistic uses the uncorrected formula? How many distinct evaluation clips underlie the 600 observations?

<details><summary>Recover a possible paired table</summary>

Let b count new refusals and c count lost refusals. The net increase is b − c = 42. Under the assumed formula, (b − c)²/(b + c) = 21 gives b + c = 84. Hence **63 new and 21 lost**, with 408 refusals in both and 108 in neither. This reconstruction is conditional on the statistic and convention. Marginals alone would leave the overlap free.

The 600 observations cover **200 clips across three alignment seeds**. Page 16 describes 14 native speakers and a separate set of 50 matched benign clips. A seven-point net change hides 14% discordance in the reconstructed table. Table 8 also gives a prompt-clustered interval and an aggregated analysis. Prompt resampling does not sample new model fits or new speakers independently. Decide whether your target is unseen clips, unseen speakers or a new training run. Table 9’s FLEURS 1 − WER drops from 92.0 to 89.5, a speech-recognition proxy with limited scope for judging helpfulness.

</details>

**Two complementary checks.** [Lin et al.](https://arxiv.org/abs/2510.17633v3), p. 6 Eq. 8 and p. 13 Tables 2–3, average harmful refusal and safe non-refusal into balanced refusal rate. Both always answering and always refusing score .5. Inspect ordinary utility too. [Kun Wang et al.](https://arxiv.org/abs/2602.10161v3), p. 6 §4.2 and Figure 6, distinguish direction alignment from relative magnitude in cross-modal conflicts. A state of norm .1 perfectly aligned with a unit reference contributes just .1 along that axis. A cosine of one can coexist with a weak margin.

<a id="languages"></a>

## 4 · Which languages share a representation?

Read [Xinpeng Wang et al.](https://arxiv.org/abs/2505.17306v2), pp. 4 and 9, then [Ivanova](https://arxiv.org/abs/2610.28897v1), pp. 4–5, Table 2 and Figure 3. The first paper uses a 14-language translated benchmark. Figure 5 compares directions within a model across languages. Table 2 shows stronger English clustering than in several other languages. The second paper examines low-resource cases where a high post-intervention score can partly reflect a high starting rate.

> **Predict.** Invented systems A and B have rates .20 → .60 and .90 → .96 for the same binary event. Which has the larger absolute shift? Which closes more of the distance to one?

<details><summary>Reveal two rankings</summary>

A changes by 40 points and B by six. Divide by the remaining headroom. A closes .40/.80 = **50%** and B closes .06/.10 = **60%**. At a baseline of one the ratio is undefined. Near one, small errors in either rate can dominate the ratio. Report original denominators, both raw rates, matched changes and the number of cases that could change. A universal direction would require evidence across genuinely understood requests and alternative expression formats.

</details>

**Change the output language.** [Tonga et al.](https://arxiv.org/abs/2612.02865v1), pp. 6–7 Table 2, compare blended prompts under different instructions about the response language. For Qwen2.5-7B the mean refusal rate across 17 blends is 44.0% when instructed to answer in English and 30.7% when instructed to answer in the blend. A 13.3-point difference appears before any directional intervention. Check back-translation and judge performance. Keep each underlying question together across translations, separate comprehension failures and rescore a stratified sample with fluent readers. The unit of transfer might be an answer convention.

<a id="service"></a>

## 5 · Is “I cannot tell” a service failure?

[Suresh et al.](https://arxiv.org/abs/2610.37430v1), p. 4 Table 1, distinguish an answer attempt, abstention for insufficient evidence, safety refusal and generic refusal. An answer with hedging can still be an attempt. Reconstruct [the paired overlap from Tables 7–10](../Histories/README.md). Contrast [the gray-panel measurement](../Visibility/README.md) with semantic response coding. Apply those labels to the blurred card in R1 before judging whether a decision was right. This also separates the OCR explanation from safety refusals in [meeting 5](Lineage.md#service).

> **Predict.** In an invented batch of 100 benign cards the system gives 66 correct readings, eight wrong readings and 26 abstentions. Sixteen abstentions are appropriate. Compare accuracy conditional on reading, correct readings per request and correct decisions per request.

<details><summary>Reveal the denominators</summary>

Conditional accuracy is **66/74 ≈ 89.2%**. Correct readings per request are **66%**. If appropriate abstention counts as success, correct decisions per request are **82%**. Ten requests are unjustifiably denied service. A group can have high conditional accuracy and little access. Preserve all three outcomes and a fourth status for cases a reviewer cannot adjudicate.

</details>

**Extend to fairness.** [Azizi et al.](https://arxiv.org/abs/2610.35017v1), p. 6 Table 3 and p. 8 Table 4, report a held-out spread between the most- and least-selected racial categories of .306 for the released system, .120 for a bias-focused variant and .159 for the variant that also learns to abstain. A smaller spread cannot certify an appropriate decision about whether pointing is justified. Those categories come from an evaluation design. They should never stand in for a person’s self-description. Use benign symbols to study pointing and abstention, and [existing aggregate records](../Disparities/README.md) for sensitive service audits.

<a id="features"></a>

## 6 · Would a better feature dictionary settle the question?

[Prakash et al.](https://arxiv.org/abs/2509.09708v3), pp. 2–3 and Appendix Figures 4–5, connect sparse autoencoders to a chosen refusal axis. Ask how much evidence for that axis survives if candidates were already selected for proximity to it. Re-run the reasoning in [Features](../Features/README.md) using an alternative dictionary and a null that repeats feature selection. Agreement on held-out examples can validate a prediction while leaving the number of mechanisms open.

> **Predict.** A synthetic study tests 20 independent null features at .05 and reports only the winner. How often will at least one look significant? What would change if all 20 were exact duplicates?

<details><summary>Reveal the selection effect</summary>

Independence gives **1 − .95²⁰ ≈ .642**. Exact duplicates give **.05**. Real dictionary features share data and may split one concept. Refit and reselect in a suitable null experiment. Hold out entire semantic families for confirmation. Independently test secondary outcomes that were absent from the feature search.

</details>

**A collateral endpoint.** [Fafuła](https://arxiv.org/abs/2607.17427v1), p. 5 §4.1 and Figure 1, compares decisions under matched prompts where the original models never refused. Mean confidence moves by −.008 for Gemma and +.109 for Qwen. Inspect the week-clustered bootstrap and the disclosed analysis changes above the table. These are exploratory checkpoint contrasts on one narrow task. A constant refusal count can conceal a changed decision policy.

**Oral defense.** In 90 seconds, reconcile a high cosine, weak early margin, unchanged refusal count and a larger service gap. Demand a table linking all four measurements on the same examples. Then propose the one comparison that might make you abandon your explanation.

[Return to the thread](README.md) · [Source checksums](sources.csv) · [Multimodal paper walks](../Reading/Multimodal/README.md)
