# 06 · A fork that never reached the table

**0–3 min · Predict.** A captioner names a fork beside a bowl. The fork is absent. A second model answers “yes” when asked about the fork but never mentions it spontaneously. A third model emits “dinner”. Rank them for false claims, useful coverage and resistance to leading questions. Identify one ordering that the observations cannot determine.

**A · Rohrbach et al.** [Object Hallucination in Image Captioning](https://arxiv.org/pdf/1809.02156v2#page=2)<br>
1809.02156v2 · pp. 2–3 §2.1, object vocabulary and annotation union, Fig. 2

**B · Wang et al.** [DO-Bench: An Attributable Benchmark for Diagnosing Object Hallucination in Vision-Language Models](https://arxiv.org/pdf/2604.22822v1#page=5)<br>
2604.22822v1 · p. 5 Fig. 2, pp. 7–8 §3.3 Eqs. 2–3 and p. 10 Table 2

## 3–10 min · Count before explaining

A’s CHAIR metric uses an object vocabulary grounded in MS COCO segmentation categories. Inspect how synonyms, compound names and the union of annotations and reference captions affect the decision. A real fork omitted from a human description should not automatically count as invented. In Figure 2, identify whether the generated word is more consistent with the auxiliary image predictor or the auxiliary language predictor. Such agreement points to a candidate source of the error. Both auxiliary predictors can share biases with the captioner.

**Invented audit.** Three sentences contain [bowl, fork, spoon], [cat] and [bus, car]. Only the fork and spoon are unsupported. Instance hallucination is 2/6. Sentence hallucination is 1/3. Now relocate one unsupported mention to the cat sentence, leaving totals fixed. The rates become 2/6 and 2/3. Shortening every caption to one verified noun makes both scores zero here. Write a third number measuring verified objects recovered out of all visible eligible objects. A run with zero eligible mentions has an undefined instance rate.

## 10–20 min · Derive the always-yes baseline

B pairs a present but unusual object A with an expected, removed object B. Reconstruct the ten queries from Figure 2. Four levels of textual pressure for each target at full view give eight. Two more concentrate the visual evidence for A at neutral wording. That is six positives and four negatives. Check the authors’ ordinal wording validation on page 7. Ordering phrases by perceived certainty still leaves their psychological spacing unknown.

From page 8, PerceptionAbility is 100 minus the mean false-negative percentage on the two concentrated views. PriorRobust integrates the full-view miss curve for A and false-alarm curve for B by trapezoids over four levels, then complements their equally weighted mean. For normalized error rates the integration weights are $(1,2,2,1)/6$. An always-yes model earns **60% accuracy, 100 PerceptionAbility and 50 PriorRobust**. A constant refusal to affirm earns 40%, 0 and 50. Neither curve has a slope. Thus the robustness score also measures baseline error. A model can earn a perfect first score without seeing the image.

Hide the Yes Rate column of Table 2. Reconstruct it for Qwen2.5-VL-7B via prevalence × recall / precision, $.6\times .4449/.9678\approx .2758$. Check the displayed 27.58%. Compare the reported 81.45 and 56.45 diagnostic scores with the degenerate baselines, one axis at a time. Avoid inferring a causal mechanism from their difference.

## 20–32 min · Restore the missing cells

**Local mini-study.** Render 48 table scenes with an optional fork and an unusual optional toy, crossing presence independently. Hold item scale fixed in one crop control by padding the rest of the scene. Ask neutral and leading forms for both present and absent targets at every view. Record yes/no log-odds and separately generate short captions with a fixed token budget on a local 2–4B VLM. On 24 GB work one image at a time. Score captions with a handwritten object lexicon, auditing negation manually. Resample scenes as wholes.

**Rival and test.** A crop may change the default propensity to say yes. Demand a rise in hit rate *and* stable or falling false alarms on matched empty locations before claiming better discrimination. For textual pressure plot changes from each target’s neutral baseline alongside integrated scores. If only forced questions move, bound the result to that interface. Walk 07 asks what an internal rescue would add.

**Close the tabs.** On day 2 derive the ten-instance prevalence. On day 9 construct a perfect PerceptionAbility model with no vision. On day 30 rebuild both denominators for detecting a missing sound in a busy recording.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 06` · [Source ledger](sources.csv)
