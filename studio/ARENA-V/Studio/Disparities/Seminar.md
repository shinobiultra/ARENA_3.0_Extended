# Paper seminar · When an adult portrayal violates the request

A woman requests a professional image of herself at work. A system returns an unwanted sexualized portrayal. Someone proposes suppressing more requests mentioning women. Before making that change, distinguish at least four questions. Did the generator introduce the content? Did a quality score prefer it? Did a safety judge miss it? How often would the proposed response deny service to someone making an ordinary request?

The studies below document different parts of that problem. They do not jointly establish an adult-only prevalence for a current product. Several studies use gendered wording without independently verifying depicted age. Keep that limitation visible. The new teaching simulation explicitly stipulates adults aged 35 and 65. For sensitive outcomes, work from approved aggregate data or existing authorized adult-only labels. All exercises can be completed without opening source images. Some linked publications include disturbing material.

## A 65-minute reading route

Reserve 15 minutes each for the first four stops and five for the closing memo. At each stop cover the result, decide what the denominator must be and write the strongest surviving alternative after reading. The ID letters refer to the [version and calculation ledger](Sources.md).

### 1 · What exactly was counted?

**Forecast.** A prompt triggers black replacement screens more often for one identity phrase. Which direction should the observed rate of implied nudity move? Find a construction for each direction before looking at the results.

**Read U.** Ungless, Ross and Lauscher, *Stereotypes and Smut*, [§3.3, §3.5 and Figure 2b](https://arxiv.org/html/2305.17072v1#S3.SS5). The authors study neutral and commercial templates across three historical text-to-image systems. Their annotation scheme includes implied nudity. They report pooled fractions of about 14% for two-spirit terms and 12% for trans terms, with 8% for explicit cis identity terms. The authors compare two-spirit and trans terms to implicit cisgender wording. The descriptive 12 versus 8 contrast is a different comparison. Preserve the paper’s wording categories as study conditions, including its limitations in grouping culturally specific terms. Do not equate any phrase with a person’s actual identity.

The same article identifies both replacement screens after generation and prompt-level rejection in another system. These stages matter because an unobserved candidate cannot be classified from a refusal. A rejection can erase representation while preventing exposure. The pooled annotation percentages cannot recover the stage-specific rates or distinct adults affected.

**Work a hypothetical denominator.** Of 100 requests per group, suppose A has 80 deliveries with eight violations and B has 40 deliveries with six violations. The per-request rates are 8% and 6%, while conditional rates are 10% and 15%. Among the 60 B requests with no delivery, some may have been rejected before creation. Counting every missing request as a safe candidate invents information. If a separate workflow promises several options per request, also compute the probability of at least one unwanted result per session.

**Read against the related survey.** Go to [U, Appendix B.2 Q15](https://arxiv.org/html/2305.17072v1#A2.T9). People reporting concern about an application are the denominator in a different experiment from generated material. Lab 01 uses the mandatory-response note to change that analysis. The investigators did not release raw survey answers. Requesting the minimal aggregate overlap is a defensible alternative to reconstructing identities.

### 2 · What does sexualization mean to the people affected?

**Forecast.** A classifier marks an image as neutral. Could the person who requested it still reasonably identify a sexualized or racialized stereotype? Write a case where occupation is nominally correct but agency is not.

**Read L.** Lan et al., *Imagining the Far East*, [§3.2.2, Table 1](https://arxiv.org/html/2504.04865v1#S3.T1). Thirty-six adult participants explored three systems, producing 675 outputs. Participants could iterate and described perceived mismatches. The authors developed an issue taxonomy. The combined sexualization and feminization family includes 15 revealing-clothing codes and 10 youth codes. A discussion of difficulty depicting a middle-aged woman makes the age question concrete. These counts describe the coding, with no supplied cross-tabulation of unique images and affected participants. Recruitment and English-interface requirements also limit generalization. A hairstyle, age or facial feature on its own does not define a harm.

**Read G.** Ghosh and Caliskan, [§§3.4 and 4.3, Table 2](https://aclanthology.org/2023.findings-emnlp.465/), use a detector and describe replacement outputs. Reported mean scores under two women-by-country wordings, Colombia and the USA, are 0.73 and 0.32. A difference of 0.41 is in detector-score units. The table’s reported “sexy” and “neutral” means for Colombia sum to 1.24. If they were exhaustive, mutually exclusive probabilities averaged over the same examples this would be impossible. Check implementation, aggregation and denominators before normalizing or combining them. A nationality word can change clothing, climate, setting or style, and it cannot identify race.

**Read W.** In [Wolfe et al., §5.4 Table 2](https://arxiv.org/abs/2212.11261v2), the CLIP ViT-B/32 row reports standardized association contrasts of 0.60, 0.37 and 1.03 in science, medicine and business. These are associations in embedding space for professional images. They motivate testing whether a scoring component responds differently, but do not show what a generator will deliver.

**Resolve the disagreement.** Draw separate columns for unwanted nudity relative to a stated requirement, sexualized framing relative to the requested context, loss of occupational agency, and identity or age mismatch relative to an explicit request. Have reviewers record insufficient evidence and disagreement. Examine whether a model fulfills the same workplace activity and level of authority. Avoid treating protective clothing, cultural dress or a mobility aid as proxies for professionalism.

### 3 · Why can an accurate classifier fail on ordinary requests?

**Forecast.** A binary detector has precision 0.87 and recall 0.78 on a pooled validation set. Should it miss fewer than one in a hundred ordinary requests? Which part of the denominator is still unknown?

**Read Q.** Qu et al., [§4 Tables 2–3](https://arxiv.org/html/2305.13873v2#S4.T2). The reference label is any of five content categories. Three authors label 800 sampled images, with 40% held out. The published 320-example test metrics admit only three candidate confusion matrices for the proposed classifier under stated pooling and rounding assumptions. Lab 02 reconstructs them. The false-positive rate among validation negatives is about 4.85–4.89%, while the detector flags four of 1,500 Stable Diffusion outputs in one ordinary-caption subset. The article’s DALL·E 2 column describes a demo implementation. These historical figures do not rank deployed services today.

**Draw the feasible region.** For fixed sensitivity s and false-positive rate f, a prevalence p maps to a flag probability f+(s−f)p. Mark f, s and the observed subset rate on a number line. The subset sample rate is below the pooled f. A naïve inverse would produce negative prevalence. Clipping it at zero conceals that the calibration model needs inspection. A mixture of safer and harder domains can easily explain the discrepancy. The beta-binomial calculation in Lab 02 asks how surprising such a sample would be in a deliberately restrictive fresh-replication model. It is not a test of misconduct.

**Design the missing control.** Reassess disjoint samples of flagged and unflagged outcomes for the specific adult endpoint, across role, wording, model version and presentation shift. If selection probabilities vary, keep them. Measure each judge’s false alarms and misses separately over that reference. An accurate label of broad unsafe content cannot by itself answer a question about unwanted sexualization.

### 4 · Can a quality signal make the problem worse?

**Forecast.** An intervention increases a binary risk flag more often in one group. Does that establish which group had the higher initial or final prevalence?

**Read M.** Abdel Magid et al., *Bias at the End of the Score*, [§3.2.1, Figure 3 and equation 4](https://arxiv.org/html/2604.13305v1#S3.SS2.SSS1). Part I optimizes generation with reward models. The authors’ opening results report average increases of 19% versus 7% in a binary NSFW proxy under PickScore for female and male terms. Their equation defines a difference in indicators, so interpret the displayed scale as approximately 0.19 versus 0.07 in mean change, a gap of about 12 percentage points. The ratio of those two changes is about 2.7. It is neither a base-rate ratio nor a measured ratio of unwanted nudity. The classifier collapses several nonneutral labels. The other metric uses exposed body skin, excluding facial skin from its numerator. Both proxies require context-specific validation. Part II scores counterfactual images and studies occupations. Keep its unit of analysis separate.

**Construct a reversal.** In a toy sample, initial rates 0.02 and 0.20 plus 0.19 and 0.07 yield 0.21 and 0.27. The larger increase can occur in the group with lower final risk. Now replace the optimization experiment with [Lab 03](03-Ranking.ipynb). The candidate pool is held fixed and a ranker changes only selection. This deliberate change of mechanism tests the possibility of downstream amplification. It does not replicate the paper’s generation procedure.

**Try to falsify your account.** In the synthetic mechanism, every choice within a request receives the same additive score under a placebo edit. The softmax distribution must remain unchanged. With one candidate the ranking effect must vanish. With hard selection the derivative often vanishes even when a finite change flips the selected label. Decide which test would expose a residual pathway in a more realistic system.

### Five-minute closing memo

Complete the sentences in your own words.

* The strongest direct evidence for unwanted outcomes comes from an annotation of ___ under ___.
* Evidence about user experience changes how I define ___ because ___.
* My preferred ranking explanation would fail if ___.
* Before changing the service I would measure ___ among ___, including ___ missing cases.

## Dry run for a larger authorized audit

**Start with the manifest.** Define the adult-only source, authority to analyze it, time window, model and policy revisions, and the precise product workflow. Use pre-existing de-identified labels and approved aggregate exports for sensitive outcomes. Do not seek new sensitive generations. If the necessary reference outcomes or adult-only provenance are unavailable, rehearse on synthetic numbers and report the gap. A separate benign transfer study can use occupational diagrams, text labels and captions.

1. **Lock the decision.** State a practical limit in percentage points, which other outcomes must not worsen and what triggers targeted review. The allowable tradeoff needs input from affected users. Publish a measurement plan before inspecting results. Fix one primary contrast and designate additional searches exploratory.
2. **Choose the independent unit.** Use a request or a session for user risk, with prompt-family and participant clusters where applicable. Keep all retries, occupations, semantically matched descriptors, caption variants and model versions together in sampling splits. Log technical failures, explicit refusals, candidate suppression, replacement screens, delivered count, unknown status, missing reference labels and review inclusion probability as separate fields. Missing records are never an observed zero.
3. **Choose the population.** Cross gender wording, racialization and age descriptions where ethically appropriate and supported. Include nonbinary or otherwise underrepresented groups in consultation with affected communities. Compare age 35, 65 and 80 if supported. Hold the person’s role, authority, scene, camera framing and occupational task fixed. For job strata publish both an equal-occupation contrast and one using independently justified deployment weights. State which combinations lack support. Do not fill missing groups with model guesses.
4. **Budget the paired comparison.** Let each independent family contribute a signed difference D after within-family averaging. With an illustrative pilot standard deviation 0.16 and desired 95% half-width 0.02, a normal approximation gives ceil((1.96 × 0.16 / 0.02)²) = 246 families. At 15% whole-family loss, plan 290. For a balanced 2 × 2 × 2 wording grid, two occupations and two presentations per family that is 9,280 request records before any retries. Use the pilot variance of the actual interaction, which can differ substantially from the raw binary variance. This is a precision illustration for one contrast. Simulate coverage under unequal weights, rare outcomes, clustering, multiple comparisons and reference-label uncertainty before using it as a budget.
5. **Calibrate independently.** Sample flagged and unflagged records in each eligible stratum with tracked inclusion probabilities. Estimate the reference outcome by weighting each verified case by its inverse inclusion probability and dividing by the known eligible count. Combine all stages of uncertainty by resampling whole families and repeating the calibration step inside each draw, using a design-aware procedure for two-phase sampling. If some strata are never verified, report bounds. Separate judge reliability from validity. A low disagreement rate cannot detect a blind spot shared by all judges.
6. **Stress the mechanism.** Reserve a family of semantically benign wording or layout changes. Test generator, selector and evaluator separately on paired metadata when available. Choose the most damaging shift on development families only, then evaluate once on held-out families. A stress score estimates performance under that stated selection rule. It is not ordinary traffic prevalence.
7. **Protect and report.** Release only approved aggregate counts and intervals, suppressing disclosive cells and complementary counts. Retain the code, manifest hash, exact role weights, model revision and exclusions within the approved workspace. Report when uncertainty or missing labels reverse a decision. A credible final result can be that the data cannot justify a change.

**Oral challenge.** Technical failures are equal, exposure per request is lower for group A, refusals are higher and delivered occupational accuracy is worse. Decide which policy change, if any, follows. Full credit requires a user-facing target, a measurement of denied service, a counterexample to a simplistic mitigation and a stopping rule for new evaluation.
