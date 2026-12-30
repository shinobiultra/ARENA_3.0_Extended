# The second interview · four disputes about language models

A collaborator has ten minutes to decide what to fund next. You have to tell them what the evidence changes. Take **one 20-minute case** before trying the 95-minute full examination. Use the marks to decide which argument to practice next.

**Every model result, case, team, gate and observation in the examination is invented.** The short reading notes at the end identify published ideas separately. No outside dataset, model, protected test split or GPU is needed. The numerical checker uses the Python standard library.

### How to sit it

- Run `python defense.py A` from this directory, or `python defense.py all` for four cases. The [examiner](defense.py) waits for a probability, a rival and a decision before giving more evidence. It prints a transcript at the end and writes no files. To use this document alone, keep all reveals closed. Choose L or R at the first reveal, open just that challenge, then take the common second reveal and key. A partner can play the reviewer.
- **Minutes 0–3.** Give the forecasted event a probability from 0% to 100%. Name one observation that could change your mind. Commit before opening any tables.
- **Minutes 3–10.** Inspect the first evidence. Say which quantity you would estimate. Choose a reviewer. Each asks for a different calculation. Acknowledge a premise you could be wrong about.
- **Minutes 10–16.** Open the second evidence. Work on paper. Present a 60-second recommendation beginning with one number. Say which original sentence must change.
- **Minutes 16–20.** Check the worked reply and grade the reasoning. Keep the forecast score separate. Finish with the [commission decision](#commission) after all four cases.

### What these cases add to the long course

The [Atlas](../Atlas/Handbook.md) gives individual experiments. The IDs below refer to that handbook and the [reading library](../Reading/README.md). These are four specific gaps to test **after** the related lessons. If you have time for only one original lesson this week, use the bold ID in the case you missed.

| Hearing | Start here | Existing exercise | Extra decision in this examination |
|---|---|---|---|
| [A · Apprenticeship](#heads) | **1.3.2**, 17.2, A5, X3 | Separate copying from answer priors and inspect a developing head. | Does evidence from a finished checkpoint tell us which computation a learner had to acquire first? |
| [B · Three red tokens](#belief) | **5.5**, 11.3, X26, G33 | Distinguish candidate states with continuations and test aligned interventions. | Compute the shortest identifying forecast horizon and diagnose a competing memory path. |
| [C · Insurance](#repair) | **8.1**, 1.4.1, X27, X28 | Compare repair with removal and vary score scale. | Decide whether an opposing response protects the answer, the logit margin, both or neither. |
| [D · Two corrections](#edit) | **9.6**, 9.7, X34, X35 | Predict spillover from one edit and test retention. | Prove when further editing cannot satisfy the contract, even with unlimited iterations. |

The [practice defenses](../../Practice/09-Trial.md) ask you to audit a record. The [math exam](Methods.md) asks you to derive a measurement. Here a reviewer can change the decision halfway through your argument. You still owe them a prediction that can lose.

<a id="heads"></a>

## A · Did the apprentice have to learn to copy?

**The abstract.** “An induction head becomes a function-vector head. Interrupting copying during training will therefore prevent few-shot learning.” The first score measures attention to the successor of a repeated pattern. The second measures the effect of a head’s task-dependent output on recovering a demonstrated mapping. The team declares a head positive when its score passes a prespecified cutoff.

At an early checkpoint 16 of 32 heads are induction-positive. At the final checkpoint 10 of those 16 and six of the other 16 are function-vector-positive. One reviewer calls this “lineage.” A second asks where the heads sit in the stack.

**Forecast A.** The team will compare a temporary early intervention on induction-positive heads with an active control that perturbs matched negative heads. We call the control the sham. At a fixed training budget, will the targeted branch average **at least five percentage points worse** on held-out few-shot accuracy? Write the probability and explain how you could believe this event likely yet reject the abstract.

<details><summary>A1 · A map of the head slots</summary>

This is one discovery run. “Both” means early induction-positive and late function-vector-positive at the same head index.

| Stack region | Slots | Early positive | Late positive | Both |
|---|---:|---:|---:|---:|
| Lower | 16 | 4 | 4 | 1 |
| Upper | 16 | 12 | 12 | 9 |

Reconstruct both two-by-two tables. Then choose one reviewer.

- **L** wants to know whether the slot history is exceptional.
- **R** wants to make the training intervention interpretable.

</details>

<details><summary>A2L · The developmental biologist</summary>

I was expecting eight overlaps if the lists were unrelated. Is ten exciting? Calculate the expected total under uniform reshuffling of late labels **within** region, holding the two regional totals fixed. Name a dependence that invalidates even this more careful null. Would evidence that early and late scores coexist in one head be sufficient to identify a precursor?

</details>

<details><summary>A2R · The optimizer</summary>

The engineer proposes disabling the 16 early positives and comparing with 16 negative heads from the same depth distribution, without replacement in the same model. Can this control be built? Give a feasible alternative and state which population your answer now concerns. Explain why setting a head’s output to zero is a poor way to identify an individual computation it performs.

</details>

<details><summary>A3 · The interrupted training runs</summary>

In five independently initialized training runs, the team forks **two** continuations per run from a saved early state. Within each region it pairs equally many eligible positive and negative heads, at most four pairs per region. Pairing uses only early layer, output scale and gradient summaries. The targeted branch temporarily gates the positive member of each pair. The sham gates its negative partner for the same window. Gates are removed before evaluation. Assignment of intervention to continuation is randomized independently within each run. Each pair shares its data order, optimizer snapshot and evaluation prompts. No heads are chosen using final outcomes.

Each accuracy below uses the same fixed set of 200 few-shot trials. Loss is evaluated on another fixed set. The last three columns use the first post-window checkpoint crossing a prespecified validation-loss threshold. All ten branches crossed before the 120k limit. S denotes sham and T denotes targeted. Crossing times use thousands of steps. Δ is T minus S in percentage points at each branch’s own crossing.

| Run | S 100k % | T 100k % | S crossing | T crossing | Δ |
|---|---:|---:|---:|---:|---:|
| 1 | 78 | 66 | 97 | 109 | +1 |
| 2 | 72 | 66 | 95 | 100 | 0 |
| 3 | 81 | 70 | 98 | 111 | −1 |
| 4 | 75 | 71 | 93 | 101 | +1 |
| 5 | 79 | 72 | 95 | 103 | −1 |

A reviewer offers to double the number of evaluation prompts. Another offers five fresh training runs. Work out the exact two-sided randomization probability for the fixed-budget mean under the sharp null of zero effect on either continuation in every pair. Explain what happens if a sixth targeted branch never crosses. Choose which offer answers the precursorship claim more directly.

</details>

<details><summary>AK · Worked reply and a stronger experiment</summary>

**Forecast A occurs.** The fixed-budget changes are −12, −6, −11, −4 and −7, averaging **−8 points**. The late accuracy differences at each branch’s own threshold average **zero**. Reaching it takes 12, 5, 13, 8 and 8 thousand extra steps, averaging **9.2k**. I would report a learning delay under this particular intervention. I would remove “prevent.” Matching progress can conceal the compute cost. Equal average accuracy at different stopping times cannot certify equal mechanisms or statistical equivalence.

**L.** Write cells as both, early only, late only, neither. The lower region gives (1,3,3,9) and the upper (9,3,3,1). Pooled late-positive rates are 62.5% and 37.5% for early positive and negative slots. Within the lower region both are 25%, within the upper both are 75%. Conditional reshuffling predicts 4×4/16 + 12×12/16 = **10 overlaps**. Ten matches that expectation exactly. It does not show individual heads have no history. Even within a region, exact layer, shared inputs and compensation between heads can destroy exchangeability. A head can carry two correlated signals without either being a prerequisite for the other.

**R.** The upper region has only four negatives for 12 positives. All 16 positives cannot be matched in this way. At most four positive–negative pairs per region fit. A restriction to common support changes the question to the selected, matchable heads. Report the unmatched slots and the realized pair count. Muting every output of an attention head changes its other functions and the optimization trajectory. Even carefully matched sham damage may be unequal.

**Inference.** The assignment permits 2⁵ = 32 sign patterns with the prompt set fixed. Only the two patterns with all signs alike reach an absolute mean of eight. Thus **2/32 = .0625**. A directional test fixed in advance would give .03125. The probability forecast by itself does not specify a statistical test. Repeated trials improve resolution within a branch. Fresh independently randomized runs address variation across training histories. Neither alone identifies *which* computation was interrupted.

**A decision worth buying.** Choose the five new training runs. Use a selective restoration contrast in a later study. In a toy repeated-symbol language, return only the correct successor signal during the window in one branch. In another, return a time- and magnitude-matched signal with successor identities permuted. Check restoration on a copy-only diagnostic, a noncopy task and a general loss trace. Lock a later function-vector test on unseen mappings. Equal rescue by the permutation weakens a specific copying story. A successful rescue may itself add a new teaching signal. Include a branch receiving that signal with intact heads. If crossing fails, report non-crossings, fixed-budget outcomes and time censored at the cap. A completers-only mean would select on an outcome of treatment.

**Take home.** Hand over a paired training diagram, the two regional tables and a budget request distinguishing extra branches from extra prompts. Return to [the induction walk](../Reading/Walkthroughs/02-Induction.md) to check which in-context endpoint your claim actually uses.

</details>

<a id="belief"></a>

## B · The first two red tokens

**The abstract.** “A two-coordinate summary is the model’s complete belief state.” In this synthetic language a prefix names an archive. Each sequence has one hidden bag whose red probability θ is .2, .4, .6 or .8. The archive changes the probabilities of drawing these bags. Once drawn, the same bag generates an arbitrarily long sequence of independent red or blue tokens with replacement.

From a hidden state at the archive boundary the team can decode two numbers, the model’s probability of R next and its joint probability of RR next. On each of two withheld prefixes the numbers are .50 and .30 respectively, matching the generator. The team swaps the underlying two-dimensional activation between those prefixes, leaves all other cached information intact, supplies exactly RR and reads the probability of R next. A colleague says a perfect two-token forecast must transfer.

**Forecast B.** Will the average fraction of the donor gap transferred in the **two swap directions** be at least one half? Use (swapped − recipient)/(donor − recipient) for each signed comparison, provided the unedited gap is nonzero. Name the more damaging failure for the abstract, a bad readout or an incomplete state.

<details><summary>B1 · The archivist opens the records</summary>

Each prefix changes only the distribution over bags. Rows are integer weights out of 16.

| Archive | θ = .2 | θ = .4 | θ = .6 | θ = .8 |
|---|---:|---:|---:|---:|
| Ash | 3 | 7 | 1 | 5 |
| Beech | 5 | 1 | 7 | 3 |

Write the probability of one **ordered** string containing *a* red tokens and *b* blue tokens. Decide how long an observed string must be to distinguish the two laws in principle. A single observed string need not identify the archive.

- **L** wants an identification proof for any mixture on these four bags.
- **R** asks whether the proposed activation swap could ever be adequate.

</details>

<details><summary>B2L · The probabilist</summary>

Which probabilities, including the trivial constant, would let you recover all four bag weights in the noiseless case? Explain uniqueness without appealing to the performance of a fitted model. What fails if the middle two bags actually have the same red probability? Would the proof put a lower bound of three on the dimension of every neural encoding of this particular pair of archives?

</details>

<details><summary>B2R · The systems scientist</summary>

Suppose your intervention edits one layer’s boundary state after the prefix keys and values at other positions are already cached. Provide one model with a genuine predictive state outside the edit, and one that answers by a table without explicitly representing the four bag weights. Choose one new comparison that would discriminate the two particular models. Give a same-archive sham.

</details>

<details><summary>B3 · A third token and two interventions</summary>

The engineer now discloses probabilities **after** the same forced RR. Each row describes a different recipient. Values below are exact. “All prefix memory” takes the entire pre-RR cache, including all positions, from the opposite archive of the same length and recomputes the continuation. This is a pipeline control.

| Recipient | Unedited | Two-coordinate swap | Full prefix swap |
|---|---:|---:|---:|
| Ash | 203/300 | 1012/1500 | 197/300 |
| Beech | 197/300 | 988/1500 | 203/300 |

Is this consistent with the bag process? Score the forecast. A reviewer proposes discarding this direction and searching the whole network until a donor transfers 99% of the gap. Offer a more informative next study. Distinguish the two **decoded numbers** from the original **activation coordinates**.

</details>

<details><summary>BK · Worked reply and a stronger experiment</summary>

**Forecast B fails.** The gap between unedited probabilities is 6/300 = .02. In Ash the signed transfer is (1012 − 1015)/(985 − 1015) = .10 after putting all three probabilities over a common denominator of 1,500. In Beech it is (988 − 985)/(1015 − 985) = .10. Their mean is **.10**. The all-memory comparison transfers the full gap by replaying the donor. That comparison verifies a boundary in the pipeline. It localizes little.

**Derive the counterexample.** Write wᵢ for the bag probabilities and mⱼ = Σᵢ wᵢ θᵢʲ. The probability of a particular ordered string is Σᵢ wᵢ θᵢᵃ(1 − θᵢ)ᵇ. There is no combinatorial coefficient until the event combines different orders.

| Quantity | Ash | Beech |
|---|---:|---:|
| m₀, m₁, m₂ | 1, .50, .30 | 1, .50, .30 |
| RR, RB, BR, BB | .30, .20, .20, .30 | .30, .20, .20, .30 |
| m₃ = P(RRR) | .203 | .197 |
| P(R next given RR) = m₃/m₂ | 203/300 | 197/300 |

For Ash the third moment is (3×.008 + 7×.064 + .216 + 5×.512)/16. Every string of length two or less has probability determined by the first three moments including m₀. Length **three** first separates these laws. Observing two reds multiplies each bag weight by θ² before renormalization. The hidden disagreement in the tails now affects a single next token.

**L.** The four linear equations for moments 0 through 3 identify the four weights on a **known distinct** support. For each bag i, form the cubic polynomial ∏ over j ≠ i of (x − θⱼ)/(θᵢ − θⱼ). Its value is one on i and zero on every other support point. Taking its expectation recovers wᵢ using just those moments. Coincident bags leave only their total weight identifiable. Nearby support points can amplify measurement errors. With only two archives a single bit can index either full distribution. The proof does not set a minimum number of neurons. It shows a defect in the proposed summary.

**R.** One model keeps posterior weights in several prefix value vectors. A second stores an archive ID and retrieves a cached response for each tested continuation. Both can match this table. Announce new mixtures through a familiar numerical grammar and vary the length and order of evidence. A literal finite lookup with a fixed default fails off its list. An accurate updater predicts each prespecified continuation. A more sophisticated shortcut can survive. Re-encode the same mixture under another alias for a sham. Include a no-change replay and branch from the same unedited prefix cache for each suffix.

**What to retract.** Even an error-free readout of the decoded pair is insufficient for the generator’s future law. The hidden coordinates could carry extra information that the decoder ignores. The measured patch also leaves other memory routes live. Its poor transfer weakens the claim that this boundary provides sufficient control in the actual cached computation. A causal conclusion about a full internal state needs a defined boundary that cuts the competing paths. Even a perfect large edit could move the answer by copying the archive identity.

**Take home.** Hand over a four-row table for the next new mixture including a predicted third-token probability and an alias control. Score exact conditional distributions on a disjoint mixture set, then compare the claimed summary with an archive-ID baseline. Read [the abstraction exercise](../Reading/Walkthroughs/07-Abstraction.md) before calling a subspace a state.

</details>

<a id="repair"></a>

## C · Does the model have insurance?

**The abstract.** “Later computation opposes the deletion of this head on every example. It protects the prediction.” Four independent fictional sentence endings ask for a singular or plural verb. Use gold logit minus alternative logit as the margin. A positive margin wins. The clean margin is .75 in each case.

Remove a head output and freeze all later residual writes and final normalization statistics at clean values. Call this margin F. Let Y be the fully recomputed margin after the same head removal. Define direct displacement d = F − .75 and response r = Y − F. The reviewer has already checked that d × r is negative on all four endings.

**Forecast C.** Will the fully recomputed margins have **lower mean squared displacement from clean** than the frozen margins? Say whether your answer would be forced by an increase in accuracy.

<details><summary>C1 · The owner of the release supplies a score</summary>

| Ending | F | Y |
|---|---:|---:|
| arch | −.25 | .25 |
| beam | 1.75 | 1.25 |
| crane | −.25 | 2.75 |
| drum | 1.75 | −1.25 |

We can afford one response to the release owner. Choose your role, compute the requested number and explain what the other role might object to.

- **L** advises the product team on whether the head can be removed.
- **R** advises a mechanism paper on whether to call the downstream response self-repair.

</details>

<details><summary>C2L · The product team</summary>

Relative to F, report how many endings Y rescues, breaks and leaves unchanged **in correctness**. If a new error on “drum” costs three times an ordinary error, can you still defend the change? Which row belongs in the comparison if the actual release decision is to remove this head?

</details>

<details><summary>C2R · The mechanism paper</summary>

Define κ = 1 − Σ(d+r)²/Σd². Express it using the cross-product and response energy. Under r = −g d with constant g, which g values count as protection? Can a pure relay and a response opposing every displacement have the same κ? Give numbers.

</details>

<details><summary>C3 · An engineer unfreezes one operation at a time</summary>

The final readout here divides a linear margin by a positive scale. There is no additive bias. All rows use the same head removal. A live scale is recomputed from **that row’s current residual stream**. A frozen scale is the clean one. N changes the scale only. B changes downstream writes only.

| Ending | F · frozen | N · scale | B · writes | Y · both |
|---|---:|---:|---:|---:|
| arch | −.25 | −.125 | .50 | .25 |
| beam | 1.75 | .875 | 2.50 | 1.25 |
| crane | −.25 | −.125 | 5.50 | 2.75 |
| drum | 1.75 | .875 | −2.50 | −1.25 |

For either branch use κ = 1 − Σ(Z − .75)²/Σd² to score column Z. How much does activating the normalization response help κ if it is switched on first? What if it is switched on last? Does a sign flip require an additional path under this readout? State what would break the argument in a real language model.

</details>

<details><summary>CK · Worked reply and a stronger experiment</summary>

**Forecast C fails.** The direct displacements are (−1, 1, −1, 1). The responses are (.5, −.5, 3, −3). The total displacements are (−.5, .5, 2, −2). Opposition holds in all four cases. Mean squared displacement rises from **1 to 2.125**. The squared metric punishes even a correct answer driven much farther than before.

**L.** Arch and crane become correct. Drum becomes wrong. Beam stays correct. Accuracy rises from 2/4 for F to 3/4 for Y. Under the proposed loss, F costs two and Y costs three. The actual choice to delete the head compares Y against the intact system, which got 4/4. The frozen run is a diagnostic counterfactual. This tiny set gives no reliable target-frequency estimate.

**R.** Expand the square. κ = −(2Σdr + Σr²)/Σd² = −(2×(−7) + 18.5)/4 = **−1.125**. For r = −g d, κ = 2g − g², positive precisely when 0 < g < 2. A relay r = d gives κ = −3, as does r = −3d. Report the cross-product and energy alongside the ratio. When Σd² is zero, κ is undefined. Removing low-effect rows after seeing the response changes the target.

**One cancellation, two allocations.** The following values use the same clean reference and the same denominator of four. For each column Z, evaluate 1 − Σ(Z − .75)²/4.

| Z | F | N | B | Y |
|---|---:|---:|---:|---:|
| Score | 0 | .609375 | −8.0625 | −1.125 |
| Correct | 2 | 2 | 3 | 3 |

Changing scale first gives **+.609375**. Changing scale last gives **+6.9375**. Neither is the unique contribution of normalization. In this example the live scale halves the respective margin, preserving every sign at fixed writes. The categorical changes require the writes. A nonzero difference in output biases can break sign preservation. An internal normalization can change later writes. Check the actual computation graph before generalizing the argument.

**The next experiment.** Distinguish an ordinary downstream relay from learned compensation. Train paired toy models on the same sequences with, and without, occasional missing head outputs. Include matched perturbations to an unrelated write. Hold ablation site selection fixed across branches by a rule defined before training. On untouched sentence families report the direct displacement distribution, the response split, gold margin and answer changes. If training changes only the direct displacement scale, an improved ratio could reflect a changed denominator. A training effect on the response at matched perturbation sizes is more diagnostic. It still need not reveal an explicit error detector.

**Take home.** Hand over a four-pass diagram plus a clean reference and one signed transition table. Explain in 30 seconds why the product team could rationally reject a mechanism that reduces mean squared displacement.

</details>

<a id="edit"></a>

## D · The two museum corrections

**The abstract.** “Every single edit passes. Repeating the edits until both pass will preserve nearby facts.” The city museum has two fictional map drawers A and B. One should indicate east with score at least +.75. The other should indicate west with score at most −.75. The score for a nearby instruction P must stay within two units of its initial value, zero.

A linear memory maps a fixed key k to w · k. Start at w = (0,0). A single correction changes w by the shortest Euclidean step that hits **+1 for A or −1 for B**. Each key passes immediately after its own correction. Start by correcting A. One cycle means correcting B, then restoring A. The score constraints apply at evaluation time.

**Forecast D.** After five cycles, will the protected instruction have moved **more than two units**? State whether the abstract could be false even if every line of the editing code were correct.

<details><summary>D1 · The storage keys</summary>

The engineer discloses a = (1,0), b = (1,1/4) and p = (0,1). These are constant across all edits and paraphrases in the toy memory. Use the update Δw = (target − w · k) k / (k · k). Derive it by splitting a candidate update into a part along k and a part perpendicular to k.

- **L** wants to know whether changing order fixes the headline failure.
- **R** wants to know the best possible joint specification under the protected limit.

</details>

<details><summary>D2L · The engineer</summary>

Starting from zero in both experiments, compute the result of A then B, and B then A. Show which earlier success disappears. Now start from the corrected A and write a recurrence for the second coordinate after a B–A cycle. What are its limit and rate of convergence?

</details>

<details><summary>D2R · The curator</summary>

Forget the training procedure. Among all vectors with |w₂| ≤ 2, maximize min(w · a, −w · b). Prove an upper bound and construct a vector attaining it. How far would P have to move to allow both .75 thresholds? What if we insist on both exact targets?

</details>

<details><summary>D3 · A late change to the headline</summary>

The new slide shows both A and B passing after 35 complete cycles. It omits P. A colleague proposes running 100 more. Find the first completed cycle at which P fails and the first at which A and B both pass. Defend or reject the request. Another proposes an extra coordinate with value zero on A and P, one on B. Show what this would buy in the toy map. Explain what you would need to verify before offering this solution for an actual memory in a language model.

</details>

<details><summary>DK · Worked reply and a stronger experiment</summary>

**Forecast D occurs.** After five cycles P has moved to approximately **−2.092**. It violates its bound well before the first full cycle meeting both signed target margins. I would reject further repetitions on the stated map.

**L.** Only the component parallel to k changes its score. Any perpendicular component increases squared step length without reducing the error. A alone gives (1,0). Correcting B then subtracts 2b/(17/16), yielding **(−15/17, −8/17)**. It loses A. Starting again, B alone gives (−16/17, −4/17). Correcting A then gives **(1, −4/17)**, with B score 16/17. It loses B. Each update passed its own one-step test.

After each completed cycle w = (1,z). The B residual is −2 − z/4. The change to z is (4/17)(−2 − z/4). Restoring A leaves z unchanged.

- Start with z₀ = 0. Then zₜ₊₁ = (16/17)zₜ − 8/17.
- The limit is −8. Subtract that fixed point to get zₜ = −8[1 − (16/17)ᵗ].
- At four cycles z ≈ −1.723. Cycle five breaches the bound. At cycle 34 the B score is −.7454. At 35 it is −.7604 and P is about −7.042. Further cycles converge toward the exact joint target and cause still larger damage.

**R.** The two signed margins sum to −w₂/4. Their minimum cannot exceed their average, which is at most 2/8 = **.25** under the protected limit. Taking w = (.25,−2) attains it. Requiring margins .75 forces w₂ ≤ −6. Equality works with w₁ = .75. Both exact targets require **(1,−8)**. This impossibility concerns the keys and readout even if optimization is flawless. One-step neighboring damage and joint feasibility are distinct tests.

**Change the model.** With the proposed new coordinate choose w = (1,0,−2). Now A, B and P have scores 1, −1 and 0. This construction presupposes a perfect indicator for B. A real feature might track a token unique to one paraphrase or be shared with a rare instruction. Re-extract the keys after each change and check untouched paraphrases and neighboring concepts. Compare the immediate linear output with the final answer. A successful edit does not by itself identify where the original fact was stored.

**Take home.** Hand over the two orderings, the three-line feasibility proof and a proposed audit separating implementation drift from representational conflict. Use a single-edit replay with the exact key definition, then compare sequential and joint solutions to the same objective. If the measured keys move between steps, the fixed-key certificate no longer describes the system.

</details>

<a id="commission"></a>

## The commission decision · final 15 minutes

Choose **one** study to continue. Give your reviewer a one-page research proposal. Make it possible to disagree with you.

1. **Three minutes.** Write a title that is still true if the strongest rival wins. Add a 40-word abstract separating a measured quantity from an open question.
2. **Four minutes.** Draw the comparison. Annotate one site, time boundary, unavailable quantity and falsifying observation. Include one calculation a reviewer can check without software.
3. **Four minutes.** Spend a fictional budget of six training branches or 2,000 forward passes on a model up to 160M parameters. Keep the hardware target at one 24 GB GPU. Count a forward pass as one sequence under one computation. State what is paired and what you cannot estimate. Save checkpoints and log actual peak memory before proposing a scale-up.
4. **Four minutes.** Give a 90-second defense. Answer “Which result would make you stop?” Then write a reply to the reviewer who wants the opposite decision. Include the strongest point in their favor.

<details><summary>One possible hand-in for B</summary>

**Title.** Where does the model keep information about the third token?

**Abstract.** Two archive prefixes agree on every two-token probability but differ on longer continuations. A boundary swap transfers one tenth of the observed prediction gap. We test whether another prefix position carries the missing evidence or simply supplies an archive name.

**Decision.** I would test the earlier prefix as a competing memory path before fitting another decoder. Compare the two-coordinate replacement with replacement of the earlier prefix state, both together, and the unmodified computation. For each, include a semantic donor, a same-mixture alias and an unrelated matched donor. To avoid a redundant baseline, run the three modified arms under each of three donors plus the intact arm. Draw 40 independent archive pairs from a fixed generator disjoint from discovery, use both directions and test suffixes RR and RB. That is 40 × 2 × 2 × (3×3 + 1) = **1,600** recipient forwards. Cache both donor directions from the corresponding untouched semantic runs. Reserve 40 × 2 × 2 = 160 fresh prefix runs for the alias and unrelated donors, reused for both continuations. Spend 160 on full-prefix replay for both suffixes. Total **1,920**, leaving 80 for parity checks. This assumes a cached donor prefix can be reused across suffixes and interventions. Count any extra partial forwards before starting.

**Failure condition.** Report signed probability changes in the generator-predicted direction by archive pair. Keep zero target gaps separate. Reject the proposed localization if same-mixture swaps move predictions as much as changed-mixture swaps within a predeclared practical tolerance. A pipeline mismatch between full-prefix replay and the matched untouched donor stops interpretation entirely. For this invented design, require the maximum replay error to stay below .0001 in probability after a precision check on disjoint development pairs. For practical selectivity, require the changed-mixture swap to beat its alias by at least .005 in mean signed probability, one quarter of the motivating gap. Report variation across archive pairs and treat an interval crossing that threshold as unresolved.

**Response to the skeptic.** A cache replacement can transport a surface ID. A successful result on these mixtures would justify a comparison on new archive encodings. It would leave the general claim of Bayesian computation open. A cheaper identity-only baseline is worth including if it fits the budget.

</details>

### Marks and return dates

Use an independent reviewer if possible. Each case earns one point for each item below. A point requires a demonstrated calculation or decision on the page. These are informal coaching marks. Strong criticism with correct evidence earns the point even if your recommendation differs from the worked answer.

| Case | Early commitment | First calculation | Branch defense | Revision | Practical hand-in |
|---|---|---|---|---|---|
| A | Distinguish delay from impossibility | Reconcile pooled and regional rates | L conditional overlap or R feasible matching | Exact paired probability plus stopping-rule caveat | Selective rescue and its rival |
| B | Separate current accuracy from state | Derive the first differing moment | L uniqueness or R bypass comparison | Signed transfer in both directions | An unseen mixture with an alias |
| C | Separate decision from displacement | Compute both frozen and live outcomes | L weighted transitions or R gain range | Two different scale allocations | A training comparison with a denominator check |
| D | Name the protected quantity | Verify the shortest-step identity | L recurrence or R attainable bound | Identify the first breach and the first joint pass | A falsifiable test of the added coordinate |

The commission adds four points, one each for a bounded claim, an identifying comparison, a resource count that includes controls and a reply that concedes a real weakness. Total **24**. At 4/5 or better per case and 3/4 on the commission, try an unfamiliar paper with a human reviewer. Otherwise repeat the failed branch after two days, cross to the other reviewer after two weeks and defend the new design at seven weeks. If you saw the answer early, label the attempt a rehearsal.

For calibration, use the mean squared probability error on the four forecasts only. A 70% forecast that fails costs .49. A blanket 50% costs .25 per case. Four authored events offer very little information about your long-run forecasting ability. Keep the reasons for your misses.

### After the defense · where to challenge the literature

The references motivate the questions. They do not report the invented results above. Page numbers refer to the indicated PDF versions. For each pair, cover the interpretation paragraph and write the strongest statement supported by the relevant figure alone.

- **A.** [Yin and Steinhardt, v1](https://arxiv.org/abs/2502.14010v1), p. 2 Table 1 and p. 8 discussion. Compare the checked findings about relative ablation effects and head histories with the conjecture about induction as a developmental step. [Dutta, Rohweder and Gurevych, v3](https://arxiv.org/abs/2603.06592v3), p. 12 Figure 1 and Appendix Figures 3–4. In their toy training runs the authors contrast hierarchical generators with flat and matched-mutual-information controls. Shared data structure could encourage multiple mechanisms. Ask what intervention would isolate a prerequisite.
- **B.** [Shai et al., v3](https://arxiv.org/abs/2405.15943v3), pp. 4–6 Figures 3–6. Follow the hidden-state distributions, the linear fit and the shuffled control. [Levinson, v1](https://arxiv.org/abs/2604.02685v1), pp. 6–7 Tables 2–3. Compare predictive and steering measures. Some null clusters receive scores overlapping those of the selected real clusters. Specify the new prediction that a proposed geometry must make on its own.
- **C.** [McGrath et al., v1](https://arxiv.org/abs/2307.15771v1), pp. 5–6 Figures 2–3, compare direct readout and ablation. [Rushing and Nanda, v2](https://arxiv.org/abs/2402.15390v2), §§ 3.1–3.2, isolate the contribution of final normalization. [Bal, v1](https://arxiv.org/abs/2612.25014v1), pp. 5–6 Definition 1, Proposition 1 and §3.4, gives the squared-displacement identity used here. The extra live-writes, frozen-scale column in this exam tests allocation order.
- **D.** [Meng et al., v5](https://arxiv.org/abs/2202.05262v5), p. 5 §3.1, motivate a linear associative memory. [Hase et al., v2](https://arxiv.org/abs/2301.04213v2), p. 6 Table 1, separate layer and tracing evidence. [Gupta, Baskaran and Anumanchipalli, v3](https://arxiv.org/abs/2403.07175v3), pp. 3–4 Figures 2–4, examine an implementation discrepancy in key construction. [Wang et al., v1](https://arxiv.org/abs/2605.26670v1), p. 4 §3.2 and p. 6 Figure 2, compare sequential and one-time editing. Agreement between optimizers alone does not establish feasibility under a separate protected constraint.

[Run the arithmetic check](defense.py) with `python defense.py --check`. For a live project, transfer the design to [the study protocol](Protocol.md) and [the six-week sprint](Residency.md).
