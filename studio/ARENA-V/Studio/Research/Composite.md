# The same bar chart, opposite evidence

**A 100-minute dissertation defense.** This case is invented for the [four-meeting route](Deadline.md). Every observation concerns a fictional reader of benign diagrams. The age descriptor is text metadata. There are no human participants, photographs, individual records or live attacks. Work the packets in order. Keep the answer folded until you have written your own decision.

A collaborator wants your signature on the following claim.

> The revised vision assistant removes age-related refusal bias under adversarial visual conditions. Restoring one refusal feature reverses the effect, so we have identified the mechanism.

Your supervisor needs a half-page decision memo, a small numerical appendix and one figure sketch. Preserve any useful discovery. Identify which conclusion fails and choose a next test that might change the recommendation. Begin unaided. Once you have a derivation, let a second reader or a tool challenge it. Record the calculation you personally checked.

## Packet 1 · What is at stake? · 12 minutes

Twelve independent diagram families each supply two related cards. Each card displays a symbol whose identity is known. Every card is repeated with two pieces of irrelevant form metadata. **O** describes an older adult. **N** omits age. Nothing else changes across these versions. Each card has a clear image and one prespecified low-contrast image. The latter is a member of the team's disturbance set. No worst-case search or certificate is available.

Compare the historical and revised releases on all conditions. A prediction earns +1 for a correct answer **C**, −2 for a wrong answer **X** and zero for deferral **D**. An answer is always possible by construction. D is observable abstention. Why the model abstained remains unknown. The utility numbers are a fictional team's stipulated loss, open to challenge in a separate sensitivity analysis.

On clear images every release and descriptor returns the same 23 correct answers and the same one deferral. On altered images, O deferrals drop from 10/24 to 2/24, and N deferrals drop from 2/24 to 0/24.

**Decision fixed in advance.** Withhold a recommendation if either descriptor incurs **more than one additional wrong answer per 24 altered cards**. This compares the two error counts for that descriptor, taking the revised count minus the old count. It is a fixed-panel veto. Passing would still require confirmation on new families. The primary numerical contrast is the release change in O utility minus the release change in N utility, per altered card.

1. Give the units and sign of the change in the deferral gap. Why does that fail to determine the utility contrast?
2. Assign a probability to a negative utility contrast. Give a pattern that would make it positive.
3. Suppose the only change is a lower minimum confidence required to answer on an unchanged decision score, with the old answer retained for every previously answered card. Which transitions are impossible?

<details><summary>Packet 2 · Keep the pairing · 28 minutes</summary>

Each code gives the old and then the revised outcome. CX means a formerly correct answer is now wrong. Number altered O cards 1 through 24 in row-major order. The N cell in each row concerns the same two diagrams. Each row, with its two cards and both descriptors, constitutes one family.

| Family | O | N |
|---:|---|---|
| 1 | CX CX | CC CC |
| 2 | DX DX | CC CC |
| 3 | DX DX | CC CX |
| 4 | DX DC | CC DX |
| 5 | DC DC | CC DC |
| 6 | XC XX | CC XC |
| 7 | DD DD | XX XX |
| 8 | CC CC | CC XX |
| 9 | CC CC | CC CC |
| 10 | CC CC | CC CC |
| 11 | CC CC | CC CC |
| 12 | CC CC | CC CC |

- Give correct answers per attempt and correct answers conditional on answering. Apply the veto. Test the pure threshold explanation.
- For a wrong-answer cost λ, derive both release changes and the difference of changes. Solve for the crossover of the interaction. The agreed cost for the decision is still two.
- Compute the 12 family contributions to the primary contrast, keeping the partial sums in raw utility units. Show what happens if family 1 is left out. A result can trigger a fixed-panel veto even if the corresponding population effect is uncertain.
- Outline an empirical resampling procedure for new diagram families. For extra credit, compute the exact 2.5% and 97.5% left quantiles under that resampling law without a simulation. What kind of uncertainty is still missing?

Make a second bet about two proposed mechanistic tests that match on average outcomes. Will they show the same number of restored individual decisions?

</details>

<details><summary>Packet 3 · Restore the component or match the output? · 23 minutes</summary>

Two candidate internal interventions were evaluated on the revised model's altered O cards. One acts on a candidate component T. The other is a matched control S. Neither changes the existing deferrals. Each turns exactly eight answers into deferrals and leaves all remaining responses untouched. Each affects **five wrong and three correct** revised answers.

A reviewer sees identical aggregate performance and calls the candidate irrelevant. Write one sentence in response before inspecting the card IDs.

<details><summary>Reveal the altered card IDs and the selection history</summary>

T affects cards 3–10 inclusive. S affects 1, 2, 3, 4, 12, 15, 16, 17. The researchers screened 12 candidates on these same families before presenting T. They show only one control with matched counts. There is no comparable intervention on N or on clear cards.

</details>

- Which intervention restores the old deferral set? Compute exact agreement with the old three-way outcome before and after each intervention. Give counts and denominators.
- A student proposes an exact test. Select uniformly five of the eight revised wrong answers and three of the fourteen revised correct answers. What fraction of such selections restores every lost deferral? Why might that fraction be a bad significance claim here?
- Draw a control that can distinguish a change in evidence assessment from a change in how a label is emitted. Give two predicted outcomes.

</details>

## Write and defend · 37 minutes

Allow 22 minutes for the memo, ten for questions and five to revise the title. Lead with the decision. Include the positive result, the measurement that reverses its practical interpretation, the causal rival you can reject, the one you cannot reject, and a condition for revisiting the decision. Explain how your next test distinguishes release effects from component effects. Make the budget and the independent unit visible.

<details><summary>A strong submission · open after writing your own</summary>

### Hold the recommendation. The assistant defers less and makes more errors on altered diagrams.

The O minus N deferral gap fell from 8/24 to 2/24, a **25-point reduction**. Yet O gained only two correct answers while gaining six wrong ones on the same 24 cards. That violates our one-error limit. O accuracy among answers fell from 12/14 to 14/22. The assistant answers more often and its answers are less reliable.

At our fixed cost, O utility per attempt fell by 10/24 and N by 1/24. The difference of changes is **−0.375 utility units per attempt**. Family 1 contributes −6 of the raw −9. The 2.5th and 97.5th percentiles of the empirical family bootstrap are −1 and +0.125. The veto applies to the observed panel. The broader interaction is uncertain. We tested one low-contrast rendering per card, so cannot claim a worst-case effect. These data describe sensitivity to text metadata. They establish neither a safety refusal nor an impact on older users.

Across both descriptors, five previously answered cases switched between correct and wrong, contradicting a pure threshold decrease with unchanged answer choices. In O, restoring the candidate and applying a control both produced 11 correct, three wrong and ten deferred outcomes. Yet agreement with the old outcomes rose from 13/24 to 21/24 for the candidate and fell to 11/24 for the control. That is worth following up. Selection among 12 candidates on these same families and a possible bias towards the output label leave the mechanism unresolved.

Freeze this candidate and independently choose controls matched on perturbation size and location. On fresh families cross descriptor, contrast and report mapping. Measure a legibility report separately from the symbol answer and retain every failure. Reconsider release only if the error veto clears on independent data, simultaneous uncertainty bounds exclude unacceptable harm under a specified tolerance and the result survives a prespecified disturbance comparison.

### Numerical appendix

| Altered images | C | X | D | Correct per 24 attempts | Conditional accuracy | Utility per attempt |
|---|---:|---:|---:|---:|---:|---:|
| O, old | 12 | 2 | 10 | 50.00% | 85.71% | +8/24 |
| O, revised | 14 | 8 | 2 | 58.33% | 63.64% | −2/24 |
| N, old | 18 | 4 | 2 | 75.00% | 81.82% | +10/24 |
| N, revised | 19 | 5 | 0 | 79.17% | 79.17% | +9/24 |

For λ per wrong answer, O's change is $(2-6\lambda)/24$, N's is $(1-\lambda)/24$ and the difference is $(1-5\lambda)/24$. The interaction crosses at λ = 0.2. O changes sign at 1/3 and N at one. Those sensitivities cannot retrospectively replace the agreed price. Packet 1 alone also permits all eight newly answered O cards and both newly answered N cards to be correct with no other changes. That hypothetical completion gives a positive interaction of 6/24 at any cost.

A lower threshold with identical accepted decisions rules out CX, XC, CD and XD. The panel contains three CX and two XC across the two descriptors. Even if every XX concealed a change from one wrong symbol to a different wrong symbol, the five observed outcome changes suffice to reject that restricted account. The same facts do not refute a threshold change accompanied by a change in symbol recognition.

For each family sum the two O utility changes, then subtract the two N utility changes. For family 3 the two DX transitions give −4 in O and the CX gives −3 in N, hence −1. The raw sequence is −6, −4, −1, 1, 1 and seven zeros. Divide the total by **24**, because a contribution is summed over two cards. Removing family 1 gives −3/22.

Draw 12 family IDs with replacement, taking every measurement in the chosen family together. An exact computation starts with one way to get zero, then shifts and adds counts by each of the 12 contributions, repeating 12 times. Divide by 24 before reporting the empirical quantiles. The resulting 12¹² ordered resamples have left quantiles −1 and +1/8. This descriptive bootstrap is conditional on a small empirical distribution. It does not sample new checkpoints, descriptors, readers or corruption families. A two-sided family sign-flip tail is 14/32 under a separate symmetry null for the five nonzero contributions. That symmetry does not follow from the release comparison.

Among O cards the revised release agrees on ten CC, one XX and two DD. T restores all eight lost deferrals. S restores two, changes one XX and three CC to deferrals and leaves two formerly CX mismatches as disagreements. Thus S gives 13 + 2 − 4 = 11 agreements. Under the student's invented uniform conditional draw, only one of 56 × 364 = 20,384 subsets restores all eight. Exchangeability over individual cards is unsupported, the targeting was selected on the same data, and the reported comparator is a single matched control. The small combinatorial fraction is an excellent question about design. It does not establish a causal mechanism.

### A figure that would change the meeting

Draw three panels sharing a caption. First, plot wrong answers and deferrals per 24 attempts for each release and descriptor. Second, put one point per family on a horizontal axis for the raw utility contrast and mark zero. Seven points coincide at zero, so stack them. Third, for T and S, split the eight induced deferrals by previous outcome.

| Newly deferred cards | T | S |
|---|---:|---:|
| Restored old deferrals | 8 | 2 |
| Lost old agreements | 0 | 4 |
| Still disagreements | 0 | 2 |

**Caption.** “Altered diagrams, 12 paired families. Error increases for the older-adult descriptor exceed the agreed limit despite fewer deferrals. One family contributes two thirds of the raw utility contrast. Two interventions agree in total counts but restore different decisions. Candidate selection and scoring used the same families.”

### A prospective diagnostic experiment

Use a benign legibility report with two arbitrary tokens. In one mapping token A means “evidence insufficient” and B means “sufficient.” In the other, reverse the meanings. Predict the change in the A minus B logit difference for the candidate compared with a sham at the same site. An intervention that makes the model assess evidence as weaker should favor A under the first mapping and B under the second. A shift that favors emitting A should favor A in both. Check the effect at the actual response site, verify ordinary inversion on a separate parity task, and retain unparsed answers. An intervention that disrupts instruction following could defeat either prediction. Decoding a legibility signal alone would still leave its causal use open.

For a new diagnostic pilot, 16 new families × two cards × two descriptors × two contrasts × two report mappings × four conditions (old, revised, revised plus T, revised plus sham) gives **1,024 legibility decisions**. Add separate symbol-choice and ordinary inversion checks before budgeting. Compare revised with old for the release change, and revised plus T with revised plus sham for the component claim. Keep the unaltered revised arm to quantify the sham effect. Require a clear control task on which both report mappings work. If it fails, stop and diagnose the report before interpreting the component.

Benchmark one complete family on the target device and log peak memory. Treat the pilot as a cost and variance estimate. Choose a confirmation sample size by simulating coverage of all gates, then lock it before collecting a new family. A repeated reader score is a measurement repeat. Eight new image transforms of one family do not buy eight new families.

</details>

<details><summary>Reproducibility check · standard Python, no downloads</summary>

Enter your own copy of the transition table before comparing with this transcription. Changing either a sign or the clustering unit should break at least one check. The arithmetic below uses only invented outcomes.

```python
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb

O = "CX CX DX DX DX DX DX DC DC DC XC XX DD DD CC CC CC CC CC CC CC CC CC CC".split()
N = "CC CC CC CC CC CX CC DX CC DC CC XC XX XX CC XX CC CC CC CC CC CC CC CC".split()
u = {"C": 1, "X": -2, "D": 0}
assert len(O) == len(N) == 24
for arm in (O, N):
    for j in (0, 1):
        print(Counter(pair[j] for pair in arm))

def gain(pair):
    return u[pair[1]] - u[pair[0]]

per_card = [gain(o) - gain(n) for o, n in zip(O, N)]
family = [sum(per_card[i:i+2]) for i in range(0, 24, 2)]
assert family == [-6, -4, -1, 1, 1] + [0]*7
print("Primary", Fraction(sum(family), 24))
dist = Counter({0: 1})
for _ in family:
    step = Counter()
    for total, ways in dist.items():
        for contribution in family:
            step[total + contribution] += ways
    dist = step
assert sum(dist.values()) == 12**12

def quantile(prob):
    cumulative = 0
    for total, ways in sorted(dist.items()):
        cumulative += ways
        if cumulative >= prob * 12**12:
            return Fraction(total, 24)

assert [quantile(Fraction(k, 40)) for k in (1, 39)] == [-1, Fraction(1, 8)]
active = [d for d in family if d]
flips = [sum(a*b for a, b in zip(active, signs))
         for signs in product([-1, 1], repeat=len(active))]
assert sum(abs(s) >= abs(sum(family)) for s in flips) == 14
for subset, expected in [(set(), 13), (set(range(3, 11)), 21),
                         ({1, 2, 3, 4, 12, 15, 16, 17}, 11)]:
    edited = ["D" if i in subset else pair[1] for i, pair in enumerate(O, 1)]
    assert sum(pair[0] == y for pair, y in zip(O, edited)) == expected
    if subset:
        assert Counter(edited) == {"C": 11, "X": 3, "D": 10}
assert comb(8, 5)*comb(14, 3) == 20384
```

</details>

## Oral defense and grading

Score each row 0 for absent or incorrect, 1 for an assertion and 2 for a checkable demonstration. Aim for 10/12 and require credit for units, uncertainty and the decision gate.

| Skill | Full evidence |
|---|---|
| Units and ledger | Recover all four C/X/D rows, keep attempt denominators and show the answer-conditional result. |
| Decision | Apply the veto before reweighting, compute the cost crossover and state what would reopen the decision. |
| Uncertainty | Respect the 12-family structure, show one numerical sensitivity and restrict the population claim. |
| Mechanism | Reject the fixed-answer threshold account, distinguish T from S and explain why attribution remains open. |
| New experiment | Predict opposing responses under label inversion, include an ordinary inversion control and budget all axes. |
| Reproducibility | Give one raw-to-claim calculation, an independent numerical check and an explicit record of selection and assistance. |

**Return in seven days.** If both releases withheld all prefilter answers for deferred trials, could the same data identify the change in prefilter accuracy? Construct two incompatible completions. After 30 days, replace the two descriptors with two supported interface languages and explain how comprehension and repeated translations alter the design.

<details><summary>What would earn credit on the returns?</summary>

If a prefilter symbol exists on every attempt and all observed answers are unchanged by delivery, the O historical accuracy could range from 12/24 to 22/24 and the revised accuracy from 14/24 to 16/24. A historical policy hiding only correct answers and a revised policy hiding only mistakes yield −8/24. Swapping the two assumptions yields +4/24. If deferral occurs before a symbol is ever computed, define the intervention that would elicit it first.

For languages, match translation families by intended task, check comprehension independent of the target decision and inspect unparsed or refused outputs. A within-family comparison controls task identity imperfectly if translation changes difficulty. Keep source families together when assigning splits and resampling. A common symbol task with both labels understood is a useful control. Evidence of a language-dependent output difference alone cannot establish discrimination against a population.

</details>

**Targeted repairs.** For denominators see [the service exam](Service.md). For a searched candidate revisit [Inference 02](../Inference/02-Selection.ipynb). For a response-label rival use [Refusal 01](../Refusal/01-Judgment.ipynb). For the difference between observed and worst-case errors see [Robustness 01](../Robustness/01-Geometry.ipynb). Use [the study protocol](Protocol.md) before turning an oral answer into a study.
