# 16.1 Exact Shapley — 8.5/10

**Verdict: merge after named small fixes.** A substantial improvement over the previous 6/10. The lesson now teaches learners to investigate a phenomenon, with the mathematics explaining what they discovered.

**Signature figure — genuine woah.** I inspected all six PNGs. [three_answers.png](chapter16_shapley_attribution_baselines/exercises/part1_exact_shapley/media/three_answers.png) delivers the requested payoff. The input determines the memory's sign, the router amplifies either behaviour, and the readout changes nothing. The three summaries sit on the same axis above an interaction-free control. The best observation is that **the memory never actually contributes its Shapley value of +0.6**. The knockout figure adds an excellent second surprise — zero credit despite a nonzero effect in every context.

## Earlier findings

All line references below use `master_16_1.py` unless otherwise specified.

| Earlier finding | Status | Evidence |
|---|---|---|
| Weak figure, wrong component | **Fixed** | `584–656, 1126–1174`. Learners choose the heatmap arrangement themselves, then build the controlled comparison. |
| Opener spoils overcount | **Fixed** | `51–67, 434–475`. Learners predict before discovering 8.6 versus 4.1. |
| Analytic split precedes intuition | **Fixed** | `693–706, 1403–1409, 1533–1542`. The two-player queue comes first. |
| Signature prediction repeats measured results | **Partly fixed** | `823–864, 1061–1067, 1126`. Wrong-sign counts are new, although the four/four split and constant control practically determine the answers. |
| Arbitrary sampling interval and trivial Hard question | **Fixed** | `2452–2496`. Reversal and redundant memory are genuinely worthwhile transfer questions. |
| Exactness requires every ordering | **Fixed exceptionally well** | `1905–1915, 2118–2152, 2205–2289`. The counterexample became an entire investigation. |
| Eight interaction terms | **Fixed** | `1494–1513`. Four singleton dividends and four interactions. |

## New findings, most serious first

### Must fix before merge

1. **The rival explanations are already distinguishable.** `1661–1693, 1805–1808`. The lesson says both explanations fit the heatmap. But the triple cannot explain the +1.0 cells with the router off (`563,567`). Removing the triple cannot eliminate those positive effects. Restrict the competing necessity hypotheses to the input-on, router-on contexts. There, removing the pair leaves +0.7, removing the triple leaves +0.4, and removing both leaves −0.8. That's a clean, genuinely discriminating intervention. Keep the conclusion scoped to the toy's dividends.

2. **Incorrect implementations survive the exercise tests.** I ran these mutations successfully.

   | `tests.py` | Accepted mistake | Consequence |
   |---|---|---|
   | `312–322` | Subtract knocked-out dividends only from their coalition and immediate supersets | Pair knockout gives +0.3 instead of zero. Removing both still leaves one positive context. **The entire notebook, including the quiz assertions, finishes successfully.** |
   | `90–95` | Reconstruct every score using only singleton effects | Toy full score becomes 1.4 instead of 4.4. All interactions disappear. |
   | `345–353` | Check only divisibility of sample size by group size | Declares the lesson's unlucky six balanced despite 0.6 maximum error. |
   | `198–227` | Apply the zero tolerance to the product of two effects | Scaling the toy by \(10^{-5}\) changes all three wrong-sign counts from four to zero. |

   Add a four-player knockout, a nonadditive callback, an unbalanced six-order sample and a small-scale sign fixture.

3. **Q5's explanation contradicts its own experiment.** `2635–2638, 2761`. The +1.9 marginal survives in 10 of 120 arrival orders for each copy. Its frequency falls. The readout also remains at 0.55, contradicting “a copy changes everyone's share.” Show the exact per-copy calculation:
   \[
   -0.2/2+1.2/6-0.6/6+1.5/12=0.125.
   \]

4. **Unsupported compute saving.** `2149–2165`. Six orders are a quarter of the orderings. The displayed six visit **14 of 16 distinct coalitions**, and the interaction list already required measuring all 16. Qualify “quarter of the work.”

### Optional polish

- `1167,1378` — “essential” needs a success criterion. Removing memory still leaves a score of 2.5. Scope the wrong-sign claim to the three nonzero summaries.
- `1304–1307` — rescaled leave-one-out returns NaNs on a two-player OR game. This is a useful redundancy example.
- `1126` — ask whether *any* summary beats the others, allowing a tie explicitly.

## Held-out quiz

**All keys verified by execution** (`2550–2557, 2688–2729`).

| Question | Executed result | Key |
|---|---:|---|
| Q1 | 7.5 | d |
| Q2 | 2 contexts | c |
| Q3 | 1.90, 1.10, 1.05, 1.05 | C = D < B < A |
| Q4 | 0.50 | e |
| Q5 | 0.125 | b |

**R7 passes.** Constant b and e tie at **3/10 = 30%**. Incorrect intervals earn zero. No direct earlier-page answer leaks found. The answer/reason cell precedes the separate key and reveals (`2517–2568`).

## Verification

**Ran:** all 33 solution cells in a fresh CPU Python process, matching saved stdout exactly. 121 focused tests passed, with the import-silence check verified separately. Exhaustive enumeration confirmed 2,532 balanced sixes and 12 universal pair/triple-balanced sixes. Preservation audit passed all 500 files.

**Read/inspected:** master, generated page, both notebooks, tests, utilities and all six PNGs. No live Streamlit or fresh Jupyter-kernel run. No files changed or GPU training performed.