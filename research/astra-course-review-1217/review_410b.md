# 7.6 Automated Interpretability Agents — 7/10

**Verdict: focused rework before merge.** A substantial improvement over the previous 5/10. The central experiment is now genuinely educational. Two correctness problems affect the held-out evaluation and quiz, and several interpretations outrun the evidence.

References below use `M` for `master_7_6.py`, `P` for the generated page `.md`, and `N` for the executed solutions notebook.

## Signature figure — genuine WOAH

Yes. `signature_calls.png` makes the failure immediately visible. Qwen's blue turning orange beside the controller's sustained dark blue, with the paired performance comparison alongside, is memorable and interpretable. Keep it. `M:1659–1755`

**`fingerprints.png` is arguably even better.** The transition from apparently similar top excerpts to radically different activation geometries is the lesson's strongest mechanistic insight. I inspected all eight PNGs.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Weak figure | **Fixed** | `M:1671–1731`. Learner-computed disagreement, repeats, rejections and paired scores. |
| Unmatched evidence and missing feedback control | **Partly fixed** | `M:1372–1419,1635–1644,1861–1896`. Shared start, reader and attempt budget, plus wrong-latent feedback. Successful evidence counts still differ. |
| Bad random and confirming baselines | **Partly fixed** | `M:593–618`. Genuine random probes over 200 orders. Confirming baseline remains misleading, below. |
| Prediction spoilers | **Fixed** | `M:38–63,2037–2152`. New quiz variants, no earlier aggregate answer exposed. |
| Broken play cell | **Fixed** | `M:2404–2441`. Eight calls and both explanations appear in saved output. |
| Low-value exercises | **Fixed** | `M:839–922,1302–1350,1568–1607,1812–1853`. Learners implement consequential decisions and feedback. |
| Incorrect informative-call count | **Fixed** | `M:1050–1075`. CPU replay of the example gives 9→6→3→1 survivors across informative calls. |
| Substring acceptance | **Fixed** | `utils.py:124–127`. |
| Declined versus indistinguishable | **Fixed** | `M:489–493`. |
| Array-valued JSON crash | **Fixed** | `M:801–812`. |
| Activation overflow and zero scale | **Fixed** | `utils.py:136–149`. |

## Must fix before merge

**1. Held-out sentences overlap actual probes.** `utils.py:199–233`, `M:1402–1406,1914–1915`.

My CPU reconstruction found **36 of 3,445 test cells overlapping probe sentences across 27/59 latents**, despite excluding cell zero. The top-excerpt baseline saw a scored sentence on latent 12069, and seeded random edits did likewise on 4969, both within the shortened explanation evaluation. Remove exact token-sequence intersections for every policy. Encouragingly, removing overlaps changed controller MSE from .1467 to .1469 and passive MSE from .2576 to .2593. The headline survives.

**2. Correct implementations can fail the quiz.** `M:405–422,2285–2298`.

CPU-tested equivalent weighted-variance implementations pass the exercise tests yet change Q1 from one experiment to two and Q2 from two identified units to three. Floating-point noise breaks mathematical ties. Enforce deterministic tolerance-aware ties throughout, then regenerate affected figures and keys.

**3. The confirming baseline accidentally scans in list order.** `M:597–600,648–649,708`.

CPU replay produced exactly the first-unseen sequence for every unit. Its favourite hypothesis predicted firing on only **16/75 calls**. Averaging predicted activation over surviving hypotheses instead identifies 5/9 by call four versus 0/9 shipped. Moreover, confirming reaches 90% in ten calls versus random's twenty, contradicting “slowest”.

**4. Correct the empirical interpretations.** `M:1126,1161–1162,1216–1226,1456–1457,2466`.

Deduplicated words invalidate the diagonal claim. CPU reconstruction found 189/413 excerpt positions off-diagonal. Nine additional excerpts failed to fire. Excluded latent 3655 reached 9.02 elsewhere despite its anchor scoring zero. The reader also ignores how top excerpts were selected. Its deterioration is specific to this reader.

**5. Strengthen exercise tests.** These wrong mutations passed on CPU despite all 47 repository oracle tests passing.

- Frozen controller selection weights exhausted a budget where adaptation identified the target. `tests.py:45–68`
- Dropping tool metadata silently converted successful grid calls into rejections. `tests.py:111–138`, `M:1643`
- Prior-only disagreement awarded .25 to a redundant probe worth approximately zero. `tests.py:200–206`
- Hardcoding `sigma=.1` passed the evidence-curve test. `tests.py:173–183`

Add corresponding counterexamples to the existing mutation suite at `test_lesson_7_6_agents_oracles.py:263–299`.

## The three judgment calls

**(a) Ship the fuller measurement**, provided it meets the 30-minute cap. Report both runs as sensitivity analyses. The supplied +.058 [+.006,+.112] and shipped +.041 [−.027,+.108] suggest a modest possible advantage whose statistical resolution depends on evaluation sampling. Neither establishes equivalence. The corpus sample size affects the other metric. Importantly, these intervals compare disagreement against **random**, whereas the prediction asks about top excerpts. Replace “Neither score noticed” with comparison-specific uncertainty. `M:1871,1910–1935,1977–1991`

**(b)** Fair for comparing deployed systems under six attempts. Insufficient for isolating experimental judgment. Qwen receives free-form generation, rounded feedback and unhelpful rejection messages. The controller receives structured choices and optimizes the figure's disagreement measure directly. Add a constrained-valid-choice Qwen condition or narrow the conclusion. `utils.py:249–275`, `M:1742–1755`

**(c)** It genuinely teaches agent construction and evaluation, although the scientific investigation centres on one probe design. **Optional high-value improvement:** promote the Bonus's agent-repair experiment into core work. Have learners prevent repeats, improve error feedback and measure whether the saved calls improve held-out performance. `M:2450–2456`

## Quiz and verification

Saved outputs match **b, a, d, c, e** — 1, 2/9, .186, 60%, 69%. Exact-only scoring passes R7. Constant **c or e earns 3/11 = 27.3%**. Simply changing Q1 to c would breach R7 at 36.4%. `N:3066–3071`, `M:2191–2195`

Q3's diff omits initialization of `responses`. Q5 changes budget, cohort and starting evidence alongside menu removal, so its causal interpretation needs qualification. `M:2092–2096,2136–2146,2261–2265`

**Ran:** CPU reconstruction, mutations, planted policies, 47 focused tests, 42 quiz checks and preservation audit (500 files, zero blockers). **Read:** saved GPU outputs, generated materials and full-run result supplied in the question. No GPU run, fresh-kernel execution or file changes.