# 7.6 Interpretability Agents — 8/10

**Verdict: focused rework before merge.** The rebuild substantially improves the lesson. The experiment is memorable, learners now repair an actual agent, and the evaluation teaches a genuinely important lesson about test distributions. Two evaluation problems remain, one of which reverses the headline comparison in a CPU counterexperiment.

`M` = master, `P` = generated page, `N` = executed solutions notebook, `T` = repository oracle tests. **V** = CPU verified, **R** = read or visually inspected.

## 1. Signature figure — genuine WOAH

**Yes.** `one_edit.png` is the strongest version yet. The almost uniformly blue left panel collapsing into two largely white panels makes the 98% → 28% / 12% result immediately intelligible. Then `fingerprints.png` explains what the aggregate conceals. Excellent sequencing. `M:298–420`

`agent_repair.png` supplies a second memorable surprise. The agent collects more evidence while continuing to investigate almost exclusively one context. I inspected all eleven PNGs. **R**

## 2. Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Weak signature | **Fixed** | `M:298–365` |
| Unmatched evidence and feedback controls | **Partly fixed** | `M:1473–1478,1783–1793,1868–1880`. Equal-reply comparison added. Shuffling replays predetermined calls. |
| Random and confirming baselines | **Fixed** | `M:812–851`. Weighted expected activation and 200 random orders. **V** |
| Prediction spoilers and missing predictions | **Fixed** | `P:248,670,1060,1251,1455` |
| Broken play cell | **Fixed** | `M:2094–2122`. Saved output contains all five contestants. |
| Low-value exercises and no agent improvement | **Fixed** | `M:1132–1178,1399–1451,1588–1681` |
| Informative-call count | **Fixed** | `M:762–797`. New trace gives 9→5→3→1. **V** |
| Substring acceptance, JSON arrays, activation overflow, zero scale | **Fixed** | `utils.py:124–149`, `M:1048–1072`, `T:512–590` |
| Declined versus indistinguishable | **Fixed** | `M:701–705` |
| Probe/test overlap | **Partly fixed** | `utils.py:190–195`. All 36 former overlaps removed. New explainer overlap below. **V** |
| Floating-point quiz ties | **Fixed** | `M:630–634,2411`, `T:474–503`. Five equivalent implementations pass. **V** |
| Diagonal, excluded latents and empirical interpretations | **Partly fixed** | `M:215–233,270–271,351–361`. Remaining overclaims below. |
| Test-composition and threshold sensitivity | **Fixed** | `M:1743–1758,1881–1910`. Excellent addition. |
| All-zero wrong answers | **Fixed** | `utils.py:254–257`. Controller’s shuffled probes average 180.35 hits versus 184 genuine hits. **V** |
| Underpowered explanation results and unexplained 7.2 comparison | **Partly fixed** | `M:1987–2067`. Full evaluation and direct comparator added. |
| Exercise-test weaknesses | **Partly fixed** | `T:404–451`. Earlier targeted mutations rejected. New survivors below. |
| Missing expected outputs, Q3 diff, Q5 confounds | **Fixed** | `P:705,1119,1609,1769`; `M:1736–1740,2219–2223,2381–2383` |

## 3. Must fix before merge

**1. The reader receives privileged test information. V — `M:906–910,1732–1758`, `utils.py:233–238`.**

`grid_table(grid.test)` tells the reader which words and contexts came from the latent’s *held-out activating excerpts*. That information requires knowing something about the answers.

I rebuilt the grids and froze the nine rules’ excerpt membership to the **probe** words and contexts instead, matching exact token sequences.

| Reader error | Shipped | Probe-defined membership |
|---|---:|---:|
| One excerpt | .188 | .312 |
| More excerpts | .259 | .246 |
| Controller | .143 | .318 |

**The ordering reverses.** Teach both evaluations. Explicitly identify the shipped score as conditional on knowing test-example provenance.

**2. The 7.2 explainer sees scored material. V — `M:2020–2021,2047–2054`, `utils.py:233–238`, `part2_feature_verbalizers/solutions.py:287–306`.**

It reads excerpts 1–10. Testing uses excerpts 8–13. I found 177/3,409 scored cells matching the context-plus-target sequences from excerpts 8–10. The reported +.069 edit-score advantage `[+.001,+.140]` needs a clean rerun. Use `k=7` or move the test grid.

**3. Correct three unsupported interpretations.**

- **V** `M:355–361`. Only 26/37 “needs both” latents are silent under both interventions. Latent 12862 fires on 6/7 contexts with `" table"` and 0/7 with `" quickly"`. “Don't care which word follows” is false.
- **V** `M:2348–2352,2502`. Four fixed probes identify **9/9** without updating — red octagon, red square, orange circle, green circle. Q2 demonstrates redundant batch selection.
- **R** `M:1903–1906,2132`, `N:2344–2348`. The repair difference is −.001 [−.012,+.008]. Random-last-row performance suggests a bottleneck without establishing its cause or an optimal budget.

**4. Add mutation tests. V**

- `tests.py:192–210` accepts assuming exactly one unrelated word. This changes Q3 from **.187 to .258**, crashing the key check.
- `tests.py:12–20` accepts diagonal extraction of original excerpts, returning three values instead of seven on a narrow grid.
- `tests.py:98–121,181–188` accepts text-only parsing and deduplication that invalidate grid experiments.

## 4. Quiz

**c, a, c, d, e** match executed outputs **2, 2/9, .187, 55%, 71%**. Exact-only scoring passes R7. Constant c, d or e earns **3/11 = 27.3%**. No earlier answer giveaway found. `N:3137–3142`, `P:1934–1969`

## 5. Recommendation

**Rework the evaluation, retain the lesson structure.** Optional improvements include showing the equal-six-reply repair result directly (184→253 new observations, CPU-counted from the PNG) and making the successful nonadaptive batch a learner challenge.

**Verification:** CPU reconstruction, mutations, planted policies, 118 focused checks with read-only import/fixture accommodations, preservation audit (500 files, zero blockers). Saved Qwen results inspected. No GPU run, fresh-kernel execution or file edits.