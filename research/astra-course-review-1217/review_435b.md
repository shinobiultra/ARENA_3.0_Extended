# 16.2 — KernelSHAP and PartitionSHAP · 8/10

**Recommendation: merge after named fixes.** A substantial improvement over 6/10. The central teaching idea works now. The remaining problems are concentrated in experimental interpretation and exercise tests.

## 1. Signature figure — genuine woah

I inspected all ten PNGs. **`triple_and_pair.png` earns its place.** Following the black boundary as the bright half-credit jumps between interchangeable players, while the adjacent pair stays completely unchanged, makes the mechanism immediately intelligible. The formula implies this, but the picture makes you notice it. The editable four-way interaction is excellent.

`gpt2_controls.png` supplies the second surprise. Removing every pair leaves the heatmap unchanged. `two_endings.png` gives the practical payoff. One changed word dramatically reduces the effect.

One prompt suffices to demonstrate the phenomenon. The invariance is mathematical, and the magnitude and linguistic explanation are prompt-specific. Keep all three figures.

## 2. Earlier findings

All line references below are to `master_16_2.py` unless otherwise specified.

| Earlier finding | Status | Evidence |
|---|---|---|
| Weak figure and predetermined histogram | **Fixed** | 836–928, 1169–1216. Learner-controlled scan with pair control. |
| Budgeted estimator requires complete score table | **Partly fixed** | 366–379, 1589–1596, 1914–1934. Genuine callable and caching. Sampler still enumerates every possible mask at 1846. |
| Owen values treated as erroneous | **Fixed** | 394–410, 574–586. Different attribution targets explained immediately. |
| Sampling ingredients confounded | **Fixed** | 1968–1979, 2029–2054. Four correctly weighted combinations plus double-weighting control. |
| Introduction spoils predictions | **Fixed** | 51–70. Frames the competing explanations without supplying the numerical answers. |
| Q2 repeats previously printed results | **Fixed** | 2388–2404. New nine-word prompt. |
| Crossing any boundary moves credit | **Fixed** | 887–891, 946–960. Explicit pair invariance and uneven-cut rule. |

## 3. New problems — must fix

**1. The convergence story changes estimators halfway through.** 1852–1857, 2092, 2149–2150, 2214–2215.

The sampled fit retains random multiplicities even after every coalition has appeared. The plotted exact endpoint instead uses each coalition once with deterministic kernel weights.

I reran GPT-2 at full coverage, seed 0. Paired kernel sampling produced 2,296 rows, 254 distinct interior masks and **0.105 error**. Double weighting produced **0.792**. The corresponding exhaustive fits give zero and 0.630. Separate the exhaustive reference visually and explain convergence in terms of repeated draws.

**2. The explanation of *Statue* miscounts contexts.** 1255–1263, 1362, 2287, 2609.

At `Statue | of`, *Statue of* and *The Statue of* each occur in 25% of orders. The text assigns the latter 50%. Their measured marginal effects are −3.615 and −4.911. Reweighting these two contexts accounts for −1.592 of the −1.849 shift. Teach that calculation. Changing the ending changes all 256 scores and cannot isolate one causal state.

**3. The exercise tests accept consequential mistakes.** CPU mutations passed:

| Learner test | Accepted mistake |
|---|---|
| `tests.py:286–328` | Always pair draws, even when pairing is disabled. |
| `tests.py:341–371` | Substitute uniform-plus-partner for kernel-plus-partner, or ignore supplied seeds. |
| `tests.py:254–268` | Collapse all intermediate coalition sizes into one weight band. Eight-player error reaches 0.180 at exponent 1. |

Add an eight-player higher-order fixture, repeated nonconsecutive seeds and direct recipe checks. The root oracle also explicitly accepts factorial order enumeration despite the exercise forbidding it (`test_lesson_16_2_kernelshap_oracles.py:476–487,524–534`, master:461).

**4. Two mathematical overclaims.** At 2183 and 2304, paired exactness requires full constrained rank. Seed 685 gives **0.522 error** on the pair game with 32 distinct masks. At 2581 and 2756, the largest group alone cannot determine cost. I measured 60 calls for `[4,4]` and 256 for `[4,1,1,1,1]`.

**5. Clarify the implementation.** 53–62, 486–502, 2835–2845. The core implements flat Owen values. Hierarchical PartitionSHAP appears in the Bonus. Say this upfront.

### Is equal cost fair?

**Yes, for distinct score evaluations.** I measured 66 actual GPT-2 forwards for 64 interior masks plus both endpoints. The study replays cached scores, correctly disclosed at 2074. At budget 64, mean regression rows range from 72.9 to 102.7. Label the comparison as equal evaluation budget and distinguish it from equal runtime. Explain the exponential mask-list limitation.

## 4. Quiz

All keys matched both saved and rerun outputs (`16.2_…_solutions.ipynb:3021–3064`).

| Q | Result | Key |
|---|---|---|
| 1 | 1/9 | b |
| 2 | 2 negative rows | c |
| 3 | 80 < 132 < 256 | A < C < B |
| 4 | 14 coalitions | d |
| 5 | 0.886 versus 1.849 | smaller |

**R7 passes.** Exact-only scoring, best constant letter 3/9 = **33.3%**.

No earlier prose directly reveals these answers. However, the generated page exposes the key and result figure (`02_[16.2]_KernelSHAP_and_PartitionSHAP.md:1979–1994,2180`). Collapse them and adopt 16.1’s figure treatment (`master_16_1.py:2769–2774`).

## 5. Optional cuts

16.2 builds well on 16.1’s dividends and last-arrival reasoning. Keep the supplied helper functions. Compress the 200-group validation and dividend census (1029–1082), redundant numerical tables, and duplicate recap (2280–2306). Preserve the derivations, controls and play cells.

**Verification:** Ran the solutions notebook’s core and quiz cells on CPU, mutation probes, 146 focused tests with read-only fixture accommodations, and preservation audit (500 files, zero blockers). Inspected generated materials and saved Bonus outputs. No fresh-kernel build, GPU work or edits.