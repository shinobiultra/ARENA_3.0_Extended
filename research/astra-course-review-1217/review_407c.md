# 14.4 The JEPA Family — 7.5/10

**Recommendation — rework before merge.** The rebuild is substantially better. The signature figure delivers, the exercises are more purposeful, and moving photo and language to the Bonus was the right decision. The motion experiment still admits two shortcuts, including a surprisingly effective one-frame classifier.

Reviewed `669dafc15a16`. **M** = `master_14_4.py`, **P** = generated Markdown, **T** = exercise `tests.py`, **U** = `utils.py`. **Run** means my CPU probes. **Saved** means executed notebook outputs. Other findings are from reading.

## 1. Signature figure — genuine woah

**Yes.** `latent_map.png` is the payoff. The same 3,500 points form a beautifully ordered slow-frequency arc and become apparently disordered when recoloured by fast frequency. The untrained cloud and two additional seeds make this convincing. The first two components capture 79% of the variation, and the accompanying full-dimensional probes appropriately qualify the visual inference (M:886–916).

The introduction unfortunately tells learners exactly what to draw before asking them to predict it (P:13–14,720–721).

There is one compelling story available here — **which structure does prediction discover, and when does destroying the relationship between views matter?** Shuffling devastates time series (0.007 → 0.117) and sound (0.003 → 0.172), yet barely hurts ordinary velocity (0.005 → 0.012). That contrast deserves to be the synthesis.

## 2. Most consequential problems

1. **Three-digit motion still has a shortcut — run.** M:2021–2048 permits exactly two patterns, `− + −` and `+ − +`. I cross-correlated just the leftmost 16 columns at shifts ±4, then broadcast the corresponding fixed pattern. The lesson’s scorer awarded **600/600 correct, 0.00 px MAE**, versus MC-JEPA’s saved 88%, 2.01 px. Even whole-frame correlation scored 95%, 0.40 px. Blindly choosing one legal pattern scores 50%, making 12.5% a misleading chance comparator. With all eight independently chosen direction patterns, my shortcut fell to **25%**. Use that intervention before claiming individual tracking.

2. **The repaired clips leak direction through rendering — run.** M:1961–1976,2026–2031, U:122–137. Rendering displaced digits separately leaves tiny interpolation artifacts. I fitted ridge on row counts of faint pixels after vertically centring each digit, using separate MNIST identities. From **one frame**, it classified 483/600 two-digit and **520/600 three-digit** directions. Rendering once and applying exact integer rolls reduced these to 300 and 301. This disproves the universal one-frame claim on CPU. Whether the GPU model exploits it remains unknown.

3. **The strongest no-network conclusion fails — run.** M:1188–1189,2266–2283. On three fresh CPU datasets, nearest-neighbour retrieval of pitch using the raw spectrogram and the same 2,000 training examples scored **0.00020–0.00023**, against saved A-JEPA 0.003. A first-peak FFT on 384 waveform samples followed by the lesson’s ridge scored 0.00049–0.00054. Restrict the claim to the particular linear spectrogram baseline tested.

4. **Wrong solutions still pass — run.**

| Test | Accepted mutation |
|---|---|
| T:34–89 | Return the online encoder instead of the EMA teacher |
| T:139–193 | Detach shared targets, or substitute raw patches for teacher latents |
| T:271–299 | Border padding despite explicitly required zeros |
| T:303–319 | Detach both VICReg regularizers |
| T:367–379 | Take absolute PCA coordinates, folding the signature arc |
| T:382–397 | Broadcast ridge penalty across the entire Gram matrix |

M:685–687 also omits the hidden-only contract that T:187–192 requires.

5. **Checkout incomplete — read/saved.** P:739 references a missing PNG. P:97,2132 retain placeholders. P:1686–1690,2104,2118 quote stale results. Local successor `4f55269bc` repairs these discrepancies and adds the byte-identical embedded PNG. P:1706 still describes a pair despite showing three digits.

## 3. Earlier findings

| Finding | Status and location |
|---|---|
| Five-world scope, repeated primitives | **Fixed** — M:243,416,2709 |
| Photo baseline, CLIP substitution, trainable target | **Fixed** — M:2719–2724,2806–2820,2952–2956 |
| [TS-JEPA](https://arxiv.org/html/2509.25449v1) contract and [A-JEPA](https://arxiv.org/html/2311.15830v1) curriculum | **Fixed** — M:659–666,1038–1040 |
| [MC-JEPA](https://arxiv.org/pdf/2307.12698) fidelity, reusable core | **Partly fixed** — M:383–386,1479 acknowledge adaptation, but M:207–226,2327 still universalize it |
| VICReg, disentanglement, collapse | **Partly fixed** — M:1628–1631 contradicts its measured spread change. M:1722–1725,2228–2233 repair invariance and ridge-scale reasoning |
| Signature controls, arrows, shear, dependent pairs | **Partly fixed** — M:1819,2035–2038,2190–2205 improve these substantially. Shortcuts above remain |
| Preblur, stability, development overlap | **Partly fixed** — M:1546,1648–1653. Counter-motion remains single-seed, with the previous review’s same evaluation population (M:1572–1578,1678) |
| GPT-2 boundary, regex collisions, retrieval, chirp | **Fixed** — M:3121–3125,3153–3161, U:96,262–279. CPU confirmed 300/300 prefixes and 600 distinct targets |
| Language null and old Q5 | **Partly fixed** — M:3206–3210 acknowledges the null but still overinterprets pairing |
| Previous mutations, hints | **Partly fixed** — T:174–192,290–299,337–340 strengthen coverage. M:491 still suggests a CPU time axis |
| Interpretation dropdowns, intuition, summaries | **Partly fixed** — P:742,966,1414. Opener spoilers returned and part summaries remain absent |

## 4. Quiz

All keys match the **saved** runs. I independently checked scoring and interval assignment.

| Q | Result | Key |
|---|---:|---|
| 1 | 0.039 | b |
| 2 | 0.500 | d |
| 3 | 0.704 / 0.812 / 0.953 | A < B < C |
| 4 | 0.0035 | a |
| 5 | 3.989 | e |

**R7 passes.** Exact credit only. Constant a, d or e earns **3/11 = 27.3%** (M:2510–2517,2679–2685). No explicit earlier held-out answer giveaway found. Q2 is now derivable, Q3’s interpretation is repaired, and Q5 is excellent. Q1 remains difficult to distinguish numerically. The required quiz-figure debrief is missing (P:2229–2237).

## 5. Merge decision

**Must fix:** both motion shortcuts, chance comparator, audio claim, high-impact surviving mutations, opener spoiler, incomplete checkout and contradictory VICReg interpretation.

**Optional:** make discovering the fixed-pattern shortcut another learner exercise. It could be the lesson’s second great aha.

**Verification:** inspected all eight figures, checked 15 exercise stubs and collapsed solutions, ran 105 focused checks with plotting imports stubbed, excluded one filesystem-dependent scorer test. Preservation audit passed all 500 files. No fresh-kernel training, GPU execution or file changes.