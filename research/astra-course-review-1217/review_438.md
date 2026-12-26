# 5.5 — State Tracking in SSMs and Transformers

**8.5/10 · Merge after targeted fixes.** A substantial improvement over the previous 6/10. The lesson now teaches a genuinely surprising mechanistic discovery, including how an apparently sensible probe can miss it completely.

**Signature — emphatically yes.** I inspected all nine PNGs. In `one_sign.png`, the sharp red rectangle beginning at position 32 is immediately intelligible. Erasing one sign makes **250 of 254 strings wrong at every subsequent position**, while an equally large opposite push preserves perfect accuracy. `copies.png` makes the discovery stronger still. The intervention works even with the remaining 511 coordinates present. Keep both.

References below use `M` for `master_5_5.py`, `T` for the lesson’s `tests.py`, and `P` for the generated Markdown page.

## Earlier findings

| Finding | Verdict | Evidence |
|---|---|---|
| Missing bracket baseline | **Fixed** | The four-token, position-aware rule scores 91.6% against the models on identical strings. I reproduced it. M:1784–1841,1856–1905 |
| Training/evaluation seed collision | **Fixed** | Training seeds start at 1,000,000. Search and evaluation use separate low seeds. M:369–383,525,754 |
| Transplant fails to test the proposed mechanism | **Fixed** | Learners implement coordinate isolation, sign erasure and the matched control themselves. M:1000–1016,1217–1298,1413–1435 |
| Mismatched probe comparisons | **Fixed** | All four searches and their controls use matching lengths and evaluation batches. M:920–946 |
| Spoilers and quiz calibration | **Fixed**, with minor residual overlap | The introduction presents competing explanations. Q1 is genuinely new and R7 passes. M:45–51,2068–2083,2202–2211 |

## Must fix before merge

### 1. The signature exercise accepts a mistake that destroys the discovery

**Verified by mutation and CPU retraining.** `test_sign_experiment` accepts selecting strings with `tokens[:, position] == 1` instead of checking whether the multiplier is negative. The planted model makes these equivalent. The actual learned switch runs one token late. T:49–57,301–329.

On my retrained seed-5 model:

| Selection | Strings | Accuracy after erasure |
|---|---:|---:|
| Correct negative multiplier | 254 | 0.275% |
| Incorrect current bit | 272 | 47.4% |

A learner passes the test and concludes the model guesses. Add a delayed planted switch.

Two further mutations passed. Editing **only the last requested coordinate** passes T:281–297, undermining the 510-coordinate control. Splicing donor input prefixes instead of transplanting recurrent memory passes T:393–409, despite producing 47 different answers on an untrained Mamba. Test both explicitly.

### 2. Make the sign claim mathematically exact

M:1116–1117,1185–1186,1388,1704. With an additive update, the three states are \(ah+b,-ah+b,3ah+b\). The opposite push matches displacement exactly, but erasure needn't preserve state magnitude. Positive multipliers also permit state sign changes through \(b\).

**I ran the stronger experiment.** Erasure changed absolute state magnitude by factors ranging from 0.56 to 1.67. Directly flipping \(h_{32}\rightarrow-h_{32}\), preserving magnitude exactly, gave **0.181% subsequent accuracy**, with 251/254 strings entirely wrong afterward.

Add that intervention. It's virtually free and strengthens the central claim.

### 3. Q5 teaches the wrong explanation for its own generator

M:2275–2278,2322–2329,2369–2373. After 16 brackets, depth must be 0 or 2. Both receive precisely the same alternating suffix. **All 512 strings visit a boundary.** The suffix removes information because both trajectories generate identical observations.

I reproduced the four-token rule's 50%, but a fixed position-only prediction alternating depths 3 and 2 achieves **66.4%**. Also, retrained bracket seed 1 produced 15 distinct final prediction sequences despite the claim that it answers every string identically. Describe near-collapse and include the stronger baseline.

### 4. Qualify two causal conclusions

M:1907–1908,2510 attributes Transformer failure to positional encoding without varying it. M:2006–2012 infers how bracket recovery works from aggregate accuracy alone. Both are plausible hypotheses. Label them accordingly or measure recovery conditional on the first unambiguous suffix.

## Held-out Quiz

I independently checked the saved outputs against the scorer and thresholds across all five evaluation seeds.

| Question | Executed result, seed 2 | Key |
|---|---|---|
| Q1 | .007 wrong | a |
| Q2 | .000 < .203 < .475 < 1.000 | D < C < A < B |
| Q3 | .331 | b |
| Q4 | .923 | e |
| Q5 | .304 | c |

**R7 passes.** Exact intervals only. Best constant letter earns **3/12 = 25%**. Answers precede the key. No complete answer is disclosed earlier, although Try-it suggests Q2's exact `10*a` intervention (P:1387,1792). Substitute another multiplier.

## Training cost

**36 distinct models preserve every numerical claim.** The cold path actually trains 38 times because both seed-5 models are repeated (M:390–393,523–524).

My recommendation is **train two live, bundle the other 34**, retaining every comparison and quiz. I measured approximately 1.41 MB serialized for equivalent weights.

If changing cohort claims is acceptable, **19 models** retain the distinct teaching examples and unchanged quiz.

| Task | Plain | Signed | Transformer |
|---|---|---|---|
| Parity | 5 | 0,1,4,5,6,7 | 0 |
| Brackets | 0–3 | 0,3 | 0 |
| Modulo 3 | — | 0–3 | — |

Fix seed-aware caching first. I verified that reordering seeds silently returns incorrectly labelled models and shrinking the list raises an exception (M:500–515).

**Verification:** Read-only. Two full CPU retrainings, mutation probes, quiz calculations and preservation audit passed (500 files). Forty-seven oracle tests passed directly, with the remaining filesystem-dependent test passing against in-memory storage. No GPU or full fresh-kernel rerun. No files changed.