# One sample of silence · measurement plan

**Status.** Small exploratory checkpoint measurement. The following choices were written before any caption scores were inspected. The plan hash is a replay aid, with no external registration or independent time stamp. All results, including the calibration split, will be visible in the lesson.

**Question.** Does a frozen audio–text matcher prefer “two” more strongly after a second burst is added? Can a single silent sample reverse the entire contrast through preprocessing? Separate the algebraic claim, the response of this checkpoint and the semantic interpretation.

## Fixed panel

Use the Hugging Face Transformers 4.57.3 implementation of [LAION CLAP HTSAT unfused](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a). Evaluate in FP32 on one CPU thread with dropout off. Use the shipped 48 kHz mono, 10 s feature extractor, no long clips and no fusion. Record unit-vector cosines without a learned temperature. Check the factored calculation against the library's joint forward. No training, audio downloads or playback.

Make 48 independent synthetic sources. Source index i runs from 0 to 47. Initialize a separate NumPy PCG64 stream with [5519,i]. In order, draw onset in milliseconds uniformly from the integers 500–4000, duration 60–180 ms, and two independent standard Gaussian noise vectors of the sampled duration. Multiply each by the same Hann envelope and rescale each to RMS .07 over its full burst window. Use FP32 waveforms. Require peak magnitude below 1 even under the gain control. Insert each at the chosen onset in five seconds of zeros, yielding x and x′. Let O denote five seconds of silence. Concatenate halves as follows.

| Input | First half | Second half | Squared energy relative to A | Why |
|---|---|---|---:|---|
| A | x | O | 1 | one early |
| B | x | x | 2 | two identical |
| L | O | x | 1 | one late |
| E | x / √2 | x / √2 | 1 | two at matched total energy |
| G | x × √2 | O | 2 | one at B's energy |
| R | x | x′ | 2 | two distinct draws |

Separately pass x alone, x with one trailing zero sample and x with two trailing zero samples through the default feature extractor. Also try x alone with explicit zero padding. Predict exact equality of the resulting **model inputs** with B, A, A and A respectively, including the length flag. An inequality falsifies this implementation check and should stop the analysis. Reuse an embedding only for byte-identical inputs. The raw count for each short file is one. Timestamp metadata never reaches the matcher.

Use three fixed caption pairs. Keep all six cosines for every condition. The score m is the equally weighted average of the “two” minus “one” cosine differences.

| Cue | One | Two |
|---|---|---|
| Number | The number of noise bursts is one. | The number of noise bursts is two. |
| Occurrence | A short burst of noise occurs once. | A short burst of noise occurs twice. |
| Label | One burst of white noise. | Two bursts of white noise. |

## Estimands and predictions

1. **Primary.** For a new source from this generator, how often does D = m(B) − m(A) exceed twice the guard g = 0.00001? That is precisely when some threshold can classify both inputs with more than g clearance, allowing a different threshold per source. Forecast a majority. Use a central 95% Clopper–Pearson interval on the 48 binary indicators. A lower endpoint above .5 supports the directional prediction. An upper endpoint below .5 supports the opposite. Otherwise report uncertainty. Repeat the algebra with x and x plus one sample. Expect the score change to be −D, and the next added zero to have no effect.
2. **Decision.** Report the fractions of inputs and pairs correct with threshold zero, then compare with one threshold fitted for strict pair success on sources 0–23 and applied to 24–47. Use midpoints between sorted unique interval endpoints, also include zero, maximize fitted pairs, then minimize absolute threshold, then take the smaller signed value. Report the two rules on the same last 24. Forecast fewer joint successes at zero than the per-source upper bound. Calibration need not transfer.
3. **Controls.** Compare mean D with m(E) − [m(A)+m(L)]/2 and m(B) − m(G). Expect both matched contrasts positive if the direction survives simple gain and time controls. Compare m(R) − m(B) to check dependence on exact repetition. Show each cue separately. Directional disagreement limits claims of robust count sensitivity. No secondary significance tests.
4. **Readout.** On the A→B chord in pooled audio space, predict the margin change with a derivative at A. Test the derivative against autograd. Account for the exact change with starting-gate, gate-crossing and length terms, holding the first output norm fixed until the final term. Expect at least one rectifier switch per source. Do not infer a localized count mechanism from this path-dependent accounting.

A source is the unit. Its six conditions and three prompts are repeated measurements. No data-dependent exclusions. Stop on nonfinite data, identity failures or asset mismatches. No panel repair after looking. Any changes to this plan must be identified as exploratory. These bursts test file and representation behavior. They do not model microphone diversity, human judgements or natural event counting.
