# Audio and language • Did the model hear “before”?

A two-session experiment in temporal composition. Build a spectral front end and train a two-parameter cosine retrieval model on synthetic noise events. Then test the same source under all combinations of event order and recorder. The mechanism can be followed from individual Fourier bins all the way to a paired decision. No audio files, sound playback, media downloads or GPU are needed.

## Start here

| Session | Build | Deliver | Worked key |
|---|---|---|---|
| 75–100 min | [01 · Spectrum](01-Spectrum.ipynb) | A Parseval test, an impossibility proof for pooled spectra, a grammar and a gradient-checked retrieval model | [Solution](01-Spectrum-solutions.ipynb) |
| 95–120 min | [02 · Transfer](02-Transfer.ipynb) | A four-condition replay, shift curve, paired inference and a defensible decision | [Solution](02-Transfer-solutions.ipynb) |

Run in Python with NumPy, SciPy, Matplotlib and Jupyter. Open either notebook in this folder with [events.py](events.py) alongside it. Each starts from a fixed seed and carries its own prerequisites forward. Write each forecast before running the relevant cell. The tests after each missing function should fail until you implement it. Times are estimates. For a short diagnostic start with the first question in 02, then derive the threshold for answering both orders correctly.

**Scope.** The input is two frames of band-limited noise. “Rustle” and “hiss” name the intended spectral preferences, with no perceptual validation. The text encoder implements a tiny fixed grammar. The only learned parameters map two channel contrasts to a retrieval representation. The experiment identifies dependence in this fully observable system. It cannot establish how a pretrained model processes natural sound, an accent or a speaker identity.

## Research reading and retrieval practice

The audio papers motivate model design. The vision papers supply tests of composition that need explicit adaptation. External links require a connection. The notebooks do not.

| Return | Read selectively | Produce from memory |
|---|---|---|
| Day 2 | [Radford et al., CLIP](https://arxiv.org/abs/2103.00020) beside [Elizalde et al., CLAP](https://arxiv.org/abs/2206.04769) | Draw the candidate axes, positive pairs, normalizers and temperature. Distinguish two-caption retrieval from an in-batch symmetric objective. |
| Day 7 | [H.-H. Wu et al., Wav2CLIP](https://arxiv.org/abs/2110.11499) and [Y. Wu et al., large-scale contrastive language-audio pretraining](https://arxiv.org/abs/2211.06687) | Compare transfer through a visual representation to audio-caption supervision. Give an event-order contrast that could be invisible to one source of supervision. State what evidence would change your mind. |
| Day 14 | [Thrush et al., Winoground](https://arxiv.org/abs/2204.03162) and [Yuksekgonul et al., bags of words](https://arxiv.org/abs/2210.01936) | Construct a two-by-two similarity matrix with perfect row winners and incorrect column rankings. Explain which constraints in 01 forbid that particular failure. |
| Day 28 | [Geirhos et al., Shortcut Learning](https://arxiv.org/abs/2004.07780) and [Zhang & Nanda, activation patching](https://arxiv.org/abs/2309.16042) | Contrast three claims about event order. Can it be decoded, can it change a score, and does it dominate recorder evidence? Derive one negative control for each. |
| Day 56 | [Delta · Support](../../Frontier/Support.md) and [Delta · Visual transfer](../../Notes/10-Vision.md) | Reconstruct the four replay corners from a blank page. Predict what breaks under a shifted sensor window. Explain how a large margin effect and few flips can coexist. |

<details><summary>Instructor checkpoints and decision</summary>

On the 640 discovery sources, single-clip retrieval gets 620 correct. Order alone gets 561. The model succeeds on both orders of just 33 sources and all four order–recorder combinations of one source. Raw projections are additive, yet the normalized scores have a mean absolute interaction of .590. At a 64-sample sensor offset the maximum order-channel replay discrepancy is about .041.

Changing recorder alignment probability in training from .98 to .50 gives 571 single successes on the original test condition, 555 on both orders and 554 on all four. On a separate 1,600-source panel the all-four improvement is +86.38 percentage points. The single-clip change is −9.38 points. Conservative simultaneous 95% limits are [+78.97, +93.78] and [−16.78, −1.97] respectively. The joint release criterion fails. An exact sign test on the first endpoint alone cannot decide the trade-off.

The held-out data and thresholds are part of a worked exercise. Neither this panel nor its analysis is a prospectively registered external result.

</details>

## Research practicum • carry the falsifier to a frozen audio–text encoder

1. **Keep one ambiguity.** Start with two non-musical mechanical events, such as a press and a release, with known order and independently documented recording conditions. Ask annotators to mark ambiguous orders before looking at scores. Freeze an inclusion rule, and count exclusions by source condition. If no such recordings are available, extend the synthetic events to longer noise bursts with onset jitter and an independently randomized channel response. Keep all variants from a source together.
2. **Choose the intervention.** Make an order pair by exchanging event snippets with matched silence and boundary processing. Use a same-order splice as a sham. Change the recorder response separately using a fixed filter pair. Verify whether the operation alters the event cues. Balance “before” and “after” so a first-word heuristic gets its own test. Duplicate semantically equivalent captions require a declared scoring rule.
3. **Prove the metric.** Save the complete similarity matrix before thresholding. Report both retrieval directions, their conjunction, agreement across recorders, and the denominator of every rate. Retain the original answer direction for intervention effects and recompute it for correctness. Compare a pooled spectral baseline, a recorder-only probe and the final readout. A strong recorder probe alone is insufficient to infer reliance.
4. **Localize cautiously.** On discovery sources choose one temporal pooling stage and one matched non-event interval. Exchange activations while controlling position and temporal width. Test per-source replay against the actual audio filter change. Compare effect size before and after embedding normalization. Failure to replay limits the claim to the implemented intervention.
5. **Budget and decision.** Use a single local encoder and batch size one first. Cache pooled outputs, then retain only the selected states. At 1,000 clips × 128 positions × 768 channels × 2 bytes, one layer occupies about 188 MiB before overhead. Process layers serially. Only after a negative control passes, allocate additional seeds, encoders or recording sites. Resample whole sources for a fixed fit, and repeat training for claims about a learning rule. A publishable negative finding is a strong original score and a failed order conjunction after the splice control passes.

## Crossover exercise • an adversarial microphone

**20 minutes, after [Robustness 01](../Robustness/01-Geometry.ipynb).** Keep the two event bands fixed. Allow a sensor to change the log powers of the two recorder bands in both frames by $+d$ and $-d$, with $|d|\le1$. This corresponds to amplitude multipliers $e^{d/2}$ and $e^{-d/2}$. Decide which of these two claims is stronger.

- A different allowed sensor change may be chosen for each known source.
- One unknown but fixed sensor change applies to the whole test batch.

For both fitted heads, find the worst possible accuracy under each contract. Should a reviewer accept an evaluation of only the two endpoints? Predict whether the preferred head changes under either test.

<details><summary>Derivation and numerical replay</summary>

The order coordinate is unchanged. The recorder coordinate becomes $v+d$, which moves the raw score to $a+w_1d$. Cosine normalization preserves its sign. With an independent choice per source the worst signed raw score is $za-|w_1|$. A fixed change across the whole batch cannot in general realize the adverse sign for both labels. The minimum over one shared change must be at least as large as the average of individual minima.

At a fixed sensor setting, each source flips at most once. Accuracy is piecewise constant between the thresholds $t_i=-a_i/w_1$. Count ties as failures. At an interior threshold, every switching prediction fails, so the exact count there is at most the count on either neighboring interval. Scan the in-range thresholds as well as both endpoints. Endpoint-only evaluation can fail even with two sources. For two initially wrong signs, $z=(+1,-1)$ with scores $(-.2,.2)$ and $w_1=1$, the center has zero correct but each endpoint has one.

Run this after the second notebook on its original 640 sources. Use the algebraic sign of the threshold difference to preserve exact ties. The winning counts under individual changes are 491 and 560 for original and balanced training. Under a shared change they are 563 and 567. The preferred fit reverses compared with the clean comparison of 620 versus 571. The shared minimum happens to occur at an endpoint for this sample.

```python
for head in [w, balanced]:
    a = H[0] @ head
    slope = head[1]
    per_source = (test.z*a > abs(slope)).sum()
    if slope == 0:
        shared = per_source
    else:
        thresholds = -a/slope
        candidates = np.r_[-1., 1., thresholds[abs(thresholds) <= 1]]
        counts = (test.z[:, None] * slope *
                  (candidates[None, :] - thresholds[:, None]) > 0).sum(axis=0)
        shared = counts.min()
    print(per_source, shared)
    assert shared >= per_source
```

This certificate requires exact frame alignment and isolated recorder bands. Revisit the 64-sample offset in 02 to see which equality can fail. The shared search is quadratic in the number of sources here. A sorted sweep of grouped thresholds reduces the work to $O(n\log n)$, provided you score all simultaneous ties before adding the newly correct cases.

</details>
