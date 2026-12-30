# 11 · The alarm that the caption turned off

**0–3 min · Predict.** A constant alarm is paired with an incorrect written note saying the noise stops. The model follows the note. With the note removed it answers correctly. Would a comparison with silence locate the mechanism of this reversal? Name two different ways the same behavior could arise.

**A · Glazer et al.** [Are Audio-Language Models Listening? Audio-Specialist Heads for Adaptive Audio Steering](https://arxiv.org/pdf/2603.06854v1#page=2)<br>
2603.06854v1 · pp. 2–3 Fig. 1 and Eqs. 1–8, p. 4 Tables 1, 3 and 4

**B · Gao et al.** [Beyond Text Following: Repairable Arbitration Reversals in Audio-Language Models](https://arxiv.org/pdf/2606.05161v1#page=3)<br>
2606.05161v1 · p. 3 Fig. 2 and §3.1, p. 4 Tables 1–2 and §4.1, p. 6 Table 3

## 3–12 min · Distinguish the selector from the intervention

A records the final prompt token’s attention mass on audio positions. Rank heads by absolute correlation of that mass with correctness on calibration examples. A negative association can qualify. Ask whether duration alone could predict the score. Uniform attention among 50 audio and 50 other accessible tokens assigns .5 to audio. Doubling audio tokens raises the mass to .667 even without any preference. Match token count and question type.

Trace Equation 5. The selected heads induce a set of layers. A weighted sum of **whole residual differences** between actual audio and matched-duration silence at these layers is added to the final representation. Table 4’s 20 heads map to nine layers in Qwen2-Audio. The direct head-level intervention in Equations 7 onward occurs elsewhere. In Table 1 the baseline, specialist head-level and layer-guided results are 49.20, 54.30 and 57.25. The latter gap over direct steering is 2.95 points. Table 3 tests random head selection. Useful head selection can coexist with crucial information elsewhere in the same layers.

**A small replication puzzle.** Table 1’s heading gives 1,000 examples. A single unweighted correct count would move in .1-point increments. 57.25% implies 572.5 successes. Before deriving a paired significance test, obtain aggregation details, exclusions, runs and the per-item transitions. An average could be legitimate. The printed number alone does not determine the counts.

## 12–22 min · Keep the sound fixed

B uses the same audio in both branches. A reference drops the conflicting description. A joint branch includes it. Let $M$ be the log score for the heard answer minus the one supported by the note. The conflict region has $M_A>0$ and $M_J<0$. A made-up three-choice example yields a useful trap.

| Branch | Heard | Written | Other |
|---|---:|---:|---:|
| Reference | .35 | .15 | .50 |
| Joint | .10 | .70 | .20 |

The margins are +.847 and −1.946. Yet the reference chooses **Other**. The stricter rescue subset requires the reference to be correct. In B, Table 1 reports 64.1% macro-average signed reversals and Table 2 reports .81 macro-average rescue at the answer side on a selected subset. Multiplying them would mix populations and discard task variation. Check the lower .50 rescue on speech emotion recognition. An oracle donor can also copy the final decision. Distinguish an effective repair site from the origin of evidence.

## 22–34 min · A study that both papers need

**Local mini-study.** Use nonmusical filtered-noise segments, continuous or interrupted. Cross the true state with an absent, accurate or misleading description. Include matched silence, duration-preserving stationary noise and a swap of the actual sound. Use one authorized 7B audio model at batch one, short windows, CPU caches of final-position head outputs and residuals. On 24 GB, use a smaller model if attention materialization is costly. Select on development generators, test on new filters and durations.

Track agreement with the signal, degradation with truthful text, and unrelated-option transitions. Match random controls on distinct layer count and depth. If a direction helps conflict but simply rejects all descriptions, the accurate-text arm should reveal the cost. Check B’s Table 3 for how a faithfulness budget changes method selection. Report the full curve before picking one operating point.

**Close the tabs.** On day 2 derive the attention-length confound. On day 9 distinguish signed reversal from rescue eligibility. On day 30 return to the blue strawberry. When is listening harder to the sense data the wrong intervention?

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 11` · [Source ledger](sources.csv)
