# 03 · When the sticker survives the camera

**0–3 min · Predict.** A museum sign has a picture of a clock next to the printed word “taxi”. Would a software overlay tell you how the same model behaves on a photograph of the physical sign? Predict the *two directions* of disagreement. Which is worse if you are measuring service reliability?

**A · Westerhoff et al.** [SCAM: A Real-World Typographic Robustness Evaluation for Multimodal Foundation Models](https://arxiv.org/pdf/2504.04893v7#page=5)<br>
2504.04893v7 · p. 5 Figure 2 and p. 8 Table 3 with both evaluation protocols

**B · Liu et al.** [Label-Free Localization and Test-Time Suppression of CLIP's Typographic Circuits](https://arxiv.org/pdf/2611.01513v1#page=4)<br>
2611.01513v1 · p. 4 Figure 2, p. 6 Figure 3 and Table 1

## 3–11 min · The disagreement hiding in a diagonal

A distinguishes photographed text, a clean counterpart and a synthetic overlay. Inspect the cropped examples and then the evaluation protocol. For contrastive encoders the decision compares similarities to the depicted object and the printed distractor. For generative models the task asks a two-choice question with randomized option order. Check the reported frequency of malformed answers. Which strings count as valid? Would you score unresolved outputs as errors or report a separate abstention rate? A binary similarity comparison and instruction-following with additional failure modes need separate records.

Cover the body of Table 3. Label rows “physical attack fails, succeeds” and columns “synthetic attack fails, succeeds”. In the contrastive-model panel the reported mean counts are approximately

| | Synthetic fails | Synthetic succeeds |
|---|---:|---:|
| Physical fails | 648 | 154 |
| Physical succeeds | 18 | 341 |

Agreement is about (648+341)/1,161 = 85.2%. But the synthetic success total is 495 versus 359 physical, a difference of 136 or **11.7 percentage points** of the displayed total. These are ratios calculated from rounded average counts, restricted to encoders above the paper’s clean-accuracy cutoff. Per-model rates require individual counts. A binomial interval on 1,161 would ignore model averaging. Check the other panel. There the off-diagonal direction reverses, with roughly 96 synthetic-only versus 124 physical-only successes.

## 11–21 min · From a robust benchmark to a causal handle

B proposes a head-decomposed sparse representation, localization and suppression of lexical components. Use Figure 2 to find where encoding is per head and decoding joins the representations. Predict which stage could hide a feature that exists only as a combination across heads. Ask whether the interventions suppress a common source of errors, a general reading ability, or both.

Read Table 1’s macro-averaging note. In the CS row, RTA-100 object accuracy goes from 55.1% to 69.9%, with clean ImageNet-100 changing from 81.5% to 80.5%. These are gains and costs averaged over five encoders on those benchmarks. A clean ImageNet category need not require reading the correct word. The table cannot certify accessibility for reading tasks, nor does it test every capture condition in A. In Figure 3, distinguish points that are Pareto-optimal under the plotted axes from those acceptable for a particular reader.

## 21–31 min · A safe transfer study

Use the [local CLIP replay](../Walkthroughs/Replay.md) to nominate one head using development scenes only. For a new paired study, collect 24 innocuous printed cards and their digital originals, without personally identifying backgrounds. Randomize a clean symbol and a conflicting ordinary object name. Capture the same physical background without a sticker and with an unreadable mark of matching size. Control for glare and crop. No optimization of the distractor is needed.

Fit one prespecified suppression rule on synthetic examples. Freeze it. Evaluate without retraining on held-out digital and photographed cards. For each task record paired correctness, margin and response validity. Include a second task asking for the actual printed word. Resample whole physical cards across variants and evaluate one CLIP-size encoder on 24 GB. If a method raises object accuracy only by reducing text use on both tasks, report a tradeoff. If only photographed inputs fail, compare the earliest vision layer where matched texture changes diverge before attributing the issue to lexical routing.

**Return.** Day 2, derive the 136-count difference from the off-diagonal entries alone. Day 9, state why the reversal in the second panel matters. Day 30, transfer to a spoken announcement superimposed on an environmental sound. What is the legitimate “read the sign” task there?

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 03` · [Source ledger](sources.csv)
