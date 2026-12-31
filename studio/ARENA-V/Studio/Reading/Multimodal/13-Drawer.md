# 13 · The drawer that opens in either direction

**0–3 min · Predict.** A silent video shows a drawer opening. Its reversal shows the drawer closing. A scorer seeing only a bag of the frames gets both videos. Can it answer all four combinations of these videos with “Is it opening?” and “Is it closing?” correctly? Now give it a list of four edited descriptions. Can it pick the original without seeing a frame?

**A · Cai et al.** [TemporalBench: Benchmarking Fine-grained Temporal Understanding for Multimodal Video Models](https://arxiv.org/pdf/2410.10818v2#page=7)<br>
2410.10818v2 · p. 7 §3.3 and Fig. 5, p. 9 Table 2

**B · Li et al.** [TimeBlind: A Spatio-Temporal Compositionality Benchmark for Video LLMs](https://arxiv.org/pdf/2602.00288v4#page=4)<br>
2602.00288v4 · pp. 4–5 §3.1, p. 6 Table 2, p. 8 Tables 4 and 6

## 3–12 min · Derive a shortcut, then catch a sign

A’s Figure 5 exposes how distractor construction can leak the answer. Encode three details of a caption as bits. Suppose the four choices are 000, 100, 010, 001. The first has total Hamming distance 3 to its neighbors. The other three have distance 5 each. A model can select the central caption without temporal knowledge. If instead the choices are 000, 100, 110, 101, the center becomes 100, a distractor. In §3.3 the text-only test with that structural trick selects the central negative 66.4% of the time and the true description 6.4%.

**Check the printed inequality.** With $M$ negatives, one uniform multiple-choice guess succeeds with probability $1/(M+1)$. Requiring $M$ independent fair binary guesses all correct succeeds with $2^{-M}$. At $M=3$ these are 1/4 and 1/8. The greater-than sign comparing binary to multiple choice at the end of §3.3 in this version is reversed. The lower chance level is consistent with the authors’ difficulty intuition.

There is a deeper wrinkle. If every caption receives a single independent random score reused across comparisons, beating all three rivals requires the true score to be the largest. By symmetry that happens **one quarter** of the time. Each individual comparison remains a fair coin. The dependence model matters. A’s Table 2 reports a 9.5% aggregate random MBA reference with varying tasks. Do not assign every item three negatives.

## 12–21 min · Reconstruct the four-cell report

B crosses two videos with two questions. Each question needs a different answer on the paired videos. Standard accuracy averages cells. V-Acc requires both questions for a video, Q-Acc requires both videos for a question, and I-Acc requires all four. For a correctness matrix with rows (1,1) and (1,0), these scores are 75%, 50%, 50% and 0%. An independent guesser earns 1/16 I-Acc. A deterministic language-only model can score zero while getting half the cells correct. Remember the paired notebook and cup from walk 01.

In Table 4 GPT-5 gets 46.3% I-Acc at baseline and 3.0% after frame shuffling. Shuffling breaks order and creates strange transitions. Infer reliance on ordered input cautiously. Table 6 gives Molmo2-8B scores 31.2, 31.7 and 29.2 at 1, 5 and 10 FPS. Sampling more frames can also change context pressure and token allocation.

## 21–33 min · Make the endpoint shortcut fail

**Local mini-study.** Render synthetic drawers that open then close. Use two drawers of different colors. Switch which moves first. Match start and end frames, exact frame multisets, event durations and camera. Randomize when the first event begins and sample with several time offsets. Evaluate a small video VLM on 8–16 low-resolution frames at batch one. Compare ordered, sorted-by-pixels, endpoints-only and single-frame inputs under the same token cap where possible. Record whether each sampled clip actually contains evidence of both events. Use one bootstrap unit per drawer design with all four judgments and sample offsets attached.

If success survives a deterministic sorting that makes the paired inputs identical, inspect the metadata and scoring pipeline. If only densely sampled inputs succeed, stratify by event coverage before invoking a longer temporal circuit. A centered distractor and a missed frame can produce similar errors for different reasons.

**Close the tabs.** On day 2 derive the two chance baselines. On day 9 score a four-cell matrix with exactly one correct column. On day 30 replace “before” with “overlaps”, making sure your frame rate can resolve the distinction.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 13` · [Source ledger](sources.csv)
