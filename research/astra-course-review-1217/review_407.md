## Verdict — 6/10. Needs rework before merge.

The lesson has substantial experimental depth, but its most interesting findings are buried in tables, its signature intervention is visually broken, and several explanations teach conclusions the experiments cannot establish.

I reviewed `402275a3`, all eight PNGs and the executed notebook. References below use `master` for `master_14_4.py` and `page` for the generated Markdown.

## 1. Signature figure — no genuine “woah” yet

**Five-world figure:** useful summary, weak payoff. The three strongest trained results (0.006, 0.003, 0.005) are practically invisible on the shared axis. Different metrics are defensible for **within-row comparisons**, but the shared “1 = nothing learned” line is misleading. A normalized MSE of 1 means mean-predictor performance. A classification error of 1 means every prediction failed. The language row even omits its decisive next-token-only baseline. `utils.py:402–425`, `master:2540–2547,2593–2600`

**Swapped clip:** the selected velocities are `(3.6, 3.0)` and `(3.9, 2.7)`. They differ by only 0.42 pixels. The swap looks almost identical to the original, and the arrows point vertically backwards. `utils.py:345–364`

### Single highest-value change

**Have learners build a counter-motion experiment.** Render two equal-brightness digits side by side, one moving four pixels up and the other four down. Reverse their motions while keeping their identities fixed. Overlay the model's predicted flow, ground truth and shuffled-model predictions.

The striking question becomes *Can the network see two opposite motions when the image as a whole hasn't moved?*

I tested the proposed stimulus on 500 CPU validation examples. A trivial brightness-centroid estimator solves the existing single-digit swap to **0.000003 pixels MAE**. In the proposed experiment the global centroid stays stationary to the same precision, while each digit moves four pixels. This removes a devastating shortcut and makes the intervention immediately visible.

The trained convolutional flow head may generalize locally. Whether it does remains an interesting, unverified prediction.

**Estimated cost:** under 30 seconds additional inference and plotting on one 24 GB GPU, no retraining. The recorded notebook took 9m34s and peaked at 3.2 GiB.

## 2. Top five learning-quality problems

1. **The intervention overclaims disentanglement.** Content receives identical frame 0 in every condition, making unchanged accuracy inevitable. The shuffled twin also follows B (0.25 MAE versus 3.28 against A), and the no-variance twin actually beats the trained model (0.14 versus 0.16). Probe the displaced frame and test the ablation against zero velocity. `master:1739–1742,1794–1823`, `solutions.ipynb:2458–2465`

2. **The advertised reusable core is largely fictional.** Only time series and audio instantiate `JEPACore`. The other three use separate implementations. `masked_mean` and `jepa_mse` are never used after their tests. Replace those exercises with learner-written intervention and comparison code. `master:49,183–199,596–602`, `solutions.py:40–60,314,487,700,838`

3. **The controls contradict the takeaway.** The text concludes that removing the relationship teaches nothing immediately after reporting shuffled-video error of 0.012 against random 0.663. The supposedly constant time-series representation still achieves 0.304 normalized error. These anomalies deserve investigation. The paired intervals mostly compare against random, leaving the scientifically interesting matched-control differences unquantified. `master:1157,2597–2601,2666–2680`

4. **The opening spoils both principal predictions.** It gives the frequency and language answers before asking learners to predict them. There are no interpretation dropdowns for the main results, and effective-rank entropy arrives before intuition. `master:42–47,415–418,1121,2467–2471`

5. **The language null is worth keeping only as a controlled experiment.** The weight-1 result is inconclusive, with a paired error interval of −0.063 to +0.003. That does not establish equivalence. Weight 10 gives the more interesting result, 101 and 96 matches, but lacks a matched weight-10 shuffled control. Make that comparison the payoff after fixing evaluation. `master:2503–2511,2609–2610,2985–2991`

## 3. Correctness and reproducibility

| Severity | Verified defect | Location |
|---|---|---|
| **Blocker** | GPT-2 generation adds a trailing space after `=>` that becomes a separate token. In training that space merges into the first regex token. I confirmed the prefix mismatch on **300/300 test prompts** with the pinned tokenizer. Remove the trailing space during generation and regenerate results and Q5. | `master:2420–2424,2452–2454` |
| **Blocker** | `origin="upper"` already reverses image y coordinates. Negating vertical flow again reverses the arrows. | `utils.py:356–360` |
| High | Regex generation deduplicates descriptions only. Two target strings cross train/test, and 300 test examples contain 297 distinct regexes. Index-based retrieval penalizes identical valid answers. | `utils.py:255–270`, `master:2455–2459` |
| High | The caption target projection is optimized in both variants. The claim that the target is fixed and has no constant solution is false. | `master:2089–2106,2169–2171` |
| Medium | Chirp phase uses \(f_0t(1+0.8t)\), giving instantaneous frequency \(f_0(1+1.6t)\). The claimed 80% rise is actually 160%. | `utils.py:85–98`, `master:1194` |
| Medium | Q1's explanation incorrectly says the slow wave repeats inside one patch. The patch spans less than one cycle, and evaluation encodes the entire series. Q4's chance calculation is also wrong. Any own caption is \(5/2500=0.002\). | `master:812–814,1101–1104,2832,2932` |

**Tests accept seriously wrong solutions.** I verified that passing every patch into the student, detaching its context, detaching the warp displacement, using L1 for both distances, and detaching the language code embedding all pass their respective tests. Add nontrivial predictor outputs, unequal L1/L2 fixtures and gradient assertions. `tests.py:86–93,189–230,282–298,393–405`

### MC-JEPA stability

The saved post-fix GPU runs give **0.005, 0.005 and 0.008**, covering two distinct seeds. Encouraging, but insufficient to estimate learner failure probability. The reported CPU 0.183 is degraded yet still appreciably better than random.

The blur is applied **after** warping, so sampling a locally flat region can still produce zero flow gradient. Test warping the preblurred image instead. Run several predetermined seeds and repeated seed-zero trials, retaining failures. At the recorded training speed, eight additional fits should take roughly six minutes. `master:1669–1695,3045–3055`

**Selection overlap:** ridge selection correctly uses validation data. However, the pre-fix `094216a8` already reported velocity results using the same seed-3000 probe population subsequently used to evaluate the stabilization changes. Treat that population as development data and regenerate an untouched final evaluation. `master:766,1716–1724,1752`

## 4. Quiz and checks

- **Scoring passes.** Exact intervals only. Keys `b, d, A < B < C, c, e`. Best constant letter earns **3/11 = 27.3%**. Q3 gives away one scored pair through its baseline. `master:2746–2748,2909–2916`
- All 21 exercise stubs have tests. No broken optional-cell dependency found.
- 95 focused checks passed with plotting imports stubbed for read-only execution. One temporary-directory-dependent scorer test was excluded. Preservation audit passed all 500 original files.
- No fresh training run or file changes. GitHub issue #407 was inaccessible, so I used the local syllabus and authoring standard.

**Merge recommendation — needs rework before merge.** Prioritize the language evaluation bug, the motion experiment and its controls, then regenerate the outputs and quiz. The existing compute budget comfortably accommodates a substantially stronger lesson.
