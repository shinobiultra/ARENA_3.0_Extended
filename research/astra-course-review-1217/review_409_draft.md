# 6.5 Crosscoders and Model Diffing — 8/10

**Recommendation: targeted rework before merge.** The experimental design is considerably stronger. The remaining problems affect what students learn from the experiments and whether their implementations produce meaningful results.

## Signature figure — genuine woah?

**Yes in design, unverified visually.** The reversal is excellent. On identical models, subtraction wins perfectly. On base versus chat, the proposed crosscoder jumps from .00 to .91 while subtraction stays at .01. Better still, the informed difference direction reportedly scores .87 where the crosscoder misses. That separates discovering a feature from knowing which direction to inspect.

I inspected all four PNGs. `crosscoder_injection_calibration.png` still shows the previous two-panel base/base experiment. The intervention and quiz figures are also stale. The proposed three-panel figure (`master_6_5.py:2292–2334`) deserves execution before judging its visual impact.

## Earlier findings

References below abbreviate `master_6_5.py` as **M**.

| Finding | Status | Evidence |
|---|---|---|
| Weak signature and missing real-pair rival | **Fixed in design** | M:2152–2169,2259–2367. Blind and informed comparisons, both model pairs, three seeds. |
| Wrong behavioural target | **Fixed** | M:383–397,1437–1448. CPU reproduced Δ 2.081 → −.108. |
| Decoupling counterexample and insufficient support | **Fixed** | M:2547–2554,2653–2679. Descriptive contributions, base/base comparison, abstention. Oracle tests `:628–649` pass. |
| Spare latents and jitter explanation | **Fixed** | M:366–369,941–978. CPU reproduced latent 4's .9994 correlation and MSE increase from .000169 to .01015. |
| Q2 prediction versus recovery | **Fixed** | M:2966–2979,3059–3075. CPU confirmed duplicate matching and noise-only AUC .901. |
| Mixed SVD baselines | **Fixed** | M:1215–1261. Independent-feature comparison added at M:1313–1344, with one overclaim below. |
| Held-out selection and orientation | **Fixed for original findings** | M:905–906,1224,2202–2213; `utils.py:53–61`. |
| Previously accepted incorrect solutions | **Partly fixed** | `tests.py:50–175,248–346,518–540`. Substantially stronger. Swapped injection draw order still passes its own test but fails the composition test. |
| Initialization and displacement | **Fixed in design** | M:1768–1774,1925–1938,2460–2515. Both starts compared on identical pairs. |
| Q4 crash, ranking, points and visible key | **Partly fixed** | Ranking replaced. Page `:2556–2589` still exposes the key. |
| Removal exercise, obsolete media, layer promise | **Fixed** | M:1514–1550,1589–1590. Four obsolete PNGs removed. Quiz figure remains incomplete. |

## New problems, most serious first

1. **The calibration cannot establish the claimed bound on natural features.** M:2445–2448 concludes that no added feature exceeds approximately this strength at this rate. M:2198–2199,2265–2275 fixes one direction and two masks across all optimization seeds. Alignment with existing representations and contextual firing could change recovery completely. Move the excellent caveat at M:3200–3203 into the main conclusion.

2. **The signature's interpretation exceeds its recorded evidence.** M:2203–2221 discards the blind winner's index, yet M:2363–2367 claims identical winners across runs. The histogram compares live unplanted latents against **all** planted latents and never shows the .1 distribution it describes (`:2323–2330`). Capture both indices and comparable distributions. Also, masking every candidate before `argmax` silently selects latent zero. **CPU counterexample:** zero training firings, blind held-out correlation .999999. Abstain.

3. **Consequential wrong solutions still pass.** CPU mutations confirmed:

   - `tests.py:103–135` accepts dividing the L1 sum by latent count instead of batch size. **All six toy latents die**, AUC .500.
   - `tests.py:310–346,388–453` accepts `injected[:,1].float().add_(...)`. On bfloat16 this modifies a temporary copy. **85 active tokens, zero changed entries.**
   - `tests.py:419–452` accepts choosing the best latent or direction using held-out amplitudes, and scoring the best direction on training data.
   - `tests.py:50–71` accepts hardcoding initialization seed 3, invalidating the seed comparison.

4. **Two misleading generalizations.** M:1342–1343,1559 says SVD separates owners only under independence. CPU scaling B's exclusive amplitude fivefold retained correlation −.681 but produced ratios .905/.105. Q4's winner-takes-all account (`:3010–3011`) also requires qualification. With competing directions 45° apart, CPU correlations rose smoothly through .369, .707 and .929.

5. **Method fidelity.** M:1891 tunes BatchTopK using held-out L1 sparsity. Use training or validation and compare achieved L0. M:2547–2550 should specify that [Minder et al., Appendix E.2](https://arxiv.org/pdf/2504.02922#page=26) exclude the target latent when computing their error.

## Quiz

| Question | Written key | Verified result |
|---|---|---|
| Q1 | e | .746119 CPU |
| Q2 | c | .829704 CPU |
| Q3 | d | Unexecuted |
| Q4 | e | Unexecuted |
| Q5 | a | Unexecuted |

**R7 passes:** constant `e` earns 5/15 = **33.3%**. Exact intervals only. No earlier prose gives away a changed-run answer. Collapse the exposed key. Q3/Q5 need seed spread before locking intervals. The new quiz figure omits Q1 and Q4 and plots correlation instead of Q5's scored ratio (M:3114–3132).

## Merge boundary

**Required:** correct the claims, calibration reporting and mutation gaps above. Execute and regenerate all outputs, verify quiz keys and reconcile the ten-minute setup estimate with the 15–20-minute sweep alone (M:93–94,2243–2244).

**Optional:** extend paired initialization to base/chat and add another planted direction.

**Verification:** 104 lesson oracles passed with an in-memory import workaround. Quiz suite produced 203 passes, 66 expected failures and one read-only temporary-directory setup error. Preservation passed for 500 files. CPU probes executed. No GPU training, fresh-kernel execution or file changes.