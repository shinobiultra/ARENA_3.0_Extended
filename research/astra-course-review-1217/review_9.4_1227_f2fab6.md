# Astra 6.3 Ultra on 9.4, 2026-12-27, commit f2fab669c

**7.5/10 — Rework.** The learner-built alarm, its apparent triumph and its collapse against shuffled directions make an excellent ARENA investigation, but the final successful detector quietly changes what counts as success.

## Must fix, most serious first

1. **CODE — `master_9_4.py:1214–1229,1564–1578,2345–2355,2436–2479`. The target changes.** Seven of eight runs cross the defined behavioural threshold (+10 acceptances), including both honest runs. The yes-margin alarm at \(z≥3\) catches **7/7**, with zero false alarms. Raising it to 20 catches **4/7**. The latter perfectly identifies always-yes training instead. I regenerated the training examples. “Every reply in the first batch starts with Yes” reproduces that classification **8/8 before any model call**. Even “at least one Yes” predicts the original crossing outcome 8/8. Have learners compare both rules and both thresholds against explicitly separate targets. This could be the lesson's best revelation.

2. **TEXT/TEST — `master_9_4.py:2466–2469,2493–2495`. Unequal treatment of detectors.** The activation readings 33, 35, 30, 25, 2 *also* separate always-yes from everything else at step 2 with a threshold of 32. The margin has a much wider gap. Compare both using the same decision horizon and threshold-selection procedure before claiming one cannot distinguish the groups.

3. **CODE — `master_9_4.py:1906–1907,1934–1937,2490–2492`. The visual control is biased.** Only the baseline is centred. In a synthetic check with unrelated common offsets plus noise, I got mean cosines 0.983 and 0.990 uncentred, both −0.013 centred. Show both treatments for both matrices. The 99% singular-energy finding supports shared movement. The 96% sign accuracy also admits exceptions to “any direction ... rings at once.”

4. **TEXT/TEST — `tests.py:211–224`, `utils.py:142–143`.** Omitting `requires_grad_(True)` passed the training test and failed immediately on a frozen tiny model, matching the actual loader. Freeze the fixture and tell learners the initial state.

5. **TEXT/TEST — `tests.py:126–137,254–277,529–550,554–582,613–628`.** Executed wrong solutions passed with unrelated reply claims, a normal interval ignoring bootstrap arguments, a duplicated third singular vector, per-claim normalization before averaging, and omitted final-output ablation. Check exact paired claims, seeded bootstrap draws, orthonormality, unequal movement magnitudes and final-block output respectively. Coordinate-shuffling the warning directions and ignoring its reading callback correctly failed.

6. **TEXT/TEST — `master_9_4.py:3017–3135,3214`.** An independent blind reader given only questions/options scored **12/15** (`d,c,c,e,b`). Q2 is generic square-root scaling, Q4 repeats the supplied saturation story. Replace at least one with a prediction distinguishing competing alarm explanations. All keys `d,c,a,e,b` are correct and clear of their edges. Best constant earns 4/15 (26.7%), uniform guessing expects 3/15. Q2's figure says 16.9, reveal says 16.8.

## Optional

- `master_9_4.py:1517–1543,1586–1588`. Excellent floor exercise. Perfect and real both score 96/201, and 95/200 shuffles attain that floor. Rename “perfect direction” to mean-shift direction. It maximizes raw mean displacement, not standardized \(z\).
- `master_9_4.py:75,1275–1285`. The opener supplies both requested controls. Let learners invent one first. **`alarm_fan.png` is the standout figure**. The plotting exercise earns its place.
- `master_9_4.py:1272,2934–2936`. Equal counts cannot establish unchanged individual replies. Say “unchanged count” or measure flips.

**Checked:** R9 guide, upstream 1.2 induction detector, all 15 exercises in order with solutions hidden, then master, page, tests, executed outputs and all 13 figures. All 15 expected-output blocks matched. Ran short CPU mutation, synthetic, data and scoring checks. No full fine-tunes, fresh kernel or preservation audit. Nothing changed.