# Astra 6.3 Ultra on 17.2, 2026-12-30, commit 2794c43ff

**8.5/10 — Merge after the text and test fixes below.** The four early exercises are a substantial improvement, and Part 4 now delivers a genuine discovery about trained models, although two scientific conclusions still outrun their controls.

**Round 2:** The exercise fragmentation, fixed-position confound, missing previous-token investigation and undisclosed exploratory choices are substantially addressed. The remaining issues concern interpretation and tests.

**Title:** Yes, *Induction Heads from Hand-Built Circuits to Pythia* fits even better now.

## Must-fix

1. **TEXT — `master_17_2.py:1302–1304,1382,1436–1450,1682`.** The 75% starting criterion admits an embarrassingly simple positional shortcut. Give tokens at positions 7–17 successively decreasing scores and every other token zero. I obtained **207/256 and 208/256 pairwise wins** on A and B, despite only 16 and 15 correct top predictions. Random pairwise ranking scores 50%, perfect copying 100%. Explain that this threshold selects an operational starting point and cannot establish copying capability. B also selects the start, so calling its confirmation luck-free is unjustified. Replace “often” and “isn't rare” with “in four of these ten runs under this rule.” The exploratory history and sensitivity analysis are otherwise excellent.

2. **TEXT — `master_17_2.py:1109,1131,1282–1286,1680–1681`.** The changed-word experiment convincingly rejects a fixed address or distance. It cannot establish the exact matching algorithm. A shortcut that finds the rightmost *first occurrence* of any duplicated token and copies its successor scores **256/256 on both prompt families**, without identifying which token ends the prompt. Mixed positional and content strategies remain possible. Say the heads redirect attention toward the new successor. Call L2H0 a candidate note writer throughout, consistent with the excellent caveat at line 1119. “Only one word matches” should specify the matching **suffix**.

3. **TEST — `tests.py:121–134,154–185`.** Passing only `z[:, -1:]` into the supplied removal function passes every current test, silently destroying the subsequent everywhere-ablation experiment. On the tiny model its first-layer counts are `[14,23,30]` versus the correct `[13,30,27]`. Test a genuine everywhere callback. Hard-coding head 1 also passes `remove_head_everywhere`. Exercise a second head.

4. **TEST — `tests.py:188–219`.** `change_last_word` accepts `places += 1`, shifting the subsequent attention measurement by another position. Assert that `places` survives unchanged. `looks_at` accepts stale attention cached by model alone. Call it twice on different prompts using the same model. The independent Q/K oracle itself is good.

5. **TEST — `tests.py:223–244`.** Requiring the early winner to beat every other B head passes. This changes the 8,000-start sensitivity result from three changes to one. Mirror the late outsider case on early B, e.g. `[.5,.9,.1,0]`.

## Optional improvements

- `master_17_2.py:132,630` gives away that a control can win. Remove that outcome from the objective. The sweep and transplant exercises otherwise approach original 1.2's investigative quality.
- `tests.py:37–49` accepts summing the entire offset diagonal divided by `period-1`, yielding **2.083** for an attention score. Add distractors outside the scored rows.
- `master_17_2.py:1519–1524` should explicitly announce the return to fixed-length prompts and accuracy for the transplant.
- **Signature figure:** `same_score_different_heads.png` succeeds within seconds. Identical 209 scores above dramatically different ablation maps are the lesson's payoff.

## Quiz and verification

All keys correct: **b, a, d, R < P < S < Q, c, e**. Interval results are 0.076323, 20, 0.711299 and 6.989005, comfortably inside their bins. Best constant letter earns **3/15 (20%)**, or 25% excluding categorical Q3. Alphabetical ranking earns 3/6. Perfect and random overall scores are 21 and 6 expected.

Ran short CPU reference tests, wrong-solution probes, independent toy calculations, prompt baselines, CSV reconstruction and preservation audit (500 files passed). Reproduced 4/5/1 and the 2–5 sensitivity range. Read 1.2, both lesson versions, generated page, executed notebook and all four figures. All 13 expected-output blocks matched. No fresh-kernel or Pythia rerun. Changed nothing.