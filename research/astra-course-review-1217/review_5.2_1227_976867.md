# Astra 6.3 Ultra on 5.2, 2026-12-27, commit 97686759b

**8/10 — Merge after the small fixes below.** The core works better without the probe, and the capacity-switch experiment delivers a genuine surprise, but several explanations overstate the evidence and learners wait too long to experience it.

## Must fix

1. **TEXT — `master_5_2.py:2385–2397`.** The answer says two results were inevitable, then correctly explains that the second was contingent. Closing the road guarantees that removing every expert eliminates access to the previous value. It guarantees neither a particular loss increase nor successful learning. A perfect routing-to-damage predictor scores 9/9, an independent random one expects 3/9, and identical positive damage per served token would already favour busy experts. Explain that baseline explicitly. The interesting result is the **magnitude** difference between roads.

2. **TEXT — `master_5_2.py:80–84,2048–2053`.** The opening asks whether copying breaks down to guessing. The payoff reports a **change** of 0.0736 nats and compares it with an **absolute** loss of 1.609 nats. Neither establishes copy accuracy. Reframe the opening around loss, or interpret the measured change directly as retaining 92.9% of the geometric-mean correct-token probability.

3. **TEXT — `master_5_2.py:2665–2675,2694–2704`.** Exercise 13's Answer supplies Exercise 14's explanation before asking learners to invent it. The proposed intervention is also visible immediately below. Move both into Exercise 14's dropdown. This is the lesson's best opportunity for independent experimental reasoning.

4. **TEXT — `master_5_2.py:2755–2759,3555–3558,4210`.** The switch supports a role for supervision on dropped tokens. It doesn't establish that attention alone changed, or that taking expert 0 offline affected exclusively copy tokens. Frozen router weights still read changing representations. Bonus seed 31 actually sends 99% of predecessor tokens to expert 1. Qualify those claims and distinguish intended from observed routing.

5. **TEXT/TEST — `master_5_2.py:911,932,993,1068`.** Load is the fraction of assignments, whereas the instructions say tokens. Following them literally gives 2 instead of 1 for balanced top-2 and passes the loss tests. Specify the denominator, distinguish selected affinities from full probabilities in Exercise 6, and test top-2. Hard collapse alone also needn't produce loss near 3, as Q1 demonstrates.

6. **TEST — `part2_mixture_of_experts/tests.py`.** Verified incorrect solutions that pass:
   - `38–42` — ordinary `topk` passes, yet returns `[2,3]` on four tied logits. Add that case.
   - `139–147` — counting padding in the drop denominator passes. Assert 6/9 rather than 6/12.
   - `1033–1046` — planting weight 1 instead of 10 passes. Check the actual parameter tensors.
   - `1197–1226` — hardcoding seed 7 passes, silently destroying the five-seed comparison. Change the second fixture's seed.
   - `1240–1245` — averaging row means passes. Give rows unequal retained counts.

## Optional, high value

- **CODE — `master_5_2.py:318–434,2009`.** Sixteen core exercises, 180 budgeted minutes before the first trained comparison. Add an early executable demonstration of identical routes with different ablation damage. Combine Exercises 7–8. The switch-with-masked-loss figure already communicates the payoff in seconds.
- **TEXT — `master_5_2.py:2952,3545`.** Capacity is 3/8 here, and averaging 1 and 3 gives interval **d**.
- **Quiz:** All keys correct across three runs, minimum individual edge clearance 0.068. Best constant earns 4/13 (30.8%). However, formula substitution, chance, lowest entropy, `24 × .01`, and copying the sweep's 68% service rate respectively earn **15/15**. Tighten Q4's upper b edge to 0.22 and Q5's lower d edge to 0.70. Enumerating all 5,796 legal schedules predicts 74.78% for perfect service plus chance on drops, versus 74.4% observed.

**Ran:** short CPU mutation checks, enumeration, scorer checks and preservation audit (500 files passed). **Read:** R9, original 1.2 including induction-head ablation, learner notebook before solutions, master, page, tests, saved outputs and all eight figures. No fresh kernel, full training or Granite rerun. No edits.