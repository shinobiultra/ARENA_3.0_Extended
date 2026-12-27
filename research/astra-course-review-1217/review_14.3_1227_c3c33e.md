# Astra 6.3 Ultra on 14.3, 2026-12-27, commit c3c33e189

**7.5/10. Recommendation: rework.** The landscape and feedback experiment deliver a genuine ARENA-style discovery, but several interpretations outrun their measurements, and the tests let learners silently break the central experiments.

All master references below are to `master_14_3.py`.

### Must fix

1. **CODE — master:1961, 2147–2148, 2823.** Greedy CEM is called the strongest simple baseline. I got **120/120 successes without learning or planning**, against 86/120 for MPC. Estimate shoulder orientation from the red pixels’ principal axis, forearm orientation from the blue-to-green centroid vector, then apply clipped estimated joint-angle differences as actions each step. Median final error was 0.023 radians. This exploits the toy’s colour and joint conventions, but receives only pictures. Include this cheap comparator and ask what the learned planner buys you. The four-step advantage over greedy CEM remains meaningful within that comparison.

2. **CODE — master:1403–1415, 1448–1450.** The real 0.84-radian turn is fixed by construction. Worse, action direction is determined by starting pose. An action-blind predictor returning the central pose scores **0.51 shoulder, 0.79 elbow** on these exact starts. Zero mean signed movement also permits substantial wandering. Give each interior start both opposite commands, measure their endpoint separation and absolute prediction errors. The real-image lookup check cannot establish lookup accuracy on imagined latents.

3. **TEXT/TEST — master:672–679, 762–769.** The attribution to V-JEPA 2-AC is inaccurate. [The paper, §3.1, equations 2–3](https://arxiv.org/html/2506.09985v1#S3.SS1) uses history and end-effector state, 15 teacher-forced transitions and a two-step **terminal** rollout loss. Here both terms average three steps, counting the first prediction twice. Explicitly teach these adaptations.

4. **TEXT/TEST — master:1245–1249, 1306–1315, 2495.** The 0.03 gap measures the optimum **after averaging costs over poses**. Opposing individual errors can cancel. Report that qualification or calculate per-pose gaps. Likewise, rank correlation 0.96 cannot establish an almost additive blob cost. Even doubling every cost preserves rankings perfectly. Restrict the conclusion to ranking stability or measure within-problem dispersion of cost changes. The stripe explanation is also a hypothesis.

5. **TEST — `tests.py:188–225, 233–260, 281–335, 415–484`.** Confirmed passing mutants include copying one action coordinate across both joints, sharing candidates across problems, using only the first landscape pose, swapping start and goal blobs, planning directly from simulator angles and hardcoding gain 0.5. A correct vectorised loss using `reshape(-1, 2)` fails because the fixture supplies three identical action coordinates. Use asymmetric two-coordinate actions, token-shaped latents, pose-dependent effects, a drifting blob, nonidentity observations and two gains. Detached loss and omitted CEM spread offset correctly fail.

6. **CODE — master:161–163, 2183–2187, 3277–3291.** Saved execution took **45:14**, including 971 seconds for the quiz. `AUTHORING.md:253–254` caps total runtime at 30 minutes. Remove duplicate baseline runs and verify an uncontended fresh run.

### Optional improvements

- **TEXT/TEST — master:2298, 2342.** The elbow-versus-shoulder ordering is revealed before prediction. Move that sentence. The geometry and Jacobian exercises are heavily prescribed, but designing the feedback control is excellent. `cost_landscape_overlay.png` communicates the discovery within seconds.
- **TEXT/TEST — master:2056, 2115.** Say approximately equal budgets. Greedy gets 6,720 evaluations versus 6,528. Imagined replanning additionally advances its state ten times.
- **Quiz — master:3144–3150.** All keys correct. Interval margins are 0.070, 0.083 and 0.022. Constant letters earn at most 3/9. Guessing one band below baseline twice, random overlap, and grouping the obvious ranking pairs earns 12/15.

**Checks:** All 16 CPU reference tests passed. Ran mutants, image-feedback baseline, quiz scoring and random controls. Perfect planning scores 100%, random approximately 2.9%, inactivity zero by construction. Read the guide, upstream 1.2 ablation exercise, lesson, page and executed outputs. Inspected all ten figures. No edits, GPU execution or preservation audit.