# Astra 6.3 Ultra on 17.2, 2026-12-30, commit 789013705

**7.5/10.** The real-model experiment delivers a genuinely memorable discovery, but the lesson undersells it with ten small preparatory exercises and overstates what several interventions establish.

**Recommendation: rework.** Keep Part 4, including the failed transplant control. Concentrate the rework on the experimental comparison and learner experience.

## Must fix, in priority order

1. **CODE — `master_17_2.py:941–967,1205–1210`, `utils.py:71–86`.** A positional copier scores **256/256** without matching a single token. The answer is always at position 13, always 23 positions behind the query. Uniform guessing among distinct prompt words scores 10.67/256, vocabulary guessing 0.005/256. Even perfect attention to the answer cannot distinguish these mechanisms here. Vary both block length and repeated-prefix length, or change the final query while keeping positions fixed. Have learners test whether both heads follow the matching continuation. This would connect the toy mechanism to the real discovery.

2. **TEXT/TEST — `master_17_2.py:1226–1230,1288–1305,1365–1368,1581,1990–1997`, `utils.py:95–109`.** The **5/10 is reproducible**, but “first checkpoint that can do the task” silently switches to 75% pairwise accuracy. Seed 1 gets just 22/256 top-1 at that checkpoint. The starting steps are hardcoded. The supposedly advance-fixed experiment also changed vocabulary, intervention and confidence criterion. Define the distractor, aggregation, threshold and selection history before the exercise. Label the result exploratory. Starting at 5k still gives five changes, at 8k just three. Explain that “same” requires no B confirmation. Seed 3’s final lead on A is only 0.0013.

3. **TEXT/TEST — `master_17_2.py:1164,1205,1414,1498–1512,1583,1811–1813`.** Equal counts do not establish the same 209 correct prompts. Set A scores 213→218 and replicates the reversal. At 5k both ablations leave five correct. Absolute logit costs can grow with overall logit scale. The transplant convincingly reverses relative dependence (86/135→150/84), with a useful control (87/122), but cannot exclude interactions with changed surroundings. Narrow these claims. Similarly, Q2’s 20 versus additive 52 establishes nonadditivity in accuracy, insufficient to identify compensation. Show per-prompt overlap or qualify the explanation.

4. **CODE — `master_17_2.py:189–411,468–744,794–882`.** Four exercises precede the first output, nine the first actual copy. Ten minutes for `zeros_like` is implausible. The ablated norm is literally printed as `0.` and unchanged attention under value rotation is guaranteed. Combine the scaffolding, show copying by exercise two, and have learners implement the full controlled sweep. The surprising low-strength reversal (.867 versus 2.225 loss) deserves a visible prediction. Keep both deleted exercises deleted.

5. **TEXT/TEST — `tests.py:60–91,101–114,166–182`.** I passed median instead of mean for both prefix score and gain, sequence length instead of vocabulary size for logits, strict `>` for the leader threshold, and ignoring the late threshold. Add asymmetric examples, unequal dimensions, exact equality and a small late lead. Hardcoded head 2 passes the hook test but fails the excellent independent sweep oracle, which also rejects zeroing and all-position ablation.

## Quiz and optional polish

- `master_17_2.py:1620–1958` — All keys correct and comfortably separated. **b, c, CLEAN < OFF < FLAT < ROTATE, a, e**. Best constant earns 3/12 (25%). Random intervals and ranking average 5.4/18, perfect earns 18. Alphabetical ranking alone earns 5/6. Q5’s title gives away the direction. Neutralize it and use less suggestive ranking labels.
- `master_17_2.py:47,119,927` — Rename **Induction Heads from Hand-Built Circuits to Pythia**. Replace “Same score, different heads” with a question. `same_score_different_heads.png` communicates the payoff in seconds. Show L2H0 too, which ties L4H2 at 159 late despite negligible target attention.

**Checked:** diff, R9, original 1.2 ablation exercise, learner notebook before solutions, page, executed outputs and all four figures. Ran 13 focused tests, mutations, independent quiz calculations, CSV sensitivity checks and preservation audit (500 files passed). No edits. No fresh kernel or Pythia rerun because the specified cache was absent.