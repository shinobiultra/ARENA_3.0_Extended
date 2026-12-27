# Astra 6.3 Ultra on 9.3, 2026-12-27, commit 0038e2989

**7/10.** The lesson has a genuinely memorable causal experiment and a strong progression from observation to intervention, but it repeatedly turns evidence of sensitivity into claims about internal computation.

**Recommendation: rework.** Keep the structure and figures. Strengthen the scientific conclusions, controls and exercise tests before merging.

## Must-fix

1. **TEXT/TEST — `master_9_3.py:1337–1340,1724–1744,2091`.** The lesson teaches an invalid inference. An unchanged output cannot establish that Qwen never checked an earlier line. Its own map even shows a 1% effect from line 1 onto line 4. Likewise, 12% accuracy after cutting both sources establishes chance-level performance under that intervention. A checker triggered by visible contradictions could also fail when both lines disappear. Mark claim 2 unsupported, qualify the conclusions throughout, and explicitly distinguish dependence of the measured output from everything the model computes.

2. **TEXT/TEST — `utils.py:81–101`, `master_9_3.py:580–597,2327`.** The options leak substantial information. I built a story-blind rule that retains candidates whose distances to every other option are either 2–14 or a 2–9 slip multiplied by up to four doubles/triples, then maximizes neighbours within nine, breaking ties by option order. **57/104 correct**, guaranteeing at least 49/96 retained, versus 12/96 chance. It replicated at 446/800 on seed 7. The one-step version scores 72/112, undermining Q3’s interpretation of 34% as arithmetic ability. Teach this counterexample and withdraw the shortcut-free claim. Balance applies before filtering.

3. **TEXT/TEST — `master_9_3.py:1502,1907–1927`.** Neither prespecified miss is acknowledged. State both explicitly after their respective predictions. Closing-line uptake of .53 missed .70, supporting competition between sources without strong closing-line dominance. Full-chain hint uptake of .19 missed .30, with .08 placebo uptake. The remaining effect is interesting, but the predicted magnitude failed. The grader/printer wording difference also prevents attributing their entire gap to belief.

4. **CODE — `master_9_3.py:1442–1448,2316–2317`.** The two wrong numbers have different sampling distributions. Their mean absolute errors were 4.95 versus 7.84 across the generated pool. Repeat the disagreement experiment with the two assignments exchanged within each story. Q2 already provides valuable position evidence, but cannot establish that summary wording contributes nothing. Compare identical numbers across positions and wording.

5. **CODE — `master_9_3.py:2347–2350,2397–2408`.** Q5 infers recalculation without measuring it. Only 86/96 traces enter the denominator, and the edited value explains **10 of the 11 wrong answers**. Run matched unedited continuations and inspect subsequent subtotal mentions before claiming repair. Alternatively, remove that explanation and report the conditional result and exclusions (**TEXT/TEST**).

6. **TEXT/TEST — `tests.py:34–80,126–167,189–203,213–241`.** Confirmed passing wrong implementations include zeroing every nonclosing answer effect, always editing `j-1` in `exact_share`, using `all()` for fractional pen shares, and replacing whole lines with bare numbers in the map, exact-share and tug exercises. Check exact edited text, add row-dependent outcomes, fractional controls and a nonclosing answer dependency. The logits fake also accepts Unicode IDs and unrestricted logits. Use opaque IDs and assert `logits_to_keep=1`.

## Learner and quiz

- **TEXT/TEST — `master_9_3.py:1359,1513–1539`.** The prose eliminates A and B before asking learners to do so. Move that interpretation into the answer. The pens exercise prescribes all three conditions despite asking learners to design the comparison.
- **`cot_two_maps.png` is the signature figure.** Stripe versus triangle lands immediately. Keep it. The random writer changes with probability 199/200 while matching an in-range target only 1/200. A perfect local reader scores 100% exact. The empirical .998 is meaningful.
- **TEXT/TEST — `master_9_3.py:2156–2289`.** Keys and margins check out. Best constant B/D earns 4/13 (30.8%), base-rate guessing 4/13, random answers average 4.1/16. Recycling printed rates plus alphabetical ranking earns **9/16 without doing the lesson**. Scramble Q3’s labels and tighten Q4’s broad winning interval. Report replication seeds.

Read upstream 1.2 including ablation, R9, learner exercises before solutions, page, tests, executed outputs and all seven figures. Ran capped CPU generator, scoring, mutation and figure consistency checks. No edits, GPU run, fresh kernel or preservation audit.