# Fable 5.2 xhigh on the rebuilt 7.6 Automated Interpretability Agents (127229db)

**7.6 Automated Interpretability Agents: 6.5/10. Merge after the named text/quiz fixes; one extra GPU run is strongly advised.**

**Ran (CPU only):** `tests/test_lesson_7_6_agents_oracles.py` (76 passed); 19 wrong solutions of my own against `tests.py`; the planted-unit table and quiz Q1/Q2 recomputed over every tie-break. Scripts: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l76b/wrong.py` and `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l76b/q2.py`.
**Only read:** page, utils, tests, all six PNGs, the executed outputs in the solutions notebook. Nothing involving Qwen or GPT-2 was rerun. 1.2 was judged from memory, not re-read.

Lines below are in `infrastructure/chapters/chapter7_activation_to_language/master_7_6.py`.

**Must fix, text/quiz only**
1. **Q2's moral is false in its own toy (2403–2408, 2558).** The reveal says planning in advance gives up what updating buys. A fixed batch of four (red octagon, red square, orange circle, green circle) identifies 9 of 9. The keyed "2 of 9" comes from an 8-way tie for places 2–4: over the 56 tie-breaks the batch identifies 1 to 7 units, and 36 give 6 or 7. What fails is ranking probes one at a time (redundancy), not the lack of updates. Rewrite the reveal and the "what this quiz tested" line, or replace the question.
2. **Q1's key depends on tie order (2225, 2395).** With `any thing`, last-of-tied gives 1 (b) and first gives 2 (c). With `warm thing` it is 2 under any tie-break.
3. **Overclaim on edits (1846, 1849–1850).** "To say what happens when a sentence is changed, run experiments": on edit sentences (53% of the test) the means are 0.245 for one excerpt against 0.230 (Qwen, repaired), 0.223 (random) and 0.227 (controller), with no interval printed. Qwen's shuffled answers score 0.221, better than its real ones. The gain from experiments is on unrelated sentences (0.107 to about 0.07). Report the shuffle control per kind, as the lesson itself advises.
4. **868:** "as quick on narrow units" understates it. Confirming is faster on three units (red circle 2 vs 3; warm circle and any circle 3 vs 4). The controller wins on the worst case (4 vs 10).
5. **2134–2140:** all eight printed explanations from the lesson's prompt have the form 'the word "X" …', like both solved examples (1990). That includes the US-states latent 6699 ("the word "Alabama""), where [7.2]'s explainer says "names of states". So the source comparison is limited by the output template, and [7.2]'s win is not evidence about "format of the evidence". Say so, and drop the "earlier try with 16 test sentences" sentence (2136).

**Must fix, changes code cells/results (GPU)**
6. Add a solved example with a category answer to `explanation_messages` (1990) and rescore; as it stands the explanation table is close to a floor effect.
7. **1552:** the menu-position confound is admitted but untested. One more `run_on_grids` with the unrelated context moved up the menu, or a refusal message listing untried contexts, would settle it.

**Tests:** strong; 16 of 19 wrong variants caught. The three that pass are harmless in the lesson's 0/1 use: absolute error in `hypothesis_weights`, `m(1-m)` in `probe_disagreement`, `fired[0]` for cell 0 in `held_out_error`.

**Optional**
- 1715: say the test grid also contains the strongest excerpt's context and word.
- The controller's first pick in "Try it yourself" is excerpt 2 (B2); one line mapping "other excerpts = orange octagon" would prevent confusion.
- Specs are step-by-step recipes; the learner designs no experiment until 2151.

**(a) Aha.** "Top excerpts all say yes; one edit splits 59 look-alikes into 17/5/37." `one_edit.png` carries it in seconds. But it is the aha of edits, not of agents. In `agent_repair.png` the eye follows orange turning black (the repair), while the point is blue versus green, which needs the legend. Better: one fingerprint grid (11476, the intro latent) with Qwen's six calls and the controller's six marked, so Qwen's dots sit in the empty bottom row and the structure is above them.

**(b) Null ending.** Well supported at the reader level: paired interval, the 6-replies variant, and the random-last-row control that explains it. Not supported at the explanation level: unrepaired Qwen's explanations are never scored (2037), and point 5 applies. It is not satisfying. The diagnosis ("looks in one row") points to an obvious second repair that is never run, and nothing an LLM does in the lesson pays off, so it reads as "agents don't work" from one 1.7B model. It needs one payoff: item 7 as a second repair, or a split of the Part 4 scores by Part 1's groups. I expect Qwen's last-row evidence to be near-best for the 17 "word is enough" latents and useless for the 37; this is unverified.

**(c) Cut.**
- `build_agent_messages` and `label_calls` as exercises (give them).
- The unrepaired "Qwen" and "(6 replies)" rows.
- The explanation-score block down to three comparisons: own vs another latent's, controller vs excerpts, [7.2] vs excerpts.
