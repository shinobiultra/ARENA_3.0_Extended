# 16.2 KernelSHAP and PartitionSHAP: review

**Merge after four small fixes. Score: 8/10.**

`M` = `infrastructure/chapters/chapter16_shapley_attribution_baselines/master_16_2.py`, `T` = the lesson's `tests.py`. Scripts and outputs: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l162/`.

## 1. Score
8/10 against 1.2 and 1.4.1. Part 2 is a real investigation: a heatmap, a hypothesis that half fits, a toy, a rule, an intervention. Every number on the page reproduced in my run (184 s, 2 CPU threads; all tests and the key check pass). It builds on 16.1 without repeating it. It loses points for spoiled predictions, a stretch that re-proves one theorem three times, and sentences resting on one seed or prompt.

## 2. Signature figures
- `triple_and_pair.png`: readable in ten seconds, but a "huh" more than a "woah": a theorem on a toy.
- `gpt2_boundary.png`: not ten seconds. It shows 64 signed changes, so the real shock (*Statue* goes from +0.61 to -1.24) isn't visible.
- Stronger, rendered: `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l162/alt_signature_statue.png`. It plots *Statue*'s credit as the boundary slides, with two controls on the same axes.

## 3. Findings, most serious first
1. **Predictions are given away (read; notebook JSON checked).** Five figures sit un-collapsed right under their "Make a prediction first", pre-filled in the exercises notebook: `M:867` (signature toy), `M:552`, `M:1185`, `M:2097`, `M:2238`. `M:730` and `M:1731` already use the dropdown.
2. **`compare_maps` cannot fail (ran).** `M:1105-1213`, rated top importance and 20-25 minutes, draws two identities. A version that removes nothing and hard-codes zeros passes `T:173`. The causal claim rests on one replacement word (`M:1261-1345`), which also halves the higher-order dividend mass, so "everything got calmer" isn't ruled out. A same-prompt test rules it out: neutralising the 64 states "Statue without Liberty" takes the three rows from 1.85/1.84/1.51 to 0.22/0.18/0.23, while a matched control leaves 1.65/1.64/1.50.
3. **The tests accept the mistake Part 4 teaches (ran).** `sampling_study` with equal row weights in both uniform recipes passes `T:341-372` (30% tolerance, `T:366`). On GPT-2 those lines then level off at 0.41.
4. **One seed, one prompt (ran).**
   - The single sample at `M:1914-1957` is a top-4% bad draw (0.75 against a median of 0.37). *Statue* overtakes *Liberty* in 10% of 300 seeds.
   - "On GPT-2, both do" (`M:2143`): over 10 prompts at 64 coalitions, partners alone remove between -1% and 49% of the error, kernel draws 22-48%.
   - "Less than a third, at any budget" (`M:2146`) fails on other seeds (35%) and prompts (up to 50%).
5. **A correct float32 `fit_credits` is rejected (ran).** `T:64` uses atol 1e-6, and float64 is named only in the hint (`M:1426`).
6. **"PartitionSHAP" is flat Owen values (ran).** `shap.PartitionExplainer` with a binary tree gives slightly different credits (largest gap 0.12, 44 calls instead of 60). Only the Bonus says so (`M:2835`).
7. **Part 4's "test we announced" is true by construction (read)** (`M:2198`).
8. **Minor (ran).** GPT-2's first guess on the Eiffel prompt is *London*, which Q5 doesn't say.

**Held up (ran).**
- The *Statue* pattern appears in 5 of 5 rewordings, and "known as" calms it like "called".
- At an equal 60 calls KernelSHAP beats the two phrases on 10 of 11 prompts.
- Samplers are compared fairly up to 128 coalitions.
- 20 other random streams gave no false rejections.

## 4. Quiz
- All five keys can be derived from the lesson, and none depends on a seed.
- Q2 gives 2 negative rows on two more rewordings (3 with "town", still c).
- Q5 is "smaller" for 8 of 8 landmarks without "of" in the name. Names containing "of" reach 1.66, as the lesson's explanation predicts.
- The best constant letter earns 3 of 9 interval points (33%).

## 5. Length
Keep it: it is far shorter than 1.2. I'd replace `compare_maps` with the neutralisation experiment and cut the 200-groupings check to one line.

## 6. Recommendation
**Required:**
1. Put the prediction figures in dropdowns.
2. Make `test_sampling_study` catch equal weights.
3. Reword the three sentences in finding 4.
4. Name float64 in the task text, or loosen the tolerance.

**Optional:**
- Swap `compare_maps` for the same-prompt test, and use the new figure.
- Add one sentence on shap's binary tree in Part 1.
- Link Part 4's pair result to 16.1's Q4.
- Say in Q5 that GPT-2 guesses *London*.
