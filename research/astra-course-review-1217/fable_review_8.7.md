**8.7 review: 6/10 against the original ARENA bar. Merge after named fixes.**

Ran on CPU: the oracle tests (36 pass), 65 wrong solutions against `tests.py`, and the lesson's graphs for war 1732, plan 1645 and Tokyo, rebuilt with its own code (stored outputs reproduce to two decimals). Read only: the other eight prompts, Q6, the notebooks end to end. Line numbers are `master_8_7.py` unless named.

**Signature figure.** Not a ten-second read, and not yet a "woah". It draws 10 of 83/108 supernodes (`utils.py:116`), and diamonds at −4.6 and −7.3 stretch the axis so most arrows are stubs. `more_prompts` does read in ten seconds and is the better of the two, but it plots the number finding 1 undermines. Two stronger candidates, rendered in `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l87/alt_fig.png`:
- the own-world scatter with layer 0 in its own colour: replacement model on the diagonal, later layers near it, layer 0 flat at zero;
- one supernode, six bars: graph −2.73, free −0.72, attention frozen +2.19, LayerNorm frozen −4.05, both +0.03, replacement model −1.44.

**Findings, most serious first**

1. **Verified: the greater-than result is twelve layer-0 supernodes, mostly three.** Without layer 0, r on 1732 is 0.77 free and 0.78 frozen (shift 0.00 [−0.07, +0.05]); on plan 1645 it is 0.91 and 0.91, and dropping one supernode turns −0.40 into +0.08. Over all 83, 51% end nearer the prediction. The "MLP slopes" result is the same: at 2% with everything frozen, GPT-2's slope is 0.21 overall, 0.96 without layer 0 and 0.05 on layer 0 alone. So 1615, 1698, 1889–1891, 1978 and 2242 over-generalise; the Q5 reveal (2250) already knows. The five prompts share one template, so they are one replication. Tokyo holds up: +0.15 [+0.04, +0.41] without layer 0.
2. **Verified: a fourth error source is never measured, the ReLU floor.** The intro's −4.64 needs 185 of 539 kept features to go below zero. The replacement model itself, everything frozen, full removal, gives −2.31; a prediction clamped at r = −1 gives −2.32. About half of "thirteen times too large" (73) therefore happens inside the graph's own world. Line 1008 names the assumption; 1980 leaves it out.
3. **Verified: `tests.py` passes wrong solutions to the key exercises** (20 of 65 passed; no correct variant was rejected).
   - `predicted_effect`: one-hop propagation, reversed layer order, |adjacency| and dividing by the source's activation all pass, because the toy graph has two layers and equal activations (`tests.py:27–29`). One-hop gives −0.95 for the intro supernode.
   - `real_effect`: nothing tests a block LayerNorm (`tests.py:210`). Freezing only `ln_final` passes and gives 0.70 and 0.33 where the lesson prints 0.81 and 0.49.
   - `agreement_shift`: tolerance 0.01 on an interval 0.017 wide (`tests.py:263`), so a zero-width interval passes.
4. **Verified: the control ladder's last step is weaker than line 1977 says.** On 1732 a supernode beats its push-matched control in 51% of 71 pairs (median ratio 1.04, Wilcoxon p = 0.94). On Tokyo it is real: 65% of 94, median 1.58, p = 0.002. The matched control is overdosed: median 3.5×, up to 46×.
5. **Read: Part 1's bridge is wrong.** "Edge weights are in IG-like units … not what removing it would do" (420, 563), yet Part 3 uses an edge as exactly what removal does to its target. Part 1 repeats 8.2 and 8.4, and Parts 2–3 never use it.
6. **Read: Part 2 has no picture.** Supernodes stay anonymous (layer, position) buckets: the learner never sees what the graph says about greater-than. The "heart of the method" is given (605).

**Quiz.** The 6 of 14 is real (any number from −0.5 to −0.1 hits Q3 and Q4) but harmless: nobody answers five different quantities with one number. The real problems:
- Q6, the largest question, pays 5/6 for copying the 1732 order; the deciding pair flipped between prompts and nothing predicts it.
- Q4 can't be derived from the lesson, and Q4 and Q5 are keyed on correlations that three supernodes decide.
- Q3 is the best question (verified: −0.281).

**Required before merge**
- Reword 73, 1615, 1698, 1889–1891, 1977–1981 and 2242 around the layer-0 finding, and print a robust number (without layer 0, or Spearman) beside each r.
- Add the replacement model at full removal, or clamp the prediction.
- Three test fixes: a three-layer toy with unequal activations and a negative edge on a tested path; a layer-0 set with `freeze=("hook_scale",)`; a wider reference interval.
- Fix 420 and 563.

**Optional**
- A new signature as above; if `more_prompts` stays, draw each prompt with and without layer 0.
- Shorten Part 1; give Part 2 a picture and feature labels.
- Reweight Q6, replace Q4, and cap the control's dose.

Nothing in the worktree was edited or committed. Graph builds ran 5 to 15 minutes each (machine at load 80), over the one-minute guide. Notes are in `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l87/`; another agent overwrote my 65-variant script in the shared folder.
