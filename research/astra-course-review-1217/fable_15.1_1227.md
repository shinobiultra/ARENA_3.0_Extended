# Fable's review of 15.1, 27 Dec, commit ec75709ab

## 15.1 LoRA and DoRA from Scratch: 8/10, merge after named small fixes

**Ran:** all 16 lesson tests on the reference solutions (pass, CPU) and 31 wrong solutions (30 caught). **Only read:** the whole notebook with dropdowns and quiz key, all 8 PNGs, anchors in the master. No GPU, so I reproduced no training number. I did not re-open 1.2; the comparison is from memory.

### Must-fix, text only
1. **Kept-aside 24–59% compares unlike things** (`master_15_1.py:2274-2275`). The 4-pair rows leave embeddings, norms and biases pretrained; the denominator is the full fine-tune, which moved them. So "part of what carries over sits in the weaker pairs" is not shown on this split. The "new words" curve does support it, matrices only: 0.77 vs 0.87, about 78% of the gain. Cite that, or add a row (point 4).
2. **"Lengths only" ends below the frozen model (0.33 vs 0.57) and the answer blames step size** (`:1228`). Too small a step should leave it near 0.57. With lengths moved only ±15%, something hurt; the learner is not told what.
3. **The DoRA motivation never names Adam** (`:1169`). "A step large for one is tiny for the other" only holds because AdamW's step is about lr whatever the gradient.

### Must-fix, changes code cells or results
4. **Add "all 768 pairs, matrices only" to the last check** (`:2232`); `strongest` keeps only 16 pairs, so it needs the tuned matrices.
5. **Sufficiency test missing in `MUTED`** (`:2082`): the adapter active only at "Sentiment:". The lesson says the input there is token plus position (`:2118`), so the adapter adds a review-independent vector at the prompt suffix. If suffix-only scores about 0.9, "we can't name it" (`:2295`) under-claims, and a 768-number constant vector there is the missing strongest simple baseline.

### Your four questions
1. **Figure.** The one to show a friend is `average.png`: the trained adapter stares at "Sent", while an untrained difference of means lights up "not". It arrives at cell 101 of 137. `truncation.png` is the signature result but a line plot, at cell 74, after about 140 minutes of exercises. 1.2's stripe comes earlier and needs no axes. §5 depends only on §1, so a provided read-heatmap could close §1 as a teaser.
2. **Honesty.** Yes, exemplary: scored once, stated in the answer, the claims table and the summary. The aha survives in narrowed form (thin for trained negators) and gains a second one (thin is not readable). Only point 1 overreaches.
3. **DoRA.** Half trick. The lesson predicts the scale problem and prints how far lengths moved (±15% vs −0.05 to 2.0), which is good. But 100x is one hand-picked value, with no 10x and no sweep for directions. At 100x, 5.6% of lengths flip sign and many sit near zero, so it is a per-output gate, not "volume". A score-against-lr curve for both halves would make it a result.
4. **Quiz, answered blind:** e, a, `C < A = B`, c, c, scoring 10/14 (Q4 wrong, Q3 one pair wrong). Best constant letter earns 3/11 interval points, so R7 holds.
   - Q1 and Q5 are answerable from the quiz preamble plus general reasoning; Q2 from general knowledge.
   - Q3's A-versus-B order needs the lesson's feel for place.
   - Q4 is the best question, but the lesson says it leaves that open, so it is a real prediction, not recall.
   - Nothing tests §3 (lengths), §5 (muting) or intruders. Point 5's suffix-only run would make a good question.

### Optional
- `test_train_adapter` passes a loop that draws batches from the global RNG instead of the required generator (`:488`).
- Two full fine-tunes agree at cosine 1.00/0.98 (`:1679`); a full fine-tune on shuffled labels would show whether the top pair is task or prompt format.
- Full fine-tuning gets one learning rate, though §3's moral is to check the step size.
- The pairs score punishes any common shift of both twins, which is why the shuffled control and Q3's `q_proj` land far below 0.57. Say so once.
