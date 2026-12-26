# Fable 5.2 xhigh on 8.5 Causal Scrubbing (a00f9eed)

**8.5 Causal Scrubbing: 8.5/10. Merge after two small text fixes.** Paths are relative to the worktree; `master` = `infrastructure/chapters/chapter8_automated_circuits/master_8_5.py`.

**Ran (CPU):** oracle tests (35 passed, 28 s); 19 wrong solutions against `tests.py`, all caught (one-order preference, paste-trap donors, shared donors, pos-emb into values, key donors leaking into values, forgotten `b_O[1]`, unflipped Y ending, and so on); section 1 and 5 tie experiments on the real model, which reproduce the page exactly (+5.54, −4.68, find 0.66, 99%).
**Only read:** sections 2–4 and 6 scores, the quiz runs, the solutions-notebook outputs (they match the page, no errors), all 14 PNGs. Not checked: the 90 s GPU runtime claim; I did not reopen 1.2, only compared its length.

**Must-fix (text/test only, no results change)**
1. **`"unrelated"` donor contradicts solution and test.** `master:2523` (page `.md:2110`) says "the next prompt of the batch (the last one gets the first)", i.e. `roll(-1)`. The solution (`master:2549`) uses `tokens.roll(1, dims=0)` and `tests.py:423-424` uses `tokens[[2, 0, 1]]`, both the previous prompt. A text-literal implementation fails with "Wrong 'preference' for senders=['0.7'], side='k', donor='unrelated', distance 1", in the hardest exercise (25–35 min). Fix the sentence.
2. **Filler control is half the size the text claims.** `master:2372` says it "changes the message by about as much"; `master:2740` says it "moves two tokens just as well". Measured change in 0.4's output at B and C, relative to the message norm: swap 0.96, filler 0.53 (same after `W_K` of 1.4/1.10). The verdict stands (+5.53 against a full sign flip), but state the measured sizes.

**Recommended (changes one code cell and one PNG)**
3. Add a "0.4 swapped" row to the strip in section 5 (`master:2463-2468`, `tie_removals.png`). On the lesson's own example prompt, attention goes B 0.67 / C 0.17 → B 0.26 / C 0.58, and P(C) 0.0002% → 1.47%, with no token changed.

**(a) The plane.** Not the in-seconds aha. It needs two derived axes, a wedge, five labels (the star sits on the green square, with the gray dots underneath) and arrows; it is a good 128-set summary. The seconds-figure is the attention strip: `tie_example.png` already works, and the swapped row in point 3 is the same picture with zero tokens changed. For the lesson's nominal topic, the signature is `scrubbed_stripes.png` / `refined_stripes.png`, the 1.2 stripe fading and returning. The climax is currently path patching, not scrubbing.

**(b) Cuts.** At 23.4k words it is shorter than 1.2 (27.8k), so length alone is not out of line. I would cut:
- "The ruler moves too" (`master:2995-3089`): a 5×5 table for 0.537 → 0.505 with unchanged order. Keep one row and three sentences, or move to Bonus.
- "Why resample, rather than zero out?" (`master:964-1016`, `toy_ablations.png`): 1.000 against 1.004 does not show zero ablation misleading.
- In section 3, the "+ embed into the keys" hypothesis; the section itself ends on "ambiguous".
- The fresh-prompt table (`master:2198-2235`), down to one sentence.
- Two of the three "Try it yourself" cells.

Keep sections 1, 4, 5 and the quiz.

**(c) Carries or only needed?** Carries, as a causal mediator, for the keys:
- Removal gives a tie (+0.02).
- The swap flips 99% of sets with find unchanged.
- Swapping 0.7 into the keys does nothing.
- Swapping the other 12 senders keeps 0.86 (Q2, read only).
- My own run: applying the swap only at positions B and C gives identical numbers (0.66 / −0.34 / −4.68).

Limits, which the page mostly states: this holds for the keys only (at distance 1 the queries get it from 0.7, 0.55 against 0.31); 8% is unaccounted for; nothing shows how the message encodes X.

**Learner notes (optional)**
- Strong: the section 1 prediction table, the paste trap with a test that names it, remove-versus-swap, Q3 and Q5.
- "Refine the hypothesis" (`master:1999-2019`) lists the answer (`refined: q=[0,1,2], k=[1,2,3]`) in the task. The learner types nine given hypotheses, so the discovery is given away.
- Section 3 is four plumbing exercises (about 65 min) before the first transformer result; it is the slowest stretch.
- "Draw the plane" is about 25 lines of untested matplotlib; consider a helper for the styling and keep the three limit lines as the task.
- Section 1's measure has a hole (a model that copies "two after X" without using A) that is closed only in the Q4 reveal; point to it from the claims table (`master:3203`).
- Q2 can be read off `share_maps.png` (0.99 − 0.92), so it is recall rather than held-out.
- Nits: mutable default `{}` arguments (`master:2413`); "0.20 one back" (`master:1195`) against 0.21 in `layer0_offsets.png`.

Scripts and notes are in `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l85/` (`wrong.py`, `check.py`, `notes.txt`, `pytest.log`). Nothing in the worktree was edited.
