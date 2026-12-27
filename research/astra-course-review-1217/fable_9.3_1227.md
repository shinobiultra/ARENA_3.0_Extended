# Fable 5.2 xhigh on 9.3, 27 Dec, commit 0038e2989

**7.5/10. Merge after small text fixes.** Sound, honest and well tested; the headline result is cleaner than it is informative.

Lines refer to `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-9.3/infrastructure/chapters/chapter9_alignment_interpretability/master_9_3.py`.

**Must-fix, text only**
1. **:2316, Q2 reveal, "the place decides".** The lesson's own bars contradict it. From second-last place, line 5 takes 46% and the moved closing line 1%; in last place a calculation takes 98%, a statement 53%. The reveal's model predicts interval c; the key is a. It is place and form.
2. **:1339, :929.** Every reader except `checks_everything` and `guesses` predicts the dark cells: the kept line i+1 restates the right subtotal, and no step needs an earlier line. That caveat is only at :2540. The evidence is on the diagonal.
3. **:1724, :1743, "It doesn't work one out".** It can't, in one forward pass: four lines as plain text give 15% (:1909). Resolve the detour warned of at :1554 (none seen: 98% right).
4. **:1218-1221, "back to the story"** is unsupported: `8 + 8` still stands on the edited line. The answer also sits outside a dropdown.
5. **:1502, :1741.** "Depends on the stories" isn't shown: 53/58/67% don't differ (χ² p = .16). "The closing line wins more often" rests on one bar (60 vs 34).
6. **:2057, :2095.** State the hint's net effect: 19% vs 8% with the full chain; 22 vs 8 of 96 at five lines (p = .009).

Nits: :619 `checks_everything` never checks, and intro outcome 3 (:62) has no program; :2525 arXiv 2607.00415 unverified.

**Code cells (new GPU run), optional**
- Stories with one look-back step ("gets back what she gave away in step 2"), so the map has one known off-diagonal cell.
- :1680: add the plain four-line row beside the cuts.

**(a)** Half of it. The diagonal can fail and is controlled: `works_alone` predicts 0 there, `exact_share` gives 99.8% against 0.4% for `guesses`, and ×10/×100 edits drop to 78/62%. Lines are generated freely, so forcing doesn't produce it. The zeros beside it are nearly by construction, and no control in the lesson rules that out; the look-back story would.

**(b)** Yes for "the answer reads the last two lines and nothing else". Either cut leaves 99%, both give chance (12/9/15/64, identical in all three panels, so nothing leaks), cutting one of two disagreeing lines hands 96-99% to the other, and lines 1-4 move at most 4 points. No for which line wins: explanation C ("whichever pulls harder") can't fail.

**(c)** The text never says anything was expected. .53 is reported honestly and reframed as "both feed the answer", subject to points 1 and 5. .19 stands in a table without comment: beyond the letter itself, the hint beats a complete chain in about one story in nine. Part 4 earns its place through the placebo, the one control that changes a conclusion, and the claims table, not through a Turpin effect. It should say so.

**(d)** `cot_two_maps.png`. It reads in five seconds but only confirms: every cell is 1.00 or 0.00, and the exercise before it derives it. My surprises were both-cut = guess, pens 72% and the printer tag's 53%. Better: the look-back map, or the left cuts panel alone (sees both 1.00, one .99, neither .12).

**(e)** `tug_of_war` (:1402, 15-20 min, importance 5). The text fixes every choice, and `answer_shares` (:1673) then repeats the count. Put the no-code exercise (:1513) first. Runner-up: `exact_share` (:942).

**Ran (CPU):** 16 wrong solutions against `tests.py`, all caught; 81 focused tests pass; quiz scorer (mine 9/16; best constant letter 4/13, R7 holds); significance checks. **Read only:** the notebook, all seven PNGs, `tests.py`, `utils.py` in part. No model run, no preservation audit.
