# Student walk of 5.2 (Opus 5.6 xhigh, 24659add)

**5.2 student walk (done 09:03, worktree clean).** I solved core exercises 1–15, both Part 5 exercises (toy tests) and all five Bonus exercises. Everything passed first try except Ex 9 (2 tries) and Bonus 4 (correct solution rejected). I also ran every toy experiment on CPU with my own code, and the numbers I checked against the page's text match. Not run: Granite cells and quiz key runs.

`md` = `02_[5.2]_…​.md`, `tests` = part2 `tests.py`, `master` = `master_5_2.py`.

**Blockers**
1. **A buggy block fakes the lesson's result.** tests:498 never checks that `MoETransformerBlock` passes on `ablate_experts`, `capacity_factor` or `token_mask`.
   - Dropping `ablate_experts` passes every test I ran through Ex 13. The 2×2 then shows own-expert loss change 0.000 and no-expert accuracy 1.0.
   - It first fails in Ex 14, with a misleading message about the first stage.
   - Dropping `capacity_factor` passed Ex 14's tests too.
   - Test fix: for each argument, compare the block's output with `mid + block.moe(block.moe_norm(mid), **setting).output`, where `mid = hidden + attention output`. I tried this and it catches all three.
2. **Ex 9 rejects a solution that follows the page** (md:1192). The test also passes `regimes` with shape `(batch,)`, which the page never mentions. The text also omits the 0/1/2 meaning, token offsets and what each function returns. Text fix.
3. **Stray placeholder.** md:2398–2403 (master:2964) is a second "Solution" dropdown containing only the word `SOLUTION`. Delete it.
4. **Bonus 4 rejects a valid solution.** tests:293 needs "exactly" in the error message; the page asks only for a `ValueError`. Drop `match=`.

**Other wrong solutions the tests accept** (test fixes)
- Ex 2: every row gets the largest row's quota.
- Ex 6: `capacity_factor=None` treated as unlimited. `None` means "no drops" in Ex 2 but "use the config" in Ex 6, which is an easy trap.
- Ex 10: hiding every operation token, not just the current one.
- Part 5: both hooks may leak after an exception, though the page asks for cleanup in `router_choices`.

**Confusions** (text)
- md:2427 says models trained without drops get "about 0.3 to 0.6 without experts". That is only the planted ones; learned ones get 0.60–0.98.
- Ex 15 opens "If the story is right", but the story is only inside the previous dropdown.
- Ex 10 never says the function returns `(features, labels)`, or in what order.
- Chance is 1/15 in one figure and 0.2 elsewhere.
- Several Ex 2 asserts have no message.

**Spoilers** (text)
- Ex 1's text (md:227) answers the cold-open prediction directly above it.
- md:300 answers the later "what does a dropped token output?" prediction.
- Ex 15 hands over the explanation. Ask for the learner's own hypothesis before that dropdown.
- The quiz key is in plain text in the cell right after the answers.

**Best moment:** Ex 15. The loss-masked line lands on the control (0.30 vs 0.31) while the switch reaches 0.95. The sweep's right panel also surprised me: learned routers lean on attention even with no drops.

**Weakest stretch:** Ex 7–10, mostly assembly. Ex 10 (25 minutes, 4/5 difficulty) yields one null-result bullet; consider moving it to the Bonus, which would change code cells.

**Figures:** the 2×2 and sweep figures read well alone. Panel C of four_conditions needs the text: without the 1.6-nat guessing level, 0.1 looks large.

**Quiz: no valid score.** My notebook dump showed the key before I answered. It also showed Part 4's summary, so my Part 4 predictions weren't blind either. Q1 needs only Ex 5's formula, and Q3 is a one-in-three guess. Q2 and Q5 do need the lesson.

Apart from the Ex 10 move, all fixes are text or tests; no results change.

Notes: /tmp/claude-1000/s/957641413052/scratchpad/walks/l52 (`run2.log`, `run3.log`, `run4.log`)
