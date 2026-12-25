# R8 rework brief (2026-12-25)

You rework ONE existing lesson of ARENA 3.0 Extended so that it reaches the bar of the original ARENA. SCRATCH = /tmp/claude-1000/s/957641413052/scratchpad.
Your prompt gives the section number, ticket, worktree and branch (cut from origin/integration/extension e8ecbc26).

Read first:
1. SCRATCH/worker_brief_v4.md, all of it; the "Update 2026-12-25" at its end wins over anything earlier.
2. SCRATCH/review_<section>.md (independent review, 6/10) and SCRATCH/verified_<section>.md (which findings we confirmed against the code).
3. infrastructure/extension/AUTHORING.md, then the lesson's master, utils, tests and oracle test.
4. For the bar itself: one original lesson, chapter1_transformer_interp 1.2 (induction heads). Notice the order: the learner sees a pattern, writes the detector, then intervenes to try to break the explanation.

Goal: the learner discovers something surprising with their own code, predicts it first, and then tries to falsify it. Rebuild the signature figure to the review's proposal, or a better one if your pilot finds it (say why). Fix every confirmed defect.

Findings that came back in every outside re-review today. Check your lesson for each of them before you hand it over:
- Exercise tests accept materially wrong solutions. For each exercise, write 3 to 5 plausible wrong versions (ignored argument, detached gradient, wrong axis, only the first item, constant output, wrong sign or scale), confirm which ones the tests accept, and add checks that reject them, with a regression test in the oracle file. Correct alternative solutions must still pass.
- The signature test can be solved by a shortcut (one frame, one token, a brightness or length statistic). Build the cheapest cheater you can think of and report its score.
- The page claims a mechanism that the experiment doesn't isolate ("unused", "entirely", "has no effect"). Run the missing intervention or narrow the wording. A null result needs an interval, and equal averages don't show equal behaviour per example.
- Selection and evaluation share data, or bootstrap units aren't independent.
- The objectives, a heading, an expected-output box, the bonus section or importing solutions.py gives away a prediction or quiz answer.
- Suggested "try it yourself" edits crash.

Working order: pilot the signature (CPU if possible), look at the picture yourself, then tests first (TDD), then code and prose, then one `--execute` run, prose from its outputs, and a second fresh run for the quiz key.
The GPU queue has about eight jobs, so keep GPU use to those runs plus at most one short probe, and do everything else on CPU with at most 4 threads.
Commit in small steps. Keep commands short: split independent checks and run them side by side (at most 2 processes).
TIMEBOX: 2026-12-26 05:00 JST (21:00 local). Don't spawn subagents.

Finish with a clean committed branch and no queued jobs. Report in at most 300 words: what the learner sees in the signature figure, the numbers, the cheater's score, quiz keys on both runs with the best constant letter's share, wall time and peak GPU memory, each check with its result, and anything not done or uncertain. Do not push, open PRs, or comment on GitHub.

## Original-ARENA checklist (added 2026-12-25, from an independent comparison of four originals with five of ours)
Full comparison with measurements: SCRATCH/fable_notes/original_bar.md. In short: the originals give 0 result numbers in their introductions, let the learner look at raw data and ask "What do you notice?" before any detector, and hand the learner real builds (median solution 26 lines against our 11). Apply what fits your lesson; keep our matched controls, committed predictions, tests and honest nulls.
1. No prediction's answer appears earlier on the page: not in the introduction, objectives, titles or headings. Open with a prompt and the question as rival outcomes. (This overrides "two or three surprising numbers" whenever a later prediction asks for such a number.)
2. The phenomenon shows up on the real model within the first two exercises.
3. At most three exercises or about 1,000 words between outputs the learner produces.
4. One raw instance and a visible "What do you notice?" before each summary statistic.
5. Each part has a learner-made figure followed by a visible question with an "Answer" dropdown.
6. Neither the prose above an exercise nor its hint contains the solution line.
7. At least one exercise where the learner writes the comparison and its control (25+ lines). The method being taught is never hidden behind `utils.`.
8. One exercise without code: a derivation, or two rival hypotheses and a test that separates them.
9. Each part opens with the question the last result left open. The last part pairs each claim with the experiment behind it.
10. Controls, prediction placement and tests are all still there.
Added after two independent reviews of 16.1, the first lesson built to this checklist:
11. No statistic or control has an outcome fixed by construction (16.1 counted "wrong sign" over four negative and four positive effects, so every possible answer scored 4 of 8). Ask what a random answer and a constant answer would score.
12. A toy lesson shows the effect once on a trained model, or names the place in the course that does.
13. Savings are counted in model calls, not in loops or orderings.
14. Score each quiz question for two lazy strategies: "nothing changes" and the misconception it targets. Neither should earn more than about a third of the points.
15. Each home-made term gets the literature's name once.
About item 7: write a real comparison; don't pad it to 25 lines with bookkeeping. About item 5: the learner writes the plotting code for the figure that matters most; the others may come from utils.
