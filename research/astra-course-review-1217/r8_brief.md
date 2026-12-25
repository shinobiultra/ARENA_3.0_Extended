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
