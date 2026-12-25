# Worker brief v4 (ARENA 3.0 Extended lesson builds, 2026-12-17)

You implement ONE GitHub ticket of the ARENA 3.0 Extended course (repo `shinobiultra/ARENA_3.0_Extended`).
Your prompt names the ticket and your worktree/branch. Base branch: `integration/extension`.
SCRATCH = `/tmp/claude-1000/s/957641413052/scratchpad`.

Read, in order:
1. The ticket: `gh issue view <N> --comments`. Its "Plan" names the draft lesson plan comment; read it
   (`gh api repos/shinobiultra/ARENA_3.0_Extended/issues/comments/<id> -q .body`) and take every recommended answer
   for your section (see the draft's "Questions").
2. `AGENTS.md` and `infrastructure/extension/AUTHORING.md`: Taste bar, Held-out Quiz rules, `quiz.score()`,
   master-file mechanics, "Retired machinery: never".
3. Exemplars on your branch: recently rebuilt masters under `infrastructure/chapters/` (e.g. 12.1, 12.2, 12.4,
   12.5, 13.1, 15.1–15.4, 16.1, 17.1), and original ARENA 0.1 / 1.2 for voice.

## The bar ("aha" figure)
Each lesson needs one signature figure, made by the learner's own code, that makes a mechanism visible and is a
little surprising (like the induction-head off-diagonal stripe in ARENA 1.2). Put a "Make a prediction first:"
just before it, controls on the same axes, and a sentence saying what the learner should see. Honest null results
count; frame them so the surprise is visible. Your report says what the learner should see in it.

## Rules
- Work only in your worktree, on your branch. First confirm `git merge-base --is-ancestor integration/extension HEAD`.
- Use the Skill tool with `tdd`: failing test first. Lesson tests take the learner's function and include at least
  one deliberately wrong variant that must fail.
- Python: `.venv/bin/python` (symlink to the main venv; never `uv sync`/`uv lock`, never edit `uv.lock`).
- Build: `.venv/bin/python infrastructure/extension/build.py <section>` (markdown-only edits keep outputs when code
  cells are unchanged); `... build.py <section> --execute` = the fresh-kernel run (30-minute limit, default
  settings: never set CUDA_VISIBLE_DEVICES or thread caps for it). Focused tests:
  `.venv/bin/python infrastructure/extension/focused_tests.py <section>`. Preservation:
  `.venv/bin/python scripts/audit_original_arena_preservation.py`. Config: `infrastructure/extension/sync_config.py`,
  then `scripts/build_merged_config.py --write` and `--check`; `infrastructure/extension/route.py --write`.
- GPU: wrap EVERY GPU command (fresh-kernel runs, model downloads/inference) in
  `flock /run/user/1000/arena-gpu.lock <command>` (shared with other sessions) and check free memory with
  `nvidia-smi` first; another project sometimes uses 8–14 GB without the lock. Record wall time and peak GPU memory.
- Disk is tight (~70 GB free): check `df -h /` and the HF cache before downloads; keep >= 30 GB free.
- Never edit upstream ARENA files (chapters 0–4 originals). Extension files are freely editable.
- No status, provenance, IDs, receipts or maintainer text on learner pages. Every number a page quotes comes from
  the executed solutions notebook. Don't mention shared GPUs on the page.
- Stay in scope; anything else is a "finding" in your report.
- CPU hygiene: CPU-side commands (probes, pytest, builds without --execute) run with
  `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TORCH_NUM_THREADS=8` and `MPLBACKEND=Agg`.
- No-minified audit: after your last build run `.venv/bin/python SCRATCH/rewrap_master.py <master.py>`, break code
  lines over 240 chars inside brackets, rebuild, and check `scripts/audit_no_minified_files.py | grep -E "<your section number>|<your exercises dir>"`
  is empty (lesson pages live under instructions/pages, so grep the section number too).
- The page's `**Prerequisites:**` line names exactly the syllabus `prerequisites:`; a core lesson can't require an
  optional one; see-also links go in a separate paragraph. If you retitle/move files: fix README links,
  `route.py --write`, and run tests/test_repo_links.py, test_study_route.py, test_prerequisite_lines.py,
  test_extension_home_routes.py, test_extension_page_links.py and tests/mastery. Remove stale page_links.py entries
  for links your rebuilt page no longer has.
- Commit in small steps; messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Do NOT push, open PRs, comment on or close issues, or spawn subagents.
- Before reporting: `git merge --no-ff integration/extension` into your branch, re-run what it touches, clean tree.
- Quiz layout (adopted 2026-12-15, enforced by tests/test_quiz_layout.py): the `Quiz({...})` key and `quiz.score`
  sit in their own cell after a one-line reveal boundary, below the answer cell; `quiz.score` prints the one-letter
  baseline; every interval quiz says an interval includes its lower edge. Spread keys across a–e (see R7 below). No held-out
  question may be answered anywhere on the page before it is asked.
  R7 (2026-12-17): only the right interval earns points; the best constant letter must earn <= 35% of interval
  points (`tests/test_quiz_calibration.py`); place edges from your key runs so keys spread across a-e. Fit transforms and pick hyperparameters on
  train/dev data only, never on test.
- Key robustness: confirm the quiz key on at least two fresh runs and keep every interval edge and ranking gap
  several times the run-to-run spread; report both runs' values.
- Commit the solutions notebook exactly as `build.py --execute` (or a markdown-only `build.py` rebuild) writes it:
  never edit a notebook by hand; check it keeps its printed outputs.
- Time box: stop by TIMEBOX JST (`TZ=Asia/Tokyo date`), or on a wrap-up message: stop at a
  clean point: commit WIP ("WIP <section>: ..."), write SCRATCH/notes/<ticket>.md (done / left in plan order /
  decisions), kill your processes, report.

## Learning value first (user, 2026-12-17)
The aha effect and what the learner learns come first; reuse, disk space and download size come last. A bigger
model, new download or richer dataset is right whenever it makes the result more striking (pin `revision=`, keep
>= 30 GB free; the 30-min / 24-GB run limits stay). An independent Astra (Codex) review reads every lesson before
merge. Its review of 13.4-13.6 found these patterns; build against them:
- Design the discovery first: an observable pattern, a learner-written detector, then an intervention that could
  falsify the interpretation (as 1.2 does with induction patterns, scores and ablation).
- Before trusting a signature metric, construct a counterexample it would wrongly reward (e.g. a CLIP margin that
  rises because the picture collapsed; a union IoU invariant to swapping labels; "blue pixels anywhere"). Fix the
  metric or add the control that catches it. Controls are matched (same norm or dose, same population).
- Report paired uncertainty for the comparison the page claims (bootstrap the difference), not overlapping
  marginal intervals.
- Predictions carry information: no answer leaked before its question (opener, examples, printed results), no
  interval that accepts the unchanged baseline when the question asks about a change, same-letter strategy well
  below half the points.
- Spend the compute budget on better evaluation (independent held-out images, stronger controls) before adding
  exercises. Selection (best block, features, edges) and final reporting use different data.
- Exercise stubs must reach the learner live: no bare `#` line inside a `# EXERCISE` block (use an empty line);
  `tests/test_exercise_stubs_uncommented.py` must pass.

## Report (final message, <= ~300 words)
Commits; checks with results (fresh-kernel run: wall time, peak GPU, device; focused tests; audits; other tests);
numbers the page quotes (opener, quiz key); what the learner should see in the aha figure; deviations and why;
findings; anything not done.

## Update 2026-12-25 (read this last; it wins over anything above)
- The main checkout `/home/bitwise/Documents/ARENA_3.0_Extended` is on `codex/arena-research-pilots` and another agent
  (Codex, coordination issue #413) is editing it live. Never edit, build, checkout, commit or run git merges there. Use
  only your own worktree; its `.venv` symlink is fine to read. Never touch `research_track/`, `mastery_hub/read.py`,
  `mastery_hub/research.py`, or any `codex/*` branch.
- "Merge integration/extension" means `origin/integration/extension` (the local branch may be stale).
- Commit trailer: use the attribution your own system reminder gives; if it gives none, use
  `Co-Authored-By: Claude <noreply@anthropic.com>`.
- The scratchpad was wiped by a reboot: earlier run scripts, logs, probe outputs and run worktrees are gone. Reviews are at
  SCRATCH/review_406.md, review_407.md, review_408.md; `SCRATCH/rewrap_master.py` is back. Commit work often; the
  scratchpad is not durable.
- GPU: healthy again (175 W, 1792 MHz). Check once per run with
  `nvidia-smi --query-gpu=clocks.sm,power.draw,clocks_event_reasons.active --format=csv`; if it sits near 180 MHz under load,
  stop and report instead of retrying. Several builders share the lock: never hold it for more than about 30 minutes, take it
  once per command rather than for a chain of runs, and never leave a queued `flock` job behind when you finish.
- Speed: keep probe and check scripts to about a minute unless reliability needs longer; split independent test files into
  parts that run at the same time (thread caps: 8 per process, at most 2 processes at once). Still run every check.
- 30 GB of free disk is the floor (242 GB free now).
- The user is away, so a permission prompt stops you for hours. Keep reads and writes inside your worktree and SCRATCH. Read
  long files in ranges of about 250 lines, so the output isn't saved to a file outside those folders. If something still
  needs approval, skip it, go on with the rest, and name it in your report.
- Artifact limits other teams check on the combined branch: no code or page line over 240 characters, every notebook under 5 MiB
  (use a reasonable figure dpi), the figures the page links exist, and no fill-in markers left anywhere. Regenerate the study
  guide with `route.py --write`. If your quiz's one-letter share is now at or below 35%, remove the lesson from
  `NOT_YET_RECALIBRATED`.
- CPU load is above 30 on 24 cores: cap CPU probes and pytest at 4 threads. The GPU queue is long (about 10 jobs), so prototype on
  CPU or in one short GPU probe that answers several questions, and do the writing and tests while you wait.
- Second GPU lane (17:20 CET): jobs that peak at 6 GB or less and take 20 minutes or less run with `SCRATCH/gpu_small.sh <command>` (no flock
  around it; exit 75 = not enough memory, try again). Main lane: stay at 16 GB or less. Don't quote run times from shared runs.
- If a timebox passes while your run is queued or running, let it finish.
- `FLAG_...` guards do not work in lessons: the converter removes the flag and its condition, so the guarded cell runs in every notebook.
  Leave an optional cell out, or test for the thing it needs (for example `torch.cuda.is_available()`), and take the GPU lock first.
