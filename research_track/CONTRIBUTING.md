# Working on a research block

[Coordination issue #413](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/413) holds the shared decisions. A block lead owns five weeks in one Git worktree. Two teams may share a GitHub account. They must use different worktrees, and only the lead writes to that team's branch. The coordinator reviews their PRs together on `codex/arena-research-pilots` before proposing the combined change to `integration/extension`.

## Launch an independent team

Check [#413](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/413) and the block issue first. The original CPU investigations occupy round 1. Use **Follow-up investigations** below for new work on an integrated block. Reviewers can work in a detached checkout of the exact PR head without claiming a writing slot.

Give a team the following instruction, changing B03 and the public team name for each launch.

> Work on ARENA research block B03 as team geometry. Read #413, the linked B03 issue, AGENTS.md, infrastructure/extension/AUTHORING.md and research_track/CONTRIBUTING.md from codex/arena-research-pilots. Check that the issue is open and available. Use the claim helper with a fresh absolute worktree path. If someone owns it or a claim fails, stop and report the existing work. Work only in your claimed block. Divide its weeks among authors and give a different worker the controls and changed-input tests. Run the block and reader checks, review the combined diff and open one draft PR to codex/arena-research-pilots. Link it on the block issue with the tested head, commands, one failure and remaining limits. Leave shared files, learner progress, other branches, cluster jobs, merges and issue closure alone.

| Issue | Active weeks | Question |
|---|---|---|
| [B01](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/414) | W01–05 | What can a demo establish? |
| [B02](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/415) | W06–10 | When did a shortcut emerge? |
| [B03](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/416) | W11–15 | Which geometry matters? |
| [B04](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/417) | W16–20 | Does the feature explanation survive? |
| [B05](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/418) | W21–25 | What would distinguish two circuits? |
| [B06](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/419) | W26–30 | Where did the decoded word come from? |
| [B07](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/420) | W31–35 | Can the training objective reward the wrong thing? |
| [B08](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/421) | W36–40 | Where did an unmentioned influence enter? |
| [B09](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/422) | W41–45 | Does the unreported alternative survive? |
| [B10](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423) | W46–50 | Does vision affect the answer? |
| [B11](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/424) | W51–55 | Can a second lab recover the claim? |
| [B12](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/425) | W56–60 | What would you defend? |

## Claim before editing

Start from an existing checkout of the coordinator branch or clone it once. Each lead needs Git write access to the same origin, a configured Git identity, Python 3.14 and the GitHub CLI. A read-only reviewer can inspect existing work and report findings on the issue without claiming a branch.

```bash
git clone --branch codex/arena-research-pilots git@github.com:shinobiultra/ARENA_3.0_Extended.git arena-coordination
cd arena-coordination
gh issue view 413 --comments
gh issue view 416 --comments
uv run --no-project --python 3.14 python scripts/arena_swarm.py list
uv run --no-project --python 3.14 python scripts/arena_swarm.py claim B03 \
  --worktree "$(dirname "$PWD")/arena-geometry" --agent geometry
```

Run each command only after the previous one succeeds. The public team name appears in the claim commit. The helper fetches the advertised coordinator commit and creates a unique empty commit on a new branch. An empty expected value in Git's lease requires the remote branch to be absent, even if a second claim arrives at the same instant. A claim never writes to the coordinator branch. A branch in `list` means reserved, including after a PR closes. Always read the current issue status too. A missing branch alone does not reopen a closed issue.

On success change into the printed worktree. Record the branch, base and proposed split in the corresponding issue. This comment lets a different lead find the work.

```bash
cd ../arena-geometry
gh issue comment 416 --body "Team geometry owns codex/research-B03 from $(git rev-parse HEAD^). We will check the five weekly comparisons and their transfer cases."
```

Use only `research_track/blocks/B03/` for this example. The local `weeks.json` groups the five investigations, readings and review targets introduced here. The reader derives later returns from each target. Coordinate additions or retiming on #413 because those can affect later blocks. `practice.py` supplies the runnable comparisons and `test_b03.py` tests them. Keep one author per file or have the lead assemble edits to a shared file. Report shared-file needs to the coordinator. Keep new examples offline and distinguish known data, toy calculations and direct replication.

## Verify and submit

Use the [study environment](../docs/mastery/install_study.md) with pytest or a full project environment. From a linked worktree, use the matching environment's interpreter with `-m pytest` so the current checkout wins import resolution. Do not copy caches into the commit.

```bash
python -m pytest -q research_track/blocks/B03 tests/test_research_track.py tests/mastery/test_research_reader.py
python scripts/audit_original_arena_preservation.py
git diff --check
git add -- research_track/blocks/B03
git diff --cached --check
git diff --cached --stat
git commit -m "B03: test a geometry prediction under a matched change"
git fetch --no-tags origin refs/heads/codex/arena-research-pilots
python scripts/arena_swarm.py check B03
git push origin HEAD:refs/heads/codex/research-B03
gh pr create --draft --base codex/arena-research-pilots --head codex/research-B03 \
  --title "B03 · Test geometry under a matched change" \
  --body-file /path/to/your-reviewed-pr-description.md
```

Replace the example title, message and file path with the actual change. Reference the block issue using *Refs #416* and include the baseline, changed result, units, counterexample, checks and open questions. Keep drafts small. Use `gh pr checks` on your PR and report any infrastructure failure separately. The coordinator compares the PR head to the current branch and checks scope, integration tests, CI and cross-block effects before landing anything. Green tests alone convey no learner acceptance.

## Follow-up investigations

For another team on the same block, keep the old branch as evidence. Agree on a different experiment or correction in the open block issue and use the next round number. Fetch the coordinator history in a full clone before checking availability. The listing reads remote heads and local history. A pending result can mean a missing branch, an earlier change that is still in review or an incomplete local history.

```bash
git fetch --no-tags origin refs/heads/codex/arena-research-pilots
uv run --no-project --python 3.14 python scripts/arena_swarm.py list --round 2
uv run --no-project --python 3.14 python scripts/arena_swarm.py claim B02 --round 2 \
  --worktree "$(dirname "$PWD")/arena-training-second" --agent training-second
```

In this example, check #415 and claim only when B02 shows **available**. The helper requires the remote head of round 1 to be an ancestor of the coordinator commit. It creates `codex/research-B02-r2` with the same create-only lease. Keep the existing branch and worktree intact. Report the round, new head and scope on #415. Use `check B02` as before and substitute the new branch for the push and PR head. A third team uses `--round 3` after the second head lands.

Integrators should retain the original commit history when joining a block. A squash, cherry-pick or deleted prior branch cannot prove ancestry. In that case coordinate a handoff on #413. Never update an old round after opening its successor.

## Recovery

- For a competing claim, inspect the remote branch and its issue. Continue with the existing owner or choose a different open, available block.
- If the push outcome is unknown, retain the worktree. Compare `git rev-parse HEAD` with `git ls-remote origin refs/heads/codex/research-B03`. Post the exact situation on the issue before any retry.
- For an abandoned claim, the coordinator reviews every outstanding commit and open PR with the owner, records the handoff on the issue, then has the replacement continue the same branch in a separate clean checkout. Use ordinary fast-forward pushes. Never reset, force-update or automatically expire a claim.
- If the coordinator advances, fetch and merge the new base into the block branch only after inspecting conflicts. Re-run checks on the final head. Shared contracts and other blocks belong with the coordinator.
