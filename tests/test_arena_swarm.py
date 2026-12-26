"""Exercise the swarm CLI against independent clones and a local bare origin."""

import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "arena_swarm.py"
BASE = "refs/heads/codex/arena-research-pilots"
CLAIM = "refs/heads/codex/research-B01"


def git(repo, *args, check=False):
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=check
    )


def run(repo, *args):
    return git(repo, *args, check=True).stdout.strip()


def cli(repo, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def claim(repo, path, bundle="B01"):
    return cli(repo, "claim", bundle, "--worktree", str(path), "--agent", "same agent")


def status(repo):
    return cli(repo, "status")


def check_scope(repo, bundle="B01"):
    return cli(repo, "check", bundle)


@pytest.fixture
def repositories(tmp_path, monkeypatch):
    for key in (
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_TEMPLATE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Same Git Identity")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "arena-test@example.invalid")
        monkeypatch.setenv(f"GIT_{role}_DATE", "2026-01-01T00:00:00Z")
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    run(tmp_path, "init", "--bare", str(origin))
    run(tmp_path, "init", "--initial-branch=codex/arena-research-pilots", str(seed))
    (seed / "draft.md").write_text("draft\n")
    run(seed, "add", "draft.md")
    run(seed, "commit", "-m", "Coordinator base")
    run(seed, "push", str(origin), f"HEAD:{BASE}")
    run(origin, "symbolic-ref", "HEAD", BASE)
    clones = [tmp_path / "first", tmp_path / "second"]
    for clone in clones:
        run(tmp_path, "clone", "--no-local", str(origin), str(clone))
    return origin, seed, *clones


def test_uses_current_origin_base_and_preserves_caller_index(tmp_path, repositories):
    origin, seed, first, second = repositories
    original = run(first, "rev-parse", "HEAD")
    (first / "draft.md").write_text("staged caller content\n")
    run(first, "add", "draft.md")
    (first / "draft.md").write_text("different caller content\n")
    caller_status = run(first, "status", "--porcelain")
    caller_index = (first / ".git/index").read_bytes()
    updated = seed / "draft.md"
    updated.write_text("updated coordinator content\n")
    run(seed, "commit", "-am", "Update coordinator base")
    run(seed, "push", str(origin), f"HEAD:{BASE}")
    new_base = run(seed, "rev-parse", "HEAD")

    # These settings would ordinarily push more refs if obeyed by the claim command.
    run(first, "config", "remote.origin.mirror", "true")
    run(first, "config", "push.followTags", "true")
    run(first, "tag", "-a", "local-only-tag", "-m", "local-only tag")
    assert len(status(second).stdout.splitlines()) == 13
    assert "B01 available" in status(second).stdout
    target = tmp_path / "worktree with spaces"
    result = claim(first, target)
    assert result.returncode == 0, result.stderr

    claimed = run(origin, "rev-parse", CLAIM)
    assert run(target, "symbolic-ref", "HEAD") == CLAIM
    assert run(target, "rev-parse", "HEAD") == claimed
    assert run(target, "rev-parse", "HEAD^") == new_base
    assert run(target, "diff", "HEAD^", "HEAD") == ""
    assert "Agent: same agent" in run(target, "log", "-1", "--format=%B")
    assert (target / "draft.md").read_text() == updated.read_text()
    assert run(origin, "for-each-ref", "--format=%(refname)").splitlines() == [BASE, CLAIM]
    assert run(first, "rev-parse", "HEAD", "origin/codex/arena-research-pilots").splitlines() == [
        original,
        original,
    ]
    assert run(first, "status", "--porcelain") == caller_status
    assert (first / ".git/index").read_bytes() == caller_index
    assert f"B01 claimed {claimed}" in status(second).stdout


def test_existing_origin_claim_and_local_branch_are_preserved(tmp_path, repositories):
    origin, seed, first, second = repositories
    run(first, "branch", "codex/research-B01")
    target = tmp_path / "first-claim"
    result = claim(first, target)
    assert result.returncode != 0
    assert "update-ref" in result.stderr
    assert (git(origin, "show-ref", "--verify", CLAIM)).returncode != 0
    assert run(first, "rev-parse", CLAIM) == run(seed, "rev-parse", BASE)
    assert not target.exists()

    run(seed, "push", str(origin), f"HEAD:{CLAIM}")
    old_claim = run(origin, "rev-parse", CLAIM)
    result = claim(second, target)
    assert result.returncode != 0
    assert "already claimed" in result.stderr
    assert run(origin, "rev-parse", CLAIM) == old_claim
    assert not target.exists()


def test_missing_origin_base_ref_cannot_use_stale_local_base(tmp_path, repositories):
    origin, _, first, _ = repositories
    run(origin, "update-ref", "-d", BASE)
    target = tmp_path / "missing-base-claim"
    listing = status(first)
    assert listing.returncode != 0
    assert "B01 unavailable" in listing.stdout
    result = claim(first, target)
    assert result.returncode != 0
    assert "coordinator branch is missing" in result.stderr
    assert (git(origin, "show-ref", "--verify", CLAIM)).returncode != 0
    assert not target.exists()


def test_origin_rejection_removes_only_the_new_local_claim(tmp_path, repositories):
    origin, _, first, _ = repositories
    hook = origin / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\necho 'claim denied by test hook' >&2\nexit 1\n")
    hook.chmod(0o755)
    target = tmp_path / "rejected-claim"
    result = claim(first, target)
    assert result.returncode != 0
    assert "claim denied by test hook" in result.stderr
    assert not target.exists()
    assert str(target) not in run(first, "worktree", "list", "--porcelain")
    assert (git(first, "show-ref", "--verify", CLAIM)).returncode != 0
    assert (git(origin, "show-ref", "--verify", CLAIM)).returncode != 0


def test_coordinator_branch_move_during_worktree_creation_aborts(tmp_path, repositories):
    origin, seed, first, _ = repositories
    run(seed, "commit", "--allow-empty", "-m", "New coordinator base")
    run(seed, "push", str(origin), "HEAD:refs/heads/advance-test")
    new_base = run(seed, "rev-parse", "HEAD")
    hook = first / ".git/hooks/post-checkout"
    hook.write_text(
        f"#!/bin/sh\ngit --git-dir={shlex.quote(str(origin))} update-ref {BASE} {new_base}\n"
    )
    hook.chmod(0o755)

    target = tmp_path / "stale-claim"
    result = claim(first, target)
    assert result.returncode != 0
    assert "coordinator branch moved" in result.stderr
    assert run(origin, "rev-parse", BASE) == new_base
    assert git(origin, "show-ref", "--verify", CLAIM).returncode != 0
    assert git(first, "show-ref", "--verify", CLAIM).returncode != 0
    assert not target.exists()


def test_two_different_bundles_can_use_same_checkout(tmp_path, repositories):
    origin, _, first, _ = repositories
    bundles = ("B01", "B02")
    targets = [tmp_path / bundle for bundle in bundles]
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(claim, first, path, bundle) for path, bundle in zip(targets, bundles)]
        results = [task.result() for task in claims]
    assert all(result.returncode == 0 for result in results), results
    for path, bundle in zip(targets, bundles):
        ref = f"refs/heads/codex/research-{bundle}"
        assert run(path, "symbolic-ref", "HEAD") == ref
        assert run(path, "rev-parse", "HEAD") == run(origin, "rev-parse", ref)


def test_simultaneous_claims_from_two_clones_with_same_identity(tmp_path, repositories):
    origin, _, first, second = repositories
    # Stop both pushes after they observed an empty ref. The receive-pack ref
    # transaction then decides the winner while both pushes use an empty lease.
    hook = origin / "hooks/pre-receive"
    hook.write_text(
        "#!/bin/sh\n"
        "read -r old new ref\n"
        "mkdir -p claim-race\n"
        "touch \"claim-race/$new\"\n"
        "for attempt in $(seq 1 200); do\n"
        "    set -- claim-race/*\n"
        "    [ \"$#\" -eq 2 ] && exit 0\n"
        "    sleep 0.05\n"
        "done\n"
        "exit 1\n"
    )
    hook.chmod(0o755)
    targets = [tmp_path / "first-claim", tmp_path / "second-claim"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(claim, repo, path) for repo, path in zip((first, second), targets)]
        results = [task.result() for task in claims]
    assert sum(result.returncode == 0 for result in results) == 1, results
    assert len(list((origin / "claim-race").iterdir())) == 2
    winner = 0 if results[0].returncode == 0 else 1
    assert run(targets[winner], "rev-parse", "HEAD") == run(origin, "rev-parse", CLAIM)
    assert not targets[1 - winner].exists()
    assert (git((first, second)[1 - winner], "show-ref", "--verify", CLAIM)).returncode != 0


def test_scope_accepts_bundle_changes_and_ignores_local_excludes(repositories):
    _, _, first, _ = repositories
    empty = check_scope(first)
    assert empty.returncode != 0
    assert "no changes" in empty.stderr

    scope = first / "research_track/blocks/B01"
    scope.mkdir(parents=True)
    committed = scope / "committed.md"
    committed.write_text("committed\n")
    run(first, "add", str(committed))
    run(first, "commit", "-m", "Bundle change")
    staged = scope / "staged.md"
    staged.write_text("staged\n")
    run(first, "add", str(staged))
    committed.write_text("unstaged\n")
    (scope / "untracked.md").write_text("untracked\n")
    (first / ".git/info/exclude").write_text("/private.md\n")
    (first / "private.md").write_text("ignored\n")

    index = (first / ".git/index").read_bytes()
    checked = check_scope(scope)
    assert checked.returncode == 0, checked.stderr
    assert "3 changed path(s)" in checked.stdout
    assert (first / ".git/index").read_bytes() == index


@pytest.mark.parametrize(
    "layer", ["committed", "staged", "unstaged", "untracked", "rename", "delete"]
)
def test_scope_rejects_outside_changes_from_any_layer(layer, repositories):
    _, _, first, _ = repositories
    scope = first / "research_track/blocks/B01"
    scope.mkdir(parents=True)
    (scope / "in-scope.md").write_text("inside\n")
    path = first / "draft.md"
    if layer == "untracked":
        path = first / "outside\nname.md"
        path.write_text("untracked\n")
    elif layer == "rename":
        run(first, "mv", path.name, str(scope / "moved.md"))
    elif layer == "delete":
        run(first, "rm", path.name)
    else:
        path.write_text(f"{layer}\n")
        if layer in ("committed", "staged"):
            run(first, "add", path.name)
        if layer == "committed":
            run(first, "commit", "-m", "Outside change")

    checked = check_scope(scope)
    assert checked.returncode != 0
    assert repr(path.name) in checked.stderr


def test_scope_requires_a_local_copy_of_current_origin_base(repositories):
    origin, seed, first, _ = repositories
    run(seed, "commit", "--allow-empty", "-m", "New coordinator base")
    run(seed, "push", str(origin), f"HEAD:{BASE}")
    ref = "refs/remotes/origin/codex/arena-research-pilots"
    initial = run(first, "rev-parse", ref)
    result = check_scope(first)
    assert result.returncode != 0
    assert "unavailable locally" in result.stderr
    assert run(first, "rev-parse", ref) == initial
    assert not (first / ".git/FETCH_HEAD").exists()


def follow_up(repo, path, number=2):
    return cli(
        repo, "claim", "B01", "--round", str(number), "--worktree", str(path), "--agent", "team"
    )


def test_later_round_cannot_skip_or_preempt_an_active_team(tmp_path, repositories):
    origin, _, first, second = repositories
    dest = tmp_path / "followup"
    assert follow_up(second, dest).returncode != 0
    assert claim(first, tmp_path / "current").returncode == 0
    assert follow_up(second, dest, 3).returncode != 0
    blocked = follow_up(second, dest)
    assert blocked.returncode != 0 and "not integrated" in blocked.stderr
    assert not dest.exists()
    assert git(origin, "rev-parse", "--verify", CLAIM + "-r2").returncode != 0


def test_new_round_uses_integrated_head_and_keeps_old_claim_and_worktree(tmp_path, repositories):
    origin, seed, first, second = repositories
    original = tmp_path / "original"
    assert claim(first, original).returncode == 0
    (original / "lesson.md").write_text("Keep the control.\n")
    run(original, "add", "lesson.md")
    run(original, "commit", "-m", "Checked lesson")
    run(original, "push", "origin", f"HEAD:{CLAIM}")
    previous = run(original, "rev-parse", "HEAD")
    run(seed, "fetch", str(origin), CLAIM)
    run(seed, "merge", "--no-ff", "FETCH_HEAD", "-m", "Integration")
    run(seed, "push", str(origin), f"HEAD:{BASE}")
    base = run(seed, "rev-parse", "HEAD")
    # Listing is read-only. Report unknown availability until this clone has fetched the base.
    stale = cli(second, "list", "--round", "2")
    assert stale.returncode == 0 and "B01 available" not in stale.stdout
    run(second, "fetch", "origin", BASE)
    current = cli(second, "list", "--round", "2").stdout
    assert "B01 available" in current and "B02 available" not in current
    paths = [tmp_path / "first contender", tmp_path / "second contender"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(follow_up, (first, second), paths))
    assert sum(r.returncode == 0 for r in results) == 1
    winner = next(p for p in paths if p.exists())
    assert run(winner, "rev-parse", "HEAD^") == base
    assert run(winner, "symbolic-ref", "HEAD") == CLAIM + "-r2"
    assert run(origin, "rev-parse", CLAIM) == run(original, "rev-parse", "HEAD") == previous
    assert run(origin, "rev-parse", CLAIM + "-r2") == run(winner, "rev-parse", "HEAD")
    assert (winner / "lesson.md").read_text() == (original / "lesson.md").read_text()
    assert follow_up(first, tmp_path / "premature", 3).returncode != 0
