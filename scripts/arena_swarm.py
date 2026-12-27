"""Claim one ARENA research bundle through a create-only origin branch."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ORIGIN = "origin"
BASE_REF = "refs/heads/codex/arena-research-pilots"
CLAIM_REFS = {f"B{index:02}": f"refs/heads/codex/research-B{index:02}" for index in range(1, 13)}


class ClaimError(RuntimeError):
    pass


def git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    # Keep Git's repository and index discovery local to the command's working directory.
    for name in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE"):
        env.pop(name, None)
    # Git's remote mirror setting takes precedence over the push command's --no-mirror.
    result = subprocess.run(
        ["git", "--no-optional-locks", "-c", "remote.origin.mirror=false", *args],
        cwd=cwd,
        env=env,
        text=True,
        errors="surrogateescape",
        capture_output=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ClaimError(f"git {args[0]} failed with exit {result.returncode}. {detail}")
    return result


def origin_refs(*requested: str) -> dict[str, str]:
    output = git("ls-remote", "--refs", ORIGIN, *requested).stdout
    refs = {}
    for row in output.splitlines():
        oid, ref = row.split("\t", 1)
        if ref in requested:
            refs[ref] = oid
    return refs


def claim_ref(bundle: str, cycle: int) -> str:
    return CLAIM_REFS[bundle] + (f"-r{cycle}" if cycle > 1 else "")


def previous_integrated(previous: str | None, base: str) -> bool:
    if not previous:
        return False
    try:
        git("merge-base", "--is-ancestor", previous, base)
    except ClaimError:
        # An absent object in a stale or shallow clone cannot establish integration.
        return False
    return True


def list_bundles(cycle: int = 1) -> int:
    requested = [claim_ref(b, cycle) for b in CLAIM_REFS]
    if cycle > 1:
        requested.extend(claim_ref(b, cycle - 1) for b in CLAIM_REFS)
    refs = origin_refs(BASE_REF, *requested)
    base = refs.get(BASE_REF)
    print(f"{ORIGIN}/{BASE_REF.removeprefix('refs/heads/')} {base or 'missing'}")
    for bundle in CLAIM_REFS:
        ref = claim_ref(bundle, cycle)
        if oid := refs.get(ref):
            print(f"{bundle} claimed {oid}")
        elif (
            cycle > 1
            and base
            and not previous_integrated(refs.get(claim_ref(bundle, cycle - 1)), base)
        ):
            print(f"{bundle} pending previous round or local fetch")
        else:
            print(f"{bundle} {'available' if base else 'unavailable'}")
    return 0 if base else 1


def check_scope(bundle: str) -> None:
    root = Path(git("rev-parse", "--show-toplevel").stdout.removesuffix("\n"))
    base = origin_refs(BASE_REF).get(BASE_REF)
    if not base:
        raise ClaimError(f"The coordinator branch is missing on {ORIGIN} ({BASE_REF}).")
    try:
        git("cat-file", "-e", f"{base}^{{commit}}", cwd=root)
    except ClaimError as exc:
        raise ClaimError(
            f"Coordinator commit {base} is unavailable locally. Run "
            f"git fetch --no-tags {ORIGIN} {BASE_REF} and retry."
        ) from exc
    merge_base = git("merge-base", base, "HEAD", cwd=root).stdout.strip()
    # Treat a rename as a delete plus an add so both ends are checked.
    diff = (
        "diff",
        "--name-only",
        "--no-renames",
        "--no-relative",
        "--ignore-submodules=none",
        "-z",
    )
    sources = (
        git(*diff, merge_base, "HEAD", "--", cwd=root).stdout,
        git(*diff, "--cached", "--", cwd=root).stdout,
        git(*diff, "--", cwd=root).stdout,
        git("ls-files", "--others", "--exclude-standard", "-z", cwd=root).stdout,
    )
    paths = {path for source in sources for path in source.split("\0") if path}
    if not paths:
        raise ClaimError(f"There are no changes to check for {bundle}.")
    scope = f"research_track/blocks/{bundle}/"
    outside = sorted(path for path in paths if not path.startswith(scope))
    if outside:
        listing = "\n".join(f"  {path!r}" for path in outside)
        raise ClaimError(f"Changes outside {scope}\n{listing}")
    print(f"{bundle} scope checked for {len(paths)} changed path(s) against {merge_base}")


def unclaimed_base(ref: str) -> str:
    refs = origin_refs(BASE_REF, ref)
    if ref in refs:
        raise ClaimError(f"{ORIGIN}/{ref.removeprefix('refs/heads/')} is already claimed.")
    if BASE_REF not in refs:
        raise ClaimError(f"The coordinator branch is missing on {ORIGIN} ({BASE_REF}).")
    return refs[BASE_REF]


def remove_local_claim(path: Path, ref: str, oid: str) -> None:
    local_oid = git("rev-parse", "--verify", ref).stdout.strip()
    if local_oid != oid:
        raise ClaimError(f"Local claim {ref} changed while the command was running.")
    worktrees = git("worktree", "list", "--porcelain", "-z").stdout
    for entry in worktrees.split("\0\0"):
        fields = entry.split("\0")
        if fields[0] == f"worktree {path}" and f"branch {ref}" in fields:
            # A normal remove also refuses to discard edits or untracked work.
            git("worktree", "remove", str(path))
            break
    git("update-ref", "--no-deref", "-d", ref, oid)


def claim(bundle: str, path: Path, agent: str, cycle: int = 1) -> None:
    if not path.is_absolute():
        raise ClaimError("--worktree must be an absolute path.")
    path = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(path):
        raise ClaimError(f"The worktree path already exists ({path}).")
    if not agent or not agent.isprintable() or len(agent) > 128:
        raise ClaimError("--agent must contain between 1 and 128 printable characters.")

    # The advertised base and the create-only push must refer to the same repository.
    urls = git("remote", "get-url", "--all", ORIGIN).stdout.splitlines()
    push_urls = git("remote", "get-url", "--push", "--all", ORIGIN).stdout.splitlines()
    if len(urls) != 1 or urls != push_urls:
        raise ClaimError("origin must have one matching fetch and push URL.")

    ref = claim_ref(bundle, cycle)
    branch = ref.removeprefix("refs/heads/")
    base = unclaimed_base(ref)
    git(
        "fetch",
        "--no-tags",
        "--no-recurse-submodules",
        "--no-write-fetch-head",
        "--no-prune",
        "--no-prune-tags",
        "--refmap=",
        ORIGIN,
        BASE_REF,
    )

    def check_previous_round() -> None:
        if cycle == 1:
            return
        prior = claim_ref(bundle, cycle - 1)
        if not previous_integrated(origin_refs(prior).get(prior), base):
            raise ClaimError(f"{prior} is missing or not integrated in the coordinator branch.")

    check_previous_round()
    # Distinct commit IDs keep two identical agent labels from producing the same push.
    message = f"Claim ARENA research {bundle}\n\nAgent: {agent}\nClaim ID: {uuid4()}"
    oid = git("commit-tree", f"{base}^{{tree}}", "-p", base, "-m", message).stdout.strip()
    git("update-ref", "--no-deref", ref, oid, "")

    push_attempted = False
    try:
        git("worktree", "add", "--", str(path), branch)
        if unclaimed_base(ref) != base:
            raise ClaimError("The coordinator branch moved during preparation. Retry the claim.")
        check_previous_round()

        push_attempted = True
        push = git(
            "push",
            "--porcelain",
            "--no-mirror",
            "--no-prune",
            "--no-follow-tags",
            "--recurse-submodules=no",
            f"--force-with-lease={ref}:",
            ORIGIN,
            f"{oid}:{ref}",
        )
        if not any(row.startswith(f"*\t{oid}:{ref}\t") for row in push.stdout.splitlines()):
            raise ClaimError("Git did not confirm creation of the claim branch.")
    except (ClaimError, OSError) as exc:
        if push_attempted:
            try:
                remote_oid = origin_refs(ref).get(ref)
            except (ClaimError, OSError) as status_error:
                raise ClaimError(
                    f"{exc}\nThe push outcome is unknown. Worktree retained at {path}. "
                    f"Verify {ref} on origin before retrying. {status_error}"
                ) from exc
            if remote_oid == oid:
                raise ClaimError(
                    f"{exc}\nOrigin has claim {oid}. Worktree retained at {path}. "
                    "Coordinate recovery before proceeding."
                ) from exc
        try:
            remove_local_claim(path, ref, oid)
        except (ClaimError, OSError) as cleanup_error:
            raise ClaimError(
                f"{exc}\nCould not clean up local claim {branch} at {path}. {cleanup_error}"
            ) from exc
        raise

    print(f"Claimed {bundle} on {ORIGIN}/{branch} at {oid}")
    print(f"Worktree {path}")


def positive_round(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("round must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser(
        "list", aliases=["status"], help="read the twelve claim refs from origin"
    )
    claim_parser = commands.add_parser("claim", help="create a claim branch and linked worktree")
    claim_parser.add_argument("bundle", choices=CLAIM_REFS)
    claim_parser.add_argument("--worktree", required=True, type=Path)
    claim_parser.add_argument("--agent", required=True, help="public label for the claim commit")
    for command in (listing, claim_parser):
        command.add_argument(
            "--round",
            type=positive_round,
            default=1,
            help="start a follow-up only after the previous head has been integrated",
        )
    check_parser = commands.add_parser("check", help="verify local changes stay inside one bundle")
    check_parser.add_argument("bundle", choices=CLAIM_REFS)
    args = parser.parse_args(argv)
    try:
        if args.command == "claim":
            claim(args.bundle, args.worktree, args.agent.strip(), args.round)
            return 0
        if args.command == "check":
            check_scope(args.bundle)
            return 0
        return list_bundles(args.round)
    except (ClaimError, OSError) as exc:
        print(f"arena_swarm: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
