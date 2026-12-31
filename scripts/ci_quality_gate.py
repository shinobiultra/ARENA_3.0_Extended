"""Run the extension's CI quality gates.

The hosted lane runs cheap checks that need no model downloads: the
chapters 0-4 preservation audit, the merged-config check, the course-surface,
artifact-hygiene and no-minified audits, the batch runner tests (batch exit, lesson
time limit, lost worker, Julia environment sync) and the hook selection. Fresh-kernel
lesson runs stay out of CI; they happen on the laptop or the Julia worker
(`infrastructure/extension/build.py <section> --execute`).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HOSTED_CPU_PYTEST_TARGETS = [
    "tests/test_arena_swarm.py",
    "tests/test_original_arena_preservation_audit.py",
    "tests/test_course_surface_audit.py",
    "tests/test_extension_artifact_hygiene.py",
    "tests/test_no_minified_files_audit.py",
    "tests/test_quiz_calibration.py",
    "tests/test_quiz_score_output.py",
    "tests/test_build_merged_config.py",
    "tests/test_extension_batch_exit.py",
    "tests/test_extension_lesson_time_limit.py",
    "tests/test_extension_cluster_worker.py",
    "tests/test_extension_remote_request.py",
    "tests/test_extension_env_sync.py",
    "tests/test_extension_julia_entry_points.py",
    "tests/test_prek_hooks.py",
    "tests/test_repo_links.py",
]

# The reader lane also exercises the small offline NumPy comparisons.
STUDY_DELIVERY_TARGETS = [
    "tests/mastery/test_alchemy.py",
    "tests/mastery/test_catalog.py",
    "tests/mastery/test_math_studio_reader.py",
    "tests/mastery/test_dice.py",
    "tests/mastery/test_flashes.py",
    "tests/mastery/test_gallery.py",
    "tests/mastery/test_opinion.py",
    "tests/mastery/test_pulse.py",
    "tests/mastery/test_practice_library.py",
    "tests/mastery/test_practice_download.py",
    "tests/mastery/test_practice_math.py",
    "tests/mastery/test_math_comparisons.py",
    "tests/mastery/test_research_reader.py",
    "tests/test_research_track.py",
    "research_track/blocks",
    "research_track/checkpoints/test_multisite.py",
    "research_track/checkpoints/test_red_worlds.py",
    "research_track/labs",
    "research_track/vision",
    "tests/mastery/test_reader_routes.py",
    "tests/mastery/test_reading_entrypoint.py",
    "tests/mastery/test_app.py",
    "tests/mastery/test_app_workspace.py",
    "tests/mastery/test_empirical_protocol.py",
]


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def python_command(script: str, *args: str) -> list[str]:
    return [sys.executable, script, *args]


def run_whitespace_gate() -> None:
    run(["git", "diff", "--check"])
    run(["git", "diff", "--cached", "--check"])


def run_hosted_cpu() -> None:
    run_whitespace_gate()
    run([sys.executable, "-m", "pytest", "-q", *HOSTED_CPU_PYTEST_TARGETS])
    run(python_command("scripts/build_merged_config.py", "--check"))
    run(python_command("scripts/audit_original_arena_preservation.py"))
    run(python_command("scripts/audit_course_surface.py"))
    run(python_command("scripts/audit_extension_artifact_hygiene.py"))
    run(python_command("scripts/audit_no_minified_files.py"))


def run_local_unit() -> None:
    run_whitespace_gate()
    run([sys.executable, "-m", "pytest", "-q"])
    run_hosted_cpu()


def run_study_delivery() -> None:
    # Validate the offline release without executing lesson code or loading model weights.
    run(python_command("studio/ARENA-V/Studio/preflight.py", "--files"))
    run(python_command("studio/ARENA-V/Studio/verify.py", "--notebooks-only"))
    run([sys.executable, "-m", "pytest", "-q", *STUDY_DELIVERY_TARGETS])
    run([sys.executable, "-m", "research_track.experiments.examples.checks", "--test"])
    run(python_command("scripts/build_mastery_notebooks.py", "--check"))
    run(python_command("scripts/build_merged_config.py", "--check"))
    run(python_command("scripts/audit_original_arena_preservation.py"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("hosted-cpu", "study-delivery", "local-unit"),
        default="hosted-cpu",
    )
    args = parser.parse_args()

    if args.mode == "hosted-cpu":
        run_hosted_cpu()
    elif args.mode == "study-delivery":
        run_study_delivery()
    else:
        run_local_unit()


if __name__ == "__main__":
    main()
