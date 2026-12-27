"""Exercise dispatch, isolation, exit status and refusal to overwrite without GPU access."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="The optional batch uses Bash.")


@pytest.mark.parametrize(
    ("devices", "fail", "verification"), [("3", False, 0), ("0,2,4,5", True, 2), ("3", False, 2)]
)
@pytest.mark.parametrize("separate_evals", [False, True])
def test_run_keeps_independent_results_and_an_exit_record(
    tmp_path, devices, fail, verification, separate_evals
):
    (tmp_path / "src").mkdir()
    out = tmp_path / "new results"
    evals = tmp_path / ("eval data" if separate_evals else "data/jlens/evaluations")
    evals.mkdir(parents=True)
    command = ["bash", HERE / "suite.sh", out, tmp_path]
    if separate_evals:
        command.append(evals)
    for name, source in (
        ("uv", "echo test-environment"),
        (
            "standin",
            """[[ $USE_HUB_KERNELS == 0 && $HF_HUB_OFFLINE == 1 ]] || exit 79
case "$1" in
 -) cat > /dev/null ;;
 -m)
   if [[ $2 == research_track.checkpoints.audit ]]; then
     [[ -z "$CUDA_VISIBLE_DEVICES" ]] || exit 77
     grep -q '^EXIT ' "$3/events" || exit 78
     echo '{"test":"after computation"}'
     exit "$VERIFICATION"
   fi
   for key in j9 j27 map9 map27 multi-base multi-actor bank vl base actor critic; do
     echo "Verified $key /cache/$key"
   done ;;
 -u)
   echo "$CUDA_VISIBLE_DEVICES $3"
   printf '%s\\n' "$@"
   if [[ $3 == research_track.checkpoints.single_site && $FAIL == yes ]]; then exit 13; fi ;;
 *) exit 99 ;;
esac""",
        ),
    ):
        executable = tmp_path / name
        executable.write_text("#!/usr/bin/env bash\nset -eu\n" + source + "\n")
        executable.chmod(0o700)

    def invoke():
        return subprocess.run(
            command,
            check=False,
            cwd=HERE.parents[1],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
                "CUDA_VISIBLE_DEVICES": devices,
                "USE_HUB_KERNELS": "1",
                "HF_HUB_OFFLINE": "0",
                "PYTHON": str(tmp_path / "standin"),
                "FAIL": "yes" if fail else "no",
                "VERIFICATION": str(verification),
            },
        )

    run = invoke()
    assert run.returncode == (int(fail) or verification), run.stderr
    assert (out / "audit.json").read_text().strip() == '{"test":"after computation"}'
    status = (out / "status").read_text()
    assert len(status.splitlines()) == 6 and "latent OK " in status
    assert ("single FAILED 13 " in status) == fail
    events = (out / "events").read_text()
    assert events.count("START ") == 6 and events.count("EXIT ") == 1
    assert f"EXIT {int(fail)} " in events
    for name, card in zip(
        ("j9", "j27", "single", "multi", "latent", "red"),
        ("0", "2", "4", "0", "4", "5") if fail else ("3",) * 6,
        strict=True,
    ):
        assert (out / f"{name}.stdout").read_text().split()[0] == card
        if name in ("j9", "j27"):
            args = (out / f"{name}.stdout").read_text().splitlines()
            assert args[args.index("--eval-dir") + 1] == str(evals)
    assert invoke().returncode != 0
    assert (out / "status").read_text() == status
    assert (out / "events").read_text() == events


@pytest.mark.parametrize("missing", ["evals", "uv", "python"])
def test_missing_inputs_stop_before_creating_results(tmp_path, missing):
    (tmp_path / "src").mkdir()
    if missing != "evals":
        (tmp_path / "data/jlens/evaluations").mkdir(parents=True)
    for name in ("uv", "python"):
        if missing != name:
            (tmp_path / name).symlink_to("/bin/false")
    destination = tmp_path / "results"
    run = subprocess.run(
        [shutil.which("bash") or "bash", HERE / "suite.sh", destination, tmp_path],
        check=False,
        env={"PATH": str(tmp_path), "CUDA_VISIBLE_DEVICES": "0", "PYTHON": "python"},
        cwd=HERE.parents[1],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2
    assert ("six J++" if missing == "evals" else "Put uv") in run.stderr
    assert not destination.exists()
