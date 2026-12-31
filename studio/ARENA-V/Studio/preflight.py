"""Check an extracted Studio folder and a learner's Python install. No downloads."""
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
import argparse
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify_files(root):
    """Check listed files in a clean release. Ignore extra learner files."""
    rows = (root / "STUDIO-SHA256.txt").read_text(encoding="utf-8").splitlines()
    if not rows:
        raise SystemExit("Empty release manifest")
    changed = []
    for row in rows:
        digest, name = row.split("  ", 1)
        p = (root / name).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            changed.append(name)
            continue
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                changed.append(name)
    if changed:
        raise SystemExit(f"{len(changed)} missing or changed files. First ten\n" + "\n".join(changed[:10]))
    print(f"Matched {len(rows)} files against the included manifest.")


def environment(root):
    if not __debug__:
        raise SystemExit("Assertions are disabled. Relaunch without -O or PYTHONOPTIMIZE.")
    print("Python", sys.version.split()[0], "from", sys.executable)
    if sys.version_info[:2] != (3, 12):
        print("The recorded setup uses CPython 3.12.")
    try:
        from packaging.requirements import Requirement
    except ImportError as exc:
        raise SystemExit("First install the Studio requirements in this interpreter.") from exc
    missing, changes = [], []
    for line in (root / "Studio/requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        try:
            v = version(req.name)
        except PackageNotFoundError:
            missing.append(req.name)
            continue
        if not req.specifier.contains(v, prereleases=True):
            changes.append(f"{req.name} {v}, expected {req.specifier}")
    for change in changes:
        print("Version differs from the course environment", change)
    if "jupyterlab" in missing:
        print("JupyterLab is absent. Install it to use python -m jupyter lab, or use another notebook client.")
        missing.remove("jupyterlab")
    if missing:
        raise SystemExit("Missing Studio packages in this interpreter: " + ", ".join(missing))
    import numpy as np
    import torch
    from jupyter_client.kernelspec import KernelSpecManager
    launcher = KernelSpecManager().get_kernel_spec("python3").argv[0]
    print("Jupyter python3 kernel command", launcher)
    if Path(launcher).is_absolute() and Path(launcher) != Path(sys.executable):
        print("Kernel path differs. Check sys.executable in your notebook before starting.")
    torch.set_num_threads(1)
    x = torch.tensor([2., 3.], requires_grad=True)
    grad, = torch.autograd.grad(x.square().sum(), x)
    torch.testing.assert_close(grad, torch.tensor([4., 6.]))
    s = np.load(root / "Studio/Vision/tape.npz", allow_pickle=False)
    with s:
        if s["embedding"].shape != (4, 8, 512):
            raise SystemExit("Unexpected CLIP tape. Check the original extraction.")
    print(f"Torch {torch.__version__} CPU gradient and local CLIP tape passed.")
    print("For the optional GPU test, run python Studio/Precision/budget_tools.py --cuda")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--files", action="store_true", help="Only check the untouched release, no packages required.")
    args = cli.parse_args()
    (verify_files if args.files else environment)(ROOT)
