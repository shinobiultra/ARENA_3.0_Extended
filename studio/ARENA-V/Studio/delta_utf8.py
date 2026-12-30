"""Run original Delta checks with UTF-8 enabled for their isolated subprocesses.

On Windows, -I ignores PYTHONUTF8 in the environment. The original validator
itself decodes the captured subprocess output as UTF-8. Preserve its files.
"""
from pathlib import Path
from unittest.mock import patch
import runpy
import subprocess
import sys

_run = subprocess.run


def utf8_run(args, **kw):
    if isinstance(args, list) and args[:2] == [sys.executable, "-I"]:
        args = [*args[:2], "-X", "utf8", *args[2:]]
    return _run(args, **kw)


if __name__ == "__main__":
    with patch.object(subprocess, "run", utf8_run):
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "Checks/verify.py"), run_name="__main__")
