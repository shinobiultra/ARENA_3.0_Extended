"""Download the Hugging Face models and datasets that sections need into HF_HOME (run on a login node).

    HF_HOME=~/projects/arena-extended/hf_cache .venv/bin/python infrastructure/extension/cluster/prefetch.py 8.4 9.1

Scans each section's master file, utils.py and tests.py for from_pretrained, hf_hub_download
and load_dataset calls with literal repo names. TransformerLens aliases (e.g. "gpt2-small")
resolve to official HF repos. Extra model repos can be given with --extra.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = yaml.safe_load((ROOT / "infrastructure" / "core" / "config.yaml").read_text())
SKIP_PATTERNS = [
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.onnx",
    "*.tflite",
    "flax_model*",
    "tf_model*",
    "rust_model*",
    "onnx/*",
    "openvino/*",
]


class Download(NamedTuple):
    kind: str
    repo: str
    revision: str = ""
    filename: str = ""


def section_files(number: str) -> list[Path]:
    mapping = CONFIG["conversion_map"][number]
    chapter = CONFIG["chapter_names"][int(number.split(".")[0])]
    files = list(
        (ROOT / "infrastructure" / "chapters").rglob(f"master_{number.replace('.', '_')}.py")
    )
    section_dir = ROOT / chapter / "exercises" / mapping["exercise_dir"]
    files += [
        section_dir / name for name in ("utils.py", "tests.py") if (section_dir / name).exists()
    ]
    return files


def model_repo(name: str) -> str | None:
    if "/" in name or name in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl", "distilgpt2"}:
        return name

    # Only aliases need TransformerLens. Importing it also loads the PyTorch stack.
    from transformer_lens.supported_models import get_official_model_name

    try:
        return get_official_model_name(name)
    except ValueError:
        print(f"skip {name!r} (not a hub repo id)")
        return None


def downloads_in(file: Path) -> Iterator[Download]:
    """Read calls without executing lesson code or matching examples inside docstrings."""
    tree = ast.parse(file.read_text(), filename=str(file))
    constants = {
        target.id: stmt.value.value
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }

    def string(node: ast.expr | None) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return constants.get(node.id, "") if isinstance(node, ast.Name) else ""

    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        func = (
            call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
        )
        if func not in {
            "from_pretrained",
            "from_pretrained_no_processing",
            "hf_hub_download",
            "load_dataset",
        }:
            continue
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        repo = call.args[0] if call.args else kwargs.get("repo_id")
        if not isinstance(repo, ast.Constant) or not isinstance(repo.value, str):
            continue
        kind = "dataset" if func == "load_dataset" else "model"
        filename = ""
        if func == "hf_hub_download":
            kind = string(kwargs.get("repo_type")) or "model"
            # Fetch just the requested file when known, e.g. TinyStories' validation split.
            filename = string(call.args[1] if len(call.args) > 1 else kwargs.get("filename"))
        name = model_repo(repo.value) if kind == "model" else repo.value
        if name:
            yield Download(kind, name, string(kwargs.get("revision")), filename)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sections", nargs="+")
    parser.add_argument("--extra", nargs="*", default=[], help="extra model repo ids")
    args = parser.parse_args()

    downloads = {Download("model", repo) for name in args.extra if (repo := model_repo(name))}
    for number in args.sections:
        for file in section_files(number):
            downloads.update(downloads_in(file))
    if not downloads:
        return

    from huggingface_hub import hf_hub_download, snapshot_download

    failed = False
    for kind, repo, revision, filename in sorted(downloads):
        try:
            if filename:
                hf_hub_download(repo, filename, repo_type=kind, revision=revision or None)
            else:
                snapshot_download(
                    repo,
                    repo_type=kind,
                    revision=revision or None,
                    ignore_patterns=SKIP_PATTERNS if kind == "model" else None,
                )
            print(f"{kind:7} {repo}")
        except Exception as error:  # noqa: BLE001
            print(f"FAILED  {kind} {repo}: {error}", file=sys.stderr)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
