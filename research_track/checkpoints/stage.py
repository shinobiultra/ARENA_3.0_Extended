"""Inspect or stage the exact public inference files. The default is offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("snapshots.json").read_text())
STUDIES = {
    "jpp": ["map9", "j9"],
    "jpp27": ["map27", "j27"],
    "red-worlds": ["vl"],
    "latentlens": ["vl", "bank"],
    "single-site": ["base", "actor", "critic"],
    "multilayer": ["multi-base", "multi-actor"],
}


def verify(file: Path, info: dict) -> None:
    if file.stat().st_size != info["size"]:
        raise ValueError(f"{file.name} does not match the pinned byte count")
    if info["sha"]:
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(chunk)
        if digest.hexdigest() != info["sha"]:
            raise ValueError(f"{file.name} differs from its pinned SHA-256")


def stage(key, *, fetch, workers, cache):
    from huggingface_hub import hf_hub_download

    meta = MANIFEST[key]

    def get(file):
        local = Path(
            hf_hub_download(
                meta["repo"],
                file,
                revision=meta["sha"],
                cache_dir=cache,
                token=False,
                local_files_only=not fetch,
            )
        )
        verify(local, meta["files"][file])
        print(key, file, local.stat().st_size, "OK", flush=True)
        return local.parents[len(Path(file).parts) - 1]

    with ThreadPoolExecutor(workers) as pool:
        folders = set(pool.map(get, meta["files"]))
    if len(folders) != 1:
        raise ValueError(f"Mixed snapshot directories for {key}")
    return folders.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", choices=sorted(STUDIES), nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="allow anonymous public Hub downloads")
    mode.add_argument("--plan", action="store_true", help="just list required files and sizes")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--cache", type=Path, help="optional Hub cache directory")
    args = parser.parse_args()
    keys = dict.fromkeys(k for s in args.studies for k in STUDIES[s])
    need = 0
    for key in keys:
        model = MANIFEST[key]
        size = sum(v["size"] for v in model["files"].values())
        print(key, model["repo"], model["sha"], size, "bytes", flush=True)
        need += size
    print(f"{need / 1e9:.2f} GB before local cache reuse", flush=True)
    if args.plan:
        return
    if args.fetch:
        from huggingface_hub import constants

        cache = args.cache or Path(constants.HF_HUB_CACHE)
        cache.mkdir(exist_ok=True, parents=True)
        remaining = sum(
            v["size"]
            for key in keys
            for f, v in MANIFEST[key]["files"].items()
            if not (
                cache
                / ("models--" + MANIFEST[key]["repo"].replace("/", "--"))
                / "snapshots"
                / MANIFEST[key]["sha"]
                / f
            ).is_file()
        )
        if shutil.disk_usage(cache).free < remaining:
            raise OSError("Insufficient space for missing files")
    for key in keys:
        folder = stage(key, fetch=args.fetch, workers=args.workers, cache=args.cache)
        print("Verified", key, folder, flush=True)


if __name__ == "__main__":
    main()
