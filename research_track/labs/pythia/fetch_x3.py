"""Stage the five pinned files for the W02 Pythia exercise. Only --fetch uses the network."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

REPO = "EleutherAI/pythia-14m"
# Step -> (immutable Hub revision, SHA-256 of model.safetensors)
CHECKPOINTS = {
    1000: (
        "5b020995bfc7aee2931b0f35bd70cf7ee8b1db62",
        "acc2b8045b54b406bcec99962f91e60202d448a00231669ee3674cab234eb244",
    ),
    72000: (
        "a4bf1f4c48f4c48d384177116082d2ec87ac920e",
        "fe86f170d062a8e270461e3dad6d642684d1939a82f22cd87641719d9db4a3d0",
    ),
    143000: (
        "f1545025bb394553a7f4e547db0874886f05ef9c",
        "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
    ),
}


@dataclass(frozen=True)
class Asset:
    filename: str
    revision: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        source = "model.safetensors" if self.filename.endswith(".safetensors") else self.filename
        return f"https://huggingface.co/{REPO}/resolve/{self.revision}/{source}"


# The config and tokenizer have identical Git blob IDs on all three branches.
FINAL = CHECKPOINTS[143000][0]
FILES = (
    Asset(
        "config.json",
        FINAL,
        698,
        "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    ),
    Asset(
        "tokenizer.json",
        FINAL,
        2114042,
        "870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2",
    ),
    *(
        Asset(f"step{step}.safetensors", revision, 28143920, sha)
        for step, (revision, sha) in CHECKPOINTS.items()
    ),
)


def verify(path: Path, asset: Asset) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size:
        raise ValueError(f"{asset.filename} missing, linked, or wrong length")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
            raise ValueError(f"{asset.filename} failed SHA-256")


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        host = parsed.hostname or ""
        if (
            parsed.scheme != "https"
            or parsed.port not in (443, None)
            or parsed.username is not None
            or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))
        ):
            raise ValueError("Unexpected Hub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def receive(response, dest: Path, asset: Asset) -> None:
    """Bound the stream, verify before installation, never overwrite an existing file."""
    with tempfile.NamedTemporaryFile(dir=dest.parent) as temp:
        remaining = asset.size
        while remaining:
            chunk = response.read(min(1024**2, remaining))
            if not chunk:
                raise ValueError(f"{asset.filename} truncated")
            temp.write(chunk)
            remaining -= len(chunk)
        if response.read(1):
            raise ValueError(f"{asset.filename} too long")
        temp.flush()
        verify(Path(temp.name), asset)
        os.link(temp.name, dest)


def stage(folder: Path, *, fetch: bool) -> None:
    if folder.is_symlink():
        raise ValueError("Use a real directory for the study files")
    if fetch:
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    missing = []
    for asset in FILES:
        path = folder / asset.filename
        if not path.exists() and not path.is_symlink() and fetch:
            missing.append(asset)
        else:
            verify(path, asset)
    if not missing:
        return
    if shutil.disk_usage(folder).free < sum(a.size for a in missing):
        raise OSError("Insufficient space for the missing files")
    # Standard library only, no HF client, implicit tokens, .netrc, cookies or proxy credentials.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), HubRedirect())
    for asset in missing:
        print(f"Fetching {asset.filename} ({asset.size} bytes)", flush=True)
        try:
            with opener.open(asset.url, timeout=30) as response:
                if response.status != 200:
                    raise ValueError("Expected HTTP 200")
                receive(response, folder / asset.filename, asset)
        except OSError as exc:
            raise RuntimeError(
                f"Transfer failed for {asset.filename} ({type(exc).__name__})"
            ) from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="list the exact public files")
    modes.add_argument(
        "--fetch", action="store_true", help="download only missing files anonymously"
    )
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    if args.plan:
        for asset in FILES:
            print(asset.filename, asset.size, asset.sha256, asset.url)
        print(f"{sum(a.size for a in FILES):,} bytes if all files are absent")
        return
    stage(args.assets, fetch=args.fetch)
    print(f"Verified {len(FILES)} files for {REPO}")


if __name__ == "__main__":
    main()
