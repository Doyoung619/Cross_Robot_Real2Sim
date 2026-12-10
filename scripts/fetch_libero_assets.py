#!/usr/bin/env python3
"""Download and verify the pinned LIBERO scene assets (lerobot/libero-assets).

Files go to <root>/libero_assets/<revision[:12]>/. Each file is checked against
the Hugging Face tree API: LFS files by size and SHA-256, plain git files by
size and git blob id (SHA-1 of "blob <size>\\0" + content). Verified files are
made read-only (0444), folders 0755, and every file's SHA-256 is listed in
checksums.sha256. Re-running skips verified files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import requests

REPO = "lerobot/libero-assets"
REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
DEFAULT_ROOT = Path("/mnt/data-hdd/cross_robot_real2sim_data")
BLOCK = 4 * 1024 * 1024


def hashes(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            sha256.update(block)
            blob.update(block)
    return sha256.hexdigest(), blob.hexdigest()


def expected_files(revision: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=true"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    files = []
    for item in response.json():
        if item["type"] != "file" or item["path"] == ".gitattributes":
            continue
        lfs = item.get("lfs")
        files.append(dict(path=item["path"], bytes=item["size"],
                          sha256=lfs["oid"] if lfs else None,
                          git_oid=None if lfs else item["oid"]))
    return sorted(files, key=lambda f: f["path"])


def check(path: Path, spec: dict) -> str | None:
    """Return the file's SHA-256 if it matches the expected size and id, else None."""
    if not path.exists() or path.stat().st_size != spec["bytes"]:
        return None
    sha256, blob = hashes(path)
    if spec["sha256"] is not None:
        return sha256 if sha256 == spec["sha256"] else None
    return sha256 if blob == spec["git_oid"] else None


def download(revision: str, spec: dict, target: Path) -> None:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{spec['path']}"
    partial = target.with_name(target.name + ".partial")
    with requests.get(url, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        with partial.open("wb") as stream:
            for block in response.iter_content(BLOCK):
                stream.write(block)
    partial.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()

    base = args.root / "libero_assets" / args.revision[:12]
    files = expected_files(args.revision)
    started = time.monotonic()
    digests, failures, downloaded = {}, [], 0
    for spec in files:
        target = base / spec["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = check(target, spec)
        if digest is None:
            if target.exists():
                os.chmod(target, 0o644)
                target.unlink()
            download(args.revision, spec, target)
            downloaded += 1
            digest = check(target, spec)
            if digest is None:
                target.unlink()
                failures.append(spec["path"])
                continue
        os.chmod(target, 0o444)
        digests[spec["path"]] = digest

    for directory in [args.root, args.root / "libero_assets", base,
                      *{p for p in base.rglob("*") if p.is_dir()}]:
        os.chmod(directory, 0o755)
    if failures:
        raise SystemExit(f"{len(failures)} file(s) failed verification: {failures[:10]}")
    checksums = base / "checksums.sha256"
    if checksums.exists():
        os.chmod(checksums, 0o644)
    checksums.write_text("".join(f"{digests[f['path']]}  {f['path']}\n" for f in files))
    os.chmod(checksums, 0o444)
    print(json.dumps(dict(status="ok", root=str(base), files=len(files), downloaded=downloaded,
                          bytes=sum(f["bytes"] for f in files),
                          seconds=round(time.monotonic() - started, 1))), flush=True)


if __name__ == "__main__":
    sys.exit(main())
