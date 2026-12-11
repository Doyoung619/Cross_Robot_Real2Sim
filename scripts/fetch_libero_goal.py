#!/usr/bin/env python3
"""Download and verify pinned LIBERO demonstrations (default: LIBERO-Goal, 10 tasks).

--suite picks another LIBERO suite (libero_spatial, libero_object, libero_10, libero_90).
Files go to <root>/libero/<revision[:12]>/<suite>/. Expected sizes and
SHA-256 values come from the Hugging Face tree API (the LFS oid is the file's
SHA-256). Verified files are made read-only for everyone (0444) and listed in
<root>/libero/<revision[:12]>/checksums.sha256 (entries of other suites are kept).
Re-running skips verified files.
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

REPO = "yifengzhu-hf/LIBERO-datasets"
REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
SUITE_SIZES = {"libero_goal": 10, "libero_spatial": 10, "libero_object": 10, "libero_10": 10, "libero_90": 90}
DEFAULT_ROOT = Path("/mnt/data-hdd/cross_robot_real2sim_data")
BLOCK = 4 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_files(revision: str, suite: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/{suite}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    files = [dict(path=item["path"], bytes=item["size"], sha256=item["lfs"]["oid"])
             for item in response.json()
             if item["type"] == "file" and item["path"].endswith(".hdf5")]
    if len(files) != SUITE_SIZES[suite]:
        raise SystemExit(f"Expected {SUITE_SIZES[suite]} {suite} files at {revision}, API lists {len(files)}")
    return sorted(files, key=lambda f: f["path"])


def verified(path: Path, spec: dict) -> bool:
    return path.exists() and path.stat().st_size == spec["bytes"] and sha256(path) == spec["sha256"]


def download(revision: str, spec: dict, target: Path) -> None:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{spec['path']}"
    partial = target.with_suffix(target.suffix + ".partial")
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
    parser.add_argument("--suite", default="libero_goal", choices=sorted(SUITE_SIZES))
    args = parser.parse_args()

    base = args.root / "libero" / args.revision[:12]
    folder = base / args.suite
    folder.mkdir(parents=True, exist_ok=True)
    for directory in (args.root, args.root / "libero", base, folder):
        os.chmod(directory, 0o755)

    files = expected_files(args.revision, args.suite)
    failures = []
    for spec in files:
        target = base / spec["path"]
        started = time.monotonic()
        action = "present"
        if not verified(target, spec):
            if target.exists():
                os.chmod(target, 0o644)
                target.unlink()
            download(args.revision, spec, target)
            action = "downloaded"
            if not verified(target, spec):
                target.unlink()
                failures.append(spec["path"])
                print(json.dumps(dict(file=spec["path"], status="hash_or_size_mismatch")), flush=True)
                continue
        os.chmod(target, 0o444)
        print(json.dumps(dict(file=spec["path"], status=action, bytes=spec["bytes"],
                              sha256=spec["sha256"], seconds=round(time.monotonic() - started, 1))),
              flush=True)

    if failures:
        raise SystemExit(f"{len(failures)} file(s) failed verification: {failures}")
    checksums = base / "checksums.sha256"
    kept = []
    if checksums.exists():
        kept = [line for line in checksums.read_text().splitlines(keepends=True)
                if not line.split("  ", 1)[-1].startswith(f"{args.suite}/")]
        os.chmod(checksums, 0o644)
    entries = kept + [f"{f['sha256']}  {f['path']}\n" for f in files]
    checksums.write_text("".join(sorted(entries, key=lambda line: line.split("  ", 1)[-1])))
    os.chmod(checksums, 0o444)
    print(json.dumps(dict(status="ok", suite=args.suite, root=str(base), files=len(files),
                          bytes=sum(f["bytes"] for f in files))), flush=True)


if __name__ == "__main__":
    sys.exit(main())
