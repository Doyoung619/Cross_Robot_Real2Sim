#!/usr/bin/env python3
"""Fetch the pinned GR1 model files (not shipped with robosuite 1.4.0).

Downloads the robosuite 1.5.2 wheel from PyPI, checks its SHA-256 against the value
PyPI publishes, and extracts only robosuite/models/assets/robots/gr1/ to
<root>/robot_assets/robosuite-1.5.2/gr1/. The wheel is kept next to it for provenance.
Files are made read-only and listed in checksums.sha256. Re-running skips a verified copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import requests

PACKAGE, VERSION = "robosuite", "1.5.2"
WHEEL = f"{PACKAGE}-{VERSION}-py3-none-any.whl"
MEMBER_PREFIX = "robosuite/models/assets/robots/gr1/"
DEFAULT_ROOT = Path("/mnt/data-hdd/cross_robot_real2sim_data")
BLOCK = 4 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    meta = requests.get(f"https://pypi.org/pypi/{PACKAGE}/{VERSION}/json", timeout=30)
    meta.raise_for_status()
    entry = next(u for u in meta.json()["urls"] if u["filename"] == WHEEL)
    base = args.root / "robot_assets" / f"{PACKAGE}-{VERSION}"
    base.mkdir(parents=True, exist_ok=True)
    wheel = base / WHEEL

    if not (wheel.exists() and sha256(wheel) == entry["digests"]["sha256"]):
        if wheel.exists():
            os.chmod(wheel, 0o644)
            wheel.unlink()
        partial = base / (WHEEL + ".partial")
        with requests.get(entry["url"], stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with partial.open("wb") as stream:
                for block in response.iter_content(BLOCK):
                    stream.write(block)
        if sha256(partial) != entry["digests"]["sha256"]:
            partial.unlink()
            raise SystemExit("Wheel SHA-256 does not match PyPI")
        partial.replace(wheel)
    os.chmod(wheel, 0o444)

    target = base / "gr1"
    files = []
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.namelist():
            if not member.startswith(MEMBER_PREFIX) or member.endswith("/"):
                continue
            relative = member[len(MEMBER_PREFIX):]
            out = target / relative
            data = archive.read(member)
            if out.exists() and out.read_bytes() == data:
                files.append((hashlib.sha256(data).hexdigest(), f"gr1/{relative}"))
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists():
                os.chmod(out, 0o644)
            out.write_bytes(data)
            os.chmod(out, 0o444)
            files.append((hashlib.sha256(data).hexdigest(), f"gr1/{relative}"))
    if not files:
        raise SystemExit(f"No files under {MEMBER_PREFIX} in {WHEEL}")
    for directory in [args.root, args.root / "robot_assets", base, *[p for p in base.rglob("*") if p.is_dir()]]:
        os.chmod(directory, 0o755)
    checksums = base / "checksums.sha256"
    if checksums.exists():
        os.chmod(checksums, 0o644)
    checksums.write_text("".join(f"{d}  {p}\n" for d, p in sorted(files, key=lambda x: x[1])))
    os.chmod(checksums, 0o444)
    print(json.dumps(dict(status="ok", wheel=str(wheel), wheel_sha256=entry["digests"]["sha256"],
                          gr1_files=len(files), root=str(target))))


if __name__ == "__main__":
    sys.exit(main())
