"""Validate experiment output paths against the configured Linux data mount."""
import os
from pathlib import Path
import subprocess
import sys


def checked_output(value):
    mount = Path(os.environ["CROSS_EMBODIMENT_MOUNT"]).resolve(strict=True)
    root = Path(os.environ["CROSS_EMBODIMENT_RUN_ROOT"]).resolve(strict=True)
    found = subprocess.run(
        ["findmnt", "--mountpoint", str(mount), "-n", "-o", "UUID"],
        check=False, capture_output=True, text=True,
    )
    if found.returncode or mount == mount.parent:
        raise RuntimeError(f"Expected a mounted data volume at {mount}")
    expected_uuid = os.environ.get("CROSS_EMBODIMENT_MOUNT_UUID")
    if expected_uuid and found.stdout.strip() != expected_uuid:
        raise RuntimeError(f"Mounted volume UUID differs at {mount}")
    path = Path(value).resolve()
    existing = path if path.exists() else path.parent
    device = mount.stat().st_dev
    if (not root.is_dir() or not root.is_relative_to(mount) or root.stat().st_dev != device
            or not path.is_relative_to(root) or existing.stat().st_dev != device):
        raise RuntimeError(f"Output must resolve under {root} on the data mount: {path}")
    return path


if __name__ == "__main__":
    print(checked_output(sys.argv[1]))
