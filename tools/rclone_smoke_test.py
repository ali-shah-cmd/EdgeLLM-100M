# ----------------------------------------------------------------------------------------------
# File: tools/rclone_smoke_test.py
# OLD EXPERIMENT, not used any more.
# What it was for: measured rclone upload/download speed to a cloud remote (OneDrive) with a
# random test file, and estimated the time for the full dataset.
# Known bug (left as is): run() passes capture_outputs= (should be capture_output=), so it fails
# when it runs.
# ----------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import subprocess
import tempfile
import time
from pathlib import Path

CHUNK = 1024*1024
FULL_DATASET_GB = 200

# Computes the SHA-256 checksum of a file (to check the copy is identical).
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
        return h.hexdigest()


# Writes a file of random bytes of the given size in MB.
def make_random_file(path: Path, size_mb: int) -> None:
    with open(path, "wb") as f:
        for _ in range(size_mb):
            f.write(os.urandom(CHUNK))


# Runs a command and returns how many seconds it took (has the capture_outputs bug noted at the
# top).
def run(cmd: list[str]) -> float:
    print("  $", " ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_outputs=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(f"rclone failed (exit {proc.returncode})")
    return dt


# Uploads a random file with rclone, downloads it again, checks it is identical, deletes it from
# the remote, and prints the speeds and the estimated full upload time.
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True, help="e.g. onedrive:EdgeLLM")
    ap.add_argument("--size-mb", type=int, default=1024)
    ap.add_argument("--rclone", default="rclone", help="path to the rclone binary")
    ap.add_argument("--chunk", default="100M", help="OneDrive upload chunk size")
    a = ap.parse_args()

    r = a.rclone
    try:
        out = subprocess.run([r, "version"], capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit("rclone not found. Install it (winget install Rclone.Rclone) and reopen the terminal.")
    print(out.splitlines()[0])

    flags = ["--onedrive-chunk-size", a.chunk, "--transfers", "1",
             "--retries", "5", "--low-level-retries", "20", "--stats", "0"]
    remote_file = f"{a.remote.rstrip('/')}/_smoke/test.bin"

    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "src.bin", Path(td) / "dst.bin"
        print(f"creating {a.size_mb} MB random file ...")
        make_random_file(src, a.size_mb)
        want = sha256(src)

        print("uploading ...")
        up = run([r, "copyto", str(src), remote_file, *flags])
        print("downloading ...")
        down = run([r, "copyto", remote_file, str(dst), *flags])
        ok = sha256(dst) == want
        print("cleaning up remote ...")
        run([r, "deletefile", remote_file])

    up_mbs, down_mbs = a.size_mb / up, a.size_mb / down
    print()
    print(f"integrity : {'OK' if ok else 'MISMATCH'}")
    print(f"upload    : {up_mbs:.1f} MB/s  ({up_mbs * 8:.0f} Mbit/s)")
    print(f"download  : {down_mbs:.1f} MB/s")
    hours = FULL_DATASET_GB * 1024 / up_mbs / 3600
    print(f"full {FULL_DATASET_GB} GB upload at this speed: ~{hours:.1f} hours")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()