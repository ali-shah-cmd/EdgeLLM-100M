"""Probe: can a script free a synced OneDrive file and detect that it is online-only?

Writes a random file into the synced folder, marks it online-only with
`attrib +U -P`, then polls its Windows file attributes until OneDrive has
turned it into an online-only placeholder. Prints how long that took and how
much local disk space came back.

Usage (Windows):
    python tools\\onedrive_free_probe.py --remote "C:\\Users\\USER\\OneDrive - Org" --size-mb 512
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

CHUNK = 1024 * 1024
# Windows file attribute bits that mark an online-only placeholder.
RECALL_ON_OPEN = 0x00040000
RECALL_ON_DATA_ACCESS = 0x00400000


def is_online_only(path: Path) -> bool:
    # os.stat only reads metadata, so it does not download the file.
    attrs = os.stat(path).st_file_attributes
    return bool(attrs & (RECALL_ON_OPEN | RECALL_ON_DATA_ACCESS))


def free_up(path: Path) -> None:
    # +U = unpinned (may be online-only), -P = not pinned (do not keep on device).
    subprocess.run(["attrib", "+U", "-P", str(path)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True, help="OneDrive synced folder")
    ap.add_argument("--size-mb", type=int, default=512)
    ap.add_argument("--timeout-min", type=int, default=60)
    a = ap.parse_args()

    folder = Path(a.remote).expanduser().resolve() / "_probe"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / "probe.bin"
    if f.exists():
        raise SystemExit(f"{f} already exists. Remove it first.")

    free_before = shutil.disk_usage(folder).free
    print(f"Writing {a.size_mb} MiB into {folder} ...")
    with open(f, "wb") as out:
        for _ in range(a.size_mb):
            out.write(os.urandom(CHUNK))
    free_after_write = shutil.disk_usage(folder).free

    print("Marking file online-only (attrib +U -P) ...")
    free_up(f)

    t0 = time.perf_counter()
    deadline = t0 + a.timeout_min * 60
    while not is_online_only(f):
        if time.perf_counter() > deadline:
            raise SystemExit("Timed out: file never became online-only.")
        time.sleep(5)
    elapsed = time.perf_counter() - t0
    free_after_free = shutil.disk_usage(folder).free

    mib = 1024 * 1024
    print("\nRESULTS")
    print(f"Became online-only after : {elapsed:.0f} s")
    print(f"Disk freed by write+free : {(free_after_write - free_before) / mib:.0f} MiB used, "
          f"{(free_after_free - free_after_write) / mib:.0f} MiB returned")
    print("Check OneDrive web: probe.bin should be present with the full size.")
    input("Then press Enter to delete it ... ")
    f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()