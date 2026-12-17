# ----------------------------------------------------------------------------------------------
# File: tools/onedrive_smoke_test.py
# OLD EXPERIMENT, not used any more (the project uses Google Drive + rclone).
# What it was for: measured the real upload and download speed of the OneDrive desktop app.
# Windows only.
# ----------------------------------------------------------------------------------------------

# """Smoke test for OneDrive desktop sync.

# Creates a random file, copies it into the locally synced OneDrive folder,
# waits for user confirmation that upload is complete, copies it back,
# compares SHA256, deletes both copies, and estimates 200 GB upload time.

# Usage (Windows):
#     python tools/onedrive_smoke_test.py --remote "C:\\Users\\USER\\OneDrive - Organization\\EdgeLLM" --size-mb 1024
# """
# from __future__ import annotations

# import argparse
# import hashlib
# import os
# import shutil
# import sys
# import tempfile
# import time
# from pathlib import Path

# CHUNK = 1024 * 1024
# FULL_DATASET_GB = 200


# def sha256(path: Path) -> str:
#     h = hashlib.sha256()
#     with open(path, "rb") as f:
#         while block := f.read(CHUNK):
#             h.update(block)
#     return h.hexdigest()


# def make_random_file(path: Path, size_mb: int) -> None:
#     with open(path, "wb") as f:
#         for _ in range(size_mb):
#             f.write(os.urandom(CHUNK))


# def copy_file(src: Path, dst: Path) -> float:
#     start = time.perf_counter()
#     shutil.copyfile(src, dst)
#     return time.perf_counter() - start


# def wait_for_file(path: Path, expected_size: int) -> None:
#     while not path.exists() or path.stat().st_size != expected_size:
#         time.sleep(2)


# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--remote",
#         required=True,
#         help="Local OneDrive synced folder, e.g. C:\\Users\\USER\\OneDrive - Company\\EdgeLLM",
#     )
#     ap.add_argument("--size-mb", type=int, default=1024)
#     a = ap.parse_args()

#     if a.size_mb <= 0:
#         raise SystemExit("--size-mb must be greater than zero")

#     remote = Path(a.remote).expanduser().resolve()

#     if not remote.exists() or not remote.is_dir():
#         raise SystemExit(f"OneDrive folder does not exist: {remote}")

#     test_dir = remote / "_smoke"
#     test_dir.mkdir(parents=True, exist_ok=True)

#     remote_file = test_dir / "test.bin"
#     downloaded_file = test_dir / "test_downloaded.bin"

#     if remote_file.exists() or downloaded_file.exists():
#         raise SystemExit(
#             f"Test files already exist in {test_dir}. "
#             "Remove them manually before running."
#         )

#     with tempfile.TemporaryDirectory() as td:
#         src = Path(td) / "src.bin"

#         print(f"OneDrive folder: {remote}")
#         print(f"Creating {a.size_mb} MiB random file ...")
#         make_random_file(src, a.size_mb)

#         expected_size = src.stat().st_size
#         want = sha256(src)

#         print("\nCopying file into OneDrive sync folder ...")
#         copy_file(src, remote_file)

#         print("\nIMPORTANT:")
#         print("Wait until OneDrive reports that test.bin is fully synced.")
#         input("Press Enter ONLY after upload has completed ... ")

#         if not remote_file.exists() or remote_file.stat().st_size != expected_size:
#             raise SystemExit("Uploaded file is missing or has an incorrect size.")

#         print("\nCopying file back from OneDrive sync folder ...")
#         down = copy_file(remote_file, downloaded_file)

#         print("Verifying SHA256 ...")
#         ok = sha256(downloaded_file) == want

#         print("\nCleaning up test files ...")
#         remote_file.unlink(missing_ok=True)
#         downloaded_file.unlink(missing_ok=True)

#         # Request OneDrive to synchronize the deletions.
#         print("Waiting for OneDrive to synchronize deletion.")
#         input("Press Enter after the deleted files disappear from OneDrive web ... ")

#     if not ok:
#         raise SystemExit("SHA256 MISMATCH")

#     print("\nRESULTS")
#     print(f"Integrity : {'OK' if ok else 'MISMATCH'}")
#     print(f"Upload    : measured through OneDrive sync confirmation")
#     print(f"Download  : {a.size_mb / down:.1f} MiB/s (local sync-folder copy)")
#     print()
#     print("WARNING: The upload measurement is not a network-speed measurement.")
#     print("It includes neither an independently measured upload duration nor")
#     print("a cloud download duration. Local sync-folder copies use local storage.")

#     if not ok:
#         raise SystemExit(1)


# if __name__ == "__main__":
#     main()



"""Measure actual OneDrive desktop-sync upload and download throughput.

Windows only. Requires OneDrive desktop application to be running.

Upload:
    Copies a random file into OneDrive and measures time until sync completes.

Download:
    Requires the uploaded file to be made online-only first.
    Reading it back forces OneDrive to download its contents.

Usage:
    python tools/onedrive_smoke_test.py --remote "C:\\Users\\USER\\OneDrive - Reuna AI" --size-mb 1024
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path

CHUNK = 1024 * 1024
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


# Waits until you press Enter (after OneDrive says it is done) and returns how many seconds that
# took.
def wait_for_confirmation(message: str) -> float:
    print()
    start = time.perf_counter()
    input(message)
    return time.perf_counter() - start


# Copies a random file into OneDrive and times the upload, then reads it back to time the
# download, and checks the checksum.
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remote", required=True, help="OneDrive synced folder")
    ap.add_argument("--size-mb", type=int, default=1024)
    a = ap.parse_args()

    if a.size_mb <= 0:
        raise SystemExit("--size-mb must be positive")

    remote = Path(a.remote).expanduser().resolve()

    if not remote.is_dir():
        raise SystemExit(f"OneDrive folder not found: {remote}")

    test_dir = remote / "_smoke"
    test_dir.mkdir(exist_ok=True)

    remote_file = test_dir / "test.bin"

    if remote_file.exists():
        raise SystemExit(
            f"{remote_file} already exists. Remove it before running."
        )

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.bin"
        dst = Path(td) / "downloaded.bin"

        print(f"OneDrive folder : {remote}")
        print(f"Test size       : {a.size_mb} MiB")
        print(f"Full dataset    : {FULL_DATASET_GB} GB")
        print()

        print("Creating random test file ...")
        make_random_file(src, a.size_mb)
        expected_size = src.stat().st_size
        expected_hash = sha256(src)

        # ------------------------------------------------ UPLOAD
        print("\n========== UPLOAD TEST ==========")
        print("Copying file into OneDrive sync folder ...")

        upload_start = time.perf_counter()
        shutil.copyfile(src, remote_file)

        print("\nWait for OneDrive to finish uploading test.bin.")
        print("Verify the file is visible in OneDrive web.")
        print("Also check that OneDrive reports synchronization complete.")

        upload_wait = wait_for_confirmation(
            "Press Enter when the cloud upload is complete ... "
        )

        upload_elapsed = time.perf_counter() - upload_start

        if not remote_file.exists() or remote_file.stat().st_size != expected_size:
            raise SystemExit("Upload file missing or incorrect size.")

        upload_mibs = a.size_mb / upload_elapsed

        # ------------------------------------------------ DOWNLOAD
        print("\n========== DOWNLOAD TEST ==========")
        print("Now we need to force a genuine cloud download.")
        print()
        print("1. Open the _smoke folder in File Explorer.")
        print("2. Right-click test.bin.")
        print("3. Select 'Free up space'.")
        print("4. Wait until its status becomes a BLUE CLOUD icon.")
        print("5. Do not open the file before starting the test.")
        print()
        print("The blue cloud means the file is online-only.")
        print("The next copy operation will hydrate/download it.")

        input("\nPress Enter ONLY when test.bin shows a blue cloud ... ")

        if dst.exists():
            dst.unlink()

        print("\nDownloading from OneDrive ...")
        download_start = time.perf_counter()

        shutil.copyfile(remote_file, dst)

        download_elapsed = time.perf_counter() - download_start
        download_mibs = a.size_mb / download_elapsed

        print("Download completed.")
        print("Checking SHA256 ...")

        actual_hash = sha256(dst)
        ok = actual_hash == expected_hash

        # ------------------------------------------------ CLEANUP
        print("\n========== CLEANUP ==========")

        remote_file.unlink(missing_ok=True)

        input(
            "Wait until test.bin disappears from OneDrive web, "
            "then press Enter ... "
        )

    # ------------------------------------------------ RESULTS
    print("\n========== RESULTS ==========")

    print(f"Integrity       : {'OK' if ok else 'MISMATCH'}")
    print(f"Upload time     : {upload_elapsed:.2f} seconds")
    print(f"Download time   : {download_elapsed:.2f} seconds")
    print(f"Upload speed    : {upload_mibs:.2f} MiB/s")
    print(f"Download speed  : {download_mibs:.2f} MiB/s")

    # 200 GB means decimal GB, matching the dataset's uint16 size estimate.
    dataset_mib = FULL_DATASET_GB * 1_000_000_000 / (1024 * 1024)

    upload_hours = dataset_mib / upload_mibs / 3600
    download_hours = dataset_mib / download_mibs / 3600

    print()
    print(f"Estimated {FULL_DATASET_GB} GB upload   : {upload_hours:.2f} hours")
    print(f"Estimated {FULL_DATASET_GB} GB download : {download_hours:.2f} hours")

    print()
    print("Note: Upload timing includes local staging and manual confirmation.")
    print("Download timing measures the online-only file hydration and copy.")
    print("Actual sustained 200 GB throughput may differ.")

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
