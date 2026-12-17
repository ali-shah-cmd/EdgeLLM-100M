# ----------------------------------------------------------------------------------------------
# File: colab/manifest.py
# What it is for: makes and checks manifest.json, the list of every data file with its size and
# SHA-256 checksum. Made once on the laptop; Colab uses it to check every copied file.
# How to run: python colab\manifest.py make --root F:\edgellm  (or verify ...)
# ----------------------------------------------------------------------------------------------
"""sha256 manifest of the training data, made on the laptop and checked in Colab.

  make (laptop, after the build has finished):
    python colab\\manifest.py make --root F:\\edgellm
  writes F:\\edgellm\\manifest.json with size + sha256 of every file under
  build\\train, build\\heldout and tokenizer. Re-running is cheap: files whose size
  and modification time did not change keep their old hash (so after an SSD
  disconnect just run it again). Files changed in the last --min-age minutes are
  skipped with a warning (a build is probably still writing them).

  verify (anywhere; colab_train.py also checks every file while copying it):
    python colab/manifest.py verify --root /content/edgellm_data --manifest manifest.json [--stage s1]

Paths in the manifest are relative to the root, with forward slashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

CHUNK = 16 << 20
INCLUDE = ("build/train/", "build/heldout/", "tokenizer/")


# Computes the SHA-256 checksum of a file.
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# Finds the data files to list: the .bin files under build/train and build/heldout, and the
# tokenizer files.
def list_files(root: Path) -> dict[str, Path]:
    out = {}
    for sub in ("build/train", "build/heldout", "tokenizer"):
        d = root / sub
        if not d.exists():
            continue
        for p in d.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if rel.startswith("build/") and not rel.endswith(".bin"):
                continue  # build state files etc.: training reads only the .bin files
            if p.name.endswith((".tmp", ".partial")):
                continue
            out[rel] = p
    return dict(sorted(out.items()))


# Makes or updates the manifest. Files whose size and date did not change keep their old
# checksum (fast re-runs); files changed in the last few minutes are skipped (a build may still
# be writing them). Saves progress as it goes.
def make(root: Path, out: Path, workers: int, min_age_min: float, meta: dict | None = None,
         quiet: bool = False) -> dict:
    old = {}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8")).get("files", {})
    files = list_files(root)
    now = time.time()
    entries, todo, skipped = {}, [], []
    for rel, p in files.items():
        st = p.stat()
        if now - st.st_mtime < min_age_min * 60:
            skipped.append(rel)
            continue
        prev = old.get(rel)
        if prev and prev["size"] == st.st_size and abs(prev["mtime"] - st.st_mtime) < 1e-3:
            entries[rel] = prev
        else:
            todo.append(rel)
            entries[rel] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": None}
    total = sum(entries[r]["size"] for r in todo)
    if not quiet:
        print(f"{len(files)} files, {len(todo)} to hash ({total / 2**30:.1f} GB), "
              f"{len(entries) - len(todo)} unchanged", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(sha256_file, str(files[rel])): rel
                for rel in sorted(todo, key=lambda r: entries[r]["size"])}  # small files first
        for fut in as_completed(futs):  # report + save each file as soon as it is done
            rel = futs[fut]
            entries[rel]["sha256"] = fut.result()
            done += entries[rel]["size"]
            if not quiet:
                el = time.time() - t0
                print(f"  {rel}  {entries[rel]['size'] / 2**30:.2f} GB  "
                      f"[{done / 2**30:.1f}/{total / 2**30:.1f} GB, {done / max(el, 1e-6) / 2**20:.0f} MB/s]",
                      flush=True)
            # save as we go: an SSD disconnect does not lose finished hashes
            _write(out, root, entries, meta, partial=True)
    _write(out, root, entries, meta)
    if skipped:
        print("SKIPPED (changed in the last %g min, still being written?):\n  " % min_age_min
              + "\n  ".join(skipped))
    if not quiet:
        print(f"wrote {out}: {len(entries)} files, "
              f"{sum(e['size'] for e in entries.values()) / 2**30:.1f} GB")
    return {"files": entries}


# Writes the manifest file safely (temporary name, then rename).
def _write(out: Path, root: Path, entries: dict, meta: dict | None, partial: bool = False) -> None:
    done = {k: v for k, v in entries.items() if v.get("sha256")}
    obj = {"version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(root),
           "meta": meta or {}, "files": dict(sorted(done.items()))}
    tmp = out.with_name(out.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, out)


# Checks files against the manifest (size and checksum). Returns the number of bad files.
def verify(root: Path, manifest: Path, stage: str | None, workers: int) -> int:
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    sel = {r: e for r, e in files.items()
           if stage is None or r.startswith(f"build/train/{stage}/") or not r.startswith("build/train/")}
    bad = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {}
        for rel, e in sel.items():
            p = root / rel
            if not p.exists():
                print(f"MISSING {rel}")
                bad += 1
            elif p.stat().st_size != e["size"]:
                print(f"SIZE    {rel}: {p.stat().st_size:,} != {e['size']:,}")
                bad += 1
            else:
                futs[rel] = ex.submit(sha256_file, str(p))
        for rel, f in futs.items():
            ok = f.result() == sel[rel]["sha256"]
            print(f"{'ok     ' if ok else 'SHA256 '} {rel}")
            bad += not ok
    print("ALL OK" if not bad else f"{bad} PROBLEM(S)")
    return 1 if bad else 0


# Reads the options and runs make or verify.
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="sha256 manifest of the EdgeLLM data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--root", required=True, help=r"data root, e.g. F:\edgellm")
    m.add_argument("--out", default=None, help="default <root>/manifest.json")
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--min-age", type=float, default=10.0, help="skip files changed in the last N minutes")
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    v.add_argument("--manifest", required=True)
    v.add_argument("--stage", default=None, help="check only this stage's training files (+ held-out)")
    v.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        root = Path(a.root)
        make(root, Path(a.out) if a.out else root / "manifest.json", a.workers, a.min_age)
        return 0
    return verify(Path(a.root), Path(a.manifest), a.stage, a.workers)


if __name__ == "__main__":
    sys.exit(main())
