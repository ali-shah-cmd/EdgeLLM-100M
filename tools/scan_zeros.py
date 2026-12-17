# ----------------------------------------------------------------------------------------------
# File: tools/scan_zeros.py
# What it is for: damage check of the token files. A healthy file never has two 0 tokens in a
# row and no id above the vocabulary size; runs of zeros mean the drive lost data. Read-only, so
# safe while a build runs. Remembers how far it has checked, so repeat runs are fast.
# How to run: python tools\scan_zeros.py --tail-gb 2 --unfinished  (after an SSD disconnect), or
# --full to check everything.
# ----------------------------------------------------------------------------------------------
"""Scan the built token files for damage. Read-only: safe while the build runs.

In a healthy file every document ends with exactly one <|endoftext|> (id 0)
and no document is empty, so two zeros in a row never happen. A run of zeros
means bytes the drive lost were filled with zeros (see build.Store.reload).
Every token id must also be below the vocabulary size.

For each file it checks only the part recorded as saved in
build/state/<source>.json (the build may be appending to the rest), and
reports: the saved size vs the size on disk, every run of 2+ zeros (position
and length), and any token id >= VOCAB_SIZE.

Fast on repeated runs: how far each clean file has been checked is kept in
build/state/scan_progress.json, and the next run reads only the new part.
Saved data never changes, so this is safe; files with problems are always
scanned again in full. Several files are read in parallel.

After a disconnect, --tail-gb 2 is enough and takes seconds: the build only
appends, so only the newest data can be damaged.

Usage (from C:\\Work\\edgellm, venv active):
    python tools\\scan_zeros.py --tail-gb 2 --unfinished   # after a disconnect: running sources only
    python tools\\scan_zeros.py                 # new data only
    python tools\\scan_zeros.py --full          # everything again
    python tools\\scan_zeros.py --source dclm
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgellm_data import config as C  # noqa: E402

CHUNK = 64 * 1024 * 1024  # tokens per read (128 MB)
_lock = threading.Lock()
_bytes_done = [0]


# Reads part of a token file in chunks and finds every run of 2 or more zeros and every id that
# is too big. Returns (zero runs, count of bad ids, whether the last token was 0).
def scan_file(path: Path, n_tokens: int, start: int = 0, prev_zero: bool = False
              ) -> tuple[list[tuple[int, int]], int, bool]:
    """Scan tokens [start, n_tokens). Returns (runs of 2+ zeros as (start, length),
    count of ids >= VOCAB_SIZE, whether the last token scanned is 0).
    prev_zero: whether the token just before `start` is 0 (from the last run)."""
    pairs = []  # token index i where x[i] == 0 and x[i+1] == 0
    bad_ids = 0
    last_zero = prev_zero
    if n_tokens > start:
        buf = np.empty(CHUNK, dtype=np.uint16)
        with open(path, "rb") as f:
            f.seek(start * 2)
            a = start
            while a < n_tokens:
                k = min(CHUNK, n_tokens - a)
                view = buf[:k]
                got = f.readinto(memoryview(view).cast("B"))
                if got != k * 2:
                    raise IOError(f"{path}: short read at token {a:,}")
                # ids < 32768 <=> the top bit is never set: one fast OR over the chunk
                if np.bitwise_or.reduce(view) & 0x8000:
                    bad_ids += int(np.count_nonzero(view >= C.VOCAB_SIZE))
                # Quick test for two zero tokens in a row: read the chunk as 32-bit
                # words at even and at odd token offsets; a 0 word = two zero tokens.
                # Only if one exists (never, in healthy data) find the positions.
                ev = view[:k - k % 2].view(np.uint32)
                od = view[1:1 + (k - 1) // 2 * 2].view(np.uint32) if k > 2 else ev[:0]
                if (last_zero and view[0] == 0) or not ev.all() or not od.all():
                    z = view == 0
                    if last_zero and z[0]:
                        pairs.append(np.array([a - 1]))
                    hit = np.flatnonzero(z[:-1] & z[1:])
                    if len(hit):
                        pairs.append(hit + a)
                last_zero = bool(view[-1] == 0)
                a += k
                with _lock:
                    _bytes_done[0] += k * 2
    runs: list[tuple[int, int]] = []
    if pairs:
        p = np.concatenate(pairs)  # sorted; a run of k zeros gives k-1 consecutive pair indices
        breaks = np.flatnonzero(np.diff(p) != 1)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(p) - 1]])
        runs = [(int(p[s_]), int(p[e_] - p[s_] + 2)) for s_, e_ in zip(starts, ends)]
    return runs, bad_ids, last_zero


# Decides which files and which parts to scan (from the saved build state and the scan
# progress), scans them in parallel with a progress line, prints any damage and saves how far
# each clean file was checked.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--source", nargs="*", help="only these config sources")
    ap.add_argument("--unfinished", action="store_true",
                    help="only sources the build has not finished (the ones a disconnect can damage)")
    ap.add_argument("--full", action="store_true", help="ignore saved progress, scan everything")
    ap.add_argument("--threads", type=int, default=4, help="files read in parallel")
    ap.add_argument("--tail-gb", type=float, default=None,
                    help="after a disconnect: check only the last N GB of each file (plus every "
                         "file's size). A disconnect can only damage the newest data, because "
                         "the build only appends. Example: --tail-gb 2")
    a = ap.parse_args()
    build = Path(a.root) / "build"
    if not (build / "state").is_dir():
        raise SystemExit(f"{build / 'state'} not found: is the drive connected (and still {Path(a.root).anchor})?")
    prog_path = build / "state" / "scan_progress.json"
    progress = {} if a.full or not prog_path.exists() else json.loads(prog_path.read_text(encoding="utf-8"))

    jobs = []  # (rel, path, saved bytes, bytes on disk, start token, prev_zero)
    for s in C.SOURCES:
        if a.source and s.name not in a.source:
            continue
        sp = build / "state" / f"{s.name}.json"
        if not sp.exists():
            continue
        sstate = json.loads(sp.read_text(encoding="utf-8"))
        if a.unfinished and sstate.get("finished"):
            continue
        committed = sstate.get("committed", {})
        for rel, saved in sorted(committed.items()):
            p = build / rel
            have = p.stat().st_size if p.exists() else 0
            pr = progress.get(rel, {})
            start, prev_zero = pr.get("tokens", 0), pr.get("last_zero", False)
            n = min(saved, have) // 2
            if start > n:  # file got shorter than what was checked: redo it
                start, prev_zero = 0, False
            partial = False  # True when the part before `start` was never checked
            if a.tail_gb is not None:
                tail_start = max(0, n - int(a.tail_gb * 1e9 / 2))
                if tail_start > start:
                    start, partial = tail_start, True
                    with open(p, "rb") as f:  # is the token just before the tail a zero?
                        f.seek((start - 1) * 2)
                        prev_zero = start > 0 and f.read(2) == b"\x00\x00"
            jobs.append((rel, p, saved, have, start, prev_zero, partial))

    total = sum(max(0, min(sv, hv) // 2 - st) * 2 for _, _, sv, hv, st, _, _ in jobs)
    mode = (f"last {a.tail_gb:g} GB of each file" if a.tail_gb is not None
            else "everything" if a.full else "new data only; --full to re-check everything")
    print(f"{len(jobs)} files, {total / 1e9:.2f} GB to read ({mode})")

    # Scans one file part (one job) and returns its results.
    def work(job):
        rel, p, saved, have, start, prev_zero, partial = job
        n = min(saved, have) // 2
        runs, bad, last_zero = scan_file(p, n, start, prev_zero)
        return rel, n, saved, have, start, runs, bad, last_zero, partial

    t0 = time.time()
    done_flag = [False]

    # Prints the overall scan speed and progress every few seconds.
    def ticker():
        while not done_flag[0]:
            time.sleep(2)
            el = max(time.time() - t0, 1e-9)
            with _lock:
                d = _bytes_done[0]
            print(f"\r  {100 * d / max(total, 1):5.1f}%  {d / 1e6 / el:6.0f} MB/s", end="", flush=True)

    tk = threading.Thread(target=ticker, daemon=True)
    tk.start()
    # Daemon threads and a sleeping main thread, so Ctrl+C stops the scan at once
    # (on Windows, Ctrl+C cannot interrupt a thread pool's blocking wait).
    results = [None] * len(jobs)
    errors = []
    next_job = iter(range(len(jobs)))
    job_lock = threading.Lock()

    # A worker thread: takes the next job from the list and scans it, until none are left.
    def runner():
        while True:
            with job_lock:
                i = next(next_job, None)
            if i is None:
                return
            try:
                results[i] = work(jobs[i])
            except Exception as e:  # reported after the scan
                errors.append(f"{jobs[i][0]}: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=runner, daemon=True) for _ in range(max(1, a.threads))]
    for t in threads:
        t.start()
    interrupted = False
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.2)
    except KeyboardInterrupt:
        interrupted = True
        print("\nstopped: files finished so far are reported and saved; the rest is checked next run")
    done_flag[0] = True
    if errors:
        print("\nREAD ERRORS (drive disconnected?):\n  " + "\n  ".join(errors))
    results = [r for r in results if r is not None]
    print("\r" + " " * 40 + "\r", end="")

    problems = 0
    for rel, n, saved, have, start, runs, bad, last_zero, partial in results:
        status = "ok"
        if have < saved:
            status = f"SHORT: {have:,} bytes on disk, {saved:,} saved"
        if runs or bad:
            status = (status + "; " if status != "ok" else "") + \
                f"{len(runs)} zero runs ({sum(r[1] for r in runs):,} tokens), {bad:,} bad ids"
        if status != "ok":
            problems += 1
            progress.pop(rel, None)  # always re-scan files with problems
        elif not partial:  # a tail-only check does not count as checked
            progress[rel] = {"tokens": n, "last_zero": last_zero}
        new = n - start
        what = f"last {new / 1e6:,.1f}M checked" if partial else f"{new / 1e6:,.1f}M new"
        print(f"  {rel:<30}{n / 1e6:>10.1f}M tokens ({what})   {status}")
        for r_start, length in runs[:10]:
            print(f"      zero run at token {r_start:,} ({r_start * 2:,} bytes), {length:,} tokens long")
    tmp = prog_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=1), encoding="utf-8")
    os.replace(tmp, prog_path)
    el = max(time.time() - t0, 1e-9)
    print(f"\nread {total / 1e9:.2f} GB in {el:.0f}s ({total / 1e6 / el:.0f} MB/s)")
    if interrupted:
        print(f"INTERRUPTED: {len(results)} of {len(jobs)} files checked")
    print("NO DAMAGE FOUND" if not problems else f"{problems} FILE(S) WITH PROBLEMS: paste this output")
    if interrupted:
        sys.stdout.flush()
        os._exit(1)  # do not wait for the reading threads


if __name__ == "__main__":
    main()
