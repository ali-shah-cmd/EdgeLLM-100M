# ----------------------------------------------------------------------------------------------
# File: tools/peek_sources.py
# What it is for: shows what every dataset really looks like (its columns and a few sample rows)
# and whether the columns our code expects exist. Used while writing the filters. Output:
# peek_report.txt.
# How to run: python tools\peek_sources.py  (or --check-config, no network).
# ----------------------------------------------------------------------------------------------
"""Print the real columns and sample documents for every reader in readers.py.

Dataset cards can be wrong or out of date, and some datasets have schema
quirks. This shows what the data looks like on YOUR machine before any filter
code is written against it. The table of datasets lives in
src/edgellm_data/readers.py (shared with supply_check.py).
  * every config source must be covered by at least one reader
    (`--check-config` verifies this without any network);
  * each reader lists the columns our code relies on (`expect`), and the report
    says OK or MISSING for each one, with the sample value;
  * rows are shuffled, so the sample is not just the first row of file 1.

Usage (from C:\\edgellm, venv active):
    pip install datasets
    python tools\\peek_sources.py                          # all readers
    python tools\\peek_sources.py fineweb_edu libretexts    # chosen readers
    python tools\\peek_sources.py --n 3 --seed 1            # 3 random rows each
    python tools\\peek_sources.py --check-config            # offline coverage check
The report is printed and also saved to peek_report.txt
"""
from __future__ import annotations

import argparse
import collections
import itertools
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"  # the package may sit under src/ (src layout) or at the repo root
for _p in (_SRC_DIR, _REPO_ROOT):
    sys.path.insert(0, str(_p))
from edgellm_data import config as C  # noqa: E402
from edgellm_data.readers import READERS, Reader  # noqa: E402

lines: list[str] = []
_MISSING = object()


# Prints a line and also keeps it for the report file.
def emit(line: str = "") -> None:
    print(line)
    lines.append(line)


# A short text version of any value (for printing).
def short(value, n: int = 80) -> str:
    return repr(value)[:n]


# A one-line description of a column value: its type, size and the start of its content.
def describe(value) -> str:
    """One-line description of a column value."""
    if isinstance(value, str):
        return f"str, {len(value)} chars: {value[:200]!r}"
    if isinstance(value, dict):
        return "dict: " + ", ".join(f"{k}={short(v)}" for k, v in value.items())
    if isinstance(value, list):
        if value and all(isinstance(v, str) for v in value):
            top = collections.Counter(value).most_common(4)
            return f"list of {len(value)} str, most common: {top}"
        return f"list of {len(value)}, first items: {value[:3]}"
    return repr(value)[:200]


# Reads a value from a nested row by a dotted name like "metadata.year".
def get_path(row: dict, path: str):
    """Look up 'a.b' in nested dicts; return _MISSING when absent."""
    cur = row
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


# Describes all columns of one row and says OK or MISSING for each column the code relies on.
def report_row(p: Reader, row: dict) -> list[str]:
    """Lines describing one row and whether the expected columns exist."""
    out = [f"  {key:<30} {describe(value)}" for key, value in row.items()]
    text = row.get(p.text_field)
    if isinstance(text, str):
        est = f", ~{C.est_tokens(len(text)):,} est. tokens at {C.CHARS_PER_TOKEN} chars/token"
        out.append(f"  -> {p.text_field}: {len(text):,} chars{est}")
    for col in p.expect:
        val = get_path(row, col)
        out.append(f"  check {col:<28} " + ("MISSING" if val is _MISSING else f"OK  {short(val, 60)}"))
    return out


# Opens one dataset (shuffled sample) and prints a few rows with report_row().
def peek(name: str, n: int, buffer: int, seed: int) -> None:
    from datasets import load_dataset  # imported here so --check-config works offline

    p = READERS[name]
    emit(f"\n===== {name} -> config source '{p.feeds}'  ({p.repo})  [{p.note}]")
    rows, used = None, None
    for cfg in p.configs:
        try:
            ds = load_dataset(p.repo, cfg, split="train", streaming=True)
            if buffer > 0:
                ds = ds.shuffle(seed=seed, buffer_size=buffer)
            rows, used = list(itertools.islice(iter(ds), n)), cfg
            break
        except Exception as e:  # one broken source must not stop the others
            emit(f"  config={cfg!r} FAILED: {type(e).__name__}: {e}")
    if rows is None:
        emit("  FAILED: no config loaded")
        return
    emit(f"  config used: {used!r}")
    for i, row in enumerate(rows):
        emit(f"  --- row {i}")
        for line in report_row(p, row):
            emit(line)


# Checks that every source in config.py has at least one dataset in readers.py, and that every
# dataset feeds a real source.
def check_config() -> bool:
    """Every config source must be fed by at least one reader, and vice versa."""
    wanted = {s.name for s in C.SOURCES}
    fed = {p.feeds for p in READERS.values()}
    ok = True
    for name in sorted(wanted - fed):
        emit(f"CONFIG SOURCE WITHOUT A READER: {name}")
        ok = False
    for name in sorted(fed - wanted):
        emit(f"READER FEEDS A SOURCE NOT IN CONFIG: {name}")
        ok = False
    if ok:
        emit(f"config coverage OK: {len(wanted)} sources, {len(READERS)} readers")
    return ok


# Reads the options, then checks the config and/or peeks at the chosen datasets and saves the
# report.
def main() -> None:
    # Windows consoles often cannot print every character; avoid crashes.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--n", type=int, default=2, help="rows per reader")
    ap.add_argument("--shuffle-buffer", type=int, default=100, help="0 = first rows, no shuffle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-config", action="store_true", help="offline coverage check only")
    a = ap.parse_args()

    ok = check_config()
    if a.check_config:
        raise SystemExit(0 if ok else 1)
    unknown = [n for n in a.names if n not in READERS]
    if unknown:
        raise SystemExit(f"Unknown reader(s) {unknown}. Choose from {list(READERS)}")
    for name in a.names or list(READERS):
        peek(name, a.n, a.shuffle_buffer, a.seed)
    with open("peek_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSaved peek_report.txt")
    # Streaming leaves background download threads running; they print harmless
    # socket errors at shutdown. The report is already saved, so exit now.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()