"""Print the real column names and one sample document for each planned source.

Dataset cards can be wrong or out of date, and some datasets have schema
quirks (DCLM, for example). This shows what the data looks like on YOUR
machine before any filter code is written against it.

Usage (from C:\\edgellm, venv active):
    pip install datasets
    python tools\\peek_sources.py                       # all sources
    python tools\\peek_sources.py fineweb_edu usgpo     # chosen sources
The report is printed and also saved to peek_report.txt
"""
from __future__ import annotations

import sys

from datasets import load_dataset

# name -> (repo id, config name or None, split)
# Entries marked "seen" had their repo (and config) appear in dataset pages I
# looked up. Entries marked "recalled" come from memory and may need correcting.
SOURCES = {
    # web and educational text
    "dclm": ("mlfoundations/dclm-baseline-1.0-parquet", None, "train"),       # seen
    "fineweb_edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),     # seen
    "finepdfs_edu": ("HuggingFaceFW/finepdfs-edu", "eng_Latn", "train"),      # seen
    "cosmopedia": ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train"),  # seen
    # books
    "gutenberg": ("common-pile/project_gutenberg", None, "train"),            # seen
    "pd_books_filtered": ("common-pile/pre_1929_books_filtered", None, "train"),  # seen
    "loc": ("common-pile/library_of_congress", None, "train"),                # seen
    "doab": ("common-pile/doab", None, "train"),                              # seen
    "pressbooks": ("common-pile/pressbooks", None, "train"),                  # seen
    "oercommons": ("common-pile/oercommons", None, "train"),                  # seen
    "libretexts": ("common-pile/libretexts", None, "train"),                  # seen (listed in Common Pile)
    "usgpo": ("common-pile/usgpo", None, "train"),                            # seen
    # science, reference, math, code
    "papers": ("common-pile/peS2o", None, "train"),                           # seen
    "wikipedia": ("wikimedia/wikipedia", "20231101.en", "train"),             # recalled
    "math_finemath": ("HuggingFaceTB/finemath", "finemath-3plus", "train"),   # recalled
    "nemotron_math": ("nvidia/Nemotron-CC-Math-v1", "4plus", "train"),        # recalled, config name may differ
    "python_edu": ("HuggingFaceTB/smollm-corpus", "python-edu", "train"),     # seen (blob ids only, no text)
    "python_edu_mirror": ("jon-tow/starcoderdata-python-edu", None, "train"), # seen (repo exists)
}

lines: list[str] = []


def emit(line: str = "") -> None:
    print(line)
    lines.append(line)


def describe(value) -> str:
    """One-line description of a column value."""
    if isinstance(value, str):
        preview = value[:200].replace("\n", "\\n")
        return f"str, {len(value)} chars: {preview}"
    if isinstance(value, dict):
        return f"dict with keys {list(value.keys())}"
    if isinstance(value, list):
        return f"list of {len(value)}, first items: {value[:3]}"
    return repr(value)[:200]


def peek(name: str) -> None:
    repo, config, split = SOURCES[name]
    emit(f"\n===== {name}  ({repo}, config={config}) =====")
    try:
        ds = load_dataset(repo, config, split=split, streaming=True)
        row = next(iter(ds))
    except Exception as e:  # one broken source must not stop the others
        emit(f"FAILED: {type(e).__name__}: {e}")
        return
    for key, value in row.items():
        emit(f"  {key:<45} {describe(value)}")


def main() -> None:
    # Windows consoles often cannot print every character; avoid crashes.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    names = sys.argv[1:] or list(SOURCES)
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        raise SystemExit(f"Unknown source(s) {unknown}. Choose from {list(SOURCES)}")
    for name in names:
        peek(name)
    with open("peek_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSaved peek_report.txt")


if __name__ == "__main__":
    main()