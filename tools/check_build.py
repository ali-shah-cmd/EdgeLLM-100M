# ----------------------------------------------------------------------------------------------
# File: tools/check_build.py
# What it is for: checks the built data before training, the way the training loader will read
# it: does every source file hold enough tokens for its stage? Also prints a few decoded rows so
# you can read them.
# How to run: python tools\check_build.py  (or --stage s1 --samples 3)
# ----------------------------------------------------------------------------------------------
"""Check the built data before training: sizes, mixture, readable samples.

For every stage it opens the training files exactly as the training loader
does (edgellm_data.loader.StageLoader) and reports, per source, the rows the
stage needs and whether the file holds enough tokens. Then it decodes a few
random rows of each stage and held-out file so you can read them.

Usage (from C:\\Work\\edgellm, venv active):
    python tools\\check_build.py                 # all stages
    python tools\\check_build.py --stage s1 --samples 3
Works while the build is still running (unfinished sources show as SHORT).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as L  # noqa: E402


# For each stage: opens it with the real loader, prints rows needed vs available per source
# (SHORT if not enough), and decodes a few random rows of each stage and held-out file.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--stage", choices=C.STAGE_ORDER)
    ap.add_argument("--samples", type=int, default=2, help="decoded rows per stage and source")
    ap.add_argument("--chars", type=int, default=300, help="characters shown per sample")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKENIZER_PATH))
    rng = np.random.default_rng(0)
    ready = True
    for stage in [a.stage] if a.stage else C.STAGE_ORDER:
        st = C.STAGES[stage]
        rows = L.rows_per_source(stage)
        files = L.stage_files(a.root, stage)
        print(f"\n===== {stage}: {st.shards} shards, {st.tokens / C.B:.2f}B tokens, "
              f"rows of {st.seq_len} (+1)")
        print(f"  {'source':<14}{'share':>7}{'rows':>12}{'need B':>9}{'file B':>9}   status")
        for name in sorted(rows):
            p = files[name]
            have = p.stat().st_size // 2 if p.exists() else 0
            need = rows[name] * (st.seq_len + 1)
            ok = have >= need
            ready &= ok
            share = 100 * rows[name] / sum(rows.values())
            print(f"  {name:<14}{share:>6.2f}%{rows[name]:>12,}{need / C.B:>9.3f}{have / C.B:>9.3f}   "
                  + ("ok" if ok else ("SHORT" if have else "missing")))
        for name in sorted(rows):
            p = files[name]
            if not p.exists() or p.stat().st_size < (st.seq_len + 1) * 2 or not a.samples:
                continue
            m = np.memmap(p, dtype=np.uint16, mode="r")
            n_win = len(m) // (st.seq_len + 1)
            for _ in range(a.samples):
                w = int(rng.integers(n_win))
                ids = m[w * (st.seq_len + 1):(w + 1) * (st.seq_len + 1)].tolist()
                eots = ids.count(0)
                text = tok.decode(ids, skip_special_tokens=False)
                mid = max(0, len(text) // 2 - a.chars // 2)
                print(f"  --- {stage}/{name} window {w:,} ({eots} document ends): "
                      f"{text[mid:mid + a.chars]!r}")
    print("\n===== held out")
    d = Path(a.root) / "build" / "heldout"
    for s in C.SOURCES:
        p = d / f"{s.name}.bin"
        n = p.stat().st_size // 2 if p.exists() else 0
        print(f"  {s.name:<14}{n / 1e6:>8.1f}M tokens")
    print("\nREADY FOR TRAINING" if ready else "\nNOT READY: some stages are short (build still running?)")


if __name__ == "__main__":
    main()
