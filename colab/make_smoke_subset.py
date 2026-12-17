# ----------------------------------------------------------------------------------------------
# File: colab/make_smoke_subset.py
# What it is for: makes the small data copy for the ~30 min Colab smoke test: the start of every
# source file (just enough rows for 150/30/20 steps of s1/s2/s3), the held-out files, the
# tokenizer, and its own manifest.
# How to run: python colab\make_smoke_subset.py --dst F:\edgellm_smoke
# ----------------------------------------------------------------------------------------------
"""Small copy of the data for the ~30 min Colab TPU smoke test (laptop).

    python colab\\make_smoke_subset.py --src F:\\edgellm --dst F:\\edgellm_smoke

For each stage it writes the first part of every source file: exactly enough
rows for --stage-steps (default s1=150,s2=30,s3=20, about 0.2 GB), plus the full
held-out files and the tokenizer, and a manifest.json that records the stage
steps (colab_train.py --smoke reads them). The real run is not affected.

The smoke run covers all three context lengths (2k, 4k, 8k), so it shows the
speed and memory of every stage, the stage switches, checkpoints going to Drive
and resuming from Drive.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as LD  # noqa: E402

import manifest as M  # noqa: E402


# Copies the needed part of every file to the smoke folder and writes its manifest (which also
# records the smoke stage lengths).
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=C.DATA_ROOT)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--stage-steps", default="s1=150,s2=30,s3=20")
    a = ap.parse_args(argv)
    src, dst = Path(a.src), Path(a.dst)
    steps = {k: int(v) for k, v in (kv.split("=") for kv in a.stage_steps.split(","))}
    problems, total = [], 0
    for stage in C.STAGE_ORDER:
        L = C.STAGES[stage].seq_len + 1
        rows = LD.rows_per_source(stage, steps[stage] * (C.BATCH_TOKENS // C.STAGES[stage].seq_len))
        for name, p_src in LD.stage_files(src, stage).items():
            need = (rows[name] + 1) * L * 2  # bytes (uint16), one spare row
            have = p_src.stat().st_size if p_src.exists() else 0
            if have < need:
                problems.append(f"{p_src}: {have:,} bytes, smoke subset needs {need:,}")
                continue
            p_dst = dst / "build" / "train" / stage / p_src.name
            p_dst.parent.mkdir(parents=True, exist_ok=True)
            with open(p_src, "rb") as fi, open(p_dst, "wb") as fo:
                left = need
                while left:
                    b = fi.read(min(left, 16 << 20))
                    if not b:
                        break
                    fo.write(b)
                    left -= len(b)
            total += need
    if problems:
        print("not enough data yet for the smoke subset:\n  " + "\n  ".join(problems))
        return 1
    for sub in ("build/heldout", "tokenizer"):
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("*.tmp", "*.partial"))
    M.make(dst, dst / "manifest.json", workers=4, min_age_min=0,
           meta={"stage_steps": a.stage_steps, "smoke": True})
    print(f"smoke subset: {total / 2**30:.2f} GB of training rows in {dst} ({a.stage_steps})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
