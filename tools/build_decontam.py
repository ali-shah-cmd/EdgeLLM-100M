# ----------------------------------------------------------------------------------------------
# File: tools/build_decontam.py
# What it is for: builds the set of benchmark text fingerprints (decontam.npy) that the build
# uses to remove benchmark questions from the training data. Run once, before the build.
# How to run: python tools\build_decontam.py
# ----------------------------------------------------------------------------------------------
"""Build the benchmark hash set used by build_data.py to decontaminate.

Downloads the evaluation splits (never train) of the benchmarks below, takes
every string in each row (question, context, choices, answers) plus all of
them joined, normalizes and tokenizes them like training text, and saves the
20-token window hashes to <root>\\decontam\\decontam.npy. Windows that are
mostly digits and punctuation ("1, 2, 3, 4, ...") are left out: they match
ordinary text everywhere. Benchmarks that fail
to load are reported and skipped; add your own with --extra.

Default set (SmolLM-style evaluation): HellaSwag, ARC-Easy, ARC-Challenge,
PIQA, WinoGrande, OpenBookQA, CommonsenseQA, MMLU, GSM8K.

Usage (from C:\\Work\\edgellm, venv active):
    python tools\\build_decontam.py
    python tools\\build_decontam.py --extra google/boolq:None:validation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
import supply_check as SC  # noqa: E402,F401  (sets up sys.path for edgellm_data)
from edgellm_data import config as C  # noqa: E402
from edgellm_data.decontam import Decontaminator, benchmark_hashes, word_token_mask  # noqa: E402
from edgellm_data.normalize import normalize  # noqa: E402

os.environ.setdefault("HF_HOME", str(Path(C.DATA_ROOT) / "hf_cache"))

# name, repos tried in order, config, eval splits
BENCHMARKS = [
    ("hellaswag", ["Rowan/hellaswag"], None, ["validation", "test"]),
    ("arc_easy", ["allenai/ai2_arc"], "ARC-Easy", ["validation", "test"]),
    ("arc_challenge", ["allenai/ai2_arc"], "ARC-Challenge", ["validation", "test"]),
    ("piqa", ["ybisk/piqa", "baber/piqa"], None, ["validation", "test"]),
    ("winogrande", ["allenai/winogrande"], "winogrande_xl", ["validation", "test"]),
    ("openbookqa", ["allenai/openbookqa"], "main", ["validation", "test"]),
    ("commonsense_qa", ["tau/commonsense_qa"], None, ["validation", "test"]),
    ("mmlu", ["cais/mmlu"], "all", ["dev", "validation", "test"]),
    ("gsm8k", ["openai/gsm8k"], "main", ["test"]),
]


# Collects every piece of text inside a dataset row, also from nested lists and dicts.
def strings(x) -> list[str]:
    if isinstance(x, str):
        return [x] if x.strip() else []
    if isinstance(x, dict):
        return [s for v in x.values() for s in strings(v)]
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in strings(v)]
    return []


# All texts of one benchmark row, plus all of them joined together.
def row_texts(row: dict) -> list[str]:
    parts = strings(row)
    return parts + [" ".join(parts)]


# Loads one benchmark split (e.g. the test set), trying the given repository names in order
# until one works.
def load_split(repos, cfg, split):
    from datasets import load_dataset

    last = None
    for repo in repos:
        try:
            return repo, load_dataset(repo, cfg, split=split)
        except Exception as e:
            last = f"{repo}: {type(e).__name__}: {str(e)[:150]}"
    raise RuntimeError(last)


# Loads each benchmark's evaluation split, cleans and tokenizes the texts like training text,
# makes the 20-token window hashes (skipping number/punctuation-only windows) and saves them to
# <root>\decontam\decontam.npy.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--extra", action="append", default=[], metavar="REPO:CONFIG:SPLIT",
                    help="additional benchmark split (CONFIG may be None)")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKENIZER_PATH))
    word_mask = word_token_mask(tok, tok.get_vocab_size())
    bench = list(BENCHMARKS)
    for e in a.extra:
        repo, cfg, split = e.split(":")
        bench.append((repo, [repo], None if cfg == "None" else cfg, [split]))
    all_h, report = [], {}
    for name, repos, cfg, splits in bench:
        for split in splits:
            key = f"{name}/{split}"
            try:
                repo, ds = load_split(repos, cfg, split)
            except Exception as e:
                print(f"  {key}: SKIPPED ({e})")
                report[key] = f"skipped: {e}"
                continue
            texts = [t for row in ds for t in row_texts(row)]
            h = benchmark_hashes(texts, tok, normalize, word_mask)
            all_h.append(h)
            report[key] = {"repo": repo, "rows": len(ds), "windows": int(len(h))}
            print(f"  {key}: {len(ds):,} rows, {len(h):,} windows ({repo})")
    if not all_h:
        raise SystemExit("no benchmark loaded")
    out = Path(a.root) / "decontam"
    out.mkdir(parents=True, exist_ok=True)
    d = Decontaminator(np.concatenate(all_h))
    d.save(out / "decontam.npy")
    (out / "decontam.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved {out / 'decontam.npy'}: {len(d):,} unique windows")
    skipped = [k for k, v in report.items() if isinstance(v, str)]
    if skipped:
        print("SKIPPED (not decontaminated against): " + ", ".join(skipped))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
