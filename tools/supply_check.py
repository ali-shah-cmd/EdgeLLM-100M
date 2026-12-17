# ----------------------------------------------------------------------------------------------
# File: tools/supply_check.py
# What it is for: answers "is there enough data?" BEFORE building. Streams a sample (2,000 rows)
# of every dataset, runs it through the same filters as the build, and estimates whether each
# source can fill its share of every stage. Writes supply_report.txt/.json.
# How to run: see the docstring below. Already done (supply_report4.txt is the final one).
# ----------------------------------------------------------------------------------------------
"""Supply check: can each source fill the plan in config.py?

For every reader (dataset) it streams a shuffled sample, runs each row through
edgellm_data.filters.process (the same filters the real build will use),
and counts what survives, by length. Then, per config source, it fills the
stages backward (s3, then s2, then s1: config.FILL_ORDER) and reports the
tokens each stage needs, the tokens it can get, and any SHORTFALL.

The numbers are an UPPER BOUND: dedup, boilerplate stripping, OCR-noise filters
and Wikipedia stub drops are not in filters.py yet, and token counts use the
chars/4.2 proxy for prose (GPT-2 BPE for math and code) until the tokenizer is
final. Re-run when those exist.

Usage (from C:\\edgellm, venv active):
    pip install datasets tiktoken fasttext-wheel
    python tools\\supply_check.py --lid-model C:\\path\\lid.176.bin   # all readers
    python tools\\supply_check.py dclm pd_books_filtered --docs 500     # chosen readers
    python tools\\supply_check.py --offline                            # redo the math from the cache
    python tools\\supply_check.py --total-docs dclm=2.9e9              # raw size when it cannot be found
    python tools\\supply_check.py --code-min-int-score 3               # try the code fallback
    python tools\\supply_check.py --proxy-only                         # no tiktoken (rough math/code)
Samples are cached in supply_cache\\ (delete a file or use --refresh to re-stream).
Output is printed and saved to supply_report.txt and supply_report.json.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (_SRC_DIR, _REPO_ROOT):
    sys.path.insert(0, str(_p))
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data import readers as R  # noqa: E402
from edgellm_data import supply as S  # noqa: E402

CONFIG_SRC = {s.name: s for s in C.SOURCES}
lines: list[str] = []


# Prints a line and also keeps it for the report file.
def emit(line: str = "") -> None:
    print(line)
    lines.append(line)


# Stand-in for the fastText model when none is given: says every text is English, so the numbers
# are an upper bound.
class AssumeEnglish:
    """Stand-in when no fastText model is given: every document passes."""

    # Always returns 1.0 (fully English).
    def english_score(self, text: str) -> float:
        return 1.0


# ---------------------------------------------------------------- streaming


# Opens a dataset in streaming mode (shuffled, unless it is a sectioned book dataset), trying
# its configs in order. Returns (config used, rows) or (None, None).
def open_stream(rd: R.Reader, a):
    """Return (config used, iterator of rows) or (None, None)."""
    from datasets import load_dataset  # imported here so --offline works without it

    for cfg in rd.configs:
        try:
            ds = load_dataset(rd.repo, cfg, split="train", streaming=True)
            if not rd.group_by and a.shuffle_buffer > 0:
                ds = ds.shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)
            it = iter(ds)
            first = next(it)  # opens the stream now, so a bad config fails here
            return cfg, itertools.chain([first], it)
        except Exception as e:  # one broken config must not stop the others
            emit(f"  config={cfg!r} FAILED: {type(e).__name__}: {e}")
    return None, None


# How many documents the whole dataset has: from --total-docs, else from the dataset's own
# information. Needed to scale the sample up to the full dataset.
def raw_total_docs(name: str, rd: R.Reader, cfg, a) -> int | None:
    """Rows in the dataset: from --total-docs, else the dataset's own metadata."""
    if name in a.total_docs:
        return a.total_docs[name]
    if rd.group_by:
        return None  # rows are sections, not books: give it with --total-docs (in books)
    try:
        from datasets import load_dataset_builder

        splits = load_dataset_builder(rd.repo, cfg).info.splits
        if splits and "train" in splits and splits["train"].num_examples:
            return int(splits["train"].num_examples)
    except Exception:
        pass
    return None


# Joins the sections (chapters) of one book into a single document, in the right order.
def merge_group(rows: list[dict], rd: R.Reader) -> dict:
    if rd.group_order:
        # Sort key: the section number of a row (0 if missing).
        def key(r):
            v = F.get_path(r, rd.group_order)
            return 0 if v is F.MISSING or v is None else v
        rows = sorted(rows, key=key)
    merged = dict(rows[0])
    merged[rd.text_field] = "\n\n".join(
        r[rd.text_field] for r in rows if isinstance(r.get(rd.text_field), str))
    merged["__n_rows__"] = len(rows)
    return merged


# Turns dataset rows into documents. For book datasets stored as sections, it merges
# neighbouring rows of the same book into one document. Also used by the build.
def iter_docs(rows, rd: R.Reader):
    """Rows as documents; for sectioned datasets, adjacent rows of one book are merged."""
    if not rd.group_by:
        yield from rows
        return
    cur_key, cur = None, []
    for row in rows:
        key = F.get_path(row, rd.group_by)
        if cur and key != cur_key:
            yield merge_group(cur, rd)
            cur = []
        cur_key = key
        cur.append(row)
    if cur:
        yield merge_group(cur, rd)


# ---------------------------------------------------------------- sampling


# A text that describes every setting that affects the sample results. If it changes, the cached
# sample is not reused.
def cache_key(src: C.Source, a) -> str:
    rules = (src.min_len, src.s1_cap_exempt, C.CHARS_PER_TOKEN, C.CODE_MIN_INT_SCORE,
             C.FILTER_VERSION, C.TOKENIZER_FINAL, src.lang,
             {k: (v.max_doc_len, v.max_take_per_doc) for k, v in C.STAGES.items()})
    return (f"docs={a.docs};seed={a.seed};buf={a.shuffle_buffer};code_min={a.code_min_int_score};"
            f"proxy={a.proxy_only};lid={bool(a.lid_model)};rules={rules!r}")


# Gets the sample of one dataset: from the cache if it is still valid, otherwise by streaming
# rows and running each through the filters. Records drop reasons and the token length of every
# kept document.
def sample_reader(name: str, rd: R.Reader, a, counter, lid) -> dict | None:
    src = CONFIG_SRC[rd.feeds]
    path = Path(a.cache_dir) / f"{name}.json"
    key = cache_key(src, a)
    if path.exists() and not a.refresh:
        data = json.loads(path.read_text(encoding="utf-8"))
        if name in a.total_docs:  # command line wins over the size stored in the cache
            data["total_docs"] = a.total_docs[name]
        if data.get("key") == key or a.offline:
            return data
        emit(f"  cache for {name} was made with other settings: re-streaming")
    if a.offline:
        return None
    cfg, rows = open_stream(rd, a)
    if rows is None:
        return None
    lid_obj = lid if src.lang.kind == "fasttext" else None
    use_lid = lid_obj if lid_obj is not None else (AssumeEnglish() if src.lang.kind == "fasttext" else None)
    reasons: collections.Counter = collections.Counter()
    kept: list[list[int]] = []  # [row index, tokens]
    ratios: list[float] = []
    group_rows: list[int] = []
    n = 0
    error = None
    try:
        for doc in iter_docs(rows, rd):
            try:
                res = F.process(src, doc, counter, text_field=rd.text_field, lid=use_lid,
                                min_int_score=a.code_min_int_score if src.name == "code" else None)
            except Exception as e:
                reasons[f"error:{type(e).__name__}"] += 1
                res = None
            if "__n_rows__" in doc:
                group_rows.append(doc["__n_rows__"])
            if res is not None:
                if res.keep:
                    kept.append([n, res.tokens])
                    if src.name in F.TokenCounter.EXACT_SOURCES and res.tokens:
                        ratios.append(len(res.text) / res.tokens)
                else:
                    reasons[res.reason] += 1
            n += 1
            if n % 500 == 0:
                print(f"    {name}: {n:,} rows, {len(kept):,} kept", flush=True)
            if n >= a.docs:
                break
    except Exception as e:  # a dropped connection keeps what was read so far
        error = f"{type(e).__name__}: {e}"
    data = {
        "key": key, "feeds": rd.feeds, "config_used": cfg, "rows": n, "kept": kept,
        "reasons": dict(reasons), "error": error,
        "total_docs": raw_total_docs(name, rd, cfg, a),
        "chars_per_token": statistics.mean(ratios) if ratios else None,
        "mean_rows_per_group": statistics.mean(group_rows) if group_rows else None,
        "lid_skipped": src.lang.kind == "fasttext" and lid_obj is None,
    }
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


# ---------------------------------------------------------------- reporting


# How much the amount of long (stage-3) documents varies between 5 parts of the sample. A big
# spread means the estimate is uncertain.
def spread_s3(src: C.Source, data: dict) -> float | None:
    """Relative spread of the stage-3 pool across 5 parts of the sample."""
    rows = data["rows"]
    if rows < 50:
        return None
    parts = [0.0] * 5
    for idx, n in data["kept"]:
        if "s3" in C.eligible_stages(src, n):
            parts[min(4, idx * 5 // rows)] += C.usable_tokens("s3", n)
    mean = statistics.mean(parts)
    return None if mean == 0 else statistics.pstdev(parts) / mean


# Prints the result for one dataset: rows read and kept, drop reasons, and how many tokens each
# stage could get per 1,000 raw documents.
def report_reader(name: str, rd: R.Reader, data: dict) -> None:
    src = CONFIG_SRC[rd.feeds]
    rows, kept = data["rows"], data["kept"]
    emit(f"\n===== {name} -> '{rd.feeds}'  ({rd.repo})  config used: {data['config_used']!r}")
    if data.get("error"):
        emit(f"  STREAM STOPPED EARLY: {data['error']}")
    pct = 100 * len(kept) / rows if rows else 0
    unit = "books" if rd.group_by else "rows"
    emit(f"  {unit} read {rows:,} | kept {len(kept):,} ({pct:.1f}%)")
    if data["reasons"]:
        emit("  dropped: " + ", ".join(f"{k} {v:,}" for k, v in sorted(data["reasons"].items(), key=lambda kv: -kv[1])))
    if data["lid_skipped"]:
        emit("  WARNING: language NOT checked (no --lid-model): the kept share is too high")
    if data.get("mean_rows_per_group") is not None:
        emit(f"  merged {data['mean_rows_per_group']:.1f} rows per book on average (rows of a book "
             f"are assumed to be adjacent; if this is about 1, long books are undercounted)")
    if data.get("chars_per_token"):
        emit(f"  observed {data['chars_per_token']:.2f} chars/token with the exact tokenizer")
    if not rows:
        return
    pools = S.build_pools(src, name, [n for _, n in kept])
    emit(f"  {'may go to (fill order)':<24}{'docs':>8}{'share':>8}   usable tokens per 1,000 raw docs: s3 | s2 | s1")
    for p in pools:
        per = [p.usable[s] / rows * 1000 for s in ("s3", "s2", "s1")]
        emit(f"  {','.join(p.stages):<24}{p.docs:>8,.0f}{100 * p.docs / rows:>7.1f}%   "
             + " | ".join(f"{x:>11,.0f}" for x in per))
    sp = spread_s3(src, data)
    if sp is not None:
        emit(f"  stage-3 pool varies by about {100 * sp:.0f}% across 5 parts of the sample")
    total = data["total_docs"]
    emit(f"  raw docs in the dataset: {total:,}" if total else "  raw docs in the dataset: unknown "
         "(use --total-docs NAME=N)")
    # naive: raw docs needed if this reader alone had to cover a stage
    need_bits = []
    for st in C.FILL_ORDER:
        per_doc = sum(p.usable[st] for p in pools if st in p.stages) / rows
        if per_doc > 0:
            need_bits.append(f"{st} {C.source_tokens(src, st) / per_doc:,.0f}")
    if need_bits:
        emit("  raw docs to read to cover each stage alone (rough): " + ", ".join(need_bits))


# Prints the result for one source: what each stage needs vs what the datasets can give (filling
# s3 first), and any SHORTFALL.
def report_source(src: C.Source, datas: dict[str, dict], result: dict) -> None:
    names = [n for n, r in R.READERS.items() if r.feeds == src.name and r.counts]
    emit(f"\n===== SUPPLY: {src.name}   (readers counted: {', '.join(names)})")
    missing = [n for n in names if n not in datas or not datas[n]["rows"]]
    unknown = [n for n in names if n in datas and not datas[n]["total_docs"]]
    if missing:
        emit(f"  not sampled: {', '.join(missing)}: no supply numbers")
        return
    if unknown:
        emit(f"  raw size unknown for {', '.join(unknown)}: cannot fill stages (see 'raw docs to read' "
             f"above and compare with the dataset card, or pass --total-docs)")
        return
    pools: list[S.Pool] = []
    for n in names:
        d = datas[n]
        pools += S.build_pools(src, n, [t for _, t in d["kept"]], scale=d["total_docs"] / d["rows"])
    alloc = S.allocate(src, pools)
    emit(f"  {'stage':<6}{'need B':>10}{'assigned B':>12}{'shortfall B':>13}")
    for st in C.FILL_ORDER:
        short = alloc.shortfall(st)
        flag = "   <-- SHORT" if short > 0.005 * alloc.need[st] else ""
        emit(f"  {st:<6}{alloc.need[st] / C.B:>10.3f}{alloc.assigned[st] / C.B:>12.3f}"
             f"{short / C.B:>13.3f}{flag}")
    leftover = sum(p.usable[p.stages[0]] * u for p, u in zip(pools, alloc.unused))
    emit(f"  documents no stage needed: about {leftover / C.B:.2f}B tokens "
         f"(each pool counted at its first-choice stage)")
    result[src.name] = {
        "need": alloc.need, "assigned": alloc.assigned,
        "shortfall": {s: alloc.shortfall(s) for s in C.STAGE_ORDER},
        "pools": [{"reader": p.reader, "stages": list(p.stages), "docs": p.docs,
                   "usable": p.usable, "fractions": f, "unused": u}
                  for p, f, u in zip(pools, alloc.fractions, alloc.unused)],
    }


# ---------------------------------------------------------------- main


# Reads options like "dclm=2.9e9" into {"dclm": 2900000000}.
def parse_total(items: list[str]) -> dict[str, int]:
    out = {}
    for it in items:
        name, _, val = it.partition("=")
        out[name] = int(float(val))
    return out


# Reads the options, samples every chosen dataset, prints the per-dataset and per-source
# reports, and saves supply_report.txt and .json.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="reader names (default: all)")
    ap.add_argument("--docs", type=int, default=2000, help="documents per reader")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=1000)
    ap.add_argument("--lid-model", help="path to fastText lid.176.bin / lid.176.ftz")
    ap.add_argument("--total-docs", action="append", default=[], metavar="NAME=N")
    ap.add_argument("--code-min-int-score", type=int, default=None)
    ap.add_argument("--proxy-only", action="store_true", help="skip tiktoken")
    ap.add_argument("--cache-dir", default="supply_cache")
    ap.add_argument("--refresh", action="store_true", help="ignore cached samples")
    ap.add_argument("--offline", action="store_true", help="use cached samples only")
    ap.add_argument("--report", default="supply_report4", help="report file name, no extension")
    a = ap.parse_args()
    a.total_docs = parse_total(a.total_docs)

    unknown = [n for n in a.names if n not in R.READERS]
    if unknown:
        raise SystemExit(f"Unknown reader(s) {unknown}. Choose from {list(R.READERS)}")
    names = a.names or list(R.READERS)

    counter = F.TokenCounter(proxy_only=a.proxy_only)
    lid = F.LanguageID.load(a.lid_model) if a.lid_model else None
    emit(f"supply check: {a.docs:,} docs per reader, seed {a.seed}, tokenizer final: {C.TOKENIZER_FINAL}"
         f", language model: {'yes' if lid else 'NO (upper bound)'}")

    datas: dict[str, dict] = {}
    for name in names:
        rd = R.READERS[name]
        print(f"\nsampling {name} ...", flush=True)
        data = sample_reader(name, rd, a, counter, lid)
        if data is None:
            emit(f"\n===== {name}: no sample (stream failed or nothing cached)")
            continue
        datas[name] = data
        report_reader(name, rd, data)

    result: dict = {}
    feeds = {R.READERS[n].feeds for n in names}
    for src in C.SOURCES:
        if src.name in feeds:
            report_source(src, datas, result)

    with open(a.report + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(a.report + ".json", "w", encoding="utf-8") as f:
        json.dump({"readers": {n: {k: v for k, v in d.items() if k != "kept"} for n, d in datas.items()},
                   "supply": result}, f, indent=1)
    print(f"\nSaved {a.report}.txt and {a.report}.json")
    sys.stdout.flush()
    os._exit(0)  # streaming leaves background threads running


if __name__ == "__main__":
    main()