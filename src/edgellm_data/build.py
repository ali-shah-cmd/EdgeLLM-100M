# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/build.py
# What it is for: the core of the data build: for each document it routes to a stage, picks
# held-out documents, removes duplicates and benchmark text, and writes token ids to the .bin
# files. It saves progress after every dataset file, so a crash or unplugged drive loses at most
# one file of work.
# Used by: tools/build_data.py (the command you run).
# ----------------------------------------------------------------------------------------------
"""Core of the data build (tools/build_data.py is the command-line driver).

For every config source, documents are streamed one dataset shard (file) at a
time, filtered with filters.process_batch (the same decisions as the supply
check), and written as uint16 token ids to

    <root>/build/train/<stage>/<source>.bin    stage = s1 | s2 | s3
    <root>/build/heldout/<source>.bin

Each document is its token ids followed by <|endoftext|> (id 0). s2 and s3 take
at most config max_take_per_doc tokens from a document (the rest is unused).

Per document, in order:
  1. stage: the first of its eligible stages (fill order s3, s2, s1) whose
     target is not full yet. None open -> skipped (costs nothing more).
  2. held out: about 1 in 85 documents (by content hash) goes to the held-out
     file until heldout_target() is reached (20M tokens, or 2% of a small
     source); never to training.
  3. exact dedup: a Bloom filter of content hashes (doc_hash). gutenberg and
     pd_books share one filter (same works appear in both); every other source
     has its own. False-positive rate about 0.1%.
  4. decontamination: a document sharing a 20-token window with a benchmark is
     dropped if it is short (<= DECON_CUT_MIN_LEN tokens); a longer one (a book)
     only loses the matching part (+256 tokens each side) and its remaining
     pieces are written as separate documents. Only the part a stage uses is
     checked. The first matches per source are logged to
     state/contaminated_<source>.txt so they can be checked by eye.
  Readers that stopped at their share are reopened when another reader of the
  same source ran out of data (see tools/build_data.py run_source).

Resuming: after each shard the files are flushed and their byte sizes, the
counters and the Bloom filter are saved (state/<source>.json). On start, every
file is cut back to its saved size, so a crash or a pulled drive loses at most
the shard in progress. A shard that fails mid-way is rolled back and retried.

Targets: each stage needs config.source_tokens() tokens (+ MARGIN). A source
with several readers splits what is still needed by READER_WEIGHTS; a reader
that runs out of shards leaves the rest to the next reader.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config as C
from . import filters as F
from .decontam import WINDOW, cut_matches

EOT = 0
MARGIN = 0.003  # write 0.3% more than needed per stage
HELD_OUT_RATE = 3  # first hash byte < 3 -> held out (about 1.2% of documents)
READER_WEIGHTS = {"pd_books_filtered": 0.5, "loc": 0.5,
                  "doab": 0.4, "pressbooks": 0.35, "libretexts": 0.25}
DECON_CUT_MIN_LEN = 8192  # shorter contaminated documents are dropped whole
DECON_LOG_MAX = 40  # matches logged per source per run
DEDUP_GROUP = {"gutenberg": "books", "pd_books": "books"}
SOURCE_ORDER = ["gutenberg"]  # sources processed first; the rest follow config order


# Which duplicate-check group a source belongs to. gutenberg and pd_books share one (the same
# books appear in both); every other source has its own.
def dedup_group(source: str) -> str:
    return DEDUP_GROUP.get(source, source)


# All sources that belong to one duplicate-check group.
def group_sources(group: str) -> list[str]:
    return [s.name for s in C.SOURCES if dedup_group(s.name) == group]


# ---------------------------------------------------------------- Bloom filter


# A Bloom filter: a compact "have I seen this document before?" memory. Very small, very fast,
# and wrong about 0.1% of the time (then a new document is wrongly skipped).
class Bloom:
    """Bloom filter over 16-byte content hashes (k=10, ~14.4 bits per item -> ~0.1% FP)."""

    K = 10

    # Creates an empty filter of the given size (or wraps saved bits).
    def __init__(self, n_bits: int, data: bytearray | None = None):
        self.n_bits = n_bits
        self.bits = data if data is not None else bytearray((n_bits + 7) // 8)

    # Creates a filter big enough for the expected number of documents.
    @classmethod
    def for_items(cls, n_items: int) -> "Bloom":
        return cls(max(1 << 20, int(n_items * 14.4)))

    # The 10 bit positions that represent one document hash.
    def _idx(self, h: bytes):
        a = int.from_bytes(h[:8], "little")
        b = int.from_bytes(h[8:16], "little") | 1
        n = self.n_bits
        return [(a + i * b) % n for i in range(self.K)]

    # True if the hash was (probably) added before, i.e. a duplicate.
    def __contains__(self, h: bytes) -> bool:
        bits = self.bits
        return all(bits[i >> 3] >> (i & 7) & 1 for i in self._idx(h))

    # Remembers a document hash.
    def add(self, h: bytes) -> None:
        bits = self.bits
        for i in self._idx(h):
            bits[i >> 3] |= 1 << (i & 7)

    # Writes the filter to disk safely (temporary file, then rename).
    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(self.n_bits.to_bytes(8, "little"))
            f.write(self.bits)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    # Reads a saved filter from disk.
    @classmethod
    def load(cls, path: Path) -> "Bloom":
        with open(path, "rb") as f:
            n_bits = int.from_bytes(f.read(8), "little")
            return cls(n_bits, bytearray(f.read()))


# Generous estimate of how many documents a duplicate-check group will write, to size its Bloom
# filter.
def bloom_items_estimate(group: str) -> int:
    """Expected documents written for a dedup group (generous: 300 tokens per doc)."""
    toks = sum(C.run_total(s) for s in C.SOURCES if dedup_group(s.name) == group)
    toks += HELD_OUT_TOKENS * len(group_sources(group))
    return int(toks / 300 * 1.2)


HELD_OUT_TOKENS = C.HELD_OUT_TOKENS_PER_SOURCE


# How many held-out tokens to collect for a source: 20M, or 2% of a small source.
def heldout_target(source: str) -> int:
    """20M tokens, or 2% of the source's run total for small sources."""
    src = next(s for s in C.SOURCES if s.name == source)
    return int(min(HELD_OUT_TOKENS, 0.02 * C.run_total(src)))


# ---------------------------------------------------------------- state


# Progress of one source's build: tokens and documents written per stage, held-out tokens, drop
# counts, which dataset files are done, and the saved file sizes.
@dataclass
class SourceState:
    source: str
    written: dict = field(default_factory=lambda: {s: 0 for s in C.STAGE_ORDER})  # tokens incl. EOT
    heldout: int = 0
    docs: dict = field(default_factory=lambda: {s: 0 for s in C.STAGE_ORDER})
    reasons: dict = field(default_factory=dict)  # drop reasons and skip counts
    readers: dict = field(default_factory=dict)  # reader -> {"done": [shard ids], "exhausted": bool, "n_shards": n}
    committed: dict = field(default_factory=dict)  # relative file path -> bytes
    finished: bool = False

    # Turns the progress into a dict for saving as JSON.
    def to_json(self) -> dict:
        return self.__dict__

    # Rebuilds the progress from saved JSON.
    @classmethod
    def from_json(cls, d: dict) -> "SourceState":
        st = cls(d["source"])
        st.__dict__.update(d)
        return st


# How many tokens a source must write per stage (the plan plus a 0.3% margin).
def need(source: str) -> dict[str, int]:
    src = next(s for s in C.SOURCES if s.name == source)
    return {st: int(C.source_tokens(src, st) * (1 + MARGIN)) for st in C.STAGE_ORDER}


# The output side of one source: its open .bin files, its progress file and its Bloom filter.
class Store:
    """Output files, state and Bloom filter of one source."""

    # Sets up the file paths for a source and loads its saved progress.
    def __init__(self, root: Path, source: str):
        self.root = Path(root) / "build"
        self.source = source
        self.state_dir = self.root / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / f"{source}.json"
        self.group = dedup_group(source)
        self.bloom_path = self.state_dir / f"bloom_{self.group}.bin"
        self.files = {st: f"train/{st}/{source}.bin" for st in C.STAGE_ORDER}
        self.files["heldout"] = f"heldout/{source}.bin"
        self._fh: dict = {}
        self.reload()

    # -- loading / rollback
    # Loads saved progress and cuts every output file back to its last saved size (drops
    # half-written work). Stops with an error if a file is SHORTER than saved, because that
    # means the drive lost data.
    def reload(self) -> None:
        self.close()
        if self.state_path.exists():
            self.state = SourceState.from_json(json.loads(self.state_path.read_text(encoding="utf-8")))
        else:
            self.state = SourceState(self.source)
        self.bloom = Bloom.load(self.bloom_path) if self.bloom_path.exists() else \
            Bloom.for_items(bloom_items_estimate(self.group))
        for key, rel in self.files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            size = self.state.committed.get(rel, 0)
            with open(p, "ab") as f:  # create if missing
                pass
            have = p.stat().st_size
            if have < size:
                # The drive lost data that was already recorded as saved (for example
                # a disconnect). truncate() would pad the gap with zeros (= EOT tokens),
                # so stop instead of writing silent garbage.
                self.close()
                raise RuntimeError(
                    f"{p} has {have:,} bytes but {size:,} were saved: data was lost (drive "
                    f"disconnect?). Run tools\\scan_zeros.py and fix this source before resuming.")
            if have > size:  # the unfinished shard of the last run
                with open(p, "r+b") as f:
                    f.truncate(size)
            self._fh[key] = open(p, "ab")

    # Closes the open output files.
    def close(self) -> None:
        for f in self._fh.values():
            f.close()
        self._fh = {}

    # -- writing
    # Appends one document's token ids plus the end-of-document token (0) to a file. Returns the
    # number of tokens written.
    def write(self, key: str, ids) -> int:
        arr = np.empty(len(ids) + 1, dtype=np.uint16)
        arr[:-1] = ids
        arr[-1] = EOT
        self._fh[key].write(arr.tobytes())
        return len(arr)

    # Saves progress safely: flushes the files to disk, records their sizes, saves the Bloom
    # filter and the progress file. Called after every dataset file.
    def commit(self) -> None:
        for key, f in self._fh.items():
            f.flush()
            os.fsync(f.fileno())
            self.state.committed[self.files[key]] = (self.root / self.files[key]).stat().st_size
        self.bloom.save(self.bloom_path)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state.to_json(), indent=1), encoding="utf-8")
        os.replace(tmp, self.state_path)


# ---------------------------------------------------------------- routing


# How many tokens one dataset (reader) of a source should still write per stage, when several
# datasets share a source.
def reader_targets(state: SourceState, reader: str, readers_left: list[str]) -> dict[str, int]:
    """Tokens this reader should still write per stage (readers_left includes `reader`)."""
    nd = need(state.source)
    w = {r: READER_WEIGHTS.get(r, 1.0) for r in readers_left}
    share = w[reader] / sum(w.values())
    return {st: max(0, int((nd[st] - state.written[st]) * share)) for st in C.STAGE_ORDER}


# Picks the first allowed stage (s3, then s2, then s1) that still needs tokens; None if all are
# full.
def pick_stage(stages, written_now: dict, target: dict) -> str | None:
    for st in stages:  # already in fill order
        if written_now[st] < target[st]:
            return st
    return None


# Counters for one processed dataset file: rows read, kept, tokens per stage, held-out tokens,
# characters read and work time.
@dataclass
class ShardResult:
    rows: int = 0
    kept: int = 0
    tokens: dict = field(default_factory=lambda: {s: 0 for s in C.STAGE_ORDER})
    heldout: int = 0
    raw_chars: int = 0  # text characters read from the dataset
    work_s: float = 0.0  # seconds spent filtering/tokenizing/writing (the rest is download)


_logged: dict = {}


# Writes a short readable example of removed benchmark text to state/contaminated_<source>.txt
# (first 40 per source), so it can be checked by eye.
def log_contamination(store: "Store", tokenizer, ids, positions) -> None:
    n = _logged.get(store.source, 0)
    if n >= DECON_LOG_MAX or not hasattr(tokenizer, "decode"):
        return
    _logged[store.source] = n + 1
    p = int(positions[0])
    a, b = max(0, p - 30), min(len(ids), p + 50)
    snippet = tokenizer.decode(list(ids[a:b]), skip_special_tokens=False).replace("\n", " ")
    with open(store.state_dir / f"contaminated_{store.source}.txt", "a", encoding="utf-8") as f:
        f.write(f"[{len(positions)} windows, doc {len(ids):,} tokens] ...{snippet}...\n")


# ---------------------------------------------------------------- per-document work
# Everything that is independent per document runs in worker processes when a
# pool is given: cleaning, normalize(), fastText, tokenizing, the content hash
# and the benchmark matches. The main process only downloads, routes, dedups
# (Bloom filter), cuts and writes, in the original order, so the output is the
# same with or without a pool.
# The result of the per-document work done in a worker: drop reason, hash, token ids, allowed
# stages and benchmark match positions.
@dataclass
class Prepared:
    reason: str  # "" = kept
    hash: bytes | None = None
    ids: np.ndarray | None = None  # uint16 token ids
    stages: tuple = ()
    matches: np.ndarray | None = None  # benchmark window starts (token index), or None


# Does all the per-document work for a batch of rows (filter, clean, tokenize, hash, find
# benchmark matches). Can run in a worker process.
def prepare_docs(src: C.Source, rows: list[dict], tokenizer, lid, decon, *, text_field: str,
                 min_int_score) -> list[Prepared]:
    out = []
    for r, ids in F.process_batch(src, rows, tokenizer, text_field=text_field, lid=lid,
                                  min_int_score=min_int_score):
        if not r.keep:
            out.append(Prepared(r.reason))
            continue
        arr = np.asarray(ids, dtype=np.uint16)
        out.append(Prepared("", F.doc_hash(r.text), arr, r.stages,
                            decon.matches(arr) if decon is not None else None))
    return out


_W = {}  # per worker process: tokenizer, lid, decon


# Runs once in each worker process: loads the tokenizer, fastText model and benchmark set (from
# file paths) for that worker.
def worker_init(lid, tokenizer, decon) -> None:
    """Each of lid / tokenizer / decon is a file path, an object, or None."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # the workers are the parallelism
    if isinstance(tokenizer, (str, Path)):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer))
    if isinstance(lid, (str, Path)):
        lid = F.LanguageID.load(lid)
    if isinstance(decon, (str, Path)):
        from .decontam import Decontaminator

        decon = Decontaminator.load(decon)
    _W.update(tok=tokenizer, lid=lid, decon=decon)


# What a worker process runs for one batch: prepare_docs() with the worker's loaded models.
def worker_prepare(source: str, rows: list[dict], text_field: str, min_int_score) -> list[Prepared]:
    src = next(s for s in C.SOURCES if s.name == source)
    return prepare_docs(src, rows, _W["tok"], _W["lid"], _W["decon"], text_field=text_field,
                        min_int_score=min_int_score)


CHUNK_CHARS = 4_000_000  # a chunk sent to a worker: at most this much text ...


# Processes one dataset file: reads its rows in batches, sends them to workers (or does them
# here), then routes, deduplicates, decontaminates and writes each kept document in the original
# order. Stops early when this reader's targets are full.
def process_shard(store: Store, src: C.Source, docs_iter, tokenizer, *, text_field: str,
                  lid, decon, target: dict, reader_written: dict, batch_size: int = 256,
                  min_int_score: int | None = None, pool=None, inflight: int = 16) -> ShardResult:
    """Filter, route and write one shard. reader_written is updated in place.
    pool: a concurrent.futures executor whose workers ran worker_init (or None:
    everything runs here with tokenizer, lid and decon)."""
    st_ = store.state
    res = ShardResult()
    reasons = st_.reasons
    held_target = heldout_target(src.name)

    # Takes the prepared documents of one batch and, in order, sends each one to held-out or a
    # stage, skips duplicates, removes benchmark text and writes it.
    def handle(results: list[Prepared]):
        for d in results:
            res.rows += 1
            if d.reason:
                reasons[d.reason] = reasons.get(d.reason, 0) + 1
                continue
            res.kept += 1
            h = d.hash
            to_heldout = st_.heldout < held_target and h[0] < HELD_OUT_RATE
            stage = None if to_heldout else pick_stage(d.stages, reader_written, target)
            if not to_heldout and stage is None:
                reasons["skip_stage_full"] = reasons.get("skip_stage_full", 0) + 1
                continue
            if h in store.bloom:
                reasons["dup"] = reasons.get("dup", 0) + 1
                continue
            cap = 65_536 if to_heldout else C.STAGES[stage].max_take_per_doc
            used = d.ids if cap is None else d.ids[:cap]
            pieces = [used]
            if d.matches is not None:
                pos = d.matches[d.matches + WINDOW <= len(used)]
                if len(pos):
                    log_contamination(store, tokenizer, used, pos)
                    if len(used) <= DECON_CUT_MIN_LEN:
                        reasons["contaminated"] = reasons.get("contaminated", 0) + 1
                        continue
                    reasons["decontam_cut"] = reasons.get("decontam_cut", 0) + 1
                    pieces = cut_matches(used, pos)
                    if not pieces:
                        continue
            store.bloom.add(h)
            n = sum(store.write("heldout" if to_heldout else stage, piece) for piece in pieces)
            if to_heldout:
                st_.heldout += n
                res.heldout += n
                continue
            st_.written[stage] += n
            st_.docs[stage] += 1
            reader_written[stage] += n
            res.tokens[stage] += n

    # True when this reader has written all it needs in every stage.
    def full():
        return all(reader_written[s] >= target[s] for s in C.STAGE_ORDER)

    from collections import deque

    pending: deque = deque()

    # Waits for the oldest batch sent to a worker and handles its result.
    def drain_one():
        t0 = time.perf_counter()  # time waiting for workers + routing + writing
        handle(pending.popleft().result())
        res.work_s += time.perf_counter() - t0

    # Sends a batch to a worker (or processes it right here when there is no worker pool),
    # keeping a limited number of batches in flight.
    def submit(batch):
        if pool is None:
            t0 = time.perf_counter()
            handle(prepare_docs(src, batch, tokenizer, lid, decon, text_field=text_field,
                                min_int_score=min_int_score))
            res.work_s += time.perf_counter() - t0
            return
        pending.append(pool.submit(worker_prepare, src.name, batch, text_field, min_int_score))
        while len(pending) >= inflight:
            drain_one()

    batch, chars = [], 0
    for doc in docs_iter:
        t = doc.get(text_field)
        n = len(t) if isinstance(t, str) else 0
        res.raw_chars += n
        batch.append(doc)
        chars += n
        if len(batch) >= batch_size or chars >= CHUNK_CHARS:
            submit(batch)
            batch, chars = [], 0
            if full():
                break  # this reader is done: stop reading the shard
    if batch and not full():
        submit(batch)
    while pending:
        drain_one()
    return res

