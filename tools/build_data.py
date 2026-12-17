# ----------------------------------------------------------------------------------------------
# File: tools/build_data.py
# What it is for: the command that BUILDS the training data. For each source it streams (or
# downloads) the Hugging Face dataset file by file, runs every document through the filters, and
# writes the token files (src/edgellm_data/build.py does the per-document work). Can be stopped
# at any time; the same command resumes.
# How to run: see the docstring below (e.g. python tools\build_data.py --lid-model
# model\language-id\lid.176.bin).
# ----------------------------------------------------------------------------------------------
"""Build the training data: stream, filter, dedup, decontaminate, tokenize, write.

See src/edgellm_data/build.py for what happens to each document. Output goes
to <root>\\build (root = config.DATA_ROOT, F:\\edgellm by default):
    train\\s1|s2|s3\\<source>.bin    uint16 token ids, each document ends with id 0
    heldout\\<source>.bin
    state\\<source>.json, bloom_<group>.bin   progress, for resuming

Datasets are streamed one shard (file) at a time in a fixed random order, so
nothing is downloaded in full and the files used are spread over the dataset.
The run can be stopped at any time (Ctrl+C, crash, unplugged drive) and the
same command resumes; at most the shard in progress is redone.

Usage (from C:\\Work\\edgellm, venv active, F: plugged in, HF_HOME=F:\\hf_cache):
    python tools\\build_decontam.py                         # once, before the build
    python tools\\build_data.py --lid-model model\\language-id\\lid.176.bin
    python tools\\build_data.py --only dclm --lid-model ...  # one source per terminal
    python tools\\build_data.py --status                    # progress, no network
    python tools\\build_data.py --only dclm --workers 12    # more filter processes
    python tools\\build_data.py --only finepdfs_edu --download   # whole files, faster
Sources in the same dedup group (gutenberg + pd_books) cannot run at the same
time; a lock file per group prevents it (pass --force after a crash if the
lock was left behind).
"""
from __future__ import annotations

import argparse
import atexit
import os
import sys
import time
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
import supply_check as SC  # noqa: E402  (sets up sys.path for edgellm_data)
from edgellm_data import build as B  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data import readers as R  # noqa: E402

os.environ.setdefault("HF_HOME", str(Path(C.DATA_ROOT) / "hf_cache"))
SRC = {s.name: s for s in C.SOURCES}


# The datasets (readers) that feed one source, e.g. pd_books -> [pd_books_filtered, loc].
def source_readers(source: str) -> list[str]:
    return [n for n, r in R.READERS.items() if r.feeds == source and r.counts]


# The sources to build, in order (gutenberg first, then the config order), or only the ones
# given with --only. Stops on an unknown name.
def ordered_sources(only: list[str] | None) -> list[str]:
    names = [s for s in B.SOURCE_ORDER] + [s.name for s in C.SOURCES if s.name not in B.SOURCE_ORDER]
    if only:
        bad = [n for n in only if n not in SRC]
        if bad:
            raise SystemExit(f"unknown source(s) {bad}; choose from {list(SRC)}")
        names = [n for n in names if n in only]
    return names


# ---------------------------------------------------------------- locking


LOCKS: list[Path] = []
POOL = None  # worker processes: cleaning, fastText, tokenizing, hashing, decontamination


# Deletes the lock files this run created (runs automatically when the program ends).
def release_locks() -> None:
    for p in LOCKS:
        try:
            p.unlink()
        except FileNotFoundError:
            pass


# Creates a lock file for a duplicate-check group, so two terminals can never build the same
# group at once. --force removes a lock left behind by a crash.
def take_lock(root: Path, group: str, force: bool) -> None:
    d = root / "build" / "state"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{group}.lock"
    if p.exists() and force:
        p.unlink()
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{p} exists: another build_data.py is running group '{group}'. "
                         f"If none is running (after a crash), add --force.")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    LOCKS.append(p)
    atexit.register(release_locks)


# ---------------------------------------------------------------- streaming


# Opens a Hugging Face dataset in streaming mode, trying its configs in order until one works.
def open_dataset(rd: R.Reader):
    from datasets import load_dataset

    last = None
    for cfg in rd.configs:
        try:
            ds = load_dataset(rd.repo, cfg, split="train", streaming=True)
            return cfg, ds
        except Exception as e:
            last = e
            print(f"  config={cfg!r} failed: {type(e).__name__}: {e}")
    raise RuntimeError(f"no config of {rd.repo} loads: {last}")


# ---------------------------------------------------------------- whole-file downloads
# Streaming reads a parquet file in many small HTTP requests, which is slow over a
# long-distance connection (84% of FinePDFs time was waiting). With --download,
# each dataset file is downloaded whole (Hugging Face's downloader fetches big
# files in parallel pieces), read from disk, and deleted after its shard is
# committed, while the next --download-ahead files download in the background.
# Shard k is dataset file k, the same file streaming would read: checked on the
# first document before anything is written, so the output and resume are
# unchanged.


# Splits an hf://datasets/... file address into (repository, revision, file path), for
# downloading the file.
def parse_hf_url(url: str) -> tuple[str, str | None, str]:
    """hf://datasets/owner/name@revision/path -> (owner/name, revision or None, path)."""
    from urllib.parse import unquote

    prefix = "hf://datasets/"
    if not url.startswith(prefix):
        raise ValueError(f"not a Hugging Face dataset file: {url}")
    owner, rest = url[len(prefix):].split("/", 1)
    name_rev, path = rest.split("/", 1)
    name, _, rev = name_rev.partition("@")
    return f"{owner}/{name}", (unquote(rev) if rev else None), path


# The list of data files of a dataset, in the same order as the streaming shards (needed for
# --download).
def dataset_files(rd: R.Reader, cfg) -> list[str]:
    """The train files of a dataset config, in the order streaming uses for its shards."""
    from datasets import load_dataset_builder

    return [str(f) for f in load_dataset_builder(rd.repo, cfg).config.data_files["train"]]


# Reads rows from a downloaded parquet file one by one, and closes the file at the end.
def iter_parquet(path: str):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    try:
        for batch in pf.iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    finally:
        close = getattr(pf, "close", None)
        if close:
            close()


# Downloads whole dataset files ahead of time in background threads (--download mode), and
# deletes each file once it has been processed.
class FilePrefetcher:
    """Fetches files ahead of use on background threads.
    fetch(k) -> local path; todo: shard ids in processing order.
    ahead: keep this many files downloading beyond the current one (overlapping mode).
    batch: if > 0, instead download `batch` files together, process them with no
    download running, then download the next `batch` (gentler on the drive)."""

    # Sets up the background downloader for the list of files to process.
    def __init__(self, fetch, todo: list, ahead: int, batch: int = 0):
        from concurrent.futures import ThreadPoolExecutor

        self.fetch, self.todo, self.ahead, self.batch = fetch, todo, max(0, ahead), max(0, batch)
        self.ex = ThreadPoolExecutor(max_workers=max(1, self.batch or self.ahead))
        self.fut: dict = {}
        self.released: set = set()  # files already processed and deleted: never fetch again

    # Returns the local path of file number i, starting the next downloads as needed and waiting
    # until this one is ready.
    def get(self, i: int) -> str:
        """Local path of todo[i]; starts downloads per the mode (see class doc)."""
        if self.batch:
            start = i - i % self.batch
            want = self.todo[start:start + self.batch]
        else:
            want = self.todo[i:i + self.ahead + 1]
        for k in want:
            if k not in self.fut and k not in self.released:
                self.fut[k] = self.ex.submit(self.fetch, k)
        return self.fut[self.todo[i]].result()

    # Forgets a failed download, so it is downloaded again on the next try.
    def failed(self, k) -> None:
        """Forget a download that raised, so the next get() downloads it again."""
        f = self.fut.get(k)
        if f is not None and f.done() and f.exception() is not None:
            self.fut.pop(k)

    # Deletes the local copy of a file that has been fully processed and saved.
    def release(self, k) -> None:
        """Delete the local file of a committed shard."""
        self.released.add(k)
        f = self.fut.pop(k, None)
        if f is not None and f.done() and f.exception() is None:
            _remove(f.result())

    # Stops all downloads and deletes every local file.
    def close(self) -> None:
        """Stop: cancel queued downloads, wait for running ones, delete every local file."""
        self.ex.shutdown(wait=True, cancel_futures=True)
        for f in self.fut.values():
            if not f.cancelled() and f.done() and f.exception() is None:
                _remove(f.result())
        self.fut.clear()


# Deletes a file, ignoring errors (e.g. already gone).
def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# Formats a token count in billions, e.g. 1.234B.
def fmt_b(x: float) -> str:
    return f"{x / C.B:.3f}B"


# Builds from one dataset (reader): works out what it still has to write, opens the dataset, and
# processes its files in a fixed random order, skipping files already done. After each file the
# progress is saved; a failed file is rolled back and retried (Ctrl+C rolls back and stops).
def run_reader(name: str, store: B.Store, a, tok, lid, decon) -> None:
    rd = R.READERS[name]
    src = SRC[rd.feeds]
    st = store.state
    rs = st.readers.setdefault(name, {"done": [], "exhausted": False, "finished": False, "n_shards": None})
    if rs["exhausted"] or rs["finished"]:
        print(f"  {name}: already {'exhausted' if rs['exhausted'] else 'finished'}")
        return
    left = [r for r in source_readers(src.name)
            if not st.readers.get(r, {}).get("exhausted") and not st.readers.get(r, {}).get("finished")]
    target = B.reader_targets(st, name, left)
    if not any(target.values()):
        rs["finished"] = True
        store.commit()
        print(f"  {name}: nothing left to fill")
        return
    print(f"  {name}: target " + ", ".join(f"{s} {fmt_b(target[s])}" for s in C.FILL_ORDER))
    cfg, ds = open_dataset(rd)
    n = ds.n_shards
    if rs["n_shards"] not in (None, n):
        raise SystemExit(f"{name}: the dataset now has {n} files, this build started with "
                         f"{rs['n_shards']}; resuming would read different files")
    rs["n_shards"] = n
    order = np.random.RandomState(a.seed).permutation(n).tolist()
    todo = [k for k in order if k not in rs["done"]]
    dl = None
    if a.download and not rd.group_by:
        files = dataset_files(rd, cfg)
        if len(files) != n:
            raise SystemExit(f"{name}: {len(files)} files but {n} streaming shards; run without --download")
        dl_dir = Path(a.download_dir or Path(a.root) / "download_tmp") / name

        # Downloads one dataset file from Hugging Face (used in --download mode).
        def fetch(k):
            from huggingface_hub import hf_hub_download

            repo, rev, path = parse_hf_url(files[k])
            return hf_hub_download(repo_id=repo, filename=path, repo_type="dataset", revision=rev,
                                   local_dir=str(dl_dir))

        dl = FilePrefetcher(fetch, todo, a.download_ahead, a.download_batch)
        how = (f"in batches of {a.download_batch} (no download while processing)" if a.download_batch
               else f"{a.download_ahead} ahead")
        print(f"  {name}: downloading whole files, {how}, into {dl_dir}")
    verified = dl is None
    written = {s: 0 for s in C.STAGE_ORDER}
    t0 = time.time()
    done_now = 0
    for i, k in enumerate(todo):
        snap = dict(written)
        for attempt in range(1, a.retries + 1):
            try:
                ts = time.time()
                if dl is not None:
                    path = dl.get(i)
                    if not verified:  # shard k must be file k: compare the first document
                        first_stream = next(iter(ds.shard(num_shards=n, index=k)))[rd.text_field]
                        g = iter_parquet(path)
                        first_file = next(g)[rd.text_field]
                        g.close()
                        if first_stream != first_file:
                            dl.close()
                            raise SystemExit(f"{name}: file {k} is not streaming shard {k}; "
                                             "run without --download")
                        verified = True
                    docs = SC.iter_docs(iter_parquet(path), rd)
                else:
                    docs = SC.iter_docs(iter(ds.shard(num_shards=n, index=k)), rd)
                try:
                    res = B.process_shard(store, src, docs, tok, text_field=rd.text_field, lid=lid,
                                          decon=decon, target=target, reader_written=written,
                                          batch_size=a.batch, pool=POOL, inflight=2 * max(1, a.workers))
                finally:
                    docs.close()  # closes the parquet file, so Windows lets us delete it
                rs = store.state.readers[name]
                rs["done"].append(k)
                store.commit()
                if dl is not None:
                    dl.release(k)
                break
            except KeyboardInterrupt:
                print("\nstopped: rolling back the shard in progress (resume with the same command)")
                store.reload()
                raise SystemExit(1)
            except Exception as e:
                print(f"  shard {k} attempt {attempt} failed: {type(e).__name__}: {e}")
                store.reload()  # back to the last commit
                st = store.state
                rs = st.readers.setdefault(name, {"done": [], "exhausted": False, "finished": False,
                                                  "n_shards": n})
                written = dict(snap)
                if dl is not None:
                    dl.failed(k)  # a failed download is fetched again; a good file is reused
                if attempt == a.retries:
                    raise SystemExit(f"shard {k} of {name} failed {a.retries} times; re-run later to resume")
                time.sleep(10 * attempt)
        done_now += 1
        secs = time.time() - ts
        el = time.time() - t0
        prog = min((written[s] / target[s]) for s in C.STAGE_ORDER if target[s] > 0)
        eta = el / prog * (1 - prog) if prog > 0 else float("nan")
        print(f"  {name} shard {len(rs['done'])}/{n} (#{k}) {res.rows:,} docs, {res.kept:,} kept, "
              f"+s3 {res.tokens['s3'] / 1e6:.1f}M s2 {res.tokens['s2'] / 1e6:.1f}M s1 {res.tokens['s1'] / 1e6:.1f}M"
              f" held {store.state.heldout / 1e6:.1f}M | reader {100 * prog:.1f}% | "
              f"{secs:.0f}s, {res.raw_chars / 1e6 / max(secs, 1e-9):.1f} MB/s text, "
              f"{100 * res.work_s / max(secs, 1e-9):.0f}% processing / {100 - 100 * res.work_s / max(secs, 1e-9):.0f}% download"
              f" | ETA {eta / 3600:.1f}h", flush=True)
        if all(written[s] >= target[s] for s in C.STAGE_ORDER):
            rs["finished"] = True
            store.commit()
            if dl is not None:
                dl.close()  # delete files downloaded ahead that are no longer needed
            print(f"  {name}: targets reached")
            return
    rs["exhausted"] = True
    store.commit()
    if dl is not None:
        dl.close()
    print(f"  {name}: all {n} shards read")


# Builds one source: runs all its readers; if a reader ran out of data, the others are reopened
# to fill the gap (up to 3 passes). Marks the source finished, or reports what is still short.
def run_source(source: str, a, tok, lid, decon) -> None:
    root = Path(a.root)
    store = B.Store(root, source)
    if store.state.finished:
        print(f"\n===== {source}: finished already")
        return
    print(f"\n===== {source}: need " + ", ".join(f"{s} {fmt_b(v)}" for s, v in B.need(source).items()))
    try:
        nd = B.need(source)
        for pass_no in range(1, 4):
            for name in source_readers(source):
                run_reader(name, store, a, tok, lid, decon)
            st = store.state
            short = {s: nd[s] - st.written[s] for s in C.STAGE_ORDER if st.written[s] < nd[s]}
            # A reader that stopped at its share goes back in when another reader ran dry.
            reopen = [r for r in source_readers(source)
                      if st.readers.get(r, {}).get("finished") and not st.readers[r].get("exhausted")]
            if not short or not reopen:
                break
            for r in reopen:
                st.readers[r]["finished"] = False
            store.commit()
            print(f"  {source}: still short after pass {pass_no}; reopening {', '.join(reopen)}")
        short = {s: nd[s] - store.state.written[s] for s in C.STAGE_ORDER if store.state.written[s] < nd[s]}
        store.state.finished = not short
        store.commit()
        if short:
            print(f"  {source}: SHORT " + ", ".join(f"{s} {fmt_b(v)}" for s, v in short.items())
                  + " (all readers exhausted; decide the fallback)")
        else:
            print(f"  {source}: done")
    finally:
        store.close()


# ---------------------------------------------------------------- status


# Prints the progress of every source (needed vs written, per stage) from the saved state files.
# No network needed (--status).
def status(a) -> None:
    import json

    sd = Path(a.root) / "build" / "state"
    print(f"{'source':<14}{'stage':>6}{'need':>10}{'written':>10}{'%':>7}   readers")
    tot_need = tot_w = 0
    for s in C.SOURCES:
        p = sd / f"{s.name}.json"
        st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        nd = B.need(s.name)
        for stg in C.FILL_ORDER:
            w = st["written"][stg] if st else 0
            tot_need += nd[stg]
            tot_w += min(w, nd[stg])
            rd = ""
            if st and stg == "s3":
                rd = ", ".join(f"{r} {len(v['done'])}/{v['n_shards'] or '?'}"
                               + (" done" if v.get("finished") else " out" if v.get("exhausted") else "")
                               for r, v in st["readers"].items())
            print(f"{s.name if stg == 's3' else '':<14}{stg:>6}{nd[stg] / C.B:>10.3f}{w / C.B:>10.3f}"
                  f"{100 * w / max(1, nd[stg]):>6.1f}%   {rd}")
        if st:
            top = sorted(st["reasons"].items(), key=lambda kv: -kv[1])[:6]
            print(f"{'':<14}held out {st['heldout'] / 1e6:.1f}M | " + ", ".join(f"{k} {v:,}" for k, v in top))
    print(f"\nTOTAL {tot_w / C.B:.2f}B of {tot_need / C.B:.2f}B ({100 * tot_w / tot_need:.1f}%)")


# ---------------------------------------------------------------- main


# Reads the options, loads the tokenizer, fastText model and benchmark set, starts worker
# processes, takes the locks, and builds the chosen sources.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="config source names (default: all)")
    ap.add_argument("--root", default=C.DATA_ROOT)
    ap.add_argument("--lid-model", help="fastText lid.176.bin (needed for books and papers)")
    ap.add_argument("--decontam", help="benchmark hashes (default <root>\\decontam\\decontam.npy)")
    ap.add_argument("--no-decontam", action="store_true")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 3) // 3)),
                    help="worker processes for filtering (default: a third of the CPU cores, "
                         "so three terminals share the machine); 0 = no workers")
    ap.add_argument("--force", action="store_true", help="remove a stale lock file")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--download", action="store_true",
                    help="download each dataset file whole instead of streaming it (much faster when "
                         "most time is 'download'); output is identical")
    ap.add_argument("--download-ahead", type=int, default=2, help="files downloaded in the background")
    ap.add_argument("--download-batch", type=int, default=0,
                    help="download N files, process them with no download running, then the next N "
                         "(gentler on an external drive; replaces --download-ahead)")
    ap.add_argument("--download-dir", help="temporary folder (default <root>\\download_tmp)")
    a = ap.parse_args()
    if a.status:
        status(a)
        return
    if not C.TOKENIZER_FINAL:
        raise SystemExit("config.TOKENIZER_FINAL is False: train the tokenizer first")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKENIZER_PATH))
    if tok.get_vocab_size() > 65_536:
        raise SystemExit("vocab does not fit uint16")
    sources = ordered_sources(a.only)
    need_lid = any(SRC[s].lang.kind == "fasttext" for s in sources)
    if need_lid and not a.lid_model:
        raise SystemExit("--lid-model is required for " + ", ".join(
            s for s in sources if SRC[s].lang.kind == "fasttext"))
    lid = F.LanguageID.load(a.lid_model) if need_lid else None
    decon = None
    if not a.no_decontam:
        from edgellm_data.decontam import Decontaminator

        p = Path(a.decontam or Path(a.root) / "decontam" / "decontam.npy")
        if not p.exists():
            raise SystemExit(f"{p} not found: run tools\\build_decontam.py first (or pass --no-decontam)")
        decon = Decontaminator.load(p)
        print(f"decontamination: {len(decon):,} benchmark windows")
    for group in dict.fromkeys(B.dedup_group(s) for s in sources):
        take_lock(Path(a.root), group, a.force)
    global POOL
    if a.workers > 0:
        from concurrent.futures import ProcessPoolExecutor

        decon_path = None if a.no_decontam else str(a.decontam or Path(a.root) / "decontam" / "decontam.npy")
        POOL = ProcessPoolExecutor(max_workers=a.workers, initializer=B.worker_init,
                                   initargs=(a.lid_model if need_lid else None, str(C.TOKENIZER_PATH),
                                             decon_path))
        print(f"filtering with {a.workers} worker processes")
    for s in sources:
        run_source(s, a, tok, lid, decon)
    print()
    status(a)
    release_locks()
    if POOL is not None:
        POOL.shutdown(wait=False, cancel_futures=True)
    sys.stdout.flush()
    os._exit(0)  # streaming leaves background threads running


if __name__ == "__main__":
    main()
