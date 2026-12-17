# ----------------------------------------------------------------------------------------------
# File: tools/test_download.py
# Test: building with --download (whole files) must give exactly the same output as normal
# streaming, including retries after a failed download. Uses a fake dataset, no network.
# How to run: python tools\test_download.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks build_data.py --download against normal streaming, without network.

    python tools\\test_download.py

A fake dataset of 5 files stands in for Hugging Face (streaming shards and
whole-file downloads read the same fake files); the real build pipeline runs
twice, once streaming and once with --download, and must write byte-identical
files and progress. Also checks: downloaded files are deleted after use, a file
order that does not match streaming is refused, a failed download is retried.
Prints OK.
"""
import argparse
import json
import sys
import tempfile
import types
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_TOOLS.parent / "src"))

import build_data as BD  # noqa: E402


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}")


# Fake tokenizer output: just holds a list of token ids (like the real tokenizer's .ids).
class Enc:
    # Stores the token ids.
    def __init__(self, ids):
        self.ids = ids


# Fake tokenizer for tests.
class FakeTok:
    # Turns each text into fake token ids (4 characters -> 1 id).
    def encode_batch(self, texts, add_special_tokens=False):
        return [Enc([4 + sum(map(ord, t[i:i + 4])) % 1000 for i in range(0, len(t), 4)]) for t in texts]


WORDS = "the of and to in is was for on that with as by at from his her it are were".split()


# Makes the contents of a few fake dataset files (lists of rows).
def make_files(n_files=5, per_file=40):
    import random

    rng = random.Random(0)
    files = []
    for f in range(n_files):
        rows = []
        for i in range(per_file):
            k = rng.choice([300, 900, 2_500, 6_000])
            rows.append({"text": " ".join(rng.choice(WORDS) + str(rng.randint(0, 999)) for _ in range(k)),
                         "title": f"Article {f}-{i}"})
        files.append(rows)
    return files


FILES = make_files()


# Fake streaming dataset that serves the fake files as shards.
class FakeDS:
    # Stores the fake files; the number of shards = number of files.
    def __init__(self, files):
        self.files = files
        self.n_shards = len(files)

    # Returns the rows of one shard (one fake file).
    def shard(self, num_shards, index):
        assert num_shards == self.n_shards
        return list(self.files[index])


# Replaces build_data's network functions with fakes that read local files, and can make chosen
# downloads fail once (to test retries).
def install_fakes(files_for_download, fail_first=()):
    """Patch build_data's network functions; files_for_download[k] = rows written as 'file k'."""
    BD.open_dataset = lambda rd: (None, FakeDS(FILES))
    BD.dataset_files = lambda rd, cfg: [f"hf://datasets/fake/wiki@main/data/{k:03d}.jsonl"
                                        for k in range(len(files_for_download))]
    BD.iter_parquet = lambda path: (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines())
    failures = set(fail_first)
    calls = []

    # Fake download: writes the fake file to the download folder (or fails once if asked) and
    # returns its path.
    def hf_hub_download(repo_id, filename, repo_type, revision, local_dir):
        k = int(Path(filename).stem)
        calls.append(k)
        if k in failures:
            failures.discard(k)
            raise IOError(f"simulated network error on file {k}")
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in files_for_download[k]), encoding="utf-8")
        return str(p)

    sys.modules["huggingface_hub"] = types.SimpleNamespace(hf_hub_download=hf_hub_download)
    return calls


# The command-line options build_data.py would get, for the test.
def args(root, download, batch=0):
    return argparse.Namespace(root=str(root), seed=0, retries=3, batch=16, workers=0,
                              download=download, download_ahead=2, download_batch=batch, download_dir=None)


# Runs the real build of the 'wikipedia' source on the fake dataset.
def build(root, download, batch=0):
    BD.POOL = None
    BD.time.sleep = lambda s: None  # no waiting between retries in the test
    BD.run_source("wikipedia", args(root, download, batch), FakeTok(), None, None)


# Reads all output .bin files of a build, to compare two builds.
def files_of(root):
    b = Path(root) / "build"
    return {str(p.relative_to(b)): p.read_bytes() for p in sorted(b.rglob("*.bin")) if "state" not in p.parts}


check("hf url parsing", BD.parse_hf_url("hf://datasets/HuggingFaceFW/finepdfs-edu@refs%2Fconvert%2Fparquet/"
                                         "data/eng_Latn/train/000.parquet")
      == ("HuggingFaceFW/finepdfs-edu", "refs/convert/parquet", "data/eng_Latn/train/000.parquet"))

with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    install_fakes(FILES)
    build(t / "stream", download=False)
    calls = install_fakes(FILES, fail_first={2})
    build(t / "download", download=True)
    a, b = files_of(t / "stream"), files_of(t / "download")
    check("download mode writes byte-identical files", a == b and sum(len(v) for v in a.values()) > 0,
          f"{len(a)} vs {len(b)} files")
    sa = json.loads((t / "stream/build/state/wikipedia.json").read_text())
    sb = json.loads((t / "download/build/state/wikipedia.json").read_text())
    check("same shards done, same token counts", sa["readers"] == sb["readers"] and sa["written"] == sb["written"])
    check("a failed download was retried", calls.count(2) == 2, str(calls))
    check("every other file downloaded exactly once", all(calls.count(k) == 1 for k in (0, 1, 3, 4)), str(calls))
    left = [p for p in (t / "download" / "download_tmp").rglob("*.jsonl")]
    check("downloaded files deleted after use", not left, str(left))

    # batch mode: same output; files fetched in groups of 2, nothing fetched while a group is processed
    calls = install_fakes(FILES)
    build(t / "batch", download=True, batch=2)
    check("batch mode writes byte-identical files", files_of(t / "batch") == a)
    check("batch mode downloads every file exactly once", sorted(calls) == list(range(len(FILES))), str(calls))
    left = [p for p in (t / "batch" / "download_tmp").rglob("*.jsonl")]
    check("batch mode deletes its files", not left, str(left))

    from concurrent.futures import ThreadPoolExecutor  # noqa: F401
    seen = []
    pf = BD.FilePrefetcher(lambda k: (seen.append(k), str(k))[1], [10, 11, 12, 13, 14], ahead=2, batch=2)
    pf.get(0)
    pf.ex.shutdown(wait=True)
    check("batch mode: first get fetches only the first batch", sorted(seen) == [10, 11], str(seen))

    # a download whose file order differs from streaming must be refused
    shuffled = FILES[1:] + FILES[:1]
    install_fakes(shuffled)
    try:
        build(t / "wrong", download=True)
        raise SystemExit("FAIL wrong file order was not detected")
    except SystemExit as e:
        check("file order that does not match streaming is refused", "is not streaming shard" in str(e), str(e))
    wrong = files_of(t / "wrong")
    check("nothing written when refused", all(len(v) == 0 for v in wrong.values()))
print("OK")
