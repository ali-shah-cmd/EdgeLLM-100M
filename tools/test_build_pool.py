# ----------------------------------------------------------------------------------------------
# File: tools/test_build_pool.py
# Test: the build with several worker processes must write byte-for-byte the same files as the
# build without them.
# How to run: python tools\test_build_pool.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks that the build with worker processes writes exactly the same files as
without them. Run from the repo root:

    python tools\\test_build_pool.py

No network or tokenizer file needed. Prints OK when every check passes.
"""
import multiprocessing
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgellm_data import build as B  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data.decontam import Decontaminator, benchmark_hashes  # noqa: E402
from edgellm_data.normalize import normalize  # noqa: E402

BENCH = "abcd" + "the quick brown fox jumps over the lazy dog near the river bank " * 3


# Fake tokenizer output: just holds a list of token ids (like the real tokenizer's .ids).
class Enc:
    # Stores the token ids.
    def __init__(self, ids):
        self.ids = ids


# Fake tokenizer for tests (same result in every process, unlike Python's hash()).
class FakeTok:
    # Turns each text into fake token ids (4 characters -> 1 id).
    def encode_batch(self, texts, add_special_tokens=False):
        return [Enc([4 + sum(map(ord, t[i:i + 4])) % 1000 for i in range(0, len(t), 4)]) for t in texts]


# Makes n fake Wikipedia-like documents of different lengths (some duplicated, one with
# benchmark text).
def make_docs(n, seed=0):
    rng = random.Random(seed)
    words = "the of and to in is was for on that with as by at from his her it are".split()
    docs = []
    for i in range(n):
        k = rng.choice([150, 400, 1_500, 3_000])
        docs.append({"text": " ".join(rng.choice(words) + str(rng.randint(0, 99)) for _ in range(k)),
                     "title": f"Article {i}"})
    docs.append(dict(docs[3]))  # a duplicate
    for i in (10, 20, 30):  # benchmark text inside documents
        docs[i]["text"] = "abcd" * 100 + BENCH + docs[i]["text"]
    return docs


# Builds the fake documents into a temporary folder, with or without a worker pool, and returns
# the written files and the drop counts.
def run(root, pool, decon):
    store = B.Store(root, "wikipedia")
    written = {s: 0 for s in C.STAGE_ORDER}
    target = {"s3": 300_000, "s2": 300_000, "s1": 10**9}
    B.process_shard(store, next(s for s in C.SOURCES if s.name == "wikipedia"), iter(make_docs(600)),
                    FakeTok(), text_field="text", lid=None, decon=decon, target=target,
                    reader_written=written, batch_size=32, pool=pool, inflight=4)
    store.commit()
    out = {k: (Path(root) / "build" / rel).read_bytes() for k, rel in store.files.items()}
    store.close()
    return out, dict(store.state.reasons)


# Runs the build once without and once with 3 worker processes and checks the outputs are
# identical.
def main():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        decon = Decontaminator(benchmark_hashes([BENCH], FakeTok(), normalize))
        serial, r1 = run(a, None, decon)
        with ProcessPoolExecutor(max_workers=3, initializer=B.worker_init, initargs=(None, FakeTok(), decon),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            parallel, r2 = run(b, pool, decon)
    if serial != parallel or r1 != r2:
        raise SystemExit(f"FAIL pool output differs\n  serial {r1}\n  pool   {r2}")
    if not any(len(v) for v in serial.values()):
        raise SystemExit("FAIL nothing written")
    if r1.get("contaminated", 0) + r1.get("decontam_cut", 0) < 1:
        raise SystemExit(f"FAIL benchmark text not caught: {r1}")
    print(f"ok   pool writes the same files as serial ({sum(len(v) for v in serial.values()):,} bytes, {r1})")
    print("OK")


if __name__ == "__main__":  # needed on Windows: worker processes re-import this file
    main()
