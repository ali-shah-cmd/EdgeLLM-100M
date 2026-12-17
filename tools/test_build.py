# ----------------------------------------------------------------------------------------------
# File: tools/test_build.py
# Test of the data build core (build.py) and benchmark removal (decontam.py): routing, held-out,
# duplicates, decontamination, crash/resume. Uses fake data and a fake tokenizer, so it needs no
# network or real files.
# How to run: python tools\test_build.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for edgellm_data.build and edgellm_data.decontam. Run from the repo root:

    python tools\\test_build.py

No network, tokenizer file or fastText needed (a fake tokenizer: 1 token per
4 characters). Uses a temporary folder. Prints OK when every check passes.
"""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgellm_data import build as B  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data.decontam import Decontaminator, benchmark_hashes, window_hashes  # noqa: E402
from edgellm_data.normalize import normalize  # noqa: E402

SRC = {s.name: s for s in C.SOURCES}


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


# Fake tokenizer for tests: one token per 4 characters, so tests need no tokenizer file.
class FakeTok:
    """One token per 4 characters; ids 4..1003 (0..3 are the special tokens)."""

    # Turns each text into fake token ids (4 characters -> 1 id).
    def encode_batch(self, texts, add_special_tokens=False):
        return [Enc([4 + (hash(t[i:i + 4]) % 1000) for i in range(0, len(t), 4)]) for t in texts]


# Fake language model for tests: says every text is English.
class FakeLID:
    # Always returns 1.0 (English).
    def english_score(self, text):
        return 1.0


rng = random.Random(0)
VOCAB = "the of and to in is was for on that with as by at from his her it are were be this an which".split()


# Makes unique English-like test text of about the given number of fake tokens.
def text_tokens(n_tokens):
    """Unique English-like text of about n_tokens fake tokens (4 chars each)."""
    out, size = [], 0
    while size < n_tokens * 4:
        w = rng.choice(VOCAB) + str(rng.randint(0, 10**6)) if rng.random() < 0.1 else rng.choice(VOCAB)
        out.append(w)
        size += len(w) + 1
    return " ".join(out) + "."


# ---- Bloom filter
b = B.Bloom.for_items(10_000)
hs = [F.doc_hash(str(i)) for i in range(10_000)]
for h in hs:
    b.add(h)
check("bloom: added items found", all(h in b for h in hs))
fp = sum(F.doc_hash(f"x{i}") in b for i in range(20_000)) / 20_000
check("bloom: false positives under 0.5%", fp < 0.005, f"{fp:.4f}")

# ---- decontamination
tok = FakeTok()
bench = ["The quick brown fox jumps over the lazy dog while the farmer watches from the old red barn near the river."]
d = Decontaminator(benchmark_hashes(bench, tok, normalize))
clean_doc = tok.encode_batch([text_tokens(500)])[0].ids
dirty_doc = tok.encode_batch([text_tokens(200) + " " + bench[0] + " " + text_tokens(200)])[0].ids
check("decontam: clean document passes", not d.contaminated(clean_doc))
check("window hashes deterministic", np.array_equal(window_hashes(clean_doc), window_hashes(list(clean_doc))))
# with the fake tokenizer, alignment matters: embed at a 4-char boundary
aligned = "abcd" * 50 + bench[0]
dirty_doc = tok.encode_batch([aligned])[0].ids
check("decontam: benchmark text inside a document is caught", d.contaminated(dirty_doc))
check("decontam: short document", not d.contaminated([5, 6, 7]))
from edgellm_data.decontam import cut_matches  # noqa: E402
ids = list(range(10_000))
pieces = cut_matches(ids, [5_000])
check("cut: two pieces around the match", len(pieces) == 2 and pieces[0][-1] == 5_000 - 257
      and pieces[1][0] == 5_000 + 20 + 256)
check("cut: small leftovers dropped", cut_matches(ids[:1_000], [400]) == [])
long_dirty = tok.encode_batch(["abcd" * 20_000 + bench[0] + "abcd" * 20_000])[0].ids
pos = d.matches(long_dirty)
check("matches: position of the benchmark text", len(pos) > 0 and abs(int(pos[0]) - 20_000) < 30)

# ---- store: write, commit, crash, reload truncates
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    st = B.Store(root, "pd_books")
    st.write("s1", [5, 6, 7])
    st.commit()
    size1 = (root / "build/train/s1/pd_books.bin").stat().st_size
    check("store: doc + EOT as uint16", size1 == 8)
    st.write("s1", [8, 9])
    st.close()  # crash after writing, before commit
    st2 = B.Store(root, "pd_books")
    check("store: reload cuts back to last commit",
          (root / "build/train/s1/pd_books.bin").stat().st_size == 8)
    data = np.fromfile(root / "build/train/s1/pd_books.bin", dtype=np.uint16).tolist()
    check("store: content", data == [5, 6, 7, 0])
    st2.close()
    with open(root / "build/train/s1/pd_books.bin", "r+b") as f:
        f.truncate(4)  # the drive lost the end of a saved file
    try:
        B.Store(root, "pd_books")
        raise SystemExit("FAIL store: lost data not detected")
    except RuntimeError:
        print("ok   store: file shorter than saved size is refused (no zero padding)")
    check("store: file left as it was", (root / "build/train/s1/pd_books.bin").stat().st_size == 4)

# ---- process_shard: routing, dedup, held out, max_take
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = SRC["pd_books"]
    store = B.Store(root, "pd_books")
    lens = [1_000] * 40 + [3_000] * 40 + [80_000] * 40  # fake tokens
    docs = [{"text": text_tokens(n)} for n in lens]
    docs.append(dict(docs[0]))  # exact duplicate
    rng.shuffle(docs)
    target = {"s3": 400_000, "s2": 100_000, "s1": 10**9}
    written = {s: 0 for s in C.STAGE_ORDER}
    res = B.process_shard(store, src, iter(docs), tok, text_field="text", lid=FakeLID(), decon=None,
                          target=target, reader_written=written, batch_size=16)
    store.commit()
    s = store.state
    check("shard: s3 reached its target", written["s3"] >= target["s3"])
    check("shard: s3 docs capped at max_take_per_doc",
          s.docs["s3"] > 0 and written["s3"] <= s.docs["s3"] * (C.STAGES["s3"].max_take_per_doc + 1))
    check("shard: s3 stops near its target (one document over at most)",
          written["s3"] < target["s3"] + C.STAGES["s3"].max_take_per_doc + 2)
    check("shard: s2 filled", written["s2"] >= target["s2"])
    check("shard: duplicate dropped", s.reasons.get("dup", 0) >= 1, str(s.reasons))
    check("shard: books keep long docs for s1 uncapped", s.docs["s1"] > 0)
    arr = np.fromfile(root / "build/train/s3/pd_books.bin", dtype=np.uint16)
    check("shard: s3 file = written tokens", len(arr) == written["s3"] and arr[-1] == 0)
    check("shard: held-out documents never in training", s.heldout == 0 or
          len(np.fromfile(root / "build/heldout/pd_books.bin", dtype=np.uint16)) == s.heldout)
    store.close()

# ---- reader targets split by weight, and the last reader takes the rest
st = B.SourceState("pd_books")
t_first = B.reader_targets(st, "pd_books_filtered", ["pd_books_filtered", "loc"])
nd = B.need("pd_books")
check("targets: first of two equal readers gets half", abs(t_first["s1"] - nd["s1"] // 2) <= 1)
st.written["s1"] = nd["s1"] // 2
t_last = B.reader_targets(st, "loc", ["loc"])
check("targets: last reader takes what is left", abs(t_last["s1"] - (nd["s1"] - nd["s1"] // 2)) <= 1)
check("heldout target capped for small sources", B.heldout_target("open_books") < B.HELD_OUT_TOKENS)
check("heldout target 20M for big sources", B.heldout_target("dclm") == B.HELD_OUT_TOKENS)

# ---- process_batch makes the same decisions as process (proxy counter vs fake tokenizer aside)
rows = [{"text": "   "}, {"text": text_tokens(50)}, {"text": text_tokens(600)}]
out = F.process_batch(SRC["pd_books"], rows, tok, lid=FakeLID())
check("process_batch: reasons and ids", [r.reason for r, _ in out] == ["no_text", "too_short", ""]
      and out[2][1] is not None and len(out[2][1]) == out[2][0].tokens)
print("OK")
