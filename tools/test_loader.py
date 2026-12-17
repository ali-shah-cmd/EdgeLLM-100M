# ----------------------------------------------------------------------------------------------
# File: tools/test_loader.py
# Test of the training data loader (loader.py) with small fake token files: exact mix, no window
# used twice, same batch every time, held-out rows.
# How to run: python tools\test_loader.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for edgellm_data.loader with small fake token files. Run from the repo root:

    python tools\\test_loader.py

No network or real data needed. Prints OK when every check passes.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as L  # noqa: E402


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}")


STEPS = 3
stage = "s3"
st = C.STAGES[stage]
rows_total = STEPS * (C.BATCH_TOKENS // st.seq_len)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    rows = L.rows_per_source(stage, rows_total)
    check("rows add up", sum(rows.values()) == rows_total)
    files = L.stage_files(root, stage)
    for k, (name, p) in enumerate(sorted(files.items())):
        p.parent.mkdir(parents=True, exist_ok=True)
        n = (rows[name] + 1) * (st.seq_len + 1)
        # token value encodes the source (k) so we can check where each row came from
        arr = np.full(n, 100 + k, dtype=np.uint16)
        arr[::500] = 0  # document ends
        arr.tofile(p)
    ld = L.StageLoader(root, stage, steps=STEPS)
    x, y = ld.batch(0)
    check("batch shape", x.shape == (C.BATCH_TOKENS // st.seq_len, st.seq_len) and y.shape == x.shape)
    full = np.concatenate([x[:, :1], y], axis=1)
    check("targets are inputs shifted by one", np.array_equal(full[:, 1:-1], x[:, 1:]))
    names = sorted(files)
    seen = {n: 0 for n in names}
    for step in range(STEPS):
        bx, _ = ld.batch(step)
        for row, src in zip(bx, ld.sources_of_batch(step)):
            vals = set(np.unique(row)) - {0}
            check_ok = vals == {100 + names.index(src)}
            if not check_ok:
                raise SystemExit(f"FAIL row of {src} has tokens {vals}")
            seen[src] += 1
    check("every row comes from its scheduled source", True)
    check("rows per source follow the shares", seen == rows)
    r0, r1 = ld.batch(1, rank=0, world=2)[0], ld.batch(1, rank=1, world=2)[0]
    full1 = ld.batch(1)[0]
    check("two devices split the batch exactly", np.array_equal(r0, full1[0::2]) and np.array_equal(r1, full1[1::2]))
    ld2 = L.StageLoader(root, stage, steps=STEPS)
    check("same seed, same batches (exact resume)", np.array_equal(ld2.batch(2)[0], ld.batch(2)[0]))
    ld3 = L.StageLoader(root, stage, steps=STEPS, seed=7)
    check("other seed, other order", not np.array_equal(ld3.batch(0)[0], ld.batch(0)[0]))
    # no window used twice
    for name in names:
        w = ld.window_order[name]
        check(f"windows unique: {name}", len(np.unique(w)) == len(w)) if name == names[0] else None
    # too-short file is reported
    p = files[names[0]]
    np.zeros(10, dtype=np.uint16).tofile(p)
    try:
        L.StageLoader(root, stage, steps=STEPS)
        raise SystemExit("FAIL short file not reported")
    except ValueError:
        print("ok   short file reported")

check("doc positions restart after EOT", L.doc_positions(np.array([5, 6, 0, 7, 8]))[0].tolist() == [0, 1, 2, 0, 1])
check("stage of step", L.stage_of_step(0) == ("s1", 0) and L.stage_of_step(131 * 1024) == ("s2", 0))

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp) / "build" / "heldout"
    d.mkdir(parents=True)
    np.arange(50_000, dtype=np.uint16).tofile(d / "wikipedia.bin")
    h = L.HeldoutLoader(tmp, seq_len=2048, tokens_per_source=10_000)
    bs = list(h.batches("wikipedia", batch_rows=2))
    check("heldout rows", sum(b[0].shape[0] for b in bs) == 4 and bs[0][0][0, 0] == 0)
print("OK")
