# ----------------------------------------------------------------------------------------------
# File: tools/test_supply.py
# Test of the supply-check arithmetic (supply.py): pools and backward filling of the stages.
# How to run: python tools\test_supply.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for edgellm_data.supply (backward fill). Run from the repo root:

    python tools\\test_supply.py

Prints OK when every check passes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgellm_data import config as C  # noqa: E402
from edgellm_data import supply as S  # noqa: E402

SRC = {s.name: s for s in C.SOURCES}
B = C.B


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}")


# True if two numbers are equal up to tiny rounding differences.
def near(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


# Makes a test Pool with the given stages and usable tokens.
def pool(stages, s1=0.0, s2=0.0, s3=0.0, docs=100.0):
    return S.Pool("r", tuple(stages), docs, {"s1": s1, "s2": s2, "s3": s3})


book = SRC["pd_books"]
need = {s: C.source_tokens(book, s) for s in C.STAGE_ORDER}

# ---- plenty of supply: every stage reaches its need, s2 uses its own band first
p_long = pool(("s3", "s2", "s1"), s1=50 * B, s2=40 * B, s3=40 * B)
p_mid = pool(("s2", "s1"), s1=30 * B, s2=30 * B)
p_short = pool(("s1",), s1=30 * B)
a = S.allocate(book, [p_long, p_mid, p_short])
check("plenty: all needs met", all(near(a.assigned[s], need[s]) for s in C.STAGE_ORDER))
check("plenty: s3 fraction", near(a.fractions[0]["s3"], need["s3"] / (40 * B)))
check("plenty: s2 uses its own band, not leftover s3 docs",
      a.fractions[0]["s2"] == 0 and near(a.fractions[1]["s2"], need["s2"] / (30 * B)))
check("plenty: s1 uses the short pool first", a.fractions[0]["s1"] == 0 and a.fractions[1]["s1"] == 0)

# ---- scarce s3: s3 takes everything it can, shortfall is reported
p_long = pool(("s3", "s2", "s1"), s1=50 * B, s2=1 * B, s3=1 * B)
a = S.allocate(book, [p_long, p_mid, p_short])
check("scarce: s3 takes all", near(a.fractions[0]["s3"], 1.0) and near(a.assigned["s3"], 1 * B))
check("scarce: shortfall", near(a.shortfall("s3"), need["s3"] - 1 * B))
check("scarce: nothing left over from that pool", a.unused[0] == 0.0)
check("scarce: s2 still filled from its own band", near(a.assigned["s2"], need["s2"]))

# ---- s2 short on its own band: leftover long documents fill the gap
p_long = pool(("s3", "s2", "s1"), s1=50 * B, s2=40 * B, s3=40 * B)
p_mid = pool(("s2", "s1"), s1=0.5 * B, s2=0.5 * B)
a = S.allocate(book, [p_long, p_mid, p_short])
check("gap: own band used fully", near(a.fractions[1]["s2"], 1.0))
check("gap: leftover long docs fill s2", near(a.assigned["s2"], need["s2"])
      and a.fractions[0]["s2"] > 0)

# ---- web sources keep the stage-1 cap: long-document leftovers never go to s1
web = SRC["dclm"]
p_web = pool(("s3", "s2"), s2=100 * B, s3=100 * B)
a = S.allocate(web, [p_web])
check("web: nothing assigned to s1", a.assigned["s1"] == 0 and a.fractions[0]["s1"] == 0)

# ---- build_pools groups by eligibility and caps tokens per document
pools = S.build_pools(book, "r", [1_000, 1_000, 3_000, 400_000], scale=10.0)
by = {p.stages: p for p in pools}
check("build_pools groups", set(by) == {("s1",), ("s2", "s1"), ("s3", "s2", "s1")})
check("build_pools scale", by[("s1",)].docs == 20.0)
check("build_pools caps s3 but not s1", by[("s3", "s2", "s1")].usable == {"s1": 4_000_000.0, "s2": 655_360.0, "s3": 655_360.0})
print("OK")