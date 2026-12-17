# ----------------------------------------------------------------------------------------------
# File: tools/test_train.py
# End-to-end test of tools/train.py on the CPU with a tiny model and fake data: trains a short
# 3-stage run, then trains again with a stop and resume, and checks both end with exactly the
# same weights.
# How to run: python tools\test_train.py  (needs torch; prints OK)
# ----------------------------------------------------------------------------------------------
"""End-to-end check of tools/train.py on the CPU with a tiny model and fake data.

    python tools\\test_train.py

Builds a temporary data folder shaped like the real build (all 11 sources, 3
stages, held-out files; tokens below the tiny vocabulary), then:
  1. trains the whole (shortened) run: 3 + 2 + 2 steps over stages s1, s2, s3,
  2. trains again, stopping after 4 steps, and resumes to the end,
and checks that both runs end with the same weights (exact resume), that the
log has losses, evaluations at 2k/4k/8k and checkpoints, and that the final and
EMA weights are saved. No network, GPU or real data needed. Prints OK.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as LD  # noqa: E402


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}")


STAGE_STEPS = {"s1": 3, "s2": 2, "s3": 2}
BATCH_TOKENS = 16_384
VOCAB = 512  # tiny model


# Writes small fake token files for all sources and stages (plus held-out files) in a temporary
# folder.
def make_data(root: Path) -> None:
    rng = np.random.default_rng(0)
    for stage, steps in STAGE_STEPS.items():
        st = C.STAGES[stage]
        rows = LD.rows_per_source(stage, steps * (BATCH_TOKENS // st.seq_len))
        for name, p in LD.stage_files(root, stage).items():
            p.parent.mkdir(parents=True, exist_ok=True)
            n = (rows[name] + 2) * (st.seq_len + 1)
            a = rng.integers(4, VOCAB, n, dtype=np.uint16)
            a[rng.integers(0, n, n // 300)] = 0
            a.tofile(p)
    d = root / "build" / "heldout"
    d.mkdir(parents=True, exist_ok=True)
    for s in C.SOURCES:
        rng.integers(4, VOCAB, 40_000, dtype=np.uint16).tofile(d / f"{s.name}.bin")


# The command-line options for train.py in this test (CPU, tiny model, short stages).
def args(out, root, *extra):
    return ["--device", "cpu", "--tiny", "--out", str(out), "--data-root", str(root),
            "--stage-steps", ",".join(f"{k}={v}" for k, v in STAGE_STEPS.items()),
            "--batch-tokens", str(BATCH_TOKENS), "--micro-tokens", "8192", "--warmup", "2",
            "--ckpt-every", "2", "--eval-every", "0", "--eval-tokens", "16384", "--log-every", "1",
            "--stats-every", "3", "--fp32-muon", *extra]


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    tmp = Path(tmp)
    root = tmp / "data"
    make_data(root)
    a, b = tmp / "run_a", tmp / "run_b"
    train.main(args(a, root))
    train.main(args(b, root, "--max-steps", "4"))
    check("interrupted run stopped at step 4", train.latest_checkpoint(b).name == "step_0000004.pt")
    train.main(args(b, root))
    wa = torch.load(a / "final_model.pt", map_location="cpu")
    wb = torch.load(b / "final_model.pt", map_location="cpu")
    same = all(torch.equal(wa[k], wb[k]) for k in wa)
    check("resumed run ends with exactly the same weights", same,
          str(max(float((wa[k] - wb[k]).abs().max()) for k in wa)))
    check("EMA weights saved", (a / "final_ema.pt").exists())
    log = [json.loads(l) for l in (a / "log.jsonl").read_text().splitlines()]
    steps = [r for r in log if "loss" in r]
    check("a loss logged for every step", [r["step"] for r in steps] == list(range(1, 8)))
    check("losses are finite", all(np.isfinite(r["loss"]) for r in steps))
    evals = [r for r in log if r.get("event") == "eval"]
    check("evaluation at each stage end, at 2k/4k/8k",
          len(evals) == 3 and all(f"heldout/{T}/all" in evals[0] for T in (2048, 4096, 8192)))
    check("per-source held-out losses", "heldout/2048/wikipedia" in evals[0])
    check("monitoring stats logged", any("resid_rms" in r for r in log))
    check("EMA used during the decay", steps[-1]["ema"] is True and steps[0]["ema"] is False)
    stages = [r["stage"] for r in steps]
    check("stages in order s1 x3, s2 x2, s3 x2", stages == ["s1"] * 3 + ["s2"] * 2 + ["s3"] * 2)
print("OK")
