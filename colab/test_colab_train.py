# ----------------------------------------------------------------------------------------------
# File: colab/test_colab_train.py
# Test of colab_train.py without a TPU: a temporary folder plays Google Drive. Checks stage
# switching, checkpoint upload and pruning, resume in a fresh "session", skipping a damaged
# checkpoint, STOP file and Ctrl+C, the plan lock and --s1-steps max. With --real it also runs
# the real train.py (tiny model) and checks exact resume.
# How to run: python colab\test_colab_train.py  (or --real; prints OK)
# ----------------------------------------------------------------------------------------------
"""Tests for colab_train.py (Drive restore / sync / stage switching), no TPU needed.

    python colab/test_colab_train.py          # fast: a stand-in trainer (no torch needed)
    python colab\\test_colab_train.py --real  # also the real tools/train.py, tiny model on CPU

A temporary folder plays Google Drive. Checks:
  * a run goes through s1 -> s2 -> s3; each stage trains on real (checked) data
    while the other stages are same-size placeholders, and the data fingerprint
    never changes (train.py would refuse to resume otherwise),
  * checkpoints reach "Drive" with sha256 .json files, older ones are pruned,
    milestones are kept, final weights and the log are copied,
  * a run stopped half-way resumes from Drive in a fresh "session",
  * a damaged newest checkpoint on Drive is skipped (the previous one is used),
  * a STOP file on Drive and Ctrl+C both stop cleanly with the last step saved,
  * --s1-steps max finds the largest stage 1 the files allow; data that is too
    short is refused before copying; a run's plan cannot change between sessions;
    stage settings after "--" are refused,
  * --real: the run interrupted and resumed through Drive ends with exactly the
    same weights as an uninterrupted run.
Prints OK.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as LD  # noqa: E402

SPEC = "s1=6,s2=4,s3=4"
REAL_SPEC = "s1=3,s2=2,s3=2"


# ---------------------------------------------------------------- stand-in trainer


# A stand-in for train.py (fast, no torch): pretends to train, writes fake checkpoints with the
# data fingerprint, and refuses to resume if the data changed, like the real one. colab_train.py
# starts it during the fast tests.
def fake_train(argv) -> int:
    import argparse

    import colab_train as CT

    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--keep-ckpts", type=int, default=3)
    ap.add_argument("--milestone-every", type=int, default=0)
    ap.add_argument("--stage-steps")
    ap.add_argument("--ckpt-every", type=int, default=2)
    ap.add_argument("--step-sleep", type=float, default=0.05)
    a, _ = ap.parse_known_args(argv)
    steps = CT.stage_steps(a.stage_steps)
    bounds = CT.stage_bounds(steps)
    total = sum(steps.values())
    out, root = Path(a.out), Path(a.data_root)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    fp = {f"{s}/{n}": p.stat().st_size if p.exists() else -1
          for s in C.STAGE_ORDER for n, p in LD.stage_files(root, s).items()}
    step = 0
    cks = CT.local_ckpts(out)
    if cks:
        state = json.loads(cks[-1].read_bytes().split(b"\n", 1)[0])
        if state["data"] != fp:
            print("FAKE TRAIN: data fingerprint changed", flush=True)
            return 3
        step = state["step"]
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    end = total if a.max_steps is None else min(total, a.max_steps)
    checked = set()
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    # Writes one fake checkpoint safely (temporary name, then rename).
    def save(s):
        body = json.dumps({"step": s, "data": fp}).encode() + b"\n" + os.urandom(50_000)
        p = out / "ckpt" / f"step_{s:07d}.pt"
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(body)
        os.replace(tmp, p)
        for old in CT.local_ckpts(out)[:-a.keep_ckpts]:
            old.unlink()

    while step < end:
        stage = CT.stage_at(step, bounds)
        if stage not in checked:  # the stage being trained must be real data, not a placeholder
            for n, p in LD.stage_files(root, stage).items():
                with open(p, "rb") as f:
                    if not any(f.read(4096)):
                        print(f"FAKE TRAIN: {stage}/{n} is a placeholder", flush=True)
                        return 4
            checked.add(stage)
        time.sleep(a.step_sleep)
        step += 1
        log.write(json.dumps({"step": step, "stage": stage}) + "\n")
        log.flush()
        if step % a.ckpt_every == 0 or step == bounds[stage][1] or step == end or stop["flag"]:
            save(step)
        if stop["flag"]:
            break
    if step == total:
        for name in ("final_model.pt", "final_ema.pt"):
            (out / name).write_bytes(os.urandom(10_000))
    return 0


# ---------------------------------------------------------------- helpers


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}", flush=True)


# Writes fake data files and a manifest into the fake Drive folder.
def make_data(root: Path, spec: str, real: bool) -> None:
    import manifest as M

    rng = np.random.default_rng(0)
    steps = {k: int(v) for k, v in (kv.split("=") for kv in spec.split(","))}
    batch = 16_384 if real else C.BATCH_TOKENS
    for stage in C.STAGE_ORDER:
        st = C.STAGES[stage]
        rows = LD.rows_per_source(stage, steps[stage] * (batch // st.seq_len))
        for name, p in LD.stage_files(root, stage).items():
            p.parent.mkdir(parents=True, exist_ok=True)
            n = (rows[name] + 2) * (st.seq_len + 1)
            a = rng.integers(4, 512, n, dtype=np.uint16)
            if real:
                a[rng.integers(0, n, n // 300)] = 0
            a.tofile(p)
    d = root / "build" / "heldout"
    d.mkdir(parents=True, exist_ok=True)
    for s in C.SOURCES:
        rng.integers(4, 512, 40_000, dtype=np.uint16).tofile(d / f"{s.name}.bin")
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "tokenizer.json").write_text("{}")
    M.make(root, root / "manifest.json", workers=2, min_age_min=0, meta={"stage_steps": spec}, quiet=True)


# Runs colab_train.py as a separate process on the fake Drive and returns (exit code, output).
def run(tmp: Path, run_name: str, *extra, train_args=(), real=False, wait=True, quiet=True):
    cmd = [sys.executable, str(HERE / "colab_train.py"), "--drive-root", str(tmp / "drive"),
           "--run", run_name, "--local-data", str(tmp / "local_data"), "--local-runs", str(tmp / "runs"),
           "--device", "cpu", "--sync-interval", "0.2", "--drive-milestone-every", "6", *extra]
    if not real:
        cmd += ["--train-script", __file__]
    cmd += ["--", *train_args]
    kw = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    p = subprocess.Popen(cmd, **kw)
    if not wait:
        return p
    out, _ = p.communicate(timeout=1800)
    if not quiet:
        print(out)
    return p.returncode, out


# Steps of the complete checkpoints on the fake Drive.
def drive_steps(tmp: Path, run_name: str) -> list[int]:
    import colab_train as CT

    return [s for s, _ in CT.drive_ckpts(tmp / "drive" / "runs" / run_name)]


# ---------------------------------------------------------------- tests


# Small checks of single functions (stage lengths, shortfall, --s1-steps max, refused options).
def unit_tests() -> None:
    import colab_train as CT

    full = C.STAGES["s1"].shards * C.STEPS_PER_SHARD
    files = {}
    for stage in C.STAGE_ORDER:
        st = C.STAGES[stage]
        n = 1000 if stage == "s1" else C.STAGES[stage].shards * C.STEPS_PER_SHARD
        rows = LD.rows_per_source(stage, n * (C.BATCH_TOKENS // st.seq_len))
        short = LD.rows_per_source(stage, 900 * (C.BATCH_TOKENS // st.seq_len))
        for name, r in rows.items():
            if stage == "s1" and name == "dclm":
                r = short[name]
            files[f"build/train/{stage}/{name}.bin"] = {"size": r * (st.seq_len + 1) * 2 + 7}
    m = {"files": files}
    check("max s1 steps limited by the short source", CT.max_stage_steps(m, "s1") == 900,
          str(CT.max_stage_steps(m, "s1")))
    check("shortfall reported for 901 steps", CT.stage_shortfall(m, "s1", 901) and
          not CT.stage_shortfall(m, "s1", 900))
    check("full s2 / s3 fit", CT.max_stage_steps(m, "s2") == C.STAGES["s2"].shards * C.STEPS_PER_SHARD)
    check("s1 full length unchanged in config", full == 134_144)
    for bad in (["--", "--stage-steps", "s1=5"], ["--", "--max-steps=9"], ["--", "--decay-steps", "5"]):
        import contextlib
        import io
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # hide argparse's usage text
                CT.parse_args(bad)
            ok = False
        except SystemExit:
            ok = True
        check(f"refuses {bad[1]} after '--'", ok)
    a = CT.parse_args(["--s1-steps", "max", "--", "--micro-tokens", "32768"])
    check("--s1-steps parsed, other train.py args passed through",
          a.s1_steps == "max" and a.passthrough == ["--micro-tokens", "32768"])


# Whole-session tests with the stand-in trainer: full run, resume, damaged checkpoint, STOP
# file, Ctrl+C, plan lock.
def fast_tests(tmp: Path) -> None:
    make_data(tmp / "drive" / "data", SPEC, real=False)
    total = 14

    rc, out = run(tmp, "a", train_args=("--ckpt-every", "2", "--step-sleep", "0.3"))
    check("full run exits 0", rc == 0, out[-3000:])
    check("trained through s1, s2, s3 on real data, fingerprint constant",
          all(f"{s}:" in out for s in ("s1", "s2", "s3")) and "FAKE TRAIN" not in out, out[-3000:])
    ds = drive_steps(tmp, "a")
    check("Drive keeps the newest 2 + milestones", ds == [6, 12, total], str(ds))
    for s in ds:
        j = json.loads((tmp / "drive/runs/a/ckpt" / f"step_{s:07d}.json").read_text())
        import colab_train as CT
        check(f"sha256 of Drive step {s} matches", CT.sha256_file(tmp / "drive/runs/a/ckpt" / f"step_{s:07d}.pt")
              == j["sha256"])
    check("final weights on Drive", all((tmp / "drive/runs/a" / n).exists()
                                        for n in ("final_model.pt", "final_ema.pt", "final_model.json")))
    dlog = [json.loads(l)["step"] for l in (tmp / "drive/runs/a/log.jsonl").read_text().splitlines()]
    check("log on Drive has every step", dlog == list(range(1, total + 1)), str(dlog))
    ld = tmp / "local_data" / "build" / "train"
    if os.name == "posix":
        sparse = all(p.stat().st_blocks == 0 for s in ("s1", "s2") for p in (ld / s).glob("*.bin"))
        check("finished stages replaced by sparse placeholders", sparse)

    rc, out = run(tmp, "b", "--max-steps", "5", train_args=("--ckpt-every", "2", "--step-sleep", "0.2"))
    check("stopped run at step 5", rc == 0 and drive_steps(tmp, "b")[-1] == 5, out[-2000:])
    rc, out = run(tmp, "b", "--fresh-local", train_args=("--ckpt-every", "2", "--step-sleep", "0.2"))
    check("new session restores step 5 from Drive and finishes",
          rc == 0 and "restored step 5" in out and drive_steps(tmp, "b")[-1] == total, out[-3000:])
    dlog = [json.loads(l)["step"] for l in (tmp / "drive/runs/b/log.jsonl").read_text().splitlines()]
    check("resumed log continues without gaps", dlog == list(range(1, total + 1)), str(dlog))

    rc, out = run(tmp, "c", "--max-steps", "4", train_args=("--ckpt-every", "2", "--step-sleep", "0.3"))
    check("run c at step 4", rc == 0 and drive_steps(tmp, "c") == [2, 4], str(drive_steps(tmp, "c")))
    p = tmp / "drive/runs/c/ckpt/step_0000004.pt"
    b = bytearray(p.read_bytes())
    b[-10] ^= 0xFF
    p.write_bytes(bytes(b))
    rc, out = run(tmp, "c", "--fresh-local", "--max-steps", "7", train_args=("--ckpt-every", "2"))
    check("damaged Drive checkpoint skipped, previous one used",
          rc == 0 and "damaged" in out and "restored step 2" in out and drive_steps(tmp, "c")[-1] == 7,
          out[-3000:])

    rc, out = run(tmp, "a", "--stage-steps", "s1=5,s2=4,s3=4")
    check("a run cannot change its plan between sessions", rc != 0 and "must stay the same" in out, out[-1500:])
    d2 = tmp / "drive" / "data_full"  # like the real data: manifest without smoke stage steps
    d2.mkdir()
    m = json.loads((tmp / "drive/data/manifest.json").read_text())
    m["meta"] = {}
    (d2 / "manifest.json").write_text(json.dumps(m))
    rc, out = run(tmp, "f", "--s1-steps", "max", "--data-dir", str(d2))
    check("--s1-steps max refuses data too short for full s2/s3, before copying anything",
          rc != 0 and "too short for this plan" in out and "copying" not in out, out[-1500:])

    if os.name != "posix":
        print("skip STOP-file and Ctrl+C tests (they need Linux, like Colab)")
        return
    p = run(tmp, "d", train_args=("--ckpt-every", "100", "--step-sleep", "0.5"), wait=False)
    time.sleep(6)
    (tmp / "drive/runs/d/STOP").write_text("stop")
    out, _ = p.communicate(timeout=300)
    ds = drive_steps(tmp, "d")
    check("STOP file: clean stop, last step saved to Drive", p.returncode == 0 and ds and 0 < ds[-1] < total
          and "STOP file" in out, out[-3000:])
    rc, out = run(tmp, "d", "--max-steps", str(ds[-1] + 1), train_args=("--step-sleep", "0.05"))
    check("old STOP file removed at the next start", rc == 0 and "removed an old STOP" in out
          and drive_steps(tmp, "d")[-1] == ds[-1] + 1, out[-2000:])

    if True:
        p = run(tmp, "e", train_args=("--ckpt-every", "100", "--step-sleep", "0.5"), wait=False)
        time.sleep(6)
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=300)
        ds = drive_steps(tmp, "e")
        check("Ctrl+C: clean stop, last step saved to Drive",
              p.returncode == 0 and ds and 0 < ds[-1] < total and "interrupt" in out, out[-3000:])


# Runs the real train.py (tiny model, CPU) through colab_train.py: once straight through, once
# interrupted and resumed through the fake Drive, and checks both end with the same weights.
def real_tests(tmp: Path) -> None:
    import torch

    root = tmp / "drive" / "data"
    make_data(root, REAL_SPEC, real=True)
    targs = ("--tiny", "--batch-tokens", "16384", "--micro-tokens", "8192", "--warmup", "2",
             "--ckpt-every", "2", "--eval-every", "0", "--eval-tokens", "16384", "--log-every", "1",
             "--stats-every", "3", "--fp32-muon")
    rc, out = run(tmp, "ra", train_args=targs, real=True)
    check("real train.py: full run through Drive wrapper", rc == 0 and drive_steps(tmp, "ra")[-1] == 7,
          out[-4000:])
    rc, out = run(tmp, "rb", "--max-steps", "4", train_args=targs, real=True)
    check("real train.py: stopped at step 4", rc == 0 and drive_steps(tmp, "rb")[-1] == 4, out[-4000:])
    rc, out = run(tmp, "rb", "--fresh-local", train_args=targs, real=True)
    check("real train.py: resumed from Drive in a fresh session", rc == 0 and "restored step 4" in out,
          out[-4000:])
    wa = torch.load(tmp / "drive/runs/ra/final_model.pt", map_location="cpu")
    wb = torch.load(tmp / "drive/runs/rb/final_model.pt", map_location="cpu")
    check("resumed-through-Drive run ends with exactly the same weights",
          all(torch.equal(wa[k], wb[k]) for k in wa))


if __name__ == "__main__":
    if "--out" in sys.argv:  # called by colab_train.py as the stand-in trainer
        sys.exit(fake_train(sys.argv[1:]))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        unit_tests()
        fast_tests(Path(t) / "fast")
        if "--real" in sys.argv:
            real_tests(Path(t) / "real")
    print("OK")
