# ----------------------------------------------------------------------------------------------
# File: colab/colab_train.py
# What it is for: runs tools/train.py on a Colab TPU with everything stored on Google Drive.
# Each session it restores the newest checkpoint from Drive, copies the current stage's data to
# the VM (checking every file), runs training stage by stage, copies checkpoints back to Drive
# every minute, and stops cleanly before the session ends.
# Used by: the notebook colab/EdgeLLM_Colab_TPU.ipynb (cells 2a, 2b, 3a).
# ----------------------------------------------------------------------------------------------
"""Run tools/train.py on a Colab TPU, with the data and checkpoints on Google Drive.

tools/train.py is used unchanged. This script wraps it:

  1. restores the newest valid checkpoint (and log.jsonl) from Drive into the
     local run folder, so train.py resumes from it,
  2. copies the data of the CURRENT stage from Drive to the local disk (or a RAM
     disk), checking every file's sha256 against manifest.json while copying,
     and puts same-size empty (sparse) placeholder files in place of the other
     stages, so train.py's data fingerprint stays the same in every session,
  3. runs train.py up to the end of that stage (--max-steps), then swaps the
     stage data and continues with the next stage,
  4. in a background thread, copies every new checkpoint to Drive (temporary
     name + rename, sha256 recorded in a .json next to it, keeps the last
     --drive-keep plus milestones), and the log every --sync-interval seconds,
  5. stops cleanly (checkpoint at the end of the current step, synced to Drive)
     when the Colab session time runs out (--session-hours), when a file named
     STOP appears in the Drive run folder, or on Ctrl+C / cell interrupt.

Drive layout (DRIVE = --drive-root, e.g. /content/drive/MyDrive/edgellm):
  DRIVE/code/{src,tools,colab}             the repo (uploaded with rclone)
  DRIVE/data/manifest.json                 sizes + sha256 of every data file
  DRIVE/data/build/train/<stage>/<source>.bin, DRIVE/data/build/heldout/<source>.bin
  DRIVE/smoke/...                          same layout, small subset (--smoke)
  DRIVE/runs/<run>/ckpt/step_XXXXXXX.pt + step_XXXXXXX.json, log.jsonl, final_*.pt

Usage (in the Colab notebook):
  python colab/colab_train.py --drive-root /content/drive/MyDrive/edgellm --run main \
      --session-hours 23 -- --micro-tokens 32768 --ckpt-every 500
Everything after "--" goes to tools/train.py unchanged.
Run the same command again in every new session; it continues where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as LD  # noqa: E402

CHUNK = 16 << 20
GB = 1 << 30
MARKER = ".verified.json"  # in the local data folder: files copied and checked this session


# Prints a message with the time, so the Colab output is easy to follow.
def say(msg: str) -> None:
    print(f"[colab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- helpers


# Shows copy progress (GB done, speed, minutes left) at most every 30 seconds.
class Progress:
    # Starts the counter for a copy of `total` bytes.
    def __init__(self, total: int, label: str):
        self.total, self.label, self.done = total, label, 0
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.last = 0.0

    # Adds copied bytes and prints a progress line now and then (thread-safe).
    def add(self, n: int) -> None:
        with self.lock:
            self.done += n
            now = time.time()
            if now - self.last >= 30:
                self.last = now
                el = max(now - self.t0, 1e-6)
                rate = self.done / el
                eta = (self.total - self.done) / rate if rate else 0
                say(f"{self.label}: {self.done / GB:.1f} / {self.total / GB:.1f} GB, "
                    f"{rate / (1 << 20):.0f} MB/s, about {eta / 60:.0f} min left")


# Copies a file and computes its SHA-256 checksum at the same time. Writes to a temporary name
# first and renames at the end, so a broken copy never looks complete.
def copy_hash(src: Path, dst: Path, progress: Progress | None = None) -> str:
    """Copy src -> dst (temporary name, then rename) and return the sha256 of the bytes copied."""
    h = hashlib.sha256()
    tmp = dst.with_name(dst.name + ".partial")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            b = fi.read(CHUNK)
            if not b:
                break
            fo.write(b)
            h.update(b)
            if progress:
                progress.add(len(b))
        fo.flush()
        try:
            os.fsync(fo.fileno())
        except OSError:  # some mounts (e.g. Google Drive) may not support fsync; the copy is still complete
            pass
    os.replace(tmp, dst)
    return h.hexdigest()


# Saves a JSON file safely (temporary name, then rename).
def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# Computes the SHA-256 checksum of a file.
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# Reads the step number from a checkpoint file name (step_0001000.pt -> 1000).
def ckpt_step(p: Path) -> int:
    return int(p.name.split("_")[1].split(".")[0])


# Checkpoints in the local run folder, oldest first.
def local_ckpts(run: Path) -> list[Path]:
    return sorted((run / "ckpt").glob("step_*.pt"), key=ckpt_step)


# The step of the newest local checkpoint (0 if there is none).
def local_step(run: Path) -> int:
    cks = local_ckpts(run)
    return ckpt_step(cks[-1]) if cks else 0


# ---------------------------------------------------------------- plan


# Steps per stage: the full plan, or the lengths given like "s1=150,s2=30,s3=20".
def stage_steps(spec: str | None) -> dict[str, int]:
    steps = {s: C.STAGES[s].shards * C.STEPS_PER_SHARD for s in C.STAGE_ORDER}
    if spec:
        for kv in spec.split(","):
            k, v = kv.split("=")
            steps[k.strip()] = int(v)
    return steps


# Start and end step of every stage.
def stage_bounds(steps: dict[str, int]) -> dict[str, tuple[int, int]]:
    out, start = {}, 0
    for s in C.STAGE_ORDER:
        out[s] = (start, start + steps[s])
        start += steps[s]
    return out


# Which stage a global step is in (None after the end).
def stage_at(step: int, bounds) -> str | None:
    for s, (_, b) in bounds.items():
        if step < b:
            return s
    return None


# Using the file sizes in manifest.json, lists the sources whose file is too short for a stage
# of the given length (empty list = enough data).
def stage_shortfall(manifest: dict, stage: str, steps: int) -> list[str]:
    """Sources whose file (per manifest sizes) has fewer rows than `steps` of this stage need."""
    st = C.STAGES[stage]
    L = st.seq_len + 1
    rows = LD.rows_per_source(stage, steps * (C.BATCH_TOKENS // st.seq_len))
    out = []
    for name, need in rows.items():
        e = manifest["files"].get(f"build/train/{stage}/{name}.bin")
        have = e["size"] // 2 // L if e else 0
        if have < need:
            out.append(f"{stage}/{name}: {have:,} rows of {L} tokens, needs {need:,}")
    return out


# The longest stage the uploaded files allow (searches for the largest number of steps with no
# shortfall). Used for S1_STEPS = "max".
def max_stage_steps(manifest: dict, stage: str) -> int:
    """Largest number of steps of `stage` that the files in the manifest can serve."""
    lo, hi = 0, C.STAGES[stage].shards * C.STEPS_PER_SHARD
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if stage_shortfall(manifest, stage, mid):
            hi = mid - 1
        else:
            lo = mid
    return lo


# The data file paths (relative) of one stage.
def stage_rel(stage: str) -> list[str]:
    return sorted(f"build/train/{stage}/{p.name}" for p in LD.stage_files(".", stage).values())


# ---------------------------------------------------------------- data


# The data copy on the Colab VM: real, checked files for the current stage, and empty same-size
# placeholder files for the other stages.
class LocalData:
    """The local copy of the data: real files for one stage, placeholders for the others."""

    # Remembers where the data is on Drive and locally, and which files were already copied and
    # checked in this session.
    def __init__(self, src: Path, dst: Path, manifest: dict, workers: int):
        self.src, self.dst, self.files, self.workers = src, dst, manifest["files"], workers
        self.marker_path = dst / MARKER
        self.verified = {}
        if self.marker_path.exists():
            self.verified = json.loads(self.marker_path.read_text(encoding="utf-8"))
        dst.mkdir(parents=True, exist_ok=True)

    # Saves the list of copied-and-checked files.
    def _save_marker(self) -> None:
        write_json(self.marker_path, self.verified)

    # Files every stage needs: the held-out files and the tokenizer.
    def common(self) -> list[str]:
        return sorted(r for r in self.files if r.startswith(("build/heldout/", "tokenizer/")))

    # True if a local file is a complete, checked copy (right size and checksum).
    def _is_real(self, rel: str) -> bool:
        p = self.dst / rel
        v = self.verified.get(rel)
        return bool(v) and p.exists() and p.stat().st_size == v["size"] == self.files[rel]["size"] \
            and v["sha256"] == self.files[rel]["sha256"]

    # Gets the VM ready for a stage: turns other stages' files into placeholders (frees space),
    # checks there is enough space, then copies this stage's files from Drive in parallel and
    # checks each one against the manifest.
    def prepare(self, stage: str) -> None:
        missing = []
        for other in C.STAGE_ORDER:
            missing += [r for r in stage_rel(other) if r not in self.files]
        if missing:
            raise SystemExit("manifest.json has no entry for:\n  " + "\n  ".join(sorted(set(missing))) +
                             "\nRun colab/manifest.py make on the laptop after the build has finished, "
                             "and upload manifest.json again.")
        # 1) other stages -> placeholders (frees the disk before copying)
        for other in C.STAGE_ORDER:
            if other == stage:
                continue
            for rel in stage_rel(other):
                p = self.dst / rel
                size = self.files[rel]["size"]
                if self._is_real(rel):
                    p.unlink()
                    self.verified.pop(rel, None)
                    self._save_marker()
                if not (p.exists() and p.stat().st_size == size):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with open(p, "wb") as f:
                        f.truncate(size)  # sparse: takes no space, reads as zeros, never trained on
        # 2) this stage + held-out + tokenizer -> real, checked copies
        todo = [r for r in stage_rel(stage) + self.common() if not self._is_real(r)]
        if not todo:
            say(f"data for {stage} already local and checked")
            return
        total = sum(self.files[r]["size"] for r in todo)
        free = shutil.disk_usage(self.dst).free
        for r in todo:  # space held by stale copies / placeholders of these files comes back
            p = self.dst / r
            if p.exists():
                free += p.stat().st_blocks * 512 if hasattr(p.stat(), "st_blocks") else 0
        if free < total + GB:
            raise SystemExit(f"not enough space in {self.dst}: need {total / GB:.1f} GB, "
                             f"free {free / GB:.1f} GB. Use --local-data /dev/shm/edgellm_data "
                             f"(RAM disk) or a runtime with a bigger disk.")
        say(f"copying {len(todo)} files ({total / GB:.1f} GB) for {stage} from Drive, checking sha256")
        prog = Progress(total, f"copy {stage}")

        # Copies one file from Drive and checks its checksum; tries twice, then stops with an
        # error.
        def one(rel: str) -> tuple[str, str]:
            want = self.files[rel]["sha256"]
            for attempt in (1, 2):
                got = copy_hash(self.src / rel, self.dst / rel, prog)
                if got == want:
                    return rel, got
                say(f"sha256 mismatch for {rel} (attempt {attempt})")
            raise SystemExit(f"{rel}: the copy on Drive does not match manifest.json "
                             f"(sha256 {got[:12]}... != {want[:12]}...). Upload it again.")

        # biggest first, so the long files start early
        todo.sort(key=lambda r: -self.files[r]["size"])
        with ThreadPoolExecutor(self.workers) as ex:
            for rel, got in ex.map(one, todo):
                self.verified[rel] = {"size": self.files[rel]["size"], "sha256": got}
                self._save_marker()
        el = time.time() - prog.t0
        say(f"copied {total / GB:.1f} GB in {el / 60:.1f} min ({total / max(el, 1e-6) / (1 << 20):.0f} MB/s), "
            f"all sha256 match")


# Picks where to put the data on the VM: the normal disk if it has room, else the RAM disk
# (/dev/shm), else stops with an error.
def choose_local_data(arg: str, need: int, runs_dir: Path) -> Path:
    if arg != "auto":
        return Path(arg)
    disk = Path("/content") if Path("/content").exists() else runs_dir.parent
    free = shutil.disk_usage(disk).free
    if free >= need + 12 * GB:  # + room for checkpoints on the same disk
        return disk / "edgellm_data"
    shm = Path("/dev/shm")
    if shm.exists():
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        want = need + 4 * GB
        if shutil.disk_usage(shm).total < want and want < ram - 20 * GB:
            subprocess.run(["mount", "-o", f"remount,size={want // GB + 1}G", str(shm)], check=False)
        if shutil.disk_usage(shm).free >= want - 2 * GB:
            say(f"local disk has {free / GB:.0f} GB free, data needs {need / GB:.0f} GB: using the RAM disk /dev/shm")
            return shm / "edgellm_data"
    raise SystemExit(f"no place for {need / GB:.0f} GB of data: {disk} has {free / GB:.0f} GB free "
                     f"and /dev/shm is too small. Pass --local-data PATH.")


USERCUSTOMIZE = '''\
# Written by colab/colab_train.py: turn on the XLA persistent compile cache in
# train.py without changing train.py (Python imports usercustomize at start-up).
import os
try:
    import torch_xla.runtime as _xr
    _xr.initialize_cache(os.environ["EDGELLM_XLA_CACHE"], readonly=False)
except Exception as _e:  # never stop training over the cache
    print("XLA compile cache not enabled:", repr(_e), flush=True)
'''


# Turns on the XLA compile cache for train.py without changing train.py (through a small
# usercustomize.py that Python loads at start-up). Later stages and restarts then compile
# faster.
def xla_cache_env(env: dict, cache: Path) -> dict:
    boot = cache.parent / (cache.name + "_boot")
    boot.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    (boot / "usercustomize.py").write_text(USERCUSTOMIZE, encoding="utf-8")
    env = dict(env, EDGELLM_XLA_CACHE=str(cache))
    env["PYTHONPATH"] = str(boot) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


# ---------------------------------------------------------------- Drive checkpoints


# Checkpoints on Drive that are complete (their .json checksum file exists), oldest first.
def drive_ckpts(drive_run: Path) -> list[tuple[int, dict]]:
    """Committed checkpoints on Drive (the .json is written after the .pt is complete)."""
    out = []
    for j in (drive_run / "ckpt").glob("step_*.json"):
        try:
            info = json.loads(j.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (drive_run / "ckpt" / f"step_{info['step']:07d}.pt").exists():
            out.append((info["step"], info))
    return sorted(out, key=lambda t: t[0])


# At the start of a session: copies the newest good checkpoint from Drive to the VM (skips a
# damaged one), plus the log and any final weights.
def restore(local_run: Path, drive_run: Path) -> None:
    (local_run / "ckpt").mkdir(parents=True, exist_ok=True)
    have = local_step(local_run) if local_ckpts(local_run) else -1
    for step, info in reversed(drive_ckpts(drive_run)):
        if step <= have:
            break
        name = f"step_{step:07d}.pt"
        say(f"restoring {name} ({info['size'] / GB:.2f} GB) from Drive")
        got = copy_hash(drive_run / "ckpt" / name, local_run / "ckpt" / name)
        if got == info["sha256"]:
            say(f"restored step {step:,} (sha256 ok)")
            break
        say(f"{name} on Drive is damaged (sha256 mismatch), trying the previous one")
        (local_run / "ckpt" / name).unlink()
    dl, ll = drive_run / "log.jsonl", local_run / "log.jsonl"
    if dl.exists() and (not ll.exists() or dl.stat().st_size > ll.stat().st_size):
        shutil.copyfile(dl, ll)
    for name in ("final_model.pt", "final_ema.pt"):
        if (drive_run / name).exists() and not (local_run / name).exists():
            shutil.copyfile(drive_run / name, local_run / name)


# Background helper that copies new checkpoints, final weights and the log to Drive, removes old
# checkpoints there, and notices a STOP file.
class DriveSync:
    # Sets up the helper (does not start it yet).
    def __init__(self, local_run: Path, drive_run: Path, keep: int, milestone_every: int, interval: float):
        self.local, self.drive = local_run, drive_run
        self.keep, self.milestone, self.interval = keep, milestone_every, interval
        self.stop_requested = False
        self._evt = threading.Event()
        self._lock = threading.Lock()
        self._log_size = -1
        self.t = threading.Thread(target=self._run, daemon=True)
        (drive_run / "ckpt").mkdir(parents=True, exist_ok=True)

    # Starts the background thread.
    def start(self) -> "DriveSync":
        self.t.start()
        return self

    # Stops the background thread and does one last sync.
    def close(self) -> None:
        self._evt.set()
        self.t.join(timeout=3600)
        self.sync_once()  # final pass

    # The background loop: sync, wait, repeat. Problems are printed, and it tries again next
    # time.
    def _run(self) -> None:
        while not self._evt.wait(self.interval):
            try:
                self.sync_once()
            except Exception as e:  # keep training; try again next time
                say(f"Drive sync problem (will retry): {e!r}")

    # Copies one file to Drive and writes its .json (size, checksum, time) last, so the .json
    # marks the copy as complete.
    def _upload(self, src: Path, name: str, step: int | None) -> None:
        t0 = time.time()
        folder = self.drive / "ckpt" if step is not None else self.drive
        dst = folder / name
        try:
            sha = copy_hash(src, dst)
        except FileNotFoundError:
            return  # pruned locally before we got to it
        info = {"step": step, "size": dst.stat().st_size, "sha256": sha,
                "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(folder / (Path(name).stem + ".json"), info)  # written last = "complete"
        say(f"saved {name} to Drive ({info['size'] / GB:.2f} GB, {time.time() - t0:.0f} s)")

    # One sync round: upload the newest checkpoint (and milestones), prune old ones, upload
    # final weights and the log, and check for a STOP file.
    def sync_once(self) -> None:
        with self._lock:
            on_drive = {s for s, _ in drive_ckpts(self.drive)}
            newest = max(on_drive, default=-1)
            local = local_ckpts(self.local)
            new = [p for p in local if ckpt_step(p) > newest]
            for p in new:
                s = ckpt_step(p)
                if p is new[-1] or (self.milestone and s % self.milestone == 0):
                    self._upload(p, p.name, s)
            self._prune()
            for name in ("final_model.pt", "final_ema.pt"):
                p = self.local / name
                if p.exists() and not (self.drive / (Path(name).stem + ".json")).exists():
                    self._upload(p, name, None)
            lg = self.local / "log.jsonl"
            if lg.exists() and lg.stat().st_size != self._log_size:
                self._log_size = lg.stat().st_size
                tmp = self.drive / "log.jsonl.partial"
                shutil.copyfile(lg, tmp)
                os.replace(tmp, self.drive / "log.jsonl")
            if (self.drive / "STOP").exists():
                self.stop_requested = True

    # Deletes old checkpoints on Drive, keeping the newest few and the milestones, plus
    # leftovers of interrupted uploads.
    def _prune(self) -> None:
        cks = drive_ckpts(self.drive)
        if not cks:
            return
        keep = {s for s, _ in cks[-self.keep:]}
        if self.milestone:
            keep |= {s for s, _ in cks if s % self.milestone == 0}
        d = self.drive / "ckpt"
        for s, _ in cks:
            if s not in keep:
                (d / f"step_{s:07d}.json").unlink(missing_ok=True)  # uncommit first
                (d / f"step_{s:07d}.pt").unlink(missing_ok=True)
        newest = cks[-1][0]
        for p in d.glob("step_*.pt"):  # leftovers of interrupted uploads
            if ckpt_step(p) < newest and not p.with_suffix(".json").exists():
                p.unlink(missing_ok=True)


# ---------------------------------------------------------------- main


# Reads the wrapper's own options; everything after "--" is passed on to train.py. Refuses
# train.py options that the wrapper must control itself.
def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/edgellm")
    ap.add_argument("--run", default="main", help="run name: Drive folder runs/<run>")
    ap.add_argument("--smoke", action="store_true", help="use DRIVE/smoke (small subset) instead of DRIVE/data")
    ap.add_argument("--data-dir", default=None, help="data folder on Drive (default DRIVE/data or DRIVE/smoke)")
    ap.add_argument("--local-data", default="auto", help="local data folder; auto = /content or /dev/shm")
    ap.add_argument("--local-runs", default="/content/runs")
    ap.add_argument("--fresh-local", action="store_true",
                    help="delete the local run folder first (forces a restore from Drive; tests)")
    ap.add_argument("--device", default="xla")
    ap.add_argument("--stage-steps", default=None,
                    help="e.g. s1=150,s2=30,s3=20 (default: from manifest meta for --smoke, else config)")
    ap.add_argument("--s1-steps", default=None,
                    help="shorter stage 1 for the real run: a number, or 'max' = as many steps as the "
                         "uploaded s1 files allow (s2/s3 stay full; LR decay stays the last 10B tokens). "
                         "Must stay the same for the whole run.")
    ap.add_argument("--max-steps", type=int, default=None, help="stop at this global step")
    ap.add_argument("--session-hours", type=float, default=None,
                    help="stop cleanly this many hours after the VM started (Colab limit is 24)")
    ap.add_argument("--drive-keep", type=int, default=2, help="newest checkpoints kept on Drive")
    ap.add_argument("--drive-milestone-every", type=int, default=20_000,
                    help="checkpoints at multiples of this step are never deleted from Drive (0 = off)")
    ap.add_argument("--sync-interval", type=float, default=60.0)
    ap.add_argument("--copy-workers", type=int, default=4)
    ap.add_argument("--train-script", default=str(REPO / "tools" / "train.py"))
    ap.add_argument("--xla-cache", default="/content/xla_cache",
                    help="persistent XLA compile cache, so later stages/runs in the session skip "
                         "recompiling ('' = off)")
    a = ap.parse_args(argv)
    owned = ("--stage-steps", "--max-steps", "--out", "--data-root", "--device", "--decay-steps")
    bad = [x for x in passthrough if x.split("=")[0] in owned]
    if bad:
        ap.error(f"{', '.join(bad)} after '--' would go to train.py only; this wrapper must know them "
                 "(it decides where each stage ends). Use --s1-steps / --stage-steps / --max-steps "
                 "before '--' instead.")
    a.passthrough = passthrough
    return a


# The whole session: check the manifest and the plan (and lock it in plan.json), restore from
# Drive, then for each stage copy its data and run train.py up to the stage end, while syncing
# to Drive; stop cleanly on session timeout, STOP file or interrupt.
def main(argv=None) -> int:
    a = parse_args(argv)
    drive = Path(a.drive_root)
    data_src = Path(a.data_dir) if a.data_dir else drive / ("smoke" if a.smoke else "data")
    mf = data_src / "manifest.json"
    if not mf.exists():
        raise SystemExit(f"{mf} not found: upload the data and manifest first (see colab/README.md)")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    spec = a.stage_steps or manifest.get("meta", {}).get("stage_steps")
    decay = None
    if a.s1_steps:
        if spec:
            raise SystemExit("--s1-steps cannot be combined with --stage-steps / --smoke")
        full = stage_steps(None)
        n = max_stage_steps(manifest, "s1") if a.s1_steps.strip().lower() == "max" else int(a.s1_steps)
        spec = f"s1={n},s2={full['s2']},s3={full['s3']}"
        decay = C.LR_DECAY_TOKENS // C.BATCH_TOKENS  # what train.py uses for the full run
        say(f"stage 1 shortened to {n:,} of {full['s1']:,} steps "
            f"({(full['s1'] - n) * C.BATCH_TOKENS / 1e9:.2f}B fewer tokens); LR decay {decay:,} steps")
    steps = stage_steps(spec)
    short = [x for s in C.STAGE_ORDER for x in stage_shortfall(manifest, s, steps[s])]
    if short:
        raise SystemExit("the data in manifest.json is too short for this plan:\n  " + "\n  ".join(short) +
                         f"\nLargest stage 1 these files allow: {max_stage_steps(manifest, 's1'):,} steps "
                         "(use --s1-steps max, or S1_STEPS = 'max' in the notebook)")
    bounds = stage_bounds(steps)
    total = sum(steps.values())
    end_all = total if a.max_steps is None else min(total, a.max_steps)

    drive_run = drive / "runs" / a.run
    local_run = Path(a.local_runs) / a.run
    if a.fresh_local and local_run.exists():
        shutil.rmtree(local_run)
    drive_run.mkdir(parents=True, exist_ok=True)
    local_run.mkdir(parents=True, exist_ok=True)
    plan = {"data": data_src.name, "stage_steps": spec, "decay_steps": decay}
    plan_file = drive_run / "plan.json"
    if plan_file.exists():
        old = json.loads(plan_file.read_text(encoding="utf-8"))
        if old != plan:
            raise SystemExit(f"run '{a.run}' was started with {old}, now {plan}.\n"
                             "The plan must stay the same for the whole run (same S1_STEPS, same data). "
                             "Use the old settings, or a new run name to start over.")
    else:
        write_json(plan_file, plan)
    if (drive_run / "STOP").exists():
        (drive_run / "STOP").unlink()
        say("removed an old STOP file from the Drive run folder")
    for p in (drive_run / "ckpt").glob("*.partial") if (drive_run / "ckpt").exists() else []:
        p.unlink(missing_ok=True)

    deadline = None
    if a.session_hours:
        try:
            up = float(Path("/proc/uptime").read_text().split()[0])
        except OSError:
            up = 0.0
        deadline = time.time() - up + a.session_hours * 3600
        say(f"session stops by {time.strftime('%Y-%m-%d %H:%M', time.localtime(deadline))} "
            f"({(deadline - time.time()) / 3600:.1f} h from now)")

    say(f"run '{a.run}': data {data_src}, {total:,} steps "
        + ", ".join(f"{s} {steps[s]:,}" for s in C.STAGE_ORDER))
    restore(local_run, drive_run)
    step = local_step(local_run)
    say(f"starting at step {step:,}" + (" (new run)" if step == 0 else ""))
    if step >= end_all:
        say("nothing to do: already at the end")
        return 0

    data = None
    sync = DriveSync(local_run, drive_run, a.drive_keep, a.drive_milestone_every, a.sync_interval).start()
    state = {"child": None, "stopping": False}

    # Asks train.py to stop cleanly (it saves a checkpoint at the end of the step); a second
    # request kills it at once.
    def request_stop(reason: str) -> None:
        ch = state["child"]
        if state["stopping"]:
            if ch and ch.poll() is None:
                say("second stop request: killing train.py now (resumes from the last checkpoint)")
                ch.kill()
            return
        state["stopping"] = True
        say(f"stopping ({reason}): train.py saves a checkpoint at the end of this step")
        if ch and ch.poll() is None:
            if os.name == "posix":
                ch.send_signal(signal.SIGINT)
            else:  # Windows (local tests only; Colab is Linux): no clean-stop signal there
                say("Windows: stopping train.py at once (resumes from the last checkpoint)")
                ch.terminate()

    # Turns Ctrl+C / a stop signal into a clean-stop request.
    def on_signal(signum, frame):
        request_stop("interrupt")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    rc = 0
    try:
        while not state["stopping"]:
            step = local_step(local_run)
            if step >= end_all:
                break
            stage = stage_at(step, bounds)
            if deadline and time.time() > deadline - 30 * 60:
                say("less than 30 min of session left: not starting another stage")
                break
            if data is None:
                # space for the biggest stage still to come + held-out + tokenizer
                need = max(sum(manifest["files"][r]["size"] for r in stage_rel(s)) for s in
                           C.STAGE_ORDER[C.STAGE_ORDER.index(stage):]) + sum(
                    v["size"] for r, v in manifest["files"].items()
                    if r.startswith(("build/heldout/", "tokenizer/")))
                local_data = choose_local_data(a.local_data, need, Path(a.local_runs))
                say(f"local data folder: {local_data}")
                data = LocalData(data_src, local_data, manifest, a.copy_workers)
            data.prepare(stage)
            if state["stopping"]:
                break
            stop_at = min(bounds[stage][1], end_all)
            cmd = [sys.executable, a.train_script, "--device", a.device, "--out", str(local_run),
                   "--data-root", str(data.dst), "--max-steps", str(stop_at),
                   "--keep-ckpts", "2", "--milestone-every", "0"]
            if spec:
                cmd += ["--stage-steps", spec]
            if decay is not None:
                cmd += ["--decay-steps", str(decay)]
            cmd += a.passthrough
            env = dict(os.environ, EDGELLM_DATA=str(data.dst))
            if a.device == "xla":
                env.setdefault("PJRT_DEVICE", "TPU")
                if a.xla_cache:
                    env = xla_cache_env(env, Path(a.xla_cache))
            say(f"{stage}: steps {step:,} -> {stop_at:,}\n  " + " ".join(cmd))
            kw = {"start_new_session": True} if os.name == "posix" else {}
            state["child"] = subprocess.Popen(cmd, env=env, cwd=str(REPO), **kw)
            while state["child"].poll() is None:
                time.sleep(2)
                if sync.stop_requested and not state["stopping"]:
                    request_stop("STOP file on Drive")
                if deadline and time.time() > deadline and not state["stopping"]:
                    request_stop("session time is up")
            rc = state["child"].returncode
            state["child"] = None
            if rc != 0:
                say(f"train.py exited with code {rc}")
                break
            if local_step(local_run) <= step and not state["stopping"]:
                say("train.py made no progress; stopping to avoid a loop")
                rc = 1
                break
    finally:
        say("final sync to Drive ...")
        sync.close()
        cks = drive_ckpts(drive_run)
        say(f"Drive has checkpoints at steps {[s for s, _ in cks]}; "
            f"newest step {cks[-1][0] if cks else 0:,} of {total:,}")
    if local_step(local_run) >= total:
        say("training finished: final_model.pt / final_ema.pt are in the Drive run folder")
    elif rc == 0:
        say("stopped cleanly. Run the same cell again (in a new session if needed) to continue.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
