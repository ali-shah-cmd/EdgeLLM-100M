# ----------------------------------------------------------------------------------------------
# File: tools/train.py
# What it is for: THE training program. Trains the model through the 3 stages, logs progress,
# evaluates on held-out data, saves checkpoints, and resumes from the newest checkpoint when
# started again. Runs on CPU, NVIDIA GPU, or TPU/Trainium (XLA).
# How to run: see the docstring below; on Colab it is started by colab/colab_train.py.
# ----------------------------------------------------------------------------------------------
"""Train EdgeLLM on the built token files (stages s1 -> s2 -> s3).

Devices: --device xla (AWS Trainium, via torch-neuronx / torch-xla), cuda, or cpu.
Several devices (e.g. the 2 NeuronCores of a trn1.2xlarge) run as data-parallel
workers started with torchrun; each gets its half of every global batch.

Per global step (BATCH_TOKENS tokens, the same in every stage):
  * each device takes its rows of the batch (edgellm_data.loader.StageLoader,
    stateless: batch N is always the same batch, so resuming is exact),
  * runs them in micro-batches of --micro-tokens, accumulating gradients,
  * gradients are averaged over devices, clipped (GRAD_CLIP), and Muon + AdamW
    step with the WSD learning rate; EMA runs during the decay.
Every --ckpt-every steps (and at each stage end, and on SIGTERM, e.g. a spot
interruption) a checkpoint is written: model, both optimizers, EMA, step, RNG,
config and a fingerprint of the data files. The same command resumes from the
newest checkpoint in --out.
Every --eval-every steps: held-out loss per source at 2k, 4k and 8k context.
Every --log-every steps: loss, learning rate, gradient norm, clip rate,
tokens/s; every --stats-every steps: residual size per layer, gate values.
Logs go to <out>/log.jsonl and the console.

Usage:
  laptop smoke test (tiny model, fake data):  python tools\\test_train.py
  Trainium (2 NeuronCores):
    torchrun --nproc_per_node=2 tools/train.py --device xla --out /data/runs/edgellm
  single GPU:  python tools/train.py --device cuda --out runs/edgellm
Environment: EDGELLM_DATA = folder that holds build/ (and EDGELLM_TOKENIZER only
for decoding samples).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import queue
import random
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from edgellm_data import config as C  # noqa: E402
from edgellm_data import loader as LD  # noqa: E402
from edgellm_model import optim as O  # noqa: E402
from edgellm_model.model import EdgeLLM, ModelConfig  # noqa: E402

EVAL_LENS = (2048, 4096, 8192)


# ---------------------------------------------------------------- devices


# Hides the differences between CPU, GPU and TPU/XLA (and between one and several devices), so
# the training loop is the same everywhere.
class Device:
    """cpu / cuda / xla, with optional data parallelism over several processes."""

    # Picks the device and, with several devices, connects them to each other.
    def __init__(self, kind: str, cpu_bf16: bool = False):
        import torch.distributed as dist

        self.kind = kind
        self.dist = dist
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.cpu_bf16 = cpu_bf16
        if kind == "xla":
            import torch_xla.core.xla_model as xm

            self.xm = xm
            if self.world > 1:
                import torch_xla.distributed.xla_backend  # noqa: F401  (registers "xla")

                dist.init_process_group("xla", init_method="xla://")
            self.dev = xm.xla_device()
        elif kind == "cuda":
            local = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local)
            if self.world > 1:
                dist.init_process_group("nccl")
            self.dev = torch.device("cuda", local)
        else:
            if self.world > 1:
                dist.init_process_group("gloo")
            self.dev = torch.device("cpu")

    # True for the main process (the one that writes logs and checkpoints).
    @property
    def main(self) -> bool:
        return self.rank == 0

    # Turns on 16-bit (bf16) math where the device supports it.
    def autocast(self):
        if self.kind == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if self.kind == "xla":
            return torch.autocast("xla", dtype=torch.bfloat16)
        if self.cpu_bf16:
            return torch.autocast("cpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # On XLA (TPU), tells the device to actually run the work collected so far. Does nothing
    # elsewhere.
    def mark_step(self) -> None:
        if self.kind == "xla":
            self.xm.mark_step()

    # With several devices, averages the gradients over all of them.
    def average_grads(self, params) -> None:
        if self.world == 1:
            return
        grads = [p.grad for p in params if p.grad is not None]
        if self.kind == "xla":
            self.xm.all_reduce(self.xm.REDUCE_SUM, grads, scale=1.0 / self.world)
        else:
            for g in grads:
                self.dist.all_reduce(g)
                g.div_(self.world)

    # With several devices, waits until all of them reach this point.
    def barrier(self) -> None:
        if self.world > 1:
            if self.kind == "xla":
                self.xm.rendezvous("barrier")
            else:
                self.dist.barrier()

    # Saves an object (checkpoint, weights) safely: write a temporary file, then rename it, so a
    # crash never leaves a half-written file.
    def save(self, obj, path: Path) -> None:
        """Written by the main process only, atomically (tmp file + rename)."""
        tmp = path.with_suffix(".tmp")
        if self.kind == "xla":
            self.xm.save(obj, str(tmp))  # moves tensors to the CPU; master only
        elif self.main:
            torch.save(obj, tmp)
        if self.main:
            os.replace(tmp, path)
        self.barrier()


# ---------------------------------------------------------------- schedule over stages


# The run plan: how many steps each stage has and how many tokens per step.
@dataclasses.dataclass
class Plan:
    stage_steps: dict  # stage -> steps
    batch_tokens: int

    # Total number of steps in the run.
    @property
    def total(self) -> int:
        return sum(self.stage_steps.values())

    # Turns a global step into (stage, step inside the stage).
    def stage_of(self, step: int) -> tuple[str, int]:
        for name in C.STAGE_ORDER:
            n = self.stage_steps[name]
            if step < n:
                return name, step
            step -= n
        raise IndexError("step past the end of the run")

    # The global step at which a stage begins.
    def stage_start(self, stage: str) -> int:
        out = 0
        for name in C.STAGE_ORDER:
            if name == stage:
                return out
            out += self.stage_steps[name]
        raise KeyError(stage)


# Records the size of every training data file. Saved in each checkpoint; if the data changes,
# resuming is refused (so a run never mixes different data).
def data_fingerprint(root: Path) -> dict:
    out = {}
    for stage in C.STAGE_ORDER:
        for name, p in LD.stage_files(root, stage).items():
            out[f"{stage}/{name}"] = p.stat().st_size if p.exists() else -1
    return out


# ---------------------------------------------------------------- data prefetch


# Reads the next batches from disk in a background thread, so the model never waits for data.
class Prefetcher:
    """Reads the next batches on a background thread (numpy memmap reads release the GIL)."""

    # Starts the background reading thread at the given step.
    def __init__(self, root, plan: Plan, start: int, rank: int, world: int, seed: int, depth: int = 3):
        self.root, self.plan, self.rank, self.world, self.seed = root, plan, rank, world, seed
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.loaders: dict = {}
        self.error = None
        self._stop = False
        self.t = threading.Thread(target=self._run, args=(start,), daemon=True)
        self.t.start()

    # Opens the data of a stage (only one stage is kept open at a time).
    def _loader(self, stage):
        if stage not in self.loaders:
            self.loaders.clear()  # one stage at a time (the s1 schedule is large)
            self.loaders[stage] = LD.StageLoader(self.root, stage, seed=self.seed,
                                                 steps=self.plan.stage_steps[stage],
                                                 batch_tokens=self.plan.batch_tokens)
        return self.loaders[stage]

    # The background loop: reads batch after batch and puts them in a small queue.
    def _run(self, step):
        try:
            while step < self.plan.total and not self._stop:
                stage, local = self.plan.stage_of(step)
                x, y = self._loader(stage).batch(local, self.rank, self.world)
                while not self._stop:  # put, but give up when closing
                    try:
                        self.q.put((step, stage, x, y), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                step += 1
        except Exception as e:  # reported by get()
            self.error = e
            self.q.put(None)

    # Stops the background thread and closes the data files.
    def close(self) -> None:
        """Stop the reader thread and release the data files (Windows cannot delete
        or replace files that are still memory-mapped)."""
        self._stop = True
        self.t.join(timeout=30)
        self.loaders.clear()

    # Takes the next batch from the queue (raises an error if reading failed).
    def get(self):
        item = self.q.get()
        if item is None:
            raise RuntimeError(f"data loading failed: {self.error!r}")
        return item


# ---------------------------------------------------------------- checkpoints


# The newest checkpoint file in the run folder, or None.
def latest_checkpoint(out: Path) -> Path | None:
    cks = sorted((out / "ckpt").glob("step_*.pt"))
    return cks[-1] if cks else None


# Deletes old checkpoints, keeping the newest few and every milestone (e.g. every 10,000 steps).
def prune_checkpoints(out: Path, keep: int, milestone: int) -> None:
    cks = sorted((out / "ckpt").glob("step_*.pt"))
    for p in cks[:-keep]:
        step = int(p.stem.split("_")[1])
        if milestone and step % milestone == 0:
            continue
        p.unlink()


# ---------------------------------------------------------------- evaluation


# Measures the loss on the held-out (never trained on) data, for each source, at 2k, 4k and 8k
# context. Lower is better.
@torch.no_grad()
def evaluate(model, dev: Device, root: Path, eval_tokens: int, micro_tokens: int, lens) -> dict:
    model.eval()
    out = {}
    for T in lens:
        rows = max(1, micro_tokens // T)
        held = LD.HeldoutLoader(root, seq_len=T, tokens_per_source=eval_tokens)
        tot_ce, tot_n = 0.0, 0
        for source in sorted(held.data):
            ce_sum, n = None, 0
            _, n_rows = held.data[source]
            full = n_rows // rows * rows  # fixed shapes: only full micro-batches
            for i, (x, y) in enumerate(held.batches(source, rows)):
                if i * rows >= full:
                    break
                xb = torch.from_numpy(x).to(dev.dev)
                yb = torch.from_numpy(y).to(dev.dev)
                with dev.autocast():
                    _, ce = model(xb, yb)
                ce_sum = ce if ce_sum is None else ce_sum + ce
                n += 1
                dev.mark_step()
            if n:
                v = float(ce_sum) / n
                out[f"heldout/{T}/{source}"] = round(v, 4)
                tot_ce += v * n * rows * T
                tot_n += n * rows * T
        if tot_n:
            out[f"heldout/{T}/all"] = round(tot_ce / tot_n, 4)
    model.train()
    return out


# Health numbers of the model for the log: size of the state after each layer, gate values,
# value mixes, PLE gains. Sudden growth warns of instability.
@torch.no_grad()
def model_stats(model, dev: Device, x: np.ndarray) -> dict:
    """Residual size per layer, gate values (plan's monitoring signals)."""
    model.eval()
    stats: list = []
    xb = torch.from_numpy(x[:1]).to(dev.dev)
    with dev.autocast():
        model.hidden(xb, stats)
    dev.mark_step()
    out = {"resid_rms": [round(float(s), 3) for s in stats]}
    blocks = model.blocks
    out["attn_gate_mean"] = [round(float(b.attn_gate.mean()), 3) for b in blocks]
    out["ffn_gate_mean"] = [round(float(b.ffn_gate.mean()), 3) for b in blocks]
    out["head_gate_bias_mean"] = [round(float(b.attn.gate.bias.mean()), 3) for b in blocks]
    out["value_mix"] = [round(float(b.attn.value_mix), 3) for b in blocks[1:]]
    out["ple_gamma_mean"] = [round(float(b.ple_norm.weight.mean()), 3) for b in blocks]
    model.train()
    return out


# ---------------------------------------------------------------- main


# Reads the command-line options (device, run folder, micro-batch size, how often to
# log/evaluate/save, and test-only options).
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("xla", "cuda", "cpu"), default="cpu")
    ap.add_argument("--out", required=True, help="run folder (checkpoints, log)")
    ap.add_argument("--data-root", default=C.DATA_ROOT)
    ap.add_argument("--micro-tokens", type=int, default=16_384,
                    help="tokens per micro-batch per device (must divide each stage's rows per device)")
    ap.add_argument("--checkpointing", type=int, default=1, help="activation checkpointing per layer")
    ap.add_argument("--compile", action="store_true", help="torch.compile (cuda only)")
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--keep-ckpts", type=int, default=3)
    ap.add_argument("--milestone-every", type=int, default=10_000, help="checkpoints never pruned")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-tokens", type=int, default=262_144, help="held-out tokens per source and length")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--stats-every", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this global step (smoke runs)")
    ap.add_argument("--seed", type=int, default=1234, help="data order and init")
    ap.add_argument("--allow-data-change", action="store_true")
    # smoke-test overrides (never for the real run)
    ap.add_argument("--tiny", action="store_true", help="tiny model (tests)")
    ap.add_argument("--stage-steps", help="e.g. s1=3,s2=2,s3=2 (tests)")
    ap.add_argument("--batch-tokens", type=int, default=C.BATCH_TOKENS)
    ap.add_argument("--warmup", type=int, default=C.WARMUP_STEPS)
    ap.add_argument("--decay-steps", type=int, default=None)
    ap.add_argument("--cpu-bf16", action="store_true")
    ap.add_argument("--fp32-muon", action="store_true", help="Newton-Schulz in fp32 (CPU tests)")
    return ap.parse_args(argv)


# Runs the training: sets up the device, model and optimizers, resumes from the newest
# checkpoint if there is one, then loops over steps (load batch, forward, backward, optimizer
# step), logging, evaluating and saving along the way. At the end it saves final_model.pt and
# final_ema.pt.
def main(argv=None) -> None:
    a = parse_args(argv)
    if C.CROSS_DOC_MASK:
        raise NotImplementedError("config.CROSS_DOC_MASK = True is not implemented")
    dev = Device(a.device, a.cpu_bf16)
    out = Path(a.out)
    root = Path(a.data_root)
    if dev.main:
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
    dev.barrier()

    stage_steps = {s: C.STAGES[s].shards * C.STEPS_PER_SHARD for s in C.STAGE_ORDER}
    if a.stage_steps:
        for kv in a.stage_steps.split(","):
            k, v = kv.split("=")
            stage_steps[k] = int(v)
    if a.batch_tokens != C.BATCH_TOKENS and not a.stage_steps:
        raise SystemExit("--batch-tokens changes the run; only allowed together with --stage-steps (tests)")
    plan = Plan(stage_steps, a.batch_tokens)
    sched = O.Schedule(plan.total, warmup=a.warmup,
                       decay_steps=a.decay_steps if a.decay_steps is not None else
                       (C.LR_DECAY_TOKENS // C.BATCH_TOKENS if not a.stage_steps else max(1, plan.total // 10)))
    for s in C.STAGE_ORDER:
        rows = a.batch_tokens // C.STAGES[s].seq_len
        micro_rows = max(1, a.micro_tokens // C.STAGES[s].seq_len)
        if rows % dev.world or (rows // dev.world) % micro_rows:
            raise SystemExit(f"{s}: {rows} rows per step do not split into {dev.world} devices x "
                             f"micro-batches of {micro_rows} rows; change --micro-tokens")

    # model and optimizers (same init on every device: same seed)
    torch.manual_seed(a.seed)
    cfg = ModelConfig.tiny() if a.tiny else ModelConfig.from_config()
    model = EdgeLLM(cfg)
    if not a.tiny and model.num_params() != C.MODEL_PARAMS:
        raise SystemExit(f"model has {model.num_params():,} parameters, config says {C.MODEL_PARAMS:,}")
    model.to(dev.dev)
    if a.checkpointing:
        if dev.kind == "xla":
            from torch_xla.utils.checkpoint import checkpoint as xla_ckpt

            model.checkpoint_fn = lambda f, *args: xla_ckpt(f, *args, use_reentrant=False)
        else:
            from torch.utils.checkpoint import checkpoint as ckpt

            model.checkpoint_fn = lambda f, *args: ckpt(f, *args, use_reentrant=False)
    fwd = torch.compile(model) if (a.compile and dev.kind == "cuda") else model
    muon, adamw, counts = O.build_optimizers(
        model, ns_dtype=torch.float32 if a.fp32_muon else torch.bfloat16)
    opts = (muon, adamw)
    params = [p for p in model.parameters()]
    ema = None

    # resume
    step = 0
    fingerprint = data_fingerprint(root)
    ck = latest_checkpoint(out)
    if ck is not None:
        state = torch.load(ck, map_location="cpu", weights_only=False)
        if state["model_cfg"] != dataclasses.asdict(cfg):
            raise SystemExit(f"{ck} was made with another model configuration")
        if state["data"] != fingerprint and not a.allow_data_change:
            raise SystemExit(f"{ck}: the data files changed since this run started "
                             "(sizes differ); pass --allow-data-change only if you know why")
        model.load_state_dict(state["model"])
        muon.load_state_dict(state["muon"])
        adamw.load_state_dict(state["adamw"])
        if state.get("ema") is not None:
            ema = O.EMA(model)
            ema.load_state_dict(state["ema"])
        step = state["step"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        if dev.main:
            print(f"resumed from {ck} at step {step:,}")
    elif dev.main:
        print(f"new run: {model.num_params():,} parameters, optimizer groups {counts}")

    log_f = open(out / "log.jsonl", "a", encoding="utf-8") if dev.main else None

    # Writes one record to log.jsonl and prints it (main process only).
    def log(rec: dict) -> None:
        if dev.main:
            rec = {"time": round(time.time(), 1), **rec}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(json.dumps(rec), flush=True)

    # Saves a checkpoint (model, optimizers, EMA, step, random state, data fingerprint), then
    # deletes old ones.
    def save(step_next: int) -> None:
        state = {
            "model": model.state_dict(), "muon": muon.state_dict(), "adamw": adamw.state_dict(),
            "ema": ema.state_dict() if ema is not None else None, "step": step_next,
            "model_cfg": dataclasses.asdict(cfg), "data": fingerprint, "args": vars(a),
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state()},
        }
        dev.save(state, out / "ckpt" / f"step_{step_next:07d}.pt")
        if dev.main:
            prune_checkpoints(out, a.keep_ckpts, a.milestone_every)
            log({"event": "checkpoint", "step": step_next})

    stop = {"flag": False}

    # Handles Ctrl+C or a stop signal: the first one asks for a clean stop (checkpoint at the
    # end of this step); a second Ctrl+C stops at once.
    def on_term(signum, frame):  # spot interruption / Ctrl+C: save at the end of this step
        if stop["flag"] and signum == signal.SIGINT:
            raise KeyboardInterrupt  # second Ctrl+C: stop now (resumes from the last checkpoint)
        stop["flag"] = True
        if dev.main:
            print("\nstopping: checkpoint at the end of this step (Ctrl+C again to stop at once)", flush=True)

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    end = plan.total if a.max_steps is None else min(plan.total, a.max_steps)
    pre = Prefetcher(root, plan, step, dev.rank, dev.world, a.seed)
    model.train()
    t_log, tok_log = time.time(), 0
    acc = {"loss": None, "ce": None, "gnorm": None, "clipped": None, "n": 0}
    while step < end:
        s_step, stage, x, y = pre.get()
        assert s_step == step
        T = C.STAGES[stage].seq_len
        micro_rows = max(1, a.micro_tokens // T)
        n_micro = x.shape[0] // micro_rows
        f = sched(step)
        O.set_lr(opts, f)
        if ema is None and sched.in_decay(step):
            ema = O.EMA(model)
        loss_sum = ce_sum = None
        for m in range(n_micro):
            xb = torch.from_numpy(x[m * micro_rows:(m + 1) * micro_rows]).to(dev.dev)
            yb = torch.from_numpy(y[m * micro_rows:(m + 1) * micro_rows]).to(dev.dev)
            with dev.autocast():
                loss, ce = fwd(xb, yb)
            (loss / n_micro).backward()
            loss_sum = loss.detach() if loss_sum is None else loss_sum + loss.detach()
            ce_sum = ce if ce_sum is None else ce_sum + ce
            dev.mark_step()
        dev.average_grads(params)
        gnorm = torch.nn.utils.clip_grad_norm_(params, C.GRAD_CLIP)
        muon.step()
        adamw.step()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model)
        dev.mark_step()
        clipped = (gnorm > C.GRAD_CLIP).float()
        for k, v in (("loss", loss_sum / n_micro), ("ce", ce_sum / n_micro), ("gnorm", gnorm),
                     ("clipped", clipped)):
            acc[k] = v.detach() if acc[k] is None else acc[k] + v.detach()
        acc["n"] += 1
        tok_log += a.batch_tokens
        step += 1

        if step % a.log_every == 0 or step == end:
            n = acc["n"]
            el = time.time() - t_log
            log({"step": step, "stage": stage, "lr": round(f * C.ADAMW_LR, 8),
                 "loss": round(float(acc["loss"]) / n, 4), "ce": round(float(acc["ce"]) / n, 4),
                 "grad_norm": round(float(acc["gnorm"]) / n, 4),
                 "clip_rate": round(float(acc["clipped"]) / n, 3),
                 "tokens_per_s": round(tok_log / max(el, 1e-9)), "ema": ema is not None})
            acc = {"loss": None, "ce": None, "gnorm": None, "clipped": None, "n": 0}
            t_log, tok_log = time.time(), 0
        if a.stats_every and step % a.stats_every == 0:
            log({"step": step, **model_stats(model, dev, x)})
        stage_end = step == plan.stage_start(stage) + plan.stage_steps[stage]
        if step % a.ckpt_every == 0 or stage_end or step == end or stop["flag"]:
            save(step)
        if (a.eval_every and step % a.eval_every == 0) or stage_end or step == end:
            log({"step": step, "event": "eval", **evaluate(model, dev, root, a.eval_tokens,
                                                           a.micro_tokens, EVAL_LENS)})
        if stop["flag"]:
            log({"event": "stopped", "step": step, "note": "resume with the same command"})
            break

    pre.close()
    if step == plan.total:  # every device runs this (saving and evaluation synchronize)
        dev.save(model.state_dict(), out / "final_model.pt")
        if ema is not None:
            raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            dev.save(model.state_dict(), out / "final_ema.pt")
            log({"event": "eval_ema", **evaluate(model, dev, root, a.eval_tokens, a.micro_tokens, EVAL_LENS)})
            model.load_state_dict(raw)
        log({"event": "done", "step": step})
    if log_f:
        log_f.close()


if __name__ == "__main__":
    main()
