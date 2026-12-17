# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/loader.py
# What it is for: reads the built token files and serves training batches and held-out
# (validation) batches. Batch N of a stage is always the same batch, so training can stop and
# resume exactly.
# Used by: tools/train.py, tools/check_build.py, colab/colab_train.py.
# ----------------------------------------------------------------------------------------------
"""Training data loader: reads the token files written by tools/build_data.py.

    <root>/build/train/<stage>/<source>.bin   uint16 tokens, documents end with 0
    <root>/build/heldout/<source>.bin

How a stage is served
  * A stage has stage.tokens // seq_len rows (65,536 rows per shard at 8k, 262,144 at 2k).
  * Each row comes from ONE source. Row counts per source follow config shares
    exactly (largest-remainder rounding), and the order of sources over the
    stage is a fixed random permutation (seed), so every batch has the mixture
    on average and the whole run is reproducible.
  * Inside a source, the file is cut into consecutive windows of seq_len + 1
    tokens (input = first seq_len, target = shifted by one), and the windows are
    visited in a fixed random order. No window is used twice in a stage.
  * Batch i of a stage = rows [i*B, (i+1)*B) of that schedule, so resuming at
    any step is exact: StageLoader(...).batch(step) needs no state.
  * Rows usually start mid-document (normal for pretraining). doc_positions()
    gives position ids that restart after every <|endoftext|>, for models that
    mask attention across documents.

Global step -> stage: config stages run in order s1, s2, s3; each has
stage.shards * STEPS_PER_SHARD steps (BATCH_TOKENS tokens per step).

Validation: HeldoutLoader serves the first N tokens of each held-out file in
fixed rows, per source, so the validation loss of each source is comparable
across the whole run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config as C

EOT = 0


# Paths of the training files of one stage, one per source:
# <root>/build/train/<stage>/<source>.bin.
def stage_files(root: str | Path, stage: str) -> dict[str, Path]:
    d = Path(root) / "build" / "train" / stage
    return {s.name: d / f"{s.name}.bin" for s in C.SOURCES if s.share[C.stage_index(stage)] > 0}


# How many training rows of a stage come from each source, following the shares exactly (the
# counts add up to the stage's total).
def rows_per_source(stage: str, total: int | None = None) -> dict[str, int]:
    """Rows of the stage per source, summing exactly to the stage's rows (or to `total`)."""
    st = C.STAGES[stage]
    total = st.tokens // st.seq_len if total is None else total
    i = C.stage_index(stage)
    exact = {s.name: total * s.share[i] / 100.0 for s in C.SOURCES if s.share[i] > 0}
    rows = {k: int(v) for k, v in exact.items()}
    left = total - sum(rows.values())
    for k in sorted(exact, key=lambda k: exact[k] - rows[k], reverse=True)[:left]:
        rows[k] += 1
    return rows


# Turns a global training step into (stage, step inside that stage), using the full planned
# stage lengths.
def stage_of_step(step: int) -> tuple[str, int]:
    """Global optimizer step -> (stage name, step inside that stage)."""
    for name in C.STAGE_ORDER:
        n = C.STAGES[name].shards * C.STEPS_PER_SHARD
        if step < n:
            return name, step
        step -= n
    raise IndexError("step is past the end of the run")


# Position numbers that restart at 0 after every end-of-document token. Only needed if attention
# were blocked between documents (it is not, now).
def doc_positions(x: np.ndarray) -> np.ndarray:
    """Position ids that restart at 0 after every <|endoftext|> (per row)."""
    x = np.atleast_2d(x)
    pos = np.empty_like(x, dtype=np.int64)
    for r in range(x.shape[0]):
        start = np.zeros(x.shape[1], dtype=np.int64)
        eot = np.flatnonzero(x[r] == EOT)
        idx = np.arange(x.shape[1])
        start[eot[eot + 1 < x.shape[1]] + 1] = eot[eot + 1 < x.shape[1]] + 1
        np.maximum.accumulate(start, out=start)
        pos[r] = idx - start
    return pos


# Serves the batches of one training stage. It decides once, from a fixed seed, which source
# each row comes from and which part of the file it reads.
class StageLoader:
    # Opens the stage's files, checks they hold enough tokens, and builds the fixed row plan
    # (source order and window order) for the whole stage.
    def __init__(self, root: str | Path, stage: str, seed: int = 1234, check: bool = True,
                 steps: int | None = None, batch_tokens: int | None = None):
        """steps: serve only the first `steps` steps' worth of rows (tests, smoke runs).
        batch_tokens: tokens per step (default config.BATCH_TOKENS; smaller for smoke runs)."""
        self.stage = stage
        st = C.STAGES[stage]
        self.seq_len = st.seq_len
        self.batch_rows = (batch_tokens or C.BATCH_TOKENS) // st.seq_len
        self.steps = st.shards * C.STEPS_PER_SHARD if steps is None else steps
        self.rows = rows_per_source(stage, self.steps * self.batch_rows)
        self.names = sorted(self.rows)
        self.files = stage_files(root, stage)
        self.data: dict[str, np.memmap] = {}
        problems = []
        for name in self.names:
            p = self.files[name]
            if not p.exists():
                problems.append(f"{p} missing")
                continue
            self.data[name] = np.memmap(p, dtype=np.uint16, mode="r")
            need = self.rows[name] * (self.seq_len + 1)
            have = len(self.data[name]) // (self.seq_len + 1) * (self.seq_len + 1)
            if have < need:
                problems.append(f"{stage}/{name}: {len(self.data[name]):,} tokens, needs {need:,} "
                                f"({self.rows[name]:,} rows of {self.seq_len + 1})")
        if problems and check:
            raise ValueError("stage not ready:\n  " + "\n  ".join(problems))
        self.problems = problems
        rng = np.random.default_rng([seed, C.stage_index(stage)])
        labels = np.repeat(np.arange(len(self.names), dtype=np.uint8),
                           [self.rows[n] for n in self.names])
        rng.shuffle(labels)
        self.labels = labels  # source of each row of the stage
        # how many rows of each source come before each batch (so a row's
        # occurrence index inside its source is base + count within the batch)
        per_batch = labels.reshape(self.steps, self.batch_rows)
        counts = np.stack([(per_batch == k).sum(1) for k in range(len(self.names))], axis=1)
        self.base = np.zeros((self.steps + 1, len(self.names)), dtype=np.int64)
        np.cumsum(counts, axis=0, out=self.base[1:])
        # random visiting order of the windows of each source
        self.window_order = {}
        for k, name in enumerate(self.names):
            n_win = len(self.data[name]) // (self.seq_len + 1) if name in self.data else self.rows[name]
            self.window_order[name] = rng.permutation(n_win)[: self.rows[name]].astype(np.int32)

    # Number of steps in this stage.
    def __len__(self) -> int:
        return self.steps

    # Returns the inputs and targets of one step (targets are the inputs shifted by one token).
    # With several devices, each gets its own share of the rows.
    def batch(self, step: int, rank: int = 0, world: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(x, y), each [batch_rows / world, seq_len] int64, for step 0 .. steps-1 of this
        stage. With several devices, device `rank` of `world` gets rows rank, rank+world, ...
        of the global batch (the devices together see exactly the global batch)."""
        if not 0 <= step < self.steps:
            raise IndexError(f"{self.stage} has {self.steps} steps, got {step}")
        if self.batch_rows % world:
            raise ValueError(f"{self.batch_rows} rows per step do not split over {world} devices")
        L = self.seq_len + 1
        seen = self.base[step].copy()
        out = np.empty((self.batch_rows // world, L), dtype=np.int64)
        for j, k in enumerate(self.labels[step * self.batch_rows:(step + 1) * self.batch_rows]):
            name = self.names[k]
            w = int(self.window_order[name][seen[k]])
            seen[k] += 1
            if j % world == rank:
                out[j // world] = self.data[name][w * L:(w + 1) * L]
        return out[:, :-1], out[:, 1:]

    # Which source each row of a step comes from (for checks and reports).
    def sources_of_batch(self, step: int) -> list[str]:
        return [self.names[i] for i in self.labels[step * self.batch_rows:(step + 1) * self.batch_rows]]


# Serves the held-out (validation) data: the same fixed rows of every source each time, so
# validation losses are comparable over the whole run.
class HeldoutLoader:
    """Fixed validation rows per source from <root>/build/heldout/<source>.bin."""

    # Opens each source's held-out file and works out how many full rows to use.
    def __init__(self, root: str | Path, seq_len: int, tokens_per_source: int = 2_000_000):
        self.seq_len = seq_len
        self.data = {}
        d = Path(root) / "build" / "heldout"
        L = seq_len + 1
        for s in C.SOURCES:
            p = d / f"{s.name}.bin"
            if p.exists():
                m = np.memmap(p, dtype=np.uint16, mode="r")
                n_rows = min(len(m) // L, max(1, tokens_per_source // seq_len))
                if n_rows:
                    self.data[s.name] = (m, n_rows)

    # Yields the held-out rows of one source in batches of (inputs, targets).
    def batches(self, source: str, batch_rows: int):
        m, n_rows = self.data[source]
        L = self.seq_len + 1
        for i in range(0, n_rows, batch_rows):
            b = np.asarray(m[i * L:min(n_rows, i + batch_rows) * L], dtype=np.int64).reshape(-1, L)
            yield b[:, :-1], b[:, 1:]
