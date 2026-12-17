# ----------------------------------------------------------------------------------------------
# File: src/edgellm_model/optim.py
# What it is for: how the model learns: the two optimizers (Muon for the big matrices, AdamW for
# everything else), the learning-rate schedule (warmup, constant, decay) and the EMA (a smoothed
# copy of the weights).
# Used by: tools/train.py.
# ----------------------------------------------------------------------------------------------
"""Optimizers, learning-rate schedule and EMA for EdgeLLM (values from config.py).

Muon (the 144 q/k/v/o/up/down matrices):
  momentum 0.95 (Nesterov), orthogonalized with 5 Newton-Schulz steps, update
  scaled by MUON_UPDATE_SCALE * sqrt(max(rows, cols)) so its size matches
  AdamW's and both can share one learning rate; decoupled weight decay.
AdamW (everything else), betas (0.9, 0.95), eps ADAMW_EPS, groups:
  matrices (tied embedding, context projection, PLE adapters, head gates): WEIGHT_DECAY
  PLE table: PLE_TABLE_LR_MULT x the learning rate, no weight decay
  vectors and scalars (norm gammas incl. PLE gamma, gates, biases, value mixes): no decay
Schedule (WSD): linear warmup over WARMUP_STEPS, constant, then linear decay over
the last LR_DECAY_TOKENS to LR_MIN_FRACTION of the peak.
EMA (EMA_DECAY) of the weights runs only during the decay.
"""
from __future__ import annotations

import math

import torch

from edgellm_data import config as C


# Makes a matrix approximately orthogonal with a few fast matrix multiplications. This is the
# core trick of the Muon optimizer.
def newton_schulz(G: torch.Tensor, steps: int = C.MUON_NS_STEPS, dtype=torch.bfloat16) -> torch.Tensor:
    """Approximately orthogonalize G (quintic Newton-Schulz, Keller Jordan's coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


# The Muon optimizer: momentum, then orthogonalize the update with newton_schulz(), scale it and
# apply it. Used only for the 144 attention and feed-forward matrices.
class Muon(torch.optim.Optimizer):
    # Stores the settings (learning rate, momentum, weight decay, ...).
    def __init__(self, params, lr: float, momentum: float = C.MUON_MOMENTUM, weight_decay: float = 0.0,
                 ns_steps: int = C.MUON_NS_STEPS, update_scale: float = C.MUON_UPDATE_SCALE,
                 ns_dtype=torch.bfloat16):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
                        update_scale=update_scale)
        super().__init__(params, defaults)
        self.ns_dtype = ns_dtype

    # Updates every matrix once, using its gradient and momentum.
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                g = g.add(buf, alpha=mom)  # Nesterov
                u = newton_schulz(g, group["ns_steps"], self.ns_dtype).to(p.dtype)
                u = u * (group["update_scale"] * math.sqrt(max(p.shape[0], p.shape[1])))
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


# Splits the model's parameters into groups and creates the two optimizers: Muon for the 144
# matrices; AdamW for the rest (with weight decay on matrices, none on norms/gates, and 2x
# learning rate for the PLE table). Returns (muon, adamw, parameter counts).
def build_optimizers(model, lr: float = None, ns_dtype=torch.bfloat16):
    """Returns (muon, adamw). Group lr values are the peak; the schedule multiplies them."""
    from .model import muon_param_names

    muon_names = set(muon_param_names(model))
    named = dict(model.named_parameters())
    missing = muon_names - set(named)
    if missing:
        raise ValueError(f"Muon parameters not found: {sorted(missing)[:3]} ...")
    muon_params = [named[n] for n in sorted(muon_names)]
    decay, no_decay, ple_table = [], [], []
    for n, p in named.items():
        if n in muon_names:
            continue
        if n == "ple_table.weight":
            ple_table.append(p)
        elif p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    muon_lr = C.MUON_LR if lr is None else lr
    adam_lr = C.ADAMW_LR if lr is None else lr
    muon = Muon(muon_params, lr=muon_lr, weight_decay=C.WEIGHT_DECAY, ns_dtype=ns_dtype)
    adamw = torch.optim.AdamW(
        [dict(params=decay, lr=adam_lr, weight_decay=C.WEIGHT_DECAY, name="decay"),
         dict(params=no_decay, lr=adam_lr, weight_decay=0.0, name="no_decay"),
         dict(params=ple_table, lr=adam_lr * C.PLE_TABLE_LR_MULT, weight_decay=0.0, name="ple_table")],
        betas=C.ADAMW_BETAS, eps=C.ADAMW_EPS)
    for opt in (muon, adamw):
        for g in opt.param_groups:
            g["peak_lr"] = g["lr"]
    counts = dict(muon=sum(p.numel() for p in muon_params), decay=sum(p.numel() for p in decay),
                  no_decay=sum(p.numel() for p in no_decay), ple_table=sum(p.numel() for p in ple_table))
    return muon, adamw, counts


# The learning-rate plan over the run (WSD): warm up, stay constant, then decay to 0 over the
# last 10B tokens.
class Schedule:
    """WSD learning-rate factor for a global step (0-based)."""

    # Works out where warmup ends and where the decay starts.
    def __init__(self, total_steps: int, warmup: int = C.WARMUP_STEPS,
                 decay_steps: int | None = None, min_frac: float = C.LR_MIN_FRACTION):
        self.total = total_steps
        self.warmup = warmup
        self.decay = decay_steps if decay_steps is not None else C.LR_DECAY_TOKENS // C.BATCH_TOKENS
        self.decay_start = total_steps - self.decay
        self.min_frac = min_frac

    # The learning-rate factor (0 to 1) for a given step; it is multiplied by the peak learning
    # rate.
    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return (step + 1) / self.warmup
        if step < self.decay_start:
            return 1.0
        t = (step - self.decay_start + 1) / self.decay
        return 1.0 - (1.0 - self.min_frac) * min(1.0, t)

    # True once the run has reached the final decay phase.
    def in_decay(self, step: int) -> bool:
        return step >= self.decay_start


# Sets the learning rate of every optimizer group to peak x factor.
def set_lr(optimizers, factor: float) -> None:
    for opt in optimizers:
        for g in opt.param_groups:
            g["lr"] = g["peak_lr"] * factor


# Keeps a slowly moving average of the model weights (in 32-bit floats). At the end it is
# usually a bit better than the raw weights. Only active during the decay.
class EMA:
    """Exponential moving average of the weights (kept in fp32, on the same device)."""

    # Starts the average as a copy of the current weights.
    def __init__(self, model, decay: float = C.EMA_DECAY):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters()}

    # Moves the average a little towards the current weights (decay 0.999).
    @torch.no_grad()
    def update(self, model) -> None:
        for n, p in model.named_parameters():
            self.shadow[n].mul_(self.decay).add_(p.detach().float(), alpha=1 - self.decay)

    # The average, ready to be saved in a checkpoint.
    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    # Restores the average from a checkpoint.
    def load_state_dict(self, d: dict) -> None:
        self.decay = d["decay"]
        for n, t in d["shadow"].items():
            self.shadow[n].copy_(t)

    # Copies the averaged weights into the model (used at the end to save final_ema.pt).
    @torch.no_grad()
    def copy_to(self, model) -> None:
        for n, p in model.named_parameters():
            p.copy_(self.shadow[n].to(p.dtype))
