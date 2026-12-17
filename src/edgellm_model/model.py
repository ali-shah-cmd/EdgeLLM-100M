# ----------------------------------------------------------------------------------------------
# File: src/edgellm_model/model.py
# What it is for: the EdgeLLM neural network itself (about 99.3M parameters): token embeddings,
# Per-Layer Embeddings (PLE), 24 layers of attention + feed-forward, and the loss. All sizes
# come from config.py.
# Used by: tools/train.py (training) and tools/test_model.py (tests).
# ----------------------------------------------------------------------------------------------
"""EdgeLLM: a ~99.3M-parameter decoder with Per-Layer Embeddings (PLE).

All sizes come from edgellm_data.config (ModelConfig.from_config()); tests use
ModelConfig.tiny(). The code keeps every tensor shape fixed for a given
sequence length, so it compiles to static graphs on Trainium/XLA.

One layer (24 of them):
  1. PLE: adapter(512 -> 16) of the normalized residual, GELU, times this layer's
     16-dim per-layer vector, projected back to 512, RMS-normalized (learnable
     gamma, starts at 0.1) and added to the residual.
  2. Attention sublayer: x + gate_a * post_norm(attn(pre_norm(x)))
  3. FFN sublayer:       x + gate_f * post_norm(ffn(pre_norm(x)))
  The residual stream stays in fp32; norms, softmax and RoPE run in fp32;
  matrix products run in the autocast dtype (bf16 on GPU/Trainium).

Attention: grouped-query (8 query heads, 2 key/value heads, 64 per head),
RMSNorm on each head's q and k, a per-head sigmoid output gate, and value
residuals (layers 2..24 mix their values with layer 1's). Layers in
GLOBAL_LAYERS are causal over the whole row with no position encoding; the
others are causal sliding-window layers (each token sees itself and the
LOCAL_WINDOW-1 tokens before it) with RoPE. Local attention is computed in
blocks of LOCAL_WINDOW queries against [previous block, own block] keys, so its
memory grows with seq_len * 2 * window, not seq_len^2.

Per-layer inputs (computed once per forward pass, Gemma-3n style):
  table  = PLE_table[token] * sqrt(16)                    (B, T, 24, 16)
  ctx    = rms(context_proj(embedding))                    (B, T, 24, 16)
  ple    = (table + ctx) / sqrt(2)
Embeddings: the input embedding is scaled by sqrt(512) (Gemma convention; no
parameters); the output projection reuses the same matrix (tied).

Choices not fixed by config.py (change here if you disagree): GELU(tanh) in
the PLE adapter; weightless RMSNorm on the adapter's input and on the context
projection; RoPE in the rotate-half convention; attention is not blocked at
document boundaries inside a row (config.CROSS_DOC_MASK = False).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from edgellm_data import config as C


# All the size settings of the model in one object (layers, width, heads, window, ...). By
# default the values come from config.py.
@dataclass
class ModelConfig:
    vocab: int = C.VOCAB_SIZE
    d_model: int = C.D_MODEL
    n_layers: int = C.N_LAYERS
    n_heads: int = C.N_HEADS
    n_kv_heads: int = C.N_KV_HEADS
    head_dim: int = C.HEAD_DIM
    ffn_hidden: int = C.FFN_HIDDEN
    ple_dim: int = C.PLE_DIM
    global_layers: tuple = C.GLOBAL_LAYERS  # 1-based layer numbers
    window: int = C.LOCAL_WINDOW
    rope_theta: float = C.ROPE_THETA
    norm_eps: float = C.NORM_EPS
    init_std: float = C.INIT_STD
    head_gate_bias: float = C.HEAD_GATE_BIAS_INIT
    residual_gate_init: float = C.RESIDUAL_GATE_INIT
    value_residual_init: float = C.VALUE_RESIDUAL_INIT
    ple_gamma_init: float = C.PLE_NORM_GAMMA_INIT
    z_loss: float = C.Z_LOSS
    max_seq_len: int = max(st.seq_len for st in C.STAGES.values())

    # The real model's settings (from config.py).
    @classmethod
    def from_config(cls) -> "ModelConfig":
        return cls()

    # A very small version of the same model, so tests can run in seconds on a CPU.
    @classmethod
    def tiny(cls, **kw) -> "ModelConfig":
        """A few-thousand-parameter version for CPU tests (same structure)."""
        base = dict(vocab=512, d_model=64, n_layers=4, n_heads=4, n_kv_heads=2, head_dim=16,
                    ffn_hidden=128, ple_dim=4, global_layers=(4,), window=16)
        base.update(kw)
        return cls(**base)


# ---------------------------------------------------------------- building blocks


# A normalization layer: rescales each vector to a standard size (RMS = 1), then multiplies by
# learnable weights. Keeps the numbers inside the network stable.
class RMSNorm(nn.Module):
    # Creates the layer; `weight=False` makes a version without learnable weights.
    def __init__(self, dim: int, eps: float, weight: bool = True, init: float = 1.0):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((dim,), float(init))) if weight else None

    # Applies the normalization (computed in 32-bit floats for accuracy).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


# Same normalization as RMSNorm but without learnable weights; returns 32-bit floats.
def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless RMSNorm in fp32 (returns fp32)."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


# Pre-computes the cosine/sine tables for RoPE (rotary position encoding), which tells the local
# attention layers where each token sits.
def rope_tables(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(half, dtype=torch.float64) / half))
    ang = torch.arange(max_len, dtype=torch.float64)[:, None] * inv[None, :]
    return ang.cos().float(), ang.sin().float()  # (max_len, half), fp32


# Rotates the query/key vectors by their position (RoPE), so attention knows token order.
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, H, T, D); cos/sin (T, D/2). Rotate-half convention, computed in fp32."""
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


# Builds the yes/no table of which tokens may look at which, for local attention: each token
# sees itself and the 511 tokens before it.
def local_window_mask(n_blocks: int, window: int, device) -> torch.Tensor:
    """Boolean mask (n_blocks, window, 2*window): True = may attend.
    Query i of block b sits at position b*w + i; key j of [previous block, own
    block] sits at b*w - w + j. Allowed: 0 <= query - key <= w - 1."""
    i = torch.arange(window, device=device)[:, None]
    j = torch.arange(2 * window, device=device)[None, :]
    diff = i + window - j
    base = (diff >= 0) & (diff < window)
    first = base & (j >= window)  # block 0 has no previous block
    return torch.cat([first[None], base[None].expand(n_blocks - 1, -1, -1)], dim=0)


# Attention where each token only looks at the last 512 tokens. Done in blocks of 512, so memory
# grows slowly with longer rows.
def local_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    """Causal sliding-window attention. q, k, v: (B, H, T, D) with T % window == 0."""
    B, H, T, D = q.shape
    n = T // window
    # 4-D layout (B*H, blocks, window, D): the blocks take the place of "heads",
    # so the (blocks, window, 2*window) mask broadcasts over B*H.
    qb = q.reshape(B * H, n, window, D)
    kb = k.reshape(B * H, n, window, D)
    vb = v.reshape(B * H, n, window, D)
    kk = torch.cat([torch.cat([torch.zeros_like(kb[:, :1]), kb[:, :-1]], dim=1), kb], dim=2)
    vv = torch.cat([torch.cat([torch.zeros_like(vb[:, :1]), vb[:, :-1]], dim=1), vb], dim=2)
    mask = local_window_mask(n, window, q.device)
    out = Fn.scaled_dot_product_attention(qb, kk, vv, attn_mask=mask)
    return out.reshape(B, H, T, D)


# Normal causal attention: each token looks at every earlier token in the row.
def global_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return Fn.scaled_dot_product_attention(q, k, v, is_causal=True)


# ---------------------------------------------------------------- layer


# The attention part of one layer: queries/keys/values (8 query heads sharing 2 key/value
# heads), QK-norm, RoPE (local layers only), a gate per head, and mixing of values with layer
# 1's values.
class Attention(nn.Module):
    # Creates the weight matrices, norms, head gate and value-mix number of one attention block.
    # Decides if this layer is global or local.
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.cfg = cfg
        self.is_global = (layer + 1) in cfg.global_layers
        H, KV, D, d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_model
        self.q = nn.Linear(d, H * D, bias=False)
        self.k = nn.Linear(d, KV * D, bias=False)
        self.v = nn.Linear(d, KV * D, bias=False)
        self.o = nn.Linear(H * D, d, bias=False)
        self.q_norm = RMSNorm(D, cfg.norm_eps)
        self.k_norm = RMSNorm(D, cfg.norm_eps)
        self.gate = nn.Linear(d, H, bias=True)  # per-head output gate
        # value residual mix a: v = (1 - a) * v + a * v_layer1 (unused in layer 1)
        self.value_mix = nn.Parameter(torch.tensor(float(cfg.value_residual_init)))

    # Runs attention for a batch. Returns the output and this layer's values (layer 1's values
    # are passed to later layers).
    def forward(self, x, v1, cos, sin):
        cfg = self.cfg
        B, T, _ = x.shape
        H, KV, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q = self.q(x).view(B, T, H, D).transpose(1, 2)
        k = self.k(x).view(B, T, KV, D).transpose(1, 2)
        v = self.v(x).view(B, T, KV, D).transpose(1, 2)
        if v1 is not None:
            a = self.value_mix.to(v.dtype)
            v = v + a * (v1.to(v.dtype) - v)
        v_out = v
        q = self.q_norm(q)
        k = self.k_norm(k)
        if not self.is_global:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        rep = H // KV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = global_attention(q, k, v) if self.is_global else local_attention(q, k, v, cfg.window)
        g = torch.sigmoid(self.gate(x).float()).to(y.dtype)  # (B, T, H)
        y = y * g.transpose(1, 2).unsqueeze(-1)
        y = y.transpose(1, 2).reshape(B, T, H * D)
        return self.o(y), v_out


# The feed-forward part of one layer: widen 512 -> 2,176, apply relu(x) squared, narrow back to
# 512.
class FFN(nn.Module):
    # Creates the two weight matrices (up and down).
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    # Runs the feed-forward network on a batch.
    def forward(self, x):
        return self.down(Fn.relu(self.up(x)).square())


# One full layer of the model: PLE adapter, then attention, then feed-forward, each with norms
# before and after and a learnable gate on what it adds.
class Block(nn.Module):
    # Creates all parts of one layer.
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        d, eps = cfg.d_model, cfg.norm_eps
        self.layer = layer
        self.eps = eps
        self.ple_in = nn.Linear(d, cfg.ple_dim, bias=False)
        self.ple_out = nn.Linear(cfg.ple_dim, d, bias=False)
        self.ple_norm = RMSNorm(d, eps, init=cfg.ple_gamma_init)
        self.attn_pre = RMSNorm(d, eps)
        self.attn = Attention(cfg, layer)
        self.attn_post = RMSNorm(d, eps)
        self.attn_gate = nn.Parameter(torch.full((d,), float(cfg.residual_gate_init)))
        self.ffn_pre = RMSNorm(d, eps)
        self.ffn = FFN(cfg)
        self.ffn_post = RMSNorm(d, eps)
        self.ffn_gate = nn.Parameter(torch.full((d,), float(cfg.residual_gate_init)))

    # Runs one layer: adds the PLE signal, then the attention result, then the feed-forward
    # result to the running state x.
    def forward(self, x, ple, v1, cos, sin):
        """x: (B, T, d) fp32 residual; ple: (B, T, ple_dim) this layer's per-layer input."""
        h = Fn.gelu(self.ple_in(rms(x, self.eps).to(x.dtype)), approximate="tanh")
        x = x + self.ple_norm(self.ple_out(h * ple.to(h.dtype))).float()
        a, v = self.attn(self.attn_pre(x), v1, cos, sin)
        x = x + self.attn_gate * self.attn_post(a).float()
        f = self.ffn(self.ffn_pre(x))
        x = x + self.ffn_gate * self.ffn_post(f).float()
        return x, v


# ---------------------------------------------------------------- model


# The whole model: embeddings, 24 layers, final norm and the output layer (which reuses the
# embedding matrix).
class EdgeLLM(nn.Module):
    # Builds every part of the model and the RoPE tables, then sets the starting weights.
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig.from_config()
        self.cfg = cfg
        L, P, d = cfg.n_layers, cfg.ple_dim, cfg.d_model
        self.embed = nn.Embedding(cfg.vocab, d)
        self.ple_table = nn.Embedding(cfg.vocab, L * P)
        self.ple_ctx = nn.Linear(d, L * P, bias=False)  # the "context projection"
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(L))
        self.final_norm = RMSNorm(d, cfg.norm_eps)
        cos, sin = rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.checkpoint_fn = None  # set by the trainer: activation checkpointing per block
        self.reset_parameters()

    # -- init
    # Sets the starting weights: random normal (std 0.02) for all matrices, head-gate bias 2.0
    # so the gates start mostly open.
    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        for name, p in self.named_parameters():
            if p.dim() == 2:  # every matrix and embedding
                nn.init.normal_(p, 0.0, std)
        for b in self.blocks:
            nn.init.constant_(b.attn.gate.bias, self.cfg.head_gate_bias)

    # Counts the model's parameters (should be 99,344,088 for the real model).
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- forward
    # Makes the Per-Layer Embedding inputs: for every token and every layer a small 16-number
    # vector, from a lookup table plus a projection of the normal embedding.
    def per_layer_inputs(self, ids: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T = ids.shape
        L, P = cfg.n_layers, cfg.ple_dim
        table = self.ple_table(ids).view(B, T, L, P).float() * math.sqrt(P)
        ctx = rms(self.ple_ctx(emb).view(B, T, L, P), cfg.norm_eps)
        return (table + ctx) * (2 ** -0.5)  # fp32 (B, T, L, P)

    # Runs the model from token ids to the final hidden state (before the output layer). Can
    # also record the size of the state after each layer (`stats`), for monitoring.
    def hidden(self, ids: torch.Tensor, stats: list | None = None) -> torch.Tensor:
        cfg = self.cfg
        T = ids.shape[1]
        emb = self.embed(ids)
        x = emb.float() * math.sqrt(cfg.d_model)
        ple = self.per_layer_inputs(ids, emb)
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        v1 = None
        for i, blk in enumerate(self.blocks):
            if self.checkpoint_fn is not None and self.training:
                x, v = self.checkpoint_fn(blk, x, ple[:, :, i], v1, cos, sin)
            else:
                x, v = blk(x, ple[:, :, i], v1, cos, sin)
            if i == 0:
                v1 = v
            if stats is not None:
                stats.append(x.detach().float().pow(2).mean().sqrt())
        return self.final_norm(x)

    # Turns hidden states into a score for every word in the vocabulary.
    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return Fn.linear(h, self.embed.weight)  # tied output projection

    # Full model run. Without targets it returns the scores (logits). With targets it returns
    # (loss, cross-entropy): the loss used for training includes the small z-loss term.
    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None, stats: list | None = None):
        """ids, targets: (B, T) int64. With targets returns (loss, ce): loss includes
        the z-loss, ce is the plain cross-entropy (both means over all tokens)."""
        logits = self.logits(self.hidden(ids, stats))
        if targets is None:
            return logits
        lf = logits.float()
        lse = torch.logsumexp(lf, dim=-1)
        tgt = lf.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ce = (lse - tgt).mean()
        loss = ce + self.cfg.z_loss * lse.pow(2).mean()
        return loss, ce.detach()


# Names of the 144 big matrices (q, k, v, o, up, down of each of 24 layers) that are trained
# with the Muon optimizer.
def muon_param_names(model: EdgeLLM) -> list[str]:
    """The 144 matrices trained with Muon: q, k, v, o, up, down of every layer."""
    out = []
    for i in range(model.cfg.n_layers):
        for m in ("attn.q", "attn.k", "attn.v", "attn.o", "ffn.up", "ffn.down"):
            out.append(f"blocks.{i}.{m}.weight")
    return out
