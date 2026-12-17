# ----------------------------------------------------------------------------------------------
# File: tools/test_model.py
# Test of the model and optimizers: the full model has exactly 99,344,088 parameters, shapes and
# loss are right, local attention matches a simple reference, the optimizer groups and schedule
# are right, and a tiny model can learn.
# How to run: python tools\test_model.py  (needs torch; prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for the EdgeLLM model and optimizers. Run from the repo root (CPU is enough):

    pip install torch            (any recent version; CPU build is fine)
    python tools\\test_model.py

Prints OK when every check passes. Builds the full 99.3M model once (~0.5 GB RAM).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

from edgellm_data import config as C  # noqa: E402
from edgellm_model import optim as O  # noqa: E402
from edgellm_model.model import EdgeLLM, ModelConfig, local_attention, muon_param_names  # noqa: E402


# Test helper: prints "ok <name>" if the condition holds, otherwise stops the test with FAIL and
# the details.
def check(name, ok, detail=""):
    if not ok:
        raise SystemExit(f"FAIL {name} {detail}")
    print(f"ok   {name}")


torch.manual_seed(0)

# ---- the full model has exactly the configured size and the planned layout
full = EdgeLLM()
n = full.num_params()
check(f"full model parameters = {n:,}", n == C.MODEL_PARAMS == C.model_param_count(),
      f"config says {C.MODEL_PARAMS:,}, formula {C.model_param_count():,}")
glob = [i + 1 for i, b in enumerate(full.blocks) if b.attn.is_global]
check("global layers 4, 8, 12, 16, 20, 24", tuple(glob) == C.GLOBAL_LAYERS)
muon, adamw, counts = O.build_optimizers(full)
check("144 Muon matrices", len(muon.param_groups[0]["params"]) == 144)
check("optimizer groups cover every parameter once", sum(counts.values()) == n, str(counts))
check("PLE table at 2x learning rate, no decay",
      [g for g in adamw.param_groups if g["name"] == "ple_table"][0]["lr"] == C.ADAMW_LR * C.PLE_TABLE_LR_MULT)
check("head gate bias starts at 2", float(full.blocks[0].attn.gate.bias.detach().mean()) == C.HEAD_GATE_BIAS_INIT)
check("PLE gamma starts at 0.1", abs(float(full.blocks[0].ple_norm.weight.detach().mean()) - C.PLE_NORM_GAMMA_INIT) < 1e-7)
del full, muon, adamw

# ---- blocked local attention equals plain masked attention
B, H, T, D, W = 2, 3, 96, 8, 16
q, k, v = (torch.randn(B, H, T, D) for _ in range(3))
i = torch.arange(T)[:, None]
j = torch.arange(T)[None, :]
mask = (i - j >= 0) & (i - j < W)
ref = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask)
got = local_attention(q, k, v, W)
check("local attention = sliding-window masked attention", torch.allclose(ref, got, atol=1e-5),
      f"max diff {(ref - got).abs().max():.2e}")

# ---- causality: changing token t never changes outputs before t
cfg = ModelConfig.tiny()
m = EdgeLLM(cfg).eval()
ids = torch.randint(4, cfg.vocab, (2, 64))
with torch.no_grad():
    a = m(ids)
    ids2 = ids.clone()
    ids2[:, 40] = (ids2[:, 40] + 7) % cfg.vocab
    b = m(ids2)
check("causal: positions before the change are identical", torch.allclose(a[:, :40], b[:, :40], atol=1e-5))
check("the changed position and later ones do change", not torch.allclose(a[:, 40:], b[:, 40:]))

# ---- a model of only local layers sees at most `window` tokens back per layer
loc = EdgeLLM(ModelConfig.tiny(n_layers=1, global_layers=())).eval()
with torch.no_grad():
    a = loc(ids)
    ids3 = ids.clone()
    ids3[:, 0] = (ids3[:, 0] + 7) % cfg.vocab
    b = loc(ids3)
W = loc.cfg.window
check("local layer: tokens 0..window-1 see token 0", not torch.allclose(a[:, W - 1], b[:, W - 1]))
check("local layer: token `window` and later do not", torch.allclose(a[:, W:], b[:, W:], atol=1e-6))

# ---- gradients reach every parameter (except layer 1's unused value mix)
m.train()
loss, ce = m(ids, torch.roll(ids, -1, 1))
loss.backward()
no_grad = [n for n, p in m.named_parameters() if p.grad is None]
check("gradients everywhere", no_grad == ["blocks.0.attn.value_mix"], str(no_grad))
check("gradients finite", all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
check("z-loss included", float(loss) > float(ce))

# ---- activation checkpointing gives the same loss and gradients
from torch.utils.checkpoint import checkpoint  # noqa: E402

g1 = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
m.zero_grad(set_to_none=True)
m.checkpoint_fn = lambda f, *args: checkpoint(f, *args, use_reentrant=False)
loss2, _ = m(ids, torch.roll(ids, -1, 1))
loss2.backward()
same = all(torch.allclose(g1[n], p.grad, atol=1e-6) for n, p in m.named_parameters() if p.grad is not None)
check("activation checkpointing: same loss and gradients", torch.allclose(loss, loss2) and same)
m.checkpoint_fn = None
m.zero_grad(set_to_none=True)

# ---- Muon orthogonalization
G = torch.randn(64, 128)
X = O.newton_schulz(G, dtype=torch.float32)
s = torch.linalg.svdvals(X)
check("Newton-Schulz output is near-orthogonal", 0.5 < float(s.min()) and float(s.max()) < 1.5,
      f"singular values {float(s.min()):.2f}..{float(s.max()):.2f}")

# ---- schedule
sch = O.Schedule(total_steps=1000, warmup=100, decay_steps=200, min_frac=0.0)
check("warmup", abs(sch(0) - 0.01) < 1e-9 and sch(99) == 1.0)
check("stable", sch(500) == 1.0 and not sch.in_decay(799))
check("decay to the minimum", sch.in_decay(800) and abs(sch(999)) < 1e-9 and 0 < sch(900) < 1)

# ---- the tiny model learns (loss falls on a fixed batch)
torch.manual_seed(0)
m = EdgeLLM(ModelConfig.tiny())
mu, ad, _ = O.build_optimizers(m, lr=3e-3, ns_dtype=torch.float32)
x = torch.randint(4, 512, (4, 64))
y = torch.roll(x, -1, 1)
first = None
for it in range(150):
    loss, ce = m(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), C.GRAD_CLIP)
    mu.step()
    ad.step()
    mu.zero_grad(set_to_none=True)
    ad.zero_grad(set_to_none=True)
    first = float(ce) if first is None else first
check(f"training reduces the loss ({first:.2f} -> {float(ce):.2f})", float(ce) < 0.6 * first)

# ---- EMA
ema = O.EMA(m, decay=0.5)
w0 = {k: v.clone() for k, v in ema.shadow.items()}
with torch.no_grad():
    for p in m.parameters():
        p.add_(1.0)
ema.update(m)
check("EMA moves half way", all(torch.allclose(ema.shadow[k], w0[k] + 0.5) for k in w0))
print("OK")
