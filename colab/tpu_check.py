# ----------------------------------------------------------------------------------------------
# File: colab/tpu_check.py
# What it is for: quick check (~1 min) that PyTorch/XLA can see the TPU, plus a matrix
# multiplication speed test (600+ TFLOPS means the chip is fine) and the TPU memory.
# Used by: notebook cell 1d. No functions: the script runs from top to bottom.
# ----------------------------------------------------------------------------------------------
"""Quick check that PyTorch/XLA sees the TPU, plus a bf16 matmul speed test (~1 min).

    PJRT_DEVICE=TPU python colab/tpu_check.py
"""
import os
import time

os.environ.setdefault("PJRT_DEVICE", "TPU")

import torch  # noqa: E402
import torch_xla  # noqa: E402
import torch_xla.core.xla_model as xm  # noqa: E402

print(f"torch {torch.__version__}, torch_xla {torch_xla.__version__}")
dev = xm.xla_device()
print("device:", dev, "| all devices:", xm.get_xla_supported_devices())
try:
    print("device kind:", xm.xla_device_hw(dev))
except Exception:
    pass

n, reps = 8192, 20
a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
c = a @ b
xm.mark_step()
c.cpu()  # compile + run once
t0 = time.time()
for _ in range(reps):
    c = (c @ b) * 1e-3
xm.mark_step()
float(c[0, 0].cpu())
el = time.time() - t0
print(f"bf16 matmul {n}x{n}: {2 * n ** 3 * reps / el / 1e12:.0f} TFLOPS "
      f"(v6e peak 918; 600+ means the chip is fine)")
try:
    info = xm.get_memory_info(dev)
    print("HBM:", {k: (f"{v / 2**30:.1f} GB" if isinstance(v, int) and v > 2**20 else v) for k, v in info.items()})
except Exception as e:
    print("memory info not available:", e)
print("TPU OK")
