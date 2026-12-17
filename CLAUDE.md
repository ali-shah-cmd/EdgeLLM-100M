# CLAUDE.md

Instructions for an AI coding assistant working in this repository. Read this first, then `README.md`, and `DOCUMENTATION.md` for the details.

## What this repo is
EdgeLLM-100M is a 99,344,088-parameter decoder-only language model for on-device use, trained from scratch.
The repo contains a data pipeline (11 Hugging Face datasets → cleaned, deduplicated, decontaminated uint16 token files), the model, the training loop, and a Colab TPU v6e-1 setup.
The data (185 GB) is **not** in the repo; it lives on an external SSD (`F:\edgellm`) and, for training, on Google Drive.

## Current state (December 2026)
- **Done:** data built and checked; manifest made.
- **Next:** upload to Google Drive → ~30-min smoke test on the TPU → full run (3–5 Colab sessions).
- **Not yet run on a real TPU.**
- **Actual run plan:** stage 1 = **126,910 steps** (DCLM was stopped early), stages 2 and 3 = 28,672 steps each. That's **184,254 steps ≈ 96.6B tokens**, with LR decay over the last 19,073 steps.
- The Colab wrapper computes this with `--s1-steps max` and locks it in `runs/<run>/plan.json`.
- **Review (17 Dec 2026):** config CHECK OK, non-torch tests OK, zip matches the source. Known gotchas, in `DOCUMENTATION.md` §13:
  - `upload_to_drive.ps1 zip` searches only drive roots: pass `-Zip .\edgellm_code.zip`,
  - the smoke test does not cover the ~141 GB s1 copy per session,
  - the main memory risks are fp32 logits + z-loss and 8k global attention in s3.
- Documentation PDF: `EdgeLLM_Documentation.pdf` (summary of all docs), made by `docs/make_documentation_pdf.py` (reportlab, DejaVu fonts). Its text is written in that script: update and regenerate it when the plan or status changes.

## Rules
1. **`src/edgellm_data/config.py` is the single source of truth.** Every number about stages, shares, lengths, model size and optimizer lives there. After changing it, run `python src\edgellm_data\config.py`; it must print `CHECK: OK`. Never copy these numbers into code; import them.
2. **Don't change existing pipeline or training code without asking first:** `src/`, `tools/train.py`, `tools/build_data.py`. They are tested, and the data was built with them. Prefer adding new files, the way `colab/` wraps `tools/train.py` without modifying it.
3. **Never change the data or the plan of a run that has started.**
   - `train.py` stores a fingerprint of all data-file sizes in each checkpoint and refuses to resume if they change.
   - The Colab wrapper refuses a different plan.
   - `--allow-data-change` exists, but only use it when you know why.
4. **Any change that affects what the build keeps** (filters, cleaners, normalize) needs `FILTER_VERSION` bumped in `config.py`, and the tests run again.
5. **Run the tests after code changes** (CPU only, no data or network; each prints `OK`):
   ```
   python tools\test_normalize.py ; python tools\test_filters.py ; python tools\test_supply.py
   python tools\test_build.py ; python tools\test_build_pool.py ; python tools\test_download.py
   python tools\test_loader.py ; python tools\test_model.py ; python tools\test_train.py
   python colab\test_colab_train.py          # add --real to also run the real train.py (needs torch)
   ```
6. **After changing anything in `src/`, `tools/` or `colab/`, rebuild `edgellm_code.zip`.** At the top level it must contain `START_HERE.md` (copied from `colab/`), plus `src/`, `tools/` and `colab/`, without `__pycache__` or `old_scripts`. Colab unzips this file from Drive.
7. **Comments:** every file starts with a plain-language header (what it is for, how it is used), and every function and class has a short `#` comment above it saying what it does. Keep them in plain English and update them when you change the code.
8. **Never commit:**
   - secrets: `HF_TOKEN`, rclone tokens, `.env`,
   - data (`*.bin`, `build/`) or checkpoints (`*.pt`),
   - `.venv/`,
   - `model/` (the fastText model is 126 MB; GitHub's limit is 100 MB).

   `.gitignore` already covers all of these.
9. **The data SSD is fragile.** It disconnects under long heavy load. Prefer read-only work on it. After a disconnect:
   1. reconnect it as F:,
   2. run `python tools\scan_zeros.py --tail-gb 2 --unfinished`,
   3. then re-run the same command; everything resumes.

## How to talk to the user
- Keep step-by-step instructions **short and simple**: numbered steps, one command per step, with approximate time.
- Don't make the user repeat things already stated in this file or in `DOCUMENTATION.md`; check there first.
- The user works on **Windows / PowerShell**: use `\` paths, `python` (not `python3`), and `.venv\Scripts\activate`.
- Say clearly what was tested and what was not (for example: nothing has run on a real TPU yet).

## Environment
- Windows, Python 3.12, venv `.venv`, torch 2.15 locally. Colab uses `torch==2.9.0` + `torch_xla[tpu]==2.9.0`; PyTorch/XLA 2.9 is its last release, and TorchTPU replaces it.
- Environment variables: `HF_HOME=F:\hf_cache`, `HF_TOKEN` (when needed), optional `EDGELLM_DATA` / `EDGELLM_TOKENIZER`.
- `requirements.txt` is UTF-16 encoded; read it with `iconv -f utf-16` or PowerShell.
- The fastText language model must be at `model\language-id\lid.176.bin` for the build and the tokenizer sampling (not for training).

## Map of the code
| Need to… | Look at |
|---|---|
| change the data mix, stages, lengths, model size, optimizer numbers | `src/edgellm_data/config.py` |
| see where a dataset comes from | `src/edgellm_data/readers.py` |
| change keep/drop decisions or cleaning | `src/edgellm_data/filters.py`, `cleaners.py`, `normalize.py` |
| change dedup, held-out, decontamination, file writing | `src/edgellm_data/build.py`, `decontam.py` |
| change how training reads data | `src/edgellm_data/loader.py` (stateless: batch N of a stage is always the same) |
| change the model | `src/edgellm_model/model.py` |
| change optimizers, schedule, EMA | `src/edgellm_model/optim.py` |
| change the training loop, eval, checkpoints | `tools/train.py` |
| change the Colab behaviour | `colab/colab_train.py`, `colab/EdgeLLM_Colab_TPU.ipynb` |

## Key facts to keep straight
- Tokenizer: byte-level BPE, 32,768 tokens, digits split one per token, 4.31 chars/token. Ids 0–15 are special tokens; **id 0 `<|endoftext|>`** ends every document.
- Token files: uint16. Paths are `build/train/<s1|s2|s3>/<source>.bin` and `build/heldout/<source>.bin`. Each row comes from one source; shares are exact; no window is reused within a stage.
- Model:
  - 24 layers, d 512, GQA 8/2 × 64, squared-ReLU FFN 2,176, tied embeddings;
  - PLE with 16 dims per layer;
  - global NoPE layers 4/8/12/16/20/24, the others local (window 512, RoPE 10k);
  - QK-norm, sandwich norms, residual gates, per-head sigmoid gates, value residual to layer 1;
  - z-loss 1e-4.
- Training:
  - batch 524,288 tokens;
  - Muon (144 matrices) + AdamW, both lr 7e-4; PLE table 2× lr;
  - warmup 1,000 → constant → linear decay to 0 over the last 10B tokens; EMA 0.999 in the decay; clip 1.0.
- Held-out eval: every 1,000 steps and at stage ends, per source, at 2k/4k/8k.

## Open items
- the benchmark eval script,
- an inference script,
- edge export (quantization and a runtime format),
- chat/reasoning fine-tuning,
- near-duplicate and cross-source dedup,
- verifying the Python-Edu mirror licence,
- a clean UTF-8 `requirements.txt`,
- a TorchTPU path if torch_xla stops working on Colab.
