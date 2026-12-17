# EdgeLLM-100M

A small language model (**99.3 million parameters**), trained from scratch for on-device use.
The aim is the quality of SmolLM-135M: factual, grammatical, well-structured English text, with up to 8,192 tokens of context.

This repository holds everything except the data itself:
- the data pipeline that downloads, cleans and tokenizes ~100B tokens from 11 public datasets,
- the model,
- the training code,
- a ready-made setup for training on a Google Colab TPU.

| Read this | When |
|---|---|
| **README.md** (this file) | First: what this is, status, quick start |
| **[DOCUMENTATION.md](DOCUMENTATION.md)** | Everything in detail: data, cleaning, tokenizer, model, training, commands, limitations, next steps |
| **EdgeLLM_Documentation.pdf** | Documentation: everything in one PDF, with checklists and the command sequences for the laptop and Colab |
| **[CLAUDE.md](CLAUDE.md)** | Instructions for an AI coding assistant working in this repo |
| **[colab/START_HERE.md](colab/START_HERE.md)** | Short step-by-step list for running the training on Colab |
| [colab/README.md](colab/README.md) | Details and troubleshooting for the Colab setup |

---

## Status (December 2026)

| Part | State |
|---|---|
| Data plan (`src/edgellm_data/config.py`) | Final (config v11) |
| Tokenizer (32,768-token byte-level BPE) | Trained and final |
| Training data | **Built:** 185 GB of token files on an external SSD, with a checksum manifest |
| Model and training code | Written; tested on CPU (exact resume verified) |
| Colab TPU setup (`colab/`) | Written and tested, except on a real TPU |
| Training run | **Not started yet.** Next: upload the data to Google Drive, run the ~30-min smoke test, then the full run |

One deliberate change from the plan: the last ~1.6B tokens of the DCLM web data were not built, to save time.
Stage 1 is therefore **126,910 steps instead of 134,144**, and the whole run is **184,254 steps ≈ 96.6B tokens** instead of 100.4B.
The Colab setup works this out by itself (`S1_STEPS = "max"`).

---

## The project in one picture

```
 11 public datasets (Hugging Face)
        │  tools/build_data.py: stream → filter → clean → language check → tokenize
        │                       → split into 3 stages → dedup → remove benchmark text
        ▼
 F:\edgellm\build\train\s1|s2|s3\<source>.bin   (uint16 token ids)   + held-out files
        │  colab/manifest.py: size + sha256 of every file
        ▼
 Google Drive  ──►  Colab TPU v6e-1: colab/colab_train.py runs tools/train.py
                         stage 1: 2,048-token rows → stage 2: 4,096 → stage 3: 8,192
        ▼
 runs/main/final_ema.pt   (trained weights)
```

## Model at a glance
- 24 layers, width 512, 8 query heads and 2 key/value heads (64 dims each), FFN 2,176 with squared-ReLU.
- **Per-Layer Embeddings** (Gemma-3n style): each layer gets its own small 16-dim vector per token.
- 3 of every 4 layers use **local attention** (512-token window, RoPE). Every 4th layer is **global**, with no position encoding.
- Stabilizers: QK-norm, sandwich norms, gated residuals, per-head output gates, value residuals, z-loss.
- Optimizers: **Muon** for the 144 big attention and FFN matrices, **AdamW** for everything else. Schedule: warmup → constant → linear decay over the last 10B tokens, with EMA.

The data is a mixture of web (DCLM, FineWeb-Edu), PDFs (FinePDFs-Edu), books (public domain + open textbooks), synthetic textbooks (Cosmopedia), math (FineMath), Python (Python-Edu), Wikipedia and science papers (peS2o).
Details: [DOCUMENTATION.md §3](DOCUMENTATION.md#3-the-training-data-corpus).

---

## Quick start

**Setup (Windows, PowerShell):**
```powershell
cd C:\Work\edgellm
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # note: the file is UTF-16 encoded; pip reads it fine on Windows
python src\edgellm_data\config.py      # prints the plan and must end with "CHECK: OK"
```

**Run the tests** (CPU only, no data or network needed; each prints `OK`):
```powershell
python tools\test_normalize.py ; python tools\test_filters.py ; python tools\test_supply.py
python tools\test_build.py ; python tools\test_build_pool.py ; python tools\test_download.py
python tools\test_loader.py ; python tools\test_model.py ; python tools\test_train.py
python colab\test_colab_train.py --real
```

**Train on Colab:** follow [colab/START_HERE.md](colab/START_HERE.md):
1. Upload the code zip, the smoke data and the data to Google Drive with rclone.
2. Open `colab/EdgeLLM_Colab_TPU.ipynb` on a **TPU v6e-1** runtime.
3. Run the smoke test once (cells Settings, 1a–1d, 2a–2c).
4. Train with cells Settings, 1a–1d, 3a, then 4, in every session until it says *training finished*.

**Rebuild the data from scratch** (days of work): see [DOCUMENTATION.md §11](DOCUMENTATION.md#11-all-commands-in-order).

---

## Repository layout

```
EdgeLLM-100M/
├── README.md, DOCUMENTATION.md, CLAUDE.md
├── EdgeLLM_Documentation.pdf documentation PDF (Dec 2026); made by docs/make_documentation_pdf.py
├── requirements.txt          laptop environment (UTF-16 encoded, pinned)
├── .gitignore                keeps out .venv, model weights, data, zips (except edgellm_code.zip)
├── edgellm_code.zip          code bundle for Colab (src + tools + colab + START_HERE.md)
├── src/
│   ├── edgellm_data/         data plan, filters, cleaning, build, loader (config.py = single source of truth)
│   └── edgellm_model/        model.py (EdgeLLM), optim.py (Muon, AdamW, schedule, EMA)
├── tools/                    command-line scripts: build, tokenizer, checks, training, tests
├── colab/                    Colab TPU setup: notebook, wrapper, manifest, upload script, guides
├── supply_report/            reports of the supply check (can each dataset fill the plan?)
├── peek_report.txt           real columns and samples of every dataset
├── lid_diagnose_report.txt   language-filter and cleaner check on real rows
└── model/language-id/        fastText lid.176.bin (not in git: 126 MB; download link in DOCUMENTATION.md)
```
Not in git: `.venv/`, `supply_cache/` (cached samples), the data on the SSD (`F:\edgellm`), and checkpoints.

## Licence notes
- The datasets keep their own licences.
- The Python code data comes from a community mirror (`jon-tow/starcoderdata-python-edu`) whose licence has **not been verified**. Check it before releasing anything trained on it, and keep the repository private until then.
