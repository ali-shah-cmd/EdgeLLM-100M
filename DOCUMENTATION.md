# EdgeLLM-100M: full documentation

This file explains the whole project from start to end in plain language: what data is used, how it is cleaned, how the tokenizer, model and training work, which commands to run in which order, what state everything is in, what is still missing, and what to do next.
The code is the final authority. Every number here was checked against the code, and `src/edgellm_data/config.py` is the single source of truth for the plan.

**Contents**
1. [What this project is](#1-what-this-project-is)
2. [Words used in this document](#2-words-used-in-this-document)
3. [The training data (corpus)](#3-the-training-data-corpus)
4. [How the data is built (the pipeline)](#4-how-the-data-is-built-the-pipeline)
5. [The tokenizer](#5-the-tokenizer)
6. [The model](#6-the-model)
7. [How training works](#7-how-training-works)
8. [Training on a Colab TPU](#8-training-on-a-colab-tpu)
9. [What every folder and file is](#9-what-every-folder-and-file-is)
10. [Environment and setup](#10-environment-and-setup)
11. [All commands, in order](#11-all-commands-in-order)
12. [Current status](#12-current-status)
13. [Limitations and risks](#13-limitations-and-risks)
14. [Next steps](#14-next-steps)
15. [History of decisions](#15-history-of-decisions)
16. [Troubleshooting](#16-troubleshooting)

---

## 1. What this project is

EdgeLLM-100M is a **99,344,088-parameter decoder-only language model** (the same kind of model as GPT or Llama, only much smaller), trained from scratch.
It is meant for **on-device / edge use**, so it is small, and its architecture borrows ideas from Gemma 3n, Gemma 2/3 and modern small models.
The quality target is **SmolLM-135M / SmolLM2-135M**: factual, grammatical, well-structured English that can also stay coherent over long text.

An earlier attempt trained on FineWeb-Edu 10BT plus the SmolLM2 data plus ~10% self-made reasoning data. It got worse at writing long sentences.
This project therefore puts most of its effort into **data quality and the data mix**, plus a **three-stage curriculum** that moves from short to long context.

The project has four parts:

| Part | Where | What it does |
|---|---|---|
| Data plan | `src/edgellm_data/config.py` | Which datasets, how much of each, in which stage; all model and optimizer numbers |
| Data pipeline | `src/edgellm_data/*`, `tools/build_data.py` | Streams 11 datasets from Hugging Face, filters, cleans, tokenizes and writes token files |
| Model and training | `src/edgellm_model/*`, `tools/train.py` | The model, optimizers and training loop (CPU, NVIDIA GPU, AWS Trainium or Google TPU via XLA) |
| Colab setup | `colab/*` | Runs `tools/train.py` unchanged on a Colab TPU, with data and checkpoints on Google Drive |

---

## 2. Words used in this document

| Word | Meaning |
|---|---|
| **Token** | A piece of text (word, word part, digit, symbol). The model reads and writes tokens. The tokenizer here averages **4.31 characters per token**. |
| **Source** | One of the 11 data categories in the plan (e.g. `dclm`, `math`). A source can be fed by several datasets ("readers"). |
| **Reader** | One Hugging Face dataset that feeds a source (`src/edgellm_data/readers.py`). |
| **Stage** | One of the three phases of training: **s1** (rows of 2,048 tokens), **s2** (4,096), **s3** (8,192). |
| **Row** | One training example: a fixed-length window of tokens (2,048, 4,096 or 8,192). Rows can contain the end of one document and the start of another. |
| **Step** | One optimizer update. Every step uses **524,288 tokens** (256 rows at 2k, 128 at 4k, 64 at 8k). |
| **Shard** | A planning unit of 2^29 = 536,870,912 tokens (exactly 1 GiB as uint16) = 1,024 steps. Stages are sized in whole shards. |
| **Held-out** | A small separate set of documents per source that is never trained on, used to measure the validation loss. |
| **Decontamination** | Removing text that also appears in evaluation benchmarks, so benchmark scores stay honest. |
| **Checkpoint** | A saved copy of the training state (weights, optimizer, step, random state) to resume from. |
| **EMA** | Exponential moving average of the weights, a smoothed copy that is usually slightly better at the end. |
| **Manifest** | `manifest.json`: size and SHA-256 checksum of every data file, used to detect damaged copies. |

---

## 3. The training data (corpus)

### 3.1 Sources and datasets

| Source | Hugging Face dataset(s) | What it is | Text column / notes |
|---|---|---|---|
| `dclm` | `mlfoundations/dclm-baseline-1.0-parquet` | High-quality filtered web pages (DCLM baseline) | `text`; `language`, `language_score` |
| `fineweb_edu` | `HuggingFaceFW/fineweb-edu`, config `sample-100BT` | Educational web pages (already score ≥ 3) | `text`; `int_score` ≥ 3 kept as a safety check |
| `cosmopedia` | `HuggingFaceTB/smollm-corpus`, config `cosmopedia-v2` | Synthetic textbooks, stories, articles | `text` (the `prompt` column is never used) |
| `finepdfs_edu` | `HuggingFaceFW/finepdfs-edu`, config `eng_Latn` | Educational documents extracted from PDFs | per-page language labels, `is_truncated`, `extractor` |
| `pd_books` | `common-pile/pre_1929_books_filtered` + `common-pile/library_of_congress` (50/50) | Public-domain books, mostly before 1929 | OCR text; deduplicated together with Gutenberg |
| `gutenberg` | `common-pile/project_gutenberg` | Project Gutenberg books | licence header/footer removed |
| `open_books` | `common-pile/doab` (40%), `common-pile/pressbooks` (35%), `common-pile/libretexts` (25%) | Open-access books and textbooks | stored as sections; merged into whole books |
| `math` | `HuggingFaceTB/finemath`, config `finemath-3plus` | Math web pages | `int_score` ≥ 3 |
| `code` | `jon-tow/starcoderdata-python-edu` | Educational Python files | text in `content`; `int_score` ≥ 3; **licence unverified** |
| `wikipedia` | `wikimedia/wikipedia`, config `20231101.en` | English Wikipedia (Nov 2023) | lists, disambiguation and list-like pages dropped |
| `papers` | `common-pile/peS2o` | Open-access science papers | |

Datasets that were tried and **not** used:
- Institutional Books (non-commercial licence),
- Nemotron-CC-Math (gated),
- USGPO (templated bills),
- the full StarCoder Python-Edu (it only has blob ids, no text),
- `finemath-4plus`, a higher-quality subset of `finemath-3plus`, kept only as a candidate.

### 3.2 The mix: how much of each source, per stage

Shares are percent of each stage's tokens (`config.SOURCES`). Tokens are what the full plan needs (billions).

| Source | s1 % | s2 % | s3 % | s1 B | s2 B | s3 B | Total B |
|---|---:|---:|---:|---:|---:|---:|---:|
| dclm | 40 | 25 | 17 | 28.13 | 3.76 | 2.56 | 34.45 |
| fineweb_edu | 28 | 17 | 12 | 19.69 | 2.56 | 1.80 | 24.05 |
| cosmopedia | 8 | 5 | 7 | 5.63 | 0.75 | 1.05 | 7.43 |
| finepdfs_edu | 7.4 | 28 | 33 | 5.20 | 4.21 | 4.96 | 14.37 |
| pd_books | 3 | 10 | 14 | 2.11 | 1.50 | 2.11 | 5.72 |
| gutenberg | 0.5 | 1.5 | 2.5 | 0.35 | 0.23 | 0.38 | 0.95 |
| open_books | 0.1 | 0.5 | 0.5 | 0.07 | 0.08 | 0.08 | 0.22 |
| math | 5 | 4 | 5 | 3.52 | 0.60 | 0.75 | 4.87 |
| code | 2 | 2 | 2 | 1.41 | 0.30 | 0.30 | 2.01 |
| wikipedia | 3 | 3 | 3 | 2.11 | 0.45 | 0.45 | 3.01 |
| papers | 3 | 4 | 4 | 2.11 | 0.60 | 0.60 | 3.31 |
| **Total** | 100 | 100 | 100 | **70.33** | **15.03** | **15.03** | **100.40** |

The idea behind the mix:
- **Stage 1** is mostly web text, for broad knowledge.
- **Stages 2 and 3** shift towards long, well-written documents (PDFs, books, papers), so the model learns to use long context and to write long, coherent text.

**Actual run:** DCLM's stage-1 file was stopped about 1.6B tokens short. The loader keeps the mix exact (it never reuses data), so stage 1 is shortened to fit: **126,910 steps (66.5B tokens)**. Stages 2 and 3 stay complete. The run is **184,254 steps ≈ 96.6B tokens**.

### 3.3 Stages

| Stage | Row length | Shards | Tokens | Steps | Rows per step |
|---|---:|---:|---:|---:|---:|
| s1 | 2,048 | 131 | 70.33B | 134,144 (actual run: **126,910**) | 256 |
| s2 | 4,096 | 28 | 15.03B | 28,672 | 128 |
| s3 | 8,192 | 28 | 15.03B | 28,672 | 64 |

Stage lengths are in whole shards, so every shard holds a whole number of rows and steps (`config.check()` verifies this).

### 3.4 Was there enough data? (supply check)

Before building, `tools/supply_check.py` streamed 2,000 rows from every dataset, ran them through exactly the same filters as the build, and estimated whether each source could fill its share in every stage.
Long documents (needed for s2/s3) are the scarce resource. The final report, `supply_report/supply_report4.txt`, shows **no shortfall** for any source in any stage.
Earlier runs did show shortfalls, which led to config changes; see [§15](#15-history-of-decisions).

---

## 4. How the data is built (the pipeline)

`tools/build_data.py` runs the build, and `src/edgellm_data/build.py` does the per-document work.
For each source, the datasets are **streamed one file ("shard") at a time** in a fixed random order (seed 0). Nothing is downloaded in full, and the files used are spread over the whole dataset.
Each document then goes through these steps:

### 4.1 Filters and cleaning (`filters.py`, `cleaners.py`, `normalize.py`)
Order: cheap checks first, expensive ones only for survivors. Every drop is counted under a reason code.

1. **Text exists** and is not blank (drop: `no_text`).
2. **Quality column:** `int_score ≥ 3` for code, fineweb_edu and math (drops: `quality`, `quality_missing`).
3. **Language from dataset columns:**
   - dclm and fineweb_edu need `language == "en"` and `language_score ≥ 0.90`.
   - finepdfs_edu needs `full_doc_lid == "eng_Latn"` with score ≥ 0.90, **and** at least 90% of its labeled pages must be English (drops: `lang_*`).
4. **Source-specific cleaning before normalizing** (`cleaners.pre_clean`):
   - **gutenberg:** cut at the START/END markers and the licence footer; remove the "Produced by …" credits, `[Illustration]` markers and `_underscore_` italics.
   - **pd_books:** remove OCR page furniture (short lines that are mostly not letters: page numbers, shelf marks, scanner junk).
   - **open_books:** remove LibreTexts `\PageIndex{}` macros and page chrome ("Last updated", "Save as PDF", "Page ID").
   - **wikipedia:** drop "List of …" pages and disambiguation pages.
   - **dclm, fineweb_edu:** remove whole lines of website chrome (navigation, cookie notices, share buttons, log-in/subscribe, "All rights reserved", "Powered by …").
   - **finepdfs_edu:** drop documents marked `is_truncated`.
   - **code:** strip the StarCoder metadata line (`<reponame>…`, `<filename>…`, `<gh_stars>…`, in `code_prefix.py`) and a leading licence comment block.
5. **Normalization** (`normalize.py`, same for every source). It runs these steps in order:
   1. repair mojibake (garbled encoding, via `ftfy`),
   2. apply Unicode NFC,
   3. unify line endings,
   4. delete control, zero-width and bidi characters,
   5. **delete any special-token strings** such as `<|endoftext|>` or `<think>`, so they never appear as plain text.

   For prose (not code) it also turns exotic spaces and tabs into spaces, makes curly quotes straight, turns "…" into "...", turns `--` into an em dash, trims lines and allows at most one blank line in a row.
6. **Source-specific checks after normalizing** (`cleaners.post_clean`):
   - **gutenberg and pd_books:** drop all-caps texts (more than 60% upper-case letters) and join hard-wrapped lines into paragraphs (verse, lists and tables are left alone).
   - **pd_books only:** drop OCR noise (fewer than 85% word-like tokens) and old prints with long-s errors ("fuch", "moft"; more than 0.4% of tokens).
   - **finepdfs_edu:** drop OCR noise (fewer than 80% word-like tokens for OCR-extracted PDFs, 70% for others).
   - **wikipedia:** drop list-like pages (less than 40% prose and less than 1,500 prose characters).
   - **code:** drop auto-generated files, files with lines longer than 1,000 characters or an average line over 100, and data dumps (more than 40% digits).
7. **fastText language check** for books, papers and open books (`LANG_FASTTEXT`):
   - Five slices of 1,000 characters are taken at 10/30/50/70/90% of the text.
   - LaTeX, URLs, digits and symbols are removed from each slice.
   - The document is kept if **at least 60% of the slices are English with probability ≥ 0.5**.

   This needs `model/language-id/lid.176.bin`.
8. **Length:** the document is tokenized and must be long enough for at least one stage (drop: `too_short`). The minimum lengths are:
   - short-document sources (cosmopedia, math, code, wikipedia): 200 tokens,
   - long-document sources: 300 / 2,048 / 4,096 tokens for s1 / s2 / s3.

### 4.2 Which stage a document goes to (the "pool rule", backward fill)
Long documents are scarce, so the stages are filled **backward: s3 first, then s2, then s1**.
- A document may go to every stage whose minimum length it meets.
- **Web-like sources** (dclm, fineweb_edu, cosmopedia, math, code) also have a **stage-1 cap**: documents longer than 4,096 tokens are kept for s2/s3.
- **Books, PDFs, papers and Wikipedia** are exempt from that cap.
- The document goes to the **first of its allowed stages that still needs tokens**.
- Each document goes to **one stage only**, so no document appears twice.
- s2 and s3 take at most **65,536 tokens** from one document; the rest of a very long book is unused.

### 4.3 Held-out, dedup, decontamination, writing
- **Held-out (validation):** about 1 in 85 documents (chosen by content hash) goes to `build/heldout/<source>.bin`, until **20M tokens** per source, or 2% of a small source's total.
- **Exact dedup:** a Bloom filter of content hashes, case- and whitespace-insensitive, with ~0.1% false positives. Gutenberg and pd_books share one filter (the same works appear in both); every other source has its own. There is **no near-duplicate (MinHash) or cross-source dedup** (see [§13](#13-limitations-and-risks)).
- **Benchmark decontamination** (`decontam.py`, built by `tools/build_decontam.py`):
  - **What is checked:** the evaluation splits of HellaSwag, ARC-Easy, ARC-Challenge, PIQA, WinoGrande, OpenBookQA, CommonsenseQA, MMLU and GSM8K are turned into 20-token window hashes. Windows that are mostly digits or punctuation are skipped.
  - **Short matches:** a training document that shares a 20-token window with them is **dropped** if it is ≤ 8,192 tokens.
  - **Long matches** (books): only the matching part ±256 tokens is cut out, and pieces of at least 512 tokens are kept.
  - Matches are logged to `build/state/contaminated_<source>.txt`.
- **Writing:** token ids are written as **uint16** (the vocabulary fits under 65,536), and every document ends with token **0** (`<|endoftext|>`). The output files are:
  - `build/train/<stage>/<source>.bin`,
  - `build/heldout/<source>.bin`.

  Each source writes **0.3% more** than it needs, as a margin.
- **Several datasets for one source:** they split the work by weight (pd_books 50/50; open_books 40/35/25). If one runs out, the others are reopened to fill the gap.

### 4.4 Crash safety and resuming
- After every shard, the files are flushed, and their **byte sizes**, the counters and the Bloom filter are saved to `build/state/<source>.json`.
- On restart, each file is cut back to its saved size, so a crash or an unplugged drive only loses the shard in progress.
- If a file is **shorter** than its saved size (the drive lost data), the build **stops instead of writing zeros**.
- `tools/scan_zeros.py` checks the files for damage. In a healthy file two zeros never follow each other, and every id must be below 32,768.
- A lock file per dedup group stops two terminals from writing the same group at once.
- `--download` downloads whole dataset files instead of streaming (much faster for FinePDFs). The output is byte-identical (`tools/test_download.py` checks this).
- The per-document work runs in worker processes (`--workers`) and gives byte-identical output (`tools/test_build_pool.py`).

### 4.5 How the trainer reads the data (`loader.py`)
- Each stage has a fixed list of rows, **each row from one source**. The row counts per source match the shares exactly.
- The order of sources over the stage is a fixed random permutation (seed 1234), so every batch has the mix on average.
- Inside a source file, rows are consecutive windows of `seq_len + 1` tokens (input plus the next-token target), visited in a fixed random order. **No window is used twice** in a stage.
- **Batch N of a stage is always the same batch**, so the step number alone says where training is in the data, and resuming is exact.
- Rows usually start mid-document. The model is allowed to attend across document boundaries inside a row (`CROSS_DOC_MASK = False`).

### 4.6 Final data (built December 2026)
- Location: `F:\edgellm` on an external SSD.
- **46 files, 185.0 GB**: 33 training files (11 sources × 3 stages), 11 held-out files, and 2 tokenizer files (`tokenizer.json`, `meta.json`). `F:\edgellm\manifest.json` lists them all with sizes and SHA-256.
- `scan_zeros.py` found no damage.
- Largest stage 1 these files allow: **126,910 steps**. s2/s3 are complete.
- A smoke-test subset is in `F:\edgellm_smoke`: 150 / 30 / 20 steps of s1 / s2 / s3 (~0.2 GB) plus the held-out data and its own manifest.

---

## 5. The tokenizer

Trained by `tools/train_tokenizer.py` in three resumable steps:
1. **sample:** ~1.2B characters of cleaned text, mixed like the training run, with math ×1.5 and code ×2 so they tokenize well. Long documents contribute one window of at most 40,000 characters.
2. **train:** a byte-level BPE (Hugging Face `tokenizers`).
3. **eval:** checks exact round-trip and the special-token ids, and compares with GPT-2.

| Property | Value |
|---|---|
| Type | Byte-level BPE, **32,768** tokens, min frequency 2 |
| Pre-split | GPT-4 style, but **digits are split one per token** (helps arithmetic); runs of spaces stay together (code indentation) |
| Normalizer | None (the text is already normalized, and the tokenizer must round-trip exactly) |
| Efficiency | **4.31 characters per token** overall (3.4–3.5 on math and code) |
| File | `F:\edgellm\tokenizer\tokenizer.json` (+ `meta.json`) |

**16 special tokens, ids 0–15** (`config.SPECIAL_TOKENS`):

| Id | Token | Use |
|---|---|---|
| 0 | `<|endoftext|>` | document separator, and both BOS and EOS (as in GPT-2 / SmolLM) |
| 1 | `<|pad|>` | padding |
| 2–3 | `<|im_start|>`, `<|im_end|>` | chat turns (for later fine-tuning) |
| 4–5 | `<think>`, `</think>` | reasoning (for later fine-tuning) |
| 6–7 | `<|tool_call|>`, `<|tool_result|>` | tool use (for later fine-tuning) |
| 8–15 | `<|reserved_0|>` … `<|reserved_7|>` | spare, so new formats need no retraining |

Only id 0 appears in pretraining data; normalization deletes the others from all text.

---

## 6. The model

`src/edgellm_model/model.py`. All sizes come from `config.py`.

### 6.1 Size

| Setting | Value |
|---|---|
| Layers | 24 |
| Width (d_model) | 512 |
| Attention | grouped-query: 8 query heads, 2 key/value heads, 64 dims per head |
| FFN | 512 → 2,176 → 512 with **squared ReLU** (relu(x)²), no gating |
| Vocabulary | 32,768, **tied** input/output embedding |
| Per-Layer Embeddings | 16 dims per layer per token |
| Max context | 8,192 |
| Parameters | **99,344,088** (checked by `config.check()` and `train.py`) |

Where the parameters are:

| Part | Parameters |
|---|---:|
| Token embedding (also the output layer) | 16,777,216 |
| PLE table (32,768 × 24 × 16) | 12,582,912 |
| PLE context projection | 196,608 |
| Attention matrices (24 × 655,360) | 15,728,640 |
| FFN matrices (24 × 2,228,224) | 53,477,376 |
| Norms, gates, PLE adapters, value mixes (24 × 24,201) | 580,824 |
| Final norm | 512 |

About 70.0M parameters are outside the embedding and PLE tables.

### 6.2 How one forward pass works
1. **Embedding:** the token embedding is multiplied by √512 (as in Gemma).
2. **Per-Layer Embeddings (PLE, Gemma-3n style):** every layer gets its own 16-number vector per token. It is the average of two parts (sum ÷ √2):
   - a lookup in the PLE table, scaled by √16,
   - a projection of the main embedding, RMS-normalized (the "context projection").
3. **Each of the 24 layers:**
   1. **PLE adapter:** the normalized residual is shrunk to 16 dims (GELU), multiplied by the layer's PLE vector, projected back to 512, RMS-normalized (its learnable gain starts at **0.1**, so it starts gently) and added to the residual.
   2. **Attention sublayer:** `x + gate_a * post_norm(attention(pre_norm(x)))`.
   3. **FFN sublayer:** `x + gate_f * post_norm(ffn(pre_norm(x)))`.

   The **sandwich norms** (RMSNorm before *and* after each sublayer) and the per-channel **residual gates** (start at 1.0) keep the residual stream stable.
4. **Final RMSNorm**, then the output logits use the embedding matrix (tied).

### 6.3 Attention details
- **Local and global layers:** layers 4, 8, 12, 16, 20 and 24 are **global**: causal over the whole row, **with no position encoding** (NoPE). All other layers are **local**: each token sees itself and the 511 tokens before it, with **RoPE** (theta 10,000, computed in fp32). Local attention is computed in blocks of 512, so its memory grows linearly with length, not quadratically.
- **QK-norm:** an RMSNorm on each head's queries and keys.
- **Per-head output gate:** sigmoid(linear(x)) per head, with bias starting at 2.0 (≈ 0.88 open).
- **Value residual:** layers 2–24 mix their values with layer 1's values, `v = (1−a)·v + a·v₁`, with `a` learnable and starting at 0.5.
- **Packed rows:** attention is **not** blocked at document boundaries inside a row (`CROSS_DOC_MASK = False`).

### 6.4 Numerics and loss
- The residual stream stays in fp32; norms, softmax and RoPE run in fp32; matrix products run in bf16 (autocast).
- All matrices and embeddings start from a normal distribution with std 0.02 (no depth scaling).
- Loss = cross-entropy + **z-loss** 1e-4 × mean(logsumexp²). The z-loss keeps the logits from growing.

---

## 7. How training works

`tools/train.py`. The same command starts a run or resumes it.

### 7.1 Recipe (all from `config.py`)

| Item | Value |
|---|---|
| Batch | 524,288 tokens per step in every stage |
| Stage order | s1 (2k rows) → s2 (4k) → s3 (8k) |
| **Muon** (the 144 q/k/v/o/up/down matrices) | lr 7e-4, Nesterov momentum 0.95, 5 Newton-Schulz steps (bf16), update × 0.2·√max(rows, cols), weight decay 0.1 |
| **AdamW** (everything else) | lr 7e-4, betas (0.9, 0.95), eps 1e-8; weight decay 0.1 on matrices only; **PLE table: 2× lr, no decay**; norms, gates and biases: no decay |
| LR schedule (WSD) | linear warmup 1,000 steps → constant → **linear decay to 0 over the last 10B tokens (19,073 steps)**, inside s3 |
| EMA | decay 0.999, **only during the LR decay**; saved as `final_ema.pt` |
| Gradient clip | 1.0 (the clip rate is logged) |
| Precision | bf16 autocast, fp32 master weights |

### 7.2 What happens each step
1. A background thread prefetches the next batches (`Prefetcher`).
2. The batch is split into micro-batches of `--micro-tokens` (gradient accumulation).
3. Gradients are averaged over devices (with several devices), clipped, and Muon + AdamW step.
4. EMA is updated during the decay.

### 7.3 Logging, evaluation, checkpoints
- **Every 10 steps** (`--log-every`): loss, cross-entropy, learning rate, gradient norm, clip rate, tokens/s → `<out>/log.jsonl` and the console.
- **Every 500 steps** (`--stats-every`): residual size per layer, gate values, value mixes, PLE gains (early warnings of instability).
- **Every 1,000 steps and at each stage end** (`--eval-every`): held-out loss **per source** at 2k, 4k and 8k context (262,144 tokens per source and length).
- **Checkpoints:** every `--ckpt-every` steps (default 1,000), at each stage end, and on Ctrl+C / SIGTERM. They are written atomically to `<out>/ckpt/step_XXXXXXX.pt`. Defaults keep the last 3, plus every 10,000-step milestone.
- **What a checkpoint holds:** model, both optimizer states, EMA, step, random states, model config, the run arguments, and a **data fingerprint** (the size of every data file). If the data files change, resuming is refused unless `--allow-data-change` is given.
- **At the end:** `final_model.pt` and `final_ema.pt`, plus an evaluation of the EMA weights.

### 7.4 Devices
`--device cpu | cuda | xla`. XLA covers AWS Trainium (through `torchrun`, several NeuronCores) and Google TPU. The code keeps tensor shapes fixed, so XLA compiles one graph per shape.

### 7.5 Options meant for tests only
`--tiny` (tiny model), `--stage-steps` (shorter stages), `--batch-tokens`, `--warmup`, `--decay-steps`, `--fp32-muon`, `--cpu-bf16`.
The Colab wrapper uses `--stage-steps` and `--decay-steps 19073` on purpose, to run the shortened stage 1 with the normal 10B-token decay.

---

## 8. Training on a Colab TPU

Everything is in `colab/`; `tools/train.py` runs unchanged.
**Hardware:** Colab TPU **v6e-1**: 918 TFLOPS bf16, 32 GB HBM, about 4.1 Colab compute units per hour. Sessions last at most 24 h.

### 8.1 Files

| File | Purpose |
|---|---|
| `START_HERE.md` | The short step-by-step guide (also at the top of `edgellm_code.zip`) |
| `README.md` | Details and troubleshooting |
| `EdgeLLM_Colab_TPU.ipynb` | The notebook |
| `colab_train.py` | The wrapper around `tools/train.py` |
| `manifest.py` | `make` (on the data machine) / `verify`: size + SHA-256 of every data file |
| `make_smoke_subset.py` | Builds the small smoke-test dataset |
| `upload_to_drive.ps1` | rclone uploads: `zip`, `smoke`, `data`, `check`, `code`. It finds the SSD folders on any drive letter |
| `requirements-colab.txt` | `torch==2.9.0` (CPU build) + `torch_xla[tpu]==2.9.0` |
| `tpu_check.py` | Checks that PyTorch/XLA sees the TPU; matmul speed test |
| `test_colab_train.py` | Tests the wrapper (27 checks); `--real` also runs the real `train.py` on CPU |

### 8.2 Notebook cells

| Cell | Does | When |
|---|---|---|
| Settings | Run name, `MICRO_TOKENS` (32,768), `CHECKPOINTING` (1), `CKPT_EVERY` (500), `S1_STEPS` ("max"), `SESSION_HOURS` (23) | Every session, first |
| 1a–1d | Check the runtime; mount Drive; unzip the code and install PyTorch/XLA; TPU check | Every session |
| 1e | Optional CPU tests | Optional |
| 2a, 2b | Smoke test: part 1 to step 100; part 2 from an empty local folder (must restore from Drive) to the end of all 3 stages | Once |
| 2c | Report: tokens/s per stage, full-run hours and compute units, checkpoint size, loss curve | After the smoke test, or any time |
| 3a | **The real training** | Every session |
| 4 | Flush Drive before disconnecting | End of every session |

### 8.3 What the wrapper (`colab_train.py`) does every session
1. **Resume:** copies the newest checkpoint from Drive whose SHA-256 matches. A damaged one is skipped and the previous one used.
2. **Data:** copies **only the current stage's** data from Drive to the VM disk (or the RAM disk `/dev/shm` if the disk is too small), checking every file against the manifest while copying.
   - The other stages get **empty same-size placeholder files**, so `train.py`'s data fingerprint is the same in every session. Those are never trained on.
3. **Train:** runs `train.py` to the end of the current stage, swaps in the next stage's data, and continues.
4. **Sync** every 60 s: new checkpoints go to Drive (temporary name → rename → a `.json` with the SHA-256 marks it complete), together with the log. Drive keeps the newest 2 checkpoints plus one every 20,000 steps.
5. **Clean stop** (checkpoint → sync) happens when:
   - the session reaches `SESSION_HOURS` after the VM started,
   - a file named `STOP` appears in the Drive run folder, or
   - the training cell is interrupted once.
6. **Plan lock:** `S1_STEPS = "max"` works out the largest stage 1 the uploaded files allow (126,910) before copying anything. The plan is saved to `runs/<run>/plan.json`, and later sessions refuse a different plan.
7. **Compile cache:** an XLA persistent compile cache under `/content/xla_cache`, so later stages and restarts in the same session compile faster.

If a session dies suddenly (credits run out, disconnect), at most one checkpoint interval is lost (500 steps). The next session resumes on its own.

### 8.4 Google Drive layout

```
MyDrive/edgellm/
  edgellm_code.zip                      the code (the notebook unzips it)
  smoke/   manifest.json, build/…, tokenizer/…
  data/    manifest.json, build/train/s1|s2|s3/*.bin, build/heldout/*.bin, tokenizer/…
  runs/main/   plan.json, log.jsonl, ckpt/step_XXXXXXX.pt + .json, final_model.pt, final_ema.pt
  runs/smoke-1/ …
```
It needs about **210 GB** free: 185 GB of data plus checkpoints of ~1–1.5 GB each (estimate).

### 8.5 Cost estimate
Training is roughly 60–100 h, i.e. about 250–400 compute units in 3–5 sessions. **This is an estimate.** The smoke test's report (cell 2c) gives the real number.

---

## 9. What every folder and file is

### 9.1 Repository

| Path | What it is |
|---|---|
| `src/edgellm_data/config.py` | **Single source of truth**: stages, shares, length rules, language rules, special tokens, model sizes, optimizer constants, pool rule, `check()` |
| `src/edgellm_data/readers.py` | Which Hugging Face dataset, config and column feeds each source |
| `src/edgellm_data/filters.py` | Per-document decision: keep or drop (with reason), cleaned text, token count, allowed stages; fastText wrapper; content hash |
| `src/edgellm_data/cleaners.py` | Source-specific cleaning and drop rules (thresholds are constants at the top) |
| `src/edgellm_data/normalize.py` | Generic text normalization |
| `src/edgellm_data/code_prefix.py` | Strips the StarCoder metadata line from Python files |
| `src/edgellm_data/supply.py` | Backward-fill math for the supply check |
| `src/edgellm_data/build.py` | Build core: Bloom-filter dedup, held-out, decontamination, routing, crash-safe writing |
| `src/edgellm_data/decontam.py` | 20-token window hashes; benchmark matching and cutting |
| `src/edgellm_data/loader.py` | Training data loader (`StageLoader`, `HeldoutLoader`) |
| `src/edgellm_data/old_scripts/` | Earlier versions of `config.py` and `normalize.py` (history only) |
| `src/edgellm_model/model.py` | The EdgeLLM model |
| `src/edgellm_model/optim.py` | Muon, AdamW groups, WSD schedule, EMA |
| `tools/build_data.py` | **Builds the data** |
| `tools/build_decontam.py` | Builds the benchmark hash set (`decontam.npy`) |
| `tools/train_tokenizer.py` | Trains the tokenizer (sample / train / eval) |
| `tools/train.py` | **Training** |
| `tools/check_build.py` | Checks the built data the way the loader sees it; prints sample rows |
| `tools/scan_zeros.py` | Damage scan of the token files |
| `tools/supply_check.py` | Can each source fill the plan? Writes `supply_report*.txt/json` |
| `tools/peek_sources.py` | Shows the real columns and samples of every dataset → `peek_report.txt` |
| `tools/lid_diagnose.py` | Checks the language rules and cleaners on real rows → `lid_diagnose_report.txt` |
| `tools/profile_build.py` | Where the build spends CPU time |
| `tools/test_*.py` | Tests (see §11.4) |
| `tools/onedrive_*.py`, `tools/rclone_smoke_test.py` | Old storage experiments, no longer used. `rclone_smoke_test.py` has a bug (`capture_outputs`) |
| `tools/old_scripts/` | Earlier versions of some tools (history only) |
| `colab/` | Colab TPU setup (§8) |
| `edgellm_code.zip` | `src` + `tools` + `colab` + `START_HERE.md`, for uploading to Drive |
| `supply_report/` | Supply-check reports (`supply_report4.txt` is the final one) |
| `supply_cache/` | Cached dataset samples of the supply check (not in git) |
| `peek_report.txt`, `lid_diagnose_report.txt` | Reports from the tools above |
| `model/language-id/lid.176.bin` | fastText language-id model, 126 MB, **not in git**. Download: `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin` |
| `requirements.txt` | Pinned laptop environment (UTF-16 encoded) |
| `sripts/`, `tests/` | Empty folders |
| `EdgeLLM_Documentation.pdf`, `docs/make_documentation_pdf.py` | Documentation (one PDF with everything, checklists and command sequences) and the script that makes it |

### 9.2 Data drive (`F:\edgellm`, set by `config.DATA_ROOT` or the `EDGELLM_DATA` variable)

| Path | What it is |
|---|---|
| `build/train/s1|s2|s3/<source>.bin` | Training tokens (uint16, documents end with 0) |
| `build/heldout/<source>.bin` | Validation tokens |
| `build/state/<source>.json`, `bloom_<group>.bin` | Build progress and dedup filters (for resuming) |
| `build/state/contaminated_<source>.txt` | Examples of benchmark matches that were removed |
| `build/state/scan_progress.json` | How far `scan_zeros.py` has checked |
| `tokenizer/tokenizer.json`, `meta.json` | The tokenizer |
| `decontam/decontam.npy` | Benchmark window hashes |
| `tok_sample/` | Tokenizer training sample |
| `manifest.json` | Size + SHA-256 of the 46 data files |
| `hf_cache/`, `download_tmp/` | Hugging Face cache and temporary downloads; can be deleted |
| `F:\edgellm_smoke\` | Smoke-test subset with its own manifest |

---

## 10. Environment and setup

- **Data machine:** Windows, Python 3.12, PowerShell. The repo is at `C:\Work\edgellm` with venv `.venv`; torch 2.15 (CPU is enough for the tests).
- **Packages:** `requirements.txt` (UTF-16; it also lists some unrelated packages). The main ones are `datasets`, `huggingface_hub`, `tokenizers`, `fasttext-wheel`, `ftfy`, `numpy`, `pyarrow`, `tiktoken`, `torch`.
- **Environment variables** (set them in every terminal):
  - `HF_HOME=F:\hf_cache`,
  - `HF_TOKEN=<token>` (needed only for gated or rate-limited downloads),
  - optional `EDGELLM_DATA` and `EDGELLM_TOKENIZER` to override the data and tokenizer paths.
- **Colab:** Python from the runtime, `torch==2.9.0` + `torch_xla[tpu]==2.9.0` (installed by cell 1c).
- **rclone** for Drive uploads: `winget install Rclone.Rclone`, then `rclone config` with a remote named `gdrive`.

---

## 11. All commands, in order

Run from the repo root with the venv active. Paths are Windows-style.

### 11.1 Check the plan (seconds)
```powershell
python src\edgellm_data\config.py          # must end with "CHECK: OK"
```

### 11.2 Rebuild the data from scratch (only if the data is lost; days)
1. Download `lid.176.bin` to `model\language-id\`.
2. Optional checks of the datasets (they need network):
   ```powershell
   python tools\peek_sources.py
   python tools\supply_check.py --lid-model model\language-id\lid.176.bin
   ```
3. Train the tokenizer.
   - The sample step was run while `config.TOKENIZER_FINAL` was `False`, so with no tokenizer yet, length checks use the chars/4.2 estimate.
   - To retrain, set `TOKENIZER_FINAL = False` first, and set it back to `True` after training.
   ```powershell
   python tools\train_tokenizer.py sample --lid-model model\language-id\lid.176.bin
   python tools\train_tokenizer.py train
   python tools\train_tokenizer.py eval
   ```
4. Build the benchmark hashes:
   ```powershell
   python tools\build_decontam.py
   ```
5. Build the data. It takes days. You can run one source per terminal; gutenberg and pd_books cannot run at the same time.
   ```powershell
   python tools\build_data.py --lid-model model\language-id\lid.176.bin
   python tools\build_data.py --only dclm --lid-model model\language-id\lid.176.bin
   python tools\build_data.py --only finepdfs_edu --download --download-batch 3 --download-dir C:\edgellm_tmp
   python tools\build_data.py --status          # progress, no network
   ```
   - If it stops, run the same command again to resume.
   - After a crash, add `--force` once (it removes the stale lock file).
6. Check the data:
   ```powershell
   python tools\scan_zeros.py --full
   python tools\check_build.py
   ```
   **After an SSD disconnect:**
   1. Stop the builds.
   2. Reconnect the drive as F:.
   3. Run `python tools\scan_zeros.py --tail-gb 2 --unfinished`.
   4. If it finds no damage, restart the builds with `--force` once.

### 11.3 Prepare for Colab (minutes to ~1.5 h)
```powershell
python colab\make_smoke_subset.py --dst F:\edgellm_smoke
python colab\manifest.py make --root F:\edgellm        # reads all 185 GB once; re-run continues where it stopped
```
Then check that the data fits the plan. It should print about `s1 steps: 126910` and `s2/s3 OK`:
```powershell
python -c "import sys,json;sys.path[:0]=['colab','src'];import colab_train as CT;m=json.load(open(r'F:\edgellm\manifest.json'));print('s1 steps:',CT.max_stage_steps(m,'s1'));print([x for s in ('s2','s3') for x in CT.stage_shortfall(m,s,28672)] or 's2/s3 OK')"
```
After any change in `src`, `tools` or `colab`, rebuild `edgellm_code.zip`. It must contain `START_HERE.md` (copied from `colab/`) at the top, plus `src/`, `tools/` and `colab/`, without `__pycache__` or `old_scripts`.

### 11.4 Tests (CPU, no data or network; each prints OK)
```powershell
python tools\test_normalize.py        # text normalization
python tools\test_filters.py          # filters and cleaners
python tools\test_supply.py           # backward fill
python tools\test_build.py            # build + decontamination
python tools\test_build_pool.py       # worker processes give identical output
python tools\test_download.py         # --download gives identical output
python tools\test_loader.py           # data loader
python tools\test_model.py            # model + optimizers (builds the full 99.3M model)
python tools\test_train.py            # training loop, exact resume
python colab\test_colab_train.py --real   # Colab wrapper (Windows skips the stop-signal tests)
```

### 11.5 Upload to Google Drive (on the computer with the SSD)
```powershell
winget install Rclone.Rclone            # then reopen PowerShell
rclone config                           # n → gdrive → drive → Enter → Enter → 1 → Enter → n → y (sign in) → n → y → q
rclone about gdrive:                    # check it is the right Google account
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 zip -Zip .\edgellm_code.zip   # without -Zip it only searches drive roots (e.g. E:\edgellm_code.zip)
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 smoke
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 data      # 185 GB; re-run if it stops
```

### 11.6 Train (Colab)
Open `colab/EdgeLLM_Colab_TPU.ipynb` and choose *Runtime → Change runtime type → TPU v6e-1*.
1. **Smoke test, once:** Settings → 1a → 1b → 1c → 1d → 2a → 2b → 2c.
2. **Full run, every session:** Settings → 1a → 1b → 1c → 1d → 3a → (at the end) 4.

The first 3a prints `stage 1 shortened to 126,910 of 134,144 steps`.

### 11.7 Train elsewhere (same code)
```bash
python tools/train.py --device cuda --out runs/edgellm                          # one NVIDIA GPU
torchrun --nproc_per_node=2 tools/train.py --device xla --out /data/runs/edgellm   # AWS Trainium, 2 NeuronCores
```
Set `EDGELLM_DATA` to the folder that holds `build/`. For the shortened stage 1, add `--stage-steps s1=126910,s2=28672,s3=28672 --decay-steps 19073`, and keep it the same for the whole run.

---

## 12. Current status

| Item | State |
|---|---|
| Plan, tokenizer, data build | Done. 185.0 GB, 46 files, manifest made, no damage found |
| Code | Done, tested on CPU; pushed to GitHub (`EdgeLLM-100M`; keep it private until the code-data licence is checked) |
| Colab setup | Done and tested with a stand-in trainer and with the real `train.py` on CPU. **Not yet run on a real TPU** |
| Data upload to Drive | Next step (status not recorded here) |
| Smoke test on TPU | Next step: gives tokens/s, memory headroom, cost estimate |
| Full training run | Not started |
| Benchmark evaluation | Not written yet |
| Code review (17 Dec 2026) | `config.py` CHECK OK; 8 CPU tests re-run and OK (normalize, filters, supply, build, build_pool, download, loader, colab wrapper); `edgellm_code.zip` matches the source. The torch tests (`test_model`, `test_train`, `test_colab_train --real`) were not re-run in that review. Findings are in §13 ("Found in the review") and in `EdgeLLM_Documentation.pdf` |

---

## 13. Limitations and risks

**Training and hardware**
- **Never run on a real TPU yet.** The speed, memory use and XLA compile behaviour are unknown until the smoke test. If HBM runs out, lower `MICRO_TOKENS` or keep `CHECKPOINTING = 1`.
- **PyTorch/XLA 2.9 is its last release.** Google's TorchTPU replaces it. If Colab's TPU image stops supporting torch_xla 2.9, `train.py` needs a TorchTPU device path.
- **The laptop uses torch 2.15, Colab uses torch 2.9.** The code only uses long-standing APIs, but the TPU run is the real test.
- **Cost and time are estimates** (60–100 h, 250–400 compute units). Sessions end at 24 h at the latest, so the run needs 3–5 sessions and someone to restart them.
- The checkpoint size (~1–1.5 GB) is estimated, not measured.

**Data**
- **Stage 1 is shorter than planned** (96.6B instead of 100.4B tokens in total), because DCLM was not built to the end.
- **Only exact dedup.** There is no near-duplicate (MinHash) dedup and no dedup across sources (DCLM, FineWeb-Edu and FineMath overlap by an estimated few percent). Gutenberg and pd_books are deduplicated together.
- **Attention crosses document boundaries** inside a row (`CROSS_DOC_MASK = False`). This is common in pretraining but not ideal.
- **Licence:** the Python data mirror's licence is unverified. `pd_books` is public-domain material chosen to replace a non-commercial source.
- Decontamination covers 9 benchmarks with an exact 20-token window match. Paraphrased benchmark text is not caught.
- The data lives on **one external SSD** that disconnects under long heavy load and reads at only ~37 MB/s (probably the cable or the SSD itself). Once it is on Google Drive, Drive is the backup.

**Found in the code review (17 Dec 2026)**
- **The smoke test does not test the big data copy.** The smoke data is 0.2 GB. In the real run, every session copies the current stage from Drive (s1 ~141 GB) to the VM disk, or to the RAM disk `/dev/shm` if the disk is too small. Check the free disk and RAM in cell 1a and the copy speed in the first real session.
- **Memory hot spots** (the smoke test shows whether they fit in 32 GB HBM):
  - the output layer: fp32 logits plus the z-loss over the 32,768-token vocabulary for every token of a micro-batch (several GB at `MICRO_TOKENS` 32,768),
  - global attention at 8k context in s3: the 6 global layers build a full 8,192 × 8,192 score table per head.
  `MICRO_TOKENS` applies to every stage, so if only s3 runs out of memory, the smaller value also slows s1 and s2.
- **Held-out vs training across sources:** held-out documents are only deduplicated against their own source, so a page that appears in both DCLM and FineWeb-Edu can be in one source's held-out file and another source's training file. The held-out loss can be slightly optimistic.
- **`supply_report4.txt` ran without the fastText model** (its header says "upper bound"). This no longer matters: the build is finished and `check_build.py` confirmed every stage.
- **`upload_to_drive.ps1 zip`** only searches the top of each drive for `edgellm_code.zip`. Pass `-Zip <path>` to be sure the newest zip is uploaded.

**Code and tooling**
- `requirements.txt` is UTF-16 encoded and includes unrelated packages. There is no clean, minimal requirements file.
- `upload_to_drive.ps1` was checked by reading only (no PowerShell was available to run it).
- `rclone_smoke_test.py` has a bug (`capture_outputs`); it and the OneDrive tools are old experiments.
- **What doesn't exist yet:**
  - an inference / text-generation script,
  - a benchmark evaluation script,
  - export to edge formats (quantization, ONNX, GGUF, TFLite),
  - a chat / instruction fine-tuning stage.

---

## 14. Next steps

1. **Upload** the zip (with `-Zip`), the smoke data and the data to Google Drive (§11.5).
2. **Smoke test** on the TPU (cells 2a–2c). Check the speed per stage, memory (especially s3 at 8k) and checkpoint size. Try `MICRO_TOKENS` 32,768 vs 65,536 and `CHECKPOINTING` 1 vs 0, and keep the fastest setting that doesn't run out of memory.
3. **Full training** in 3–5 sessions. In the first session, check the disk/RAM space and the time of the ~141 GB s1 copy. Watch `runs/main/log.jsonl`: the loss should fall smoothly, the clip rate should stay low, and the held-out loss should fall for every source.
4. **Benchmark evaluation script** for checkpoints: HellaSwag, ARC-E/C, PIQA, WinoGrande, OBQA, CSQA, MMLU (and GSM8K). These are the same benchmarks the data was decontaminated against. Compare with SmolLM-135M.
5. **Inference script:** load `final_ema.pt` and the tokenizer, and generate text.
6. **Fine-tuning** for chat and reasoning, using the reserved special tokens (`<|im_start|>`, `<think>`, tool tokens).
7. **Edge export:** quantization (int8 / int4) and a runtime format for the target devices.
8. **Housekeeping:**
   - verify the Python-Edu licence,
   - write a clean minimal `requirements.txt` (UTF-8),
   - remove the old experiments,
   - delete `F:\edgellm\download_tmp` and `C:\edgellm_tmp`.
9. **Optional data improvements for a next run:**
   - near-duplicate and cross-source dedup,
   - a document-boundary attention mask,
   - finishing DCLM to the full stage 1.

---

## 15. History of decisions

| Version / date | Decision | Why |
|---|---|---|
| config v2 | Stages in whole shards of 2^29 tokens; per-source language rules; Muon on exactly 144 matrices; code cut to 2% | Clean step counts; one global language threshold did not fit all sources |
| v3 | Page-level language check for FinePDFs; s1 = 131 shards (≥100B tokens); Institutional Books replaced by public-domain `pd_books` | Licence; reach 100B tokens |
| v4 | Code from the `jon-tow` Python-Edu mirror (it has text); math = FineMath-3+ only; USGPO dropped | The original datasets had no text or were gated |
| v5 | **Backward fill** (s3 → s2 → s1) | Long documents are scarce |
| v6 | s2/s3 take up to 65,536 tokens per document (was 32,768); open_books share cut, the rest given to FinePDFs | pd_books stage 1 was 2B short; few open books exist |
| v7 | fastText "majority of 5 slices" rule with math and URLs removed; source cleaners added | The old rule dropped 53% of LibreTexts and 41% of Pressbooks, which are English |
| v8–v9 | More cleaners (long-s OCR, web chrome, code drops); Wikipedia list detection by prose share | v8 dropped 25% of normal articles |
| v10 | 16 special tokens (chat, reasoning, tools, reserved); tokenizer retrained | Ready for later fine-tuning without retraining the tokenizer |
| v11 | Model architecture fixed in config; parameter count checked | Single source of truth |
| Dec 2026 | Train on a **Colab TPU v6e-1** (instead of AWS) with data on Google Drive; new `colab/` folder; existing code left unchanged | Cost; reuse the tested code |
| Dec 2026 | **DCLM stopped ~1.6B tokens early**; stage 1 shortened to 126,910 steps automatically | Time; the loader cannot reuse data, so shortening stage 1 keeps the mix exact |
| Dec 2026 | Smoke test cut to ~30 min (150/30/20 steps); XLA compile cache added | Cost |

---

## 16. Troubleshooting

| Problem | Fix |
|---|---|
| `config.py` check is not OK | A plan number was changed inconsistently. Read the problem list it prints |
| Build stops with "data was lost (drive disconnect?)" | Run `scan_zeros.py --tail-gb 2 --unfinished`, fix that source, then restart with `--force` |
| Build says a lock file exists | Another build of that group is running, or the last one crashed: add `--force` |
| `manifest.py make` seems stuck or slow | It prints a line per finished file. At ~37 MB/s, 185 GB takes ~85 min. Re-running continues (don't delete `manifest.json`) |
| Colab: "Resource exhausted" | Lower `MICRO_TOKENS`, or keep `CHECKPOINTING = 1` |
| Colab: "the data in manifest.json is too short for this plan" | Use `S1_STEPS = "max"`. If s2/s3 are short, the data upload is incomplete |
| Colab: "The plan must stay the same for the whole run" | `S1_STEPS` or the data changed after the start. Use the old setting, or a new `RUN_NAME` |
| Colab: "the copy on Drive does not match manifest.json" | Upload the data again (`upload_to_drive.ps1 data`), then `check` |
| Colab session died | Run the same cells again. It resumes from the newest good checkpoint on Drive |
| `train.py`: "the data files changed since this run started" | A data file was changed or re-uploaded. Restore it, or (only if you know why) use `--allow-data-change` |

More Colab troubleshooting is in `colab/README.md`.
