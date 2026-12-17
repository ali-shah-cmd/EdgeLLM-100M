# ----------------------------------------------------------------------------------------------
# File: tools/train_tokenizer.py
# What it is for: trains the tokenizer (32,768-token byte-level BPE) in three steps: "sample"
# collects cleaned text mixed like the training run, "train" learns the tokenizer, "eval" checks
# it. Each step can be resumed.
# How to run: python tools\train_tokenizer.py sample|train|eval (see the docstring below).
# Already done; only needed to retrain.
# ----------------------------------------------------------------------------------------------
"""Train the EdgeLLM tokenizer: byte-level BPE, 32,768 tokens.

Three steps, each resumable and each writing under config.DATA_ROOT (F:\\edgellm):

  sample  Stream every reader, run filters.process() (the same filters as the
          build), and write cleaned text to tok_sample\\<source>.train.jsonl and
          <source>.eval.jsonl. Characters per source follow the run mixture
          (config.run_total), with optional boosts for math and code so the
          tokenizer learns them well. Long documents contribute one window of
          at most --max-doc-chars from the middle, so a few books cannot
          dominate. A source whose files end with a "done" marker is skipped.
  train   Train the BPE on the .train.jsonl files -> tokenizer\\tokenizer.json
  eval    Chars per token per source on the .eval files, exact round-trip,
          special-token ids, comparison with GPT-2 (if tiktoken is installed).

Usage (from C:\\Work\\edgellm, venv active):
    pip install tokenizers datasets fasttext-wheel tiktoken
    python tools\\train_tokenizer.py sample --lid-model model\\language-id\\lid.176.bin
    python tools\\train_tokenizer.py train
    python tools\\train_tokenizer.py eval

Design choices (change here if you disagree):
  * GPT-4-style pre-split, but digits are split ONE per token (helps arithmetic
    in small models); runs of spaces stay together (code indentation).
  * no normalizer: normalize.py already cleaned the text, and the tokenizer
    must round-trip exactly.
  * special tokens <|endoftext|>=0 (document separator), <|pad|>=1,
    <|im_start|>=2, <|im_end|>=3 (reserved for chat fine-tuning).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
import supply_check as SC  # noqa: E402  (sets up sys.path for edgellm_data)
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data import readers as R  # noqa: E402

os.environ.setdefault("HF_HOME", str(Path(C.DATA_ROOT) / "hf_cache"))

SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
DONE = {"__done__": True}


# Folder for the text samples: <root>\tok_sample.
def sample_dir(a) -> Path:
    return Path(a.root) / "tok_sample"


# Folder for the trained tokenizer: <root>\tokenizer.
def tok_dir(a) -> Path:
    return Path(a.root) / "tokenizer"


# ---------------------------------------------------------------- sample


# True if a sample file was finished (its last line is the "__done__" marker).
def is_done(path: Path) -> bool:
    if not path.exists():
        return False
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 200))
        return b'"__done__"' in f.read()


# For a long document, keeps one window of at most `cap` characters from the middle, cut at line
# breaks, so a few long books cannot dominate the sample.
def window(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    start = len(text) // 2 - cap // 2
    end = start + cap
    s = text.rfind("\n", 0, start)
    start = s + 1 if s != -1 and start - s < 5000 else start
    e = text.find("\n", end)
    end = e if e != -1 and e - end < 5000 else end
    return text[start:end]


# Reads options like "math=1.5" into {"math": 1.5}.
def parse_boost(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = float(v)
    return out


# How many characters to sample from each source: follows the run's mix, with the boosts (math
# x1.5, code x2) so the tokenizer learns them well.
def targets(a) -> dict[str, float]:
    """Characters to sample per config source."""
    boost = parse_boost(a.boost)
    w = {s.name: C.run_total(s) * boost.get(s.name, 1.0) for s in C.SOURCES}
    tot = sum(w.values())
    return {k: a.chars * v / tot for k, v in w.items()}


# Streams one dataset, runs each document through the same filters as the build, and writes kept
# text to <name>.train.jsonl (and a small part to <name>.eval.jsonl) until its character target
# is reached. Ends each file with a done marker.
def sample_reader(name: str, target_chars: float, a, counter, lid) -> None:
    rd = R.READERS[name]
    src = SC.CONFIG_SRC[rd.feeds]
    out_dir = sample_dir(a)
    tr_path = out_dir / f"{name}.train.jsonl"
    ev_path = out_dir / f"{name}.eval.jsonl"
    if is_done(tr_path) and is_done(ev_path):
        print(f"  {name}: done already, skipped")
        return
    cfg, rows = SC.open_stream(rd, a)
    if rows is None:
        print(f"  {name}: stream failed, skipped (re-run later)")
        return
    rng = random.Random(a.seed)
    got = n = kept = 0
    t0 = time.time()
    use_lid = lid if src.lang.kind == "fasttext" else None
    if src.lang.kind == "fasttext" and use_lid is None:
        raise SystemExit("--lid-model is required (books and papers use the fastText rule)")
    with open(tr_path, "w", encoding="utf-8") as tr, open(ev_path, "w", encoding="utf-8") as ev:
        try:
            for doc in SC.iter_docs(rows, rd):
                n += 1
                try:
                    res = F.process(src, doc, counter, text_field=rd.text_field, lid=use_lid,
                                    min_int_score=None)
                except Exception:
                    continue
                if not res.keep:
                    continue
                text = window(res.text, a.max_doc_chars)
                kept += 1
                line = json.dumps({"text": text, "src": src.name}, ensure_ascii=False) + "\n"
                if rng.random() < a.eval_share:
                    ev.write(line)
                else:
                    tr.write(line)
                    got += len(text)
                if kept % 2000 == 0:
                    rate = got / max(1e-9, time.time() - t0) / 1e6
                    print(f"    {name}: {n:,} rows, {kept:,} kept, {got / 1e6:,.0f} of "
                          f"{target_chars / 1e6:,.0f}M chars ({rate:.1f}M chars/s)", flush=True)
                if got >= target_chars:
                    break
        except Exception as e:  # dropped connection: keep what we have, not marked done
            print(f"  {name}: stream stopped ({type(e).__name__}: {e}); re-run to redo this reader")
            return
        tr.write(json.dumps(DONE) + "\n")
        ev.write(json.dumps(DONE) + "\n")
    short = "" if got >= target_chars else "  (dataset ran out before the target)"
    print(f"  {name}: {got / 1e6:,.1f}M chars from {kept:,} docs, config {cfg!r}{short}")


# Step 1: samples text from every dataset (skips the ones already done).
def cmd_sample(a) -> None:
    sample_dir(a).mkdir(parents=True, exist_ok=True)
    counter = F.TokenCounter(proxy_only=True)  # lengths only decide the min_len cut here
    lid = F.LanguageID.load(a.lid_model) if a.lid_model else None
    tgt = targets(a)
    for src in C.SOURCES:
        names = [n for n, r in R.READERS.items() if r.feeds == src.name and r.counts]
        if a.only:
            names = [n for n in names if n in a.only]
        for name in names:
            per = tgt[src.name] / len([n for n, r in R.READERS.items() if r.feeds == src.name and r.counts])
            print(f"\nsampling {name} ({src.name}): target {per / 1e6:,.0f}M chars", flush=True)
            sample_reader(name, per, a, counter, lid)


# ---------------------------------------------------------------- train


# Reads the text of every line of the given .jsonl files.
def iter_jsonl(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if "text" in d:
                    yield d


# Step 2: trains the byte-level BPE tokenizer on the samples (digits split one per token, the 16
# special tokens at ids 0-15) and saves tokenizer.json and meta.json.
def cmd_train(a) -> None:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    paths = sorted(sample_dir(a).glob("*.train.jsonl"))
    if not paths:
        raise SystemExit(f"no samples in {sample_dir(a)}: run the sample step first")
    not_done = [p.name for p in paths if not is_done(p)]
    if not_done and not a.allow_partial:
        raise SystemExit(f"unfinished samples {not_done}: re-run sample, or pass --allow-partial")
    total = sum(p.stat().st_size for p in paths)
    print(f"training on {len(paths)} files, {total / 1e9:.2f} GB")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=C.VOCAB_SIZE, min_frequency=2, show_progress=True,
        special_tokens=list(C.SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    t0 = time.time()
    tok.train_from_iterator((d["text"] for d in iter_jsonl(paths)), trainer=trainer)
    out = tok_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    meta = {"vocab_size": tok.get_vocab_size(), "special_tokens": list(C.SPECIAL_TOKENS),
            "split_pattern": SPLIT_PATTERN, "sample_files": [p.name for p in paths],
            "sample_bytes": total, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"saved {out / 'tokenizer.json'}: vocab {tok.get_vocab_size():,} in {meta['minutes']} min")


# ---------------------------------------------------------------- eval


# Step 3: checks the tokenizer: vocabulary size, special-token ids, exact round-trip of text,
# characters per token per source, and a comparison with GPT-2.
def cmd_eval(a) -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_dir(a) / "tokenizer.json"))
    problems = []
    if tok.get_vocab_size() != C.VOCAB_SIZE:
        problems.append(f"vocab size {tok.get_vocab_size()} != {C.VOCAB_SIZE}")
    for i, s in enumerate(C.SPECIAL_TOKENS):
        if tok.token_to_id(s) != i:
            problems.append(f"special token {s} has id {tok.token_to_id(s)}, expected {i}")
    if tok.encode("a<|endoftext|>b", add_special_tokens=False).ids.count(0) != 1:
        problems.append("<|endoftext|> in text is not encoded as id 0")
    try:
        import tiktoken
        gpt2 = tiktoken.get_encoding("gpt2")
    except ImportError:
        gpt2 = None
    per_src: dict[str, list[int]] = {}
    bad_rt = 0
    for d in iter_jsonl(sorted(sample_dir(a).glob("*.eval.jsonl"))):
        text = d["text"][:a.eval_chars]
        ids = tok.encode(text, add_special_tokens=False).ids
        if tok.decode(ids, skip_special_tokens=False) != text:
            bad_rt += 1
        g = len(gpt2.encode(text, disallowed_special=())) if gpt2 else 0
        acc = per_src.setdefault(d["src"], [0, 0, 0, 0])
        acc[0] += len(text)
        acc[1] += len(ids)
        acc[2] += g
        acc[3] += 1
    print(f"{'source':<14}{'docs':>7}{'chars/tok':>11}{'gpt2 c/t':>10}")
    for s, (ch, n, g, k) in sorted(per_src.items()):
        print(f"{s:<14}{k:>7}{ch / max(n, 1):>11.2f}" + (f"{ch / max(g, 1):>10.2f}" if gpt2 else ""))
    ch = sum(v[0] for v in per_src.values())
    n = sum(v[1] for v in per_src.values())
    print(f"{'ALL':<14}{sum(v[3] for v in per_src.values()):>7}{ch / max(n, 1):>11.2f}")
    if bad_rt:
        problems.append(f"{bad_rt} eval documents do not round-trip exactly")
    sample_code = "def f(x):\n    if x > 10:\n        return x * 2\n\treturn 12345\n"
    print("\ncode example:", [tok.id_to_token(i) for i in tok.encode(sample_code).ids])
    print("CHECK:", "OK" if not problems else "\n  " + "\n  ".join(problems))
    if C.CHARS_PER_TOKEN and n:
        print(f"\nproxy in config: {C.CHARS_PER_TOKEN} chars/token; measured overall {ch / n:.2f}. "
              f"Next: set TOKENIZER_FINAL = True and re-run supply_check.py --refresh.")


# ---------------------------------------------------------------- main


# Reads the options and runs the chosen step (sample, train or eval).
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("sample", "train", "eval"))
    ap.add_argument("--root", default=C.DATA_ROOT, help="data root (default config.DATA_ROOT)")
    ap.add_argument("--chars", type=float, default=1.2e9, help="total characters to sample")
    ap.add_argument("--boost", action="append", default=["math=1.5", "code=2"], metavar="SOURCE=X")
    ap.add_argument("--max-doc-chars", type=int, default=40_000)
    ap.add_argument("--eval-share", type=float, default=0.03)
    ap.add_argument("--eval-chars", type=int, default=20_000, help="chars per eval doc")
    ap.add_argument("--only", nargs="*", help="sample only these readers")
    ap.add_argument("--lid-model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=1000)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    {"sample": cmd_sample, "train": cmd_train, "eval": cmd_eval}[a.step](a)
    sys.stdout.flush()
    os._exit(0)  # streaming leaves background threads running


if __name__ == "__main__":
    main()
