# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/decontam.py
# What it is for: finds benchmark text (test questions) inside training documents, so it can be
# removed and benchmark scores stay honest. Works on token ids: every 20-token window gets a
# hash, and hashes are looked up in the benchmark set.
# Used by: build.py (checking documents) and build_decontam.py (making the benchmark set).
# ----------------------------------------------------------------------------------------------
"""Benchmark decontamination on token ids.

A training document is dropped when it shares any WINDOW-token sequence
(20 tokens, about 15 words) with a benchmark question or answer. Working on
token ids (which the build has anyway) instead of words keeps this cheap
enough for ~100B tokens: one vectorized rolling hash per document, a bitmap
lookup, and an exact set check only for the rare bitmap hits.

The benchmark side is built once by tools/build_decontam.py and saved as a
sorted uint64 array (decontam.npy). Benchmark text goes through the same
normalize() and tokenizer as training text; its first token is skipped,
because a leading word tokenizes differently with and without a space before it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WINDOW = 20
_P = np.uint64(1_000_003)
_BITMAP_BITS = 27  # 2**27 bits = 16 MB (one copy per worker process)


# Makes one number (hash) for every 20-token stretch of a token list. Same tokens give the same
# number.
def window_hashes(ids, window: int = WINDOW) -> np.ndarray:
    """64-bit polynomial hash of every `window`-long slice of ids (wraps mod 2**64)."""
    a = np.asarray(ids, dtype=np.uint64)
    m = len(a) - window + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(window):
            h = h * _P + a[j:j + m] + np.uint64(1)
    # final mix so nearby hashes spread over the bitmap
    h ^= h >> np.uint64(29)
    with np.errstate(over="ignore"):
        h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    return h


# Holds the benchmark hashes and answers "does this document contain benchmark text, and where?"
# quickly.
class Decontaminator:
    # Stores the benchmark hashes sorted, and builds a small bitmap for a fast first check.
    def __init__(self, bench_hashes: np.ndarray, bitmap_bits: int = _BITMAP_BITS):
        self.bits = bitmap_bits
        self.hashes = np.unique(np.asarray(bench_hashes, dtype=np.uint64))
        self._bitmap = np.zeros(1 << (self.bits - 3), dtype=np.uint8)
        idx = self.hashes >> np.uint64(64 - self.bits)
        np.bitwise_or.at(self._bitmap, (idx >> np.uint64(3)).astype(np.int64),
                         (np.uint8(1) << (idx & np.uint64(7)).astype(np.uint8)))

    # Number of benchmark hashes held.
    def __len__(self) -> int:
        return len(self.hashes)

    # Loads the benchmark hash set from a .npy file.
    @classmethod
    def load(cls, path: str | Path) -> "Decontaminator":
        return cls(np.load(path))

    # Saves the benchmark hash set to a .npy file.
    def save(self, path: str | Path) -> None:
        np.save(path, self.hashes)

    # Returns the positions in a document where a 20-token window matches benchmark text (empty
    # if none).
    def matches(self, ids) -> np.ndarray:
        """Start positions (token index) of every window that is in a benchmark."""
        h = window_hashes(ids)
        if not len(h):
            return np.empty(0, dtype=np.int64)
        idx = h >> np.uint64(64 - self.bits)
        hit = (self._bitmap[(idx >> np.uint64(3)).astype(np.int64)] >> (idx & np.uint64(7)).astype(np.uint8)) & 1
        where = np.flatnonzero(hit)
        if not len(where):
            return where
        cand = h[where]  # exact check: binary search in the sorted array
        pos = np.searchsorted(self.hashes, cand)
        pos[pos == len(self.hashes)] = 0
        return where[self.hashes[pos] == cand]

    # True if the document contains any benchmark text.
    def contaminated(self, ids) -> bool:
        return len(self.matches(ids)) > 0


# Cuts the matching parts (plus 256 tokens on each side) out of a long document and returns the
# remaining pieces that are still long enough (512+ tokens).
def cut_matches(ids, positions, margin: int = 256, min_segment: int = 512) -> list:
    """Remove every matched window plus `margin` tokens on each side; return the
    remaining pieces that are at least min_segment tokens long."""
    n = len(ids)
    spans = sorted((max(0, int(p) - margin), min(n, int(p) + WINDOW + margin)) for p in positions)
    out, start = [], 0
    for a, b in spans:
        if a > start and a - start >= min_segment:
            out.append(ids[start:a])
        start = max(start, b)
    if n - start >= min_segment:
        out.append(ids[start:n])
    return out


MIN_WORD_TOKENS = 12  # a benchmark window counts only if this many of its 20 tokens are words


# Marks which tokens are real words (at least 2 letters). Used to skip benchmark windows made
# only of numbers or punctuation, which match ordinary text everywhere.
def word_token_mask(tokenizer, vocab_size: int) -> np.ndarray:
    """True for tokens that hold at least 2 letters (words, word pieces). Digits,
    punctuation and spaces are False: windows made of them ("1, 2, 3, 4, ...")
    match ordinary text everywhere and say nothing about contamination."""
    mask = np.zeros(vocab_size, dtype=bool)
    for i in range(vocab_size):
        t = tokenizer.decode([i]) if hasattr(tokenizer, "decode") else ""
        mask[i] = sum(c.isalpha() for c in t) >= 2
    return mask


# Turns benchmark texts into window hashes, after cleaning and tokenizing them exactly like
# training text.
def benchmark_hashes(texts, tokenizer, normalize, word_mask: np.ndarray | None = None) -> np.ndarray:
    """Window hashes of benchmark strings (normalized and tokenized like training text).
    With word_mask, windows with fewer than MIN_WORD_TOKENS word tokens are skipped."""
    out = []
    encs = tokenizer.encode_batch([normalize(t) for t in texts], add_special_tokens=False)
    for enc in encs:
        ids = enc.ids[1:]  # first token depends on the text before it
        if len(ids) < WINDOW:
            continue
        h = window_hashes(ids)
        if word_mask is not None:
            words = np.convolve(word_mask[np.asarray(ids)].astype(np.int32), np.ones(WINDOW, dtype=np.int32),
                                mode="valid")
            h = h[words >= MIN_WORD_TOKENS]
        out.append(h)
    return np.concatenate(out) if out else np.empty(0, dtype=np.uint64)
