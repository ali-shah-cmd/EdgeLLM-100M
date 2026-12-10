"""Single source of truth for the EdgeLLM data plan.

Everything the pipeline needs to know about stages, mixture shares, length
limits, language rules and optimizer scope lives here. Run
`python -m edgellm_data.config` to print the plan and verify that the numbers
are internally consistent.

Changes in v2:
  1. Shards are 2**29 tokens and stages are counted in whole shards, so every
     shard holds a whole number of rows at 2k/4k/8k and a whole number of steps.
  2. Language filtering is a per-source rule, not a global 0.90.
  3. Token lengths come from a chars/4.2 proxy until the tokenizer is final.
  4. Muon scope is fixed to the 144 q/k/v/o/up/down matrices.
  5. Code share cut to 2% (Python-Edu has only blob ids, no text); the freed
     points go to FineWeb-Edu.

Changes in v3:
  1. FinePDFs-Edu language rule checks page-level labels as well as the
     whole-document label.
  2. Training constants added (PLE table LR multiplier, clip, z-loss, warmup, EMA).
  3. Stage 1 is 131 shards so the run reaches at least 100B tokens.
  4. `chunkable` renamed `s1_cap_exempt`: every long document is cut into rows;
     the flag only exempts a source from the stage-1 length cap.
  5. Institutional Books (non-commercial licence) replaced by `pd_books`
     (Common Pile public-domain books). PROVISIONAL: same shares until the
     supply check decides the final split.

Changes in v4 (after the second peek report):
  1. code: use the jon-tow Python-Edu mirror (text is in `content`); keep
     int_score >= CODE_MIN_INT_SCORE; strip the leading <reponame> line.
  2. math: FineMath-3+ only; Nemotron-CC-Math is gated and dropped.
  3. pd_books and open_books notes updated with the real metadata fields.
  4. usgpo is not used: the sample was a templated congressional bill.

Changes in v5:
  1. Pool rule decided (was the TODO(router)): BACKWARD FILL. Long documents
     are scarce, so stage 3 is filled first, then stage 2, then stage 1. See
     "pool rule" below: FILL_ORDER, eligible_stages(), usable_tokens().
  2. code: the prefix strip handles every start seen in the peek reports: no
     tag, "<filename>path", "<reponame>owner/repo" (tags may also chain with
     "<gh_stars>"). The function is strip_code_prefix in code_prefix.py.
  3. check() now also verifies the pool rule on example document lengths.
"""
from __future__ import annotations

from dataclasses import dataclass

B = 1_000_000_000

# ---------------------------------------------------------------- shards
SHARD_TOKENS = 2**29  # 536,870,912 tokens = exactly 1 GiB as uint16
BATCH_TOKENS = 524_288  # global batch in every stage (256x2k, 128x4k, 64x8k)
STEPS_PER_SHARD = SHARD_TOKENS // BATCH_TOKENS  # 1,024

# ---------------------------------------------------------------- stages


@dataclass(frozen=True)
class Stage:
    name: str
    seq_len: int
    shards: int  # stage size in whole shards
    max_doc_len: int | None  # stage cap for sources that are NOT s1_cap_exempt
    max_take_per_doc: int | None  # at most this many tokens used from one document

    @property
    def tokens(self) -> int:
        return self.shards * SHARD_TOKENS

    @property
    def rows_per_shard(self) -> int:
        return SHARD_TOKENS // self.seq_len


STAGES: dict[str, Stage] = {
    "s1": Stage("s1", 2048, 131, max_doc_len=4096, max_take_per_doc=None),
    "s2": Stage("s2", 4096, 28, max_doc_len=None, max_take_per_doc=32_768),
    "s3": Stage("s3", 8192, 28, max_doc_len=None, max_take_per_doc=32_768),
}
STAGE_ORDER = ["s1", "s2", "s3"]
LR_DECAY_TOKENS = 10 * B  # linear decay to ~0 over the last ~10B tokens (inside s3)

# ---------------------------------------------------------------- token proxy
# The tokenizer is not final yet. Until TOKENIZER_FINAL is True, every length
# check (supply check, min_len, max_doc_len) uses chars / CHARS_PER_TOKEN.
# The proxy is meant for English prose only: peek samples gave about 4.3
# chars/token on FineWeb-Edu (GPT-2 count) but about 2.0 on one FineMath page,
# so do not use it for math or code quotas.
# Re-run the supply check with the real tokenizer once it exists.
TOKENIZER_FINAL = False
CHARS_PER_TOKEN = 4.2


def est_tokens(n_chars: int) -> int:
    """Token estimate from character count (proxy until the tokenizer is final)."""
    return int(n_chars / CHARS_PER_TOKEN)


# ---------------------------------------------------------------- language rules


@dataclass(frozen=True)
class LangRule:
    kind: str  # "column" | "pages" | "fasttext" | "none"
    column: str | None = None  # column holding the document language label
    label: str | None = None  # required label value, e.g. "en" or "eng_Latn"
    score_column: str | None = None  # column holding the document-level confidence
    min_score: float = 0.90
    # kind="pages" only: a column holding one label per page. Of the labeled
    # pages (ignoring "unknown"), at least min_page_share must equal `label`.
    pages_column: str | None = None
    min_page_share: float = 0.90


LANG_COLUMN_EN = LangRule("column", "language", "en", "language_score", 0.90)
LANG_NONE = LangRule("none")  # trusted as English already
LANG_FASTTEXT = LangRule("fasttext", min_score=0.90)  # run our own fastText, keep en >= 0.90

# ---------------------------------------------------------------- sources
# share = percent of the stage's tokens. min_len = minimum document length in
# tokens, per stage. long_required = the source must supply documents of at
# least the stage's min length (counted in the long-document supply check).
# Documents longer than the stage's row length are cut into consecutive rows
# (with document ids) for every source. s1_cap_exempt only controls the
# stage-1 max_doc_len cap: web sources keep it (longer documents are left for
# stages 2-3); books, PDFs, papers and Wikipedia are exempt. A document is
# assigned to ONE stage pool only, so no document appears in two stages.
# Which stage a document goes to is the "pool rule" (backward fill, see the
# section of that name below). min_len is checked on the whole document.
SHORT_MIN = (200, 200, 200)
LONG_MIN = (300, 2048, 4096)
CODE_MIN_INT_SCORE = 4  # Python-Edu is int_score >= 4; fall back to 3 if supply is short


@dataclass(frozen=True)
class Source:
    name: str
    share: tuple[float, float, float]  # percent in s1, s2, s3
    min_len: tuple[int, int, int]
    long_required: bool
    s1_cap_exempt: bool
    lang: LangRule
    note: str = ""


SOURCES: list[Source] = [
    Source("dclm", (40, 25, 17), LONG_MIN, True, False, LANG_COLUMN_EN,
           "DCLM-baseline (parquet copy); use fasttext_score column; strip site boilerplate"),
    Source("fineweb_edu", (28, 17, 12), LONG_MIN, True, False, LANG_COLUMN_EN,
           "FineWeb-Edu already contains only int_score>=3, so the score filter is a "
           "safety check, not a real cut; use sample-100BT or the full config"),
    Source("cosmopedia", (8, 5, 7), SHORT_MIN, False, False, LANG_NONE,
           "Cosmopedia v2, cap ~7% of run; strip leading space; never use the prompt column"),
    Source("finepdfs_edu", (6, 25, 30), LONG_MIN, True, True,
           LangRule("pages", "full_doc_lid", "eng_Latn", "full_doc_lid_score", 0.90,
                    pages_column="per_page_languages", min_page_share=0.90),
           "FinePDFs-Edu; `language` is unreliable. Require full_doc_lid and >=90% of "
           "labeled pages eng_Latn. No OCR score column in this dataset: use extractor "
           "(rolmOCR = OCR) and our own noise filters; check is_truncated"),
    Source("pd_books", (3, 10, 14), LONG_MIN, True, True, LANG_FASTTEXT,
           "PROVISIONAL, replaces Institutional Books (non-commercial licence). Common "
           "Pile pre_1929_books_filtered + library_of_congress: public domain, mostly "
           "pre-1929. metadata has year and language (use year to prefer later books once "
           "the supply check shows the spread). LoC text has long blank runs and OCR junk "
           "on cover pages. Dedup against gutenberg (same works can appear in both)"),
    Source("gutenberg", (0.5, 1.5, 2.5), LONG_MIN, True, True, LANG_FASTTEXT,
           "Project Gutenberg, reduced; strip Etext header/footer; drop all-caps texts; "
           "metadata.language exists (check its format before using it instead of fastText)"),
    Source("open_books", (1.5, 3.5, 3.5), LONG_MIN, True, True, LANG_FASTTEXT,
           "DOAB (group by metadata.book_id, order by section_idx) / Pressbooks and "
           "LibreTexts (group by metadata.book_url; LibreTexts pages are short and start "
           "with menu boilerplate); shortfall falls back to gutenberg, then finepdfs_edu"),
    Source("math", (5, 4, 5), SHORT_MIN, False, False, LANG_NONE,
           "FineMath-3+ only (Nemotron-CC-Math is gated and dropped). fastText and the "
           "language_score column are unreliable on math pages: no language cut"),
    Source("code", (2, 2, 2), SHORT_MIN, False, False, LANG_NONE,
           "Python files from the jon-tow/starcoderdata-python-edu mirror: text is in "
           "`content`; strip the leading metadata tag line with strip_code_prefix "
           "(code_prefix.py): rows start with no tag, `<filename>path` or "
           "`<reponame>owner/repo`; keep int_score >= CODE_MIN_INT_SCORE. Mirror "
           "licence is unverified: check before any release"),
    Source("wikipedia", (3, 3, 3), SHORT_MIN, False, True, LANG_NONE,
           "English Wikipedia; drop stubs, lists, disambiguation"),
    Source("papers", (3, 4, 4), LONG_MIN, True, True, LANG_FASTTEXT,
           "peS2o / Common Pile science papers; balance metadata.s2fieldsofstudy"),
]

HELD_OUT_TOKENS_PER_SOURCE = 20_000_000
VOCAB_SIZE = 32_768

# ---------------------------------------------------------------- optimizer scope
N_LAYERS = 24
MUON_MATRIX_NAMES = ("q", "k", "v", "o", "up", "down")  # Q, K, V separate matrices
MUON_MATRIX_COUNT = N_LAYERS * len(MUON_MATRIX_NAMES)  # 144
# Everything else (embeddings, PLE table, PLE adapters and projection, context
# projection, value-residual params, norms, gates) is trained with AdamW.
MUON_LR = 7e-4  # raise to 1e-3 only if stable
MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
MUON_UPDATE_SCALE = 0.2  # update scaled by 0.2 * sqrt(max(rows, cols))
ADAMW_LR = 7e-4
ADAMW_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1  # matrices only
PLE_NORM_GAMMA_INIT = 0.1  # init of each PLE output RMSNorm gamma; fp32, no weight decay
PLE_TABLE_LR_MULT = 2.0  # PLE table: AdamW at 2x ADAMW_LR, no weight decay
GRAD_CLIP = 1.0  # log the clip rate
Z_LOSS = 1e-4
WARMUP_STEPS = 1000  # plan says 500-1,000
EMA_DECAY = 0.999  # applied during the LR decay only; evaluate raw vs EMA


# ---------------------------------------------------------------- derived
def stage_index(stage: str) -> int:
    return STAGE_ORDER.index(stage)


def source_tokens(src: Source, stage: str) -> float:
    return STAGES[stage].tokens * src.share[stage_index(stage)] / 100.0


def run_total(src: Source) -> float:
    return sum(source_tokens(src, s) for s in STAGE_ORDER)


def total_tokens() -> int:
    return sum(st.tokens for st in STAGES.values())


def long_doc_need(stage: str) -> float:
    """Tokens that must come from documents at or above the stage's min length."""
    return sum(source_tokens(s, stage) for s in SOURCES if s.long_required)


def total_steps() -> int:
    return total_tokens() // BATCH_TOKENS


def decay_shards() -> float:
    return LR_DECAY_TOKENS / SHARD_TOKENS


# ---------------------------------------------------------------- pool rule
# Long documents are the scarce resource, so stages are filled BACKWARD:
#   stage 3 first (needs documents of 4,096+ tokens), then stage 2 (2,048+),
#   then stage 1 (everything that is left).
#
# FILL_ORDER is that order. eligible_stages() says which stages a document of
# a given length may go to, already sorted in fill order, so the first stage in
# the list that still has room for the source is the one the document uses.
#
# How the supply check and the router use it (one source at a time):
#   1. long_required sources (backward fill):
#      a. s3 takes from documents eligible for s3, up to its token need.
#      b. s2 takes from its eligible documents that s3 did not use, the
#         2,048-4,095 band first and leftover 4,096+ documents after.
#      c. s1 takes the rest of what it is eligible for.
#      If a stage cannot reach its need, that is a SHORTFALL: the supply check
#      reports it and we decide the fallback then. Nothing is filled silently.
#   2. other sources (short documents, no scarcity): documents are split across
#      stages in proportion to the source's token need per stage.
#   3. Which document goes where is decided by a hash of the document id
#      against the fraction for that (source, length band), so the choice does
#      not depend on stream order and the same document always lands in the
#      same stage.
# Tokens counted from one document are usable_tokens(): s2 and s3 take at most
# max_take_per_doc (32,768) from it; the rest of a very long book is unused.
FILL_ORDER = ("s3", "s2", "s1")


def eligible_stages(src: Source, doc_tokens: int) -> list[str]:
    """Stages a document may go to, in fill order (s3 first).

    A stage is allowed when the document meets the source's min_len for that
    stage, and (stage 1 only) it is not longer than the stage-1 cap unless the
    source is s1_cap_exempt.
    """
    out: list[str] = []
    for name in FILL_ORDER:
        if doc_tokens < src.min_len[stage_index(name)]:
            continue
        cap = STAGES[name].max_doc_len
        if cap is not None and doc_tokens > cap and not src.s1_cap_exempt:
            continue
        out.append(name)
    return out


def usable_tokens(stage: str, doc_tokens: int) -> int:
    """Tokens a stage can take from one document of doc_tokens tokens."""
    cap = STAGES[stage].max_take_per_doc
    return doc_tokens if cap is None else min(doc_tokens, cap)


def _check_pool_rule() -> list[str]:
    """Example lengths that pin the pool rule down (used by check())."""
    by_name = {s.name: s for s in SOURCES}
    web, book = by_name["dclm"], by_name["pd_books"]
    short = by_name["cosmopedia"]
    cases = [
        (web, 250, []),
        (web, 1_000, ["s1"]),
        (web, 3_000, ["s2", "s1"]),
        (web, 5_000, ["s3", "s2"]),  # web keeps the stage-1 cap
        (book, 1_000, ["s1"]),
        (book, 3_000, ["s2", "s1"]),
        (book, 5_000, ["s3", "s2", "s1"]),  # books are cap exempt
        (book, 400_000, ["s3", "s2", "s1"]),
        (short, 250, ["s3", "s2", "s1"]),
        (short, 5_000, ["s3", "s2"]),
    ]
    problems = []
    for src, n, want in cases:
        got = eligible_stages(src, n)
        if got != want:
            problems.append(f"pool rule: {src.name} at {n} tokens gave {got}, expected {want}")
    if usable_tokens("s3", 400_000) != 32_768 or usable_tokens("s1", 400_000) != 400_000:
        problems.append("pool rule: usable_tokens does not follow max_take_per_doc")
    return problems


def check() -> list[str]:
    """Return a list of problems (empty list = consistent)."""
    problems: list[str] = []
    for i, st in enumerate(STAGE_ORDER):
        total = sum(s.share[i] for s in SOURCES)
        if abs(total - 100.0) > 1e-9:
            problems.append(f"{st}: shares sum to {total}, expected 100")
    if SHARD_TOKENS % BATCH_TOKENS:
        problems.append("SHARD_TOKENS is not a whole number of steps")
    for name, st in STAGES.items():
        if SHARD_TOKENS % st.seq_len:
            problems.append(f"{name}: shard is not a whole number of {st.seq_len}-token rows")
        if BATCH_TOKENS % st.seq_len:
            problems.append(f"{name}: batch is not a whole number of rows")
    if not (100 * B <= total_tokens() <= 100.5 * B):
        problems.append(f"total tokens {total_tokens() / B:.2f}B is outside 100B to 100.5B")
    if decay_shards() > STAGES["s3"].shards:
        problems.append("LR decay is longer than stage 3")
    if MUON_MATRIX_COUNT != 144:
        problems.append(f"Muon matrix count {MUON_MATRIX_COUNT} != 144")
    for s in SOURCES:
        if s.long_required and s.min_len != LONG_MIN:
            problems.append(f"{s.name}: long source with non-standard min_len {s.min_len}")
        if s.name in ("dclm", "fineweb_edu") and s.s1_cap_exempt:
            problems.append(f"{s.name}: web sources must keep the stage-1 cap")
        if s.lang.kind == "pages" and not (s.lang.column and s.lang.pages_column and s.lang.label):
            problems.append(f"{s.name}: a 'pages' language rule needs column, pages_column and label")
    if tuple(FILL_ORDER) != tuple(reversed(STAGE_ORDER)):
        problems.append("FILL_ORDER must be STAGE_ORDER reversed (stage 3 first)")
    problems.extend(_check_pool_rule())
    return problems


def _print() -> None:
    print(f"shard = {SHARD_TOKENS:,} tokens, {STEPS_PER_SHARD} steps, "
          f"tokenizer final: {TOKENIZER_FINAL} (proxy {CHARS_PER_TOKEN} chars/token)\n")
    for st in STAGES.values():
        print(f"{st.name}: {st.shards} shards, {st.tokens / B:.3f}B tokens, "
              f"{st.rows_per_shard:,} rows/shard at {st.seq_len}")
    print()
    print(f"{'source':<14}" + "".join(f"{s + ' %':>9}" for s in STAGE_ORDER)
          + f"{'run B':>9}  long s1cap-exempt")
    for s in SOURCES:
        print(f"{s.name:<14}" + "".join(f"{x:>9.2f}" for x in s.share)
              + f"{run_total(s) / B:>9.2f}  {'yes' if s.long_required else '   '}  "
              f"{'yes' if s.s1_cap_exempt else ''}")
    print()
    for st in ("s2", "s3"):
        print(f"{st}: long-document tokens needed = {long_doc_need(st) / B:.2f}B")
    print(f"total tokens = {total_tokens() / B:.3f}B, total steps = {total_steps():,}")
    print(f"LR decay covers the last {decay_shards():.1f} shards of s3")
    print(f"Muon matrices = {MUON_MATRIX_COUNT}")
    print(f"\nPool rule: fill order {' -> '.join(FILL_ORDER)}; stages a document may go to:")
    by_name = {s.name: s for s in SOURCES}
    for n in (1_000, 3_000, 5_000):
        print(f"  {n:>6} tokens: web {eligible_stages(by_name['dclm'], n)}, "
              f"books {eligible_stages(by_name['pd_books'], n)}")
    probs = check()
    print("\nCHECK:", "OK" if not probs else "\n  " + "\n  ".join(probs))


if __name__ == "__main__":
    _print()