# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/filters.py
# What it is for: the keep-or-drop decision for one document, the same for the supply check and
# the real build: quality score, language, cleaning, length. It also wraps the fastText language
# model and makes the hash used to find duplicates.
# Used by: build.py, supply_check.py, train_tokenizer.py, lid_diagnose.py.
# ----------------------------------------------------------------------------------------------
"""Per-document filters shared by the supply check and the real build.

One entry point, process(), takes a raw dataset row for one config source and
says keep or drop (with a reason). For a kept row it also returns the cleaned
text, its token count and the stages the document may go to. The supply check
and the real build must call this same function, so the supply numbers match
what the build will produce.

Order inside process() (cheap checks first, normalization only for survivors):
  1. the text column exists and is not blank
  2. quality columns (int_score rules)
  3. language from dataset columns (LangRule kinds "column" and "pages")
  4. source-specific cleaning (cleaners.pre_clean), normalize(), then
     cleaners.post_clean (unwrapping, OCR-noise and all-caps drops)
  5. fastText language rule (LangRule kind "fasttext"; needs the cleaned text)
  6. length: token count, and at least one eligible stage (config.eligible_stages)
Steps 1-4 are prepare(), which tools/lid_diagnose.py also uses.

NOT here (in the build instead): exact dedup (doc_hash below), cross-source
dedup of gutenberg vs pd_books. Still open: DCLM boilerplate/score threshold,
OCR noise for FinePDFs, LibreTexts menus.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from . import cleaners
from . import config as C
from .code_prefix import strip_code_prefix
from .normalize import normalize

MISSING = object()


# Reads a value from a nested dataset row by a dotted name like "metadata.year". Returns MISSING
# if it is not there.
def get_path(row: dict, path: str):
    """Look up 'a.b' in nested dicts; return MISSING when absent."""
    cur = row
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return MISSING
        cur = cur[part]
    return cur


# ---------------------------------------------------------------- results


# The answer for one document: keep or not, the drop reason, the cleaned text, its token count
# and the stages it may go to.
@dataclass(frozen=True)
class Result:
    keep: bool
    reason: str = ""  # "" when kept, else a short code (see REASONS)
    text: str = ""  # cleaned text (only for kept rows)
    tokens: int = 0
    stages: tuple[str, ...] = ()  # eligible stages in fill order (s3 first)


REASONS = (
    "no_text", "quality", "quality_missing",
    "lang_missing", "lang_label", "lang_score", "lang_score_missing",
    "lang_pages", "lang_pages_none", "lang_fasttext",
    "wiki_list", "wiki_disambig", "all_caps", "ocr_noise", "long_s", "truncated",
    "code_autogen", "code_longlines", "code_data",
    "empty", "too_short",
)


# Small helper: makes a "drop" Result with the given reason.
def _drop(reason: str) -> Result:
    return Result(False, reason)


# ---------------------------------------------------------------- token counts


# Counts tokens for the length checks. With the final tokenizer (now) it uses the real
# tokenizer; earlier it used rough estimates.
class TokenCounter:
    """Token counts for the length checks.

    English prose: chars / CHARS_PER_TOKEN (the proxy from config).
    Math and code: GPT-2 BPE through tiktoken, because the proxy is wrong for
    them (about 2.0 chars/token on a FineMath page). proxy_only=True skips
    tiktoken (used by the tests, which must not need a download).
    When config.TOKENIZER_FINAL is True, every source is counted exactly with
    the trained tokenizer at config.TOKENIZER_PATH.
    """

    EXACT_SOURCES = ("math", "code")

    # Loads the real tokenizer (or GPT-2's, or nothing for the rough estimate), depending on the
    # settings in config.py.
    def __init__(self, proxy_only: bool = False):
        self._enc = None
        self._final = None
        if C.TOKENIZER_FINAL and not proxy_only:
            from tokenizers import Tokenizer  # pip install tokenizers

            self._final = Tokenizer.from_file(str(C.TOKENIZER_PATH))
            return
        if not proxy_only:
            try:
                import tiktoken
            except ImportError as e:
                raise ImportError(
                    "tiktoken is needed for math/code token counts: pip install tiktoken "
                    "(or use TokenCounter(proxy_only=True) for a rough count)") from e
            self._enc = tiktoken.get_encoding("gpt2")

    # Returns the number of tokens in a text.
    def count(self, text: str, source_name: str) -> int:
        if self._final is not None:
            return len(self._final.encode(text, add_special_tokens=False).ids)
        if self._enc is not None and source_name in self.EXACT_SOURCES:
            return len(self._enc.encode(text, disallowed_special=()))
        return C.est_tokens(len(text))


# ---------------------------------------------------------------- fastText language id


# Wrapper around the fastText language model (lid.176.bin). Checks several slices of a long text
# so a book's front pages alone do not decide its language.
class LanguageID:
    """Wraps a fastText language-id model (lid.176.bin or lid.176.ftz).

    The text is cut into 1,000-character slices: one slice for short texts,
    else five slices at 10/30/50/70/90% of the text, so front matter, indexes
    and licence pages do not decide the language of a whole book. Before a
    slice is scored, LaTeX math, URLs, digits and symbols are removed (they are
    not language and pushed English math/science books below the threshold).
    slice_preds(): (label, prob) per slice. english_score(): mean English prob.
    """

    SLICE = 1000
    POSITIONS = (0.1, 0.3, 0.5, 0.7, 0.9)

    # Keeps the loaded fastText model.
    def __init__(self, model):
        self._model = model

    # Loads the fastText model file from disk.
    @classmethod
    def load(cls, path: str | Path) -> "LanguageID":
        import fasttext  # pip install fasttext-wheel

        return cls(fasttext.load_model(str(path)))

    # Asks fastText for the most likely language of a snippet. Returns (label, probability). Has
    # a fallback for fastText builds that break with numpy 2.
    def _top1(self, snippet: str) -> tuple[str, float]:
        try:
            labels, probs = self._model.predict(snippet, k=1)
            return labels[0], float(probs[0])
        except ValueError:
            # Some fasttext builds break on numpy 2 inside predict(); the raw
            # call returns plain (prob, label) pairs and avoids numpy.
            prob, label = self._model.f.predict(snippet + "\n", 1, 0.0, "strict")[0]
            return label, float(prob)

    # Cuts a text into the pieces that are checked: the whole text if short, else 5 slices of
    # 1,000 characters spread over the text.
    def slices(self, text: str) -> list[str]:
        n = len(text)
        if n <= 3 * self.SLICE:
            return [text]
        h = self.SLICE // 2
        return [text[max(0, int(n * f) - h): int(n * f) + h] for f in self.POSITIONS]

    # Language guess for each slice, after removing math, URLs, digits and symbols.
    def slice_preds(self, text: str) -> list[tuple[str, float]]:
        out = []
        for s in self.slices(text):
            s = lid_view(s)
            if len(s) < 20:  # nothing left that is language (pure math, tables)
                continue
            out.append(self._top1(s))
        return out

    # Average English probability over the slices (0 to 1).
    def english_score(self, text: str) -> float:
        preds = self.slice_preds(text)
        scores = [p if lab == "__label__en" else 0.0 for lab, p in preds]
        return sum(scores) / len(scores) if scores else 0.0


_LID_STRIP = re.compile(
    r"\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\$[^$\n]{1,300}\$"  # LaTeX math
    r"|\\[A-Za-z]+(?:\{[^}]{0,80}\})?"  # other LaTeX commands
    r"|https?://\S+|www\.\S+"  # URLs
    r"|[^\w\s.,;:!?'\"()\-]+|[\d_]+",  # symbols, digits
    re.S)


# Prepares text for fastText: removes LaTeX math, URLs, digits and symbols, and puts it on one
# line.
def lid_view(text: str) -> str:
    """What fastText sees: no math, URLs, digits or symbols; one line."""
    return " ".join(_LID_STRIP.sub(" ", text).split())


# Decides if a text passes the fastText English rule of its source ("majority": enough slices
# are English; or "mean": the average English probability is high enough).
def fasttext_pass(lid, text: str, rule: C.LangRule) -> bool:
    """mode "mean": mean English prob >= min_score. mode "majority": at least
    min_slice_share of the slices are English with prob >= slice_min."""
    if rule.mode == "majority" and hasattr(lid, "slice_preds"):
        preds = lid.slice_preds(text)
        if not preds:
            return False
        good = sum(1 for lab, p in preds if lab == "__label__en" and p >= rule.slice_min)
        return good / len(preds) >= rule.min_slice_share
    return lid.english_score(text) >= rule.min_score


# ---------------------------------------------------------------- quality and language


# The minimum quality score (int_score) a source needs: 3 for code, FineWeb-Edu and math; none
# for the others.
def _default_min_int_score(source_name: str) -> int | None:
    if source_name == "code":
        return C.CODE_MIN_INT_SCORE
    if source_name in ("fineweb_edu", "math"):
        return 3  # safety check: these datasets already start at 3
    return None


# Checks the dataset's quality score column. Returns a drop reason or "".
def _check_quality(source_name: str, row: dict, min_int_score: int | None) -> str:
    """Return a reason code, or "" when the row passes."""
    need = min_int_score if min_int_score is not None else _default_min_int_score(source_name)
    if need is None:
        return ""
    val = row.get("int_score")
    if val is None:
        return "quality_missing"
    return "" if val >= need else "quality"


# Checks language using only the dataset's own columns (language label and score; for FinePDFs
# also the per-page labels). Returns a drop reason or "".
def check_language_columns(rule: C.LangRule, row: dict) -> str:
    """Language rules that only need dataset columns. "" = pass, else a reason."""
    if rule.kind == "column":
        label = get_path(row, rule.column)
        if label is MISSING or label is None:
            return "lang_missing"
        if label != rule.label:
            return "lang_label"
        if rule.score_column:
            score = get_path(row, rule.score_column)
            if score is MISSING or score is None:
                return "lang_score_missing"
            if score < rule.min_score:
                return "lang_score"
        return ""
    if rule.kind == "pages":
        label = get_path(row, rule.column)
        if label is MISSING or label is None:
            return "lang_missing"
        if label != rule.label:
            return "lang_label"
        if rule.score_column:
            score = get_path(row, rule.score_column)
            if score is MISSING or score is None:
                return "lang_score_missing"
            if score < rule.min_score:
                return "lang_score"
        pages = get_path(row, rule.pages_column)
        labeled = [p for p in (pages if isinstance(pages, list) else [])
                   if isinstance(p, str) and p and p != "unknown"]
        if not labeled:
            return "lang_pages_none"
        share = sum(p == rule.label for p in labeled) / len(labeled)
        return "" if share >= rule.min_page_share else "lang_pages"
    return ""  # "none" and "fasttext" are not column rules


# ---------------------------------------------------------------- cleaning


# Runs all cleaning for one document: the source-specific cleaners around normalize(). Returns
# (cleaned text, drop reason or "").
def clean(source_name: str, text: str, row: dict | None = None) -> tuple[str, str]:
    """Source-specific cleaning around the generic normalize(). Returns (text, reason)."""
    row = row or {}
    if source_name == "code":
        text = normalize(cleaners.strip_license_header(strip_code_prefix(text)), kind="code")
        return text, cleaners.code_drop(text)
    text, reason = cleaners.pre_clean(source_name, text, row)
    if reason:
        return "", reason
    return cleaners.post_clean(source_name, normalize(text), row)


# Makes a 16-byte fingerprint of a text, ignoring upper/lower case and spacing. Two documents
# with the same fingerprint are treated as duplicates.
def doc_hash(text: str) -> bytes:
    """Exact-dedup key: case and whitespace insensitive, 16 bytes."""
    return hashlib.blake2b(" ".join(text.lower().split()).encode("utf-8"), digest_size=16).digest()


# ---------------------------------------------------------------- entry point


# First part of the decision for one row: text present, quality score, language columns,
# cleaning. Returns (cleaned text, "") or ("", drop reason).
def prepare(src: C.Source, row: dict, *, text_field: str = "text",
            min_int_score: int | None = None) -> tuple[str, str]:
    """Steps 1-4 of process(): (cleaned text, "") or ("", drop reason)."""
    raw = row.get(text_field)
    if not isinstance(raw, str) or not raw.strip():
        return "", "no_text"
    reason = _check_quality(src.name, row, min_int_score)
    if reason:
        return "", reason
    reason = check_language_columns(src.lang, row)
    if reason:
        return "", reason
    text, reason = clean(src.name, raw, row)
    if reason:
        return "", reason
    if not text:
        return "", "empty"
    return text, ""


# The full decision for one row: prepare(), the fastText check if the source needs it, then the
# token count and the stages it may go to. Returns a Result.
def process(src: C.Source, row: dict, counter: TokenCounter, *, text_field: str = "text",
            lid: LanguageID | None = None, min_int_score: int | None = None) -> Result:
    """Filter and clean one raw row of config source `src`.

    text_field: the dataset column holding the text ("content" for the code mirror).
    lid: required when the source's language rule is "fasttext".
    min_int_score: override the default int_score floor (e.g. 3 for code).
    """
    text, reason = prepare(src, row, text_field=text_field, min_int_score=min_int_score)
    if reason:
        return _drop(reason)

    if src.lang.kind == "fasttext":
        if lid is None:
            raise ValueError(f"{src.name}: the fastText language rule needs a LanguageID")
        if not fasttext_pass(lid, text, src.lang):
            return _drop("lang_fasttext")

    n = counter.count(text, src.name)
    stages = tuple(C.eligible_stages(src, n))
    if not stages:
        return _drop("too_short")
    return Result(True, "", text, n, stages)

# prepare() + fastText for many rows. Has no tokenizer work, so the build can run it in parallel
# worker processes.
def filter_rows(src: C.Source, rows: list[dict], *, text_field: str = "text",
                lid: LanguageID | None = None, min_int_score: int | None = None) -> list[tuple[str, str]]:
    """Steps 1-5 of process() for many rows: (cleaned text, "") or ("", reason).
    Pure Python and independent per row, so the build runs it in worker processes."""
    out = []
    for row in rows:
        text, reason = prepare(src, row, text_field=text_field, min_int_score=min_int_score)
        if not reason and src.lang.kind == "fasttext":
            if lid is None:
                raise ValueError(f"{src.name}: the fastText language rule needs a LanguageID")
            if not fasttext_pass(lid, text, src.lang):
                text, reason = "", "lang_fasttext"
        out.append((text, reason))
    return out


# Last step for many rows: tokenizes all kept texts in one fast batch call and does the length
# check. Returns (Result, token ids) per row.
def finish_batch(src: C.Source, prepared: list[tuple[str, str]], tokenizer
                 ) -> list[tuple[Result, list[int] | None]]:
    """Step 6 of process() for the output of filter_rows: one encode_batch() call
    (multi-threaded in Rust), then the length check. Returns results and token ids."""
    out: list[tuple[Result, list[int] | None]] = [(_drop(r), None) for _, r in prepared]
    where = [i for i, (_, r) in enumerate(prepared) if not r]
    if where:
        encs = tokenizer.encode_batch([prepared[i][0] for i in where], add_special_tokens=False)
        for i, enc in zip(where, encs):
            ids = enc.ids
            stages = tuple(C.eligible_stages(src, len(ids)))
            out[i] = (Result(True, "", prepared[i][0], len(ids), stages), ids) if stages \
                else (_drop("too_short"), None)
    return out


# process() for many rows at once (filter_rows + finish_batch). Gives the same decisions, is
# faster, and returns the token ids so nothing is tokenized twice. Used by the build.
def process_batch(src: C.Source, rows: list[dict], tokenizer, *, text_field: str = "text",
                  lid: LanguageID | None = None, min_int_score: int | None = None
                  ) -> list[tuple[Result, list[int] | None]]:
    """process() for many rows at once: the same steps and decisions, but token
    counting is one tokenizer.encode_batch() call and the token ids are returned
    too, so the build never tokenizes a document twice. tokenizer: a
    tokenizers.Tokenizer (anything with encode_batch(texts, add_special_tokens=False) -> [.ids])."""
    return finish_batch(src, filter_rows(src, rows, text_field=text_field, lid=lid,
                                         min_int_score=min_int_score), tokenizer)
