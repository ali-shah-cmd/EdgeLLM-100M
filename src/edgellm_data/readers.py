# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/readers.py
# What it is for: says WHERE each source's data comes from: which Hugging Face dataset, which
# config, which column holds the text, and how book sections are grouped.
# Used by: build_data.py, supply_check.py, peek_sources.py, train_tokenizer.py.
# ----------------------------------------------------------------------------------------------
"""Where each config source reads its data from: dataset repos, configs, columns.

One table shared by tools/peek_sources.py, tools/supply_check.py and (later)
the real build, so they can never disagree about where data comes from.

A Reader feeds ONE config source (`feeds`, a name in config.SOURCES). Several
readers can feed the same source (pd_books = pre_1929_books_filtered + loc).
"""
from __future__ import annotations

from dataclasses import dataclass


# Describes one Hugging Face dataset that feeds a source (one source can have several readers,
# e.g. pd_books = two datasets). The READERS table below lists them all.
@dataclass(frozen=True)
class Reader:
    feeds: str  # which config source this reader supplies
    repo: str
    configs: tuple = (None,)  # configs tried in order; (None,) = dataset has no config
    text_field: str = "text"
    expect: tuple = ()  # columns (dotted paths into dicts) the pipeline relies on
    note: str = ""
    # Datasets stored as sections/chapters: rows that share this column value
    # (dotted path) belong to one book and are merged into one document, in
    # `group_order` order, before any length check.
    group_by: str | None = None
    group_order: str | None = None
    # False = an alternative or subset of another reader of the same source
    # (finemath_4plus is inside finemath-3plus): never added to the supply.
    counts: bool = True


# Run status in `note`: "ran" = loaded fine in a peek report; "new" = not run yet.
READERS: dict[str, Reader] = {
    # --- web and educational text
    "dclm": Reader("dclm", "mlfoundations/dclm-baseline-1.0-parquet",
                   expect=("text", "language", "language_score", "fasttext_score", "url"),
                   note="ran"),
    "fineweb_edu": Reader("fineweb_edu", "HuggingFaceFW/fineweb-edu",
                          configs=("sample-100BT", "sample-350BT", "default"),
                          expect=("text", "language", "language_score", "int_score", "score", "url"),
                          note="new config: sample-10BT ran but is too small; the 100BT and "
                               "350BT names are from memory, first that loads is used"),
    "finepdfs_edu": Reader("finepdfs_edu", "HuggingFaceFW/finepdfs-edu", configs=("eng_Latn",),
                           expect=("text", "full_doc_lid", "full_doc_lid_score",
                                   "per_page_languages", "minhash_cluster_size",
                                   "duplicate_count", "extractor", "is_truncated", "token_count"),
                           note="ran; the 'pages' language rule needs per_page_languages"),
    "cosmopedia": Reader("cosmopedia", "HuggingFaceTB/smollm-corpus", configs=("cosmopedia-v2",),
                         expect=("text", "audience", "format", "token_length"),
                         note="ran; the prompt column exists but is never used"),
    # --- books (pd_books = pre_1929_books_filtered + loc; open_books = doab, pressbooks, libretexts)
    "gutenberg": Reader("gutenberg", "common-pile/project_gutenberg",
                        expect=("text", "metadata.language"), note="ran"),
    "pd_books_filtered": Reader("pd_books", "common-pile/pre_1929_books_filtered",
                                expect=("text", "metadata.year", "metadata.language"), note="new"),
    "loc": Reader("pd_books", "common-pile/library_of_congress",
                  expect=("text", "metadata.year", "metadata.language"), note="new"),
    "doab": Reader("open_books", "common-pile/doab",
                   expect=("text", "metadata.book_id", "metadata.section_idx"),
                   group_by="metadata.book_id", group_order="metadata.section_idx", note="ran"),
    "pressbooks": Reader("open_books", "common-pile/pressbooks",
                         expect=("text", "metadata.book_url"),
                         group_by="metadata.book_url", note="ran"),
    "libretexts": Reader("open_books", "common-pile/libretexts",
                         expect=("text", "metadata.book_url"),
                         group_by="metadata.book_url", note="new"),
    # --- science, reference, math, code
    "papers": Reader("papers", "common-pile/peS2o",
                     expect=("text", "metadata.s2fieldsofstudy", "metadata.year"), note="ran"),
    "wikipedia": Reader("wikipedia", "wikimedia/wikipedia", configs=("20231101.en",),
                        expect=("text", "title", "url"), note="ran"),
    "finemath": Reader("math", "HuggingFaceTB/finemath", configs=("finemath-3plus",),
                       expect=("text", "int_score", "score", "token_count"),
                       note="ran; the only math source (Nemotron-CC-Math is gated)"),
    "finemath_4plus": Reader("math", "HuggingFaceTB/finemath", configs=("finemath-4plus",),
                             expect=("text", "int_score", "score", "token_count"), counts=False,
                             note="new; candidate replacement for 3plus (higher quality, "
                                  "smaller); a subset of 3plus, so never added to the supply"),
    "python_edu_mirror": Reader("code", "jon-tow/starcoderdata-python-edu", text_field="content",
                                expect=("content", "int_score"),
                                note="new; text is in `content`; rows start with no tag, "
                                     "<filename>path or <reponame>owner/repo (code_prefix.py)"),
}