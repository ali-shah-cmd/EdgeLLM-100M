# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/normalize.py
# What it is for: the general text clean-up that every document gets (fixing broken characters,
# odd spaces, quotes, blank lines, and removing special-token strings).
# Used by: filters.clean() (training data) and build_decontam.py (benchmark text).
# ----------------------------------------------------------------------------------------------
"""Generic text normalization applied to every document before filtering.

Only safe, source-independent fixes live here. Source-specific cleaning
(license headers, page numbers, boilerplate, hard-wrapped lines) belongs in
the per-source cleaners, not in this file.

normalize(text, kind="prose", strip_html=False) does, in order:
  1. repair mojibake (text decoded with the wrong encoding), if `ftfy` is installed
  2. Unicode NFC
  3. strip leftover HTML tags and entities (only when strip_html=True)
  4. unify line endings; form feed and vertical tab become line breaks
  5. delete control, zero-width and bidi characters
  6. delete special-token strings such as <|endoftext|>, <|reserved_0|>, <think>
  7. kind="code": stop here (indentation, quotes and spacing are meaningful)
     kind="prose": also turn exotic spaces and tabs into plain spaces, unify
     curly quotes and the ellipsis character, collapse repeated spaces, trim
     each line, and cap blank lines at one (paragraph breaks are kept)

Style choices (change here if you disagree):
  * curly quotes become straight quotes, "…" becomes "..."
  * "--" between words and a spaced " -- " become an em dash
  * other dashes (hyphen, en dash, minus sign) are left alone
"""

from __future__ import annotations

import html
import re
import unicodedata

try:
    import ftfy
except ImportError:
    ftfy = None

KINDS = ("prose", "code")


# Characters deleted outright: zero-width, soft hyphen, BOM, word joiner, bidi marks.
_DELETE = dict.fromkeys(map(ord, [
    "\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad",
    "\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
]))


_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")

# Exotic space characters become a plain space (prose only).
_SPACES = dict.fromkeys(map(ord, [
    "\u00a0", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003", "\u2004",
    "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a", "\u202f",
    "\u205f", "\u3000", "\t",
]), " ")

# Curly quotes and the ellipsis character (prose only).
_PUNCT = {
    ord("\u2018"): "'", ord("\u2019"): "'", ord("\u201a"): "'", ord("\u201b"): "'",
    ord("\u201c"): '"', ord("\u201d"): '"', ord("\u201e"): '"', ord("\u201f"): '"',
    ord("\u2026"): "...",
}

# <|endoftext|>, <|im_start|>, <|reserved_0|>, ... and <think> </think>: these are special
# tokens of our tokenizer, so they must never appear as plain text in training data.
# str.translate() with a dict is slow on long texts (it was half the build's CPU
# time); one regex pass per table does the same job much faster.
_DELETE_RE = re.compile("[" + "".join(map(chr, _DELETE)) + "]")
_SPACES_RE = re.compile("[" + "".join(map(chr, _SPACES)) + "]")
_PUNCT_RE = re.compile("[" + "".join(map(chr, _PUNCT)) + "]")
_PUNCT_STR = {chr(k): v for k, v in _PUNCT.items()}

_SPECIAL_TOKEN = re.compile(r"<\|[A-Za-z0-9_]{2,30}\|>|</?think>")
_MOJIBAKE_HINT = re.compile("[\u00c3\u00c2\u00e2][\u0080-\u00bf\u20ac\u2122\u0153\u017e\u00a2\u00a3]")
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_BLOCK_TAG = re.compile(r"</?(?:p|div|li|h[1-6]|tr)(?:\s[^<>]{0,200})?>", re.IGNORECASE)
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,200}>")
_ENTITY = re.compile(r"&(?:#\d{1,6}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z]{2,8});")
_DASH_TIGHT = re.compile(r"(?<=\w)--(?=\w)")
_DASH_SPACED = re.compile(r" -- ")
_LINE_PADDING = re.compile(r"[ ]*\n[ ]*")
_MULTI_SPACE = re.compile(r"[ ]{2,}")
_MANY_NEWLINES = re.compile(r"\n{3,}")


# Cleans one text. Fixes garbled characters, unifies Unicode and line endings, deletes
# invisible/control characters and any special-token strings like <|endoftext|>. For prose (not
# code) it also straightens quotes, unifies spaces and allows at most one blank line in a row.
# Returns the cleaned text.
def normalize(text: str, kind: str = "prose", strip_html: bool = False) -> str:
    if kind not in KINDS:
        raise ValueError(f"Kind must be one of {KINDS}, got {kind!r}")
    if not text:
        return ""

    # 1. mojibake (cheap hint check first: ftfy is slow)
    if ftfy is not None and _MOJIBAKE_HINT.search(text):
        text = ftfy.fix_encoding(text)

    # 2. Unicode NFC
    text = unicodedata.normalize("NFC", text)

    # 3. HTML leftovers: tags first, then entities (so an escaped "&lt;b&gt;" stays literal)
    if strip_html:
        text = _BR.sub("\n", text)
        text = _BLOCK_TAG.sub("\n", text)
        text = _TAG.sub("", text)
        text = _ENTITY.sub(lambda m: html.unescape(m.group(0)), text)
        text = unicodedata.normalize("NFC", text)

    # 4. line endings; page breaks some become paragraph breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x0c", "\n\n").replace("\x0b", "\n")

    # 5-6. unwanted characters and special-token strings
    text = _DELETE_RE.sub("", text)
    text = _CONTROL.sub("", text)
    text = _SPECIAL_TOKEN.sub("", text)

    if kind == "code":
        return text.strip("\n")

    # 7. prose whitespace and punctuation
    text = _SPACES_RE.sub(" ", text)
    text = _PUNCT_RE.sub(lambda m: _PUNCT_STR[m.group(0)], text)
    text = _DASH_TIGHT.sub("\u2014", text)
    text = _DASH_SPACED.sub(" \u2014 ", text)  # keep both spaces around the dash
    text = _LINE_PADDING.sub("\n", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


if __name__ == "__main__":
    demo = "  It\u2019s \u201cfine\u201d\u2026\r\n\r\n\r\n\r\nSecond\u00a0paragraph.  "
    print(repr(normalize(demo)))