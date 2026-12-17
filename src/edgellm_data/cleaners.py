# ----------------------------------------------------------------------------------------------
# File: src/edgellm_data/cleaners.py
# What it is for: cleaning and drop rules that are special to one source (Gutenberg licence
# text, OCR junk in old books, web-site menus, Wikipedia lists, generated code, ...). The
# thresholds are constants near the top.
# Used by: filters.clean(), through pre_clean() and post_clean() at the bottom.
# ----------------------------------------------------------------------------------------------
"""Source-specific cleaning and document-level drops (called by filters.process).

Two hooks per source:
  pre_clean(source, text, row)  -> (text, reason)   before normalize()
  post_clean(source, text, row) -> (text, reason)   after normalize()
reason is "" when the document is kept, else a drop code (see filters.REASONS).

What each source gets:
  gutenberg   Project Gutenberg START/END markers and licence footer cut,
              "Produced by ..." credit paragraph, [Illustration] markers,
              _underscore_ italics; hard-wrapped lines joined; all-caps texts dropped.
  pd_books    (pre_1929_books_filtered + library_of_congress) OCR page furniture
              (lines that are mostly not letters: shelf marks, page numbers,
              scanner junk), hyphenated line breaks joined, hard wraps joined;
              documents with too many non-word tokens dropped (ocr_noise);
              long-s OCR ("fuch", "moft") dropped (long_s);
              all-caps texts dropped.
  open_books  LibreTexts \\(\\PageIndex{n}\\) macros and page chrome
              ("Last updated", "Save as PDF", "Page ID n") removed.
  wikipedia   list pages, disambiguation pages and list-like pages (under 40%
              prose and under 1,500 prose chars) dropped; stubs fall to the 200-token min_len.
  finepdfs_edu  is_truncated documents dropped; OCR-noise check (stricter for
              rolmOCR-extracted documents than for docling ones).
  dclm, fineweb_edu  whole lines of site chrome removed (navigation, cookie
              notices, share buttons, log in / subscribe, "All rights reserved").
  code        auto-generated files, data dumps (mostly digits) and files with
              very long lines dropped; a leading licence comment block removed.

Thresholds are module constants so tools/lid_diagnose.py can print the
distributions they cut.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------- thresholds
OCR_MIN_WORD_SHARE = 0.85  # pd_books: share of tokens that look like real words
ALL_CAPS_MAX_SHARE = 0.60  # share of letters that are upper case
FURNITURE_MAX_LEN = 40  # only short lines can be page furniture
PDF_MIN_WORD_SHARE = {"rolmOCR": 0.80, "default": 0.70}  # finepdfs_edu, by extractor
WIKI_MIN_PROSE_SHARE = 0.40  # wikipedia: pages with less prose than this (by chars) are list-like
WIKI_MIN_PROSE_CHARS = 1500  # ... unless they still have at least this much prose
CODE_MAX_LINE = 1000  # code: any line longer than this = minified/data file
CODE_MAX_MEAN_LINE = 100
CODE_MAX_DIGIT_SHARE = 0.40  # code: share of non-space chars that are digits
LONG_S_MAX_SHARE = 0.004  # pd_books: share of tokens that are long-s OCR errors ("fuch", "moft")

# ---------------------------------------------------------------- gutenberg
_PG_START = re.compile(r"\*{3}\s*START OF (?:THE |THIS )?PROJECT GUTENBERG[^\n]*\n", re.I)
_PG_END = re.compile(r"\*{3}\s*END OF (?:THE |THIS )?PROJECT GUTENBERG", re.I)
_PG_END_OLD = re.compile(r"\n[^\n]{0,20}End of (?:the |this )?Project Gutenberg", re.I)
_PRODUCED_BY = re.compile(
    r"\A\s*(?:Produced by|This (?:e-?text|etext|e-?book|file) was produced)[^\n]*(?:\n[^\n]+)*\n\s*\n",
    re.I)
_ILLUSTRATION = re.compile(r"\[(?:Illustration|Transcriber'?s? [Nn]ote|Footnote)[^\]]{0,800}\]\n?")
_UNDERSCORE_ITALIC = re.compile(r"(?<![\w_])_([^\s_][^_\n]{0,200}?)_(?![\w_])")


# Cuts a Project Gutenberg book down to the book itself: removes the START/END licence parts,
# the "Produced by ..." credits, [Illustration] markers and _underscore_ italics.
def clean_gutenberg(text: str) -> str:
    m = _PG_START.search(text, 0, 30_000)
    if m:
        text = text[m.end():]
    m = _PG_END.search(text)
    if m:
        text = text[:m.start()]
    else:
        m = _PG_END_OLD.search(text, int(len(text) * 0.8))
        if m:
            text = text[:m.start()]
    head = _PRODUCED_BY.sub("", text[:3000], count=1)
    text = head + text[3000:]
    text = _ILLUSTRATION.sub("", text)
    return _UNDERSCORE_ITALIC.sub(r"\1", text)


# ---------------------------------------------------------------- OCR books
_LETTER = re.compile(r"[A-Za-z]")
_SHELF_MARK = re.compile(r"^(?:Copy \d+|Class\b[^a-z]{0,30}|Book\b[^a-z]{0,30}|Gopyright.{0,30}|COPYRIGHT DEPOSIT\.?)$")
_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_WORDLIKE = re.compile(r"^[(\"'\[]*(?:[A-Za-z][a-z]*(?:['\-][A-Za-z]+)*|\d+(?:[.,:]\d+)*)[)\"'\].,;:!?]*$")


# Removes short lines from scanned books that are mostly not letters (page numbers, library
# shelf marks, scanner junk).
def drop_furniture_lines(text: str) -> str:
    """Remove short lines that are mostly not letters (page numbers, shelf marks, scan junk)."""
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if s and len(s) <= FURNITURE_MAX_LEN:
            non_space = len(s.replace(" ", ""))
            letters = len(_LETTER.findall(s))
            if letters < 0.5 * non_space or (letters <= 2 and non_space <= 6) or _SHELF_MARK.match(s):
                continue
        out.append(line)
    return "\n".join(out)


# Measures OCR quality: the share of words in the text that look like real words or numbers. Low
# values mean a badly scanned text.
def word_share(text: str, max_tokens: int = 20_000) -> float:
    """Share of whitespace tokens that look like real words or numbers (OCR quality)."""
    toks = text.split()
    if not toks:
        return 0.0
    if len(toks) > max_tokens:  # sample the middle of long books
        mid = len(toks) // 2
        toks = toks[mid - max_tokens // 2: mid + max_tokens // 2]
    return sum(1 for t in toks if _WORDLIKE.match(t)) / len(toks)


# Old prints use the long s (ſ), which OCR reads as f: "fuch", "moft", "himfelf".
_LONG_S_WORDS = frozenset("""
fo fuch faid fame fome fhall fhould fince fide feen felf fet fent foon fee feem feems fays
alfo itfelf himfelf herfelf themfelves myfelf yourfelf houfe thofe thefe moft muft firft laft
leaft beft reft juft againft becaufe ufe ufed ufual prefent pleafe pleafed reafon feafon perfon
perfons purpofe fuppofe fubject fucceed fuccefs neceffary bufinefs anfwer obferve confider
""".split())


# Measures how often old-print OCR errors appear (the old long s read as f: "fuch" for "such",
# "moft" for "most"). High values mean the book is hard to read.
def long_s_share(text: str, max_tokens: int = 20_000) -> float:
    toks = text.lower().split()
    if len(toks) > max_tokens:
        mid = len(toks) // 2
        toks = toks[mid - max_tokens // 2: mid + max_tokens // 2]
    if not toks:
        return 0.0
    return sum(1 for t in toks if t.strip(".,;:!?'\"()") in _LONG_S_WORDS) / len(toks)


# Share of letters that are upper case. Used to drop books written all in capitals.
def upper_share(text: str, max_chars: int = 200_000) -> float:
    s = text[:max_chars]
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isupper() for c in letters) / len(letters)


# Joins lines that were broken at a fixed width back into normal paragraphs. Verse, lists and
# tables (short lines) are left as they are.
def unwrap(text: str) -> str:
    """Join hard-wrapped lines inside paragraphs (text is already normalized:
    paragraphs are separated by one blank line). Paragraphs whose lines are
    short (verse, tables, lists) are left alone."""
    text = _HYPHEN_BREAK.sub("", text)
    paras = text.split("\n\n")
    out = []
    for p in paras:
        lines = p.split("\n")
        if len(lines) >= 3:
            lens = sorted(len(x) for x in lines[:-1])
            median = lens[len(lens) // 2]
            if median >= 45 and not any(x.lstrip().startswith(("- ", "* ", "|")) for x in lines):
                p = " ".join(x.strip() for x in lines)
        elif len(lines) == 2 and len(lines[0]) >= 55:
            p = " ".join(x.strip() for x in lines)
        out.append(p)
    return "\n\n".join(out)


# ---------------------------------------------------------------- libretexts
_PAGE_INDEX = re.compile(r"\\\(\s*\\PageIndex\{[^}]*\}\s*\\\)|\\PageIndex\{[^}]*\}")
# LibreTexts page chrome: "Last updated", "Save as PDF", "Page ID 34976" (own lines or inline)
_LT_CHROME = re.compile(r"(?m)^[-\s]*(?:Last updated|Save as PDF)\s*$\n?|\s*\b(?:Last updated Save as PDF|Page ID \d+)\b")


# ---------------------------------------------------------------- wikipedia
# Returns a drop reason for Wikipedia pages that are lists ("List of ...") or disambiguation
# pages ("... may refer to:"), or "" to keep the page.
def wiki_drop(row: dict, text: str) -> str:
    title = row.get("title") or ""
    if title.startswith(("List of ", "Lists of ")):
        return "wiki_list"
    if "(disambiguation)" in title or "may refer to:" in text[:600]:
        return "wiki_disambig"
    return ""


# True when a Wikipedia page is mostly a list and has little real prose. Such pages are dropped.
def wiki_listy(text: str) -> bool:
    """A page is list-like when little of it is prose. Wikipedia keeps each
    paragraph on one line, so prose = lines of 100+ characters. Articles with a
    cast list or track listing still have their prose paragraphs and are kept."""
    total = len(text)
    if total == 0:
        return True
    prose = sum(len(x) for x in text.split("\n") if len(x) >= 100)
    return prose < WIKI_MIN_PROSE_CHARS and prose < WIKI_MIN_PROSE_SHARE * total


# ---------------------------------------------------------------- web chrome
_WEB_CHROME = re.compile(
    r"(?im)^[ \t]*(?:"
    r"jump to:? ?navigation,? ?(?:jump to:? ?)?search"
    r"|skip to (?:main )?content|skip to navigation"
    r"|(?:this (?:web)?site|we) uses? cookies\b.{0,200}"
    r"|by (?:continuing to )?(?:using|browsing) this (?:web)?site.{0,200}"
    r"|accept(?: all)? cookies|cookie (?:policy|settings)"
    r"|share this(?: (?:post|article|page|story))?:?"
    r"|share on (?:facebook|twitter|linkedin|pinterest|reddit|whatsapp|email|x)\b[^.!?]{0,40}"
    r"|click to (?:share|email|print)\b.{0,80}"
    r"|(?:log ?in|sign ?in|sign ?up|register|subscribe|logout|log out)(?: (?:or|/|\|) (?:log ?in|sign ?in|sign ?up|register))?"
    r"|(?:(?:©|copyright|\(c\)).{0,80})?all rights reserved\.?.{0,80}"
    r"|retrieved from \"?https?://\S+\"?"
    r"|(?:previous|next) (?:post|article|page)(?: ?[:»«].{0,80})?"
    r"|leave a (?:comment|reply)|you must be logged in to post a comment\.?"
    r"|powered by \S+(?: \S+)?"
    r")[ \t]*$\n?")


# Removes whole lines of web-site clutter (menus, cookie notices, share buttons, log-in prompts,
# "All rights reserved") from web pages.
def strip_web_chrome(text: str) -> str:
    return _WEB_CHROME.sub("", text)


# ---------------------------------------------------------------- code
_AUTOGEN = re.compile(
    r"auto-?generated|automatically generated|do not (?:edit|modify)|this file (?:was|is) generated"
    r"|generated by (?:django|protoc|the protocol buffer|swig|pyuic|qt designer|cython|sphinx)", re.I)
_LICENSE_WORDS = re.compile(r"licen[cs]e|copyright|\(c\)|spdx", re.I)


# Decides if a Python file should be dropped: auto-generated files, files with very long lines
# (minified or data), or files that are mostly digits. Returns the reason or "".
def code_drop(text: str) -> str:
    """Drop reason for a Python file, or ""."""
    if _AUTOGEN.search(text[:2000]):
        return "code_autogen"
    lines = text.split("\n")
    if max((len(x) for x in lines), default=0) > CODE_MAX_LINE:
        return "code_longlines"
    if sum(len(x) for x in lines) / max(1, len(lines)) > CODE_MAX_MEAN_LINE:
        return "code_longlines"
    chars = [c for c in text if not c.isspace()]
    if chars and sum(c.isdigit() for c in chars) / len(chars) > CODE_MAX_DIGIT_SHARE:
        return "code_data"
    return ""


# Removes a licence/copyright comment block at the top of a Python file, keeping a shebang or
# coding line.
def strip_license_header(text: str) -> str:
    """Remove a leading # comment block that mentions a licence or copyright.
    A shebang and a coding line are kept."""
    lines = text.split("\n")
    keep = []
    i = 0
    while i < len(lines) and (lines[i].startswith("#!") or re.match(r"#.*coding[:=]", lines[i])):
        keep.append(lines[i])
        i += 1
    j = i
    while j < len(lines) and (lines[j].startswith("#") or not lines[j].strip()):
        j += 1
    block = "\n".join(lines[i:j])
    if j > i and _LICENSE_WORDS.search(block):
        return "\n".join(keep + lines[j:])
    return text


# ---------------------------------------------------------------- hooks
# Source-specific cleaning that runs BEFORE normalize(). Picks the right cleaner for the source.
# Returns (text, drop reason or "").
def pre_clean(source: str, text: str, row: dict) -> tuple[str, str]:
    if source == "gutenberg":
        return clean_gutenberg(text), ""
    if source == "pd_books":
        return drop_furniture_lines(text), ""
    if source == "open_books":
        return _LT_CHROME.sub("", _PAGE_INDEX.sub("", text)), ""
    if source == "wikipedia":
        return text, wiki_drop(row, text)
    if source in ("dclm", "fineweb_edu"):
        return strip_web_chrome(text), ""
    if source == "finepdfs_edu" and row.get("is_truncated") is True:
        return text, "truncated"
    return text, ""


# Source-specific checks that run AFTER normalize(): all-caps, OCR noise, long-s errors,
# unwrapping, list-like Wikipedia pages. Returns (text, drop reason or "").
def post_clean(source: str, text: str, row: dict) -> tuple[str, str]:
    if source in ("gutenberg", "pd_books"):
        if upper_share(text) > ALL_CAPS_MAX_SHARE:
            return text, "all_caps"
        if source == "pd_books" and word_share(text) < OCR_MIN_WORD_SHARE:
            return text, "ocr_noise"
        if source == "pd_books" and long_s_share(text) > LONG_S_MAX_SHARE:
            return text, "long_s"
        text = unwrap(text)
    if source == "finepdfs_edu":
        cut = PDF_MIN_WORD_SHARE.get(row.get("extractor"), PDF_MIN_WORD_SHARE["default"])
        if word_share(text) < cut:
            return text, "ocr_noise"
    if source == "wikipedia" and wiki_listy(text):
        return text, "wiki_list"
    return text, ""
