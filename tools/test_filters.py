# ----------------------------------------------------------------------------------------------
# File: tools/test_filters.py
# Test of the keep/drop rules (filters.py and cleaners.py): language rules, quality scores,
# cleaners, length rules, fastText slices. No network, tokenizer or fastText needed.
# How to run: python tools\test_filters.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for edgellm_data.filters. Run from the repo root:

    python tools\\test_filters.py

Needs no network, tiktoken or fastText: it uses the proxy token counter and a
fake language-id object. Prints OK when every check passes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402

SRC = {s.name: s for s in C.SOURCES}
COUNTER = F.TokenCounter(proxy_only=True)


# Test helper: prints "ok <name>" if `got` equals `want`, otherwise stops the test with FAIL and
# shows both.
def check(name, got, want):
    if got != want:
        raise SystemExit(f"FAIL {name}\n  got : {got!r}\n  want: {want!r}")
    print(f"ok   {name}")


# Fake language model that always gives the same English score.
class FakeLID:
    # Stores the score to return.
    def __init__(self, score):
        self.score = score

    # Returns the stored score.
    def english_score(self, text):
        return self.score


# Makes English-like text of about n tokens ("word word word ...").
def words(n_tokens):
    """English-like text of about n_tokens tokens under the 4.2 chars/token proxy."""
    return "word " * int(n_tokens * 4.2 / 5 + 1)


# Makes a fake DCLM/web row that passes the language rule; options override columns.
def web_row(**kw):
    row = {"text": words(400), "language": "en", "language_score": 0.97}
    row.update(kw)
    return row


# Runs filters.process() on a row for a given source.
def run(src, row, **kw):
    return F.process(SRC[src], row, COUNTER, **kw)


# ---- column language rule (dclm)
r = run("dclm", web_row())
check("dclm keep", (r.keep, r.reason, r.stages), (True, "", ("s1",)))
check("dclm wrong label", run("dclm", web_row(language="fr")).reason, "lang_label")
check("dclm low score", run("dclm", web_row(language_score=0.5)).reason, "lang_score")
check("dclm missing label", run("dclm", {"text": words(400)}).reason, "lang_missing")
check("dclm missing score", run("dclm", {"text": words(400), "language": "en"}).reason,
      "lang_score_missing")
check("no text", run("dclm", web_row(text="   ")).reason, "no_text")
check("too short", run("dclm", web_row(text=words(100))).reason, "too_short")

# ---- length decides the eligible stages (pool rule, backward fill order)
check("web 3000 tokens", run("dclm", web_row(text=words(3000))).stages, ("s2", "s1"))
check("web 5000 tokens", run("dclm", web_row(text=words(5000))).stages, ("s3", "s2"))

# ---- quality
check("fineweb int_score 2", run("fineweb_edu", web_row(int_score=2)).reason, "quality")
check("fineweb int_score 3", run("fineweb_edu", web_row(int_score=3)).keep, True)
check("fineweb no int_score", run("fineweb_edu", web_row()).reason, "quality_missing")

# ---- pages rule (finepdfs_edu)
# Makes a fake FinePDFs row with the given per-page language labels.
def pdf_row(pages, **kw):
    row = {"text": words(500), "full_doc_lid": "eng_Latn", "full_doc_lid_score": 0.95,
           "per_page_languages": pages}
    row.update(kw)
    return row


check("pdf 9 of 10 pages", run("finepdfs_edu", pdf_row(["eng_Latn"] * 9 + ["fra_Latn"])).keep, True)
check("pdf 8 of 10 pages", run("finepdfs_edu", pdf_row(["eng_Latn"] * 8 + ["fra_Latn"] * 2)).reason,
      "lang_pages")
check("pdf unknown pages ignored",
      run("finepdfs_edu", pdf_row(["eng_Latn"] * 5 + ["unknown"] * 5)).keep, True)
check("pdf no labeled pages", run("finepdfs_edu", pdf_row(["unknown", "unknown"])).reason,
      "lang_pages_none")
check("pdf doc label", run("finepdfs_edu", pdf_row(["eng_Latn"], full_doc_lid="fra_Latn")).reason,
      "lang_label")

# ---- fastText rule (pd_books) with a fake model
book = {"text": words(500)}
check("fasttext pass", run("pd_books", book, lid=FakeLID(0.95)).keep, True)
check("fasttext fail", run("pd_books", book, lid=FakeLID(0.5)).reason, "lang_fasttext")
try:
    run("pd_books", book)
    raise SystemExit("FAIL fasttext rule without a model should raise")
except ValueError:
    print("ok   fasttext needs a model")

# ---- code: prefix strip, text column, int_score
body = "x = 1\n" * 200
for start in ("", "<filename>a/b.py\n", "<reponame>owner/repo\n", "<reponame>o/r<filename>p.py\n"):
    r = run("code", {"content": start + body, "int_score": 4}, text_field="content")
    check(f"code start {start[:12]!r}", (r.keep, r.text.startswith("x = 1")), (True, True))
check("code int_score 2", run("code", {"content": body, "int_score": 2}, text_field="content").reason,
      "quality")
check("code int_score 3 default", run("code", {"content": body, "int_score": 3}, text_field="content").keep, True)
check("code int_score 3 override",
      run("code", {"content": body, "int_score": 3}, text_field="content", min_int_score=4).reason, "quality")

# ---- cleaning: cosmopedia leading space, special tokens
r = run("cosmopedia", {"text": " " + words(300) + "<|endoftext|>"})
check("cosmopedia clean", (r.keep, r.text.startswith("word"), "<|" in r.text), (True, True, False))

# ---- fastText wrapper: slices and label handling with a fake model
# Fake fastText model that always predicts the same label and probability.
class FakeModel:
    # Stores the label and probability to return.
    def __init__(self, label, prob):
        self.label, self.prob = label, prob

    # Returns the stored prediction (and checks the snippet is one line, as fastText requires).
    def predict(self, snippet, k=1):
        assert "\n" not in snippet
        return [self.label], [self.prob]


check("LanguageID en", F.LanguageID(FakeModel("__label__en", 0.9)).english_score("a\nb " * 2000), 0.9)
check("LanguageID other", F.LanguageID(FakeModel("__label__fr", 0.99)).english_score("bonjour"), 0.0)
# ---- majority fastText rule: math/LaTeX is removed before scoring
# Fake fastText model: English unless the slice still contains a backslash (to test that LaTeX
# is removed before scoring).
class SliceModel:
    """English unless the slice still contains a backslash (LaTeX not stripped)."""
    # French if the snippet has a backslash, else English.
    def predict(self, snippet, k=1):
        assert "\n" not in snippet
        return (["__label__fr"], [0.99]) if "\\" in snippet else (["__label__en"], [0.8])


lid = F.LanguageID(SliceModel())
math_book = ("Solve the equation \\(x^2 + \\frac{1}{2} = 3\\) for x and explain. " * 400)
check("lid_view strips latex", "\\" in F.lid_view(math_book), False)
check("majority keeps math book", run("open_books", {"text": math_book}, lid=lid).keep, True)
check("five slices on long text", len(lid.slices("x" * 10_000)), 5)
check("one slice on short text", len(lid.slices("x" * 2_000)), 1)

# ---- gutenberg cleaning
from edgellm_data import cleaners as CL  # noqa: E402
para = ("It was a bright cold day in April and the clocks were striking thirteen, "
        "and everybody _knew_ it.\n") * 3
pg = ("Produced by Some Volunteer and the Online\nDistributed Proofreading Team\n\n"
      "*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n[Illustration]\n\n"
      + (para + "\n") * 60 + "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nLicence text here")
r = run("gutenberg", {"text": pg}, lid=FakeLID(0.95))
check("gutenberg markers cut", ("PROJECT GUTENBERG" in r.text, "Licence" in r.text, "[Illustration]" in r.text),
      (False, False, False))
check("gutenberg italics and unwrap", ("_knew_" in r.text, "thirteen, and everybody" in r.text), (False, True))
check("gutenberg credit paragraph", CL.clean_gutenberg("Produced by A\nand B\n\nText.").strip(), "Text.")
check("all caps dropped", run("gutenberg", {"text": "THE END OF ALL THINGS. " * 400}, lid=FakeLID(0.95)).reason,
      "all_caps")

# ---- OCR books
check("furniture lines", CL.drop_furniture_lines("3 570\n.15\nCopy 1\nTHE WAR PROBLEM\n12\nreal line"),
      "THE WAR PROBLEM\nreal line")
junk = "t!e wa% ,,, ~~ 1i1 qu@ " * 400
check("ocr noise dropped", run("pd_books", {"text": junk}, lid=FakeLID(0.95)).reason, "ocr_noise")
check("hyphen join", CL.unwrap("an exam-\nple of text"), "an example of text")
verse = "Short line one\nShort line two\nShort line three"
check("verse kept", CL.unwrap(verse), verse)

# ---- libretexts, wikipedia
check("PageIndex removed", CL.pre_clean("open_books", "Exercise \\(\\PageIndex{1}\\): Go", {})[0], "Exercise : Go")
wrow = {"text": words(400), "title": "List of rivers"}
check("wiki list", run("wikipedia", wrow).reason, "wiki_list")
check("wiki disambig", run("wikipedia", {"text": "KGNV may refer to:\n" + words(400), "title": "KGNV"}).reason,
      "wiki_disambig")
check("doc_hash ignores case and spaces", F.doc_hash("A  b\nc") == F.doc_hash("a b c"), True)
check("long s dropped", run("pd_books", {"text": ("The tribefmen had affembled, fo it was moft juft that "
      "the bufinefs fhould be done at once, and no reason to wait for any other day. ") * 300},
      lid=FakeLID(0.95)).reason, "long_s")
check("libretexts chrome", CL.pre_clean("open_books", "2.5: Art\n-\n- Last updated\n- Save as PDF\nOne of", {})[0],
      "2.5: Art\nOne of")
check("libretexts chrome inline", CL.pre_clean("open_books", "1: Scale Last updated Save as PDF Page ID 34976 Math", {})[0],
      "1: Scale Math")

# ---- v8: web chrome, PDFs, code, list-like Wikipedia
page = ("Title\nJump to: navigation, search\nReal sentence here.\nShare this:\n"
        "© 2020 Acme Inc. All rights reserved.\nWe use cookies to improve your experience.\nLog in\nEnd.")
check("web chrome", CL.strip_web_chrome(page), "Title\nReal sentence here.\nEnd.")
check("web chrome keeps prose", CL.strip_web_chrome("I log in every day.\nShare this story with friends who care."),
      "I log in every day.\nShare this story with friends who care.")
check("pdf truncated", run("finepdfs_edu", pdf_row(["eng_Latn"], is_truncated=True)).reason, "truncated")
check("pdf ocr noise", run("finepdfs_edu", pdf_row(["eng_Latn"], text="t!e wa% ,,, ~~ 1i1 qu@ " * 400,
                                                   extractor="rolmOCR")).reason, "ocr_noise")
check("pdf clean kept", run("finepdfs_edu", pdf_row(["eng_Latn"], extractor="rolmOCR")).keep, True)
code_rows = {
    "code_autogen": "# Generated by Django 2.1 on 2019-01-01\n" + body,
    "code_longlines": "DATA = '" + "x" * 3000 + "'\n" + body,
    "code_data": "x = [\n" + "".join(f"    {i * 1234567}, {i * 7654321},\n" for i in range(2000)) + "]\n",
}
for want, content in code_rows.items():
    check(want, run("code", {"content": content, "int_score": 4}, text_field="content").reason, want)
lic = "#!/usr/bin/env python\n# Copyright 2020 X\n# Licensed under the MIT License\n\nimport os\n"
check("licence header", CL.strip_license_header(lic), "#!/usr/bin/env python\nimport os\n")
check("plain comment kept", CL.strip_license_header("# helper functions\nimport os"), "# helper functions\nimport os")
listy = ("This is a list of the rivers of the region, ordered by length from the longest river to the shortest one.\n"
         + "\n".join(f"River number {i} (Region {i % 7})" for i in range(60)))
check("wiki list-like", run("wikipedia", {"text": listy, "title": "Rivers"}).reason, "wiki_list")
check("wiki article kept", run("wikipedia", {"text": words(400), "title": "Rivers"}).keep, True)
film = ("Bomb is a 2018 drama film. " * 8 + "\n\nCast\n" + "\n".join(f" Actor {i} as Role {i}" for i in range(30))
        + "\n\n" + "The film was released in 2018 and received good reviews from critics. " * 6)
check("wiki article with cast list kept", run("wikipedia", {"text": film, "title": "Bomb"}).keep, True)
print("OK")
