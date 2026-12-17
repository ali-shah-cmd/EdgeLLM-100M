"""Builds EdgeLLM_Documentation.pdf (reportlab). Content checked against the repo on 17 Dec 2026.

    pip install reportlab
    python docs\\make_documentation_pdf.py EdgeLLM_Documentation.pdf

Needs the DejaVu fonts (DejaVuSans*.ttf, DejaVuSansMono*.ttf). Set EDGELLM_FONT_DIR to the
folder that holds them (default: /usr/share/fonts/truetype/dejavu/). The text is written
here by hand: update it when the plan or the status changes.
"""
import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, KeepTogether, Preformatted, NextPageTemplate,
                                CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

FD = os.path.join(os.environ.get("EDGELLM_FONT_DIR", "/usr/share/fonts/truetype/dejavu"), "")
pdfmetrics.registerFont(TTFont("Sans", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Oblique", FD + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("Sans-BoldOblique", FD + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFont(TTFont("Mono", FD + "DejaVuSansMono.ttf"))
pdfmetrics.registerFont(TTFont("Mono-Bold", FD + "DejaVuSansMono-Bold.ttf"))
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-Bold")
addMapping("Sans", 0, 1, "Sans-Oblique"); addMapping("Sans", 1, 1, "Sans-BoldOblique")
addMapping("Mono", 0, 0, "Mono"); addMapping("Mono", 1, 0, "Mono-Bold")
addMapping("Mono", 0, 1, "Mono"); addMapping("Mono", 1, 1, "Mono-Bold")

INK = colors.HexColor("#1F2933")
MUTED = colors.HexColor("#52606D")
ACCENT = colors.HexColor("#1F5FAD")
LIGHT = colors.HexColor("#EEF3FA")
RULE = colors.HexColor("#C9D3DF")
WARN_BG = colors.HexColor("#FFF6E5")
WARN = colors.HexColor("#B26A00")
OK_BG = colors.HexColor("#EAF6EE")
OK = colors.HexColor("#2E7D4F")
CODE_BG = colors.HexColor("#F4F6F8")

st = {}
st["body"] = ParagraphStyle("body", fontName="Sans", fontSize=10, leading=14.2, textColor=INK, spaceAfter=5)
st["small"] = ParagraphStyle("small", parent=st["body"], fontSize=8.6, leading=11.6, spaceAfter=0)
st["cell"] = ParagraphStyle("cell", parent=st["body"], fontSize=8.8, leading=11.6, spaceAfter=0)
st["cellb"] = ParagraphStyle("cellb", parent=st["cell"], fontName="Sans-Bold", textColor=colors.white)
st["bullet"] = ParagraphStyle("bullet", parent=st["body"], leftIndent=14, bulletIndent=3, spaceAfter=3)
st["bullet2"] = ParagraphStyle("bullet2", parent=st["bullet"], leftIndent=28, bulletIndent=17)
st["h1"] = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=17, leading=22, textColor=ACCENT,
                          spaceBefore=4, spaceAfter=10)
st["h2"] = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=12.2, leading=16, textColor=INK,
                          spaceBefore=10, spaceAfter=5)
st["h3"] = ParagraphStyle("h3", fontName="Sans-Bold", fontSize=10.4, leading=14, textColor=ACCENT,
                          spaceBefore=7, spaceAfter=3)
st["code"] = ParagraphStyle("code", fontName="Mono", fontSize=7.9, leading=10.6, textColor=INK)
st["toc1"] = ParagraphStyle("toc1", fontName="Sans", fontSize=10.5, leading=17, leftIndent=0)
st["toc2"] = ParagraphStyle("toc2", fontName="Sans", fontSize=9.3, leading=13.5, leftIndent=16, textColor=MUTED)

W = A4[0] - 40 * mm  # text width


class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm,
                         bottomMargin=18 * mm, title="EdgeLLM-100M: Documentation",
                         author="EdgeLLM project", subject="Data, model, training, commands, risks, next steps")
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("cover", [fr], onPage=self.cover_page),
                               PageTemplate("normal", [fr], onPage=self.normal_page)])

    def cover_page(self, c, d):
        pass

    def normal_page(self, c, d):
        c.saveState()
        c.setStrokeColor(RULE); c.setLineWidth(0.6)
        c.line(20 * mm, A4[1] - 13 * mm, A4[0] - 20 * mm, A4[1] - 13 * mm)
        c.setFont("Sans", 7.8); c.setFillColor(MUTED)
        c.drawString(20 * mm, A4[1] - 11 * mm, "EdgeLLM-100M  ·  Documentation")
        c.drawRightString(A4[0] - 20 * mm, A4[1] - 11 * mm, "17 December 2026")
        c.drawCentredString(A4[0] / 2, 10 * mm, str(c.getPageNumber()))
        c.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and getattr(f, "_toc", None):
            lvl, text = f._toc
            key = "s%d" % id(f)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=lvl, closed=False)
            self.notify("TOCEntry", (lvl, text, self.page, key))


story = []
_sec = [0]


def H1(text):
    _sec[0] += 1
    t = f"{_sec[0]}. {text}"
    p = Paragraph(t, st["h1"]); p._toc = (0, t)
    story.append(CondPageBreak(60 * mm))
    story.append(p)


def H2(text):
    p = Paragraph(text, st["h2"]); p._toc = (1, text)
    story.append(CondPageBreak(30 * mm))
    story.append(p)


def H3(text):
    story.append(Paragraph(text, st["h3"]))


def P(text, style="body"):
    story.append(Paragraph(text, st[style]))


def B(items, level=1):
    for it in items:
        if isinstance(it, list):
            B(it, 2)
        else:
            story.append(Paragraph(it, st["bullet" if level == 1 else "bullet2"], bulletText="•" if level == 1 else "–"))


def N(items):
    for i, it in enumerate(items, 1):
        story.append(Paragraph(it, st["bullet"], bulletText=f"{i}."))


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def CODE(text):
    pre = Preformatted(text.strip("\n"), st["code"], maxLineLength=97, newLineChars="    ")
    t = Table([[pre]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                           ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(Spacer(1, 6))


def TABLE(rows, widths, header=True, zebra=True, align_right=()):
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), st["cellb"] if (header and i == 0) else st["cell"]) for c in r])
    tw = [w * W for w in widths]
    t = Table(data, colWidths=tw, repeatRows=1 if header else 0)
    ts = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        ts += [("BACKGROUND", (0, 0), (-1, 0), ACCENT)]
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if (i % 2 == 0):
                ts.append(("BACKGROUND", (0, i), (-1, i), LIGHT))
    t.setStyle(TableStyle(ts))
    story.append(t)
    story.append(Spacer(1, 8))


def BOX(title, lines, kind="info"):
    bg, fg = {"info": (LIGHT, ACCENT), "warn": (WARN_BG, WARN), "ok": (OK_BG, OK)}[kind]
    content = [Paragraph(f"<b>{title}</b>", ParagraphStyle("bt", parent=st["body"], textColor=fg, spaceAfter=3))]
    for ln in lines:
        content.append(Paragraph(ln, ParagraphStyle("bb", parent=st["body"], fontSize=9.4, leading=13, spaceAfter=2),
                                 bulletText="•"))
    t = Table([[content]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, fg),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(KeepTogether([t, Spacer(1, 8)]))


def FLOW(steps):
    """Horizontal-ish pipeline as a vertical list of boxes with arrows."""
    rows = []
    for i, (head, sub) in enumerate(steps):
        rows.append([Paragraph(f"<b>{head}</b><br/><font size=8 color='#52606D'>{sub}</font>",
                               ParagraphStyle("fl", parent=st["cell"], alignment=TA_CENTER))])
        if i < len(steps) - 1:
            rows.append([Paragraph("<font color='#1F5FAD'>▼</font>", ParagraphStyle("ar", parent=st["cell"],
                                                                               alignment=TA_CENTER))])
    t = Table(rows, colWidths=[0.78 * W])
    ts = [("ALIGN", (0, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for i in range(0, len(rows), 2):
        ts += [("BOX", (0, i), (0, i), 0.8, ACCENT), ("BACKGROUND", (0, i), (0, i), LIGHT),
               ("TOPPADDING", (0, i), (0, i), 6), ("BOTTOMPADDING", (0, i), (0, i), 6)]
    t.setStyle(TableStyle(ts))
    story.append(KeepTogether([t, Spacer(1, 8)]))


# =====================================================================================
# COVER
# =====================================================================================
story.append(Spacer(1, 38 * mm))
story.append(Paragraph("EdgeLLM-100M", ParagraphStyle("ct", fontName="Sans-Bold", fontSize=34, leading=40,
                                                      textColor=ACCENT)))
story.append(Paragraph("Documentation", ParagraphStyle("cs", fontName="Sans", fontSize=18, leading=24,
                                                           textColor=INK, spaceBefore=4)))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph(
    "Data, tokenizer, model, training, Colab TPU setup, command sequences for the laptop and Colab, "
    "limitations, things to check, and next steps.",
    ParagraphStyle("cd", parent=st["body"], fontSize=11.5, leading=16, textColor=MUTED)))
story.append(Spacer(1, 14 * mm))
cov = [
    ["Model", "99,344,088-parameter decoder-only language model, trained from scratch, for on-device use"],
    ["Quality target", "SmolLM-135M / SmolLM2-135M"],
    ["Repository", "C:\\Work\\edgellm (GitHub: EdgeLLM-100M, keep private)"],
    ["Data", "185.0 GB of uint16 token files on the external SSD F:\\edgellm (46 files, with a manifest)"],
    ["Training plan", "184,254 steps ≈ 96.6B tokens on a Colab TPU v6e-1 (3–5 sessions)"],
    ["Status", "Data built and checked. Training <b>not started</b>. Nothing has run on a real TPU yet."],
    ["Document date", "17 December 2026 (config v11, FILTER_VERSION 10)"],
]
t = Table([[Paragraph(f"<b>{a}</b>", st["cell"]), Paragraph(b, st["cell"])] for a, b in cov],
          colWidths=[0.24 * W, 0.76 * W])
t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                       ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                       ("LINEABOVE", (0, 0), (-1, 0), 1.2, ACCENT)]))
story.append(t)
story.append(Spacer(1, 16 * mm))
story.append(Paragraph(
    "Sources: README.md, DOCUMENTATION.md, CLAUDE.md, colab/README.md, colab/START_HERE.md and the code itself. "
    "Where they disagree, the code wins; <font name='Mono'>src/edgellm_data/config.py</font> is the single "
    "source of truth for every number about the plan.", st["small"]))
story.append(NextPageTemplate("normal"))
story.append(PageBreak())

# TOC
story.append(Paragraph("Contents", st["h1"]))
toc = TableOfContents()
toc.levelStyles = [st["toc1"], st["toc2"]]
toc.dotsMinLevel = 0
story.append(toc)
story.append(PageBreak())

# =====================================================================================
H1("Read this first")
P("This page is the short version. Everything after it is detail.")
H2("Where things stand")
TABLE([
    ["Part", "State"],
    ["Data plan (<font name='Mono'>config.py</font>)", "Final, config v11. <font name='Mono'>python src\\edgellm_data\\config.py</font> prints CHECK: OK"],
    ["Tokenizer", "Trained and final: byte-level BPE, 32,768 tokens, 4.31 characters per token"],
    ["Training data", "Built: 185.0 GB, 46 files on F:\\edgellm, sha256 manifest made, no damage found by scan_zeros.py"],
    ["Smoke-test data", "Built: F:\\edgellm_smoke (150 / 30 / 20 steps of s1 / s2 / s3, ~0.2 GB + held-out)"],
    ["Model and training code", "Written; tested on CPU, including exact resume"],
    ["Colab TPU setup", "Written and tested on CPU, with a stand-in trainer and with the real train.py. <b>Not run on a TPU</b>"],
    ["Upload to Google Drive", "Next step"],
    ["Smoke test on the TPU", "Next step (~30–40 min, about 2 compute units)"],
    ["Full training run", "Not started (estimate 60–100 h, 250–400 compute units, 3–5 sessions)"],
    ["Benchmark eval, inference, export, fine-tuning", "Not written yet"],
], [0.32, 0.68])

H2("What was tested and what was not")
BOX("Tested (17 December 2026 review)", [
    "<font name='Mono'>config.py</font> check: CHECK: OK (shares sum to 100, shards and steps are whole numbers, "
    "the parameter count is 99,344,088, the pool rule holds).",
    "CPU tests re-run, all printed OK: test_normalize, test_filters, test_supply, test_build, test_build_pool, "
    "test_download, test_loader, colab/test_colab_train (stand-in trainer).",
    "<font name='Mono'>edgellm_code.zip</font> was rebuilt and compared byte for byte with src/, tools/, colab/ and START_HERE.md.",
    "The run arithmetic (steps, tokens, decay start, rows per source) was recomputed from config.py.",
], "ok")
BOX("Not tested", [
    "<b>Nothing has run on a real TPU.</b> Speed, HBM use, XLA compile time and checkpoint size are estimates "
    "until the smoke test.",
    "In the review, the torch tests (test_model, test_train, test_colab_train --real) were not re-run, "
    "because PyTorch could not be installed in the review environment. The project notes say they pass on the laptop; "
    "run them once more before the upload (commands in §9.1).",
    "<font name='Mono'>upload_to_drive.ps1</font> has only been read, never run (no PowerShell was available when it was written).",
    "The ~141 GB stage-1 copy from Drive to the Colab VM has never happened; the smoke test does not cover it.",
], "warn")

H2("The next five actions")
N([
    "On the laptop: run the full test list (§9.1), including <font name='Mono'>test_model</font>, "
    "<font name='Mono'>test_train</font> and <font name='Mono'>colab\\test_colab_train.py --real</font>.",
    "Upload the code zip <b>with an explicit path</b> (<font name='Mono'>-Zip .\\edgellm_code.zip</font>), "
    "then the smoke data, then the 185 GB of data (§9.2).",
    "Run the smoke test on a TPU v6e-1 (cells Settings, 1a–1d, 2a, 2b, 2c) and check it against the list in §10.2.",
    "Choose MICRO_TOKENS and CHECKPOINTING from the smoke results (the fastest setting with no out-of-memory error).",
    "Start the full run (Settings, 1a–1d, 3a, then 4), and repeat the same cells in every session until 3a says "
    "<i>training finished</i>.",
])

# =====================================================================================
H1("The project")
H2("Goal")
P("EdgeLLM-100M is a small decoder-only language model (the same family as GPT and Llama), trained from scratch "
  "for on-device use. The target is the quality of SmolLM-135M / SmolLM2-135M: factual, grammatical, "
  "well-structured English that stays coherent over long text, with up to 8,192 tokens of context.")
P("An earlier attempt trained on FineWeb-Edu 10BT plus the SmolLM2 data plus about 10% self-made reasoning data, "
  "and it got worse at writing long sentences. So this project puts most of its effort into <b>data quality and "
  "the data mix</b>, and into a <b>three-stage curriculum</b> that moves from short to long context.")
H2("The four parts")
TABLE([
    ["Part", "Where", "What it does"],
    ["Data plan", "src/edgellm_data/config.py", "Datasets, how much of each and in which stage; all model and optimizer numbers"],
    ["Data pipeline", "src/edgellm_data/*, tools/build_data.py", "Streams 11 datasets from Hugging Face, filters, cleans, tokenizes and writes token files"],
    ["Model and training", "src/edgellm_model/*, tools/train.py", "Model, optimizers and training loop (CPU, NVIDIA GPU, AWS Trainium, Google TPU via XLA)"],
    ["Colab setup", "colab/*", "Runs tools/train.py unchanged on a Colab TPU, with data and checkpoints on Google Drive"],
], [0.18, 0.34, 0.48])
story.append(CondPageBreak(105 * mm))
H2("The whole flow")
FLOW([
    ("11 public datasets on Hugging Face", "web, PDFs, books, synthetic textbooks, math, Python, Wikipedia, papers"),
    ("tools/build_data.py", "stream → filter → clean → language check → tokenize → route to stage → dedup → decontaminate"),
    ("F:\\edgellm\\build\\train\\s1|s2|s3\\&lt;source&gt;.bin  +  heldout\\&lt;source&gt;.bin", "uint16 token ids, 185 GB"),
    ("colab/manifest.py make  →  rclone upload", "size + sha256 of every file; copy to MyDrive/edgellm/"),
    ("Colab TPU v6e-1: colab/colab_train.py runs tools/train.py", "stage 1: 2,048-token rows → stage 2: 4,096 → stage 3: 8,192"),
    ("runs/main/final_ema.pt", "trained weights (also final_model.pt)"),
])

# =====================================================================================
H1("Datasets")
H2("Sources and Hugging Face datasets")
P("A <b>source</b> is one of the 11 categories in the plan. A source can be fed by several datasets "
  "(<b>readers</b>, defined in <font name='Mono'>src/edgellm_data/readers.py</font>).")
TABLE([
    ["Source", "Hugging Face dataset(s)", "Content", "Notes"],
    ["dclm", "mlfoundations/dclm-baseline-1.0-parquet", "High-quality filtered web pages", "language = en, language_score ≥ 0.90"],
    ["fineweb_edu", "HuggingFaceFW/fineweb-edu (sample-100BT)", "Educational web pages", "int_score ≥ 3 (safety check)"],
    ["cosmopedia", "HuggingFaceTB/smollm-corpus (cosmopedia-v2)", "Synthetic textbooks, stories, articles", "prompt column never used"],
    ["finepdfs_edu", "HuggingFaceFW/finepdfs-edu (eng_Latn)", "Educational documents extracted from PDFs", "page-level language check; is_truncated dropped"],
    ["pd_books", "common-pile/pre_1929_books_filtered + common-pile/library_of_congress (50/50)", "Public-domain books, mostly pre-1929", "OCR text; deduplicated together with Gutenberg"],
    ["gutenberg", "common-pile/project_gutenberg", "Project Gutenberg books", "licence header and footer removed"],
    ["open_books", "common-pile/doab (40%), pressbooks (35%), libretexts (25%)", "Open-access books and textbooks", "sections merged into whole books"],
    ["math", "HuggingFaceTB/finemath (finemath-3plus)", "Math web pages", "int_score ≥ 3"],
    ["code", "jon-tow/starcoderdata-python-edu", "Educational Python files", "text in content; int_score ≥ 3; <b>licence unverified</b>"],
    ["wikipedia", "wikimedia/wikipedia (20231101.en)", "English Wikipedia, Nov 2023", "list, disambiguation and list-like pages dropped"],
    ["papers", "common-pile/peS2o", "Open-access science papers", "fastText language check"],
], [0.15, 0.32, 0.24, 0.29])
P("<b>Tried and not used:</b> Institutional Books (non-commercial licence), Nemotron-CC-Math (gated), USGPO "
  "(templated bills), the full StarCoder Python-Edu (blob ids only, no text), finemath-4plus (kept only as a "
  "candidate; it is a subset of finemath-3plus).")

H2("The mix per stage")
P("Shares are percent of each stage's tokens (<font name='Mono'>config.SOURCES</font>). Token columns are what the "
  "<b>full</b> plan needs, in billions.")
TABLE([
    ["Source", "s1 %", "s2 %", "s3 %", "s1 B", "s2 B", "s3 B", "Total B"],
    ["dclm", "40", "25", "17", "28.13", "3.76", "2.56", "34.45"],
    ["fineweb_edu", "28", "17", "12", "19.69", "2.56", "1.80", "24.05"],
    ["cosmopedia", "8", "5", "7", "5.63", "0.75", "1.05", "7.43"],
    ["finepdfs_edu", "7.4", "28", "33", "5.20", "4.21", "4.96", "14.37"],
    ["pd_books", "3", "10", "14", "2.11", "1.50", "2.11", "5.72"],
    ["gutenberg", "0.5", "1.5", "2.5", "0.35", "0.23", "0.38", "0.95"],
    ["open_books", "0.1", "0.5", "0.5", "0.07", "0.08", "0.08", "0.22"],
    ["math", "5", "4", "5", "3.52", "0.60", "0.75", "4.87"],
    ["code", "2", "2", "2", "1.41", "0.30", "0.30", "2.01"],
    ["wikipedia", "3", "3", "3", "2.11", "0.45", "0.45", "3.01"],
    ["papers", "3", "4", "4", "2.11", "0.60", "0.60", "3.31"],
    ["<b>Total</b>", "100", "100", "100", "<b>70.33</b>", "<b>15.03</b>", "<b>15.03</b>", "<b>100.40</b>"],
], [0.2, 0.09, 0.09, 0.09, 0.13, 0.13, 0.13, 0.14])
P("Stage 1 is mostly web text, for broad knowledge. Stages 2 and 3 move towards long, well-written documents "
  "(PDFs, books, papers), so the model learns to use long context and to write long, coherent text.")

H2("Stages")
TABLE([
    ["Stage", "Row length", "Shards", "Planned tokens", "Planned steps", "Actual run steps", "Rows per step"],
    ["s1", "2,048", "131", "70.33B", "134,144", "<b>126,910</b> (66.54B tokens)", "256"],
    ["s2", "4,096", "28", "15.03B", "28,672", "28,672", "128"],
    ["s3", "8,192", "28", "15.03B", "28,672", "28,672", "64"],
    ["<b>Total</b>", "", "187", "100.40B", "191,488", "<b>184,254 (96.60B tokens)</b>", ""],
], [0.08, 0.11, 0.1, 0.15, 0.14, 0.29, 0.13])
P("A <b>shard</b> is 2<super>29</super> = 536,870,912 tokens (exactly 1 GiB as uint16) = 1,024 steps. Every step "
  "uses <b>524,288 tokens</b> in every stage.")
BOX("Why stage 1 is shorter than planned", [
    "DCLM's stage-1 file was stopped about 1.6B tokens short, to save build time.",
    "The loader never reuses data and keeps the mix exact, so stage 1 is shortened to what the files allow: "
    "126,910 steps. Stages 2 and 3 are complete.",
    "The Colab notebook does this by itself with <font name='Mono'>S1_STEPS = \"max\"</font>, and locks the plan "
    "in <font name='Mono'>runs/main/plan.json</font>. The LR decay stays the last 10B tokens (19,073 steps).",
])

H2("Was there enough data? (supply check)")
P("Before the build, <font name='Mono'>tools/supply_check.py</font> streamed 2,000 rows per dataset through the same "
  "filters as the build and estimated whether each source could fill its share in every stage. Long documents "
  "(needed for s2/s3) are the scarce resource. The final report, <font name='Mono'>supply_report/supply_report4.txt</font>, "
  "shows no shortfall. It ran without the fastText model (so its numbers are an upper bound), but this no longer "
  "matters: the build has finished and <font name='Mono'>check_build.py</font> confirmed every stage.")

# =====================================================================================
H1("How the data was built")
P("<font name='Mono'>tools/build_data.py</font> drives the build; <font name='Mono'>src/edgellm_data/build.py</font> "
  "does the per-document work. Each source's datasets are <b>streamed one file at a time</b> in a fixed random "
  "order (seed 0), so nothing is downloaded in full and the files used are spread over the whole dataset.")
H2("Filters and cleaning, in order")
P("Cheap checks come first; expensive ones only run on survivors. Every drop is counted under a reason code.")
N([
    "<b>Text exists</b> and is not blank (no_text).",
    "<b>Quality column:</b> int_score ≥ 3 for code, fineweb_edu and math.",
    "<b>Language from dataset columns:</b> dclm and fineweb_edu need language = en with score ≥ 0.90; finepdfs_edu "
    "needs full_doc_lid = eng_Latn with score ≥ 0.90 <b>and</b> at least 90% of labeled pages in English.",
    "<b>Source-specific cleaning</b> (cleaners.pre_clean): Gutenberg markers, credits and licence; OCR page "
    "furniture in pd_books; LibreTexts macros and page chrome; Wikipedia list and disambiguation pages; web chrome "
    "lines in dclm and fineweb_edu (navigation, cookies, share buttons, log-in, \"All rights reserved\"); truncated PDFs; "
    "StarCoder metadata line and licence header in code.",
    "<b>Normalization</b> (normalize.py, all sources): mojibake repair (ftfy), Unicode NFC, line endings, control/"
    "zero-width/bidi characters deleted, <b>special-token strings deleted</b>. For prose also: exotic spaces, "
    "straight quotes, \"...\", em dash, trimmed lines, at most one blank line in a row.",
    "<b>Checks after normalizing</b> (cleaners.post_clean): all-caps books dropped (> 60% upper case) and hard "
    "wraps joined; pd_books OCR noise (< 85% word-like tokens) and long-s OCR errors (> 0.4%); PDF OCR noise "
    "(< 80% for OCR-extracted, < 70% otherwise); list-like Wikipedia pages; auto-generated code, very long lines and "
    "data dumps.",
    "<b>fastText language check</b> for books, papers and open books: five 1,000-character slices at 10/30/50/70/90%, "
    "LaTeX/URLs/digits/symbols removed; kept if ≥ 60% of slices are English with probability ≥ 0.5. Needs "
    "<font name='Mono'>model\\language-id\\lid.176.bin</font>.",
    "<b>Length:</b> the document is tokenized and must fit at least one stage. Short-document sources (cosmopedia, "
    "math, code, wikipedia): 200 tokens. Long-document sources: 300 / 2,048 / 4,096 tokens for s1 / s2 / s3.",
])
H2("Which stage a document goes to (backward fill)")
B([
    "Long documents are scarce, so stages are filled <b>backward: s3 first, then s2, then s1</b>.",
    "A document may go to every stage whose minimum length it meets. Web-like sources (dclm, fineweb_edu, "
    "cosmopedia, math, code) also have a <b>stage-1 cap</b>: documents over 4,096 tokens are kept for s2/s3. "
    "Books, PDFs, papers and Wikipedia are exempt from the cap.",
    "The document goes to the first allowed stage that still needs tokens, and to <b>one stage only</b>.",
    "s2 and s3 take at most 65,536 tokens from one document; the rest of a very long book is unused.",
])
H2("Held-out, dedup, decontamination, writing")
B([
    "<b>Held-out:</b> about 1 in 85 documents (by content hash) goes to <font name='Mono'>build/heldout/&lt;source&gt;.bin</font>, "
    "until 20M tokens per source (or 2% of a small source).",
    "<b>Exact dedup:</b> a Bloom filter of content hashes, case- and whitespace-insensitive, ~0.1% false positives. "
    "Gutenberg and pd_books share one filter; every other source has its own. <b>No near-duplicate (MinHash) and no "
    "cross-source dedup.</b>",
    "<b>Benchmark decontamination:</b> the evaluation splits of HellaSwag, ARC-Easy, ARC-Challenge, PIQA, "
    "WinoGrande, OpenBookQA, CommonsenseQA, MMLU and GSM8K are turned into 20-token window hashes (windows that are "
    "mostly digits or punctuation are skipped). A matching training document of ≤ 8,192 tokens is dropped; in longer "
    "ones only the match ±256 tokens is cut out, keeping pieces of ≥ 512 tokens. Matches are logged to "
    "<font name='Mono'>build/state/contaminated_&lt;source&gt;.txt</font>.",
    "<b>Writing:</b> uint16 token ids; every document ends with token 0 (&lt;|endoftext|&gt;). Each source writes "
    "0.3% more than it needs.",
])
H2("Crash safety")
B([
    "After every dataset file, the output files are flushed and their byte sizes, counters and Bloom filter are "
    "saved to <font name='Mono'>build/state/&lt;source&gt;.json</font>. On restart, files are cut back to the saved size.",
    "If a file is <b>shorter</b> than its saved size (the drive lost data), the build stops instead of writing zeros.",
    "<font name='Mono'>tools/scan_zeros.py</font> finds damage: in a healthy file two zeros never follow each other and "
    "every id is below 32,768.",
    "Worker processes (<font name='Mono'>--workers</font>) and <font name='Mono'>--download</font> give byte-identical output (tested).",
])
H2("How training reads the data (loader.py)")
B([
    "Each stage has a fixed list of rows; <b>each row comes from one source</b>, and the row counts per source match "
    "the shares exactly.",
    "Sources are interleaved by a fixed random permutation (seed 1234); inside a source, windows of seq_len + 1 "
    "tokens are visited in a fixed random order. <b>No window is used twice</b> in a stage.",
    "<b>Batch N of a stage is always the same batch</b>, so the step number alone says where training is, and "
    "resuming is exact.",
    "Rows usually start mid-document, and attention may cross document boundaries inside a row "
    "(<font name='Mono'>CROSS_DOC_MASK = False</font>).",
])
H2("The final data")
TABLE([
    ["Item", "Value"],
    ["Location", "F:\\edgellm on the external SSD (override with EDGELLM_DATA)"],
    ["Files", "46 files, 185.0 GB: 33 training files (11 sources × 3 stages), 11 held-out files, tokenizer.json, meta.json"],
    ["Manifest", "F:\\edgellm\\manifest.json: size and SHA-256 of every file"],
    ["Damage check", "scan_zeros.py found no damage"],
    ["Largest stage 1 allowed", "126,910 steps (s2 and s3 complete)"],
    ["Biggest file", "build\\train\\s1\\dclm.bin, about 56 GB"],
    ["Smoke subset", "F:\\edgellm_smoke: 150 / 30 / 20 steps of s1 / s2 / s3 (~0.2 GB) + held-out + its own manifest"],
], [0.28, 0.72])

# =====================================================================================
H1("Tokenizer")
TABLE([
    ["Property", "Value"],
    ["Type", "Byte-level BPE (Hugging Face tokenizers), 32,768 tokens, min frequency 2"],
    ["Pre-split", "GPT-4 style, but <b>digits are split one per token</b> (helps arithmetic); runs of spaces stay together (code indentation)"],
    ["Normalizer", "None: the text is already normalized, and the tokenizer must round-trip exactly"],
    ["Efficiency", "4.31 characters per token overall (3.4–3.5 on math and code)"],
    ["Training sample", "~1.2B characters of cleaned text mixed like the run, math ×1.5 and code ×2; long documents give one window of at most 40,000 characters"],
    ["File", "F:\\edgellm\\tokenizer\\tokenizer.json (+ meta.json)"],
], [0.22, 0.78])
H2("Special tokens (ids 0–15)")
TABLE([
    ["Id", "Token", "Use"],
    ["0", esc("<|endoftext|>"), "Document separator, and both BOS and EOS (as in GPT-2 / SmolLM). The only special token in pretraining data"],
    ["1", esc("<|pad|>"), "Padding"],
    ["2–3", esc("<|im_start|>, <|im_end|>"), "Chat turns (later fine-tuning)"],
    ["4–5", esc("<think>, </think>"), "Reasoning (later fine-tuning)"],
    ["6–7", esc("<|tool_call|>, <|tool_result|>"), "Tool use (later fine-tuning)"],
    ["8–15", esc("<|reserved_0|> … <|reserved_7|>"), "Spare, so new formats need no retraining"],
], [0.08, 0.34, 0.58])
P("Normalization deletes all of these strings from training text, so they only appear where the pipeline puts them.")

# =====================================================================================
H1("Model")
P("<font name='Mono'>src/edgellm_model/model.py</font>. All sizes come from <font name='Mono'>config.py</font>.")
H2("Size")
TABLE([
    ["Setting", "Value"],
    ["Layers", "24"],
    ["Width (d_model)", "512"],
    ["Attention", "Grouped-query: 8 query heads, 2 key/value heads, 64 dims per head"],
    ["FFN", "512 → 2,176 → 512 with squared ReLU (relu(x)²), no gating"],
    ["Vocabulary", "32,768, tied input/output embedding"],
    ["Per-Layer Embeddings (PLE)", "16 dims per layer per token (Gemma-3n style)"],
    ["Max context", "8,192"],
    ["Parameters", "<b>99,344,088</b> (checked by config.check() and train.py)"],
], [0.3, 0.7])
H2("Where the parameters are")
TABLE([
    ["Part", "Parameters"],
    ["Token embedding (also the output layer)", "16,777,216"],
    ["PLE table (32,768 × 24 × 16)", "12,582,912"],
    ["PLE context projection", "196,608"],
    ["Attention matrices (24 × 655,360)", "15,728,640"],
    ["FFN matrices (24 × 2,228,224)", "53,477,376"],
    ["Norms, gates, PLE adapters, value mixes (24 × 24,201)", "580,824"],
    ["Final norm", "512"],
    ["<b>Total</b>", "<b>99,344,088</b>"],
], [0.7, 0.3])
P("About 70.0M parameters are outside the embedding and PLE tables. The 144 attention and FFN matrices "
  "(69,206,016 parameters) are trained with Muon; the other 30,138,072 with AdamW.")
H2("One forward pass")
N([
    "<b>Embedding</b> × √512 (Gemma convention).",
    "<b>Per-layer inputs</b>: for every layer a 16-number vector per token = (PLE table lookup × √16 + "
    "RMS-normalized projection of the embedding) ÷ √2.",
    "<b>Each of the 24 layers</b>: (a) PLE adapter: normalized residual → 16 dims (GELU) × the layer's PLE vector → "
    "back to 512 → RMSNorm (gain starts at 0.1) → added; (b) attention: x + gate_a · post_norm(attn(pre_norm(x))); "
    "(c) FFN: x + gate_f · post_norm(ffn(pre_norm(x))). Sandwich norms and per-channel residual gates (start at 1.0) "
    "keep the residual stream stable.",
    "<b>Final RMSNorm</b>, then logits through the tied embedding matrix.",
])
H2("Attention")
B([
    "<b>Global layers 4, 8, 12, 16, 20, 24:</b> causal over the whole row, no position encoding (NoPE).",
    "<b>All other layers are local:</b> each token sees itself and the 511 tokens before it, with RoPE "
    "(theta 10,000, fp32). Local attention runs in blocks of 512, so its memory grows linearly with length.",
    "QK-norm on every head; per-head sigmoid output gate (bias starts at 2.0, ≈ 0.88 open).",
    "<b>Value residual:</b> layers 2–24 mix their values with layer 1's, v = (1 − a)·v + a·v<sub>1</sub>, a learnable, starts at 0.5.",
])
H2("Numerics and loss")
B([
    "Residual stream in fp32; norms, softmax and RoPE in fp32; matrix products in bf16 (autocast).",
    "All matrices and embeddings start from N(0, 0.02), no depth scaling.",
    "Loss = cross-entropy + z-loss 1e-4 × mean(logsumexp²). The z-loss keeps the logits from growing.",
])

# =====================================================================================
H1("Training")
P("<font name='Mono'>tools/train.py</font>. The same command starts a run or resumes it.")
H2("Recipe")
TABLE([
    ["Item", "Value"],
    ["Batch", "524,288 tokens per step in every stage"],
    ["Stage order", "s1 (2k rows) → s2 (4k) → s3 (8k)"],
    ["Muon (144 q/k/v/o/up/down matrices)", "lr 7e-4, Nesterov momentum 0.95, 5 Newton-Schulz steps in bf16, update × 0.2·√max(rows, cols), weight decay 0.1"],
    ["AdamW (everything else)", "lr 7e-4, betas (0.9, 0.95), eps 1e-8; weight decay 0.1 on matrices only; PLE table 2× lr and no decay; norms, gates, biases no decay"],
    ["LR schedule (WSD)", "Linear warmup 1,000 steps → constant → linear decay to 0 over the last 10B tokens (19,073 steps), inside s3"],
    ["EMA", "Decay 0.999, only during the LR decay; saved as final_ema.pt"],
    ["Gradient clip", "1.0 (clip rate logged)"],
    ["Precision", "bf16 autocast, fp32 master weights"],
], [0.3, 0.7])
H2("The actual run, step by step")
TABLE([
    ["Global steps", "What happens"],
    ["0 – 1,000", "Warmup (LR rises linearly to 7e-4); stage 1"],
    ["1,000 – 126,910", "Constant LR; stage 1 (2,048-token rows, 256 rows per step)"],
    ["126,910 – 155,582", "Constant LR; stage 2 (4,096-token rows, 128 rows per step)"],
    ["155,582 – 165,181", "Constant LR; stage 3 (8,192-token rows, 64 rows per step)"],
    ["165,181 – 184,254", "Linear LR decay to 0 (19,073 steps = 10B tokens), EMA on; stage 3"],
    ["184,254", "End: final_model.pt, final_ema.pt, evaluation of the EMA weights"],
], [0.3, 0.7])
H2("What happens each step")
N([
    "A background thread prefetches the next batches.",
    "The batch is split into micro-batches of <font name='Mono'>--micro-tokens</font> (gradient accumulation).",
    "Gradients are averaged over devices (with several devices), clipped, and Muon + AdamW step.",
    "EMA is updated during the decay.",
])
H2("Logging, evaluation and checkpoints")
TABLE([
    ["When", "What", "Where"],
    ["Every 10 steps (--log-every)", "loss, cross-entropy, lr, grad norm, clip rate, tokens/s, ema flag", "<out>/log.jsonl and console".replace("<", "&lt;").replace(">", "&gt;")],
    ["Every 500 steps (--stats-every)", "Residual size per layer, gate values, value mixes, PLE gains (early warning of instability)", "log.jsonl"],
    ["Every 1,000 steps and at stage ends (--eval-every)", "Held-out loss <b>per source</b> at 2k, 4k and 8k context (262,144 tokens per source and length)", "log.jsonl (event: eval)"],
    ["Every --ckpt-every steps (500 on Colab), stage ends, Ctrl+C/SIGTERM", "Checkpoint: model, both optimizers, EMA, step, RNG, model config, args, data fingerprint", "&lt;out&gt;/ckpt/step_XXXXXXX.pt"],
    ["End of run", "final_model.pt, final_ema.pt, eval of EMA weights", "&lt;out&gt;/"],
], [0.3, 0.45, 0.25])
B([
    "The <b>data fingerprint</b> is the size of every data file. If it changes, resuming is refused unless "
    "<font name='Mono'>--allow-data-change</font> is given.",
    "Estimated checkpoint size (computed from the parameter counts): about 0.85 GB before the decay and about "
    "1.2 GB with EMA (fp32 weights + Muon momentum + AdamW moments). The smoke test gives the real number.",
])
H2("Devices")
P("<font name='Mono'>--device cpu | cuda | xla</font>. XLA covers Google TPU and AWS Trainium (via torchrun). "
  "Tensor shapes are fixed, so XLA compiles one graph per shape.")
P("<b>Options meant for tests only:</b> --tiny, --stage-steps, --batch-tokens, --warmup, --decay-steps, "
  "--fp32-muon, --cpu-bf16. The Colab wrapper uses --stage-steps and --decay-steps 19073 on purpose, for the shortened stage 1.")

# =====================================================================================
H1("Training on a Colab TPU")
H2("Hardware and cost")
TABLE([
    ["Item", "Value"],
    ["Runtime", "Colab TPU v6e-1: 918 TFLOPS bf16, 32 GB HBM"],
    ["Cost", "About 4.1 compute units per hour"],
    ["Session limit", "At most 24 h; the wrapper stops cleanly after SESSION_HOURS (23)"],
    ["Software", "torch==2.9.0 (CPU build) + torch_xla[tpu]==2.9.0 (the last PyTorch/XLA release)"],
    ["Estimate (unverified)", "60–100 h of training, about 250–400 compute units, 3–5 sessions. The smoke test report (cell 2c) gives the real number"],
    ["Google Drive space", "About 210 GB: 185 GB of data + checkpoints (in practice a 2 TB Google One plan)"],
], [0.25, 0.75])
H2("Files in colab/")
TABLE([
    ["File", "Purpose"],
    ["START_HERE.md", "Short step-by-step guide (also at the top of edgellm_code.zip)"],
    ["README.md", "Details and troubleshooting"],
    ["EdgeLLM_Colab_TPU.ipynb", "The notebook"],
    ["colab_train.py", "Wrapper around tools/train.py: Drive restore, data copy, stage switching, sync, clean stop"],
    ["manifest.py", "make (laptop) / verify: size + SHA-256 of every data file"],
    ["make_smoke_subset.py", "Builds the small smoke-test dataset"],
    ["upload_to_drive.ps1", "rclone uploads: zip, code, smoke, data, check"],
    ["requirements-colab.txt", "torch 2.9.0 + torch_xla[tpu] 2.9.0"],
    ["tpu_check.py", "Checks that PyTorch/XLA sees the TPU; matmul speed test"],
    ["test_colab_train.py", "Tests the wrapper; --real also runs the real train.py on CPU"],
], [0.3, 0.7])
H2("Notebook cells")
TABLE([
    ["Cell", "Does", "When"],
    ["Settings", "Run name, MICRO_TOKENS (32,768), CHECKPOINTING (1), CKPT_EVERY (500), S1_STEPS (\"max\"), SESSION_HOURS (23)", "Every session, first"],
    ["1a", "Check the runtime: TPU, CPU, RAM, disk", "Every session"],
    ["1b", "Mount Drive and check the uploaded files", "Every session"],
    ["1c", "Unzip the code and install PyTorch/XLA", "Every session"],
    ["1d", "TPU check + matmul speed", "Every session"],
    ["1e", "Optional CPU tests", "Optional, first session"],
    ["2a", "Smoke part 1: steps 0 → 100", "Once"],
    ["2b", "Smoke part 2: empty local folder → restore from Drive → to the end of s1, s2, s3", "Once"],
    ["2c / 3b", "Report: tokens/s per stage, full-run hours and units, checkpoint size, loss curve", "After the smoke test, or any time"],
    ["3a", "<b>The real training</b>", "Every session"],
    ["4", "Flush Drive before disconnecting", "End of every session"],
], [0.11, 0.62, 0.27])
H2("What the wrapper does every session")
N([
    "<b>Resume:</b> copies the newest checkpoint from Drive whose SHA-256 matches; a damaged one is skipped.",
    "<b>Data:</b> copies only the current stage's data from Drive to the VM disk (or the RAM disk /dev/shm if the "
    "disk is too small), checking every file against the manifest while copying. s1 is about 141 GB; s2 and s3 "
    "about 30 GB each. Other stages get empty same-size placeholders, so the data fingerprint is the same in every session.",
    "<b>Train:</b> runs train.py to the end of the current stage, swaps in the next stage's data, and continues.",
    "<b>Sync</b> every 60 s: new checkpoints go to Drive (temporary name → rename → a .json with the SHA-256 marks "
    "it complete), with the log. Drive keeps the newest 2 plus one every 20,000 steps.",
    "<b>Clean stop</b> (checkpoint → sync) at SESSION_HOURS after the VM started, when a file named STOP appears "
    "in the Drive run folder, or when the training cell is interrupted once. A stage is not started with less than 30 min left.",
    "<b>Plan lock:</b> S1_STEPS = \"max\" works out the largest stage 1 (126,910) before copying anything, saves "
    "it to runs/&lt;run&gt;/plan.json, and later sessions refuse a different plan.",
    "<b>Compile cache:</b> an XLA persistent compile cache under /content/xla_cache.",
])
P("If a session dies suddenly, at most one checkpoint interval (500 steps) is lost; the next session resumes on its own.")
H2("Google Drive layout")
CODE(r"""
MyDrive/edgellm/
  edgellm_code.zip     the code (the notebook unzips it; upload it as it is)
  smoke/   manifest.json, build/..., tokenizer/...
  data/    manifest.json, build/train/s1|s2|s3/*.bin, build/heldout/*.bin, tokenizer/...
  runs/main/   plan.json, log.jsonl, ckpt/step_XXXXXXX.pt + .json,
               final_model.pt, final_ema.pt
  runs/smoke-1/ ...
""")

# =====================================================================================
H1("Command sequences")
P("All laptop commands are Windows PowerShell, run from <font name='Mono'>C:\\Work\\edgellm</font> with the venv "
  "active, unless a step says otherwise. Times are approximate.")
H2("9.1  Laptop: setup and tests (once, ~10 min)")
CODE(r"""
cd C:\Work\edgellm
python -m venv .venv                     # only if .venv does not exist yet
.venv\Scripts\activate
pip install -r requirements.txt          # UTF-16 file; pip on Windows reads it fine
$env:HF_HOME = "F:\hf_cache"             # in every new terminal (build / tokenizer only)
python src\edgellm_data\config.py        # must end with "CHECK: OK"   (seconds)
""")
P("Tests (CPU only, no data or network; each prints OK; a few minutes in total):")
CODE(r"""
python tools\test_normalize.py
python tools\test_filters.py
python tools\test_supply.py
python tools\test_build.py
python tools\test_build_pool.py
python tools\test_download.py
python tools\test_loader.py
python tools\test_model.py               # builds the full 99.3M model
python tools\test_train.py               # training loop + exact resume
python colab\test_colab_train.py --real  # wrapper + real train.py (~minutes)
""")

H2("9.2  Laptop: prepare and upload to Google Drive")
P("Steps 1–3 are already done for the current data; repeat them only if the data changes.")
N([
    "Smoke subset (minutes): <font name='Mono'>python colab\\make_smoke_subset.py --dst F:\\edgellm_smoke</font>",
    "Manifest (~85 min at ~37 MB/s; re-running continues): <font name='Mono'>python colab\\manifest.py make --root F:\\edgellm</font>",
    "Check the data fits the plan (seconds); should print about <font name='Mono'>s1 steps: 126910</font> and "
    "<font name='Mono'>s2/s3 OK</font> (command below).",
    "Install rclone (minutes), then open a new terminal: <font name='Mono'>winget install Rclone.Rclone</font>",
    "Connect rclone to the <b>training account's</b> Drive (once): <font name='Mono'>rclone config</font> — answers: "
    "n → gdrive → drive → Enter → Enter → 1 → Enter → n → y (sign in) → n → y → q",
    "Check the account and free space: <font name='Mono'>rclone about gdrive:</font>",
    "Upload the code zip (seconds), <b>with the explicit path</b> (see the box below).",
    "Upload the smoke data (minutes). The smoke test can start now.",
    "Upload the data (185 GB; ~8 h at 50 Mbit/s, ~23 h at 20 Mbit/s). If it stops, run the same line again.",
    "Optional: compare laptop vs Drive (reads everything again).",
])
CODE(r"""
# step 3 (ONE line; easiest to copy from DOCUMENTATION.md section 11.3)
python -c "import sys,json;sys.path[:0]=['colab','src'];import colab_train as CT;m=json.load(open(r'F:\edgellm\manifest.json'));print('s1 steps:',CT.max_stage_steps(m,'s1'));print([x for s in ('s2','s3') for x in CT.stage_shortfall(m,s,28672)] or 's2/s3 OK')"

# steps 7-10
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 zip -Zip .\edgellm_code.zip
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 smoke
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 data
powershell -ExecutionPolicy Bypass -File .\colab\upload_to_drive.ps1 check
""")
BOX("Why -Zip matters", [
    "Without <font name='Mono'>-Zip</font>, the script only looks for <font name='Mono'>edgellm_code.zip</font> at the "
    "top of each drive (e.g. <font name='Mono'>E:\\edgellm_code.zip</font>), not in C:\\Work\\edgellm. An older copy "
    "on the SSD would be uploaded silently.",
    "After any change in src/, tools/ or colab/, rebuild edgellm_code.zip (START_HERE.md at the top, plus src/, "
    "tools/, colab/, without __pycache__ or old_scripts) and upload it again.",
], "warn")
P("Plug the SSD straight into the computer (no hub) and don't move it during the upload. Mac/Linux uploads use plain "
  "rclone copy commands; see colab/START_HERE.md.")

H2("9.3  Colab: smoke test (once, ~30–40 min, ~2 units)")
N([
    "Open colab.research.google.com → File → Upload notebook → <font name='Mono'>colab\\EdgeLLM_Colab_TPU.ipynb</font>.",
    "Runtime → Change runtime type → <b>TPU v6e-1</b> → Save.",
    "Run <b>Settings</b> (leave the defaults).",
    "Run <b>1a</b> (seconds): note CPU count, RAM, and free space on /content and /dev/shm.",
    "Run <b>1b</b> (seconds): allow Drive access; all three paths should say ok.",
    "Run <b>1c</b> (~5 min): unzip the code, install torch 2.9.0 + torch_xla 2.9.0.",
    "Run <b>1d</b> (~1 min): should print a matmul speed of 600+ TFLOPS and \"TPU OK\".",
    "Run <b>2a</b>: trains steps 0 → 100 on the smoke data.",
    "Run <b>2b</b>: starts from an empty local folder, must print <font name='Mono'>restored step 100 (sha256 ok)</font>, "
    "then runs s1 → s2 → s3 to the end.",
    "Run <b>2c</b>: report. Save its output with the project notes.",
    "To compare settings: change MICRO_TOKENS (32,768 / 65,536) and/or CHECKPOINTING (1 / 0) <b>and</b> "
    "SMOKE_RUN_NAME (e.g. smoke-2), then run Settings, 2a, 2b, 2c again. Keep the fastest setting with no out-of-memory error.",
])
H2("9.4  Colab: full run (every session, until finished)")
N([
    "Runtime type TPU v6e-1. Run <b>Settings</b> (with the MICRO_TOKENS / CHECKPOINTING chosen from the smoke test; "
    "<b>never change S1_STEPS after the run has started</b>).",
    "Run <b>1a, 1b, 1c, 1d</b> (~5–10 min).",
    "Run <b>3a</b>. The first session prints <font name='Mono'>stage 1 shortened to 126,910 of 134,144 steps</font> "
    "and saves runs/main/plan.json. Each session copies the current stage's data first (s1 ~141 GB), then trains "
    "for up to ~23 h after the VM started. Keep the browser tab open.",
    "When 3a has finished, run <b>4</b> (flush Drive), then disconnect.",
    "Next session: exactly the same steps. Repeat until 3a says <i>training finished</i> (about 3–5 sessions).",
])
P("<b>To stop early:</b> press stop on cell 3a <b>once</b> (or put a file named STOP in MyDrive/edgellm/runs/main/), "
  "wait for \"final sync to Drive\", then run cell 4. A second interrupt stops at once and loses the steps since the "
  "last checkpoint. <b>Progress from any device:</b> MyDrive/edgellm/runs/main/log.jsonl is updated every minute; "
  "run cell 2c/3b in another session to plot it.")
P("<b>Result:</b> MyDrive/edgellm/runs/main/final_ema.pt (usually the better weights) and final_model.pt, plus "
  "log.jsonl and the 20,000-step checkpoints.")

H2("9.5  Training on other hardware (same code)")
CODE(r"""
# set EDGELLM_DATA to the folder that holds build/
# one NVIDIA GPU
python tools/train.py --device cuda --out runs/edgellm
# AWS Trainium, 2 NeuronCores
torchrun --nproc_per_node=2 tools/train.py --device xla --out /data/runs/edgellm
# for the shortened stage 1, add (and keep it the same for the whole run):
#   --stage-steps s1=126910,s2=28672,s3=28672 --decay-steps 19073
""")

H2("9.6  After an SSD disconnect")
N([
    "Stop any build or upload that is running.",
    "Reconnect the SSD as F:.",
    "Run <font name='Mono'>python tools\\scan_zeros.py --tail-gb 2 --unfinished</font> (seconds).",
    "If it finds no damage, run the same command again (a build with <font name='Mono'>--force</font> once; an upload as it was).",
])

H2("9.7  Rebuilding the data from scratch (reference only; days)")
P("Only if the data is lost. The result would not be byte-identical to the current data unless every dataset is unchanged on Hugging Face.")
CODE(r"""
# 1. download lid.176.bin to model\language-id\
#    https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
# 2. optional dataset checks (network)
python tools\peek_sources.py
python tools\supply_check.py --lid-model model\language-id\lid.176.bin
# 3. tokenizer (only to retrain: set TOKENIZER_FINAL = False first, back to True after)
python tools\train_tokenizer.py sample --lid-model model\language-id\lid.176.bin
python tools\train_tokenizer.py train
python tools\train_tokenizer.py eval
# 4. benchmark hashes
python tools\build_decontam.py
# 5. build (one source per terminal is fine; not gutenberg + pd_books together)
python tools\build_data.py --lid-model model\language-id\lid.176.bin
python tools\build_data.py --only finepdfs_edu --download --download-batch 3 `
    --download-dir C:\edgellm_tmp
python tools\build_data.py --status
# 6. check
python tools\scan_zeros.py --full
python tools\check_build.py
""")

# =====================================================================================
H1("Things to check")
H2("10.1  Before uploading")
B([
    "All ten tests in §9.1 print OK, and config.py prints CHECK: OK.",
    "<font name='Mono'>edgellm_code.zip</font> was rebuilt after the last code or notebook change (it was rebuilt on 17 Dec 2026).",
    "The manifest check in §9.2 step 3 prints s1 steps: 126910 and s2/s3 OK.",
    "<font name='Mono'>rclone about gdrive:</font> shows the <b>training</b> account, with at least ~210 GB free.",
    "No secrets will be committed (HF_TOKEN, rclone tokens, .env); .gitignore already covers data, checkpoints, .venv and model/.",
])
H2("10.2  Smoke test acceptance")
TABLE([
    ["Check", "Where", "Good result"],
    ["TPU works", "1d", "600+ TFLOPS bf16, \"TPU OK\""],
    ["Fits in memory at every length", "2a, 2b", "No \"Resource exhausted\" in s1, s2 <b>or s3 (8k)</b>"],
    ["Resume from Drive", "2b", "\"restored step 100 (sha256 ok)\", then s1 → s2 → s3"],
    ["Stage switches", "2b", "Data for s2 and s3 copied and checked; training continues"],
    ["Checkpoints on Drive", "2c", "Checkpoint .json files listed with their size (expect roughly 0.85–1.2 GB)"],
    ["Speed and cost", "2c", "tokens/s per stage; full-run hours and compute units. Compare with the 60–100 h estimate"],
    ["Loss", "2c plot", "Falls from about ln(32,768) ≈ 10.4 at the start; no NaN or sudden jumps"],
], [0.28, 0.14, 0.58])
H2("10.3  First real session")
B([
    "Cell 1a: free space on /content (the s1 data needs about 141 GB plus ~12 GB for checkpoints), or enough RAM for /dev/shm. "
    "The wrapper prints which one it chose (\"local data folder: ...\").",
    "The time of the s1 copy from Drive (printed in GB, MB/s and minutes). It happens again in every session spent in stage 1.",
    "3a printed the shortened stage 1 (126,910) and runs/main/plan.json exists on Drive.",
])
H2("10.4  During the full run (log.jsonl)")
TABLE([
    ["Signal", "Healthy", "Worrying"],
    ["loss / ce", "Falls smoothly; small bumps at stage switches are normal (longer rows, different mix)", "NaN, or a spike that does not recover within a few hundred steps"],
    ["clip_rate", "Low after warmup", "Stays high for a long time"],
    ["grad_norm", "Roughly stable", "Steady growth, or large jumps"],
    ["resid_rms (every 500 steps)", "Stable per layer", "One layer growing steadily"],
    ["held-out loss per source (every 1,000 steps)", "Falls for every source, at 2k, 4k and 8k", "One source rising (data or overfitting problem)"],
    ["Drive", "New checkpoint .json files appear; log.jsonl updates every minute", "Repeated \"Drive sync problem\" (usually Drive is full)"],
], [0.28, 0.38, 0.34])
H2("10.5  After the run")
B([
    "final_model.pt and final_ema.pt are on Drive, and the log ends with event \"done\" and an eval_ema record.",
    "Compare the EMA and raw held-out losses; use the better weights for evaluation.",
    "Keep a copy of the final weights and log.jsonl outside Colab.",
])

# =====================================================================================
H1("Limitations and risks")
TABLE([
    ["Area", "Limitation or risk", "Impact", "What to do"],
    ["Hardware", "<b>Never run on a real TPU.</b> Speed, HBM use, XLA compile behaviour unknown", "High", "Smoke test before anything else"],
    ["Hardware", "PyTorch/XLA 2.9 is the last release; Google's TorchTPU replaces it", "Medium", "If Colab drops torch_xla 2.9, train.py needs a TorchTPU device path"],
    ["Hardware", "Laptop uses torch 2.15, Colab torch 2.9. Code uses long-standing APIs only", "Low", "The TPU smoke test is the real check"],
    ["Memory", "Biggest memory users: fp32 logits + z-loss over the 32,768-token vocabulary for every token of a micro-batch, and 8k × 8k scores in the 6 global layers in s3", "Medium", "Watch s3 in the smoke test. MICRO_TOKENS applies to all stages, so a smaller value for s3 also slows s1/s2"],
    ["Colab", "Smoke test does not cover the ~141 GB s1 copy per session (disk or RAM disk)", "Medium", "Check cell 1a and the copy log in the first real session"],
    ["Colab", "Sessions end at 24 h; the run needs 3–5 sessions and someone to restart them", "Medium", "Same cells every session; at most 500 steps lost on a crash"],
    ["Cost", "60–100 h, 250–400 compute units, checkpoint size: estimates", "Medium", "Use the smoke-test report (2c)"],
    ["Data", "Stage 1 shorter than planned (96.6B instead of 100.4B tokens total)", "Low", "Accepted; the mix stays exact"],
    ["Data", "Only exact dedup; no near-duplicate (MinHash) or cross-source dedup (DCLM, FineWeb-Edu and FineMath overlap by an estimated few percent)", "Low–Med", "Candidate for a next run"],
    ["Data", "Held-out files deduplicated only within their own source, so held-out loss can be slightly optimistic", "Low", "Judge by trends, and by benchmarks later"],
    ["Data", "Attention crosses document boundaries inside a row (CROSS_DOC_MASK = False)", "Low", "Common in pretraining; a mask is a next-run option"],
    ["Data", "Decontamination: exact 20-token windows against 9 benchmarks; paraphrases are not caught", "Low", "Keep in mind when reading benchmark scores"],
    ["Licence", "<b>Python-Edu mirror (jon-tow/starcoderdata-python-edu) licence not verified</b>", "High for release", "Verify before releasing anything; keep the repo private until then"],
    ["Storage", "The data lives on one SSD that disconnects under long heavy load and reads at ~37 MB/s", "Medium", "Once on Drive, Drive is the backup; follow §9.6 after a disconnect"],
    ["Tooling", "requirements.txt is UTF-16 and includes unrelated packages", "Low", "Write a clean UTF-8 file"],
    ["Tooling", "upload_to_drive.ps1 checked by reading only; the zip mode only searches drive roots", "Low", "Use -Zip; watch the first run"],
    ["Tooling", "tools/rclone_smoke_test.py has a bug (capture_outputs); it and the OneDrive tools are old experiments", "None", "Remove during cleanup"],
    ["Missing", "No inference script, no benchmark evaluation, no edge export, no chat fine-tuning", "—", "See Next steps"],
], [0.11, 0.39, 0.12, 0.38])

# =====================================================================================
H1("Next steps")
N([
    "<b>Upload</b> the zip (with -Zip), the smoke data and the data to Google Drive (§9.2).",
    "<b>Smoke test</b> on the TPU (§9.3). Check speed per stage, memory (especially s3 at 8k) and checkpoint size. "
    "Try MICRO_TOKENS 32,768 vs 65,536 and CHECKPOINTING 1 vs 0; keep the fastest setting that does not run out of memory.",
    "<b>Full training</b> in 3–5 sessions (§9.4). In the first session, check the disk/RAM space and the time of the "
    "s1 copy. Watch log.jsonl as in §10.4.",
    "<b>Benchmark evaluation script</b> for checkpoints: HellaSwag, ARC-E/C, PIQA, WinoGrande, OBQA, CSQA, MMLU "
    "(and GSM8K), the same benchmarks the data was decontaminated against. Compare with SmolLM-135M.",
    "<b>Inference script:</b> load final_ema.pt and the tokenizer, and generate text.",
    "<b>Fine-tuning</b> for chat and reasoning, using the reserved special tokens (&lt;|im_start|&gt;, &lt;think&gt;, tool tokens).",
    "<b>Edge export:</b> quantization (int8 / int4) and a runtime format (e.g. ONNX, GGUF, TFLite) for the target devices.",
    "<b>Housekeeping:</b> verify the Python-Edu licence; write a clean UTF-8 requirements.txt; remove the old "
    "experiments (tools/onedrive_*.py, tools/rclone_smoke_test.py, old_scripts/); delete F:\\edgellm\\download_tmp "
    "and C:\\edgellm_tmp; commit the current docs (CLAUDE.md, README.md, DOCUMENTATION.md, colab changes) to git.",
    "<b>Optional data improvements for a next run:</b> near-duplicate and cross-source dedup, a document-boundary "
    "attention mask, finishing DCLM to the full stage 1.",
])

# =====================================================================================
H1("Repository and data reference")
H2("Repository files")
TABLE([
    ["Path", "What it is"],
    ["src/edgellm_data/config.py", "<b>Single source of truth</b>: stages, shares, length and language rules, special tokens, model sizes, optimizer constants, pool rule, check()"],
    ["src/edgellm_data/readers.py", "Which Hugging Face dataset, config and column feeds each source"],
    ["src/edgellm_data/filters.py", "Keep/drop decision with reason, cleaned text, token count, eligible stages; fastText wrapper; content hash"],
    ["src/edgellm_data/cleaners.py", "Source-specific cleaning and drop rules (thresholds at the top)"],
    ["src/edgellm_data/normalize.py", "Generic text normalization"],
    ["src/edgellm_data/code_prefix.py", "Strips the StarCoder metadata line"],
    ["src/edgellm_data/supply.py", "Backward-fill math for the supply check"],
    ["src/edgellm_data/build.py", "Build core: Bloom dedup, held-out, decontamination, routing, crash-safe writing"],
    ["src/edgellm_data/decontam.py", "20-token window hashes; benchmark matching and cutting"],
    ["src/edgellm_data/loader.py", "Training data loader (StageLoader, HeldoutLoader)"],
    ["src/edgellm_model/model.py", "The EdgeLLM model"],
    ["src/edgellm_model/optim.py", "Muon, AdamW groups, WSD schedule, EMA"],
    ["tools/build_data.py", "<b>Builds the data</b>"],
    ["tools/build_decontam.py", "Builds the benchmark hash set (decontam.npy)"],
    ["tools/train_tokenizer.py", "Trains the tokenizer (sample / train / eval)"],
    ["tools/train.py", "<b>Training</b>"],
    ["tools/check_build.py", "Checks the built data the way the loader sees it; prints sample rows"],
    ["tools/scan_zeros.py", "Damage scan of the token files"],
    ["tools/supply_check.py, peek_sources.py, lid_diagnose.py, profile_build.py", "Dataset checks and build profiling; their reports are supply_report/, peek_report.txt, lid_diagnose_report.txt"],
    ["tools/test_*.py, colab/test_colab_train.py", "Tests"],
    ["tools/onedrive_*.py, rclone_smoke_test.py, old_scripts/", "Old experiments and earlier versions (not used)"],
    ["colab/", "Colab TPU setup (§8)"],
    ["edgellm_code.zip", "src + tools + colab + START_HERE.md, uploaded to Drive"],
    ["model/language-id/lid.176.bin", "fastText language-id model, 126 MB, not in git"],
    ["requirements.txt", "Pinned laptop environment (UTF-16)"],
    ["README.md, DOCUMENTATION.md, CLAUDE.md, EdgeLLM_Documentation.pdf", "Documentation (this PDF summarizes them)"],
], [0.38, 0.62])
H2("Data drive (F:\\edgellm)")
TABLE([
    ["Path", "What it is"],
    ["build/train/s1|s2|s3/&lt;source&gt;.bin", "Training tokens (uint16, documents end with 0)"],
    ["build/heldout/&lt;source&gt;.bin", "Validation tokens"],
    ["build/state/&lt;source&gt;.json, bloom_&lt;group&gt;.bin", "Build progress and dedup filters (for resuming)"],
    ["build/state/contaminated_&lt;source&gt;.txt", "Examples of removed benchmark matches"],
    ["tokenizer/tokenizer.json, meta.json", "The tokenizer"],
    ["decontam/decontam.npy", "Benchmark window hashes"],
    ["manifest.json", "Size + SHA-256 of the 46 data files"],
    ["hf_cache/, download_tmp/", "Hugging Face cache and temporary downloads; can be deleted"],
    ["F:\\edgellm_smoke\\", "Smoke-test subset with its own manifest"],
], [0.42, 0.58])
H2("Environment")
TABLE([
    ["Item", "Value"],
    ["Data machine", "Windows, Python 3.12, PowerShell; repo C:\\Work\\edgellm, venv .venv, torch 2.15 (CPU is enough for tests)"],
    ["Environment variables", "HF_HOME=F:\\hf_cache; HF_TOKEN (only for gated or rate-limited downloads); optional EDGELLM_DATA, EDGELLM_TOKENIZER"],
    ["Colab", "Runtime Python; torch==2.9.0 + torch_xla[tpu]==2.9.0 (installed by cell 1c)"],
    ["rclone", "winget install Rclone.Rclone; remote named gdrive"],
], [0.25, 0.75])

# =====================================================================================
H1("Troubleshooting")
TABLE([
    ["Problem", "Fix"],
    ["config.py check is not OK", "A plan number was changed inconsistently; read the problem list it prints"],
    ["Build stops: \"data was lost (drive disconnect?)\"", "scan_zeros.py --tail-gb 2 --unfinished, fix that source, restart with --force"],
    ["Build says a lock file exists", "Another build of that group is running, or the last one crashed: add --force"],
    ["manifest.py make seems slow", "~85 min for 185 GB at ~37 MB/s; re-running continues (don't delete manifest.json)"],
    ["upload_to_drive.ps1 zip: \"Could not find edgellm_code.zip\"", "Pass -Zip .\\edgellm_code.zip"],
    ["Colab: \"Resource exhausted\"", "Lower MICRO_TOKENS, or keep CHECKPOINTING = 1; use a new SMOKE_RUN_NAME for the smoke test"],
    ["Colab: \"the data in manifest.json is too short for this plan\"", "Use S1_STEPS = \"max\". If s2/s3 are short, the upload is incomplete"],
    ["Colab: \"The plan must stay the same for the whole run\"", "S1_STEPS or the data changed after the start. Use the old setting, or a new RUN_NAME"],
    ["Colab: \"... after '--' would go to train.py only\"", "Stage lengths, --max-steps and --decay-steps must not go in EXTRA_ARGS"],
    ["Colab: \"manifest.json has no entry for ...\"", "The full manifest is not uploaded yet"],
    ["Colab: \"the copy on Drive does not match manifest.json\"", "Run upload_to_drive.ps1 data again, then check"],
    ["Colab: \"not enough space in ...\"", "Pass --local-data /dev/shm/edgellm_data to colab_train.py (before --)"],
    ["Colab: \"Drive sync problem (will retry)\"", "Usually Drive is full or briefly unreachable; training continues. Free space if it repeats"],
    ["Colab session died", "Run the same cells again; it resumes from the newest good checkpoint on Drive"],
    ["train.py: \"the data files changed since this run started\"", "A data file was changed or re-uploaded. Restore it, or (only if you know why) --allow-data-change"],
    ["torch_xla won't install, or no TPU found", "Check the runtime type. If Colab stopped supporting torch_xla 2.9, a TorchTPU path is needed"],
], [0.42, 0.58])

# =====================================================================================
H1("History of decisions")
TABLE([
    ["Version / date", "Decision", "Why"],
    ["config v2", "Stages in whole shards of 2^29 tokens; per-source language rules; Muon on exactly 144 matrices; code cut to 2%", "Clean step counts; one global language threshold did not fit all sources"],
    ["v3", "Page-level language check for FinePDFs; s1 = 131 shards; Institutional Books replaced by public-domain pd_books", "Licence; reach 100B tokens"],
    ["v4", "Code from the jon-tow Python-Edu mirror; math = FineMath-3+ only; USGPO dropped", "The original datasets had no text or were gated"],
    ["v5", "Backward fill (s3 → s2 → s1)", "Long documents are scarce"],
    ["v6", "s2/s3 take up to 65,536 tokens per document; open_books share cut, the rest to FinePDFs", "pd_books s1 was 2B short; few open books exist"],
    ["v7", "fastText \"majority of 5 slices\" rule; source cleaners added", "The old rule dropped 53% of LibreTexts and 41% of Pressbooks"],
    ["v8–v9", "More cleaners (long-s OCR, web chrome, code drops); Wikipedia list detection by prose share", "v8 dropped 25% of normal articles"],
    ["v10", "16 special tokens; tokenizer retrained", "Ready for fine-tuning without retraining the tokenizer"],
    ["v11", "Model architecture in config; parameter count checked", "Single source of truth"],
    ["Dec 2026", "Train on Colab TPU v6e-1 with data on Google Drive; new colab/ folder; existing code unchanged", "Cost; reuse the tested code"],
    ["Dec 2026", "DCLM stopped ~1.6B tokens early; stage 1 shortened to 126,910 steps", "Time; the loader cannot reuse data"],
    ["Dec 2026", "Smoke test cut to ~30 min (150/30/20 steps); XLA compile cache", "Cost"],
    ["17 Dec 2026", "Code review; docs updated (zip path, notebook numbers, known risks); this documentation PDF", "One complete reference document"],
], [0.14, 0.5, 0.36])

H1("Glossary")
TABLE([
    ["Word", "Meaning"],
    ["Token", "A piece of text (word, word part, digit, symbol); this tokenizer averages 4.31 characters per token"],
    ["Source", "One of the 11 data categories in the plan (e.g. dclm, math)"],
    ["Reader", "One Hugging Face dataset that feeds a source"],
    ["Stage", "One of the three training phases: s1 (2,048-token rows), s2 (4,096), s3 (8,192)"],
    ["Row", "One training example: a fixed-length window of tokens, from one source"],
    ["Step", "One optimizer update: 524,288 tokens"],
    ["Shard", "Planning unit of 2^29 tokens = 1 GiB as uint16 = 1,024 steps"],
    ["Held-out", "Documents never trained on, used for the validation loss"],
    ["Decontamination", "Removing benchmark text from the training data"],
    ["Checkpoint", "Saved training state to resume from"],
    ["EMA", "Exponential moving average of the weights; usually slightly better at the end"],
    ["Manifest", "manifest.json: size and SHA-256 of every data file"],
    ["WSD", "Warmup–stable–decay learning-rate schedule"],
    ["PLE", "Per-Layer Embeddings: a small extra embedding per layer per token (Gemma-3n style)"],
    ["NoPE", "No position encoding (used in the global attention layers)"],
    ["Muon", "Optimizer that orthogonalizes the update of each weight matrix"],
], [0.2, 0.8])

out = sys.argv[1] if len(sys.argv) > 1 else "EdgeLLM_Documentation.pdf"
doc = Doc(out)
doc.multiBuild(story)
print("written", out)
