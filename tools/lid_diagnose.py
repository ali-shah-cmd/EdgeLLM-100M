# ----------------------------------------------------------------------------------------------
# File: tools/lid_diagnose.py
# What it is for: a check made before the build: tries the language rules and the source
# cleaners on real rows and shows what they drop, with examples, so the rules could be tuned.
# Output: lid_diagnose_report.txt.
# How to run: see the docstring below (needs network and the fastText model).
# ----------------------------------------------------------------------------------------------
"""Check the language rule and the new cleaners on real rows before the build.

For each reader it streams a sample, runs filters.prepare() (cleaning and the
column rules), then for fastText sources compares the OLD rule (mean of 3
slices >= 0.90, no math stripping) with the NEW rule (config LangRule,
"majority" over 5 slices with LaTeX/digits removed). It prints:
  * drop reasons from cleaning (wiki_list, ocr_noise, all_caps, ...)
  * old vs new keep counts, and examples where they disagree
  * for pd_books: the OCR word-share distribution around OCR_MIN_WORD_SHARE
  * before/after snippets of the cleaned text, so you can eyeball the cleaners

Usage (from C:\\Work\\edgellm, venv active):
    python tools\\lid_diagnose.py --lid-model model\\language-id\\lid.176.bin
    python tools\\lid_diagnose.py libretexts pressbooks --docs 300 --lid-model ...
Saved to lid_diagnose_report.txt.
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
import supply_check as SC  # noqa: E402  (sets up sys.path for edgellm_data)
from edgellm_data import cleaners as CL  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data import readers as R  # noqa: E402

DEFAULT = ["gutenberg", "pd_books_filtered", "loc", "doab", "pressbooks", "libretexts", "papers", "wikipedia"]
lines: list[str] = []


# Prints a line and also keeps it for the report file.
def emit(s: str = "") -> None:
    print(s)
    lines.append(s)


# The OLD fastText rule (average English probability of 3 slices, without removing math), kept
# only to compare with the new rule.
def old_rule(lid: F.LanguageID, text: str) -> float:
    n = len(text)
    if n <= 3000:
        slices = [text]
    else:
        mid = n // 2
        slices = [text[:1000], text[mid - 500:mid + 500], text[-1000:]]
    scores = []
    for s in slices:
        s = " ".join(s.split())
        if s:
            lab, p = lid._top1(s)
            scores.append(p if lab == "__label__en" else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


# The first characters of a text, for showing examples.
def snip(text: str, n: int = 240) -> str:
    return repr(text[:n])


# Characters from the middle of a text, for showing examples.
def mid_snip(text: str, n: int = 240) -> str:
    m = len(text) // 2
    return repr(text[max(0, m - n // 2): m + n // 2])


# For one dataset: streams a sample, cleans it, counts drop reasons, compares the old and new
# language rules with examples where they disagree, and shows before/after cleaning snippets.
def diagnose(name: str, a, lid) -> None:
    rd = R.READERS[name]
    src = SC.CONFIG_SRC[rd.feeds]
    emit(f"\n===== {name} -> {rd.feeds}  ({rd.repo})")
    cfg, rows = SC.open_stream(rd, a)
    if rows is None:
        emit("  stream failed")
        return
    reasons: collections.Counter = collections.Counter()
    both = old_only = new_only = neither = 0
    disagree_new_drops, disagree_new_keeps = [], []
    shares, uppers = [], []
    shown_clean = 0
    n = 0
    for doc in SC.iter_docs(rows, rd):
        n += 1
        if n > a.docs:
            break
        raw = doc.get(rd.text_field)
        text, reason = F.prepare(src, doc, text_field=rd.text_field,
                                 min_int_score=a.code_min_int_score if src.name == "code" else None)
        if src.name == "pd_books" and isinstance(raw, str):
            norm = F.normalize(CL.drop_furniture_lines(raw))
            shares.append(CL.word_share(norm))
            uppers.append(CL.upper_share(norm))
        if reason:
            reasons[reason] += 1
            if a.show_drops and reasons[reason] <= 2 and isinstance(raw, str):
                emit(f"  [dropped {reason}] title={doc.get('title')!r} {mid_snip(raw)}")
            continue
        if shown_clean < a.show_clean and isinstance(raw, str):
            shown_clean += 1
            emit(f"  --- cleaned example {shown_clean}: {len(raw):,} -> {len(text):,} chars")
            emit(f"      raw start : {snip(raw)}")
            emit(f"      clean start: {snip(text)}")
            emit(f"      clean mid  : {mid_snip(text)}")
        if src.lang.kind != "fasttext" or lid is None:
            reasons["kept"] += 1
            continue
        old_ok = old_rule(lid, text) >= 0.90
        new_ok = F.fasttext_pass(lid, text, src.lang)
        if old_ok and new_ok:
            both += 1
        elif old_ok:
            old_only += 1
            if len(disagree_new_drops) < a.examples:
                disagree_new_drops.append(text)
        elif new_ok:
            new_only += 1
            if len(disagree_new_keeps) < a.examples:
                disagree_new_keeps.append(text)
        else:
            neither += 1
            if len(disagree_new_drops) < a.examples:  # also show what both rules drop
                disagree_new_drops.append(text)
    emit(f"  docs {min(n, a.docs):,}  config {cfg!r}")
    emit("  cleaning/column drops: " + (", ".join(f"{k} {v}" for k, v in reasons.most_common()) or "none"))
    if src.lang.kind == "fasttext" and lid is not None:
        total = both + old_only + new_only + neither
        if total:
            emit(f"  fastText on {total} cleaned docs: old keeps {both + old_only} ({100 * (both + old_only) / total:.0f}%), "
                 f"new keeps {both + new_only} ({100 * (both + new_only) / total:.0f}%) | "
                 f"both {both}, old only {old_only}, new only {new_only}, neither {neither}")
        for t in disagree_new_keeps:
            preds = [(lab.replace("__label__", ""), round(p, 2)) for lab, p in lid.slice_preds(t)]
            emit(f"    NEW KEEPS (old dropped) {preds}\n      {mid_snip(t, 300)}")
        for t in disagree_new_drops:
            preds = [(lab.replace("__label__", ""), round(p, 2)) for lab, p in lid.slice_preds(t)]
            emit(f"    NEW DROPS {preds}\n      {mid_snip(t, 300)}")
    if shares:
        cuts = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        emit("  OCR word share (pd_books): " + ", ".join(
            f"<{c}: {sum(s < c for s in shares)}" for c in cuts) + f"  of {len(shares)}  "
             f"(cut at {CL.OCR_MIN_WORD_SHARE})")
        emit(f"  upper-case share > {CL.ALL_CAPS_MAX_SHARE}: {sum(u > CL.ALL_CAPS_MAX_SHARE for u in uppers)} of {len(uppers)}")


# Reads the options, loads the fastText model and runs diagnose() for each chosen dataset, then
# saves the report.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--docs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=1000)
    ap.add_argument("--lid-model")
    ap.add_argument("--examples", type=int, default=4, help="disagreement examples per reader")
    ap.add_argument("--show-clean", type=int, default=2, help="cleaned examples per reader")
    ap.add_argument("--show-drops", action="store_true", help="print 2 examples per drop reason")
    ap.add_argument("--code-min-int-score", type=int, default=None)
    a = ap.parse_args()
    names = a.names or DEFAULT
    unknown = [n for n in names if n not in R.READERS]
    if unknown:
        raise SystemExit(f"Unknown reader(s) {unknown}")
    lid = F.LanguageID.load(a.lid_model) if a.lid_model else None
    if lid is None:
        emit("WARNING: no --lid-model, only cleaning is checked")
    for name in names:
        try:
            diagnose(name, a, lid)
        except Exception as e:  # one broken reader must not stop the others
            emit(f"  ERROR {type(e).__name__}: {e}")
    Path("lid_diagnose_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved lid_diagnose_report.txt")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
