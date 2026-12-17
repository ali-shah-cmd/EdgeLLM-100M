# ----------------------------------------------------------------------------------------------
# File: tools/test_normalize.py
# Test of the text normalization (normalize.py) on many small examples.
# How to run: python tools\test_normalize.py  (prints OK)
# ----------------------------------------------------------------------------------------------
"""Checks for edgellm_data.normalize. Run from the repo root:

    python tools\\test_normalize.py

Prints OK when every check passes; otherwise the first failing check stops it
with a message showing what was expected and what came out.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgellm_data import normalize as nm  # noqa: E402
from edgellm_data.normalize import normalize  # noqa: E402


# Test helper: prints "ok <name>" if `got` equals `want`, otherwise stops the test with FAIL and
# shows both.
def check(name, got, want):
    if got != want:
        raise SystemExit(f"FAIL {name}\n  got : {got!r}\n  want: {want!r}")
    print(f"ok   {name}")


# paragraph breaks are kept, runs of blank lines are capped at one
check("blank lines", normalize("a\n\n\n\n\nb"), "a\n\nb")
check("paragraph kept", normalize("a\n\nb"), "a\n\nb")
# leading and trailing whitespace (Cosmopedia starts with a space)
check("strip", normalize("  hello  \n"), "hello")
check("repeated spaces", normalize("a    b \t c"), "a b c")
check("line padding", normalize("a  \n   b"), "a\nb")
# quotes and ellipsis
check("curly quotes", normalize("It\u2019s \u201cfine\u201d\u2026"), 'It\'s "fine"...')
# exotic characters
check("nbsp and zero-width", normalize("a\u00a0b\u200bc\u00adx"), "a bcx")
check("control chars", normalize("a\x00b\x07c"), "abc")
# line endings and page breaks
check("crlf and form feed", normalize("a\r\nb\x0cc"), "a\nb\n\nc")
# special tokens must never survive into the training text
check("special token", normalize("x<|endoftext|>y"), "xy")
check("think and reserved tokens", normalize("a<think>b</think>c<|reserved_3|>d"), "abcd")
check("special token in code", normalize("x = '<|im_end|>'", kind="code"), "x = ''")
# dashes
check("dashes", normalize("word--word and a -- b"), "word\u2014word and a \u2014 b")
check("hyphen untouched", normalize("well-known 5-10"), "well-known 5-10")
# HTML
check("html", normalize("Tom &amp; Jerry<br>next<p>x</p>", strip_html=True), "Tom & Jerry\nnext\nx")
check("html off keeps tags", normalize("a <b>b</b>"), "a <b>b</b>")
# code keeps indentation, tabs and angle brackets
code = "def f():\n\treturn List<String>\n    x = 1\n"
check("code", normalize(code, kind="code"), code.strip("\n"))
# idempotence on a messy sample
messy = "  It\u2019s\u00a0\u201cok\u201d\u2026 \r\n\r\n\r\n\u200bnext--line \x0c page  "
once = normalize(messy)
check("idempotent", normalize(once), once)
# empty input
check("empty", normalize(""), "")
# mojibake repair needs the optional ftfy package
if nm.ftfy is not None:
    check("mojibake", normalize("caf\u00c3\u00a9"), "caf\u00e9")
else:
    print("skip mojibake (pip install ftfy to enable)")
print("OK")