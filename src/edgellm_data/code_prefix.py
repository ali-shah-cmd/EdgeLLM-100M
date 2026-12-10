"""Strip the StarCoder-style metadata line that some Python-Edu rows start with.

Seen in peek reports: no prefix, "<filename>path", and "<reponame>owner/repo".
Tags can also chain on one line ("<reponame>x<filename>y<gh_stars>n"), so the
rule accepts any combination of them, in any order, up to the first newline.
A real Python file never starts with "<", so rows without a tag are untouched.
"""
from __future__ import annotations

import re

_TAG_LINE = re.compile(r"^(?:<(?:reponame|filename|gh_stars)>[^\n<]*)+\n")


def strip_code_prefix(text: str) -> str:
    return _TAG_LINE.sub("", text, count=1)


if __name__ == "__main__":
    cases = {
        "import time\nx = 1": "import time\nx = 1",
        "<filename>a/b.py\n# -*- coding: utf8 -*-\nx = 1": "# -*- coding: utf8 -*-\nx = 1",
        "<reponame>owner/repo\nimport os": "import os",
        "<reponame>o/r<filename>p.py<gh_stars>3\nimport os": "import os",
        "": "",
    }
    for src, want in cases.items():
        got = strip_code_prefix(src)
        assert got == want, (src, got, want)
    print("OK")