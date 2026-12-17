# ----------------------------------------------------------------------------------------------
# File: tools/profile_build.py
# What it is for: finds out where the build spends its CPU time. Runs the exact per-document
# build steps on a few hundred rows under the Python profiler and prints the slowest functions
# and the speed in MB/s.
# How to run: python tools\profile_build.py dclm --docs 2000
# ----------------------------------------------------------------------------------------------
"""Where does the build spend its CPU time? Profiles the per-document work.

Downloads a few hundred rows of one reader first (not timed), then runs the
exact build steps on them under cProfile: filters.process_batch (cleaning,
normalize, fastText, tokenizing), doc_hash and decontamination. Prints the
slowest functions and the throughput in MB of text per second.

Usage (from C:\\Work\\edgellm, venv active):
    python tools\\profile_build.py dclm --docs 2000
    python tools\\profile_build.py pressbooks --docs 200 --lid-model model\\language-id\\lid.176.bin
"""
from __future__ import annotations

import argparse
import cProfile
import io
import itertools
import os
import pstats
import sys
import time
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
import supply_check as SC  # noqa: E402
from edgellm_data import config as C  # noqa: E402
from edgellm_data import filters as F  # noqa: E402
from edgellm_data import readers as R  # noqa: E402

os.environ.setdefault("HF_HOME", str(Path(C.DATA_ROOT) / "hf_cache"))


# Downloads some rows of one dataset (not timed), then profiles the build work on them and
# prints the results.
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("reader")
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--lid-model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-buffer", type=int, default=0)
    a = ap.parse_args()
    rd = R.READERS[a.reader]
    src = SC.CONFIG_SRC[rd.feeds]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(C.TOKENIZER_PATH))
    lid = F.LanguageID.load(a.lid_model) if a.lid_model else None
    if src.lang.kind == "fasttext" and lid is None:
        raise SystemExit("this source needs --lid-model")
    decon = None
    p = Path(C.DATA_ROOT) / "decontam" / "decontam.npy"
    if p.exists():
        from edgellm_data.decontam import Decontaminator

        decon = Decontaminator.load(p)
    print(f"downloading {a.docs} documents of {a.reader} (not timed) ...", flush=True)
    cfg, rows = SC.open_stream(rd, a)
    docs = list(itertools.islice(SC.iter_docs(rows, rd), a.docs))
    chars = sum(len(d.get(rd.text_field) or "") for d in docs)
    print(f"got {len(docs)} documents, {chars / 1e6:.1f} MB of text")

    # The work that is timed: filtering, tokenizing, hashing and benchmark matching of the
    # downloaded rows, in batches like the build.
    def work():
        for i in range(0, len(docs), 256):
            for r, ids in F.process_batch(src, docs[i:i + 256], tok, text_field=rd.text_field, lid=lid):
                if r.keep:
                    F.doc_hash(r.text)
                    if decon is not None:
                        decon.matches(ids[:65_536])

    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    work()
    prof.disable()
    secs = time.perf_counter() - t0
    print(f"\n{secs:.1f}s for {chars / 1e6:.1f} MB -> {chars / 1e6 / secs:.2f} MB/s of text "
          f"(profiling adds some overhead)\n")
    out = io.StringIO()
    pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(25)
    print(out.getvalue())
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
