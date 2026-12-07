"""full ZuCo 1.0+2.0: extract the ZuCo TSR files (ZuCo 1.0 task3-TSR, ZuCo 2.0 task3-TSR) with the unchanged EMBC3
word-table code. full ZuCo 1.0+2.0 uses the complete ZuCo corpus (user decision 2026-11-25); the TSR guard in
e2t/io_zuco.py is disabled for this process only - the EMBC3 file itself is not modified.
The 42 SR/NR files already extracted for EMBC3 are reused via symlinks in experiments/data/words.

  python experiments/build_words_tsr.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import e2t.io_zuco as io  # noqa: E402

def main():
    io.check_allowed = lambda path: None          # full ZuCo 1.0+2.0 only
    import build_words as bw  # noqa: E402

    bw.TASKS = (("zuco1.0", "task3-TSR"), ("zuco2.0", "task3-TSR"))
    sys.argv = [sys.argv[0], "--out", str(ROOT / "experiments" / "data" / "words"), "--workers", "4"]
    bw.main()


if __name__ == "__main__":
    main()
