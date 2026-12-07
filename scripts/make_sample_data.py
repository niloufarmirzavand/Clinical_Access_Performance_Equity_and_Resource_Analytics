#!/usr/bin/env python3
"""
Regenerate the synthetic sample data in data/.

    python scripts/make_sample_data.py            # default seed
    python scripts/make_sample_data.py --seed 7   # a different synthetic cancer center

Same as `python -m careaccess generate`. Kept as a script so the data can be
rebuilt without installing the package.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from careaccess.cli import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(["generate", "--out", str(ROOT / "data")] + args))
