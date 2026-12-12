#!/usr/bin/env python
"""Thin CLI wrapper around :mod:`tft_rl.cli.train_surrogate`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tft_rl.cli.train_surrogate import main  # noqa: E402

if __name__ == "__main__":
    main()
