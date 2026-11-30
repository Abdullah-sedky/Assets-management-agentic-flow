"""Shortcut so `python orchestrator.py --profile moderate --no-llm` works from the repo root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from wealth_investor.orchestrator import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])
