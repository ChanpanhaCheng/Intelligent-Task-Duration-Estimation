"""Run the minilm-ridge evaluate entry point."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.experiment import evaluate, run_cli


if __name__ == "__main__":
    run_cli(evaluate, hybrid=False, results=HERE / "results")
