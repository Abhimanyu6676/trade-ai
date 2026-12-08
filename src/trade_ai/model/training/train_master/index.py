"""Select a training runner and forward its training options."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from trade_ai.model.training.train_master.helper import (
    TrainingMode,
    select_training_mode,
)

RUNNER_COMMANDS: dict[TrainingMode, tuple[str, ...]] = {
    "singleThread": (
        "-m",
        "trade_ai.model.training.train_master.sequence_runner",
    ),
    # Python module names cannot represent the requested .py.py filename.
    "multiThread": (str(Path(__file__).with_name("parallel_runner.py.py")),),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Choose the requested execution mode and return that runner's exit status."""
    # Keep mode parsing here small; the selected runner owns all training behavior.
    arguments = list(sys.argv[1:] if argv is None else argv)
    mode, training_arguments = select_training_mode(arguments)
    if mode is None:
        print("Training mode selection cancelled.", file=sys.stderr)
        return 1

    # Run the selected coordinator separately so its CLI and exit status stay isolated.
    return subprocess.run(
        [sys.executable, *RUNNER_COMMANDS[mode], *training_arguments],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
