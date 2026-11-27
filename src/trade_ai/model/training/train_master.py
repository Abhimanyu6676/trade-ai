"""Select a training runner and forward its training options."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence

from trade_ai.model.training.train_master_multiThread_helper import (
    TrainingMode,
    select_training_mode,
)

RUNNER_MODULES: dict[TrainingMode, str] = {
    "singleThread": "trade_ai.model.training.train_master_singleThread",
    "multiThread": "trade_ai.model.training.train_master_multiThread",
}


def main(argv: Sequence[str] | None = None) -> int:
    """Choose the requested execution mode and return that runner's exit status."""
    # Keep mode parsing here small; the selected runner owns all training behavior.
    arguments = list(sys.argv[1:] if argv is None else argv)
    mode, training_arguments = select_training_mode(arguments)
    if mode is None:
        print("Training mode selection cancelled.", file=sys.stderr)
        return 1

    # Run the selected module as a separate process so its existing CLI stays unchanged.
    return subprocess.run(
        [sys.executable, "-m", RUNNER_MODULES[mode], *training_arguments],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
