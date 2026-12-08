"""Select a training runner and forward its training options."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from trade_ai.environmentLoader import load_environment
from trade_ai.logger import logger
from trade_ai.model.training.train_master.helper import (
    select_training_mode,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Choose a training runner and invoke it within this process."""
    # Keep mode parsing here small; the selected runner owns all training behavior.
    logger.highlight("Test highlight message")
    logger.highlight2("Test highlight2 message")

    arguments = list(sys.argv[1:] if argv is None else argv)
    mode, training_arguments = select_training_mode(arguments)
    if mode is None:
        print("Training mode selection cancelled.", file=sys.stderr)
        return 1

    # Load shared settings before calling either coordinator or an internal worker.
    load_environment()

    # Import the normal module directly so the selected runner shares this process.
    if mode == "singleThread":
        from trade_ai.model.training.train_master.sequence_runner import main as run

        return run(training_arguments)

    # Import the parallel runner only when selected, keeping mode startup lightweight.
    from trade_ai.model.training.train_master.parallel_runner import main as run

    return run(training_arguments)


if __name__ == "__main__":
    raise SystemExit(main())
