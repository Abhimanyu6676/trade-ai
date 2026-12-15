"""Select a training runner and forward its training options."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from trade_ai.db.state_store import trainingStore
from trade_ai.environmentLoader import load_environment
from trade_ai.logger import logger
from trade_ai.model.training.train_master.selector_helper import (
    parse_training_command,
    select_training_mode,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Choose a training runner and invoke it within this process."""
    # Keep mode parsing here small; the selected runner owns all training behavior.
    # Load shared settings before calling either coordinator or an internal worker.
    load_environment()
    logger.info("fetching store state")
    state = trainingStore.getState()
    logger.info(f"trainingStore state : {state}")

    arguments = list(sys.argv[1:] if argv is None else argv)
    mode, training_arguments = select_training_mode(arguments)
    if mode is None:
        print("Training mode selection cancelled.", file=sys.stderr)
        return 1

    # Tmux worker arguments belong to the parallel runner, not the training-stage parser.
    if mode == "multiThread" and training_arguments[:1] == ["worker"]:
        from trade_ai.model.training.train_master.parallel_runner import (
            main as run_worker,
        )

        return run_worker(training_arguments)

    # Parse the remaining model/download flags once, then pass the command to its runner.
    training_command = parse_training_command(training_arguments)

    if training_command is None:
        logger.info("Select at-least 1 training stage to proceed")
        return 1

    # Run the selected coordinator in-process with the command already parsed above.
    if mode == "singleThread":
        from trade_ai.model.training.train_master.sequence_runner import TrainingRunner

        return 0 if TrainingRunner().run(training_command) else 1

    # Import the parallel runner only when selected, keeping mode startup lightweight.
    from trade_ai.model.training.train_master.parallel_runner import TrainingRunner

    return 0 if TrainingRunner().run(training_command) else 1


if __name__ == "__main__":
    raise SystemExit(main())
