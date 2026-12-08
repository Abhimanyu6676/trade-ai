# Ruff's module-name rule cannot represent the requested double .py suffix.
# ruff: noqa: N999
"""Coordinate selected model-training stages through tmux workers."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast, get_args

from trade_ai.environmentLoader import load_environment
from trade_ai.logger import logger
from trade_ai.model.modelTypes import BASE_MODELS, LONG_BASE_MODELS, SHORT_BASE_MODELS
from trade_ai.model.training.train_master.helper import (
    TrainingCommand,
    _literal_string_values,
    log_duration,
    parse_training_args,
    parse_training_command,
    safe_stage,
)
from trade_ai.model.training.train_master.tmux_helper import TmuxJob, TmuxJobManager

MODEL_TRAINERS: dict[BASE_MODELS, Callable[[], bool]] = {}

# Enforce LightGBM before GRU within each directional group.
FAMILY_PRIORITY: dict[str, int] = {
    "lgb": 0,
    "gru": 1,
}


def register_trainer(
    model_name: BASE_MODELS,
) -> Callable[[Callable[[], bool]], Callable[[], bool]]:
    """Register a specialist training function by its model name."""

    def decorator(func: Callable[[], bool]) -> Callable[[], bool]:
        if model_name in MODEL_TRAINERS:
            raise ValueError(f"Trainer already registered for {model_name}")
        MODEL_TRAINERS[model_name] = func
        return func

    return decorator


@register_trainer("long_lgb")
def _run_long_lgb() -> bool:
    from trade_ai.model.training.long.train_long_lgb import train_long_lgb

    if not train_long_lgb():
        logger.warning("Long LightGBM did not pass its validation gate.")
        return False
    return True


@register_trainer("long_gru")
def _run_long_gru() -> bool:
    from trade_ai.model.training.long.train_long_gru import train_long_gru

    train_long_gru(epochs=20)
    return True


@register_trainer("short_lgb")
def _run_short_lgb() -> bool:
    from trade_ai.model.training.short.train_short_lgb import train_short_lgb

    if not train_short_lgb():
        logger.warning("Short LightGBM did not pass its validation gate.")
        return False
    return True


@register_trainer("short_gru")
def _run_short_gru() -> bool:
    from trade_ai.model.training.short.train_short_gru import train_short_gru

    train_short_gru(epochs=20)
    return True


def _validate_registered_trainers() -> None:
    """Fail fast at import time if any BASE_MODELS member lacks a trainer."""
    expected_models = set(_literal_string_values(BASE_MODELS))
    missing_models = sorted(expected_models - MODEL_TRAINERS.keys())
    if missing_models:
        raise RuntimeError(
            f"Missing registered trainers for BASE_MODELS: {', '.join(missing_models)}"
        )


_validate_registered_trainers()


def _order_group_models(models: Sequence[BASE_MODELS]) -> tuple[BASE_MODELS, ...]:
    """Order a directional group so LightGBM runs before GRU."""
    return tuple(
        sorted(
            models,
            key=lambda name: FAMILY_PRIORITY.get(name.rsplit("_", maxsplit=1)[-1], 99),
        )
    )


class TrainingRunner:
    """Coordinate training stages in dedicated tmux sessions."""

    @safe_stage("Training run failed.")
    def run(self, command: TrainingCommand) -> bool:
        """Download requested data and execute the selected training stages."""
        has_base_models = bool(command.long_models or command.short_models)
        has_training_stages = has_base_models or command.train_meta_agent

        # Keep download-only behavior tied to the download worker's exit status.
        if not has_training_stages:
            if not command.download_data:
                return False
            manager = self._create_job_manager()
            download_job = manager.start("download", ["--stage", "download"])
            return manager.wait([download_job])["download"] == 0

        manager = self._create_job_manager()

        # Complete the optional download session before any trainer reads local ticker data.
        if command.download_data:
            download_job = manager.start("download", ["--stage", "download"])
            download_result = manager.wait([download_job])["download"]
            if download_result == 1:
                logger.warning(
                    "Some ticker downloads failed; continuing with available data."
                )
            elif download_result != 0:
                logger.error(
                    "Download worker terminated unexpectedly; skipping training."
                )
                return False

        # Start selected directions together; each worker preserves its internal model order.
        direction_jobs: list[TmuxJob] = []
        direction_start_failed = False
        expected_direction_count = int(bool(command.long_models)) + int(
            bool(command.short_models)
        )
        if command.long_models:
            try:
                direction_jobs.append(
                    manager.start(
                        "long",
                        [
                            "--stage",
                            "direction",
                            "--direction",
                            "Long",
                            "--models",
                            *command.long_models,
                        ],
                    )
                )
            except RuntimeError:
                logger.exception("Could not start the long direction worker.")
                direction_start_failed = True
        if command.short_models:
            try:
                direction_jobs.append(
                    manager.start(
                        "short",
                        [
                            "--stage",
                            "direction",
                            "--direction",
                            "Short",
                            "--models",
                            *command.short_models,
                        ],
                    )
                )
            except RuntimeError:
                logger.exception("Could not start the short direction worker.")
                direction_start_failed = True
        direction_results = manager.wait(direction_jobs)
        base_training_succeeded = (
            not direction_start_failed
            and len(direction_results) == expected_direction_count
            and all(code == 0 for code in direction_results.values())
        )

        meta_training_succeeded = True
        if command.train_meta_agent:
            if has_base_models and not base_training_succeeded:
                logger.warning(
                    "Skipping PPO because at least one selected base model failed."
                )
                meta_training_succeeded = False
            else:
                meta_job = manager.start("meta", ["--stage", "meta"])
                meta_training_succeeded = manager.wait([meta_job])["meta"] == 0

        return base_training_succeeded and meta_training_succeeded

    @staticmethod
    def _create_job_manager() -> TmuxJobManager:
        """Create a manager that stores logs under the repository run cache."""
        # Resolve the repository root from this module so tmux starts in a stable directory.
        repository_root = Path(__file__).resolve().parents[4]
        return TmuxJobManager(
            repository_root / ".run_cache" / "training-logs",
            working_directory=repository_root,
        )

    @staticmethod
    @log_duration("Data download")
    def _download_data() -> bool:
        """Download missing ticker history for a command that selected downloading."""
        # Keep the downloader import local so a download-only command avoids ML imports.
        from trade_ai.model.training.util import download_missing_stock_data

        failed_tickers = download_missing_stock_data()
        if not failed_tickers:
            return True

        # Training can still use all ticker histories that were downloaded successfully.
        logger.warning(
            "Continuing with available ticker data; downloads failed for: %s",
            ", ".join(failed_tickers),
        )
        return False

    def _train_direction_group(
        self, direction_label: str, models: Sequence[BASE_MODELS]
    ) -> bool:
        """Run a directional group (Long or Short) ordered as LightGBM then GRU."""
        ordered_models = _order_group_models(models)
        if not ordered_models:
            return True

        logger.info(
            "Starting %s group batch: %s",
            direction_label,
            ", ".join(ordered_models),
        )

        return self._train_base_models(ordered_models)

    def _train_base_models(self, model_names: tuple[BASE_MODELS, ...]) -> bool:
        """Run each selected specialist and retain failures without skipping peers."""
        succeeded = True

        # Keep every requested model attempt independent so one failure does not skip others.
        for model_name in model_names:
            model_succeeded = self._train_base_model(model_name)
            succeeded = model_succeeded and succeeded

        return succeeded

    @staticmethod
    @safe_stage("Training failed for %s.", include_first_arg=True)
    @log_duration("Specialist training")
    def _train_base_model(model_name: BASE_MODELS) -> bool:
        """Train one direction/family specialist and report whether it saved."""
        trainer = MODEL_TRAINERS.get(model_name)
        if trainer is None:
            logger.error("No trainer registered for model: %s", model_name)
            return False

        succeeded = trainer()
        if succeeded:
            logger.info("Completed training for %s.", model_name)
        return succeeded

    @safe_stage("PPO training failed.")
    @log_duration("PPO meta-agent training")
    def _train_meta_agent(self) -> bool:
        """Train the shared PPO policy using current specialist predictions."""
        # Import the PPO stack only when its training stage is selected.
        from trade_ai.model.training.train_rl.index import train_meta_agent

        trained = train_meta_agent()
        if not trained:
            logger.warning("PPO did not pass its policy-selection baseline.")
        return trained


def main(argv: Sequence[str] | None = None) -> int:
    """Run either the user-facing coordinator or an internal tmux worker."""
    # Load the repository environment for OpenAlgo and other configured services.
    load_environment()

    # Use the provided arguments when called programmatically, or read the CLI arguments.
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "worker":
        return _run_worker(args[1:])

    selected_options = parse_training_args(args)
    command = parse_training_command(selected_options or [])
    if command is None:
        print("Select at least one training option.", file=sys.stderr)
        return 1

    # Return a process exit status so tmux records whether the training run succeeded.
    return 0 if TrainingRunner().run(command) else 1


def _run_worker(argv: Sequence[str]) -> int:
    """Dispatch one internal stage and publish its exit code for the coordinator."""
    parser = argparse.ArgumentParser(description="Internal tmux training worker.")
    parser.add_argument(
        "--stage", choices=("download", "direction", "meta"), required=True
    )
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--direction", choices=("Long", "Short"))
    parser.add_argument(
        "--models", nargs="*", choices=_literal_string_values(BASE_MODELS)
    )
    args = parser.parse_args(list(argv))
    status = 2

    try:
        runner = TrainingRunner()
        if args.stage == "download":
            succeeded = runner._download_data()
        elif args.stage == "meta":
            succeeded = runner._train_meta_agent()
        else:
            if args.direction is None or not args.models:
                raise ValueError(
                    "Direction workers require a direction and at least one model."
                )
            direction_models = (
                get_args(LONG_BASE_MODELS)
                if args.direction == "Long"
                else get_args(SHORT_BASE_MODELS)
            )
            if any(model not in direction_models for model in args.models):
                raise ValueError(
                    f"Models do not belong to the {args.direction} direction."
                )
            succeeded = runner._train_direction_group(
                args.direction,
                cast(tuple[BASE_MODELS, ...], tuple(args.models)),
            )
        status = 0 if succeeded else 1
    except KeyboardInterrupt:
        # Record an interrupt as a conventional nonzero worker result for the parent.
        logger.warning("Training worker interrupted.")
        status = 130
    except Exception:  # noqa: BLE001 - always publish a failure result at the worker boundary.
        logger.exception("Training worker failed.")
        status = 2
    finally:
        # Publish the result atomically so the parent never reads a partial status value.
        args.status_file.parent.mkdir(parents=True, exist_ok=True)
        temporary_status = args.status_file.with_suffix(".status.tmp")
        temporary_status.write_text(f"{status}\n", encoding="utf-8")
        temporary_status.replace(args.status_file)

    return status


if __name__ == "__main__":
    raise SystemExit(main())
