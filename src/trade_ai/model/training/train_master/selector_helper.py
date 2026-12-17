"""Training command types, argument parsing, and interactive selection."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast, get_args

from InquirerPy.base.control import Choice
from InquirerPy.prompts.checkbox import CheckboxPrompt
from InquirerPy.prompts.confirm import ConfirmPrompt
from InquirerPy.prompts.list import ListPrompt

from trade_ai.model.modelTypes import (
    LONG_BASE_MODELS,
    MODEL_NAMES,
    PREDICTION_MODELS,
    SHORT_BASE_MODELS,
)
from trade_ai.model.training.train_master.util import literal_to_string_values

# DES-1 select training mode

TrainingMode = Literal["single_thread", "multi_thread"]


def select_training_mode(
    argv: Sequence[str],
) -> tuple[TrainingMode, list[str]]:
    """Select a runner mode and return the remaining arguments for that runner."""

    defaultMode: TrainingMode = "single_thread"

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mode_flags = parser.add_mutually_exclusive_group()
    mode_flags.add_argument("--single_thread", action="store_true")
    mode_flags.add_argument("--multi_thread", action="store_true")

    # Consume only mode flags so model and download options pass through unchanged.
    parsed, remaining_args = parser.parse_known_args(list(argv))
    if parsed.single_thread:
        return "single_thread", remaining_args
    if parsed.multi_thread:
        return "multi_thread", remaining_args

    # check if its a interactive shell call, if not pass default mode
    if not sys.stdin.isatty():
        return defaultMode, remaining_args

    # Interactive users choose sequential stages or concurrent direction workers.
    selected_mode = ListPrompt(
        message="How should training run?",
        choices=[
            Choice("single_thread", name="Single-thread (run stages sequentially)"),
            Choice("multi_thread", name="Multi-thread (run directions concurrently)"),
        ],
        default=defaultMode,
        instruction="(Use arrows to choose, then press enter)",
        raise_keyboard_interrupt=False,
        mandatory=True,
    ).execute()
    return cast(TrainingMode, selected_mode), remaining_args


# DES-1 select training models, and parse TrainingCommand


TrainingStages = PREDICTION_MODELS | Literal["all", "download"]
TrainingStages_tuple: tuple[TrainingStages, ...] = cast(
    tuple[TrainingStages, ...], literal_to_string_values(TrainingStages)
)


def _select_training_stages(
    selected_options: list[TrainingStages],
) -> list[TrainingStages]:
    """Show the terminal selector and return the user's checked options."""

    # Preselect options supplied on the command line for easy review and adjustment.
    selection = CheckboxPrompt(
        message="Choose model-training options",
        choices=[
            Choice(stage, enabled=stage in selected_options)
            for stage in TrainingStages_tuple
        ],
        instruction="(Use space to select, arrows to move, enter to confirm)",
        raise_keyboard_interrupt=False,
    ).execute()
    return cast(list[TrainingStages], selection or [])


def _parse_training_stages(
    argv: list[str], show_prompt: bool
) -> tuple[list[TrainingStages] | None, list[str]]:
    """Parse training flags and confirm the selection interactively when possible."""
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, description="Select model-training stages."
    )

    # Derive flags from the model type aliases to keep the CLI and contracts aligned.
    for stage in TrainingStages_tuple:
        parser.add_argument(f"--{stage}", action="store_true", dest=stage)

    # Resolve the command line before deciding whether an interactive prompt is useful.
    parsed, remaining_args = parser.parse_known_args(argv)

    cli_passed_options: list[TrainingStages] = [
        stage for stage in TrainingStages_tuple if getattr(parsed, stage)
    ]

    # Non-interactive runs cannot show a selector, so use any explicit flags as supplied.
    if not show_prompt or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return cli_passed_options or None, remaining_args

    # Always show the selector in a TTY; explicit flags are preselected for confirmation.
    return _select_training_stages(cli_passed_options) or None, remaining_args


@dataclass(frozen=True)
class TrainingCommand:
    """Describe which model stages and optional data download to run."""

    long_models: tuple[LONG_BASE_MODELS, ...] = ()
    short_models: tuple[SHORT_BASE_MODELS, ...] = ()
    train_meta_agent: bool = False
    download_data: bool = False


def parse_training_command(
    argv: list[str], show_prompt: bool = True
) -> tuple[TrainingCommand | None, list[str]]:
    """Convert selected CLI options into the stages executed by the runner."""

    selected_options, remaining_args = _parse_training_stages(argv, show_prompt)

    if not selected_options:
        return None, remaining_args

    # The all option intentionally includes the one-time history download.
    if "all" in selected_options:
        long_models, short_models = _split_training_directions(MODEL_NAMES)
        return TrainingCommand(
            long_models=long_models,
            short_models=short_models,
            train_meta_agent=True,
            download_data=True,
        ), remaining_args

    # Keep long and short specialists in their matching directional command fields.
    long_models, short_models = _split_training_directions(selected_options)
    return TrainingCommand(
        long_models=long_models,
        short_models=short_models,
        train_meta_agent="meta_ensemble" in selected_options,
        download_data="download" in selected_options,
    ), remaining_args


def _split_training_directions(
    selected_options: Sequence[TrainingStages],
) -> tuple[
    tuple[LONG_BASE_MODELS, ...],
    tuple[SHORT_BASE_MODELS, ...],
]:
    """Separate selected specialist names into direction-specific tuples."""
    # Filter against each direction's Literal so command fields retain their types.
    long_models = cast(
        tuple[LONG_BASE_MODELS, ...],
        tuple(
            option
            for option in selected_options
            if option in get_args(LONG_BASE_MODELS)
        ),
    )
    short_models = cast(
        tuple[SHORT_BASE_MODELS, ...],
        tuple(
            option
            for option in selected_options
            if option in get_args(SHORT_BASE_MODELS)
        ),
    )
    return long_models, short_models


# DES-1


def select_training_resume_option(
    argv: list[str], show_prompt: bool = True
) -> tuple[bool, list[str]]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--resume", action="store_true")

    args, remaining_args = parser.parse_known_args(argv)

    if args.resume:
        return True, remaining_args

    if show_prompt and sys.stdin.isatty() and sys.stdout.isatty():
        resume = ConfirmPrompt(
            message="Resume training from the last checkpoint if exists?",
            default=False,
        ).execute()
        return bool(resume), remaining_args

    return False, remaining_args
