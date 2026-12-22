"""Run selected model-training stages in the current process."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Protocol

from trade_ai.db.main import model_training_data_db, training_session_data_db
from trade_ai.db.schema import ModelTrainingDataSchema
from trade_ai.db.store_helper import initiate_n_fetch_store
from trade_ai.environmentLoader import load_environment
from trade_ai.logger import logger
from trade_ai.model.modelTypes import BASE_MODELS
from trade_ai.model.training.train_master.selector_helper import (
    TrainingCommand,
    parse_training_command,
    select_training_resume_option,
)
from trade_ai.model.training.train_master.util import (
    literal_to_string_values,
    log_duration,
    safe_stage,
)

MODEL_TRAINERS: dict[BASE_MODELS, Callable[..., bool]] = {}

# Enforce LightGBM before GRU within each directional group.
FAMILY_PRIORITY: dict[str, int] = {
    "lgb": 0,
    "gru": 1,
}


class TrainerFunc(Protocol):
    def __call__(
        self, *, model_data: ModelTrainingDataSchema | None = None
    ) -> bool: ...


def register_trainer(
    model_name: BASE_MODELS,
) -> Callable[[TrainerFunc], TrainerFunc]:
    """Register a specialist training function by its model name."""

    def decorator(func: TrainerFunc) -> TrainerFunc:
        if model_name in MODEL_TRAINERS:
            raise ValueError(f"Trainer already registered for {model_name}")
        MODEL_TRAINERS[model_name] = func
        return func

    return decorator


@register_trainer("long_lgb")
def _run_long_lgb(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    from trade_ai.model.training.long.train_long_lgb import train_long_lgb

    if not train_long_lgb(model_data=model_data):
        logger.warning("Long LightGBM did not pass its validation gate.")
        return False
    return True


@register_trainer("long_gru")
def _run_long_gru(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    from trade_ai.model.training.long.train_long_gru import train_long_gru

    train_long_gru(epochs=20)
    return True


@register_trainer("short_lgb")
def _run_short_lgb(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    from trade_ai.model.training.short.train_short_lgb import train_short_lgb

    if not train_short_lgb(model_data=model_data):
        logger.warning("Short LightGBM did not pass its validation gate.")
        return False
    return True


@register_trainer("short_gru")
def _run_short_gru(*, model_data: ModelTrainingDataSchema | None = None) -> bool:
    from trade_ai.model.training.short.train_short_gru import train_short_gru

    train_short_gru(epochs=20)
    return True


def _validate_registered_trainers() -> None:
    """Fail fast at import time if any BASE_MODELS member lacks a trainer."""
    expected_models = set(literal_to_string_values(BASE_MODELS))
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
    """Run selected training stages in the current process."""

    @safe_stage("Training run failed.")
    def run(self, command: TrainingCommand, resume_training: bool = False) -> bool:
        """Download requested data and execute the selected training stages."""
        has_base_models = bool(command.long_models or command.short_models)
        has_training_stages = has_base_models or command.train_meta_agent

        # region[c1] DES: Finish download-only requests immediately, and reject commands with no selected work.
        if not has_training_stages:
            return self._download_data() if command.download_data else False

        # Do not invoke the timed downloader stage unless the user requested it.
        if command.download_data:
            self._download_data()
        # endregion

        # region[c2] DES: check active training version/data and match versions
        activeTrainingSessionVersion, activeTrainingSessionData = (
            initiate_n_fetch_store()
        )

        if not activeTrainingSessionVersion or not activeTrainingSessionData:
            logger.info("Training Data cannot be fetched, fix manually")
            return False

        self.activeTrainingSessionVersion = activeTrainingSessionVersion
        self.activeTrainingSessionData = activeTrainingSessionData

        base_training_succeeded = True

        if not self.activeTrainingSessionData:
            logger.error("error while fetching/setting-up training model stage")
            return False
        # endregion[c2]

        # Run long group first (lgb -> gru), then short group (lgb -> gru).
        # long_succeeded = self._train_direction_group("Long", command.long_models)
        # short_succeeded = self._train_direction_group("Short", command.short_models)
        # base_training_succeeded = long_succeeded and short_succeeded

        # region[c3] DES: train base models available in Training command
        for index, model_name in enumerate(training_session_data_db.stage_order):
            if model_name in command.long_models or model_name in command.short_models:
                logger.info(
                    f"Model to be trained : {index} - {model_name}. checking model training status"
                )
                can_train = False
                model_data = model_training_data_db.get(
                    doc_id=f"{activeTrainingSessionVersion.ACTIVE_UNIQUE_VERSION}_{model_name}"
                )
                logger.info(
                    f"model_data == {model_data.model_dump_json(indent=2) if model_data else None}"
                )
                if not model_data:
                    can_train = True
                elif model_data.model_training_status == "IN_PROGRESS":
                    if resume_training:
                        can_train = True
                    else:
                        raise RuntimeError(
                            f"{model_name} training is mid training session, it can be resumed, or else delete the record manually"
                        )
                else:
                    logger.info(
                        f"{model_name} Model training is {model_data.model_training_status}. If you want to start over, manually delete the model_data"
                    )
                if can_train:
                    base_training_succeeded = self._train_base_model(
                        model_name=model_name, model_data=model_data
                    )
            # endregion[c3]

        # region[c4] DES: train meta/PPO model
        meta_training_succeeded = True
        if command.train_meta_agent:
            if has_base_models and not base_training_succeeded:
                logger.warning(
                    "Skipping PPO because at least one selected base model failed."
                )
                meta_training_succeeded = False
            else:
                meta_training_succeeded = self._train_meta_agent()

        return base_training_succeeded and meta_training_succeeded
        # endregion[c4]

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
        self,
        *,
        direction_label: str,
        models: Sequence[BASE_MODELS],
        model_data: ModelTrainingDataSchema | None = None,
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

        return self._train_base_models(
            model_names=ordered_models, model_data=model_data
        )

    def _train_base_models(
        self,
        *,
        model_names: tuple[BASE_MODELS, ...],
        model_data: ModelTrainingDataSchema | None = None,
    ) -> bool:
        """Run each selected specialist and retain failures without skipping peers."""
        succeeded = True

        # Keep every requested model attempt independent so one failure does not skip others.
        for model_name in model_names:
            model_succeeded = self._train_base_model(
                model_name=model_name, model_data=model_data
            )
            succeeded = model_succeeded and succeeded

        return succeeded

    @safe_stage("Training failed for %s.", include_first_arg=True)
    @log_duration("Specialist training")
    def _train_base_model(
        self,
        *,
        model_name: BASE_MODELS,
        model_data: ModelTrainingDataSchema | None = None,
    ) -> bool:
        """Train one direction/family specialist and report whether it saved."""
        trainer = MODEL_TRAINERS.get(model_name)

        parts = model_name.split("_")
        model_direction, model_family = parts

        logger.info(f"now starting training for {model_direction}-{model_family}")

        if trainer is None:
            logger.error("No trainer registered for model: %s", model_name)
            return False

        succeeded = trainer(model_data=model_data)
        if succeeded:
            logger.info("Completed training for %s.", model_name)
        return succeeded

    @safe_stage("PPO training failed.")
    @log_duration("PPO meta-agent training")
    def _train_meta_agent(self) -> bool:
        """Train the shared PPO policy using current specialist predictions."""
        # Import the PPO stack only when its training stage is selected.
        from trade_ai.model.training.train_rl.main import train_meta_agent

        trained = train_meta_agent()
        if not trained:
            logger.warning("PPO did not pass its policy-selection baseline.")
        return trained


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the training selection and run it in the current process."""

    # Load shared settings before calling either coordinator or an internal worker.
    load_environment()

    # Use the provided arguments when called programmatically, or read the CLI arguments.
    args = list(sys.argv[1:] if argv is None else argv)
    command, remaining_args = parse_training_command(args or [], False)

    if command is None:
        print("Select at least one training option.", file=sys.stderr)
        return 1

    resume_training, _ = select_training_resume_option(remaining_args, False)
    # Return a process exit status so tmux records whether the training run succeeded.
    return 0 if TrainingRunner().run(command, resume_training) else 1


if __name__ == "__main__":
    raise SystemExit(main())
