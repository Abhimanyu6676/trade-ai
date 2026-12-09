import functools
import time
from collections.abc import Callable
from typing import ParamSpec, get_args

from trade_ai.logger import logger

P = ParamSpec("P")


def safe_stage(
    error_message: str, *, include_first_arg: bool = False
) -> Callable[[Callable[P, bool]], Callable[P, bool]]:
    """Catch exceptions in a training stage, log them, and return False."""

    def decorator(func: Callable[P, bool]) -> Callable[P, bool]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> bool:
            # Preserve the stage result unless an exception needs conversion to failure.
            try:
                return func(*args, **kwargs)
            except Exception:  # noqa: BLE001 - preserve failure isolation for trainer stages.
                # Add the first argument when the stage message identifies a model.
                if include_first_arg and args:
                    logger.exception(error_message, args[0])
                else:
                    logger.exception(error_message)
                return False

        return wrapper

    return decorator


def log_duration(
    stage_label: str, *, include_first_arg: bool = False
) -> Callable[[Callable[P, bool]], Callable[P, bool]]:
    """Log how long a training or download stage takes to complete."""

    def decorator(func: Callable[P, bool]) -> Callable[P, bool]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> bool:
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            label = (
                f"{stage_label} ({args[0]})"
                if include_first_arg and args
                else stage_label
            )
            logger.info("%s finished in %.2fs (success=%s).", label, elapsed, result)
            return result

        return wrapper

    return decorator


def literal_to_string_values(type_alias: object) -> tuple[str, ...]:
    """Flatten nested Literal and union aliases into their string values."""
    values: list[str] = []

    # Union aliases can contain nested Literal aliases, so expand them recursively.
    for value in get_args(type_alias):
        if isinstance(value, str):
            values.append(value)
        else:
            values.extend(literal_to_string_values(value))

    # Keep the declared option order while removing duplicate values.
    return tuple(dict.fromkeys(values))
