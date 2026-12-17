"""Shared project logger configuration."""

import functools
import logging
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

# 1. Define a custom level number (25 sits between INFO=20 and WARNING=30)
HIGHLIGHT_LEVEL = 25
logging.addLevelName(HIGHLIGHT_LEVEL, "HIGHLIGHT")


class CustomLogger(logging.Logger):
    def highlight(self, message: str, *args, **kwargs) -> None:
        # check if custom level is enabled
        if self.isEnabledFor(HIGHLIGHT_LEVEL):
            # Format the message to stand out
            formatted_msg = f"\n{'=' * 40}\n★ {message} ★\n{'=' * 40}"
            # Pass it to the standard .info() method along with any extra args
            self._log(HIGHLIGHT_LEVEL, formatted_msg, args, **kwargs)


# Tell Python's logging module to use your custom class before calling getLogger
logging.setLoggerClass(CustomLogger)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# cast() tells Pylance: "Treat this returned object as CustomLogger"
logger = cast(CustomLogger, logging.getLogger("trade_ai"))
# logger = logging.getLogger("trade_ai")


P = ParamSpec("P")
R = TypeVar("R")


def log_duration(
    _label: str, *, include_first_arg: bool = False
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Log how long a training or download stage takes to complete."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            # Preserve the wrapped function's return type through this timing wrapper.
            symbolCount = 20
            start = time.perf_counter()
            print()
            logger.info(f"{'-' * symbolCount}{_label}{'-' * symbolCount}")
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            label = f"{_label} ({args[0]})" if include_first_arg and args else _label
            logger.info("%s finished in %.2fs", label, elapsed)
            logger.info(f"{'*' * symbolCount}{_label}{'*' * symbolCount}")
            print()
            return result

        return wrapper

    return decorator
