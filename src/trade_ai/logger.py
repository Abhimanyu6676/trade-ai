"""Shared project logger configuration."""

import functools
import logging
import sys
import time
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

# 1. Define a custom level number (25 sits between INFO=20 and WARNING=30)
INDENT_LEVEL = 21
logging.addLevelName(INDENT_LEVEL, " ")
HIGHLIGHT_LEVEL = 25
logging.addLevelName(HIGHLIGHT_LEVEL, "HIGHLIGHT")


class CustomLogger(logging.Logger):
    def highlight(self, message: str, *args, **kwargs) -> None:
        # check if custom level is enabled
        if self.isEnabledFor(HIGHLIGHT_LEVEL):
            # Format the message to stand out
            self._log(HIGHLIGHT_LEVEL, message, args, **kwargs)

    def indent(self, message: str, *args, **kwargs):
        def line(char: str, length: int = 80) -> str:
            return char * length

        if self.isEnabledFor(INDENT_LEVEL):
            pad = line(" ", 30)
            border = line("-", 80)
            centered_text = f"★ {message} ★".center(80)  # Or f"{f'★ {message} ★':^60}"

            formatted_msg = f"\n{pad}{border}\n{pad}{centered_text}\n{pad}{border}"
            self._log(INDENT_LEVEL, formatted_msg, args, **kwargs)


class ColorFormatter(logging.Formatter):
    RED = "\033[91m"
    BOLD_RED = "\033[1;91m"
    CYAN = "\033[96m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"

    COLORS = {
        logging.WARNING: YELLOW,
        logging.ERROR: RED,
        logging.CRITICAL: BOLD_RED,
        HIGHLIGHT_LEVEL: CYAN,
    }

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        color = self.COLORS.get(record.levelno)
        # Only apply ANSI colors if outputting to a live terminal (keeps piped logs clean)
        if color and sys.stderr.isatty():
            return f"{color}{formatted}{self.RESET}"
        return formatted


# Tell Python's logging module to use your custom class before calling getLogger
logging.setLoggerClass(CustomLogger)

# Configure console handler with ColorFormatter
console_handler = logging.StreamHandler()
console_handler.setFormatter(
    ColorFormatter("%(asctime)s - %(levelname)s - %(message)s")
)

logging.basicConfig(
    level=logging.INFO,
    handlers=[console_handler],
)

# cast() tells Pylance: "Treat this returned object as CustomLogger"
logger = cast(CustomLogger, logging.getLogger("trade_ai"))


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
