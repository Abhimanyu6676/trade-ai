"""Shared project logger configuration."""

import logging
from typing import cast

# 1. Define a custom level number (25 sits between INFO=20 and WARNING=30)
HIGHLIGHT_LEVEL = 25
logging.addLevelName(HIGHLIGHT_LEVEL, "HIGHLIGHT")


class CustomLogger(logging.Logger):
    def highlight(self, message: str, *args, **kwargs) -> None:
        if self.isEnabledFor(HIGHLIGHT_LEVEL):
            self._log(HIGHLIGHT_LEVEL, message, args, **kwargs)

    def highlight2(self, message: str, *args, **kwargs) -> None:
        # Format the message to stand out
        formatted_msg = f"\n{'=' * 40}\n★ {message} ★\n{'=' * 40}"
        # Pass it to the standard .info() method along with any extra args
        self.info(formatted_msg, *args, **kwargs)


# Tell Python's logging module to use your custom class before calling getLogger
logging.setLoggerClass(CustomLogger)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

# cast() tells Pylance: "Treat this returned object as CustomLogger"
logger = cast(CustomLogger, logging.getLogger("trade_ai"))
# logger = logging.getLogger("trade_ai")
