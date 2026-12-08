"""Shared project logger configuration."""

import logging


class CustomLogger(logging.Logger):
    def highlight(self, message, *args, **kwargs):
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

logger = logging.getLogger("trade_ai")
