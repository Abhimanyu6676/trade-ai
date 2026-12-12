from .class_a1 import HasState


class LoggingMixin:
    def log_step(self: HasState, step: int) -> None:
        """Report the current step and update the host's loss value."""

        # The protocol documents the state supplied by the concrete host class.
        print(f"Step {step}: {self.state}")
        # Keep the latest loss on the host object for other mixins and callers.
        self.logloss = 0.564
