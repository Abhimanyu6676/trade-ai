from .class_a1 import IOMixin
from .class_a2 import LoggingMixin


class Worker(IOMixin, LoggingMixin):
    def __init__(self) -> None:
        """Initialize the state shared with the worker's mixins."""

        # The host class owns this state, while both mixins consume this shape.
        self.state: dict[str, int] = {"epoch": 0}
        self.logloss: float = 0.0

    def execute(self) -> None:
        """Run the logging and checkpoint actions for one worker step."""

        # Each inherited method uses HasState to describe its host requirement.
        self.log_step(1)
        self.save_checkpoint("ckpt.pt")
