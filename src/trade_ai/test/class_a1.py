from typing import Protocol


class HasState(Protocol):
    """Describe the attributes provided by mixin host classes."""

    # Both mixins read this mapping, while the concrete host owns its lifecycle.
    state: dict[str, int]
    # LoggingMixin updates this loss value on the concrete host.
    logloss: float


class IOMixin:
    def save_checkpoint(self: HasState, path: str) -> None:
        """Report the host state alongside the requested checkpoint path."""

        # Accesses self.state defined in the main class
        print(f"Saving {self.state} to {path}")
