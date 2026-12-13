"""Progress events shared by recognition, review, and the CLI."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ProgressUpdate:
    """One step of a long run. `completed` and `total` are unset for a spinner."""

    stage: str
    label: str
    completed: int | None = None
    total: int | None = None


ProgressCallback = Callable[[ProgressUpdate], None]


def emit_progress(callback: ProgressCallback | None, update: ProgressUpdate) -> None:
    if callback is not None:
        callback(update)


def accepts_progress(callback: Callable[..., object]) -> bool:
    """Return whether `callback` accepts an `on_progress` keyword."""

    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return False
    if "on_progress" in signature.parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
