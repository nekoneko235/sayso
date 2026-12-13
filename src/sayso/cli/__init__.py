"""sayso CLI package.

When executed inside a virtual environment, strips host PYTHONPATH entries
(such as Nix packages for a different Python version) from sys.path so the CLI
starts cleanly using only its own dependencies.
"""

import os
import sys


def _isolate_virtualenv_sys_path() -> None:
    if sys.prefix == sys.base_prefix:
        return
    raw = os.environ.get("PYTHONPATH", "")
    if not raw:
        return
    blocked = {os.path.normpath(entry) for entry in raw.split(os.pathsep) if entry}
    sys.path[:] = [path for path in sys.path if os.path.normpath(path) not in blocked]


_isolate_virtualenv_sys_path()

from sayso.cli.app import app  # noqa: E402

__all__ = ["app"]
