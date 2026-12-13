"""LangGraph checkpointer. Uses in-memory storage when db_path is empty, or SQLite otherwise."""

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver


def create_checkpointer(db_path: Path | str | None = None) -> BaseCheckpointSaver:
    """Return MemorySaver when db_path is empty, or SqliteSaver otherwise."""

    if db_path is None or db_path == "":
        return MemorySaver()
    target = str(db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


@contextmanager
def open_checkpointer(db_path: Path | str | None = None) -> Generator[BaseCheckpointSaver]:
    """Open SqliteSaver for CLI commands and close the connection on exit."""

    saver = create_checkpointer(db_path)
    try:
        yield saver
    finally:
        if isinstance(saver, SqliteSaver):
            saver.conn.close()


def list_checkpoint_threads(db_path: Path) -> list[str]:
    """Return thread IDs from the checkpoints table ordered newest first."""

    if not db_path.is_file():
        return []
    conn = sqlite3.connect(str(db_path))
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'checkpoints'"
        ).fetchone()
        if has_table is None:
            return []
        rows = conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
        ).fetchall()
        return [row[0] for row in rows if isinstance(row[0], str) and row[0]]
    finally:
        conn.close()
