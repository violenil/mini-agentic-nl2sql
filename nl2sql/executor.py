"""Read-only SQLite execution with a wall-clock timeout."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass
class ExecResult:
    ok: bool
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False
    truncated: bool = False  # more rows existed than were fetched
    seconds: float = 0.0


def connect_ro(db: str | Path) -> sqlite3.Connection:
    """Open a database strictly read-only (URI mode=ro + PRAGMA query_only)."""
    conn = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def execute_sql(
    db: str | Path,
    sql: str,
    timeout: float = config.QUERY_TIMEOUT_S,
    max_rows: int | None = config.MAX_RESULT_ROWS,
    params: tuple = (),
) -> ExecResult:
    """Run one statement read-only. Never raises for SQL problems; errors come back in ExecResult."""
    if not sql or not sql.strip():
        return ExecResult(ok=False, error="empty SQL")
    start = time.monotonic()
    deadline = start + timeout
    timed_out = False

    def _progress() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1  # non-zero aborts the query
        return 0

    conn = connect_ro(db)
    conn.set_progress_handler(_progress, 10_000)
    try:
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description] if cur.description else []
        if max_rows is None:
            rows = cur.fetchall()
            truncated = False
        else:
            rows = cur.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            rows = rows[:max_rows]
        return ExecResult(True, [tuple(r) for r in rows], cols, truncated=truncated,
                          seconds=time.monotonic() - start)
    except Exception as e:  # sqlite3.Error, Warning (multiple statements), OverflowError, ...
        if timed_out:
            return ExecResult(False, error=f"query timed out after {timeout:.0f}s", timed_out=True,
                              seconds=time.monotonic() - start)
        return ExecResult(False, error=f"{type(e).__name__}: {e}", seconds=time.monotonic() - start)
    finally:
        conn.close()
