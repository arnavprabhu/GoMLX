# SPDX-License-Identifier: Apache-2.0
"""Shared SQLite bootstrap, schema versioning, and corruption recovery helpers."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any


def connect_sqlite_store(
    db_path: Path,
    *,
    connect_fn: Callable[..., sqlite3.Connection],
    timeout: float,
    create_schema: Callable[[sqlite3.Connection], None],
    unsupported_version_error: str,
    row_factory: Any = None,
    foreign_keys: bool = False,
) -> sqlite3.Connection:
    """Open a local SQLite store, apply WAL pragmas, and initialize v1 schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = connect_fn(db_path, timeout=timeout)
    try:
        if row_factory is not None:
            connection.row_factory = row_factory
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise ValueError(unsupported_version_error)
        if version == 0:
            connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys=ON")
        if version == 0:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                create_schema(connection)
                connection.execute("PRAGMA user_version=1")
        return connection
    except Exception:
        connection.close()
        raise


def initialize_sqlite_store(
    db_path: Path,
    *,
    connect: Callable[[], sqlite3.Connection],
    integrity_error_message: str,
    corrupt_warning_message: str,
    store_logger: logging.Logger,
) -> None:
    """Verify SQLite integrity on startup and quarantine corrupt files once."""
    connection: sqlite3.Connection | None = None
    try:
        connection = connect()
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError(integrity_error_message)
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", None)
        if (
            code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
            and str(exc) != integrity_error_message
        ):
            raise
        if connection is not None:
            connection.close()
            connection = None
        # Keep one bounded backup for manual recovery. Never replace a newer
        # schema or mistake permissions/locking failures for corruption.
        if db_path.exists():
            db_path.replace(Path(str(db_path) + ".corrupt"))
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(db_path) + suffix)
            if sidecar.exists():
                sidecar.replace(Path(str(db_path) + ".corrupt" + suffix))
        store_logger.warning(corrupt_warning_message)
        connection = connect()
    finally:
        if connection is not None:
            connection.close()
