# SPDX-License-Identifier: Apache-2.0
"""Unit tests for shared SQLite bootstrap helpers in omlx._sqlite_store."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from omlx._sqlite_store import connect_sqlite_store, initialize_sqlite_store


def _create_items_table(connection: sqlite3.Connection) -> None:
    connection.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")


def test_connect_sqlite_store_initializes_pragmas_and_schema(tmp_path: Path):
    db_path = tmp_path / "nested" / "store.sqlite3"
    schema_calls = 0

    def create_schema(connection: sqlite3.Connection) -> None:
        nonlocal schema_calls
        schema_calls += 1
        _create_items_table(connection)

    conn = connect_sqlite_store(
        db_path,
        connect_fn=sqlite3.connect,
        timeout=2.5,
        create_schema=create_schema,
        unsupported_version_error="Unsupported test schema version",
        row_factory=sqlite3.Row,
        foreign_keys=True,
    )
    try:
        assert db_path.exists()
        assert schema_calls == 1
        assert conn.row_factory is sqlite3.Row
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # INCREMENTAL
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        conn.close()

    # Reconnecting at version 1 does not re-run create_schema and honors defaults.
    conn2 = connect_sqlite_store(
        db_path,
        connect_fn=sqlite3.connect,
        timeout=1.0,
        create_schema=create_schema,
        unsupported_version_error="Unsupported test schema version",
    )
    try:
        assert schema_calls == 1
        assert conn2.row_factory is None
        assert conn2.execute("PRAGMA foreign_keys").fetchone()[0] == 0
    finally:
        conn2.close()


def test_connect_sqlite_store_rejects_unsupported_version_and_closes(tmp_path: Path):
    db_path = tmp_path / "future.sqlite3"
    with sqlite3.connect(db_path) as seed:
        seed.execute("PRAGMA user_version=42")

    opened: list[sqlite3.Connection] = []

    def tracking_connect(path: Path, *, timeout: float) -> sqlite3.Connection:
        conn = sqlite3.connect(path, timeout=timeout)
        opened.append(conn)
        return conn

    with pytest.raises(ValueError, match="Unsupported custom version"):
        connect_sqlite_store(
            db_path,
            connect_fn=tracking_connect,
            timeout=1.0,
            create_schema=_create_items_table,
            unsupported_version_error="Unsupported custom version",
        )

    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")


def test_connect_sqlite_store_closes_on_schema_error(tmp_path: Path):
    db_path = tmp_path / "broken_ddl.sqlite3"
    opened: list[sqlite3.Connection] = []

    def tracking_connect(path: Path, *, timeout: float) -> sqlite3.Connection:
        conn = sqlite3.connect(path, timeout=timeout)
        opened.append(conn)
        return conn

    def failing_schema(_connection: sqlite3.Connection) -> None:
        raise RuntimeError("ddl failed")

    with pytest.raises(RuntimeError, match="ddl failed"):
        connect_sqlite_store(
            db_path,
            connect_fn=tracking_connect,
            timeout=1.0,
            create_schema=failing_schema,
            unsupported_version_error="Unsupported test schema version",
        )

    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")
    with sqlite3.connect(db_path) as check:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 0


def test_initialize_sqlite_store_quarantines_corrupt_db_and_recovers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    db_path = tmp_path / "test.sqlite3"
    db_path.write_bytes(b"corrupt header")

    test_logger = logging.getLogger("test.sqlite_store.corrupt")
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        initialize_sqlite_store(
            db_path,
            connect=lambda: connect_sqlite_store(
                db_path,
                connect_fn=sqlite3.connect,
                timeout=1.0,
                create_schema=_create_items_table,
                unsupported_version_error="Unsupported test schema version",
            ),
            integrity_error_message="Test integrity check failed",
            corrupt_warning_message="Corrupt test db quarantined",
            store_logger=test_logger,
        )

    assert Path(str(db_path) + ".corrupt").read_bytes() == b"corrupt header"
    assert "Corrupt test db quarantined" in caplog.text
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_initialize_sqlite_store_quarantines_wal_and_shm_sidecars(tmp_path: Path):
    db_path = tmp_path / "sidecars.sqlite3"
    db_path.write_bytes(b"corrupt db")
    Path(str(db_path) + "-wal").write_bytes(b"corrupt wal")
    Path(str(db_path) + "-shm").write_bytes(b"corrupt shm")
    test_logger = MagicMock(spec=logging.Logger)
    good_conn = MagicMock(spec=sqlite3.Connection)
    calls = 0

    def connect() -> sqlite3.Connection:
        nonlocal calls
        calls += 1
        if calls == 1:
            err = sqlite3.DatabaseError("database disk image is malformed")
            err.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
            raise err
        return good_conn

    initialize_sqlite_store(
        db_path,
        connect=connect,
        integrity_error_message="Custom integrity failed",
        corrupt_warning_message="Quarantined db and sidecars",
        store_logger=test_logger,
    )

    assert calls == 2
    assert Path(str(db_path) + ".corrupt").read_bytes() == b"corrupt db"
    assert Path(str(db_path) + ".corrupt-wal").read_bytes() == b"corrupt wal"
    assert Path(str(db_path) + ".corrupt-shm").read_bytes() == b"corrupt shm"
    good_conn.close.assert_called_once()
    test_logger.warning.assert_called_once_with("Quarantined db and sidecars")


def test_initialize_sqlite_store_recovers_on_failed_quick_check(tmp_path: Path):
    db_path = tmp_path / "bad_check.sqlite3"
    db_path.write_bytes(b"placeholder")
    test_logger = MagicMock(spec=logging.Logger)

    bad_conn = MagicMock(spec=sqlite3.Connection)
    bad_conn.execute.return_value.fetchone.return_value = ("corrupt page 1",)
    good_conn = MagicMock(spec=sqlite3.Connection)

    calls = 0

    def connect() -> sqlite3.Connection:
        nonlocal calls
        calls += 1
        return bad_conn if calls == 1 else good_conn

    initialize_sqlite_store(
        db_path,
        connect=connect,
        integrity_error_message="Custom integrity failed",
        corrupt_warning_message="Quarantined after quick_check",
        store_logger=test_logger,
    )

    assert calls == 2
    bad_conn.close.assert_called_once()
    good_conn.close.assert_called_once()
    assert Path(str(db_path) + ".corrupt").read_bytes() == b"placeholder"
    test_logger.warning.assert_called_once_with("Quarantined after quick_check")


def test_initialize_sqlite_store_handles_missing_db_during_quarantine(tmp_path: Path):
    db_path = tmp_path / "missing.sqlite3"
    test_logger = MagicMock(spec=logging.Logger)
    good_conn = MagicMock(spec=sqlite3.Connection)
    calls = 0

    def connect() -> sqlite3.Connection:
        nonlocal calls
        calls += 1
        if calls == 1:
            err = sqlite3.DatabaseError("file is not a database")
            err.sqlite_errorcode = sqlite3.SQLITE_NOTADB
            raise err
        return good_conn

    initialize_sqlite_store(
        db_path,
        connect=connect,
        integrity_error_message="Custom integrity failed",
        corrupt_warning_message="Quarantined missing file",
        store_logger=test_logger,
    )

    assert calls == 2
    assert not Path(str(db_path) + ".corrupt").exists()
    good_conn.close.assert_called_once()
    test_logger.warning.assert_called_once_with("Quarantined missing file")


def test_initialize_sqlite_store_reraises_non_corrupt_database_error(tmp_path: Path):
    db_path = tmp_path / "locked.sqlite3"
    db_path.write_bytes(b"intact")
    test_logger = MagicMock(spec=logging.Logger)

    def connect() -> sqlite3.Connection:
        raise sqlite3.OperationalError("database is locked")

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        initialize_sqlite_store(
            db_path,
            connect=connect,
            integrity_error_message="Custom integrity failed",
            corrupt_warning_message="Should not log",
            store_logger=test_logger,
        )

    assert db_path.read_bytes() == b"intact"
    assert not Path(str(db_path) + ".corrupt").exists()
    test_logger.warning.assert_not_called()


def test_connect_sqlite_store_runs_migrations_and_rolls_back_on_error(tmp_path: Path):
    db_path = tmp_path / "migrated.sqlite3"
    conn_v1 = connect_sqlite_store(
        db_path,
        connect_fn=sqlite3.connect,
        timeout=1.0,
        create_schema=_create_items_table,
        unsupported_version_error="Unsupported test schema version",
    )
    try:
        conn_v1.execute("INSERT INTO items (id, name) VALUES (1, 'alpha')")
        conn_v1.commit()
        assert conn_v1.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        conn_v1.close()

    def failing_migration(connection: sqlite3.Connection) -> None:
        connection.execute("ALTER TABLE items ADD COLUMN tag TEXT DEFAULT ''")
        raise RuntimeError("migration boom")

    with pytest.raises(RuntimeError, match="migration boom"):
        connect_sqlite_store(
            db_path,
            connect_fn=sqlite3.connect,
            timeout=1.0,
            create_schema=_create_items_table,
            unsupported_version_error="Unsupported test schema version",
            schema_version=2,
            migrations={1: failing_migration},
        )

    with sqlite3.connect(db_path) as check:
        assert check.execute("PRAGMA user_version").fetchone()[0] == 1

    def migrate_v1_to_v2(connection: sqlite3.Connection) -> None:
        connection.execute("ALTER TABLE items ADD COLUMN tag TEXT DEFAULT 'migrated'")

    conn_v2 = connect_sqlite_store(
        db_path,
        connect_fn=sqlite3.connect,
        timeout=1.0,
        create_schema=_create_items_table,
        unsupported_version_error="Unsupported test schema version",
        schema_version=2,
        migrations={1: migrate_v1_to_v2},
    )
    try:
        assert conn_v2.execute("PRAGMA user_version").fetchone()[0] == 2
        row = conn_v2.execute("SELECT name, tag FROM items WHERE id = 1").fetchone()
        assert row == ("alpha", "migrated")
    finally:
        conn_v2.close()

