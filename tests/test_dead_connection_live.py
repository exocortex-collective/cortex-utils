"""Live-Postgres tests that a dead connection reports its own death.

psycopg2 raises OperationalError from the statement that finds the connection
dead, then InterfaceError from everything after it, rollback() included. A mock
only does that if told to.
"""

from __future__ import annotations

import os
from datetime import date

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from cortex_utils.queue import schema  # noqa: E402
from cortex_utils.queue.ops import QueueError, _tx  # noqa: E402
from cortex_utils.queue.partitions import PartitionManager  # noqa: E402

DSN = os.environ.get("CORTEX_TEST_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set CORTEX_TEST_DSN to a throwaway Postgres to run these"
)


@pytest.fixture
def conn():
    c = psycopg2.connect(DSN)
    try:
        yield c
    finally:
        c.close()


def _kill(conn) -> None:
    """Kill the server side of conn. psycopg2 does not notice until it next uses it."""
    killer = psycopg2.connect(DSN)
    killer.autocommit = True
    try:
        with killer.cursor() as cur:
            cur.execute("SELECT pg_terminate_backend(%s, 5000)", (conn.info.backend_pid,))
            assert cur.fetchone()[0], "the backend did not exit"
    finally:
        killer.close()


def _die(conn) -> None:
    """Kill conn, then run a statement on it."""
    _kill(conn)
    with conn.cursor() as cur:
        cur.execute("SELECT 1")


@pytest.mark.parametrize("autocommit, lock_timeout_ms", [(False, None), (True, 1000)])
def test_tx_raises_the_error_that_reported_the_death(conn, autocommit, lock_timeout_ms) -> None:
    conn.autocommit = autocommit
    with pytest.raises(psycopg2.OperationalError):
        with _tx(conn, lock_timeout_ms=lock_timeout_ms):
            _die(conn)


def test_tx_keeps_the_callers_error_when_rollback_finds_the_death(conn) -> None:
    """Here rollback() raises OperationalError, not InterfaceError."""
    with pytest.raises(ValueError, match="caller"):
        with _tx(conn) as cur:
            cur.execute("SELECT 1")
            _kill(conn)
            raise ValueError("caller")


def test_ensure_queue_schema_keeps_the_error_when_the_unlock_finds_the_death(
    conn, monkeypatch
) -> None:
    def fail(c, _):
        _kill(c)
        raise QueueError("wrong shape")

    monkeypatch.setattr(schema, "_ensure_queue_schema_locked", fail)
    with pytest.raises(QueueError, match="wrong shape"):
        schema.ensure_queue_schema(conn)


def test_ensure_queue_schema_raises_when_only_the_unlock_fails(conn, monkeypatch) -> None:
    monkeypatch.setattr(schema, "_ensure_queue_schema_locked", lambda c, _: _kill(c))
    with pytest.raises(psycopg2.OperationalError):
        schema.ensure_queue_schema(conn)


def test_ensure_queue_schema_raises_the_error_that_reported_the_death(conn, monkeypatch) -> None:
    monkeypatch.setattr(schema, "_ensure_queue_schema_locked", lambda c, _: _die(c))
    with pytest.raises(psycopg2.OperationalError):
        schema.ensure_queue_schema(conn)


def test_drop_partition_raises_the_error_that_reported_the_death(conn, monkeypatch) -> None:
    manager = PartitionManager(conn)
    monkeypatch.setattr(manager, "partition_exists", lambda *a, **k: True)
    monkeypatch.setattr(manager, "_drop_locked", lambda *a, **k: _die(conn))
    with pytest.raises(psycopg2.OperationalError):
        manager.drop_partition(date(2026, 1, 1))
