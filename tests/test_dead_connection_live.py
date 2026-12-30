"""Live-Postgres tests that a dead connection reports its own death.

psycopg2 raises OperationalError from the statement that finds the connection
dead, then InterfaceError from everything after it, rollback() included. A mock
only does that if told to.
"""

from __future__ import annotations

import os
from datetime import date
from unittest.mock import MagicMock

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from click.testing import CliRunner  # noqa: E402

from cortex_utils import cli  # noqa: E402
from cortex_utils.queue import dead_letter, schema  # noqa: E402
from cortex_utils.queue.ops import QueueError, _tx  # noqa: E402
from cortex_utils.queue.partitions import PartitionManager  # noqa: E402
from cortex_utils.triage_config.importer import ConfigImportError, import_yaml_to_db  # noqa: E402
from cortex_utils.triage_config.linked_list import (  # noqa: E402
    LinkedListError,
    delete_rule,
    insert_rule_after,
    update_rule_content,
)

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


CONFIG = "version: 1\nlabel_prefix: C\ndefault_label: U\nchains: {main: {rules: []}}\n"


CONFIG_CALLS = pytest.mark.parametrize(
    ("call", "wrapper"),
    [
        (lambda c: import_yaml_to_db(c, CONFIG, "test"), ConfigImportError),
        (lambda c: insert_rule_after(c, 1, None, {}), LinkedListError),
        (lambda c: delete_rule(c, 1), LinkedListError),
        (lambda c: update_rule_content(c, 1, {"rule_name": "x"}), LinkedListError),
    ],
    ids=["import", "insert", "delete", "update"],
)


@CONFIG_CALLS
def test_triage_config_wraps_the_error_that_reported_the_death(conn, call, wrapper) -> None:
    _kill(conn)
    with pytest.raises(wrapper) as excinfo:
        call(conn)
    assert isinstance(excinfo.value.__cause__, psycopg2.OperationalError)


@CONFIG_CALLS
def test_triage_config_rolls_back_an_ordinary_error(conn, call, wrapper) -> None:
    with conn.cursor() as cur:
        cur.execute("SET search_path = pg_catalog")  # no triage tables here
    conn.commit()
    with pytest.raises(wrapper) as excinfo:
        call(conn)
    assert isinstance(excinfo.value.__cause__, psycopg2.errors.UndefinedTable)
    assert conn.info.transaction_status == psycopg2.extensions.TRANSACTION_STATUS_IDLE


def test_the_retry_command_exits_1_when_the_connection_dies(conn, monkeypatch) -> None:
    manager = dead_letter.DeadLetterManager
    monkeypatch.setattr(cli, "get_connection", lambda _: conn)
    monkeypatch.setattr(manager, "ensure_table", lambda _: None)
    monkeypatch.setattr(manager, "list_jobs", lambda *_, **__: [{"id": 1}, {"id": 2}])
    monkeypatch.setattr(manager, "retry_job", lambda *_, **__: _die(conn))
    result = CliRunner().invoke(cli.main, ["dead-letter", "retry"])
    assert result.exit_code == 1
    assert "Retried 0 jobs" in result.output
    assert isinstance(result.exception, SystemExit)


def test_retry_jobs_logs_the_death_and_stops(conn, monkeypatch) -> None:
    log = MagicMock()
    monkeypatch.setattr(dead_letter, "log", log)
    manager = dead_letter.DeadLetterManager(conn)
    monkeypatch.setattr(manager, "list_jobs", lambda **_: [{"id": i} for i in (1, 2, 3, 4)])
    tried, deaths = [], []

    def retry_job(job_id, **_):
        tried.append(job_id)
        if job_id == 2:
            try:
                _die(conn)
            except psycopg2.OperationalError as exc:
                deaths.append(str(exc))
                raise
        return True

    monkeypatch.setattr(manager, "retry_job", retry_job)
    assert manager.retry_jobs() == 1
    assert tried == [1, 2]
    failed, stopped = log.error.call_args_list
    assert failed.kwargs["dead_letter_id"] == 2
    assert [failed.kwargs["error"]] == deaths
    assert stopped.kwargs == {"not_attempted": 2}
