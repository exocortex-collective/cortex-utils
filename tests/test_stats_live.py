"""Live-Postgres tests for transaction state after a stats read.

A mock connection has no transaction, so it cannot show one left open.
"""

from __future__ import annotations

import os

import pytest

psycopg2 = pytest.importorskip("psycopg2")

from cortex_utils.queue.schema import queue_ddl  # noqa: E402
from cortex_utils.queue.stats import (  # noqa: E402
    get_queue_depth,
    get_queue_stats,
    get_stale_jobs,
)

DSN = os.environ.get("CORTEX_TEST_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set CORTEX_TEST_DSN to a throwaway Postgres to run these"
)

SCHEMA = "t_stats"


@pytest.fixture
def conn():
    c = psycopg2.connect(DSN)
    c.autocommit = True
    with c.cursor() as cur:
        cur.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        cur.execute(f"CREATE SCHEMA {SCHEMA}")
        cur.execute(f"SET search_path = {SCHEMA}")
        cur.execute(queue_ddl())
    c.autocommit = False
    try:
        yield c
    finally:
        c.rollback()
        c.autocommit = True
        with c.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        c.close()


@pytest.mark.parametrize("read", [get_queue_stats, get_queue_depth, get_stale_jobs])
def test_a_read_leaves_no_transaction_open(conn, read) -> None:
    read(conn)
    assert conn.info.transaction_status == psycopg2.extensions.TRANSACTION_STATUS_IDLE
