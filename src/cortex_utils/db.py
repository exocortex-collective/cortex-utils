"""Database helpers shared by the queue and triage_config packages."""

import psycopg2

from cortex_utils.log import get_logger

log = get_logger()


def try_rollback(conn: psycopg2.extensions.connection) -> bool:
    """Roll back during cleanup, without replacing the error in flight.

    On a dead connection rollback() raises InterfaceError, which would hide the
    OperationalError that reported the death. False means the rollback failed.
    """
    try:
        conn.rollback()
    except psycopg2.Error as exc:
        log.warning("Could not roll back; the connection is unusable", error=str(exc))
        return False
    return True
