"""Applying approved rule proposals via a dedicated queue (cortex-uo9b.4).

An approved proposal is committed asynchronously: approving it enqueues a
``proposal_apply`` job, and a consumer (the teach bot's poll loop) claims the
job and turns the proposal into a triage email-mapping. Routing the apply
through the shared ``queue`` table makes it durable, retryable (via
``fail_or_retry``), and visible in the queue-depth view — the same machinery
every other Cortex worker uses.

This module owns only the enqueue and the "was the taught mail archived?" signal.
The consumer claims from ``APPLY_QUEUE`` with ``cortex_utils.queue`` like any
other worker; its loop and the mapping HTTP call live in the service that runs
the bot.
"""

from __future__ import annotations

import psycopg2

from cortex_utils.queue.ops import enqueue

APPLY_QUEUE = "proposal_apply"


def enqueue_proposal_apply(
    conn: psycopg2.extensions.connection, proposal_id: int, *, priority: int = 0
) -> int:
    """Enqueue an apply job for an approved proposal. Returns the job id.

    Does not commit — the caller runs this in the same transaction that approves
    the proposal, so the job and the approval land atomically.
    """
    job_id = enqueue(
        conn,
        APPLY_QUEUE,
        {"proposal_id": proposal_id},
        priority=priority,
        commit=False,
    )
    # enqueue() returns None only for a deduplicated insert, and this call passes
    # no dedup_key, so None is unreachable here. Asserted rather than widening
    # the return type, so adding a dedup_key later fails loudly instead of
    # handing callers a None they do not expect.
    assert job_id is not None
    return job_id


def taught_mail_archived(conn: psycopg2.extensions.connection, sender: str, label: str) -> bool:
    """Was the most recent email that taught this (sender, label) archived?

    Archived == the user removed it from the inbox (no ``INBOX`` label). That is
    the signal to set ``archive=true`` on the mapping so future mail from the
    sender is auto-archived too. Returns ``False`` when there's no example or the
    example is still in the inbox, i.e. leave the archive flag alone.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT er.label_ids
            FROM learning_opportunities lo
            JOIN emails_raw er ON er.gmail_id = lo.gmail_id
            WHERE lo.sender = %s AND lo.label = %s AND lo.direction = 'add'
            ORDER BY lo.id DESC
            LIMIT 1
            """,
            (sender, label),
        )
        row = cur.fetchone()
    if row is None:
        return False
    label_ids = row[0]
    if not label_ids:
        return False  # unknown/unparsed label state — don't flip archive on a guess
    return "INBOX" not in label_ids
