"""Exponential-backoff retry helpers for the shared queue."""

from __future__ import annotations

import random

DEFAULT_BASE_SECONDS = 30
DEFAULT_CAP_SECONDS = 900  # 15 minutes
DEFAULT_JITTER_RATIO = 0.2


def compute_backoff_delay(
    attempts: int,
    base_seconds: int = DEFAULT_BASE_SECONDS,
    cap_seconds: int = DEFAULT_CAP_SECONDS,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
) -> int:
    """Compute seconds to wait before the next retry.

    `attempts` is the number of attempts already made; the first retry
    is `attempts=1`. Jitter exists so simultaneous failures (e.g. an
    LLM outage stranding hundreds of jobs) don't all retry in lockstep.
    """
    if attempts < 1:
        attempts = 1

    exp_delay = base_seconds * (2 ** (attempts - 1))
    delay = min(exp_delay, cap_seconds)
    spread = delay * jitter_ratio
    jittered = delay + random.uniform(-spread, spread)
    return max(1, int(jittered))
