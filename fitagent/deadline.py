"""One monotonic time budget shared by the chat handler and its downstream calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

import httpx

CHAT_SECONDS = 330
_end = ContextVar("chat_deadline", default=None)


class DeadlineExceeded(Exception):
    """Stop processing a turn when the client-facing deadline expires."""


@contextmanager
def time_budget(seconds):
    token = _end.set(None if seconds is None else monotonic() + seconds)
    try:
        yield
    finally:
        _end.reset(token)


def remaining(delay=0):
    end = _end.get()
    if end is None:
        return None
    left = end - monotonic()
    if left <= delay:
        raise DeadlineExceeded()
    return left


def request_options(client):
    left = remaining()
    if left is None:
        return {}
    limits = client.timeout.as_dict()
    return {
        "timeout": httpx.Timeout(
            **{
                key: min(value, left) if value is not None else left
                for key, value in limits.items()
            }
        )
    }
