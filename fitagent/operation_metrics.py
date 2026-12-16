"""Measure individual tool attempts and mark explicit model corrections."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import httpx

from fitagent import monitoring

model_retry = ContextVar("model_retry", default=False)


@contextmanager
def model_attempt(retry):
    token = model_retry.set(retry)
    try:
        yield
    finally:
        model_retry.reset(token)


@contextmanager
def tool_attempt(name, *, retry=False):
    started = perf_counter()
    error = None
    try:
        yield
    except Exception as exc:
        error = failure_code(exc)
        raise
    finally:
        monitoring.record("tool", name, started, error=error, retry=retry)


def failure_code(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.HTTPError):
        return "network"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "invalid_data"
    return "internal"
