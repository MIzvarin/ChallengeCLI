"""Collect anonymous timings without holding up chat or joining user transactions."""

import logging
import os
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic, perf_counter
from uuid import uuid4

import httpx
from sqlalchemy import text

from fitagent.pricing import estimate, price
from fitagent.tokens import api_usage

_LOG = logging.getLogger(__name__)
_events = Queue(maxsize=4096)
_active = Event()
_request_id = ContextVar("monitoring_request_id", default=None)
_INSERT = text("""
    INSERT INTO monitoring.events
        (occurred_at, kind, name, duration_ms, error, retry, model, input_tokens, cached_tokens,
         output_tokens, cost_usd, cost_source, flash_usd, request_id, saved_usd, value)
    VALUES (:occurred_at, :kind, :name, :duration_ms, :error, :retry, :model, :input_tokens,
            :cached_tokens, :output_tokens, :cost_usd, :cost_source, :flash_usd, :request_id, :saved_usd, :value)
""")
_PURGE = text("DELETE FROM monitoring.events WHERE occurred_at < now() - interval '240 hours'")


@contextmanager
def chat_scope():
    """Assign one opaque identifier before FastAPI dispatches workers and background tasks."""
    token = _request_id.set(uuid4())
    try:
        yield
    finally:
        _request_id.reset(token)


_savings = ContextVar("savings", default=())


@contextmanager
def savings_scope():
    estimates = []
    token = _savings.set((*_savings.get(), estimates))
    try:
        yield estimates
    finally:
        _savings.reset(token)


def record(
    kind,
    name,
    started,
    *,
    error=None,
    retry=False,
    data=None,
    model=None,
    saved_usd=None,
    value=None,
):
    now = datetime.now(timezone.utc)
    amount = estimate(data, model, now) if data else None
    if amount is not None:
        for estimates in _savings.get():
            estimates.append(amount)
    if not _active.is_set():
        return
    try:
        duration = (perf_counter() - started) * 1000
        cost, source = price(data, model, now) if data else (None, None)
        _events.put_nowait(
            {
                "occurred_at": now,
                "request_id": _request_id.get(),
                "kind": kind,
                "name": name,
                "duration_ms": duration,
                "error": error,
                "retry": retry,
                "model": model,
                **api_usage(data),
                "cost_usd": cost,
                "cost_source": source,
                "flash_usd": amount,
                "saved_usd": saved_usd,
                "value": value,
            }
        )
    except Full:
        _LOG.warning("Очередь мониторинга заполнена, событие пропущено.")
    except Exception:
        _LOG.warning("Не удалось подготовить событие мониторинга.")


def _write():
    from fitagent.postgres import database

    cleanup = 0
    while _active.is_set() or not _events.empty():
        batch = []
        try:
            if monotonic() >= cleanup:
                cleanup = monotonic() + 60
                with database().begin() as conn:
                    conn.execute(_PURGE)
            batch.append(_events.get(timeout=0.25))
            while len(batch) < 100 and not _events.empty():
                batch.append(_events.get_nowait())
            with database().begin() as conn:
                conn.execute(_INSERT, batch)
        except Empty:
            continue
        except Exception:
            _LOG.warning("Не удалось обновить данные мониторинга.")


def _usage(key):
    response = httpx.get(
        "https://opencode.ai/inference/go/v1/usage",
        headers={"Authorization": f"Bearer {key}"},
        timeout=5,
    )
    response.raise_for_status()
    usage = response.json()["usage"]
    for period in ("rolling", "weekly", "monthly"):
        percent = usage[period]["percent"]
        if type(percent) is int and 0 <= percent <= 100:
            record("quota", period, perf_counter(), value=percent)


def _poll_usage(stop):
    key = os.getenv("OPENCODE_API_KEY")
    if not key or os.getenv("FITAGENT_OFFLINE", "").lower() in {"1", "yes", "true"}:
        return
    while not stop.is_set():
        try:
            _usage(key)
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            _LOG.warning("Не удалось обновить сведения о квоте Go.")
        stop.wait(300)


@asynccontextmanager
async def lifespan(app):
    _active.set()
    writer = Thread(target=_write, daemon=True, name="monitoring")
    writer.start()
    stop = Event()
    poller = Thread(target=_poll_usage, args=(stop,), daemon=True, name="go-usage")
    poller.start()
    try:
        yield
    finally:
        stop.set()
        _active.clear()
        writer.join(timeout=3)
