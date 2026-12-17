"""Bound concurrent work, account traffic and the cost of each provider attempt."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from threading import Condition
from time import perf_counter

from sqlalchemy import text

from fitagent import chat_receipts, monitoring
from fitagent.deadline import remaining
from fitagent.postgres import database

DAILY_USD = Decimal("5")
HOURLY_REQUESTS = 30
_denied = ContextVar("budget_denied", default=False)


class BudgetExceeded(Exception):
    """Stop a paid request before sending it to the provider."""


@contextmanager
def budget_scope():
    # Domain and MCP adapters may convert errors into fallback messages. Carry the
    # decision back to the API even if one of those adapters handled the exception.
    token = _denied.set(False)
    try:
        yield
    finally:
        denied = _denied.get()
        _denied.reset(token)
        if denied:
            raise BudgetExceeded() from None


_RESERVE = text("""
    INSERT INTO daily_spending (day, usd)
    VALUES ((statement_timestamp() AT TIME ZONE 'Europe/Moscow')::date, :amount)
    ON CONFLICT (day) DO UPDATE SET usd = daily_spending.usd + excluded.usd
    WHERE daily_spending.usd + excluded.usd <= :maximum
    RETURNING day
""")


@contextmanager
def reserve(max_usd):
    """Reserve before sending. With no trustworthy usage keep the entire reservation."""
    started = perf_counter()
    amount = Decimal(str(max_usd))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Не удалось оценить стоимость запроса. Повторите попытку позже.")
    day = None
    if amount <= DAILY_USD:
        with database().begin() as conn:
            day = conn.execute(_RESERVE, dict(amount=amount, maximum=DAILY_USD)).scalar()
    if day is None:
        monitoring.record("quota", "budget", started)
        _denied.set(True)
        raise BudgetExceeded()

    def settle(actual_usd):
        nonlocal amount
        if actual_usd is None:
            return
        actual = Decimal(str(actual_usd))
        if not actual.is_finite() or actual < 0 or actual == amount:
            return
        with database().begin() as conn:
            conn.execute(
                text("UPDATE daily_spending SET usd = usd + :delta WHERE day = :day"),
                dict(day=day, delta=actual - amount),
            )
        amount = actual

    yield settle


def accept_request(engine, uid, *, local_id=None, digest=None):
    """Charge a rolling one-hour slot, returning seconds to wait when full."""
    with engine.begin() as conn:
        left = remaining()
        if left is not None:
            conn.execute(
                text("SELECT set_config('statement_timeout', :ms, true)"),
                dict(ms=str(max(1, int(left * 1000)))),
            )
        # Keep the check and insert serialized across sessions and API processes.
        conn.execute(text("SELECT id FROM accounts WHERE id=:uid FOR UPDATE"), dict(uid=uid))
        conn.execute(
            text("""DELETE FROM chat_requests WHERE account_id=:uid
                    AND accepted_at <= statement_timestamp() - interval '1 hour'"""),
            dict(uid=uid),
        )
        wait = conn.execute(
            text("""SELECT ceil(extract(epoch FROM
                        min(accepted_at) + interval '1 hour' - statement_timestamp()))::int
                    FROM chat_requests WHERE account_id=:uid HAVING count(*) >= :quota"""),
            dict(uid=uid, quota=HOURLY_REQUESTS),
        ).scalar()
        if wait is not None:
            return max(1, wait)
        if local_id is not None:
            chat_receipts.claim(conn, uid, local_id, digest)
        conn.execute(text("INSERT INTO chat_requests(account_id) VALUES (:uid)"), dict(uid=uid))
        remaining()
    return 0


class TurnQueue:
    """FIFO per API process. No DB connection is held while a turn is waiting."""

    def __init__(self, workers=5, capacity=10, timeout=60):
        self._workers = workers
        self._capacity = capacity
        self._timeout = timeout
        self._condition = Condition()
        self._waiting = deque()
        self._users = set()
        self._running = 0

    def _enter(self, uid):
        with self._condition:
            if uid in self._users:
                return "busy"
            if len(self._users) >= self._workers + self._capacity:
                return "full"
            timeout = min(self._timeout, remaining() or self._timeout)
            self._users.add(uid)
            self._waiting.append(uid)
            if self._running == self._workers:
                monitoring.record("queue", "depth", perf_counter(), value=len(self._waiting))
            try:
                ready = self._condition.wait_for(
                    lambda: self._waiting[0] == uid and self._running < self._workers,
                    timeout=timeout,
                )
                if not ready:
                    self._users.remove(uid)
                    remaining()
                    return "timeout"
                self._running += 1
                return "wait"
            finally:
                self._waiting.remove(uid)
                monitoring.record("queue", "depth", perf_counter(), value=len(self._waiting))
                self._condition.notify_all()

    @contextmanager
    def slot(self, uid):
        started = perf_counter()
        status = self._enter(uid)
        try:
            monitoring.record("queue", status, started)
            yield status
        finally:
            if status == "wait":
                with self._condition:
                    self._running -= 1
                    self._users.remove(uid)
                    self._condition.notify_all()


TURNS = TurnQueue()
