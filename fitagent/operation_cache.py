"""Per-account results of deterministic, read-only operations."""

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from threading import Lock
from time import perf_counter
from weakref import WeakValueDictionary

from fitagent import monitoring
from fitagent.storage import session_matches

_TTL = timedelta(hours=1)
_flights = WeakValueDictionary()
_registry = Lock()


def _flight(key):
    # Keep one lock alive for exactly as long as there are producers or waiters.
    with _registry:
        return _flights.setdefault(key, Lock())


def _save(store, session, key, value, estimate):
    now = datetime.now(timezone.utc)
    content = json.dumps(
        {"value": value, "estimate": str(sum(estimate)), "expires": (now + _TTL).timestamp()},
        ensure_ascii=False,
    )
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        if not session_matches(db, session):
            return
        db.execute(
            "DELETE FROM summaries WHERE cache_key LIKE ? AND created_at < ?",
            ("op1:%", (now - _TTL).isoformat()),
        )
        db.execute(
            "INSERT OR REPLACE INTO summaries VALUES (?,?,?)", (key, content, now.isoformat())
        )


def cached(store, purpose, inputs, compute, *, accept=lambda value: True):
    """Reuse only results from this session. Caller supplies all operation dependencies."""
    if store is None:
        return compute()
    started = perf_counter()
    session = store.session_id()
    data = json.dumps([session, purpose, inputs], ensure_ascii=False, separators=(",", ":"))
    key = "op1:" + sha256(data.encode()).hexdigest()
    with _flight(key):
        entry = store.cache_get(key)
        if entry:
            entry = json.loads(entry)
            if entry["expires"] > datetime.now(timezone.utc).timestamp():
                monitoring.record(
                    "cache", "hit", started, model=purpose, saved_usd=Decimal(entry["estimate"])
                )
                return entry["value"]
        monitoring.record("cache", "miss", started, model=purpose)
        with monitoring.savings_scope() as estimate:
            value = compute()
        if accept(value):
            _save(store, session, key, value, estimate)
        return value
