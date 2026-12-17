"""One reservation per HTTP attempt, including retries and provider switches."""

import os
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import perf_counter, sleep

import httpx

from fitagent import deadline, monitoring
from fitagent.circuit import circuits
from fitagent.operation_metrics import failure_code
from fitagent.pricing import estimate, price, upper_cost
from fitagent.provider_failure import clear_failure, record_failure

LUNA_MODEL = "gpt-6-luna"
TRANSIENT = {408, 429, 500, 502, 503, 504}


def _provider_delay(response):
    value = response.headers.get("Retry-After") if response is not None else None
    if value:
        try:
            delay = int(value)
        except ValueError:
            try:
                delay = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                return 0.5
        return max(delay, 0)
    return 0.5


def retry_delay(response):
    # Never retry early or hold a worker for a long provider cooldown.
    delay = _provider_delay(response)
    return delay if delay <= 10 else None


@contextmanager
def reservation(payload, model, output_limit):
    if not os.getenv("DATABASE_URL"):
        yield lambda amount: None
        return
    from fitagent.limits import reserve

    with reserve(upper_cost(payload, model, output_limit)) as settle:
        yield settle


def post(
    client,
    url,
    *,
    headers,
    payload,
    purpose,
    output_limit=0,
    begin=None,
    fallback=None,
    on_retry=None,
    validate=None,
):
    """Replay only inference, never the surrounding action or chat turn."""
    for attempt in range(2):
        deadline.remaining()
        model = payload["model"]
        circuit = circuits[model]
        generation, wait = circuit.acquire()
        if wait:
            if fallback and not attempt:
                payload = {**payload, "model": fallback}
                continue
            record_failure(retry_after=wait)
            raise httpx.ConnectError("Сервис помощника временно недоступен.")
        failed = None
        started = perf_counter()
        response = data = None
        error = "internal"
        retry = False
        try:
            with reservation(payload, model, output_limit) as settle:
                try:
                    if fallback and attempt:
                        monitoring.record("fallback", purpose, perf_counter(), model=model)
                    if begin:
                        begin(model, attempt, started)
                    options = deadline.request_options(client)
                except deadline.DeadlineExceeded:
                    # The provider has not seen the request yet.
                    settle(0)
                    raise
                try:
                    response = client.post(url, headers=headers, json=payload, **options)
                    status = response.status_code
                    failed = status in TRANSIENT or status >= 500
                    error = None if status == 200 else f"http_{status}"
                    if status >= 400 and status < 500 and status != 408:
                        settle(0)
                    elif status == 200:
                        try:
                            data = response.json()
                        except (ValueError, UnicodeDecodeError):
                            error = "invalid_response"
                            failed = True
                        if validate and not failed:
                            try:
                                validate(data, purpose)
                            except ValueError:
                                failed = True
                        when = datetime.now(timezone.utc)
                        amount = estimate(data, model, when)
                        if amount is not None:
                            settle(max(amount, price(data, model, when)[0] or 0))
                    deadline.remaining()
                    retry = not attempt and status in TRANSIENT
                    if not retry or (delay := retry_delay(response)) is None:
                        if status != 200 or failed:
                            record_failure(
                                timeout=status in (408, 504),
                                retry_after=max(60, _provider_delay(response)),
                            )
                        else:
                            clear_failure()
                        return response
                except httpx.TransportError as exc:
                    failed = True
                    error = failure_code(exc)
                    if isinstance(
                        exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
                    ):
                        settle(0)
                    deadline.remaining()
                    if attempt:
                        record_failure(timeout=isinstance(exc, httpx.TimeoutException))
                        raise
                    delay = retry_delay(None)
                    retry = True
                finally:
                    if begin is None or (retry and delay is not None):
                        monitoring.record(
                            "llm",
                            purpose,
                            started,
                            error=error,
                            retry=bool(attempt),
                            model=model,
                            data=data,
                        )
        finally:
            circuit.finish(generation, failed)
        if on_retry:
            on_retry()
        deadline.remaining(delay)
        sleep(delay)
        if fallback:
            payload = {**payload, "model": fallback}
