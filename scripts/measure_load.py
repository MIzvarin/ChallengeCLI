"""Exercise real API admission with isolated accounts and deterministic slow work."""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import perf_counter, sleep
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from fitagent import api


def run(count, processing_seconds):
    ready = Barrier(count)
    active = peak = 0
    lock = Lock()

    def work(*args):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        sleep(processing_seconds)
        with lock:
            active -= 1

    def request(uid):
        ready.wait()
        start = perf_counter()
        try:
            api.process((uid, "synthetic"), None, "Тест")
            status = 200
        except HTTPException as exc:
            status = exc.status_code
        return status, perf_counter() - start

    with (
        patch.object(api, "accept_request", return_value=0, create=True),
        patch.object(api, "database", MagicMock()),
        patch.object(api, "PostgresStorage"),
        patch.object(api, "handle", work),
        ThreadPoolExecutor(count) as pool,
    ):
        results = list(pool.map(request, range(1, count + 1)))
    durations = sorted(duration for _, duration in results)
    print(
        json.dumps(
            dict(
                users=count,
                processing_seconds=processing_seconds,
                queue_timeout=sum(s == 503 and elapsed >= 60 for s, elapsed in results),
                peak=peak,
                success=sum(s == 200 for s, _ in results),
                rejected=[s for s, _ in results if s != 200],
                p50_ms=round(durations[(count - 1) // 2] * 1000),
                p95_ms=round(durations[(95 * count - 1) // 100] * 1000),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processing-seconds",
        type=float,
        default=25.28,
        help="Время обработки сообщения в секундах. По умолчанию среднее из отчёта Дня 34.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.processing_seconds) or args.processing_seconds <= 0:
        parser.error("Укажите положительную длительность обработки в секундах.")
    for size in (1, 3, 10, 30):
        run(size, args.processing_seconds)
