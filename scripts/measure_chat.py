"""Measure real model calls on synthetic accounts, without storing chat or credentials."""

import json
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from dotenv import load_dotenv

from fitagent import monitoring, pricing
from fitagent.domain import validate_profile
from fitagent.server import build_service
from fitagent.storage import Storage
from fitagent.tokens import api_usage


def measure(question):
    events = []

    def observe(kind, name, started, *, data=None, model=None, error=None, **kwargs):
        if kind != "llm":
            return
        cost = getattr(pricing, "estimate", pricing.flash_estimate)(
            data, model, datetime.now(timezone.utc)
        )
        events.append(
            dict(
                name=name,
                model=model,
                error=error,
                seconds=round(perf_counter() - started, 3),
                cost=str(cost),
                **api_usage(data),
            )
        )

    with TemporaryDirectory() as directory, patch.object(monitoring, "record", observe):
        service = build_service(Storage(directory))
        service.save(validate_profile(180, 80, "мужской", "1996-01-01", "Стать сильнее", ""))
        with service.store.connect() as db:
            db.execute("UPDATE goals SET completed_at=CURRENT_TIMESTAMP")
        events.clear()
        start = perf_counter()
        try:
            ok = bool(service.chat(question))
        except Exception as exc:
            ok = type(exc).__name__
        return dict(ok=ok, seconds=round(perf_counter() - start, 3), events=events)


if __name__ == "__main__":
    load_dotenv(".env")
    for question in (
        "Сколько белка мне нужно в день?",
        "Как постепенно добавить прогулки несколько раз в неделю?",
        "Чем отличаются белки и углеводы?",
    ):
        print(json.dumps(measure(question)), flush=True)
