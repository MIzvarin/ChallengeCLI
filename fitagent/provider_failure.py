"""Keep the cause of failed inference across domain error translations."""

from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil

_failure = ContextVar("provider_failure", default=None)


class ProviderFailure(Exception):
    """Expose only the retry interval and a safe description of the failure."""

    def __init__(self, status_code, retry_after=60):
        self.status_code = status_code
        self.retry_after = max(1, ceil(retry_after))
        reason = (
            "Помощник не успел ответить."
            if status_code == 504
            else "Сервис помощника временно недоступен."
        )
        super().__init__(
            f"{reason} Обновите чат и проверьте результат. "
            f"Если ответа нет, повторите запрос через {self.retry_after} с."
        )


def record_failure(*, timeout=False, retry_after=60):
    if _failure.get() is not None:
        _failure.set((504 if timeout else 503, retry_after))


def clear_failure():
    if _failure.get() is not None:
        _failure.set(())


def raise_if_failed():
    failure = _failure.get()
    if failure:
        raise ProviderFailure(*failure) from None


@contextmanager
def failure_scope():
    """Preserve successful fallbacks, quota denials and overall deadline errors."""
    token = _failure.set(())
    try:
        yield
    except ValueError:
        raise_if_failed()
        raise
    finally:
        _failure.reset(token)
