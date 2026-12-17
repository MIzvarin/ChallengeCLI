"""Deduplicate chat operations even if a response was lost after a domain commit."""

import hmac
from contextlib import contextmanager

from fastapi import HTTPException
from sqlalchemy import text

from fitagent.auth import signing_key
from fitagent.deadline import remaining


def fingerprint(uid, local_id, message):
    # Avoid storing either the message or a searchable hash of common commands.
    data = f"{uid}:{local_id}:{message}".encode()
    return hmac.digest(signing_key().encode(), data, "sha256")


def is_replay(conn, uid, local_id, digest):
    """Called under the account advisory lock, including for retries at full quota."""
    row = conn.execute(
        text("""SELECT fingerprint, completed FROM chat_receipts
                WHERE account_id=:uid AND local_id=:local_id
                  AND accepted_at > statement_timestamp() - interval '24 hours'"""),
        dict(uid=uid, local_id=local_id),
    ).first()
    if row is None:
        return False
    if not hmac.compare_digest(row.fingerprint, digest):
        detail = (
            "Идентификатор сообщения уже использован для другого текста. Отправьте новое сообщение."
        )
    elif not row.completed:
        # A previous attempt may have committed some changes before it failed.
        detail = "Не удалось подтвердить результат. Обновите чат и проверьте его перед повторной отправкой."
    else:
        return True
    raise HTTPException(409, detail, headers={"X-Chat-Final": "1"})


def claim(conn, uid, local_id, digest):
    """Commit this marker together with the quota slot before any domain changes."""
    conn.execute(
        text(
            "DELETE FROM chat_receipts WHERE accepted_at <= statement_timestamp() - interval '24 hours'"
        )
    )
    conn.execute(
        text("""INSERT INTO chat_receipts(account_id, local_id, fingerprint)
                VALUES (:uid, :local_id, :digest)"""),
        dict(uid=uid, local_id=local_id, digest=digest),
    )


def complete(conn, uid, local_id):
    conn.execute(
        text("""UPDATE chat_receipts SET completed=true
                WHERE account_id=:uid AND local_id=:local_id"""),
        dict(uid=uid, local_id=local_id),
    )


@contextmanager
def protect(engine, store, local_id):
    """Allow a new attempt only after a known failure without domain writes."""
    from fitagent.limits import BudgetExceeded
    from fitagent.provider_failure import ProviderFailure

    try:
        yield
    except (BudgetExceeded, ProviderFailure, ValueError):
        if local_id is None or store.has_domain_writes:
            raise
        remaining()
        # The request still has the account advisory lock. Domain connections
        # have unwound, and the outer transaction will roll back on this error.
        with engine.begin() as conn:
            conn.execute(
                text("""DELETE FROM chat_receipts
                        WHERE account_id=:uid AND local_id=:local_id AND NOT completed"""),
                dict(uid=store.account_id, local_id=local_id),
            )
        raise
