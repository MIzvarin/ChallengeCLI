"""Login and expiring token pairs with server-side revocation and refresh rotation."""

import os
from datetime import datetime, timedelta, timezone
from threading import BoundedSemaphore
from uuid import UUID, uuid4

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import Header, HTTPException
from sqlalchemy import text

from fitagent.postgres import database

PASSWORDS = PasswordHasher(parallelism=1)
# Bound peak memory on small VPS machines even if several clients register concurrently.
HASH_SLOTS = BoundedSemaphore(2)
DELETE_WINDOW = text("DELETE FROM chat_state WHERE owner_id=:uid AND key=:key")
ACCESS = timedelta(minutes=15)
SESSION = timedelta(days=30)
AUTH_ERROR = "Сессия истекла или недействительна. Войдите снова."


def signing_key():
    key = os.environ.get("JWT_SECRET", "")
    if len(key.encode()) < 32:
        raise RuntimeError("Укажите секрет подписи длиной от 32 байт.")
    return key


def encode_pair(account, sid, refresh, expiration):
    now = datetime.now(timezone.utc)
    key = signing_key()
    claims = {"sub": str(account), "sid": str(sid), "iat": now}
    return {
        "access_token": jwt.encode(
            dict(claims, kind="access", exp=min(now + ACCESS, expiration)),
            key,
            algorithm="HS256",
        ),
        "refresh_token": jwt.encode(
            dict(claims, kind="refresh", exp=expiration, jti=str(refresh)),
            key,
            algorithm="HS256",
        ),
    }


def decode_token(token, kind):
    try:
        claims = jwt.decode(
            token,
            signing_key(),
            algorithms=["HS256"],
            options={"require": ["exp", "iat", "sub", "sid", "kind"]},
        )
        if claims["kind"] == kind:
            return dict(
                uid=int(claims["sub"]),
                sid=UUID(claims["sid"]),
                refresh=UUID(claims["jti"]) if kind == "refresh" else None,
            )
    except (jwt.InvalidTokenError, ValueError, TypeError, KeyError, AttributeError):
        pass
    raise HTTPException(401, AUTH_ERROR)


def _verified_account(username, password):
    with database().connect() as conn:
        row = conn.execute(
            text("SELECT id, password_hash FROM accounts WHERE username=:name"),
            {"name": username},
        ).first()
    if row is None:
        # Keep the cost of unknown accounts comparable to a failed password check.
        PASSWORDS.hash(password)
    else:
        try:
            PASSWORDS.verify(row.password_hash, password)
            return row.id
        except VerificationError:
            pass
    raise HTTPException(401, "Неверный логин или пароль. Проверьте ввод.")


def authenticate(username, password, register=False):
    if not password.strip() or "\x00" in password:
        raise HTTPException(
            422,
            "Пароль должен содержать от 8 до 128 символов и не может состоять только из пробелов.",
        )
    username = username.lower()
    with HASH_SLOTS:
        if register:
            hashed = PASSWORDS.hash(password)
        else:
            uid = _verified_account(username, password)
    with database().begin() as conn:
        if register:
            uid = conn.execute(
                text(
                    "INSERT INTO accounts(username,password_hash) VALUES (:name,:hashed) ON CONFLICT DO NOTHING RETURNING id"
                ),
                dict(name=username, hashed=hashed),
            ).scalar_one_or_none()
            if uid is None:
                raise HTTPException(409, "Этот логин занят. Выберите другой или войдите.")
        sid, refresh = uuid4(), uuid4()
        expiration = datetime.now(timezone.utc) + SESSION
        expired = conn.execute(
            text("DELETE FROM sessions WHERE expires_at <= now() RETURNING account_id, id")
        ).all()
        if expired:
            conn.execute(
                DELETE_WINDOW,
                [dict(uid=owner, key=f"window:{session}") for owner, session in expired],
            )
        conn.execute(
            text(
                "INSERT INTO sessions(id,account_id,refresh_id,expires_at) VALUES (:sid,:uid,:refresh,:expiration)"
            ),
            dict(sid=sid, uid=uid, refresh=refresh, expiration=expiration),
        )
        return encode_pair(uid, sid, refresh, expiration)


def rotate(token, logout=False):
    ids = decode_token(token, "refresh")
    ids["next_id"] = uuid4()
    operation = "DELETE FROM sessions" if logout else "UPDATE sessions SET refresh_id=:next_id"
    with database().begin() as conn:
        expiration = conn.execute(
            text(
                operation
                + " WHERE id=:sid AND account_id=:uid AND refresh_id=:refresh AND expires_at>now() RETURNING expires_at"
            ),
            ids,
        ).scalar_one_or_none()
        if not expiration:
            raise HTTPException(401, AUTH_ERROR)
        if logout:
            conn.execute(DELETE_WINDOW, dict(uid=ids["uid"], key=f"window:{ids['sid']}"))
        else:
            return encode_pair(ids["uid"], ids["sid"], ids["next_id"], expiration)


def current_session(authorization: str = Header(default="")):
    kind, _, token = authorization.partition(" ")
    if kind.casefold() != "bearer":
        raise HTTPException(401, AUTH_ERROR)
    ids = decode_token(token, "access")
    with database().connect() as conn:
        valid = conn.execute(
            text("SELECT 1 FROM sessions WHERE id=:sid AND account_id=:uid AND expires_at>now()"),
            ids,
        ).scalar()
    if not valid:
        raise HTTPException(401, AUTH_ERROR)
    return ids["uid"], ids["sid"]
