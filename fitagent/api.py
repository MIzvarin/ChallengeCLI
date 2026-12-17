"""Authenticated HTTP interface for the Android and web clients."""

import asyncio
import re
from datetime import datetime, timedelta, timezone
from math import ceil
from time import perf_counter
from typing import Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import UUID4, BaseModel, Field
from sqlalchemy import text
from starlette.exceptions import HTTPException as HTTPError

from fitagent import chat_receipts, deadline
from fitagent.auth import AUTH_ERROR, authenticate, current_session, rotate, signing_key
from fitagent.deadline import DeadlineExceeded, remaining
from fitagent.limits import TURNS, BudgetExceeded, accept_request, budget_scope
from fitagent.monitoring import chat_scope, lifespan, record
from fitagent.postgres import PostgresStorage, database
from fitagent.provider_failure import ProviderFailure, failure_scope
from fitagent.server import build_service, handle, poll, snapshot

app = FastAPI(
    lifespan=lifespan,
    title="FitAgent",
    docs_url=None,
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
BUSY = "Запрос уже обрабатывается. Подождите и повторите попытку."
FAILED = "Не удалось обработать запрос. Повторите попытку позже."
FIELDS = {
    "username": "Логин должен содержать от 3 до 64 латинских букв, цифр или знаков . _ -.",
    "password": "Введите пароль длиной от 8 до 128 символов.",
    "localId": "Идентификатор сообщения localId должен быть в формате UUID версии 4. Обновите приложение и повторите отправку.",
    "text": "Введите сообщение длиной от 1 до 8 000 символов.",
    "refresh_token": "Сессия недействительна. Войдите снова.",
}


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9._-]{3,64}$")
    password: str = Field(min_length=8, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=2048)


class ChatRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    local_id: Optional[UUID4] = Field(default=None, alias="localId")


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str


class ChatMessage(BaseModel):
    role: Literal["assistant", "user"]
    content: str


class WeightMeasurement(BaseModel):
    date: str
    weight: float


class TokenUsage(BaseModel):
    input: Optional[int]
    output: Optional[int]
    total: Optional[int]
    points: list[Optional[int]]


class ClientState(BaseModel):
    messages: list[ChatMessage]
    profile: str
    profile_ready: bool
    progress: list[WeightMeasurement]
    logs: list[str]
    tokens: TokenUsage
    choices: list[str]


@app.middleware("http")
async def privacy(request, call_next):
    try:
        if request.url.path == "/api/chat":
            with chat_scope(), deadline.time_budget(deadline.CHAT_SECONDS):
                try:
                    response = await asyncio.wait_for(call_next(request), deadline.CHAT_SECONDS)
                except asyncio.TimeoutError as exc:
                    response = await deadline_error(request, exc)
        else:
            response = await call_next(request)
    except Exception:
        # Never pass database errors, input, or provider responses to ASGI logs.
        response = JSONResponse({"detail": FAILED}, status_code=503)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(DeadlineExceeded)
async def deadline_error(request, exc):
    return JSONResponse(
        {
            "detail": "Время обработки истекло. Обновите чат и проверьте результат перед повторной отправкой."
        },
        status_code=504,
        headers={"Retry-After": "1"},
    )


@app.exception_handler(HTTPError)
async def http_error(request, exc):
    detail = {
        404: "Адрес не найден. Проверьте ссылку.",
        405: "Способ отправки не поддерживается. Проверьте запрос.",
    }.get(exc.status_code, exc.detail)
    return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    details = [
        FIELDS[item["loc"][-1]]
        for item in exc.errors()
        if item["loc"] and item["loc"][-1] in FIELDS
    ]
    return JSONResponse(
        {"detail": " ".join(details) or "Не удалось прочитать данные. Проверьте формат запроса."},
        status_code=422,
    )


@app.get("/api/health")
def health():
    signing_key()
    with database().connect() as conn:
        conn.execute(text("SELECT 1 FROM accounts JOIN sessions ON false LIMIT 1"))
    return {"status": "ok"}


@app.post("/api/auth/register", response_model=TokenPair)
def register(data: Credentials):
    return authenticate(data.username, data.password, register=True)


@app.post("/api/auth/login", response_model=TokenPair)
def login(data: Credentials):
    return authenticate(data.username, data.password)


@app.post("/api/auth/refresh", response_model=TokenPair)
def refresh(data: RefreshRequest):
    return rotate(data.refresh_token)


@app.post("/api/auth/logout", status_code=204)
def logout(data: RefreshRequest):
    rotate(data.refresh_token, logout=True)
    return Response(status_code=204)


def process(identity, tasks, message=None, *, local_id=None, opened=False):
    uid, sid = identity
    store = PostgresStorage(uid)
    if message is None:
        current = poll(store, sid, tasks) if opened else poll(store, sid)
        if current is not None:
            return current
    with TURNS.slot(uid) as status:
        if status == "busy":
            raise HTTPException(409, BUSY)
        if status != "wait":
            detail = (
                "Очередь заполнена."
                if status == "full"
                else "За минуту место в очереди не освободилось."
            )
            raise HTTPException(
                503, detail + " Повторите запрос через минуту.", headers={"Retry-After": "60"}
            )
        engine = database()
        with engine.begin() as conn:
            # Recheck revocation after waiting, before any work on the account.
            if not conn.execute(
                text(
                    "SELECT 1 FROM sessions WHERE account_id=:uid AND id=:sid AND expires_at>now()"
                ),
                {"uid": uid, "sid": sid},
            ).scalar():
                raise HTTPException(401, AUTH_ERROR)
            if not conn.execute(
                text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": -uid}
            ).scalar():
                raise HTTPException(409, BUSY)
            if message is not None:
                started = perf_counter()
                remaining()
                if local_id is None:
                    wait = accept_request(engine, uid)
                else:
                    digest = chat_receipts.fingerprint(uid, local_id, message)
                    if chat_receipts.is_replay(conn, uid, local_id, digest):
                        current = poll(store, sid)
                        if current is not None:
                            return current
                        # A different session or day has no active window. Never
                        # start a new turn or enqueue work on behalf of a replay.
                        with store.connect():
                            return snapshot(build_service(store))
                    wait = accept_request(engine, uid, local_id=local_id, digest=digest)
                if wait:
                    record("quota", "user", started)
                    raise HTTPException(
                        429,
                        f"Достигнут лимит сообщений за час. Повторите через {ceil(wait / 60)} мин.",
                        headers={"Retry-After": str(wait)},
                    )
            try:
                with (
                    chat_receipts.protect(engine, store, local_id),
                    failure_scope(),
                    budget_scope(),
                ):
                    remaining()
                    result = handle(store, sid, tasks, message)
                    remaining()
                if local_id is not None:
                    chat_receipts.complete(conn, uid, local_id)
                return result
            except ProviderFailure as exc:
                raise HTTPException(
                    exc.status_code, str(exc), headers={"Retry-After": str(exc.retry_after)}
                ) from None
            except BudgetExceeded:
                now = datetime.now(timezone(timedelta(hours=3)))
                midnight = (now + timedelta(days=1)).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                raise HTTPException(
                    429,
                    "Дневного бюджета помощника недостаточно. Повторите после 00:00 МСК. "
                    "Профиль и сохранённые данные доступны.",
                    headers={"Retry-After": str(ceil((midnight - now).total_seconds()))},
                ) from None
            except ValueError as exc:
                detail = str(exc)
                if not re.match(r"[А-Яа-яЁё]", detail):
                    detail = FAILED
                raise HTTPException(422, detail) from None


@app.get("/api/state", response_model=ClientState)
def state(
    tasks: BackgroundTasks,
    identity=Depends(current_session),
    x_chat_open: Optional[str] = Header(default=None),
):
    if x_chat_open == "1":
        return process(identity, tasks, opened=True)
    return process(identity, tasks)


@app.post("/api/chat", response_model=ClientState)
def chat(data: ChatRequest, tasks: BackgroundTasks, identity=Depends(current_session)):
    remaining()
    message = data.text.strip()
    if not message or "\x00" in message:
        raise HTTPException(422, FIELDS["text"])
    started = perf_counter()
    error = None
    try:
        if data.local_id is not None:
            return process(identity, tasks, message, local_id=data.local_id)
        return process(identity, tasks, message)
    except DeadlineExceeded:
        error = "http_504"
        raise
    except HTTPError as exc:
        error = f"http_{exc.status_code}"
        raise
    except Exception:
        error = "internal"
        raise
    finally:
        record("agent", "chat", started, error=error)
