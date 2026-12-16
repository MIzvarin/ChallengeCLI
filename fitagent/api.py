"""Authenticated HTTP interface for the Android and web clients."""

import re
from contextlib import nullcontext
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.exceptions import HTTPException as HTTPError

from fitagent.auth import authenticate, current_session, rotate, signing_key
from fitagent.monitoring import chat_scope, lifespan, record
from fitagent.postgres import PostgresStorage, database
from fitagent.server import handle, poll

app = FastAPI(
    lifespan=lifespan,
    title="FitAgent",
    docs_url=None,
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
BUSY = "Запрос уже обрабатывается. Подождите и повторите попытку."
FAILED = "Не удалось обработать запрос. Повторите попытку позже."
TURNS = BoundedSemaphore(3)
FIELDS = {
    "username": "Логин должен содержать от 3 до 64 латинских букв, цифр или знаков . _ -.",
    "password": "Введите пароль длиной от 8 до 128 символов.",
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
        with chat_scope() if request.url.path == "/api/chat" else nullcontext():
            response = await call_next(request)
    except Exception:
        # Never pass database errors, input, or provider responses to ASGI logs.
        response = JSONResponse({"detail": FAILED}, status_code=503)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(HTTPError)
async def http_error(request, exc):
    detail = {
        404: "Адрес не найден. Проверьте ссылку.",
        405: "Способ отправки не поддерживается. Проверьте запрос.",
    }.get(exc.status_code, exc.detail)
    return JSONResponse({"detail": detail}, status_code=exc.status_code)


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


def process(identity, tasks, message=None):
    uid, sid = identity
    store = PostgresStorage(uid)
    if message is None:
        current = poll(store, sid)
        if current is not None:
            return current
    # A separate lock namespace serializes writes across workers without blocking log reads.
    if not TURNS.acquire(blocking=False):
        raise HTTPException(503, BUSY)
    try:
        with database().begin() as conn:
            if not conn.execute(
                text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": -uid}
            ).scalar():
                raise HTTPException(409, BUSY)
            try:
                return handle(store, sid, tasks, message)
            except ValueError as exc:
                detail = str(exc)
                if not re.match(r"[А-Яа-яЁё]", detail):
                    detail = FAILED
                raise HTTPException(422, detail) from None
    finally:
        TURNS.release()


@app.get("/api/state", response_model=ClientState)
def state(tasks: BackgroundTasks, identity=Depends(current_session)):
    return process(identity, tasks)


@app.post("/api/chat", response_model=ClientState)
def chat(data: ChatRequest, tasks: BackgroundTasks, identity=Depends(current_session)):
    message = data.text.strip()
    if not message or "\x00" in message:
        raise HTTPException(422, FIELDS["text"])
    started = perf_counter()
    error = None
    try:
        return process(identity, tasks, message)
    except HTTPError as exc:
        error = f"http_{exc.status_code}"
        raise
    except Exception:
        error = "internal"
        raise
    finally:
        record("agent", "chat", started, error=error)
