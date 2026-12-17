"""OpenAI-compatible embeddings with OpenCode Go defaults."""

import math
import os
from uuid import uuid4

import httpx

from fitagent.inference import post
from fitagent.provider import offline_mode
from fitagent.tokens import api_usage

GO_EMBEDDINGS_URL = "https://opencode.ai/inference/go/openai/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding-8b"
BATCH_SIZE = 32


def embedding_settings():
    if offline_mode():
        raise ValueError(
            "Сетевые запросы отключены. Для поиска по справке включите доступ к облаку."
        )
    endpoint = os.environ.get("FITAGENT_EMBEDDINGS_URL", GO_EMBEDDINGS_URL).strip()
    model = os.environ.get("FITAGENT_EMBEDDINGS_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    key = os.environ.get("FITAGENT_EMBEDDINGS_API_KEY", "").strip()
    if not key and endpoint == GO_EMBEDDINGS_URL:
        key = os.environ.get("OPENCODE_API_KEY", "").strip()
    try:
        url = httpx.URL(endpoint)
        valid_url = (
            url.scheme == "https" and url.host and not (url.userinfo or url.query or url.fragment)
        )
    except httpx.InvalidURL:
        valid_url = False
    if not valid_url or not model:
        raise ValueError("Укажите в .env HTTPS-адрес API эмбеддингов без ключа в URL и имя модели.")
    if not key:
        name = (
            "OPENCODE_API_KEY" if endpoint == GO_EMBEDDINGS_URL else "FITAGENT_EMBEDDINGS_API_KEY"
        )
        raise ValueError(f"Укажите ключ API эмбеддингов в .env: {name}.")
    if not key.isascii() or not key.isprintable():
        raise ValueError("Проверьте ключ API эмбеддингов в .env: вставьте его одной строкой.")
    return endpoint, model, key


def embed_texts(client, settings, texts, *, audit=None):
    endpoint, model, key = settings
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        if audit is not None:
            request = {"purpose": "help_embeddings", "request_id": str(uuid4())}
            audit("api_request", request)
        try:
            response = post(
                client,
                endpoint,
                headers={
                    "User-Agent": "fitagent/0.1.0",
                    **({"Authorization": f"Bearer {key}"} if key else {}),
                },
                purpose="help_embeddings",
                payload={"model": model, "input": batch, "encoding_format": "float"},
            )
        except httpx.HTTPError:
            raise ValueError(
                "Не удалось связаться с API эмбеддингов. Проверьте подключение и повторите команду."
            ) from None
        if response.status_code in (401, 403):
            raise ValueError("API эмбеддингов отклонил запрос. Проверьте ключ и доступ к модели.")
        if response.status_code == 429:
            raise ValueError("Достигнут лимит API эмбеддингов. Проверьте лимиты и повторите позже.")
        if response.status_code != 200:
            raise ValueError("API эмбеддингов не выполнил запрос. Проверьте адрес и имя модели.")
        try:
            data = response.json()
            if audit is not None:
                audit("api_usage", {**request, **api_usage(data), "output_tokens": 0})
            vectors.extend(_ordered_vectors(data["data"], len(batch)))
        except (ValueError, KeyError, TypeError, OverflowError):
            raise ValueError(
                "API эмбеддингов вернул неверные векторы. Проверьте модель и повторите команду."
            ) from None

    if not vectors or any(len(vector) != len(vectors[0]) for vector in vectors):
        raise ValueError("Не получены векторы одинаковой размерности. Проверьте модель.")
    return vectors


def _ordered_vectors(records, size):
    if not isinstance(records, list) or len(records) != size:
        raise ValueError
    ordered = [None] * size
    for record in records:
        index = record["index"]
        values = record["embedding"]
        if type(index) is not int or not 0 <= index < size or ordered[index] is not None:
            raise ValueError
        if not isinstance(values, list) or not values:
            raise ValueError
        if not all(type(value) in (float, int) and math.isfinite(value) for value in values):
            raise ValueError
        norm = math.hypot(*values)
        if not 0 < norm < math.inf:
            raise ValueError
        # Unit vectors preserve cosine similarity and can safely be stored as float32.
        ordered[index] = tuple(value / norm for value in values)
    return ordered
