"""Direct OpenCode Go transports for chat and strict structured responses."""

import json
import os
from uuid import uuid4

import httpx

from fitagent import monitoring
from fitagent.inference import LUNA_MODEL, post
from fitagent.memory_schema import unique_object, validate_shape
from fitagent.operation_metrics import failure_code, model_retry
from fitagent.provider_failure import record_failure
from fitagent.safety_schema import SafetyValidationError
from fitagent.tokens import api_usage

MEMORY_URL = "https://opencode.ai/inference/go/openai/v1/responses"
DEFAULT_MODEL = "deepseek-v4.1-flash"
MEMORY_OUTPUT_LIMIT = 8192
GO_CHAT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
ROUTING_PURPOSES = {"help_route", "training_route", "assistant_tool", "unified_route"}
LUNA_PURPOSES = {*ROUTING_PURPOSES, "help_answer"}


class RoutingServiceError(ValueError):
    """Only expose fixed, user-facing descriptions to chat routers."""

    NETWORK = "Не удалось связаться с сервисом помощника. Повторите сообщение через минуту."
    UNAVAILABLE = "Сервис помощника сейчас недоступен. Повторите сообщение позже."
    RESPONSE = "Сервис помощника прислал некорректный ответ. Повторите сообщение."
    OFFLINE = "Сетевые запросы отключены. Для ответа включите доступ к облаку."


def offline_mode():
    return os.environ.get("FITAGENT_OFFLINE", "").strip().casefold() in {"1", "true", "yes"}


class ModelClient:
    def __init__(self, key, url, model, session_id, audit):
        self.key, self.url, self.model = key, url, model
        self.session_id, self.audit = session_id, audit
        if not url.startswith("https://"):
            raise ValueError("API URL должен использовать HTTPS.")

    def generate(self, messages, max_tokens, purpose):
        payload = {"model": self.model, "messages": messages, "stream": False}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return self._post(self.url, payload, purpose, self.model, max_tokens, self._chat_text)

    @staticmethod
    def _chat_text(data, purpose):
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Ответ обрезан лимитом модели; результат не сохранён как полный.")
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("API вернул пустой ответ.")
            return text.strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ValueError("API вернул неверный формат ответа. Повторите запрос.") from None

    def generate_structured(self, messages, schema, purpose="memory_extraction"):
        """Keep the strict output schema across provider switches."""
        model = LUNA_MODEL if purpose in LUNA_PURPOSES else DEFAULT_MODEL
        output_limit = None if purpose == "nutrition_selection" else MEMORY_OUTPUT_LIMIT
        payload = {
            "model": model,
            "input": messages,
            "stream": False,
            "store": False,
            "reasoning": {"effort": "none"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "safety_check" if purpose.startswith("safety_") else "sticky_facts",
                    "strict": True,
                    "schema": schema,
                }
            },
        }
        if output_limit is not None:
            payload["max_output_tokens"] = output_limit
        return self._post(MEMORY_URL, payload, purpose, model, output_limit, self._structured_text)

    @staticmethod
    def _structured_text(data, purpose):
        failure_reason = "response_protocol"
        try:
            if data["status"] != "completed":
                failure_reason = "response_incomplete"
                incomplete = data.get("incomplete_details")
                if isinstance(incomplete, dict) and incomplete.get("reason") == "max_output_tokens":
                    failure_reason = "output_limit"
                raise ValueError
            texts = []
            for item in data["output"]:
                if item["type"] == "reasoning":
                    continue
                if item["type"] != "message" or item["role"] != "assistant":
                    raise ValueError
                if item["status"] != "completed":
                    failure_reason = "response_incomplete"
                    raise ValueError
                for part in item["content"]:
                    if part["type"] == "refusal":
                        failure_reason = "response_refusal"
                        raise ValueError
                    if part["type"] != "output_text" or not isinstance(part["text"], str):
                        raise ValueError
                    texts.append(part["text"])
            text = "".join(texts).strip()
            if not text:
                failure_reason = "response_empty"
                raise ValueError
            return text
        except (ValueError, KeyError, IndexError, TypeError):
            if purpose.startswith("safety_"):
                raise SafetyValidationError(failure_reason) from None
            if purpose in ROUTING_PURPOSES:
                raise RoutingServiceError(RoutingServiceError.RESPONSE) from None
            raise ValueError(
                "Модель не вернула полный структурированный ответ. Память не обновлена; повторите вопрос."
            ) from None

    def generate_safety(self, messages, stage):
        from fitagent.safety_schema import schema_from_safety_messages

        return self.generate_structured(
            messages, schema_from_safety_messages(messages), purpose="safety_" + stage
        )

    def _post(self, url, payload, purpose, model, output_limit, parse):
        if offline_mode():
            record_failure()
            if purpose in ROUTING_PURPOSES:
                raise RoutingServiceError(RoutingServiceError.OFFLINE)
            raise ValueError("Сетевые запросы отключены. Для ответа включите доступ к облаку.")
        if not self.key:
            record_failure()
            if purpose.startswith("safety_"):
                raise SafetyValidationError("missing_api_key")
            if purpose in ROUTING_PURPOSES:
                raise RoutingServiceError(RoutingServiceError.UNAVAILABLE)
            raise ValueError("Заполните OPENCODE_API_KEY в .env и перезапустите fitagent.")
        request = {"purpose": purpose}

        def begin(current, attempt, start):
            nonlocal started, model, retried
            started, model, retried = start, current, bool(attempt)
            request["request_id"] = str(uuid4())
            self.audit("api_request", {**request, "model": model, "output_limit": output_limit})

        def end_attempt():
            nonlocal started
            # The transport recorded the failed attempt. A budget denial can
            # prevent the next attempt from starting.
            started = None

        def validate(data, purpose):
            # Inspect the structured payload for availability tracking only. Domain
            # parsers retain their own diagnostics, including safety rule failures.
            raw = parse(data, purpose)
            schema = payload.get("text", {}).get("format", {}).get("schema")
            if schema:
                try:
                    validate_shape(json.loads(raw, object_pairs_hook=unique_object), schema)
                except (KeyError, TypeError, RecursionError):
                    raise ValueError from None

        started = None
        retried = False
        data = None
        error = "internal"
        timeout = (
            30 if purpose in ROUTING_PURPOSES else 90 if purpose.startswith("safety_") else 180
        )
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout, connect=10)) as client:
                response = post(
                    client,
                    url,
                    payload=payload,
                    purpose=purpose,
                    output_limit=output_limit,
                    begin=begin,
                    on_retry=end_attempt,
                    validate=validate,
                    fallback=DEFAULT_MODEL if model == LUNA_MODEL else None,
                    headers={
                        "Authorization": f"Bearer {self.key}",
                        "User-Agent": "fitagent/0.1.0",
                        "x-opencode-session": self.session_id,
                    },
                )
            if response.status_code != 200:
                error = f"http_{response.status_code}"
                self.audit("api_error", {**request, "status": response.status_code})
                if purpose.startswith("safety_"):
                    raise SafetyValidationError("http_error", http_status=response.status_code)
                if purpose in ROUTING_PURPOSES:
                    raise RoutingServiceError(RoutingServiceError.UNAVAILABLE)
                raise ValueError("Сервис помощника временно недоступен. Повторите запрос позже.")
            data = response.json()
            self.audit("api_usage", {**request, **api_usage(data)})
            if not isinstance(data, dict):
                raise TypeError
        except (
            httpx.HTTPError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            error = failure_code(exc)
            self.audit("api_error", {**request, "type": type(exc).__name__})
            if purpose in ROUTING_PURPOSES:
                if isinstance(exc, httpx.HTTPError):
                    raise RoutingServiceError(RoutingServiceError.NETWORK) from None
                raise RoutingServiceError(RoutingServiceError.RESPONSE) from None
            if purpose.startswith("safety_"):
                reason = "response_protocol"
                if isinstance(exc, httpx.TimeoutException):
                    reason = "request_timeout"
                elif isinstance(exc, httpx.HTTPError):
                    reason = "network_error"
                elif isinstance(exc, json.JSONDecodeError):
                    reason = "invalid_json"
                raise SafetyValidationError(reason) from None
            raise ValueError(
                "Не удалось получить ответ сервиса. Повторите запрос; проверьте подключение к интернету."
            ) from None

        else:
            error = "invalid_response"
            result = parse(data, purpose)
            error = None
            return result
        finally:
            if started is not None:
                monitoring.record(
                    "llm",
                    purpose,
                    started,
                    error=error,
                    retry=retried or model_retry.get(),
                    data=data if isinstance(data, dict) else None,
                    model=model,
                )
