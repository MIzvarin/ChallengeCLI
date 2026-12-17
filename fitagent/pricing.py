"""USD per inference call. Never interpret a subscription's list price as a charge."""

from datetime import timezone
from decimal import Decimal

from fitagent.tokens import api_usage

FLASH_MODELS = {
    "deepseek-flash",
    "deepseek-v4-flash",
    "deepseek-v4-flash-vision-exp",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1214",
}

# Inclusive month/day ranges. Update when the State Council publishes the next calendar.
# https://www.gov.cn/zhengce/zhengceku/202511/content_7047091.htm
# https://www.gov.cn/zhengce/content/202611/content_7085101.htm
HOLIDAYS = {
    2026: [(101, 103), (215, 223), (404, 406), (501, 505), (619, 621), (925, 927), (1001, 1007)],
    2027: [(101, 103), (205, 213), (403, 405), (501, 505), (609, 609), (915, 915), (1001, 1007)],
}


def _peak(when):
    utc = when.astimezone(timezone.utc)
    if utc.weekday() >= 5 or not (1 <= utc.hour < 4 or 6 <= utc.hour < 10):
        return False
    # Both UTC peak windows fall on the same calendar day in Beijing.
    day = utc.month * 100 + utc.day
    return not any(start <= day <= end for start, end in HOLIDAYS.get(utc.year, ()))


def flash_estimate(data, model, when):
    """Estimate using https://api-docs.deepseek.com/quick_start/pricing (2026-12-16)."""
    if not isinstance(model, str) or model.lower().split("/")[-1] not in FLASH_MODELS:
        return None
    usage = api_usage(data)
    incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
    cached = usage["cached_tokens"] or 0
    if incoming is None or outgoing is None or cached > incoming:
        return None
    # Missing cache details mean no discount. Peak prices are double.
    per_million = (
        Decimal("0.003") * cached
        + Decimal("0.15") * (incoming - cached)
        + Decimal("0.60") * outgoing
    )
    return per_million * (2 if _peak(when) else 1) / 1_000_000


def price(data, model, when):
    """Prefer usage.cost, including zero for Go. https://opencode.ai/docs/console/api/inference/"""
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict):
        meta = usage.get("opencode")
        estimated = isinstance(meta, dict) and meta.get("estimated") is True
        cost = usage.get("cost")
        if not estimated and type(cost) in (float, int, Decimal):
            amount = Decimal(str(cost))
            if amount.is_finite() and amount >= 0:
                return amount, "provider"
    amount = estimate(data, model, when)
    return amount, "estimate" if amount is not None else None


def estimate(data, model, when):
    """List-price equivalent, even for calls fully covered by a subscription."""
    usage = api_usage(data)
    incoming = usage["input_tokens"]
    cached = usage["cached_tokens"] or 0
    if incoming is None or cached > incoming:
        return None
    if model == "gpt-6-luna":
        outgoing = usage["output_tokens"]
        if outgoing is None:
            return None
        rate = 2 if incoming > 272000 else 1
        return (
            Decimal("0.01") * rate * (10 * incoming - 9 * cached)
            + Decimal("0.25") * (rate + 1) * outgoing
        ) / 1_000_000
    if model in INPUT_PRICES:
        return INPUT_PRICES[model] * incoming / 1_000_000
    return flash_estimate(data, model, when)


INPUT_PRICES = {"jev-1.14": Decimal("0.042"), "qwen3-embedding-8b": Decimal("0.01")}


def upper_cost(payload, model, output_limit):
    """Bound uncached usage using UTF-8 bytes and the largest applicable rates."""
    import json

    incoming = len(json.dumps(payload, ensure_ascii=False).encode()) + 1024
    if model in INPUT_PRICES:
        return INPUT_PRICES[model] * incoming / 1_000_000
    # DeepSeek's maximum output for requests without an explicit cap is 384k.
    return (Decimal("0.30") * incoming + Decimal("1.20") * (output_limit or 384000)) / 1_000_000
