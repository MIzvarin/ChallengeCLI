"""Offline billing checks for OpenCode Go and the Flash fallback."""

import unittest
from datetime import datetime, timezone
from decimal import Decimal

from fitagent.pricing import flash_estimate, price

DEFAULT_MODEL = "deepseek-v4.1-flash"

NOW = datetime(2026, 12, 16, 1, tzinfo=timezone.utc)
TOKENS = {"prompt_tokens": 200, "completion_tokens": 10, "prompt_cache_hit_tokens": 100}


class FlashPricingTests(unittest.TestCase):
    def test_real_cost_including_zero_overrides_list_price_and_estimate(self):
        for amount in (0, 0.003412):
            data = {"usage": {**TOKENS, "cost": amount, "opencode": {"list_cost": 12}}}
            self.assertEqual(price(data, DEFAULT_MODEL, NOW), (Decimal(str(amount)), "provider"))
            self.assertEqual(flash_estimate(data, DEFAULT_MODEL, NOW), Decimal("0.0000426"))

    def test_non_billable_cost_fields_fall_back_to_flash(self):
        for fields in (
            {"cost": -1},
            {"cost": False},
            {"cost": None},
            {"cost": float("inf")},
            {"cost": float("nan")},
            {"cost": 55, "opencode": {"estimated": True}},
        ):
            data = {"usage": {**TOKENS, **fields}}
            self.assertEqual(price(data, DEFAULT_MODEL, NOW), (Decimal("0.0000426"), "estimate"))

    def test_peak_boundaries_utc(self):
        for hour in (0, 1, 3, 4, 5, 6, 9, 10):
            expected = "0.0000426" if hour in (1, 3, 6, 9) else "0.0000213"
            result = price({"usage": TOKENS}, DEFAULT_MODEL, NOW.replace(hour=hour))
            self.assertEqual(result, (Decimal(expected), "estimate"))

    def test_holidays_weekend_and_timezone(self):
        for day in ("2026-10-01", "2026-12-19", "2027-02-08"):
            when = datetime.fromisoformat(day + "T09:00:00+08:00")
            result = price({"usage": TOKENS}, DEFAULT_MODEL, when)
            self.assertEqual(result, (Decimal("0.0000213"), "estimate"))
        when = datetime.fromisoformat("2026-12-16T12:00:00+08:00")
        data = {"usage": {"input_tokens": 1, "output_tokens": 0}}
        self.assertEqual(price(data, DEFAULT_MODEL, when), (Decimal("0.00000015"), "estimate"))

    def test_no_fabricated_zero_or_wrong_model_price(self):
        for data in (
            None,
            {},
            {"usage": {"input_tokens": 5}},
            {"usage": {**TOKENS, "prompt_tokens": 1}},
        ):
            self.assertEqual(price(data, DEFAULT_MODEL, NOW), (None, None))
        self.assertEqual(price({"usage": TOKENS}, "deepseek-v4-pro", NOW), (None, None))
