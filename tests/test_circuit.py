"""Simulate provider failures without sending real inference traffic."""

import unittest
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import httpx

from fitagent import circuit, inference
from fitagent.circuit import CircuitBreaker
from fitagent.provider_failure import ProviderFailure, failure_scope


def test_only_one_probe_and_late_results_do_not_close_circuit():
    breaker = CircuitBreaker()
    with patch.object(circuit, "monotonic", return_value=0) as clock:
        late, _ = breaker.acquire()
        for failed in [True] * 4 + [False] + [True] * 5:
            generation, wait = breaker.acquire()
            assert not wait
            breaker.finish(generation, failed)
        breaker.finish(late, False)
        assert breaker.acquire() == (None, 30)
        clock.return_value = 29.5
        assert breaker.acquire() == (None, 1)
        clock.return_value = 30
        with ThreadPoolExecutor(10) as pool:
            probes = list(pool.map(lambda _: breaker.acquire(), range(10)))
        accepted = [token for token, wait in probes if not wait]
        assert len(accepted) == 1
        breaker.finish(accepted[0], True)
        assert breaker.acquire() == (None, 30)
        clock.return_value = 60
        token, wait = breaker.acquire()
        assert wait == 0
        breaker.finish(token, None)
        token, wait = breaker.acquire()
        assert wait == 0
        breaker.finish(token, False)
        assert breaker.acquire()[1] == breaker.acquire()[1] == 0


def test_skip_blocked_model_without_billing_and_probe_again():
    client = Mock()
    bad = httpx.Response(503)
    good = httpx.Response(200, json={})
    client.post.side_effect = [bad, good] * 5 + [good, good]

    def request():
        return inference.post(
            client,
            "test",
            headers={},
            payload={"model": "primary"},
            purpose="test",
            fallback="backup",
        )

    with (
        patch.object(inference, "circuits", defaultdict(CircuitBreaker)),
        patch.object(circuit, "monotonic", return_value=0) as clock,
        patch.object(inference, "sleep") as pause,
        patch.object(inference, "reservation") as reserve,
    ):
        for _ in range(6):
            assert request() is good
        assert pause.call_count == 5
        assert reserve.call_count == client.post.call_count == 11
        assert client.post.call_args.kwargs["json"]["model"] == "backup"
        clock.return_value = 30
        assert request() is good
        assert client.post.call_args.kwargs["json"]["model"] == "primary"


def test_both_unavailable_preserve_cooldown_without_sending():
    client = Mock()
    client.post.return_value = httpx.Response(503)
    with (
        patch.object(inference, "circuits", defaultdict(CircuitBreaker)),
        patch.object(circuit, "monotonic", return_value=0) as clock,
        patch.object(inference, "sleep"),
        patch.object(inference, "reservation") as reserve,
    ):

        def send():
            return inference.post(
                client, "test", headers={}, payload={"model": "a"}, purpose="test", fallback="b"
            )

        for _ in range(5):
            assert send().status_code == 503
        clock.return_value = 8
        with unittest.TestCase().assertRaises(ProviderFailure) as error, failure_scope():
            try:
                send()
            except httpx.ConnectError:
                raise ValueError from None
        assert error.exception.retry_after == 22
        assert error.exception.status_code == 503
        assert reserve.call_count == client.post.call_count == 10


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
