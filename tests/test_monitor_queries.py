"""Contract checks for the Grafana reader and its fixed PostgreSQL reports."""

import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import create_engine

from fitagent.monitor_queries import checks, summary

MIDNIGHT = datetime(2026, 12, 16, tzinfo=timezone(timedelta(hours=3)))
NOW = MIDNIGHT + timedelta(minutes=2)


def response(result):
    return httpx.Response(
        200, json={"results": {"A": result}}, request=httpx.Request("POST", "http://grafana")
    )


def frame(raw):
    return response({"frames": [{"data": {"values": [[raw]]}}]})


@patch.dict(os.environ, GRAFANA_TOKEN="secret")
def test_reader():
    raw = json.dumps({"requests": 1, "errors": 0, "usd": 4, "p95_ms": 33})
    with patch("httpx.post", return_value=frame(raw)) as post:
        data = checks(MIDNIGHT, NOW)
        assert data["usd"] == 4 and type(data["p95_ms"]) is float
        params = post.call_args.kwargs
        assert params["headers"]["Authorization"] == "Bearer secret"
        assert not params["trust_env"]
        query = params["json"]["queries"][0]
        assert query["datasource"]["uid"] == "fitagent-postgres"
        assert "2026-12-15T21:00:00+00:00" in query["rawSql"]
        assert "interval '5 minutes'" in query["rawSql"]


def test_invalid_period():
    with patch("httpx.post") as post:
        for start in [NOW, NOW + timedelta(hours=1), NOW - timedelta(days=11), "user input"]:
            with unittest.TestCase().assertRaises(ValueError):
                summary(start, NOW)
        post.assert_not_called()


@patch.dict(os.environ, GRAFANA_TOKEN="secret")
def test_no_error_details():
    for result in (response({"error": "private SQL"}), frame("secret"), response({"frames": []})):
        with patch("httpx.post", return_value=result):
            with unittest.TestCase().assertRaises(RuntimeError) as error:
                summary(MIDNIGHT, NOW)
            assert "Повторите запрос" in str(error.exception)
            assert "secret" not in str(error.exception) and "SQL" not in str(error.exception)


@patch.dict(os.environ, GRAFANA_TOKEN="secret")
def test_postgres_reports():
    if not os.getenv("TEST_DATABASE_URL"):
        raise unittest.SkipTest("Для проверки отчётов укажите TEST_DATABASE_URL.")
    engine = create_engine(os.environ["TEST_DATABASE_URL"])
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("CREATE TEMP TABLE sample (LIKE monitoring.events)")
            base = """INSERT INTO sample (occurred_at,kind,name,duration_ms,error,retry,
                flash_usd,request_id,input_tokens,output_tokens) VALUES """
            key = uuid4()
            conn.exec_driver_sql(
                base
                + """
                (%s - interval '1 minute', 'llm','route',2,null,false,1,%s,3,7),
                (%s - interval '1 minute', 'agent','chat',100,null,false,null,null,null,null),
                (%s, 'llm','answer',23,null,true,4,%s,10,20),
                (%s, 'agent','chat',900,'timeout',false,null,%s,null,null),
                (%s, 'tool','plan',32,'internal',false,null,%s,null,null),
                (%s, 'llm','other',2,'timeout',false,null,null,null,null),
                (%s, 'agent','chat',987,null,false,null,null,null,null)
                """,
                (
                    MIDNIGHT,
                    key,
                    MIDNIGHT,
                    MIDNIGHT,
                    key,
                    MIDNIGHT,
                    key,
                    MIDNIGHT,
                    key,
                    MIDNIGHT,
                    NOW,
                ),
            )

            def execute(url, **kwargs):
                sql = kwargs["json"]["queries"][0]["rawSql"]
                sql = sql.replace("monitoring.events", "sample")
                sql = sql.replace(
                    "FROM daily_spending",
                    "FROM (SELECT NULL::date AS day, NULL::numeric AS usd) empty_ledger",
                )
                # Freeze the database clock alongside the synthetic events.
                sql = sql.replace("now()", f"TIMESTAMPTZ '{NOW.isoformat()}'")
                return frame(conn.exec_driver_sql(sql).scalar())

            with patch("httpx.post", side_effect=execute):
                assert checks(MIDNIGHT, NOW) == {
                    "requests": 2,
                    "errors": 1,
                    "usd": 4,
                    "p95_ms": 860,
                }
                report = summary(MIDNIGHT, NOW)
                assert report["requests"] == report["errors"] == report["retries"] == 1
                assert report["tool_errors"] == report["llm_errors"] == report["missing"] == 1
                assert report["usd"] == 4 and report["tokens"] == 30
                assert report["p95_ms"] == 900
                assert "$5." in report["expensive"][0] and str(key)[:8] in report["slow"][0]
                assert "16.12 00:00:00" in report["slow"][0]
                assert "plan" in report["tools"][0] and len(report["operations"]) == 2
                empty = summary(NOW + timedelta(seconds=1), NOW + timedelta(seconds=2))
                assert empty["requests"] == 0 and not empty["slow"] and not empty["expensive"]

                cutoff = NOW - timedelta(hours=240)
                partial, complete = uuid4(), uuid4()
                # Both finish 1 s after cleanup's cutoff. Only the second request
                # began inside retention, exactly on its inclusive boundary.
                for uid, duration, cost in [(partial, 1001, 8), (complete, 1000, 2)]:
                    conn.exec_driver_sql(
                        base
                        + """
                        (%s, 'llm','answer',10,null,false,%s,%s,3,7),
                        (%s, 'agent','chat',%s,null,false,null,%s,null,null)
                        """,
                        (
                            cutoff + timedelta(milliseconds=500),
                            cost,
                            uid,
                            cutoff + timedelta(seconds=1),
                            duration,
                            uid,
                        ),
                    )
                boundary = summary(cutoff, cutoff + timedelta(seconds=2))
                assert boundary["requests"] == 2 and boundary["usd"] == 10
                assert len(boundary["slow"]) == 2 and str(partial)[:8] in boundary["slow"][0]
                assert len(boundary["expensive"]) == 1
                assert str(complete)[:8] in boundary["expensive"][0]
    finally:
        engine.dispose()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
