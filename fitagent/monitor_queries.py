"""Read anonymous service aggregates via the read-only Grafana data source."""

import json
import os
from datetime import datetime, timedelta, timezone

import httpx

_URL = "http://grafana:3000/api/ds/query"
_FAILED = "Не удалось получить метрики из Grafana. Повторите запрос через минуту."

# Include pending reservations in alerts. Before migration, use completed calls.
_CHECKS = """
WITH recent AS (
    SELECT duration_ms, error FROM monitoring.events
    WHERE kind = 'agent' AND occurred_at >= {end} - interval '5 minutes'
      AND occurred_at < {end}
)
SELECT json_build_object(
    'requests', count(*),
    'errors', count(error),
    'p95_ms', coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms), 0),
    'usd', coalesce(
            (SELECT usd FROM daily_spending WHERE day = ({start} AT TIME ZONE 'Europe/Moscow')::date),
            (SELECT coalesce(sum(flash_usd), 0) FROM monitoring.events
            WHERE kind = 'llm' AND occurred_at >= {start} AND occurred_at < {end}))
)::text AS report FROM recent
"""

_SUMMARY = """
WITH events AS (
    SELECT * FROM monitoring.events
    WHERE occurred_at >= {start} AND occurred_at < {end}
), answers AS (
    SELECT request_id, duration_ms, occurred_at,
           to_char(occurred_at AT TIME ZONE 'Europe/Moscow', 'DD.MM HH24:MI:SS')
               || ' · ' || coalesce('#' || left(request_id::text, 8), 'без ID') AS label
    FROM events WHERE kind = 'agent'
), costs AS (
    SELECT request_id, sum(flash_usd) AS cost
    FROM monitoring.events
    WHERE kind = 'llm' AND request_id IN (
        SELECT request_id FROM answers
        -- Earlier calls may have expired even if every surviving call has a price.
        WHERE occurred_at - duration_ms * interval '1 millisecond'
              >= now() - interval '240 hours'
    )
    GROUP BY request_id HAVING count(flash_usd) = count(*)
), breakdown AS (
    SELECT kind, name, count(*) AS calls,
           name || ' · вызовов ' || count(*) || ', ошибок ' || count(error)
           || ', повторов ' || count(*) FILTER (WHERE retry)
           || ', в среднем ' || round(avg(duration_ms)::numeric) || ' мс'
           || CASE WHEN kind = 'llm' THEN ', $' || coalesce(round(sum(flash_usd), 8)::text, '—')
                   ELSE '' END AS line
    FROM events WHERE kind IN ('tool', 'llm') GROUP BY kind, name
)
SELECT json_build_object(
    'requests', count(*) FILTER (WHERE kind = 'agent'),
    'errors', count(error) FILTER (WHERE kind = 'agent'),
    'p95_ms', coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms)
                       FILTER (WHERE kind = 'agent'), 0),
    'usd', coalesce(sum(flash_usd) FILTER (WHERE kind = 'llm'), 0),
    'tokens', coalesce(sum(input_tokens), 0) + coalesce(sum(output_tokens), 0),
    'retries', count(*) FILTER (WHERE retry),
    'llm_errors', count(error) FILTER (WHERE kind = 'llm'),
    'tool_errors', count(error) FILTER (WHERE kind = 'tool'),
    'missing', count(*) FILTER (WHERE kind = 'llm' AND flash_usd IS NULL),
    'expensive', ARRAY(SELECT label || ' · $' || round(cost, 8)
                       FROM answers JOIN costs USING (request_id)
                       ORDER BY cost DESC, occurred_at DESC LIMIT 5),
    'slow', ARRAY(SELECT label || ' · ' || round(duration_ms::numeric) || ' мс'
                  FROM answers ORDER BY duration_ms DESC, occurred_at DESC LIMIT 5),
    'tools', ARRAY(SELECT line FROM breakdown WHERE kind = 'tool' ORDER BY calls DESC, name),
    'operations', ARRAY(SELECT line FROM breakdown WHERE kind = 'llm' ORDER BY calls DESC, name)
)::text AS report FROM events
"""


def _utc(value):
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("Укажите дату и время с часовым поясом.")
    return value.astimezone(timezone.utc)


def _query(sql, start, end):
    # Only canonical UTC timestamps enter the two constant SELECT templates.
    query = {
        "refId": "A",
        "datasource": {"type": "postgres", "uid": "fitagent-postgres"},
        "format": "table",
        "rawSql": sql.format(
            start=f"TIMESTAMPTZ '{start.isoformat()}'", end=f"TIMESTAMPTZ '{end.isoformat()}'"
        ),
    }
    body = {
        "queries": [query],
        "from": str(int(start.timestamp() * 1000)),
        "to": str(int(end.timestamp() * 1000)),
    }
    try:
        response = httpx.post(
            _URL,
            headers={"Authorization": "Bearer " + os.environ["GRAFANA_TOKEN"]},
            json=body,
            timeout=12,
            trust_env=False,
        )
        response.raise_for_status()
        result = response.json()["results"]["A"]
        if result.get("error") or result.get("status", 200) != 200:
            raise ValueError
        report = json.loads(result["frames"][0]["data"]["values"][0][0])
        for key in ("usd", "p95_ms"):
            report[key] = float(report[key])
        return report
    except (httpx.HTTPError, KeyError, TypeError, IndexError, AttributeError, ValueError):
        raise RuntimeError(_FAILED) from None


def summary(start, end):
    """Report events in [start, end) and rank complete requests by their finish time."""
    start, end = _utc(start), _utc(end)
    if not timedelta(0) < end - start <= timedelta(days=10):
        raise ValueError("Укажите период больше нуля и не длиннее 10 суток.")
    return _query(_SUMMARY, start, end)


def checks(midnight, now):
    """Read today's reserved and settled cost and the last five minutes of agent responses."""
    return _query(_CHECKS, _utc(midnight), _utc(now))
