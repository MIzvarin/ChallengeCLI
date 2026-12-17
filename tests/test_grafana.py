"""Check the provisioned dashboard and run its raw queries in PostgreSQL when available."""

import json
import os
import unittest
from pathlib import Path

from sqlalchemy import create_engine

PROVISIONING = Path(__file__).resolve().parents[1] / "deploy" / "grafana"


def dashboard():
    return json.loads((PROVISIONING / "json" / "fitagent.json").read_text(encoding="utf-8"))


def test_provisioned_panels():
    source = (PROVISIONING / "datasources" / "postgres.yaml").read_text(encoding="utf-8")
    provider = (PROVISIONING / "dashboards" / "fitagent.yaml").read_text(encoding="utf-8")
    assert "path: /etc/grafana/provisioning/json" in provider
    assert "user: fitagent_monitor" in source and "password: $GRAFANA_DB_PASSWORD" in source
    config = dashboard()
    assert config["time"] == {"from": "now-24h", "to": "now"}
    panels = config["panels"]
    assert len({panel["id"] for panel in panels}) == len(panels)
    queries = []
    for panel in panels:
        assert panel["datasource"]["type"] == "postgres"
        assert "uid: " + panel["datasource"]["uid"] in source
        for target in panel["targets"]:
            assert target["datasource"] == panel["datasource"]
            sql = target["rawSql"]
            if panel["id"] == 19:
                assert "FROM daily_spending" in sql and "Europe/Moscow" in sql
                continue
            if panel["id"] == 20:
                assert "FROM monitoring.events" in sql and "interval '15 minutes'" in sql
                continue
            assert "FROM monitoring.events" in sql and "$__timeFilter(occurred_at)" in sql
            assert "interval '240 hours'" in sql
            queries.append(sql)
    for kind in ("agent", "llm", "tool"):
        assert any(f"kind = '{kind}'" in sql and "avg(duration_ms)" in sql for sql in queries)
    assert any("sum(flash_usd)" in sql for sql in queries)
    assert any("cost_source" in sql and "sum(cost_usd)" in sql for sql in queries)


def test_postgres_panel_queries():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        raise unittest.SkipTest("Для проверки запросов панелей укажите TEST_DATABASE_URL.")
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            for panel in dashboard()["panels"]:
                for target in panel["targets"]:
                    sql = (
                        target["rawSql"]
                        .replace(
                            "$__timeFilter(occurred_at)",
                            "occurred_at BETWEEN now() - interval '1 day' AND now()",
                        )
                        .replace(
                            "$__timeGroupAlias(occurred_at,'5m')",
                            'floor(extract(epoch from occurred_at)/300)*300 AS "time"',
                        )
                    )
                    conn.exec_driver_sql(sql).all()
    finally:
        engine.dispose()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
