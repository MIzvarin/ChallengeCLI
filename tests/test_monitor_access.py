"""Recovery of the dedicated read-only Grafana service account."""

import json
import runpy
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).parents[1] / "deploy/monitor-access.py"
ACCOUNT = {"id": 13, "name": "fitagent-reports", "role": "Viewer", "isDisabled": False}


def response(data):
    return BytesIO(json.dumps(data).encode())


def test_retry_and_lost_token():
    with TemporaryDirectory() as work, patch("urllib.request.urlopen") as api:
        provision = runpy.run_path(str(SCRIPT))["provision"]
        root = Path(work)
        target = root / "monitor.env"
        (root / "grafana.env").write_text("GF_SECURITY_ADMIN_PASSWORD=test\n")
        existing = {"serviceAccounts": [dict(ACCOUNT, name="fitagent-reports-test"), ACCOUNT]}
        api.side_effect = [
            response({"serviceAccounts": []}),
            response(ACCOUNT),
            TimeoutError(),
            response(existing),
            response({"id": 1, "key": "first"}),
            response(existing),
            response({"id": 2, "key": "second"}),
        ]
        with unittest.TestCase().assertRaises(TimeoutError):
            provision(root)
        assert not target.exists()
        provision(root)
        provision(root)
        assert target.read_text() == "GRAFANA_TOKEN=first\n"
        assert target.stat().st_mode & 0o777 == 0o600
        target.unlink()
        provision(root)
        assert target.read_text() == "GRAFANA_TOKEN=second\n"
        calls = [call.args[0] for call in api.call_args_list]
        assert [req.get_method() for req in calls] == [
            "GET",
            "POST",
            "POST",
            "GET",
            "POST",
            "GET",
            "POST",
        ]
        assert all(calls[i].full_url.endswith("/13/tokens") for i in [2, 4, 6])
        assert len({calls[i].data for i in [2, 4, 6]}) == 3


def test_revoke_unpublished_token():
    with TemporaryDirectory() as work, patch("urllib.request.urlopen") as api:
        provision = runpy.run_path(str(SCRIPT))["provision"]
        root = Path(work)
        (root / "grafana.env").write_text("GF_SECURITY_ADMIN_PASSWORD=test\n")
        api.side_effect = [
            response({"serviceAccounts": [ACCOUNT]}),
            response({"id": 24, "key": "unpublished"}),
            response({}),
        ]
        with (
            patch.object(Path, "replace", side_effect=OSError),
            unittest.TestCase().assertRaises(OSError),
        ):
            provision(root)
        delete = api.call_args.args[0]
        assert delete.get_method() == "DELETE" and delete.full_url.endswith("/13/tokens/24")
        assert list(root.iterdir()) == [root / "grafana.env"]


def test_account_validation():
    viewer = runpy.run_path(str(SCRIPT))["viewer"]
    for accounts in [
        [dict(ACCOUNT, role="Admin")],
        [dict(ACCOUNT, isDisabled=True)],
        [ACCOUNT, ACCOUNT],
    ]:
        api = Mock(return_value={"serviceAccounts": accounts})
        with unittest.TestCase().assertRaises(RuntimeError):
            viewer(api)
        api.assert_called_once()
    api = Mock(
        side_effect=[
            {
                "totalCount": 101,
                "serviceAccounts": [dict(ACCOUNT, name="fitagent-reports-extra")] * 100,
            },
            {"totalCount": 101, "serviceAccounts": [ACCOUNT]},
        ]
    )
    assert viewer(api) == 13 and api.call_count == 2


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
