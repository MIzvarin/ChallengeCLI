"""Provision a Grafana viewer locally on the VPS. Never print API credentials."""

import base64
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from uuid import uuid4

NAME = "fitagent-reports"


def viewer(request):
    matches = []
    page = 1
    while True:
        result = request(f"/search?query={NAME}&page={page}&perpage=100")
        accounts = result["serviceAccounts"]
        matches.extend(account for account in accounts if account["name"] == NAME)
        if not accounts or page * 100 >= result.get("totalCount", len(accounts)):
            break
        page += 1
    if not matches:
        matches.append(request("", {"name": NAME, "role": "Viewer"}))
    account = matches[0]
    if (
        len(matches) != 1
        or account.get("name") != NAME
        or account.get("role") != "Viewer"
        or account.get("isDisabled")
    ):
        raise RuntimeError("Проверьте имя, статус и права учётной записи отчётов.")
    return account["id"]


def provision(directory=Path(".")):
    target = directory / "monitor.env"
    if target.exists() and any(
        line.startswith("GRAFANA_TOKEN=") and line.partition("=")[2].strip()
        for line in target.read_text().splitlines()
    ):
        return
    password = dict(
        line.split("=", 1) for line in (directory / "grafana.env").read_text().splitlines()
    )["GF_SECURITY_ADMIN_PASSWORD"]
    auth = base64.b64encode(("admin:" + password).encode()).decode()

    def request(path, body=None, method=None):
        req = Request(
            "http://127.0.0.1:3000/api/serviceaccounts" + path,
            data=json.dumps(body).encode() if body else None,
            headers={"Authorization": "Basic " + auth, "Content-Type": "application/json"},
            method=method,
        )
        with urlopen(req, timeout=10) as response:
            if method != "DELETE":
                return json.load(response)

    tokens = f"/{viewer(request)}/tokens"
    # Grafana cannot return an existing token's secret after the original response.
    token = request(tokens, {"name": "telegram-" + uuid4().hex})
    temp = None
    try:
        with NamedTemporaryFile(mode="w", dir=directory, delete=False) as output:
            temp = Path(output.name)
            output.write("GRAFANA_TOKEN=" + token["key"] + "\n")
        temp.replace(target)
    except Exception:
        if temp:
            temp.unlink(missing_ok=True)
        request(f"{tokens}/{token['id']}", method="DELETE")
        raise


if __name__ == "__main__":
    provision()
