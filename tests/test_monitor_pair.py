"""Private Telegram pairing with a paginated queue, without network requests."""

import io
import json
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

PAIR = runpy.run_path(str(Path(__file__).parents[1] / "deploy/pair-monitor.py"))["pair"]
ENV = "TELEGRAM_BOT_TOKEN=test\nTELEGRAM_PAIRING_CODE=abc\n"


def entry(number, text="", uid=7):
    return {
        "update_id": number,
        "message": {
            "text": text,
            "date": 1700000000 + number,
            "from": {"id": uid},
            "chat": {"type": "private", "id": uid},
        },
    }


def page(*entries):
    return io.BytesIO(json.dumps({"result": entries}).encode())


def test_pair_after_full_page_and_command_split_across_pages():
    for last, first in [("", "/pair abc"), ("/pair", "abc")]:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "telegram.env"
            path.write_text(ENV)
            responses = [
                page(*(entry(i) for i in range(99)), entry(99, last)),
                page(entry(108, first), entry(110, "" if last else "/pair abc")),
            ]
            with (
                patch.dict(PAIR.__globals__, urlopen=Mock(side_effect=responses)),
                patch("os.umask"),
            ):
                fetch = PAIR.__globals__["urlopen"]
                PAIR(path)
                PAIR(path)
                assert fetch.call_count == 2
                assert "offset=100" in fetch.call_args.args[0]
            assert path.read_text().splitlines() == [
                "TELEGRAM_CHAT_ID=7",
                "TELEGRAM_BOT_TOKEN=test",
                "TELEGRAM_OFFSET=111",
                "TELEGRAM_OFFSET_TIME=1700000110",
            ]


def test_pair_rejects_conflict_and_incomplete_scan():
    for next_page in [page(entry(100, "/pair abc", 8)), page(entry(99)), OSError("test")]:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "telegram.env"
            path.write_text(ENV)
            responses = [page(entry(0, "/pair abc"), *(entry(i) for i in range(1, 100))), next_page]
            with (
                patch.dict(PAIR.__globals__, urlopen=Mock(side_effect=responses)),
                patch("os.umask"),
            ):
                with unittest.TestCase().assertRaises(SystemExit):
                    PAIR(path)
            assert "TELEGRAM_CHAT_ID" not in path.read_text()
            with (
                patch.dict(
                    PAIR.__globals__, urlopen=Mock(return_value=page(entry(101, "/pair abc", 8)))
                ),
                patch("os.umask"),
            ):
                with unittest.TestCase().assertRaises(SystemExit):
                    PAIR(path)
            assert path.read_text() == "TELEGRAM_BOT_TOKEN=test\n"


def test_pair_exact_page_uses_last_nonmessage_offset():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "telegram.env"
        path.write_text(ENV)
        responses = [
            page(entry(0, "/pair abc"), *({"update_id": i} for i in range(1, 100))),
            page(),
        ]
        with (
            patch.dict(
                PAIR.__globals__,
                urlopen=Mock(side_effect=responses),
                time=lambda: 123,
            ),
            patch("os.umask"),
        ):
            PAIR(path)
        assert path.read_text().endswith("TELEGRAM_OFFSET=100\nTELEGRAM_OFFSET_TIME=123\n")


def test_candidate_alone_cannot_bind_empty_queue():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "telegram.env"
        path.write_text(ENV + "TELEGRAM_CANDIDATE=7\n")
        with (
            patch.dict(
                PAIR.__globals__, urlopen=Mock(side_effect=[page(), page(entry(111, "/pair abc"))])
            ),
            patch("os.umask"),
        ):
            with unittest.TestCase().assertRaises(SystemExit):
                PAIR(path)
            assert "TELEGRAM_CHAT_ID" not in path.read_text()
            PAIR(path)
            assert "TELEGRAM_CHAT_ID=7\n" in path.read_text()
            assert "TELEGRAM_OFFSET=112\n" in path.read_text()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(value)
        for name, value in globals().items()
        if name.startswith("test_")
    )
