from __future__ import annotations

import importlib.util
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location(
    "calendar_helper", Path("scripts/jquants_trading_calendar.py")
)
calendar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calendar)


def rows(start, divisions):
    first = date.fromisoformat(start)
    return [
        {"Date": (first + timedelta(days=i)).isoformat(), "HolDiv": d}
        for i, d in enumerate(divisions)
    ]


def cached(tmp_path, entries):
    (tmp_path / "trading_calendar_v2.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "data": entries,
            }
        )
    )


@pytest.mark.parametrize(
    "start,divisions,expected",
    [
        ("2026-07-18", "0001", "2026-07-21"),
        ("2026-08-11", "01", "2026-08-12"),
        ("2026-01-01", "03002", "2026-01-05"),
    ],
)
def test_next_trading_day(tmp_path, start, divisions, expected):
    cached(tmp_path, rows(start, divisions))
    after = date.fromisoformat(start) - timedelta(days=1)
    assert calendar.next_trading_day(after, date.fromisoformat(expected), tmp_path) == (
        "fetch",
        date.fromisoformat(expected),
    )


def test_boundary_does_not_skip_unconfirmed_date(tmp_path):
    cached(tmp_path, rows("2026-07-18", "000"))
    assert calendar.next_trading_day(date(2026, 7, 17), date(2026, 7, 23), tmp_path) == (
        "coverage_wait",
        date(2026, 7, 21),
    )


@pytest.mark.parametrize(
    "entries", [rows("2026-07-18", "09"), [*rows("2026-07-18", "0"), *rows("2026-07-20", "1")]]
)
def test_invalid_cache_and_api_failure_are_errors(tmp_path, entries):
    cached(tmp_path, entries)
    with (
        patch.object(calendar, "fetch_calendar", side_effect=OSError("failed")),
        pytest.raises(OSError),
    ):
        calendar.next_trading_day(date(2026, 7, 17), date(2026, 7, 21), tmp_path)


def test_validate_rejects_unknown_and_missing():
    with pytest.raises(ValueError):
        calendar.validate(rows("2026-07-18", "09"))
    with pytest.raises(ValueError):
        calendar.validate([*rows("2026-07-18", "0"), *rows("2026-07-20", "1")])


def test_fetch_calendar_paginates_without_logging_key(monkeypatch):
    from io import BytesIO

    class Response(BytesIO):
        pass

    calls = []
    responses = iter(
        [
            {"data": rows("2026-07-18", "0"), "pagination_key": "next"},
            {"data": rows("2026-07-19", "01")},
        ]
    )

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return Response(json.dumps(next(responses)).encode())

    monkeypatch.setenv("JQUANTS_API_KEY", "test-only-value")
    monkeypatch.setattr(calendar.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(calendar.time, "sleep", lambda seconds: None)
    assert len(calendar.fetch_calendar()) == 3
    assert "pagination_key=next" in calls[1]
    assert all("test-only-value" not in url for url in calls)


def test_fetch_calendar_rejects_unbounded_pagination(monkeypatch):
    from io import BytesIO

    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return BytesIO(
            json.dumps(
                {
                    "data": rows("2026-07-18", "0"),
                    "pagination_key": f"token-{len(calls)}",
                }
            ).encode()
        )

    monkeypatch.setenv("JQUANTS_API_KEY", "test-only-value")
    monkeypatch.setattr(calendar, "MAX_CALENDAR_PAGES", 3)
    monkeypatch.setattr(calendar.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(calendar.time, "sleep", lambda seconds: None)
    with pytest.raises(ValueError, match="pagination limit exceeded"):
        calendar.fetch_calendar()
    assert len(calls) == 3
