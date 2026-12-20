import json
import socket
from datetime import datetime
from urllib.error import URLError

import pytest
from test_fetch_jquants_financial_summary_daily import (
    DAY,
    NEXT,
    daily,
    http_error,
    replies,
    row,
    state,
)
from test_fetch_jquants_financial_summary_daily import store as store


@pytest.mark.parametrize(
    "error",
    [
        *(http_error(code, "") for code in (429, 500, 502, 503, 504)),
        TimeoutError(),
        URLError(socket.gaierror()),
        ConnectionResetError(),
    ],
)
def test_transient(monkeypatch, error):
    calls = replies(monkeypatch, [error, {"data": []}])
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["ok"] and result["attempt"] == len(calls) == 2


@pytest.mark.parametrize(
    ("instant", "last"),
    [
        ("2024-04-07T14:59:59+00:00", DAY),
        ("2024-04-07T15:00:00+00:00", NEXT),
    ],
)
def test_calendar_boundary(monkeypatch, store, instant, last):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "10")
    calls = replies(monkeypatch, [{"data": []}] * 4)
    daily.main(now=datetime.fromisoformat(instant))
    assert calls[-1] == {"date": [last]}
    assert state(store)["last_successful_query_date"] == last


@pytest.mark.parametrize("code", [400, 403])
def test_partial_restart(monkeypatch, code):
    first = {"data": [row(DAY)], "pagination_key": "private-token"}
    calls = replies(
        monkeypatch, [first, http_error(500, ""), http_error(code, "2024-01-01 ~ 2024-12-31")]
    )
    result = daily.fetch_one_date(DAY, "fixture")
    assert len(calls) == 3 and calls[0] == calls[2]
    assert result["reason"] == "INCOMPLETE_PAGE_FETCH" and result["records"] == []


def test_retry_after_resume(monkeypatch, store):
    error = http_error(429, "private-body")
    error.headers["Retry-After"] = "120"
    calls = replies(monkeypatch, [error])
    monkeypatch.setattr(daily.time, "time", lambda: 1000)
    daily.main()
    assert len(calls) == 1 and DAY in state(store)["failed_dates_carryover"]
    daily.main()
    assert len(calls) == 1 and state(store)["last_successful_query_date"] is None
    monkeypatch.setattr(daily.time, "time", lambda: 1120)
    calls = replies(monkeypatch, [{"data": []}] * 2)
    daily.main()
    assert len(calls) == 2 and not state(store)["failed_dates_carryover"]
    logs = (store / daily.RUN_LOG_NAME).read_text()
    assert json.loads(logs.splitlines()[-1]) == state(store)
    assert "private-body" not in logs and "test-auth-marker" not in logs


@pytest.mark.parametrize(
    ("header", "wait"),
    [
        ("12", 12),
        ("Thu, 01 Jan 1970 00:16:52 GMT", 12),
        ("Wed, 31 Dec 1969 23:59:59 GMT", 1),
        ("", 1),
        ("garbage", 1),
        ("-1", 1),
    ],
)
def test_server_wait(monkeypatch, header, wait):
    error = http_error(503, "")
    error.headers["Retry-After"] = header
    replies(monkeypatch, [error, {"data": []}])
    monkeypatch.setattr(daily.time, "time", lambda: 1000)
    waits = []
    monkeypatch.setattr(daily.time, "sleep", waits.append)
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["ok"] and waits == [wait]
    assert result["retry_history"][0]["wait_seconds"] == wait


def test_cumulative_budget(monkeypatch):
    errors = [http_error(503, "") for _ in range(2)]
    for error in errors:
        error.headers["Retry-After"] = "31"
    calls = replies(monkeypatch, errors)
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["stop_run"] and result["error"]["wait_budget_exceeded"]
    assert len(calls) == 2 and not result["ok"]


@pytest.mark.parametrize("code", [401, 403, 400, 404])
def test_permanent(monkeypatch, code):
    calls = replies(monkeypatch, [http_error(code, "2024-01-01 ~ 2024-12-31")])
    result = daily.fetch_one_date(DAY, "fixture")
    assert not result["ok"] and result["attempt"] == len(calls) == 1


def test_request_bound(monkeypatch):
    monkeypatch.setattr(daily, "MAX_PAGES", 2)
    calls = replies(
        monkeypatch,
        [
            {"data": [row(DAY)], "pagination_key": "private"},
            http_error(429, ""),
        ]
        * 3,
    )
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["stop_run"] and result["error"]["attempt_limit_reached"]
    assert result["records"] == [] and len(calls) == 6


def test_http_replay(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    calls = replies(
        monkeypatch,
        [
            {"data": [dict(row(DAY), orphan=True)], "pagination_key": "a"},
            http_error(429, ""),
            {"data": [row(DAY)], "pagination_key": "b"},
            {"data": []},
        ],
    )
    daily.main()
    raw = daily.pd.read_csv(store / daily.RAW_NAME)
    assert len(raw) == 1 and "orphan" not in raw and calls[0] == calls[2]


@pytest.mark.parametrize("lag", ["0", "-1", "366", "wrong", ""])
def test_invalid_lag(monkeypatch, store, lag):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_LAG_DAYS", lag)
    calls = replies(monkeypatch, [])
    with pytest.raises(ValueError, match="financial lag"):
        daily.main()
    assert not calls and not (store / daily.STATE_NAME).exists()


@pytest.mark.parametrize("lag", [1, 365])
def test_valid_lag(monkeypatch, lag):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_LAG_DAYS", str(lag))
    now = datetime.fromisoformat("2024-05-06T00:00:00+09:00")
    assert (now.date() - daily.eligible_through(now)).days == lag


def test_restricted_cutoff_and_holiday(monkeypatch, store):
    day = "2024-05-05"
    previous = {
        "last_successful_query_date": "2024-05-04",
        "failed_dates_carryover": {day: {"reason": "PLAN_NOT_AVAILABLE"}},
    }
    (store / daily.STATE_NAME).write_text(json.dumps(previous))
    calls = replies(monkeypatch, [{"data": []}])
    for when in ["2024-05-05", "2024-05-07"]:
        daily.main(now=datetime.fromisoformat(when + "T00:00:00+09:00"), resume_restricted_date=day)
        if when == day:
            assert (
                not calls
                and state(store)["failed_dates_carryover"] == previous["failed_dates_carryover"]
            )
            assert state(store)["empty_dates_last_run"] == []
    assert calls == [{"date": [day]}] and state(store)["last_successful_query_date"] == day


def test_today_exclusion_with_legacy_entrypoint(monkeypatch):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2024, 4, 7, 23, 59, tzinfo=tz)

    monkeypatch.setattr(daily, "datetime", Frozen)
    assert daily.build_target_dates({"last_successful_query_date": DAY}) == []


def test_all_transient(monkeypatch, store):
    calls = replies(monkeypatch, [http_error(502, "private")] * 6)
    daily.main()
    snapshot = state(store)
    assert len(calls) == 6 and snapshot["last_successful_query_date"] is None
    assert set(snapshot["failed_dates_carryover"]) == {DAY, NEXT}
    assert not (store / daily.RAW_NAME).exists()
    assert all(item["error"]["attempt_limit_reached"] for item in snapshot["run_results"].values())


def test_extreme_retry_after(monkeypatch, store):
    error = http_error(503, "")
    error.headers["Retry-After"] = "9" * 5000
    calls = replies(monkeypatch, [error])
    daily.main()
    daily.main()
    assert len(calls) == 1 and state(store)["retry_not_before_epoch"] == "manual"
    assert DAY in state(store)["failed_dates_carryover"]


def test_sanitized_invalid_limit(monkeypatch, store):
    calls = replies(monkeypatch, [])
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "private-marker")
    with pytest.raises(ValueError) as error:
        daily.main()
    assert "private-marker" not in str(error.value)
    assert not calls and not (store / daily.RUN_LOG_NAME).exists()
