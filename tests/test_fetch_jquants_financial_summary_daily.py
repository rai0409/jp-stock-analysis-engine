import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fetch_jquants_financial_summary_daily.py"
spec = importlib.util.spec_from_file_location("daily", SCRIPT)
daily = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daily)

DAY = "2024-04-05"
NEXT = "2024-04-06"
TOKEN = "test/+ =&%"


def replies(monkeypatch, pages):
    requests = []
    responses = iter(pages)

    def open_page(request, timeout):
        requests.append(parse_qs(urlsplit(request.full_url).query))
        page = next(responses)
        if isinstance(page, Exception):
            raise page
        return io.BytesIO(page if isinstance(page, bytes) else json.dumps(page).encode())

    monkeypatch.setattr(daily.urllib.request, "urlopen", open_page)
    monkeypatch.setattr(daily.time, "sleep", lambda _: None)
    return requests


@pytest.mark.parametrize("count", [1, 2, 4])
def test_pages(monkeypatch, count):
    pages = [
        {"data": [{**row(DAY), "n": i}], "pagination_key": TOKEN + str(i)} for i in range(count)
    ]
    del pages[-1]["pagination_key"]
    requests = replies(monkeypatch, pages)
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["ok"]
    assert result["records"] == [{**row(DAY), "n": i} for i in range(count)]
    assert requests == [{"date": [DAY]}] + [
        {"date": [DAY], "pagination_key": [TOKEN + str(i)]} for i in range(count - 1)
    ]


@pytest.mark.parametrize(
    "bad",
    [
        b"{",
        [],
        {},
        {"other": []},
        {"data": {}},
        {"data": [1]},
        {"data": [], "pagination_key": 1},
        {"data": [], "pagination_key": TOKEN},
    ],
)
def test_invalid_continuation(monkeypatch, bad):
    replies(monkeypatch, [{"data": [row(DAY)], "pagination_key": TOKEN}, bad])
    result = daily.fetch_one_date(DAY, "fixture", 1)
    assert not result["ok"]
    assert result["records"] == []


def test_limit(monkeypatch):
    monkeypatch.setattr(daily, "MAX_PAGES", 1)
    requests = replies(monkeypatch, [{"data": [row(DAY)], "pagination_key": TOKEN}])
    result = daily.fetch_one_date(DAY, "fixture")
    assert not result["ok"] and result["records"] == []
    assert len(requests) == 1


def http_error(code, message):
    return HTTPError("fixture", code, "error", {}, io.BytesIO(message.encode()))


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (400, "OUT_OF_SUBSCRIPTION_DATE_RANGE"),
        (403, "PLAN_NOT_AVAILABLE"),
        (500, "HTTP_ERROR"),
    ],
)
def test_first_page_http_error(monkeypatch, code, reason):
    body = "private-body 2024-01-01 ~ 2024-12-31"
    replies(monkeypatch, [http_error(code, body) for _ in range(3 if code == 500 else 1)])
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["reason"] == reason
    assert not result["records"]
    assert "private-body" not in repr(result)


@pytest.fixture
def store(monkeypatch, tmp_path):
    universe = tmp_path / "universe.csv"
    universe.write_text("ticker\n1234\n")
    monkeypatch.setattr(daily, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(daily, "LOCAL_STORE", tmp_path)
    monkeypatch.setattr(daily, "EXTERNAL_CANDIDATES", [])
    monkeypatch.setattr(daily, "UNIVERSE_FILE", universe)
    monkeypatch.setenv("JQUANTS_API_KEY", "test-auth-marker")
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "2")
    return tmp_path


def row(day):
    return {"Code": "12340", "DiscDate": day}


def state(store):
    return json.loads((store / daily.STATE_NAME).read_text())


def test_mixed_then_retry(monkeypatch, store, capsys):
    page = {"data": [row(DAY)], "pagination_key": TOKEN}
    replies(monkeypatch, [page, http_error(500, "private-body")] * 3 + [{"data": [row(NEXT)]}])
    daily.main()
    raw = store / daily.RAW_NAME
    assert list(daily.pd.read_csv(raw)["DiscDate"]) == [NEXT]
    assert state(store)["successful_query_dates_last_run"] == [NEXT]
    assert DAY in state(store)["failed_dates_carryover"]
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    before = [(p.stat().st_mtime_ns, p.read_bytes()) for p in (raw, store / daily.COVERAGE_NAME)]
    replies(monkeypatch, [page, TimeoutError(TOKEN)] * 3)
    daily.main()
    assert before == [
        (p.stat().st_mtime_ns, p.read_bytes()) for p in (raw, store / daily.COVERAGE_NAME)
    ]
    assert state(store)["last_successful_query_date"] == NEXT
    assert DAY in state(store)["failed_dates_carryover"]
    logs = capsys.readouterr().out + (store / daily.RUN_LOG_NAME).read_text()
    for marker in (TOKEN, "private-body", "test-auth-marker"):
        assert marker not in logs
        assert marker not in repr(state(store))
    replies(monkeypatch, [page, {"data": []}])
    daily.main()
    assert set(daily.pd.read_csv(raw)["DiscDate"]) == {DAY, NEXT}
    assert state(store)["failed_dates_carryover"] == {}


def test_empty_then_success(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": []}])
    daily.main()
    assert state(store)["last_successful_query_date"] == DAY
    replies(monkeypatch, [{"data": [row(NEXT)]}])
    daily.main()
    assert list(daily.pd.read_csv(store / daily.RAW_NAME)["DiscDate"]) == [NEXT]


def test_save_failure(monkeypatch, store):
    historic = {"last_successful_query_date": DAY, "failed_dates_carryover": {}}
    (store / daily.STATE_NAME).write_text(json.dumps(historic))
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [row(NEXT)]}])

    def fail(*args, **kwargs):
        raise OSError("simulated save failure")

    monkeypatch.setattr(daily.pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError):
        daily.main()
    assert state(store) == historic
    assert daily.build_target_dates(state(store))[0] == NEXT


@pytest.mark.parametrize("failed_file", [daily.COVERAGE_NAME, daily.STATE_NAME])
def test_publish_failure_replays_entire_window(monkeypatch, store, failed_file):
    historic = {"last_successful_query_date": DAY, "failed_dates_carryover": {}}
    state_path = store / daily.STATE_NAME
    state_path.write_text(json.dumps(historic))
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [row(NEXT)]}])
    replace = Path.replace

    def fail_at_publish(source, target):
        if target.parent.name.startswith(".financial-stage-") and target.name == failed_file:
            raise OSError("simulated replacement failure")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_at_publish)
        with pytest.raises(OSError):
            daily.main()
    assert state(store) == historic
    requests = replies(monkeypatch, [{"data": [row(NEXT)]}])
    daily.main()
    assert requests == [{"date": [NEXT]}]
    assert list(daily.pd.read_csv(store / daily.RAW_NAME)["DiscDate"]) == [NEXT]


def test_timeout_restarts_day_without_duplicate_rows(monkeypatch):
    first = {"data": [{**row(DAY), "n": 1}], "pagination_key": TOKEN}
    calls = replies(monkeypatch, [first, TimeoutError(), first, {"data": [{**row(DAY), "n": 2}]}])
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["attempt"] == 2
    assert result["records"] == [{**row(DAY), "n": 1}, {**row(DAY), "n": 2}]
    assert calls[:2] == calls[2:]


@pytest.mark.parametrize("failure", ["403", "400", "500", "bad_record"])
def test_incomplete_day_recovered_after_later_success(monkeypatch, store, capsys, failure):
    first = {"data": [row(DAY)], "pagination_key": TOKEN}
    second = (
        {"data": [row(DAY), {"Code": "private-body"}]}
        if failure == "bad_record"
        else http_error(int(failure), "private-body 2024-01-01 ~ 2024-12-31")
    )
    replies(monkeypatch, [first, second] * (3 if failure == "500" else 1) + [{"data": [row(NEXT)]}])
    daily.main()
    snapshot = state(store)
    assert snapshot["successful_query_dates_last_run"] == [NEXT]
    assert snapshot["last_successful_query_date"] == NEXT
    assert snapshot["run_results"][DAY]["raw_count"] == 0
    assert DAY in snapshot["failed_dates_carryover"]
    raw = store / daily.RAW_NAME
    assert list(daily.pd.read_csv(raw)["DiscDate"]) == [NEXT]
    output = capsys.readouterr().out + (store / daily.RUN_LOG_NAME).read_text() + repr(snapshot)
    for marker in ("private-body", "test-auth-marker", TOKEN):
        assert marker not in output

    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    calls = replies(monkeypatch, [{"data": [row(DAY)]}])
    daily.main()
    assert calls == [{"date": [DAY]}]
    assert state(store)["failed_dates_carryover"] == {}
    assert list(daily.pd.read_csv(raw)["DiscDate"]) == [NEXT, DAY]


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        {"DiscDate": DAY},
        {"Code": "12340"},
        {**row(DAY), "Code": None},
        {**row(DAY), "Code": 12340},
        {**row(DAY), "Code": " "},
        {**row(DAY), "Code": "bad!"},
        {**row(DAY), "DiscDate": 20240405},
        {**row(DAY), "DiscDate": "2024-02-30"},
        {**row(DAY), "DiscDate": "20240405"},
    ],
)
def test_bad_record_blocks_first_checkpoint(monkeypatch, store, invalid):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [row(DAY), invalid]}])
    daily.main()
    snapshot = state(store)
    assert snapshot["last_successful_query_date"] is None
    assert snapshot["successful_query_dates_last_run"] == []
    assert snapshot["failed_dates_carryover"][DAY]["reason"] == "INVALID_RESPONSE"
    assert snapshot["run_results"][DAY]["raw_count"] == 0
    assert not (store / daily.RAW_NAME).exists()


def test_outside_universe_can_complete(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [{**row(DAY), "Code": "1A2B0"}]}])
    daily.main()
    snapshot = state(store)
    assert snapshot["last_successful_query_date"] == DAY
    assert snapshot["run_results"][DAY]["raw_count"] == 1
    assert snapshot["failed_dates_carryover"] == {}
    assert not (store / daily.RAW_NAME).exists()


def test_retry_first_page_restriction_after_partial_progress(monkeypatch):
    first = {"data": [], "pagination_key": TOKEN}
    replies(monkeypatch, [first, TimeoutError(), http_error(403, "")])
    result = daily.fetch_one_date(DAY, "fixture")
    assert result["reason"] == "INCOMPLETE_PAGE_FETCH"
    assert not result["ok"] and result["records"] == []


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (403, "PLAN_NOT_AVAILABLE"),
        (400, "OUT_OF_SUBSCRIPTION_DATE_RANGE"),
    ],
)
def test_persistent_recovery_across_runs(monkeypatch, store, capsys, code, reason):
    later = "2024-04-07"
    page = {"data": [row(DAY)], "pagination_key": TOKEN}
    replies(monkeypatch, [page, http_error(500, "private-body")] * 3 + [{"data": [row(NEXT)]}])
    daily.main()
    assert DAY in state(store)["failed_dates_carryover"]
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    body = "private-body 2024-01-01 ~ 2024-12-31"
    calls = replies(monkeypatch, [http_error(code, body)])
    daily.main()
    assert calls == [{"date": [DAY]}]
    assert state(store)["failed_dates_carryover"][DAY]["reason"] == reason
    assert state(store)["last_successful_query_date"] == NEXT

    calls = replies(monkeypatch, [{"data": [row(later)]}])
    daily.main()
    assert calls == [{"date": [later]}]
    assert state(store)["failed_dates_carryover"][DAY]["reason"] == reason

    for _ in range(2):
        calls = replies(monkeypatch, [http_error(code, body)])
        daily.main(resume_restricted_date=DAY)
        assert calls == [{"date": [DAY]}]
        assert state(store)["failed_dates_carryover"][DAY]["reason"] == reason
    before = (store / daily.STATE_NAME).read_bytes()
    replies(monkeypatch, [page, {"data": []}])
    replace = Path.replace

    def fail_on_coverage(source, dest):
        if dest.name == daily.COVERAGE_NAME:
            raise OSError("simulated coverage failure")
        return replace(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_on_coverage)
        with pytest.raises(OSError):
            daily.main(resume_restricted_date=DAY)
    assert (store / daily.STATE_NAME).read_bytes() == before
    calls = replies(monkeypatch, [page, {"data": []}])
    daily.main(resume_restricted_date=DAY)
    assert calls == [{"date": [DAY]}, {"date": [DAY], "pagination_key": [TOKEN]}]
    assert state(store)["failed_dates_carryover"] == {}
    assert state(store)["last_successful_query_date"] == later
    assert list(daily.pd.read_csv(store / daily.RAW_NAME)["DiscDate"]) == [NEXT, later, DAY]
    output = capsys.readouterr().out + (store / daily.RUN_LOG_NAME).read_text()
    for marker in ("private-body", "test-auth-marker", TOKEN):
        assert marker not in output


def test_persistent_recovery_legacy_limit_and_early_exit(monkeypatch, store):
    old = {
        "last_successful_query_date": None,
        "failed_dates_carryover": {
            DAY: {"type": "PLAN_NOT_AVAILABLE", "detail": "private-body"},
            NEXT: {"reason": "HTTP_ERROR"},
            "2024-04-07": {"reason": "INVALID_RESPONSE"},
        },
    }
    (store / daily.STATE_NAME).write_text(json.dumps(old))
    calls = replies(monkeypatch, [http_error(400, "2024-04-01 ~ 2024-04-02")])
    daily.main()
    assert calls == [{"date": [NEXT]}]
    pending = state(store)["failed_dates_carryover"]
    assert pending[DAY]["reason"] == "PLAN_NOT_AVAILABLE"
    assert pending[NEXT]["reason"] == "OUT_OF_SUBSCRIPTION_DATE_RANGE"
    assert "2024-04-07" in pending
    assert "private-body" not in repr(pending)
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": []}])
    daily.main(resume_restricted_date=DAY)
    assert set(state(store)["failed_dates_carryover"]) == {NEXT, "2024-04-07"}
    calls = replies(monkeypatch, [{"data": []}])
    daily.main()
    assert calls == [{"date": ["2024-04-07"]}]
    assert set(state(store)["failed_dates_carryover"]) == {NEXT}
