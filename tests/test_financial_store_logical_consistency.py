import json
from datetime import datetime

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
from test_fetch_jquants_financial_summary_daily import store as store  # noqa: F401

from jp_stock_analysis import financial_store as fs


@pytest.mark.parametrize("case", ["add", "remove", "no_targets", "limit_zero", "restricted"])
def test_unchanged_coverage_and_recovery(monkeypatch, store, case):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    universe = daily.UNIVERSE_FILE
    if case == "remove":
        universe.write_text("ticker\n1234\n5678\n")
    replies(monkeypatch, [{"data": [row(DAY)]}])
    daily.main()
    old_coverage = (store / fs.COVERAGE).read_bytes()
    old_raw = (store / fs.RAW).read_bytes()
    universe.write_text("ticker\n1234\n" if case == "remove" else "ticker\n1234\n5678\n")
    with monkeypatch.context() as patch:
        if case == "limit_zero":
            patch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "0")
        if case == "no_targets":

            class EndOfDay(datetime):
                @classmethod
                def now(cls, tz=None):
                    return cls(2024, 4, 5, 23, tzinfo=tz)

            patch.setattr(daily, "datetime", EndOfDay)
        calls = replies(
            patch,
            [http_error(403 if case == "restricted" else 500, "")]
            * (1 if case == "restricted" else 3),
        )
        daily.main()
    failed = case not in {"limit_zero", "no_targets"}
    assert len(calls) == (1 if case == "restricted" else 3) * int(failed)
    assert (store / fs.RAW).read_bytes() == old_raw
    assert (store / fs.COVERAGE).read_bytes() == old_coverage
    assert state(store)["successful_query_dates_last_run"] == []
    assert state(store)["last_successful_query_date"] == DAY
    assert (NEXT in state(store)["failed_dates_carryover"]) == failed
    assert state(store)["coverage_missing_count"] == int(case == "remove")
    replies(monkeypatch, [{"data": []}])
    daily.main(resume_restricted_date=NEXT if case == "restricted" else None)
    assert state(store)["coverage_missing_count"] == int(case != "remove")
    assert state(store)["last_successful_query_date"] == NEXT
    assert not state(store)["failed_dates_carryover"]


@pytest.mark.parametrize("empty", [True, False])
def test_initial_coverage(monkeypatch, store, empty):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": []} if empty else http_error(500, "")] * 3)
    daily.main()
    assert (store / fs.COVERAGE).exists() == empty
    assert state(store)["coverage_missing_count"] == (1 if empty else None)
    assert state(store)["last_successful_query_date"] == (DAY if empty else None)


def test_reject_inconsistent_publication(monkeypatch, store):
    replies(monkeypatch, [{"data": []}, {"data": []}])
    daily.main()
    old = fs.current(store)
    with fs.store_lock(store), fs.staging_copy(store, old) as stage:
        obj = state(stage)
        obj.update(successful_query_dates_last_run=[], coverage_missing_count=99)
        (stage / fs.STATE).write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="coverage"):
            fs.publish(store, stage)
    assert fs.current(store) == old


@pytest.mark.parametrize("disclosed", [DAY, NEXT])
def test_raw_only_requires_replay(monkeypatch, store, disclosed):
    raw = store / fs.RAW
    raw.write_text(f"ticker,Code,DiscDate,query_date\n1234,12340,{disclosed},{NEXT}\n")
    original = raw.read_bytes()
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "0")
    replies(monkeypatch, [])
    daily.main()
    assert raw.read_bytes() == original
    assert state(store)["last_successful_query_date"] is None
    assert NEXT in state(store)["failed_dates_carryover"]
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    calls = replies(monkeypatch, [{"data": [row(disclosed)]}])
    daily.main()
    assert calls == [{"date": [NEXT]}]
    assert state(store)["last_successful_query_date"] == NEXT
    assert DAY in state(store)["failed_dates_carryover"]
    assert state(store)["rows_saved_total"] == 1


def test_raw_only_without_query_evidence(monkeypatch, store):
    raw = store / fs.RAW
    raw.write_text(f"ticker,Code,DiscDate\n1234,12340,{DAY}\n")
    original = raw.read_bytes()
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "0")
    with pytest.raises(ValueError, match="restore.*state"):
        daily.main()
    assert raw.read_bytes() == original and not raw.is_symlink()
    assert not (store / fs.CURRENT).exists()


def test_post_commit_log_error(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": []}])
    (store / daily.RUN_LOG_NAME).mkdir()
    with pytest.raises(OSError, match="published.*log"):
        daily.main()
    assert state(fs.current(store))["last_successful_query_date"] == DAY


def test_legacy_state_with_unexplained_raw_ahead(monkeypatch, store):
    raw = store / fs.RAW
    raw.write_text(f"ticker,Code,DiscDate,query_date\n1234,12340,{DAY},{NEXT}\n")
    progress = store / fs.STATE
    progress.write_text(
        json.dumps(
            {
                "last_successful_query_date": DAY,
                "failed_dates_carryover": {NEXT: {"reason": "HTTP_ERROR"}},
            }
        )
    )
    before = [p.read_bytes() for p in (raw, progress)]
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "0")
    with pytest.raises(ValueError, match="ahead of checkpoint"):
        daily.main()
    assert not (store / fs.CURRENT).exists()
    assert before == [p.read_bytes() for p in (raw, progress)]


def _report(value, number="101"):
    return {**row(DAY), "DiscNo": number, "DocType": "A", "Sales": value}


def _legacy_reports(store, dates):
    (store / fs.RAW).write_text(
        "ticker,Code,DiscDate,query_date,DiscNo,DocType,Sales\n"
        + "".join(f"1234,12340,{DAY},{day},101,A,100\n" for day in dates)
    )


@pytest.mark.parametrize("number", ["101", 101])
def test_legacy_replay_conflict_preserves_pending(monkeypatch, store, number):
    _legacy_reports(store, [DAY])
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "0")
    replies(monkeypatch, [])
    daily.main()
    old = fs.current(store)
    before = fs.inventory(old)
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [_report("200", number)]}])
    with pytest.raises(ValueError, match="conflicting financial"):
        daily.main()
    assert fs.current(store) == old and fs.inventory(old) == before
    assert state(store)["last_successful_query_date"] is None
    assert state(store)["legacy_raw_pending_dates"] == [DAY]
    assert DAY in state(store)["failed_dates_carryover"]
    calls = replies(monkeypatch, [{"data": [_report("100", number)]}])
    daily.main()
    assert calls == [{"date": [DAY]}]
    assert state(store)["rows_saved_total"] == 1
    assert not state(store)["failed_dates_carryover"]


def test_conflicting_pages_do_not_advance(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [
        {"data": [_report("100")], "pagination_key": "second"},
        {"data": [_report("200")]},
    ])
    with pytest.raises(ValueError, match="conflicting financial"):
        daily.main()
    assert not (store / fs.STATE).exists()
    assert not (store / fs.RAW).exists()
    replies(monkeypatch, [{"data": [_report("100"), _report("100"), _report("200", "102")]}])
    daily.main()
    assert state(store)["rows_saved_total"] == 2


@pytest.mark.parametrize("final_rows", [[], [_report("100")]])
def test_pending_legacy_evidence_survives_dedup(monkeypatch, store, final_rows):
    _legacy_reports(store, [DAY, NEXT])
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    calls = replies(monkeypatch, [{"data": [_report("100")]}, {"data": final_rows}])
    daily.main()
    assert state(store)["legacy_raw_pending_dates"] == [NEXT]
    assert NEXT in state(store)["failed_dates_carryover"]
    daily.main()
    assert calls == [{"date": [DAY]}, {"date": [NEXT]}]
    assert state(store)["rows_saved_total"] == 1
    assert not state(store)["failed_dates_carryover"]
    assert "legacy_raw_pending_dates" not in state(store)
