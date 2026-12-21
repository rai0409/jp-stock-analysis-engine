"""Offline regression cases for acquisition scheduling and record integrity."""

import json

import pytest
import test_jquants_daily_bars_safe_wrapper as wrapper
from test_incremental_prices import _bar, _DateProvider

from jp_stock_analysis.data import incremental_prices as prices
from jp_stock_analysis.errors import ProviderError
from jp_stock_analysis.providers.jquants import JQuantsProvider

DAY = "2026-12-01"


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def test_wrapper_rotates_retries_and_advances(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    price = store / "custom.csv"
    price.write_text("ticker,date\n7203,2026-12-03\n")
    universe = store / "u"
    universe.write_text("7203\n")
    monkeypatch.setattr(wrapper, "_write_store", lambda _: (store, price, universe))
    state = store / "daily_bars_fetch_state.json"
    other = "2026-12-02"
    write_json(
        state,
        {
            "failed_dates": {
                DAY: "J-Quants plan/date-coverage limit (HTTP 403)",
                other: "temporary error",
            }
        },
    )
    fetch = tmp_path / "fetch"
    fetch.write_text(
        "#!/usr/bin/env python3\n"
        "import os,sys,json,pathlib\n"
        "day=sys.argv[sys.argv.index('--start-date')+1]\n"
        "root=pathlib.Path(os.environ['STORE_DIR'])\n"
        "with (root/'calls').open('a') as f: print(day,file=f)\n"
        "state=root/'daily_bars_fetch_state.json'\n"
        "s=json.loads(state.read_text())\n"
        "if day=='2026-12-01' and not (root/'recovered').exists(): sys.exit(2)\n"
        "s['failed_dates'].pop(day,None)\n"
        "state.write_text(json.dumps(s))\n"
        "with open(os.environ['PRICE_FILE'],'a') as f: print('7203,'+day,file=f)\n"
    )
    fetch.chmod(0o755)
    calendar = [
        {"Date": f"2026-12-{i:02}", "HolDiv": "0" if i in (5, 6) else "1"} for i in range(3, 8)
    ]

    def run(today):
        calls = store / "calls"
        before = len(calls.read_text().splitlines()) if calls.exists() else 0
        result = wrapper._run_wrapper(tmp_path, fetch, today=today, calendar_data=calendar)
        assert result.returncode == 0, result.stderr
        assert len(calls.read_text().splitlines()) <= before + 1

    for today in ["2026-12-04", "2026-12-07"] * 3:
        run(today)
    calls = (store / "calls").read_text().splitlines()
    assert {"2026-12-04", "2026-12-07", other, DAY} <= set(calls), calls
    assert calls.count(DAY) == 1
    assert json.loads(state.read_text())["failed_dates"] == {
        DAY: "J-Quants plan/date-coverage limit (HTTP 403)"
    }
    (store / "recovered").touch()
    cursor = store / ".price-wrapper-schedule.json"
    schedule = json.loads(cursor.read_text())
    schedule["coverage_probes"][DAY] = "2000-01-01T00:00:00+00:00"
    write_json(cursor, schedule)
    run("2026-12-07")
    assert json.loads(state.read_text())["failed_dates"] == {}


@pytest.mark.parametrize("reason", ["429 rate limit", "401 Unauthorized", "503 unavailable"])
def test_wrapper_global_failure_stops(tmp_path, reason):
    store, _, _ = wrapper._write_store(tmp_path)
    write_json(store / "daily_bars_fetch_state.json", {"failed_dates": {"2026-03-20": reason}})
    fetch = tmp_path / "fetch"
    fetch.write_text(f'#!/bin/sh\necho called >> "$STORE_DIR/calls"\necho "{reason}"\nexit 2\n')
    fetch.chmod(0o755)
    result = wrapper._run_wrapper(tmp_path, fetch)
    assert result.returncode == 2
    assert (store / "calls").read_text().splitlines() == ["called"]


@pytest.mark.parametrize("codes", [["7203", "INVALID"], ["INVALID"]])
def test_invalid_code_rejects_whole_close_day(tmp_path, codes):
    universe = tmp_path / "u"
    universe.write_text("7203\n")
    store = tmp_path / "store"

    def run(bars):
        return prices.update_incremental_price_store(
            _DateProvider({DAY: bars}),
            universe_file=universe,
            store_dir=store,
            start_date=DAY,
            end_date=DAY,
        )

    result = run([_bar(code, DAY, 100, 99) for code in codes])
    assert result.fetched_dates == [] and DAY in result.failed_dates
    state = json.loads((store / prices.FETCH_STATE).read_text())
    assert state["row_count"] == 0 and state["last_successful_date"] is None
    assert state["pending_dates"] == [DAY]
    result = run([_bar("7203", DAY, 100, 99)])
    assert result.fetched_dates == [DAY] and result.row_count == 1
    assert json.loads((store / prices.FETCH_STATE).read_text())["pending_dates"] == []


@pytest.mark.parametrize("method", ["fetch_daily_bars_by_date", "fetch_daily_bar_rows_by_date"])
@pytest.mark.parametrize(
    "bad", [{"Code": "INVALID", "C": None}, {"Date": "2026-12-02"}, {"C": "broken"}]
)
def test_date_cache_validation_and_limited_repair(tmp_path, method, bad):
    good = {"Date": DAY, "Code": "016A0", "C": 100, "AdjC": 99}
    damaged = [good, {**good, **bad}]
    response = {"data": damaged}
    calls = []

    def transport(url, headers):
        calls.append(url)
        return response

    provider = JQuantsProvider(cache_dir=tmp_path, api_key="fixture", http_get=transport)
    fetch = getattr(provider, method)
    cache = provider.date_cache_path("daily_quotes", DAY)
    with pytest.raises(ProviderError):
        fetch(DAY, allow_network=True)
    assert not cache.exists()
    cache.parent.mkdir(exist_ok=True)
    write_json(cache, damaged)
    original = cache.read_bytes()
    with pytest.raises(ProviderError):
        fetch(DAY)
    assert cache.read_bytes() == original and len(calls) == 1
    with pytest.raises(ProviderError):
        fetch(DAY, allow_network=True)
    assert cache.read_bytes() == original and len(calls) == 2
    response["data"] = [good]
    assert len(fetch(DAY, allow_network=True)) == 1
    assert len(fetch(DAY)) == 1 and len(calls) == 3
    assert json.loads(cache.read_text()) == [good]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ([{"Code": "016A0", "C": 100, "AdjC": 99}], 1),
        ([{"Code": "72030", "C": 100}], 0),
        ([{"Code": "016A0", "Vo": 0}], 0),
        ([{"Code": "016A0", "C": 100}], None),
    ],
)
def test_price_field_and_valid_codes(tmp_path, raw, expected):
    p = JQuantsProvider(
        cache_dir=tmp_path / "cache",
        api_key="fixture",
        http_get=lambda *args: {"data": [{"Date": DAY, **r} for r in raw]},
    )
    store = tmp_path / "store"
    u = tmp_path / "u"
    u.write_text("016A\n")
    r = prices.update_incremental_price_store(
        p, universe_file=u, store_dir=store, start_date=DAY, end_date=DAY, allow_network=True
    )
    assert r.row_count == (expected or 0)
    assert (DAY in r.failed_dates) == (expected is None)
    if expected:
        assert "016A,2026-12-01,99" in (store / prices.STORE_CSV).read_text()


def test_legacy_date_cache_field_aliases(tmp_path):
    provider = JQuantsProvider(cache_dir=tmp_path)
    cache = provider.date_cache_path("daily_quotes", DAY)
    cache.parent.mkdir()
    row = {"date": DAY, "LocalCode": "016A0", "Close": 100, "AdjClose": 99}
    write_json(cache, [row])
    assert provider.fetch_daily_bar_rows_by_date(DAY) == [row]
    (bar,) = provider.fetch_daily_bars_by_date(DAY)
    assert (bar.ticker, bar.adjusted_close) == ("016A", 99)


def test_pending_next_trading_day_does_not_block_following_day(tmp_path, monkeypatch):
    from datetime import UTC, date, datetime
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from jquants_daily_retry import choose

    cache = tmp_path / "cache"
    cache.mkdir()
    write_json(
        cache / "trading_calendar_v2.json",
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "data": [{"Date": f"2026-12-0{i}", "HolDiv": "1"} for i in (1, 2, 3)],
        },
    )
    args = (
        {"2026-12-02"},
        date(2026, 12, 1),
        date(2026, 12, 3),
        cache,
        tmp_path,
        tmp_path / "safe",
        20,
    )
    assert choose(*args) == ("fetch", date(2026, 12, 2))
    assert choose(*args) == ("fetch", date(2026, 12, 3))
