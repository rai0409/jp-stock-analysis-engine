"""Offline tests of date-cache recovery and the real daily wrapper."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from jp_stock_analysis.errors import ProviderError
from jp_stock_analysis.providers.jquants import JQuantsProvider
from jp_stock_analysis.validation import jquants_daily_bars as bars

FIRST, EMPTY, LATER = "2026-12-03", "2026-12-04", "2026-12-07"


def row(day, code="72030"):
    return {"Date": day, "Code": code, "C": 100, "AdjC": 99}


@pytest.mark.parametrize("method", ["fetch_daily_bar_rows_by_date", "fetch_daily_bars_by_date"])
def test_empty_cache_opt_in(tmp_path, method):
    replies = iter([[], [row(EMPTY)]])
    calls = []

    def get(url, headers):
        calls.append(url)
        return {"data": next(replies)}

    p = JQuantsProvider(cache_dir=tmp_path, api_key="fixture", http_get=get)
    fetch = getattr(p, method)
    assert fetch(EMPTY, allow_network=True) == []
    assert fetch(EMPTY, allow_network=True) == []
    assert fetch(EMPTY, refresh_empty_cache=True) == [] and len(calls) == 1
    assert len(fetch(EMPTY, allow_network=True, refresh_empty_cache=True)) == 1
    assert len(fetch(EMPTY, allow_network=True, refresh_empty_cache=True)) == 1
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["HTTP 429", "HTTP 401", "HTTP 503", "outside plan coverage"])
def test_partial_refresh_keeps_cache(tmp_path, failure):
    def get(url, headers):
        if "pagination_key" in url:
            raise ProviderError(failure)
        return {"data": [row(EMPTY)], "pagination_key": "next"}

    p = JQuantsProvider(cache_dir=tmp_path, api_key="fixture", http_get=get)
    path = p.date_cache_path("daily_quotes", EMPTY)
    path.parent.mkdir()
    path.write_bytes(b"[]\n")
    with pytest.raises(ProviderError, match=failure):
        p.fetch_daily_bar_rows_by_date(EMPTY, allow_network=True, refresh_empty_cache=True)
    assert path.read_bytes() == b"[]\n"


@pytest.mark.parametrize("seed", [True, False])
def test_real_wrapper_empty_recovery(tmp_path, seed):
    store, cache = tmp_path / "store", tmp_path / "cache"
    cache.mkdir()
    u = tmp_path / "u"
    u.write_text("7203\n")

    def initial(url, headers):
        return {"data": [row(FIRST)] if seed else []}

    provider = JQuantsProvider(cache_dir=cache, api_key="fixture", http_get=initial)
    first = FIRST if seed else EMPTY
    bars.fetch_jquants_daily_bars_incremental(
        provider,
        universe_file=u,
        store_dir=store,
        start_date=first,
        end_date=first,
        allow_network=True,
    )
    calendar = [
        {"Date": f"2026-12-{i:02d}", "HolDiv": "0" if i in (5, 6) else "1"} for i in range(3, 8)
    ]
    (cache / "trading_calendar_v2.json").write_text(
        json.dumps({"generated_at": datetime.now(UTC).isoformat(), "data": calendar})
    )
    fetch = tmp_path / "fetch"
    fetch.write_text(
        f"#!{sys.executable}\n"
        + """import json, os, sys
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from unittest.mock import patch
from jp_stock_analysis import cli
from jp_stock_analysis.providers.jquants import JQuantsProvider
root = Path(os.environ['PROJECT_DIR'])
day = sys.argv[sys.argv.index('--start-date')+1]
with (root/'calls').open('a') as f: print(day,file=f)
def get(url, headers):
    d = parse_qs(urlparse(url).query)['date'][0]
    records = [] if d == '2026-12-04' and not (root/'recovered').exists() else [
        {'Date':d,'Code':'72030','C':100,'AdjC':99}]
    return {'data':records}
def provider(**kwargs):
    return JQuantsProvider(**kwargs, api_key='fixture', http_get=get)
with patch.object(cli, 'JQuantsProvider', provider):
    sys.exit(cli.main(['fetch-jquants-daily-bars-incremental',*sys.argv[1:]]))
"""
    )
    fetch.chmod(0o755)
    env = dict(
        os.environ,
        PROJECT_DIR=str(tmp_path),
        STORE_DIR=str(store),
        UNIVERSE_FILE=str(u),
        PYTHON_BIN=sys.executable,
        FETCH_BIN=str(fetch),
        CACHE_DIR=str(cache),
        JQUANTS_DAILY_BARS_SAFE_TODAY=LATER,
    )
    script = Path("scripts/run_jquants_daily_bars_incremental_safe.sh").resolve()

    def run():
        calls = tmp_path / "calls"
        previous = len(calls.read_text().splitlines()) if calls.exists() else 0
        proc = subprocess.run([str(script)], env=env, capture_output=True, text=True, timeout=25)
        assert proc.returncode in (0, 2), (proc.stdout, proc.stderr)
        assert calls.exists() and len(calls.read_text().splitlines()) == previous + 1, (
            proc.stdout,
            proc.stderr,
        )
        requested = calls.read_text().splitlines()[-1]
        expected_rc = 2 if requested == EMPTY and not (tmp_path / "recovered").exists() else 0
        assert proc.returncode == expected_rc, (proc.stdout, proc.stderr)
        return json.loads((store / bars.DAILY_BARS_STATE).read_text())

    states = [run() for _ in range(3)]
    calls = (tmp_path / "calls").read_text().splitlines()
    assert LATER in calls and calls.count(EMPTY) == 2, calls
    assert EMPTY in states[0]["empty_dates"] and EMPTY in states[0]["failed_dates"]
    assert states[0]["pending_empty_dates"] == [EMPTY]
    assert states[0]["last_successful_date"] == EMPTY
    assert states[-1]["date_max"] == LATER and EMPTY in states[-1]["failed_dates"]
    (tmp_path / "recovered").touch()
    state = run()
    assert EMPTY not in state["failed_dates"] and EMPTY not in state["empty_dates"]
    assert state["pending_empty_dates"] == []
    assert state["last_successful_date"] == LATER
    saved = bars.load_daily_bars_csv(store / bars.DAILY_BARS_CSV)
    assert [r["date"] for r in saved] == ([FIRST] if seed else []) + [EMPTY, LATER]


def test_existing_price_and_empty_status_survive_refresh_failure(tmp_path):
    class Provider:
        response = [row(EMPTY)]

        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    p = Provider()
    store = tmp_path / "store"
    u = tmp_path / "u"
    u.write_text("7203\n")

    def update():
        return bars.fetch_jquants_daily_bars_incremental(
            p,
            universe_file=u,
            store_dir=store,
            start_date=EMPTY,
            end_date=EMPTY,
            expect_trading_day=True,
            allow_network=True,
        )

    update()
    old = (store / bars.DAILY_BARS_CSV).read_bytes()
    p.response = []
    assert EMPTY in update().failed_dates
    p.response = ProviderError("HTTP 503")
    assert EMPTY in update().failed_dates
    state = json.loads((store / bars.DAILY_BARS_STATE).read_text())
    assert state["empty_dates"] == [EMPTY]
    assert (store / bars.DAILY_BARS_CSV).read_bytes() == old
    p.response = [row(EMPTY)]
    assert update().failed_dates == {}
    assert json.loads((store / bars.DAILY_BARS_STATE).read_text())["empty_dates"] == []


@pytest.mark.parametrize("kind", ["holiday", "outside", "halted"])
def test_valid_no_price_observations(tmp_path, kind):
    day = "2026-11-23"
    rows = {
        "holiday": [],
        "outside": [row(day, "99840")],
        "halted": [{"Code": "72030", "Date": day, "Vo": 0}],
    }[kind]
    p = JQuantsProvider(
        cache_dir=tmp_path / "cache", api_key="fixture", http_get=lambda *args: {"data": rows}
    )
    u = tmp_path / "u"
    u.write_text("7203\n")
    store = tmp_path / "store"
    r = bars.fetch_jquants_daily_bars_incremental(
        p,
        universe_file=u,
        store_dir=store,
        start_date=day,
        end_date=day,
        expect_trading_day=kind != "holiday",
        allow_network=True,
    )
    state = json.loads((store / bars.DAILY_BARS_STATE).read_text())
    assert r.failed_dates == {} and state["failed_dates"] == {}
    assert state["empty_dates"] == ([day] if kind == "holiday" else [])
    assert state["no_universe_rows"] == ([day] if kind == "outside" else [])
    assert r.rows == int(kind == "halted")


def test_multiple_empty_days_and_failure_remain_independent(tmp_path):
    class Replies:
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            if str(day) == FIRST:
                raise ProviderError("HTTP 503")
            return []

    u = tmp_path / "u"
    u.write_text("7203\n")
    store = tmp_path / "store"
    for day in (FIRST, EMPTY, LATER):
        bars.fetch_jquants_daily_bars_incremental(
            Replies(),
            universe_file=u,
            store_dir=store,
            start_date=day,
            end_date=day,
            expect_trading_day=True,
            allow_network=True,
        )
    state = json.loads((store / bars.DAILY_BARS_STATE).read_text())
    assert set(state["failed_dates"]) == {FIRST, EMPTY, LATER}
    assert state["pending_empty_dates"] == state["empty_dates"] == [EMPTY, LATER]


def test_wrapper_skips_legacy_holiday_and_completed_outside_day(tmp_path):
    import test_jquants_daily_bars_safe_wrapper as wrapper

    store, _, _ = wrapper._write_store(tmp_path)
    (store / bars.DAILY_BARS_STATE).write_text(
        json.dumps({"empty_dates": ["2026-03-25"], "no_universe_rows": ["2026-03-26"]})
    )
    fetch = tmp_path / "fetch"
    fetch.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$@" > "$STORE_DIR/args"\n'
        'echo "7203,2026-03-27,101,1000,10" >> "$PRICE_FILE"\n'
    )
    fetch.chmod(0o755)
    result = wrapper._run_wrapper(
        tmp_path,
        fetch,
        today="2026-03-27",
        calendar_data=[
            {"Date": "2026-03-25", "HolDiv": "0"},
            {"Date": "2026-03-26", "HolDiv": "1"},
            {"Date": "2026-03-27", "HolDiv": "1"},
        ],
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    args = (store / "args").read_text().splitlines()
    assert (
        args[args.index("--start-date") + 1] == args[args.index("--end-date") + 1] == "2026-03-27"
    )
