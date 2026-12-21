import csv
import json
import multiprocessing
import signal
from pathlib import Path

import pytest

from jp_stock_analysis.data import incremental_prices as prices
from jp_stock_analysis.data import price_transaction as tx
from jp_stock_analysis.errors import DataValidationError
from jp_stock_analysis.providers.jquants import JQuantsProvider
from jp_stock_analysis.validation import jquants_daily_bars as bars

FIRST, SECOND, THIRD = "2024-12-09", "2024-12-10", "2024-12-11"


class Provider:
    def fetch_daily_bar_rows_by_date(self, day, **kwargs):
        return [{"Date": str(day), "Code": "016A0", "C": 100, "AdjC": 50, "Vo": 0}]


def update(root, day=FIRST, provider=None):
    u = root.parent / "u"
    if not u.exists():
        u.write_text("016A\n")
    return bars.fetch_jquants_daily_bars_incremental(
        provider or Provider(),
        universe_file=u,
        store_dir=root,
        start_date=day,
        end_date=day,
        allow_network=True,
        sleep_seconds=0,
    )


def snapshot(root):
    with tx.price_snapshot(root, tx.BARS) as gen:
        return {name: (gen / name).read_bytes() for name in tx.BARS if (gen / name).exists()}


@pytest.mark.parametrize(
    "point", ["csv", "state", "file-sync", "stage-dir", "replace", "post-sync"]
)
def test_fault(monkeypatch, tmp_path, point):
    root = tmp_path / "store"
    update(root)
    old = snapshot(root)
    pointer = root / ".price-bars-current"
    original = pointer.readlink()

    def intercept(obj, name, match):
        previous = getattr(obj, name)

        def call(first, *args, **kwargs):
            if match(first, *args):
                raise OSError(point)
            return previous(first, *args, **kwargs)

        monkeypatch.setattr(obj, name, call)

    if point == "csv":
        intercept(csv.DictWriter, "writerow", lambda self, row: row.get("date") == SECOND)
    elif point == "state":
        intercept(Path, "write_text", lambda path, *args: path.name == tx.BARS[1])
    elif point == "file-sync":
        intercept(tx, "sync", lambda path: path.name == tx.BARS[0])
    elif point == "stage-dir":
        intercept(tx, "sync", lambda path: path.name.startswith(".price-stage-"))
    elif point == "replace":
        intercept(Path, "replace", lambda path, dest: dest == pointer)
    else:
        intercept(tx, "sync", lambda path: path == root and pointer.readlink() != original)
    with pytest.raises(OSError, match=point):
        update(root, SECOND)
    current = snapshot(root)
    if point == "post-sync":
        assert json.loads(current[tx.BARS[1]])["last_successful_date"] == SECOND
        assert SECOND.encode() in current[tx.BARS[0]]
    else:
        assert current == old


@pytest.mark.parametrize("boundary", ["writing", "before", "after"])
def test_kill_and_restart(tmp_path, boundary):
    root = tmp_path / "store"
    update(root)
    old = snapshot(root)
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()

    def writer():
        def pause():
            child.send(True)
            signal.pause()

        if boundary == "writing":

            class During(Provider):
                def fetch_daily_bar_rows_by_date(self, day, **kwargs):
                    pause()

            update(root, SECOND, During())
        else:
            replace = Path.replace

            def at_commit(path, dest):
                if dest.name == ".price-bars-current":
                    if boundary == "after":
                        replace(path, dest)
                    pause()
                return replace(path, dest)

            Path.replace = at_commit
            update(root, SECOND)

    proc = ctx.Process(target=writer)
    proc.start()
    try:
        assert parent.poll(10) and parent.recv()
        alias = tmp_path / "alias"
        alias.symlink_to(root, target_is_directory=True)
        with pytest.raises(BlockingIOError):
            update(alias, THIRD)
        update(tmp_path / "other", THIRD)
        assert (snapshot(root) == old) == (boundary != "after")
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(10)
    assert proc.exitcode == -signal.SIGKILL
    update(root, SECOND)
    update(root, THIRD)
    assert [r["date"] for r in bars.load_daily_bars_csv(root / tx.BARS[0])] == [
        FIRST,
        SECOND,
        THIRD,
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("Code", ""),
        ("Date", SECOND),
        ("C", "oops"),
        ("C", "NaN"),
        ("H", 50),
        ("Vo", -1),
        ("AdjFactor", 0),
        ("AdjC", "Infinity"),
    ],
)
def test_bad_day_is_replayed(tmp_path, field, value):
    root = tmp_path / "store"

    class Bad(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            row = super().fetch_daily_bar_rows_by_date(day)[0]
            return [row, {**row, field: value}]

    assert FIRST in update(root, provider=Bad()).failed_dates
    assert bars.load_daily_bars_csv(root / tx.BARS[0]) == []
    update(root, SECOND)
    assert FIRST in json.loads((root / tx.BARS[1]).read_text())["failed_dates"]
    update(root)
    state = json.loads((root / tx.BARS[1]).read_text())
    assert state["failed_dates"] == {} and state["last_successful_date"] == SECOND


def test_repeat_correction_and_pinned_reader(tmp_path):
    root = tmp_path / "store"
    update(root)

    class Correction(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            return [{"Date": str(day), "Code": "016A", "AdjC": 51, "Vo": 0}]

    with tx.price_snapshot(root, tx.BARS) as old:
        for _ in range(2):
            update(root, provider=Correction())
        assert bars.load_daily_bars_csv(old / tx.BARS[0])[0]["adj_close"] == "50"
    rows = bars.load_daily_bars_csv(root / tx.BARS[0])
    assert len(rows) == 1
    assert [rows[0][key] for key in ("ticker", "close", "adj_close", "volume")] == [
        "016A",
        "",
        "51",
        "0",
    ]


@pytest.mark.parametrize("bad", ["", "ticker,date\n", "header-only", "state-only", "contradiction"])
def test_legacy(tmp_path, bad):
    root = tmp_path / "store"
    root.mkdir()
    path = root / tx.BARS[0]
    if bad != "state-only":
        path.write_text(
            ",".join(bars.OUTPUT_COLUMNS) + "\n" if bad in ("header-only", "contradiction") else bad
        )
    if bad in ("state-only", "contradiction"):
        (root / tx.BARS[1]).write_text('{"rows": 10}')
    if bad == "header-only":
        update(root)
        assert len(bars.load_daily_bars_csv(path)) == 1
    else:
        old = {p.name: p.read_bytes() for p in root.iterdir()}
        with pytest.raises(DataValidationError):
            update(root)
        assert all((root / k).read_bytes() == v for k, v in old.items())
        assert not (root / ".price-bars-current").exists()


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"data": [{}], "pagination_key": False},
        {"data": [], "pagination_key": "repeat"},
        OSError("network"),
    ],
)
def test_incomplete_wire_pages(tmp_path, response):
    calls = []

    def transport(url, headers):
        calls.append(1)
        if len(calls) == 1:
            return {
                "data": [{"Date": FIRST, "Code": "016A0", "C": 100}],
                "pagination_key": "repeat",
            }
        if isinstance(response, Exception):
            raise response
        return response

    p = JQuantsProvider(
        cache_dir=tmp_path / "cache", live=True, api_key="fixture", http_get=transport
    )
    root = tmp_path / "store"
    assert FIRST in update(root, provider=p).failed_dates
    assert bars.load_daily_bars_csv(root / tx.BARS[0]) == [] and len(calls) == 2


def test_empty_and_halted(tmp_path):
    root = tmp_path / "store"

    class Empty(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            return []

    assert update(root, provider=Empty()).empty_dates == [FIRST]

    class Halted(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            return [{"Date": str(day), "Code": "016A0", "Vo": 0}]

    update(root, SECOND, Halted())
    row = bars.load_daily_bars_csv(root / tx.BARS[0])[0]
    assert row["volume"] == "0" and row["adj_close"] == ""


def test_close_failed_batch_and_unattempted_dates(tmp_path):
    from test_incremental_prices import _bar, _DateProvider

    root = tmp_path / "store"
    u = tmp_path / "u"
    u.write_text("7203\n9984\n")
    provider = _DateProvider(
        {FIRST: [_bar("7203", FIRST, 100, 99), _bar("9984", FIRST, 100, None)]}
    )

    def fetch(p, day, end):
        return prices.update_incremental_price_store(
            p,
            universe_file=u,
            store_dir=root,
            start_date=day,
            end_date=end,
            sleep_fn=lambda _: None,
        )

    fetch(provider, FIRST, THIRD)
    state = json.loads((root / tx.CLOSE[1]).read_text())
    assert state["pending_dates"] == [FIRST, SECOND, THIRD] and state["row_count"] == 0
    fetch(_DateProvider({FIRST: [_bar("7203", FIRST, 110, 100)]}), FIRST, FIRST)
    state = json.loads((root / tx.CLOSE[1]).read_text())
    assert state["pending_dates"] == [SECOND, THIRD] and state["failed_dates"] == {}
    assert state["row_count"] == json.loads((root / tx.CLOSE[2]).read_text())["rows"] == 1


@pytest.mark.parametrize("later", [FIRST, SECOND])
def test_two_writers_complete_after_contention(tmp_path, later):
    root = tmp_path / "store"
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()

    def writer():
        class Paused(Provider):
            def fetch_daily_bar_rows_by_date(self, day, **kw):
                child.send(True)
                assert child.poll(10) and child.recv()
                return super().fetch_daily_bar_rows_by_date(day, **kw)

        update(root, FIRST, Paused())

    proc = ctx.Process(target=writer)
    proc.start()
    try:
        assert parent.poll(10) and parent.recv()
        with pytest.raises(BlockingIOError):
            update(root, later)
        parent.send(True)
        proc.join(10)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
    update(root, later)
    rows = bars.load_daily_bars_csv(root / tx.BARS[0])
    assert [row["date"] for row in rows] == sorted({FIRST, later})


def test_empty_replay_replaces_outside_universe_status(tmp_path):
    class Outside(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            return [{"Date": str(day), "Code": "72030", "C": 100}]

    class Empty(Provider):
        def fetch_daily_bar_rows_by_date(self, day, **kwargs):
            return []

    root = tmp_path / "store"
    update(root, provider=Outside())
    assert json.loads((root / tx.BARS[1]).read_text())["no_universe_rows"] == [FIRST]
    update(root, provider=Empty())
    state = json.loads((root / tx.BARS[1]).read_text())
    assert state["empty_dates"] == [FIRST] and state["no_universe_rows"] == []


def test_wrapper_custom_price_file_with_published_store(tmp_path, monkeypatch):
    import test_jquants_daily_bars_safe_wrapper as wrapper

    store = tmp_path / "store"
    update(store)
    custom = store / "custom.csv"
    custom.write_text("ticker,date\n7203,2026-03-24\n")
    universe = tmp_path / "u"
    monkeypatch.setattr(wrapper, "_write_store", lambda _: (store, custom, universe))
    fetch = tmp_path / "fetch.sh"
    fetch.write_text('#!/bin/sh\necho 7203,2026-03-25 >> "$PRICE_FILE"\n')
    fetch.chmod(0o755)
    result = wrapper._run_wrapper(tmp_path, fetch)
    assert result.returncode == 0, result.stderr
    assert "2026-03-25" in custom.read_text()
