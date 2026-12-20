"""Process tests use pipes to stop at exact publication boundaries."""

import errno
import json
import multiprocessing
import signal
from pathlib import Path

import pytest
from test_fetch_jquants_financial_summary_daily import DAY, NEXT, daily, replies, row
from test_fetch_jquants_financial_summary_daily import store as store  # noqa: F401

from jp_stock_analysis import financial_store as fs


def run_day(monkeypatch, store, day):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": [row(day)]}])
    daily.main()


def check(directory, dates):
    assert list(daily.pd.read_csv(directory / fs.RAW)["DiscDate"]) == dates
    assert daily.pd.read_csv(directory / fs.COVERAGE)["has_any_financial_summary"].all()
    state = json.loads((directory / fs.STATE).read_text())
    assert state["last_successful_query_date"] == dates[-1]
    assert state["rows_saved_total"] == len(dates)


def test_processes_and_pinned_reader(monkeypatch, store):
    run_day(monkeypatch, store, DAY)
    replies(monkeypatch, [{"data": [row(NEXT)]}])
    context = multiprocessing.get_context("fork")
    parent, child = context.Pipe()
    original = daily.fetch_one_date

    def writer():
        def pause(*args, **kwargs):
            child.send("locked")
            assert child.poll(15)
            child.recv()
            return original(*args, **kwargs)

        daily.fetch_one_date = pause
        daily.main()

    with fs.snapshot(store) as pinned:
        process = context.Process(target=writer)
        process.start()
        try:
            assert parent.poll(15) and parent.recv() == "locked"
            with pytest.raises(BlockingIOError):
                daily.main()
            other = store / "independent"
            other.mkdir()
            monkeypatch.setattr(daily, "LOCAL_STORE", other)
            run_day(monkeypatch, other, DAY)
            check(other, [DAY])
            check(pinned, [DAY])
            parent.send(True)
            process.join(15)
            assert process.exitcode == 0
            check(pinned, [DAY])
            check(store, [DAY, NEXT])
        finally:
            if process.is_alive():
                process.kill()
            process.join()
    monkeypatch.setattr(daily, "LOCAL_STORE", store)
    run_day(monkeypatch, store, "2024-04-07")
    check(store, [DAY, NEXT, "2024-04-07"])


@pytest.mark.parametrize("after", [False, True])
def test_sigkill_at_commit(monkeypatch, store, after):
    run_day(monkeypatch, store, DAY)
    replies(monkeypatch, [{"data": [row(NEXT)]}])
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    original = Path.replace

    def writer():
        def replace(path, target):
            if target.name != fs.CURRENT:
                return original(path, target)
            if after:
                original(path, target)
            child.send(True)
            signal.pause()

        Path.replace = replace
        daily.main()

    process = ctx.Process(target=writer)
    process.start()
    try:
        assert parent.poll(15) and parent.recv()
    finally:
        process.kill()
        process.join(15)
    assert process.exitcode == -signal.SIGKILL
    dates = [DAY, NEXT] if after else [DAY]
    for _ in range(2):
        with fs.store_lock(store):
            check(fs.prepare(store, store), dates)
    day = "2024-04-07" if after else NEXT
    run_day(monkeypatch, store, day)
    check(store, [*dates, day])


@pytest.mark.parametrize("name", [fs.RAW, fs.COVERAGE, fs.STATE, fs.CURRENT])
def test_disk_full_before_replace(monkeypatch, store, name):
    run_day(monkeypatch, store, DAY)
    previous = fs.current(store)
    replace = Path.replace

    def fail(path, target):
        if target.name == name:
            raise OSError(errno.ENOSPC, "injected full filesystem")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="injected"):
            run_day(patch, store, NEXT)
    assert fs.current(store) == previous
    check(store, [DAY])
    run_day(monkeypatch, store, NEXT)
    check(store, [DAY, NEXT])


@pytest.mark.parametrize("name", [fs.MANIFEST, fs.STATE, fs.CURRENT])
def test_corruption_stops_writer(monkeypatch, store, name):
    run_day(monkeypatch, store, DAY)
    directory = fs.current(store)
    if name == fs.CURRENT:
        (store / name).unlink()
    else:
        (directory / name).write_text("{}")
    with pytest.raises(ValueError):
        daily.main()
    assert not list(store.glob(".financial-stage-*"))


def test_legacy_and_abandoned_stage(monkeypatch, store):
    (store / fs.RAW).write_text(f"ticker,Code,DiscDate,query_date\n1234,12340,{DAY},{DAY}\n")
    (store / fs.STATE).write_text(json.dumps({"last_successful_query_date": DAY}))
    coverage = store / fs.COVERAGE
    coverage.write_text("ticker,has_any_financial_summary\n1234,False\n")
    with pytest.raises(ValueError, match="coverage"):
        daily.main()
    assert not (store / fs.CURRENT).exists()
    coverage.write_text("ticker,has_any_financial_summary\n1234,True\n")
    incomplete = store / ".financial-stage-interrupted"
    incomplete.mkdir()
    (incomplete / fs.STATE).write_text("{}")
    run_day(monkeypatch, store, NEXT)
    check(store, [DAY, NEXT])
    assert fs.current(store) != incomplete


def test_retry_ahead_of_unprocessed_window(monkeypatch, store):
    later = "2024-04-07"
    (store / fs.STATE).write_text(
        json.dumps(
            {
                "last_successful_query_date": None,
                "failed_dates_carryover": {later: {"reason": "HTTP_ERROR"}},
            }
        )
    )
    run_day(monkeypatch, store, later)
    state = json.loads((store / fs.STATE).read_text())
    assert set(state["failed_dates_carryover"]) == {DAY, NEXT}
    run_day(monkeypatch, store, DAY)
    assert set(json.loads((store / fs.STATE).read_text())["failed_dates_carryover"]) == {NEXT}


def test_external_seed_includes_state(monkeypatch, store):
    run_day(monkeypatch, store, DAY)
    external = store / "external"
    monkeypatch.setattr(daily, "EXTERNAL_CANDIDATES", [str(external)])
    run_day(monkeypatch, external, NEXT)
    check(external, [DAY, NEXT])
    check(store, [DAY])


def test_sync_failure_after_publication(monkeypatch, store):
    run_day(monkeypatch, store, DAY)
    old = fs.current(store)
    sync = fs.sync

    def fail(path):
        if path == store and fs.current(store) != old:
            raise OSError("injected sync failure")
        sync(path)

    monkeypatch.setattr(fs, "sync", fail)
    with pytest.raises(OSError, match="published"):
        run_day(monkeypatch, store, NEXT)
    check(store, [DAY, NEXT])


def test_write_fails_before_raw(monkeypatch, store):
    run_day(monkeypatch, store, DAY)
    before = fs.current(store)

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "injected write error")

    monkeypatch.setattr(daily.pd.DataFrame, "to_csv", fail)
    with pytest.raises(OSError, match="injected"):
        run_day(monkeypatch, store, NEXT)
    assert fs.current(store) == before
    check(store, [DAY])


def test_same_day_replayed_without_duplicate(monkeypatch, store):
    raw = store / fs.RAW
    raw.write_text(f"ticker,Code,DiscDate,query_date\n1234,12340,{DAY},{DAY}\n")
    (store / fs.STATE).write_text(
        json.dumps(
            {
                "last_successful_query_date": DAY,
                "failed_dates_carryover": {DAY: {"type": "HTTP_ERROR"}},
            }
        )
    )
    run_day(monkeypatch, store, DAY)
    check(store, [DAY])
    assert not json.loads((store / fs.STATE).read_text())["failed_dates_carryover"]


def test_interrupted_legacy_alias_installation(monkeypatch, store):
    (store / fs.STATE).write_text(json.dumps({"last_successful_query_date": DAY}))
    replace = Path.replace

    def fail(path, target):
        if target == store / fs.STATE:
            raise OSError("interrupted legacy migration")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="migration"):
            daily.main()
    previous = fs.current(store)
    assert json.loads((previous / fs.STATE).read_text())["last_successful_query_date"] == DAY
    for _ in range(2):
        with fs.store_lock(store):
            assert fs.prepare(store, store) == previous
    run_day(monkeypatch, store, NEXT)
    check(store, [NEXT])


def test_kill_while_stage_has_only_new_raw(monkeypatch, store):
    run_day(monkeypatch, store, DAY)
    before = fs.current(store)
    replies(monkeypatch, [{"data": [row(NEXT)]}])
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()
    replace = Path.replace

    def writer():
        def pause(path, target):
            result = replace(path, target)
            if target.name == fs.RAW:
                child.send(True)
                signal.pause()
            return result

        Path.replace = pause
        daily.main()

    process = ctx.Process(target=writer)
    process.start()
    try:
        assert parent.poll(15) and parent.recv()
    finally:
        process.kill()
        process.join(15)
    assert process.exitcode == -signal.SIGKILL
    assert list(store.glob(".financial-stage-*"))
    assert fs.current(store) == before
    check(store, [DAY])
    run_day(monkeypatch, store, NEXT)
    check(store, [DAY, NEXT])
