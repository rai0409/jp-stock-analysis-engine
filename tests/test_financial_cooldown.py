import json
import multiprocessing
import signal
from pathlib import Path

import pytest
from test_fetch_jquants_financial_summary_daily import DAY, NEXT, daily, http_error, replies, state
from test_fetch_jquants_financial_summary_daily import store as store

from jp_stock_analysis import financial_store as fs


def initialize(monkeypatch, store):
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    replies(monkeypatch, [{"data": []}])
    daily.main()
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "2")
    monkeypatch.setattr(daily.time, "time", lambda: 1000)
    return fs.current(store)


def limited(header=None):
    error = http_error(429, "private-body")
    if header is not None:
        error.headers["Retry-After"] = header
    return error


def fail(*args):
    raise OSError("injected")


def test_failed_publication(monkeypatch, store):
    old = initialize(monkeypatch, store)
    contents = {p.name: p.read_bytes() for p in old.iterdir()}
    with monkeypatch.context() as patch:
        calls = replies(patch, [limited("120")])
        patch.setattr(fs, "publish", fail)
        with pytest.raises(OSError):
            daily.main()
        assert len(calls) == 1
    assert fs.current(store) == old and contents == {p.name: p.read_bytes() for p in old.iterdir()}
    monkeypatch.setattr(daily.time, "time", lambda: 1001)
    calls = replies(monkeypatch, [{"data": []}] * 2)
    daily.main()
    assert len(calls) == 0
    assert state(store)["last_successful_query_date"] == DAY
    monkeypatch.setattr(daily.time, "time", lambda: 1120)
    daily.main()
    assert len(calls) == 2 and calls[0] == {"date": [NEXT]}


@pytest.mark.parametrize(
    "header", [None, "", "bad-private-header", "Thu, 01 Jan 1970 00:00:01 GMT"]
)
def test_fallback(monkeypatch, store, header):
    initialize(monkeypatch, store)
    calls = replies(monkeypatch, [limited(header) for _ in range(3)])
    daily.main()
    assert len(calls) == 3 and NEXT in state(store)["failed_dates_carryover"]
    calls = replies(monkeypatch, [{"data": []}] * 2)
    for epoch in (1000, 1059):
        monkeypatch.setattr(daily.time, "time", lambda epoch=epoch: epoch)
        daily.main()
        assert len(calls) == 0
        assert state(store)["retry_not_before_epoch"] == 1060
        assert NEXT in state(store)["failed_dates_carryover"]
    monkeypatch.setattr(daily.time, "time", lambda: 1060)
    daily.main()
    assert len(calls) == 2 and NEXT not in state(store)["failed_dates_carryover"]


@pytest.mark.parametrize("boundary", ["durable", "sleep", "prepublish", "postpublish"])
def test_restart_after_sigkill(monkeypatch, store, boundary):
    old = initialize(monkeypatch, store)
    seconds = 12 if boundary in ("durable", "sleep") else 120
    replies(monkeypatch, [limited(str(seconds))])
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe()

    def pause(*args):
        child.send(True)
        signal.pause()

    def writer():
        if boundary == "durable":
            extend = daily.StoreCooldown.extend

            def persist(self, deadline):
                extend(self, deadline)
                pause()

            daily.StoreCooldown.extend = persist
        elif boundary == "sleep":
            daily.time.sleep = pause
        else:
            publish = fs.publish

            def at_publish(*args):
                if boundary == "postpublish":
                    publish(*args)
                pause()

            fs.publish = at_publish
        daily.main()

    process = ctx.Process(target=writer)
    process.start()
    try:
        assert parent.poll(10) and parent.recv()
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
        parent.close()
        child.close()
    assert process.exitcode == -signal.SIGKILL
    assert (fs.current(store) == old) == (boundary != "postpublish")
    assert state(store)["last_successful_query_date"] == DAY
    calls = replies(monkeypatch, [])
    daily.main()
    assert not calls and state(store)["retry_not_before_epoch"] == 1000 + seconds


@pytest.mark.parametrize(
    ("legacy", "side", "expected"),
    [
        (1200, 1100, 1200),
        (1100, 1200, 1200),
        ("manual", 1200, "manual"),
        (1200, "manual", "manual"),
        (1300, None, 1300),
        (None, 10**100, 10**100),
    ],
)
def test_merge_and_explicit_resume(monkeypatch, store, legacy, side, expected):
    previous = {"failed_dates_carryover": {DAY: {"reason": "PLAN_NOT_AVAILABLE"}}}
    if legacy is not None:
        previous["retry_not_before_epoch"] = legacy
    (store / fs.STATE).write_text(json.dumps(previous))
    if side is not None:
        (store / daily.COOLDOWN_NAME).write_text(json.dumps({"retry_not_before_epoch": side}))
    monkeypatch.setattr(daily.time, "time", lambda: 1000)
    calls = replies(monkeypatch, [])
    daily.main(resume_restricted_date=DAY)
    assert not calls and state(store)["retry_not_before_epoch"] == expected
    assert state(store)["failed_dates_carryover"] == previous["failed_dates_carryover"]


@pytest.mark.parametrize("deadline", ["manual", 1200])
def test_extend_preserves_stronger(store, deadline):
    with fs.store_lock(store):
        gate = daily.StoreCooldown(store, None)
        gate.extend(deadline)
        gate.extend(1100)
        assert daily.StoreCooldown(store, None).deadline == deadline


@pytest.mark.parametrize("fault", ["write", "replace", "file-sync", "dir-sync"])
def test_persistence_failure(monkeypatch, store, fault, capsys):
    old = initialize(monkeypatch, store)
    calls = replies(monkeypatch, [limited("12")])
    original_sync = fs.sync
    original_replace = Path.replace
    original_write = Path.write_text
    target = store / daily.COOLDOWN_NAME

    def sync(path):
        if fault == "file-sync" and path.parent == store and path.is_file():
            fail()
        if fault == "dir-sync" and path == store and target.exists():
            fail()
        return original_sync(path)

    def replace(path, dest):
        if fault == "replace" and dest == target:
            fail()
        return original_replace(path, dest)

    def write(path, data, *args, **kwargs):
        if fault == "write" and path.parent == store:
            fail()
        return original_write(path, data, *args, **kwargs)

    monkeypatch.setattr(fs, "sync", sync)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(OSError, match="cooldown persistence failed") as exc:
        daily.main()
    assert len(calls) == 1 and fs.current(store) == old
    output = str(exc.value) + capsys.readouterr().out + (store / daily.RUN_LOG_NAME).read_text()
    if target.exists():
        output += target.read_text()
    assert "private-body" not in output and "test-auth-marker" not in output


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-1", "true", '"private-marker"', "[]", "{}"])
@pytest.mark.parametrize("source", ["state", "side"])
def test_invalid_deadline(monkeypatch, store, source, bad):
    name = fs.STATE if source == "state" else daily.COOLDOWN_NAME
    prefix = '"failed_dates_carryover":{},' if source == "state" else ""
    (store / name).write_text("{" + prefix + '"retry_not_before_epoch":' + bad + "}")
    calls = replies(monkeypatch, [])
    with pytest.raises(ValueError, match="cooldown") as exc:
        daily.main()
    assert not calls and "private-marker" not in str(exc.value)


@pytest.mark.parametrize(
    "raw",
    [
        b"{private",
        b"null",
        b'{"retry_not_before_epoch":null}',
        b'{"retry_not_before_epoch":"manual","retry_not_before_epoch":0}',
    ],
)
def test_corrupt_sidecar(monkeypatch, store, raw):
    (store / daily.COOLDOWN_NAME).write_bytes(raw)
    calls = replies(monkeypatch, [])
    with pytest.raises(ValueError, match="cooldown"):
        daily.main()
    assert not calls


def test_persist_http_date_before_sleep(monkeypatch, store):
    initialize(monkeypatch, store)
    monkeypatch.setenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "1")
    calls = replies(monkeypatch, [limited("Thu, 01 Jan 1970 00:16:52 GMT"), {"data": []}])

    def advance(seconds):
        if len(calls) == 1:
            assert seconds == 12
            assert daily.StoreCooldown(store, None).deadline == 1012
            monkeypatch.setattr(daily.time, "time", lambda: 1012)

    monkeypatch.setattr(daily.time, "sleep", advance)
    daily.main()
    assert len(calls) == 2 and state(store)["last_successful_query_date"] == NEXT


def test_fallback_after_wait_budget(monkeypatch, store):
    initialize(monkeypatch, store)
    calls = replies(monkeypatch, [limited("60"), limited()])
    monkeypatch.setattr(
        daily.time, "sleep", lambda _: monkeypatch.setattr(daily.time, "time", lambda: 1060)
    )
    daily.main()
    assert len(calls) == 2 and state(store)["retry_not_before_epoch"] == 1120
    assert state(store)["run_results"][NEXT]["error"]["wait_budget_exceeded"]
    daily.main()
    assert len(calls) == 2 and NEXT in state(store)["failed_dates_carryover"]
