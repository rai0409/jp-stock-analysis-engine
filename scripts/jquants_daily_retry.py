"""Choose at most one daily-bars query while the wrapper holds its lock."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from jp_stock_analysis.data.price_transaction import atomic_file


def choose(
    pending, date_max, today, cache_dir, store, safe_state, ttl_hours, *, days=None, completed=()
):
    from jquants_trading_calendar import next_trading_day

    cursor_path = Path(store) / ".price-wrapper-schedule.json"
    cursor = json.loads(cursor_path.read_text()) if cursor_path.exists() else {}
    waits = {d: t for d, t in cursor.get("coverage_probes", {}).items() if d in pending}
    # Import the preceding result before another window replaces the wrapper status.
    try:
        last = json.loads(Path(safe_state).read_text())
    except (FileNotFoundError, IsADirectoryError, ValueError):
        last = {}
    prior = last.get("candidate_start_date")
    if prior in pending and last.get("status") == "coverage_wait":
        waits[prior] = last["generated_at"]
    now = datetime.now(UTC)
    ready = sorted(
        d
        for d in pending
        if d not in waits or now - datetime.fromisoformat(waits[d]) >= timedelta(hours=ttl_hours)
    )
    if date_max is None or (ready and cursor.get("slot") != "retry"):
        status, start = "no_candidate", today
    else:
        status, start = next_trading_day(date_max, today, cache_dir, days=days)
        while status == "fetch" and (
            start.isoformat() in pending or start.isoformat() in completed
        ):
            status, start = next_trading_day(start, today, cache_dir, days=days)
    if ready and status != "fetch":
        after = cursor.get("last_retry", "")
        day = next((d for d in ready if d > after), ready[0])
        cursor.update(slot="retry", last_retry=day)
        start = date.fromisoformat(day)
        status = "fetch"
    elif status == "fetch":
        cursor["slot"] = "normal"
    cursor["coverage_probes"] = waits
    with atomic_file(cursor_path) as temp:
        temp.write_text(json.dumps(cursor))
    return status, start
