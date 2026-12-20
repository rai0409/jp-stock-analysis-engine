"""Select cash-equity trading days from the J-Quants V2 calendar."""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

URL = "https://api.jquants.com/v2/markets/calendar"
MAX_CALENDAR_PAGES = 100


def validate(rows):
    days = {}
    for row in rows:
        day = date.fromisoformat(row["Date"])
        division = row["HolDiv"]
        if division not in ("0", "1", "2", "3") or day in days:
            raise ValueError("invalid or duplicate calendar entry")
        days[day] = division
    if not days:
        raise ValueError("empty calendar")
    day = min(days)
    last = max(days)
    while day <= last:
        if day not in days:
            raise ValueError("missing calendar date")
        day += timedelta(days=1)
    return days


def fetch_calendar():
    key = os.environ.get("JQUANTS_API_KEY")
    if not key:
        raise ValueError("missing JQUANTS_API_KEY")
    rows = []
    token = None
    seen = set()
    for page in range(MAX_CALENDAR_PAGES):
        url = URL + ("?" + urllib.parse.urlencode({"pagination_key": token}) if token else "")
        request = urllib.request.Request(url, headers={"x-api-key": key})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("invalid calendar response")
        rows.extend(payload["data"])
        token = payload.get("pagination_key")
        if not token:
            break
        if not isinstance(token, str) or token in seen:
            raise ValueError("invalid pagination")
        seen.add(token)
        if page + 1 == MAX_CALENDAR_PAGES:
            raise ValueError("calendar pagination limit exceeded")
        time.sleep(13)
    validate(rows)
    return rows


def load_calendar(cache_dir):
    path = Path(cache_dir) / "trading_calendar_v2.json"
    rows = None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        age = datetime.now(UTC) - datetime.fromisoformat(cached["generated_at"])
        if timedelta(0) <= age < timedelta(hours=20):
            validate(cached["data"])
            rows = cached["data"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if rows is None:
        rows = fetch_calendar()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            temp.write_text(
                json.dumps({"generated_at": datetime.now(UTC).isoformat(), "data": rows}),
                encoding="utf-8",
            )
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return validate(rows)


def next_trading_day(after, today, cache_dir, *, days=None):
    if days is None:
        days = load_calendar(cache_dir)
    day = after + timedelta(days=1)
    while day <= today:
        if day > max(days):
            return "coverage_wait", day
        if day not in days:
            raise ValueError("calendar does not cover candidate")
        if days[day] in ("1", "2"):
            return "fetch", day
        day += timedelta(days=1)
    return "no_candidate", day
