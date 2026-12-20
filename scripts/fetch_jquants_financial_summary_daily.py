import argparse
import http.client
import json
import math
import os
import re
import socket
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

# Support direct script execution from an uninstalled checkout.
if __name__ == "__main__" or __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jp_stock_analysis import financial_store as fs  # noqa: E402

PROJECT_DIR = Path(
    os.getenv(
        "JP_STOCK_ANALYSIS_PROJECT_DIR",
        str(Path(__file__).resolve().parents[1]),
    )
)
LOCAL_STORE = PROJECT_DIR / "data/jquants_price_store"
UNIVERSE_FILE = Path(
    os.getenv(
        "JP_STOCK_ANALYSIS_UNIVERSE_FILE",
        str(LOCAL_STORE / "topix1000_usable_tickers.csv"),
    )
)

JST = timezone(timedelta(hours=9))

MAX_PAGES = 100
RAW_NAME = fs.RAW
COVERAGE_NAME = fs.COVERAGE
STATE_NAME = fs.STATE
RUN_LOG_NAME = "financial_summary_auto_runs.jsonl"


def get_external_candidates() -> list[str]:
    raw = os.getenv("JQUANTS_EXTERNAL_STORE_DIRS") or os.getenv("JQUANTS_EXTERNAL_STORE_DIR", "")
    return [item.strip() for item in raw.split(os.pathsep) if item.strip()]


EXTERNAL_CANDIDATES = get_external_candidates()


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
        return True
    except Exception:
        return False


def choose_store_dir() -> tuple[Path, str]:
    for raw in EXTERNAL_CANDIDATES:
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.parent.exists():
            continue
        if os.path.lexists(p / fs.CURRENT) or any(os.path.lexists(p / n) for n in fs.FILES):
            return p, "external"
        if is_writable_dir(p):
            return p, "external"

    LOCAL_STORE.mkdir(parents=True, exist_ok=True)
    return LOCAL_STORE, "local"


def normalize_code_to_ticker(code):
    # Match validation.jquants_financial_summary.normalize_ticker while retaining
    # the standalone script entry point and rejecting non-string wire values.
    if not isinstance(code, str):
        raise ValueError("invalid financial summary code")
    ticker = code.strip().upper()
    if len(ticker) == 5 and ticker.endswith("0"):
        ticker = ticker[:-1]
    if not re.fullmatch(r"[0-9][0-9A-Z]{3}", ticker):
        raise ValueError("invalid financial summary code")
    return ticker


def extract_records(data):
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("invalid financial summary records")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid financial summary record")
        normalize_code_to_ticker(row.get("Code"))
        disclosed = row.get("DiscDate")
        if not isinstance(disclosed, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}", disclosed
        ):
            raise ValueError("invalid disclosure date")
        date.fromisoformat(disclosed)
    return rows


def parse_subscription_window(message: str):
    m = re.search(r"(\d{4}-\d{2}-\d{2})\s*~\s*(\d{4}-\d{2}-\d{2})", message)
    if not m:
        return None, None
    return m.group(1), m.group(2)


RETRYABLE_HTTP = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 60


def retry_after_seconds(value, timestamp):
    if not value:
        return 0
    value = value.strip()
    if re.fullmatch(r"[0-9]+", value):
        digits = value.lstrip("0")
        # Beyond this range no representable calendar year can meet the deadline.
        if len(digits) > 12:
            return math.inf
        return int(digits or "0")
    try:
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            # The obsolete asctime form of HTTP-date is implicitly GMT.
            if not re.fullmatch(r"[A-Za-z]{3} [A-Za-z]{3} [ 0-9][0-9] [0-9:]{8} [0-9]{4}", value):
                return 0
            deadline = deadline.replace(tzinfo=UTC)
        return max(0, math.ceil(deadline.timestamp() - timestamp))
    except (TypeError, ValueError, OSError, OverflowError):
        return 0


COOLDOWN_NAME = ".financial-api-cooldown.json"
RATE_LIMIT_FALLBACK_SECONDS = 60


def checked_deadline(value):
    if value == "manual" or (type(value) is int and value >= 0):
        return value
    raise ValueError("invalid financial API cooldown deadline")


def stronger_deadline(first, second):
    if "manual" in (first, second):
        return "manual"
    return max((item for item in (first, second) if item is not None), default=None)


def cooldown_record(pairs):
    if len(pairs) != 1 or pairs[0][0] != "retry_not_before_epoch":
        raise ValueError("invalid cooldown record")
    return dict(pairs)


class StoreCooldown:
    """Single writer, protected by the caller's exclusive store lock."""

    def __init__(self, store, state_deadline):
        self.path = store / COOLDOWN_NAME
        self.deadline = None if state_deadline is None else checked_deadline(state_deadline)
        try:
            mode = self.path.lstat().st_mode
        except FileNotFoundError:
            return
        except OSError:
            raise ValueError("unreadable financial API cooldown file") from None
        try:
            if not stat.S_ISREG(mode):
                raise ValueError
            with self.path.open("rb") as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                raise ValueError
            record = json.loads(raw, object_pairs_hook=cooldown_record)
            if not isinstance(record, dict):
                raise ValueError
            disk = checked_deadline(record["retry_not_before_epoch"])
            self.deadline = stronger_deadline(self.deadline, disk)
        except (ValueError, OSError, RecursionError):
            raise ValueError("invalid or unreadable financial API cooldown file") from None

    def active(self):
        return self.deadline == "manual" or (
            self.deadline is not None and time.time() < self.deadline
        )

    def extend(self, deadline):
        deadline = stronger_deadline(self.deadline, deadline)
        try:
            with atomic_output(self.path) as temp:
                temp.write_text(json.dumps({"retry_not_before_epoch": deadline}))
                fs.sync(temp)
            fs.sync(self.path.parent)
        except OSError:
            raise OSError("financial API cooldown persistence failed") from None
        self.deadline = deadline
        return deadline


def fetch_one_date(target_date: str, api_key: str, max_attempts: int = 3, *, cooldown=None):
    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be between 1 and 3")
    history = []
    waited = 0
    headers = {
        "x-api-key": api_key,
        "User-Agent": "jp-stock-analysis-engine-fin-summary-auto-backfill",
    }
    continuation_seen = False
    for attempt in range(1, max_attempts + 1):
        retryable = False
        server_wait = 0
        stop_run = False
        retry_at = None
        records = []
        seen = set()
        query = {"date": target_date}
        try:
            for _ in range(MAX_PAGES):
                if cooldown is not None and cooldown.active():
                    return {
                        "ok": False,
                        "records": [],
                        "attempt": attempt,
                        "reason": "COOLDOWN_ACTIVE",
                        "error": {"partial": continuation_seen},
                        "retry_history": history,
                        "stop_run": True,
                        "retry_at": cooldown.deadline,
                    }
                url = "https://api.jquants.com/v2/fins/summary?" + urlencode(query)
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = json.load(response)
                records.extend(extract_records(payload))
                if "pagination_key" not in payload:
                    return {
                        "ok": True,
                        "records": records,
                        "attempt": attempt,
                        "reason": "OK",
                        "retry_history": history,
                        "error": None,
                    }
                key = payload["pagination_key"]
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError("invalid continuation")
                continuation_seen = True
                seen.add(key)
                query["pagination_key"] = key
            raise ValueError("page limit exceeded")
        except urllib.error.HTTPError as exc:
            reason = "HTTP_ERROR"
            error = {"type": "HTTPError", "code": exc.code}
            retryable = exc.code in RETRYABLE_HTTP
            timestamp = time.time()
            server_wait = retry_after_seconds(
                exc.headers.get("Retry-After") if exc.headers else None, timestamp
            )
            if server_wait:
                retry_at = (
                    "manual" if math.isinf(server_wait) else math.ceil(timestamp + server_wait)
                )
            if retry_at is not None and cooldown is not None:
                try:
                    retry_at = cooldown.extend(retry_at)
                except OSError:
                    exc.close()
                    raise
                if server_wait and retry_at != "manual":
                    server_wait = max(server_wait, retry_at - timestamp)
            stop_run = retry_at is not None
            if continuation_seen:
                reason = "INCOMPLETE_PAGE_FETCH"
            elif exc.code == 400:
                try:
                    body = exc.read(65536).decode(errors="replace")
                except (OSError, http.client.HTTPException):
                    body = ""
                start, end = parse_subscription_window(body)
                if start and end:
                    reason = "OUT_OF_SUBSCRIPTION_DATE_RANGE"
                    error.update(subscription_start=start, subscription_end=end)
            elif exc.code == 403:
                reason = "PLAN_NOT_AVAILABLE"
            exc.close()
        except ValueError:
            reason = "INVALID_RESPONSE"
            error = {"type": "InvalidResponse"}
        except (OSError, http.client.HTTPException) as exc:
            cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            retryable = isinstance(
                cause, (TimeoutError, ConnectionError, socket.gaierror, http.client.IncompleteRead)
            )
            reason = "NETWORK_OR_DNS_RETRY_EXHAUSTED" if retryable else "NETWORK_ERROR"
            error = {
                "type": type(cause).__name__ if isinstance(cause, OSError) else type(exc).__name__
            }
        if retryable:
            delay = max(min(2 ** (attempt - 1), 16), server_wait)
            exhausted = attempt == max_attempts
            over_budget = delay > MAX_RETRY_WAIT - waited
            history.append(
                {
                    "attempt": attempt,
                    "reason": error["type"],
                    "http_status": error.get("code"),
                    "wait_seconds": 0 if exhausted or over_budget else delay,
                    "partial": continuation_seen,
                }
            )
            if not exhausted and not over_budget:
                time.sleep(delay)
                waited += delay
                continue
            if error.get("code") == 429 and retry_at is None:
                retry_at = math.ceil(timestamp + RATE_LIMIT_FALLBACK_SECONDS)
                if cooldown is not None:
                    retry_at = cooldown.extend(retry_at)
            stop_run = error.get("code") == 429 or bool(server_wait)
            error["attempt_limit_reached"] = exhausted
            error["wait_budget_exceeded"] = over_budget
        if continuation_seen:
            error["partial"] = True
        return {
            "retry_history": history,
            "stop_run": stop_run,
            "retry_at": retry_at,
            "ok": False,
            "records": [],
            "attempt": attempt,
            "reason": reason,
            "error": error,
        }
    raise ValueError("max_attempts must be positive")


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        yield staging
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def get_latest_disc_date(raw_path: Path):
    if not raw_path.exists():
        return None
    try:
        df = pd.read_csv(raw_path, dtype=str)
    except Exception:
        return None
    if len(df) == 0 or "DiscDate" not in df.columns:
        return None

    s = df["DiscDate"].dropna().astype(str)
    s = s[s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)]
    if len(s) == 0:
        return None
    return s.max()


RESTRICTION_REASONS = {"OUT_OF_SUBSCRIPTION_DATE_RANGE", "PLAN_NOT_AVAILABLE"}


def recovery_queue(state):
    # Never copy legacy HTTP bodies or request details into a new state or log.
    queue = {}
    for day, info in state.get("failed_dates_carryover", {}).items():
        reason = info.get("reason") or info.get("type")
        queue[day] = {"reason": reason if reason in RESTRICTION_REASONS else "RETRY_PENDING"}
    return queue


def eligible_through(now):
    raw = os.getenv("JQUANTS_FIN_SUMMARY_LAG_DAYS", "2")
    if not re.fullmatch(r"[0-9]{1,3}", raw) or not 1 <= int(raw) <= 365:
        raise ValueError("financial lag must be 1 to 365 calendar days")
    if now.tzinfo is None:
        raise ValueError("an aware acquisition timestamp is required")
    return now.astimezone(JST).date() - timedelta(days=int(raw))


def build_target_dates(state, *, resume_restricted_date=None, cutoff=None):
    upper = eligible_through(datetime.now(JST)) if cutoff is None else cutoff
    queue = recovery_queue(state)
    restricted = {day for day, info in queue.items() if info["reason"] in RESTRICTION_REASONS}
    pending = [day for day in queue if day not in restricted]
    if resume_restricted_date is not None:
        if resume_restricted_date not in restricted:
            raise ValueError("requested date is not a restricted unresolved date")
        pending.insert(0, resume_restricted_date)
    last_successful_query_date = state.get("last_successful_query_date")

    start = (
        date.fromisoformat(last_successful_query_date) + timedelta(days=1)
        if last_successful_query_date
        else date(2024, 4, 5)
    )

    incremental = []
    d = start
    while d <= upper:
        if d.isoformat() not in restricted:
            incremental.append(d.isoformat())
        d += timedelta(days=1)

    seen = set()
    result = []
    for d in pending + incremental:
        if d <= upper.isoformat() and d not in seen:
            seen.add(d)
            result.append(d)

    return result


def main(*, resume_restricted_date=None, now=None):
    started = now if now is not None else datetime.now(JST)
    load_env_file(PROJECT_DIR / ".env")

    cutoff = eligible_through(started)
    api_key = os.getenv("JQUANTS_API_KEY")
    if not api_key:
        raise SystemExit("JQUANTS_API_KEY: MISSING")

    if not UNIVERSE_FILE.exists():
        raise SystemExit(f"universe file not found: {UNIVERSE_FILE}")

    store, store_type = choose_store_dir()
    with fs.store_lock(store):
        if (
            store_type == "external"
            and LOCAL_STORE.is_dir()
            and store.resolve() != LOCAL_STORE.resolve()
            and fs.current(store) is None
            and not any((store / n).exists() for n in fs.FILES)
        ):
            with fs.snapshot(LOCAL_STORE) as seed:
                source = fs.prepare(store, seed)
        else:
            source = fs.prepare(store, store)
        with fs.staging_copy(store, source) as staging:
            state = update(
                store, store_type, staging, api_key, resume_restricted_date, started, cutoff
            )
            fs.publish(store, staging)
        try:
            with (store / RUN_LOG_NAME).open("a") as stream:
                stream.write(json.dumps(state, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise OSError("financial generation published; run log append failed") from exc

    print("\n== done ==")
    for key in (
        "store_type",
        "store_dir",
        "rows_added_last_run_before_dedup",
        "rows_saved_total",
        "unique_tickers_saved",
        "coverage_missing_count",
        "latest_disc_date_saved",
        "failed_dates_count_last_run",
        "failed_dates_carryover_count",
        "skipped_dates_count_last_run",
    ):
        print(f"{key}:", state[key])
    print("state:", store / STATE_NAME)


def reconcile_disclosures(df, legacy_pending):
    """Only collapse identical disclosures. Keep evidence for outstanding replays."""
    keys = [c for c in ("DiscNo", "Code", "DiscDate", "DocType") if c in df.columns]
    identity = df[keys].astype("string").fillna("")
    repeated = identity.duplicated(keep=False)
    if not repeated.any():
        return df
    # Existing CSV fields are text. Compare incoming values in that representation.
    # query_date is request provenance, not part of the disclosure.
    payloads = df.loc[repeated].drop(columns="query_date").astype("string").fillna("")
    if payloads.drop_duplicates().duplicated(keys).any():
        raise ValueError(
            "conflicting financial rows for the same disclosure; "
            "compare the prior snapshot and a separate replay before retrying"
        )
    keep = ~identity.duplicated() | df["query_date"].isin(legacy_pending)
    return df.loc[keep]


def update(store, store_type, staging, api_key, resume_restricted_date, started, cutoff):
    raw_out = staging / RAW_NAME
    coverage_out = staging / COVERAGE_NAME
    state_out = staging / STATE_NAME

    universe = pd.read_csv(UNIVERSE_FILE, dtype=str)
    universe["ticker"] = universe["ticker"].astype(str)
    usable = set(universe["ticker"])

    existing = (
        pd.read_csv(raw_out, dtype=str, keep_default_na=False)
        if raw_out.exists()
        else pd.DataFrame()
    )
    previous = json.loads(state_out.read_text()) if state_out.exists() else {}
    if not existing.empty and not state_out.exists():
        # A raw row identifies a request to replay, not a completed page sequence.
        if "query_date" not in existing or existing["query_date"].isna().any():
            raise ValueError(
                "missing legacy query_date; restore matching state or rebuild separately"
            )
        previous["failed_dates_carryover"] = {
            fs.iso_day(day): {"reason": "RETRY_PENDING"}
            for day in sorted(set(existing["query_date"]))
        }
        previous["legacy_raw_pending_dates"] = list(previous["failed_dates_carryover"])
    checkpoint = previous.get("last_successful_query_date")
    candidates = build_target_dates(
        previous, resume_restricted_date=resume_restricted_date, cutoff=cutoff
    )

    try:
        max_dates_per_run = int(os.getenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "20"))
    except ValueError:
        raise ValueError("invalid financial date limit") from None
    if max_dates_per_run < 0:
        raise ValueError("negative financial date limit")
    target_dates = candidates[:max_dates_per_run]

    cooldown = StoreCooldown(store, previous.get("retry_not_before_epoch"))
    retry_at = cooldown.deadline
    if cooldown.active():
        target_dates = []
    else:
        retry_at = None

    all_rows = []
    failed_dates = {}
    skipped_dates = {}
    empty_dates = []
    run_results = {}
    subscription_start = None
    subscription_end = None

    print("store:", store)
    print("store_type:", store_type)
    print("target_dates:", target_dates)

    for target_date in target_dates:
        print("fetch", target_date)

        result = fetch_one_date(target_date, api_key, max_attempts=3, cooldown=cooldown)
        run_results[target_date] = {
            "ok": result["ok"],
            "attempt": result["attempt"],
            "reason": result["reason"],
            "raw_count": len(result["records"]),
            "retry_history": result.get("retry_history", []),
            "error": result["error"],
        }

        if not result["ok"]:
            err = result["error"] or {}
            reason = result["reason"]

            if result.get("stop_run"):
                retry_at = result["retry_at"]

            if reason == "OUT_OF_SUBSCRIPTION_DATE_RANGE":
                subscription_start = err.get("subscription_start")
                subscription_end = err.get("subscription_end")
                skipped_dates[target_date] = {
                    "reason": reason,
                    "detail": err,
                }
                print("  skipped:", reason, subscription_start, subscription_end)
                break

            failed_dates[target_date] = {
                "reason": reason,
                "detail": err,
            }
            print("  failed:", reason, err)
            if result.get("stop_run"):
                break
            time.sleep(20)
            continue

        records = result["records"]

        if not records:
            empty_dates.append(target_date)
            print("  records: 0")
            time.sleep(20)
            continue

        usable_added = 0
        for r in records:
            r = dict(r)
            r["query_date"] = target_date
            r["ticker"] = normalize_code_to_ticker(r["Code"])
            if r["ticker"] in usable:
                all_rows.append(r)
                usable_added += 1

        print("  raw_records:", len(records), "usable_added:", usable_added)
        time.sleep(20)

    new_df = pd.DataFrame(all_rows, dtype=object)

    if raw_out.exists():
        df = pd.concat([existing, new_df], ignore_index=True)
    else:
        df = new_df

    successful_query_dates = [d for d, result in run_results.items() if result["ok"]]
    legacy_before = set(previous.get("legacy_raw_pending_dates", []))
    legacy_pending = legacy_before - set(successful_query_dates)
    # The final replay can also be an empty day. Release its duplicate evidence.
    if not new_df.empty or legacy_pending != legacy_before:
        df = reconcile_disclosures(df, legacy_pending)

    got = set(df["ticker"].astype(str)) if len(df) and "ticker" in df.columns else set()
    if successful_query_dates:
        if not new_df.empty or len(df) != len(existing):
            with atomic_output(raw_out) as path:
                df.to_csv(path, index=False)
        coverage = universe.copy()
        coverage["has_any_financial_summary"] = coverage["ticker"].isin(got)
        with atomic_output(coverage_out) as path:
            coverage.to_csv(path, index=False)

    # Unattempted dates survive the run limit and early termination. Clear an
    # entry only after the complete day's required CSV writes have succeeded.
    failed_dates_carryover = recovery_queue(previous)
    failed_dates_carryover.update(failed_dates)
    failed_dates_carryover.update(skipped_dates)
    for day in successful_query_dates:
        failed_dates_carryover.pop(day, None)

    new_checkpoint = max(filter(None, [checkpoint, *successful_query_dates]), default=None)
    # A queued legacy date may jump ahead of incremental days outside this run's limit.
    for day in candidates:
        if new_checkpoint and day <= new_checkpoint and day not in run_results:
            failed_dates_carryover.setdefault(day, {"reason": "RETRY_PENDING"})

    state = {
        "endpoint": "/v2/fins/summary",
        "query_mode": "date",
        "run_started_at_jst": started.astimezone(JST).isoformat(),
        "eligible_through_jst": cutoff.isoformat(),
        "dates_after_cutoff_reason": "ACQUISITION_LAG",
        "retry_not_before_epoch": retry_at,
        "last_run_at_jst": datetime.now(JST).isoformat(),
        "store_type": store_type,
        "store_dir": str(store),
        "target_dates_last_run": target_dates,
        "successful_query_dates_last_run": successful_query_dates,
        "last_successful_query_date": new_checkpoint,
        "rows_added_last_run_before_dedup": int(len(new_df)),
        "rows_saved_total": int(len(df)),
        "unique_tickers_saved": int(len(got)),
        "coverage_missing_count": fs.coverage_missing_count(coverage_out, got),
        "latest_disc_date_saved": get_latest_disc_date(raw_out),
        "failed_dates_last_run": failed_dates,
        "failed_dates_count_last_run": int(len(failed_dates)),
        "failed_dates_carryover": failed_dates_carryover,
        "failed_dates_carryover_count": int(len(failed_dates_carryover)),
        "skipped_dates_last_run": skipped_dates,
        "skipped_dates_count_last_run": int(len(skipped_dates)),
        "empty_dates_last_run": empty_dates,
        "run_results": run_results,
        "subscription_start_detected": subscription_start,
        "subscription_end_detected": subscription_end,
        "output": str(store / RAW_NAME),
        "coverage_output": str(store / COVERAGE_NAME),
        "api_key_status": "PRESENT",
        "secret_included": False,
        "note": (
            "Only raw J-Quants fields are saved. "
            "No PER/PBR/ROE/margins/growth/yield are calculated."
        ),
    }

    if legacy_pending:
        state["legacy_raw_pending_dates"] = sorted(legacy_pending)

    with atomic_output(state_out) as path:
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2))

    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-restricted-date",
        metavar="YYYY-MM-DD",
        help="Retry one restricted unresolved date first, for this invocation only.",
    )
    main(resume_restricted_date=parser.parse_args().resume_restricted_date)
