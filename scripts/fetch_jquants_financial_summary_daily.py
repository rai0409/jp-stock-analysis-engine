import argparse
import http.client
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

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
RAW_NAME = "financial_summary_raw.csv"
COVERAGE_NAME = "financial_summary_coverage.csv"
STATE_NAME = "financial_summary_auto_state.json"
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
        test = path / ".write_test"
        test.write_text("ok")
        test.unlink()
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
        if is_writable_dir(p):
            return p, "external"

    LOCAL_STORE.mkdir(parents=True, exist_ok=True)
    return LOCAL_STORE, "local"


def ensure_external_has_existing_data(store: Path, store_type: str) -> None:
    if store_type != "external":
        return

    for name in [RAW_NAME, COVERAGE_NAME]:
        src = LOCAL_STORE / name
        dst = store / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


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


def fetch_one_date(target_date: str, api_key: str, max_attempts: int = 3):
    headers = {
        "x-api-key": api_key,
        "User-Agent": "jp-stock-analysis-engine-fin-summary-auto-backfill",
    }
    continuation_seen = False
    for attempt in range(1, max_attempts + 1):
        records = []
        seen = set()
        query = {"date": target_date}
        try:
            for _ in range(MAX_PAGES):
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
        except ValueError:
            reason = "INVALID_RESPONSE"
            error = {"type": "InvalidResponse"}
        except (OSError, http.client.HTTPException) as exc:
            if attempt < max_attempts:
                time.sleep(30 * attempt)
                continue
            reason = "NETWORK_OR_DNS_RETRY_EXHAUSTED"
            error = {"type": type(exc).__name__}
        return {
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


def build_target_dates(raw_path: Path, state_path: Path, *, resume_restricted_date=None):
    today = datetime.now(JST).date()
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    queue = recovery_queue(state)
    restricted = {day for day, info in queue.items() if info["reason"] in RESTRICTION_REASONS}
    pending = [day for day in queue if day not in restricted]
    if resume_restricted_date is not None:
        if resume_restricted_date not in restricted:
            raise ValueError("requested date is not a restricted unresolved date")
        pending.insert(0, resume_restricted_date)
    last_successful_query_date = state.get("last_successful_query_date")

    # Once a checkpoint exists, a CSV written before a failed state update
    # must not advance the next run. Legacy stores may have only the CSV.
    if not state_path.exists():
        last_successful_query_date = get_latest_disc_date(raw_path)
    start = (
        date.fromisoformat(last_successful_query_date) + timedelta(days=1)
        if last_successful_query_date
        else date(2024, 4, 5)
    )

    incremental = []
    d = start
    while d <= today:
        if d.isoformat() not in restricted:
            incremental.append(d.isoformat())
        d += timedelta(days=1)

    seen = set()
    result = []
    for d in pending + incremental:
        if d not in seen:
            seen.add(d)
            result.append(d)

    return result


def main(*, resume_restricted_date=None):
    load_env_file(PROJECT_DIR / ".env")

    api_key = os.getenv("JQUANTS_API_KEY")
    if not api_key:
        raise SystemExit("JQUANTS_API_KEY: MISSING")

    if not UNIVERSE_FILE.exists():
        raise SystemExit(f"universe file not found: {UNIVERSE_FILE}")

    store, store_type = choose_store_dir()
    ensure_external_has_existing_data(store, store_type)

    raw_out = store / RAW_NAME
    coverage_out = store / COVERAGE_NAME
    state_out = store / STATE_NAME
    run_log_out = store / RUN_LOG_NAME

    universe = pd.read_csv(UNIVERSE_FILE, dtype=str)
    universe["ticker"] = universe["ticker"].astype(str)
    usable = set(universe["ticker"])

    previous = json.loads(state_out.read_text()) if state_out.exists() else {}
    checkpoint = previous.get("last_successful_query_date")
    if not state_out.exists():
        checkpoint = get_latest_disc_date(raw_out)
    target_dates = build_target_dates(
        raw_out, state_out, resume_restricted_date=resume_restricted_date
    )

    max_dates_per_run = int(os.getenv("JQUANTS_FIN_SUMMARY_MAX_DATES_PER_RUN", "20"))
    target_dates = target_dates[:max_dates_per_run]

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

        result = fetch_one_date(target_date, api_key, max_attempts=3)
        run_results[target_date] = {
            "ok": result["ok"],
            "attempt": result["attempt"],
            "reason": result["reason"],
            "raw_count": len(result["records"]),
            "error": result["error"],
        }

        if not result["ok"]:
            err = result["error"] or {}
            reason = result["reason"]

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

    new_df = pd.DataFrame(all_rows)

    if raw_out.exists():
        old_df = pd.read_csv(raw_out, dtype=str)
        df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        df = new_df

    successful_query_dates = [d for d, result in run_results.items() if result["ok"]]
    if not new_df.empty:
        keys = [c for c in ["DiscNo", "Code", "DiscDate", "DocType"] if c in df.columns]
        if keys:
            df = df.drop_duplicates(keys)

    got = set(df["ticker"].astype(str)) if len(df) and "ticker" in df.columns else set()
    if successful_query_dates:
        # Bootstrap the pre-run cursor before publishing new rows to a legacy store.
        if not state_out.exists() and not new_df.empty:
            with atomic_output(state_out) as path:
                path.write_text(json.dumps({"last_successful_query_date": checkpoint}))
        if not new_df.empty:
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

    state = {
        "endpoint": "/v2/fins/summary",
        "query_mode": "date",
        "last_run_at_jst": datetime.now(JST).isoformat(),
        "store_type": store_type,
        "store_dir": str(store),
        "target_dates_last_run": target_dates,
        "successful_query_dates_last_run": successful_query_dates,
        "last_successful_query_date": max(
            filter(None, [checkpoint, *successful_query_dates]), default=None
        ),
        "rows_added_last_run_before_dedup": int(len(new_df)),
        "rows_saved_total": int(len(df)),
        "unique_tickers_saved": int(len(got)),
        "coverage_missing_count": int(len(usable - got)),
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
        "output": str(raw_out),
        "coverage_output": str(coverage_out),
        "api_key_status": "PRESENT",
        "secret_included": False,
        "note": (
            "Only raw J-Quants fields are saved. "
            "No PER/PBR/ROE/margins/growth/yield are calculated."
        ),
    }

    with atomic_output(state_out) as path:
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2))

    with run_log_out.open("a") as f:
        f.write(json.dumps(state, ensure_ascii=False) + "\n")

    print("\n== done ==")
    print("store_type:", store_type)
    print("store_dir:", store)
    print("rows_added_last_run_before_dedup:", len(new_df))
    print("rows_saved_total:", len(df))
    print("unique_tickers_saved:", len(got))
    print("coverage_missing_count:", len(usable - got))
    print("latest_disc_date_saved:", state["latest_disc_date_saved"])
    print("failed_dates_count_last_run:", len(failed_dates))
    print("failed_dates_carryover_count:", len(failed_dates_carryover))
    print("skipped_dates_count_last_run:", len(skipped_dates))
    print("state:", state_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume-restricted-date",
        metavar="YYYY-MM-DD",
        help="Retry one restricted unresolved date first, for this invocation only.",
    )
    main(resume_restricted_date=parser.parse_args().resume_restricted_date)
