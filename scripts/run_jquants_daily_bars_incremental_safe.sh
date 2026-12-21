#!/usr/bin/env bash
set -u

PROJECT_DIR="${PROJECT_DIR:-/home/rai/projects/jp-stock-analysis-engine}"
STORE_DIR="${STORE_DIR:-$PROJECT_DIR/data/jquants_price_store}"
UNIVERSE_FILE="${UNIVERSE_FILE:-$STORE_DIR/topix1000_usable_tickers.csv}"
CACHE_DIR="${CACHE_DIR:-$PROJECT_DIR/.cache/jquants}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"
FETCH_BIN="${FETCH_BIN:-$PROJECT_DIR/.venv/bin/fetch-jquants-daily-bars-incremental}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
SAFE_STATE_FILE="${SAFE_STATE_FILE:-$STORE_DIR/daily_bars_safe_state.json}"
PRICE_FILE="${PRICE_FILE:-$STORE_DIR/prices_daily_bars.csv}"
TODAY="${JQUANTS_DAILY_BARS_SAFE_TODAY:-$(date +%F)}"
PROBE_TTL_HOURS="${JQUANTS_DAILY_BARS_SAFE_PROBE_TTL_HOURS:-20}"
FORCE_CURRENT_WINDOW=0

if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "$PROJECT_DIR/.env"
  set +a
fi

for arg in "$@"; do
  case "$arg" in
    --force-current-window)
      FORCE_CURRENT_WINDOW=1
      ;;
    *)
      echo "unexpected argument: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$LOG_DIR"

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

if [[ ! -x "$FETCH_BIN" ]]; then
  log "daily_bars_safe status=error reason=missing_fetch_cli path=$FETCH_BIN" >&2
  exit 2
fi
if [[ ! -f "$UNIVERSE_FILE" ]]; then
  log "daily_bars_safe status=error reason=missing_universe_file path=$UNIVERSE_FILE" >&2
  exit 2
fi
if [[ ! -f "$PRICE_FILE" ]]; then
  log "daily_bars_safe status=error reason=missing_price_file path=$PRICE_FILE" >&2
  exit 2
fi

exec 9>>"$STORE_DIR/.price-wrapper.lock" || exit 2
if ! flock -n 9; then
  log "daily_bars_safe status=error reason=wrapper_busy" >&2
  exit 2
fi

if ! window_json="$("$PYTHON_BIN" - "$PRICE_FILE" "$TODAY" "$FORCE_CURRENT_WINDOW" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" "$CACHE_DIR" "$STORE_DIR" "$SAFE_STATE_FILE" "$PROBE_TTL_HOURS" <<'PY'
import csv
import json
import sys
from datetime import date, timedelta

price_file, today_text, force_text, script_dir, cache_dir = sys.argv[1:6]
today = date.fromisoformat(today_text)
force = force_text == "1"
date_max = None
try:
    from pathlib import Path
    from jp_stock_analysis.data.price_transaction import BARS, price_snapshot
    with price_snapshot(Path(sys.argv[6]), BARS) as snapshot:
        state_path = snapshot / BARS[1]
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        pending = {d for d in state.get("failed_dates", {}) if date.fromisoformat(d) <= today}
        price_path = Path(price_file)
        canonical = Path(sys.argv[6]) / BARS[0]
        if price_path.parent.resolve() == canonical.parent.resolve() and price_path.name == canonical.name:
            price_path = snapshot / BARS[0]
        with open(price_path, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if "date" not in (reader.fieldnames or []):
                raise SystemExit("missing date column")
            for row in reader:
                raw = (row.get("date") or "").strip()
                if not raw:
                    continue
                day = date.fromisoformat(raw)
                date_max = day if date_max is None or day > date_max else date_max
except Exception as exc:
    print(json.dumps({"status": "error", "reason": f"invalid_price_csv: {exc}"}))
    raise SystemExit(0)

known_trading_empty = {d for d in state.get("pending_empty_dates", []) if d <= today_text}
pending.update(known_trading_empty)
empty = set(state.get("empty_dates", []))
outside = set(state.get("no_universe_rows", []))
evidence = [date.fromisoformat(d) for d in pending | empty | outside if date.fromisoformat(d) <= today]
anchor = date_max
if anchor is None and not force and evidence:
    anchor = min(evidence) - timedelta(days=1)
if anchor is None:
    print(json.dumps({"status": "error", "reason": "empty_price_csv"}))
    raise SystemExit(0)

expected = False
if force:
    start = today - timedelta(days=1)
    end = today
    calendar_status = "fetch"
else:
    try:
        sys.path.insert(0, script_dir)
        from jquants_trading_calendar import load_calendar, next_trading_day
        days = load_calendar(cache_dir)
        pending.update(d for d in empty if d <= today_text and days.get(date.fromisoformat(d)) in ("1", "2"))
        if pending or outside:
            from jquants_daily_retry import choose
            calendar_status, start = choose(pending, anchor, today, cache_dir, sys.argv[6],
                                            sys.argv[7], float(sys.argv[8]), days=days, completed=outside)
        else:
            calendar_status, start = next_trading_day(anchor, today, cache_dir, days=days)
        expected = days.get(start) in ("1", "2") or start.isoformat() in known_trading_empty
        end = start
    except Exception:
        print(json.dumps({"status": "error", "reason": "calendar_unavailable_or_invalid"}))
        raise SystemExit(0)

if calendar_status == "coverage_wait":
    print(json.dumps({"status": "calendar_coverage_wait", "date_max": date_max.isoformat() if date_max else "",
                      "start": start.isoformat(), "end": end.isoformat()}))
elif calendar_status == "no_candidate" or start > today:
    print(json.dumps({
        "status": "no_candidate",
        "date_max": date_max.isoformat() if date_max else "",
        "today": today.isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
    }))
else:
    print(json.dumps({
        "status": "fetch",
        "date_max": date_max.isoformat() if date_max else "",
        "today": today.isoformat(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "force_current_window": force,
        "expected": expected,
    }))
PY
)"; then
  log "daily_bars_safe status=error reason=window_calculation_failed" >&2
  exit 2
fi

window_status="$("$PYTHON_BIN" - "$window_json" <<'PY'
import json, sys
print(json.loads(sys.argv[1])["status"])
PY
)"

if [[ "$window_status" == "error" ]]; then
  reason="$("$PYTHON_BIN" - "$window_json" <<'PY'
import json, sys
print(json.loads(sys.argv[1])["reason"])
PY
)"
  log "daily_bars_safe status=error reason=\"$reason\"" >&2
  exit 2
fi

if [[ "$window_status" == "no_candidate" ]]; then
  log "daily_bars_safe status=no_candidate payload=$window_json"
  exit 0
fi

start_date="$("$PYTHON_BIN" - "$window_json" <<'PY'
import json, sys
print(json.loads(sys.argv[1])["start"])
PY
)"
end_date="$("$PYTHON_BIN" - "$window_json" <<'PY'
import json, sys
print(json.loads(sys.argv[1])["end"])
PY
)"
date_max="$("$PYTHON_BIN" - "$window_json" <<'PY'
import json, sys
print(json.loads(sys.argv[1])["date_max"])
PY
)"

if [[ "$FORCE_CURRENT_WINDOW" != "1" ]]; then
  ttl_status="$("$PYTHON_BIN" - "$SAFE_STATE_FILE" "$start_date" "$date_max" "$PROBE_TTL_HOURS" <<'PY'
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

path = Path(sys.argv[1])
candidate = sys.argv[2]
date_max = sys.argv[3]
ttl_hours = float(sys.argv[4])
if not path.exists():
    print("probe")
    raise SystemExit
try:
    state = json.loads(path.read_text(encoding="utf-8"))
    generated = datetime.fromisoformat(state.get("generated_at", "").replace("Z", "+00:00"))
except Exception:
    print("probe")
    raise SystemExit
if (
    state.get("status") == "coverage_wait"
    and state.get("candidate_start_date") == candidate
    and state.get("date_max") == date_max
    and datetime.now(timezone.utc) - generated < timedelta(hours=ttl_hours)
):
    print("skip")
else:
    print("probe")
PY
)"
  if [[ "$ttl_status" == "skip" ]]; then
    log "daily_bars_safe status=coverage_wait reason=recent_coverage_wait candidate_start_date=$start_date date_max=$date_max ttl_hours=$PROBE_TTL_HOURS"
    exit 0
  fi
fi

if [[ "$window_status" == "calendar_coverage_wait" ]]; then
  if ! "$PYTHON_BIN" - "$SAFE_STATE_FILE" "$start_date" "$date_max" <<'PYCODE'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
from jp_stock_analysis.data.price_transaction import atomic_file, reject_store_output
target = Path(sys.argv[1])
reject_store_output(target)
if not target.parent.is_dir():
    raise OSError("missing safe state directory")
with atomic_file(target) as temp:
    temp.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "status": "coverage_wait", "candidate_start_date": sys.argv[2],
        "candidate_end_date": sys.argv[2], "date_max": sys.argv[3],
        "note": "J-Quants calendar does not yet cover the next date.",
        "last_cli_output": "",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYCODE
  then
    log "daily_bars_safe status=error reason=safe_state_write_failed" >&2
    exit 2
  fi
  log "daily_bars_safe status=coverage_wait reason=calendar_coverage candidate_start_date=$start_date date_max=$date_max"
  exit 0
fi

fetch_options=()
if [[ "$("$PYTHON_BIN" -c 'import json,sys; print(int(json.loads(sys.argv[1]).get("expected", False)))' "$window_json")" == "1" ]]; then
  fetch_options+=(--expect-trading-day)
fi
tmp_output="$(mktemp)"
log "daily_bars_safe status=fetch_start start_date=$start_date end_date=$end_date date_max=$date_max force_current_window=$FORCE_CURRENT_WINDOW"
"$FETCH_BIN" \
  --universe-file "$UNIVERSE_FILE" \
  --store-dir "$STORE_DIR" \
  --start-date "$start_date" \
  --end-date "$end_date" \
  --cache-dir "$CACHE_DIR" \
  --allow-network \
  --sleep-seconds 90 \
  "${fetch_options[@]}" --max-retries 2 >"$tmp_output" 2>&1
rc=$?
cat "$tmp_output"

if [[ "$rc" == "0" ]]; then
  if [[ "$FORCE_CURRENT_WINDOW" != "1" ]] && ! "$PYTHON_BIN" - "$PRICE_FILE" "$start_date" "$STORE_DIR" <<'PYCODE'
import csv, json, sys
from pathlib import Path
from jp_stock_analysis.data.price_transaction import BARS, price_snapshot
with price_snapshot(Path(sys.argv[3]), BARS) as snapshot:
    state_path = snapshot / BARS[1]
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if sys.argv[2] in state.get("no_universe_rows", []):
        raise SystemExit(0)
    path = Path(sys.argv[1])
    if path.name == BARS[0] and path.parent.resolve() == Path(sys.argv[3]).resolve():
        path = snapshot / BARS[0]
    with path.open(encoding="utf-8", newline="") as handle:
        if not any(row.get("date") == sys.argv[2] for row in csv.DictReader(handle)):
            raise SystemExit(1)
PYCODE
  then
    log "daily_bars_safe status=error reason=trading_day_without_price_data date=$start_date" >&2
    rm -f "$tmp_output"
    exit 2
  fi
  if ! "$PYTHON_BIN" - "$SAFE_STATE_FILE" "$start_date" "$end_date" "$date_max" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
path = Path(sys.argv[1])
from jp_stock_analysis.data.price_transaction import atomic_file, reject_store_output
target = Path(sys.argv[1])
reject_store_output(target)
if not target.parent.is_dir():
    raise OSError("missing safe state directory")
with atomic_file(target) as temp:
    temp.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "status": "success",
        "candidate_start_date": sys.argv[2],
        "candidate_end_date": sys.argv[3],
        "date_max": sys.argv[4],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
  then
    log "daily_bars_safe status=error reason=safe_state_write_failed" >&2
    rm -f "$tmp_output"
    exit 2
  fi
  rm -f "$tmp_output"
  exit 0
fi

classification="$("$PYTHON_BIN" - "$STORE_DIR/daily_bars_fetch_state.json" "$tmp_output" "$start_date" "$end_date" <<'PY'
import json
import re
import sys
from pathlib import Path

state_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
text = output_path.read_text(encoding="utf-8", errors="replace")
failed = {}
if state_path.exists():
    try:
        failed = json.loads(state_path.read_text(encoding="utf-8")).get("failed_dates", {}) or {}
    except Exception:
        failed = {}
failed = {d: msg for d, msg in failed.items() if sys.argv[3] <= d <= sys.argv[4]}
reason_text = " ".join(str(v) for v in failed.values()) + " " + text
lower = reason_text.lower()
auth_patterns = ("api key", "unauthorized", "authentication", "forbidden")
coverage_patterns = ("outside plan coverage", "outside your subscription", "date outside",
                     "plan/date-coverage", "subscription covers", "outside the subscription")
if any(p in lower for p in auth_patterns) or re.search(r"\b(?:401|429|5[0-9]{2})\b", lower):
    print("unexpected_failure")
elif failed and any(p in lower for p in coverage_patterns):
    print("coverage_wait")
else:
    print("unexpected_failure")
PY
)"

if [[ "$classification" == "coverage_wait" && "$FORCE_CURRENT_WINDOW" != "1" ]]; then
  if ! "$PYTHON_BIN" - "$SAFE_STATE_FILE" "$start_date" "$end_date" "$date_max" "$tmp_output" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
state_file = Path(sys.argv[1])
output_text = Path(sys.argv[5]).read_text(encoding="utf-8", errors="replace")
from jp_stock_analysis.data.price_transaction import atomic_file, reject_store_output
target = Path(sys.argv[1])
reject_store_output(target)
if not target.parent.is_dir():
    raise OSError("missing safe state directory")
with atomic_file(target) as temp:
    temp.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "status": "coverage_wait",
        "candidate_start_date": sys.argv[2],
        "candidate_end_date": sys.argv[3],
        "date_max": sys.argv[4],
        "note": "J-Quants daily bars coverage appears not to include the next missing date yet.",
        "last_cli_output": output_text[-2000:],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
  then
    log "daily_bars_safe status=error reason=safe_state_write_failed" >&2
    rm -f "$tmp_output"
    exit 2
  fi
  log "daily_bars_safe status=coverage_wait candidate_start_date=$start_date candidate_end_date=$end_date date_max=$date_max exit=0"
  rm -f "$tmp_output"
  exit 0
fi

log "daily_bars_safe status=error reason=unexpected_fetch_failure rc=$rc start_date=$start_date end_date=$end_date" >&2
rm -f "$tmp_output"
exit 2
