"""Immutable financial CSV snapshots on a cooperative local POSIX filesystem."""

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

RAW = "financial_summary_raw.csv"
COVERAGE = "financial_summary_coverage.csv"
STATE = "financial_summary_auto_state.json"
FILES = (RAW, COVERAGE, STATE)
CURRENT = ".financial-current"
MANIFEST = "manifest.json"


@contextmanager
def store_lock(store: Path, *, shared: bool = False) -> Iterator[None]:
    import fcntl

    fd = os.open(store, os.O_RDONLY | os.O_DIRECTORY)
    try:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(directory: Path) -> dict[str, str]:
    return {name: digest(directory / name) for name in FILES if (directory / name).exists()}


def current(store: Path) -> Path | None:
    """Resolve the pointer once. Only legacy access needs a reader lock."""
    pointer = store / CURRENT
    if not pointer.is_symlink():
        if pointer.exists() or any((store / n).is_symlink() for n in FILES):
            raise ValueError("invalid financial store pointer")
        return None
    target = os.readlink(pointer)
    if not re.fullmatch(r"\.financial-gen-[a-f0-9]{32}", target):
        raise ValueError("invalid financial generation")
    directory = store / target
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid financial generation directory")
    manifest = json.loads((directory / MANIFEST).read_text())
    if manifest != {"generation": target, "files": inventory(directory)}:
        raise ValueError("financial snapshot checksum mismatch")
    return directory


@contextmanager
def snapshot(store: Path) -> Iterator[Path]:
    directory = current(store)
    if directory is None:
        with store_lock(store, shared=True):
            yield current(store) or store
    else:
        yield directory


def iso_day(value: str) -> str:
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("invalid financial store date")
    return value


def coverage_missing_count(coverage: Path, tickers: set[str]) -> int | None:
    missing = set()
    if not coverage.exists():
        return None

    with coverage.open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"ticker", "has_any_financial_summary"} <= set(reader.fieldnames or ()):
            raise ValueError("invalid financial coverage schema")
        for row in reader:
            if row["ticker"] not in tickers:
                missing.add(row["ticker"])
            expected = str(row["ticker"] in tickers)
            if row["has_any_financial_summary"] != expected:
                raise ValueError("coverage disagrees with financial raw")
    return len(missing)


def validate(directory: Path) -> None:
    raw, coverage, state = (directory / n for n in FILES)
    tickers = set()
    rows = 0
    latest = None
    query_days = set()
    if raw.exists():
        with raw.open(newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not {"DiscDate", "Code", "ticker"} <= set(reader.fieldnames or ()):
                raise ValueError("invalid financial raw schema")
            for row in reader:
                day = iso_day(row["DiscDate"])
                code = row["Code"].strip().upper()
                ticker = code[:-1] if len(code) == 5 and code.endswith("0") else code
                if not re.fullmatch(r"[0-9][0-9A-Z]{3}", ticker) or ticker != row["ticker"]:
                    raise ValueError("invalid financial raw ticker")
                tickers.add(ticker)
                latest = max(latest or day, day)
                if row.get("query_date"):
                    query_days.add(iso_day(row["query_date"]))
                elif not state.exists():
                    raise ValueError(
                        "legacy raw has no query_date; restore matching state from backup "
                        "or rebuild in a separate store"
                    )
                rows += 1
    missing_count = coverage_missing_count(coverage, tickers)
    if state.exists():
        obj = json.loads(state.read_text())
        if not isinstance(obj, dict) or not {
            "last_successful_query_date",
            "failed_dates_carryover",
        }.intersection(obj):
            raise ValueError("invalid financial state")
        point = obj.get("last_successful_query_date")
        if point is not None:
            iso_day(point)
        queue = obj.get("failed_dates_carryover", {})
        if not isinstance(queue, dict):
            raise ValueError("invalid failed dates")
        for day, info in queue.items():
            iso_day(day)
            if not isinstance(info, dict) or not (info.get("reason") or info.get("type")):
                raise ValueError("invalid failed date entry")
        imported = obj.get("legacy_raw_pending_dates", [])
        if not isinstance(imported, list) or not set(imported) <= query_days.intersection(queue):
            raise ValueError("invalid legacy raw replay dates")
        if any(not point or day > point for day in query_days.difference(imported)):
            raise ValueError(
                "financial raw ahead of checkpoint without legacy replay evidence; "
                "restore matching state or rebuild in a separate store"
            )
        for key, expected in (
            ("rows_saved_total", rows),
            ("unique_tickers_saved", len(tickers)),
            ("latest_disc_date_saved", latest),
            ("failed_dates_carryover_count", len(queue)),
        ):
            if key in obj and obj[key] != expected:
                raise ValueError(f"financial state mismatch: {key}")
        successes = obj.get("successful_query_dates_last_run", [])
        if not isinstance(successes, list) or any(
            not point or iso_day(day) > point or day in queue for day in successes
        ):
            raise ValueError("inconsistent successful financial dates")
        if successes and missing_count is None:
            raise ValueError("missing financial coverage")
        if "successful_query_dates_last_run" in obj and "coverage_missing_count" not in obj:
            raise ValueError("missing financial coverage count in state")
        if "coverage_missing_count" in obj:
            count = obj["coverage_missing_count"]
            if count != missing_count or (count is not None and type(count) is not int):
                raise ValueError(
                    "financial coverage count disagrees with state; "
                    "restore matching files or rebuild in a separate store"
                )


def publish(store: Path, staging: Path) -> Path:
    validate(staging)
    name = ".financial-gen-" + uuid.uuid4().hex
    (staging / MANIFEST).write_text(json.dumps({"generation": name, "files": inventory(staging)}))
    for path in staging.iterdir():
        sync(path)
    sync(staging)
    directory = store / name
    staging.rename(directory)
    sync(store)
    with tempfile.TemporaryDirectory(prefix=".financial-link-", dir=store) as tmp:
        pointer = Path(tmp) / "pointer"
        pointer.symlink_to(name)
        pointer.replace(store / CURRENT)
        try:
            sync(store)
        except OSError as exc:
            raise OSError("financial generation published; directory fsync failed") from exc
    return directory


@contextmanager
def staging_copy(store: Path, source: Path) -> Iterator[Path]:
    staging = Path(tempfile.mkdtemp(prefix=".financial-stage-", dir=store))
    try:
        for name in FILES:
            if (source / name).exists():
                shutil.copy2(source / name, staging / name)
        yield staging
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare(store: Path, seed: Path) -> Path:
    """Under exclusive lock, finish any interrupted legacy alias installation."""
    sync(store.parent)
    directory = current(store)
    if directory is None:
        source = store if any((store / n).exists() for n in FILES) else seed
        with staging_copy(store, source) as staging:
            directory = publish(store, staging)
    with tempfile.TemporaryDirectory(prefix=".financial-link-", dir=store) as tmp:
        for name in FILES:
            alias = store / name
            target = Path(CURRENT) / name
            if alias.is_symlink() and alias.readlink() == target:
                continue
            if alias.is_symlink() or (
                alias.exists()
                and (not (directory / name).exists() or digest(alias) != digest(directory / name))
            ):
                raise ValueError(f"unexpected financial store file: {name}")
            link = Path(tmp) / name
            link.symlink_to(target)
            link.replace(alias)
    sync(store)
    return directory
