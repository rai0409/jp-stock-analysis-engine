"""Immutable daily-price generations. Public aliases resolve through one commit point."""

import json
import os
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from jp_stock_analysis.errors import DataValidationError
from jp_stock_analysis.financial_store import digest, sync

BARS = (
    "prices_daily_bars.csv",
    "daily_bars_fetch_state.json",
    "daily_bars_quality_report.json",
    "daily_bars_field_coverage_report.json",
)
CLOSE = (
    "prices_adjusted_close.csv",
    "fetch_state.json",
    "coverage_report.json",
    "eligibility_report.json",
)


def reject_store_output(path):
    path = Path(path)
    if any(
        p.name in BARS + CLOSE or any(part.startswith(".price-") for part in p.parts)
        for p in (path, path.resolve())
    ):
        raise DataValidationError("reserved price store output; use the incremental writer")


@contextmanager
def atomic_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        sync(temp)
        temp.replace(path)
        sync(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def _prefix(names):
    return ".price-bars" if names == BARS else ".price-close"


@contextmanager
def writer_lock(root, key, *, shared=False):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / (key + ".lock")).open("a+b") as handle:
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield


def _files(directory, names):
    result = {}
    for name in names:
        p = directory / name
        if os.path.lexists(p):
            if p.is_symlink() or not p.is_file():
                raise DataValidationError("invalid price store member")
            result[name] = digest(p)
    return result


def _current(root, names):
    prefix = _prefix(names)
    link = root / (prefix + "-current")
    if not os.path.lexists(link):
        return None
    if not link.is_symlink() or not re.fullmatch(prefix + "-gen-[a-f0-9]{32}", os.readlink(link)):
        raise DataValidationError("invalid price store pointer")
    directory = root / os.readlink(link)
    if directory.is_symlink() or not directory.is_dir():
        raise DataValidationError("invalid price generation")
    if json.loads((directory / "manifest.json").read_text()) != _files(directory, names):
        raise DataValidationError("price generation checksum mismatch")
    return directory


@contextmanager
def price_snapshot(root, names):
    root = Path(root).resolve()
    directory = _current(root, names)
    if directory is None:
        with writer_lock(root, _prefix(names), shared=True):
            yield _current(root, names) or root
    else:
        yield directory


def _copy(source, dest, names):
    for name in names:
        if (source / name).is_file():
            shutil.copyfile(source / name, dest / name)


def _publish(root, stage, names):
    prefix = _prefix(names)
    files = _files(stage, names)
    (stage / "manifest.json").write_text(json.dumps(files))
    for name in (*files, "manifest.json"):
        sync(stage / name)
    sync(stage)
    generation = root / (prefix + "-gen-" + uuid.uuid4().hex)
    stage.rename(generation)
    sync(root)
    with tempfile.TemporaryDirectory(dir=root, prefix=".price-link-") as temp:
        link = Path(temp) / "pointer"
        link.symlink_to(generation.name)
        link.replace(root / (prefix + "-current"))
    sync(root)
    return generation


@contextmanager
def transaction(root, names, validate):
    root = Path(root).resolve()
    prefix = _prefix(names)
    if any(part.startswith(".price-") for part in root.parts):
        raise DataValidationError("cannot write inside a price generation")
    with writer_lock(root, prefix):
        sync(root.parent)
        current = _current(root, names)
        source = current or root
        if current is None:
            _files(root, names)
        validate(source)
        with tempfile.TemporaryDirectory(dir=root, prefix=".price-stage-") as tmp:
            stage = Path(tmp)
            _copy(source, stage, names)
            yield stage
            validate(stage)
            # Bootstrap a validated legacy snapshot before switching individual aliases.
            if current is None:
                with tempfile.TemporaryDirectory(dir=root, prefix=".price-base-") as base:
                    _copy(root, Path(base), names)
                    current = _publish(root, Path(base), names)
            with tempfile.TemporaryDirectory(dir=root, prefix=".price-link-") as temp:
                for name in names:
                    alias = root / name
                    target = Path(prefix + "-current") / name
                    if alias.is_symlink() and alias.readlink() == target:
                        continue
                    if os.path.lexists(alias) and (
                        alias.is_symlink()
                        or not (current / name).is_file()
                        or digest(alias) != digest(current / name)
                    ):
                        raise DataValidationError("price store alias conflicts with generation")
                    link = Path(temp) / name
                    link.symlink_to(target)
                    link.replace(alias)
            sync(root)
            _publish(root, stage, names)
