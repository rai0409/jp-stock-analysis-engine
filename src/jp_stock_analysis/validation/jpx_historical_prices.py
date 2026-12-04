"""Deterministic, raw JPX historical daily-price normalization.

This module deliberately keeps the JPX archive read-only.  It converts the
``pdftotext -layout`` representation into an auditable CSV; it does not adjust
prices and does not interact with the J-Quants price store.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


PRICE_FIELDS = (
    "morning_open", "morning_high", "morning_low", "morning_close",
    "afternoon_open", "afternoon_high", "afternoon_low", "afternoon_close",
)
OUTPUT_COLUMNS = (
    "date", "ticker", "raw_code", "company_name", *PRICE_FIELDS,
    "open", "high", "low", "close", "volume", "off_auction_volume",
    "trading_unit", "final_special_quote", "source_month", "source_container",
    "source_member", "source_format",
    "source_page",
)
_DATE = re.compile(r"^\s*(?P<date>\d{8}|\d{2}/\d{2}/\d{2})\s+(?P<code>\S+)")
_NUMBER = re.compile(r"(?<!\S)[+-]?\d[\d,]*(?:\.\d+)?(?!\S)")
_ASCII_PRICE = re.compile(r"^[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?$")
_HEADERS = {
    "morning_open": "前場始値", "morning_high": "前場高値", "morning_low": "前場安値",
    "morning_close": "前場終値", "afternoon_open": "後場始値", "afternoon_high": "後場高値",
    "afternoon_low": "後場安値", "afternoon_close": "後場終値",
    "final_special_quote": "最終特別", "volume": "売買高", "off_auction_volume": "うち立会外",
    "trading_unit": "売買",
}


@dataclass(frozen=True)
class ParseIssue:
    source: str
    page_member: str | None
    line_number: int | None
    raw_line: str
    reason: str
    category: str = "parse"

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "page_member": self.page_member,
                "line_number": self.line_number, "raw_line": self.raw_line,
                "reason": self.reason, "category": self.category}


@dataclass
class ParseResult:
    rows: list[dict[str, str | None]] = field(default_factory=list)
    issues: list[ParseIssue] = field(default_factory=list)
    accounting: list[dict[str, str | None]] = field(default_factory=list)

    @property
    def recognized_standard_source_records(self) -> int:
        return sum(item['security_class'] == 'standard_security' for item in self.accounting)
    @property
    def emitted_standard_rows(self) -> int: return len(self.rows)
    @property
    def recognized_non_target_records(self) -> int:
        return sum(str(item['security_class']).startswith('recognized_non_target') for item in self.accounting)
    @property
    def unresolved_source_records(self) -> int:
        return sum(item['security_class'] == 'unresolved_nonstandard' for item in self.accounting)


@dataclass(frozen=True)
class BboxWord:
    text: str; xmin: float; xmax: float; ymin: float; ymax: float; page_number: int


@dataclass(frozen=True)
class VisualRow:
    page_number: int; ymin: float; words: tuple[BboxWord, ...]


OHLC_COLUMNS = PRICE_FIELDS


@dataclass(frozen=True)
class OhlcGeometry:
    anchors: tuple[float, ...]
    def valid(self, regularity: float = 0.35) -> bool:
        if len(self.anchors) != 8 or any(a >= b for a,b in zip(self.anchors,self.anchors[1:])): return False
        gaps=[b-a for a,b in zip(self.anchors,self.anchors[1:])]; mean=sum(gaps)/len(gaps)
        return mean > 0 and max(abs(g-mean) for g in gaps) <= mean*regularity


def is_ascii_price(text: str) -> bool:
    return bool(_ASCII_PRICE.fullmatch(text))


def bbox_words_from_xhtml(xhtml: str) -> list[BboxWord]:
    root=ET.fromstring(xhtml); out=[]; page=0
    for node in root.iter():
        tag=node.tag.rsplit('}',1)[-1]
        if tag=='page': page+=1
        if tag=='word' and node.text:
            out.append(BboxWord(node.text, float(node.attrib['xMin']), float(node.attrib['xMax']), float(node.attrib['yMin']), float(node.attrib['yMax']), page))
    return out


def bbox_words_from_pdf(pdf: bytes) -> list[BboxWord]:
    run=subprocess.run(['pdftotext','-bbox-layout','-','-'],input=pdf,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if run.returncode: raise RuntimeError(f'pdftotext -bbox-layout failed: {run.stderr.decode(errors="replace")}')
    return bbox_words_from_xhtml(run.stdout.decode('utf-8',errors='replace'))


def visual_rows(words: list[BboxWord], y_tolerance: float = .75) -> list[VisualRow]:
    groups=[]
    for word in sorted(words,key=lambda w:(w.page_number,w.ymin,w.xmin)):
        if groups and groups[-1][0]==word.page_number and abs(groups[-1][1]-word.ymin)<=y_tolerance: groups[-1][2].append(word)
        else: groups.append([word.page_number,word.ymin,[word]])
    return [VisualRow(p,y,tuple(sorted(ws,key=lambda w:w.xmin))) for p,y,ws in groups]


def geometry_from_header(row: VisualRow) -> OhlcGeometry | None:
    labels={'前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'}; found={w.text:w.xmax for w in row.words if w.text in labels}
    anchors=tuple(found.get(label) for label in ('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'))
    return OhlcGeometry(anchors) if None not in anchors and OhlcGeometry(anchors).valid() else None


def geometry_from_numeric_x(xs: list[float], minimum: int = 16) -> OhlcGeometry | None:
    if len(xs)<minimum: return None
    clusters=[]
    for x in sorted(xs):
        if not clusters or x-clusters[-1][-1]>3: clusters.append([x])
        else: clusters[-1].append(x)
    if len(clusters)!=8 or any(len(c)<2 for c in clusters): return None
    g=OhlcGeometry(tuple(sum(c)/len(c) for c in clusters)); return g if g.valid() else None


def assign_ohlc(row: VisualRow, geometry: OhlcGeometry, tolerance: float = 8.0) -> tuple[dict[str,str|None], list[str]]:
    if not geometry.valid(): raise ValueError('invalid geometry')
    result={name:None for name in OHLC_COLUMNS}; errors=[]
    for word in row.words:
        if not is_ascii_price(word.text): continue
        x=word.xmax; distances=[abs(x-a) for a in geometry.anchors]; best=min(distances)
        if best>tolerance: continue
        if distances.count(best)>1: errors.append(f'ambiguous price {word.text}'); continue
        field=OHLC_COLUMNS[distances.index(best)]
        if result[field] is not None: errors.append(f'duplicate price column {field}'); continue
        result[field]=_decimal(word.text,issue=[])
    return result,errors


def dominant_geometry(geometries: list[OhlcGeometry], minimum_pages: int = 2, minimum_share: float = .6) -> OhlcGeometry | None:
    valid=[g for g in geometries if g.valid()]
    if not valid: return None
    buckets=[]
    for g in valid:
        found=next((b for b in buckets if max(abs(a-c) for a,c in zip(g.anchors,b[0].anchors))<=1),None)
        (found if found is not None else buckets.append([g,[]]) or buckets[-1])[1].append(g)
    best=max(buckets,key=lambda b:len(b[1]))
    return best[0] if len(best[1])>=minimum_pages and len(best[1])/len(valid)>=minimum_share else None


_MONTH_DATE = re.compile(r"^[0-9]{8}$")
_STANDARD_CODE = re.compile(r"^(?:[0-9]{4,5}|[0-9]{3}[A-Z])$")
_LONG_CODE = re.compile(r"^[0-9]{6,12}$")


def classify_security_code(raw_code: str, company_name: str) -> str:
    if _STANDARD_CODE.fullmatch(raw_code): return 'standard_security'
    cb=any(term in company_name for term in ('転換社債型新株予約権付社債','新株予約権付社債','転換社債','ＣＢ','CB'))
    if raw_code == '9E+08': return 'recognized_non_target_cb' if cb else 'unresolved_nonstandard'
    if _LONG_CODE.fullmatch(raw_code): return 'recognized_non_target_cb' if cb else 'recognized_non_target_long_code'
    return 'unresolved_nonstandard'
_ZIP_MEMBER_DATE = re.compile(r"_[0-9]{8}\.pdf$")


def trade_date_from_zip_member(member: str, source_month: str) -> str:
    base=Path(member).name; match=_ZIP_MEMBER_DATE.search(base)
    if not match: raise ValueError(f'missing ZIP member date suffix: {base}')
    raw=match.group()[1:-4]
    parsed=_parse_date(raw,source_month)
    if not parsed or raw[:6] != source_month: raise ValueError(f'invalid or source-month-mismatched ZIP member date: {base}')
    return parsed


def _monthly_date(text: str, source_month: str) -> str | None:
    if not _MONTH_DATE.fullmatch(text) or text[:6] != source_month: return None
    return _parse_date(text, source_month)


def _daily_values(row: dict[str, str | None]) -> None:
    values={key:Decimal(value) for key,value in row.items() if key in PRICE_FIELDS and value is not None}
    row['open']=row['morning_open'] or row['afternoon_open']; row['close']=row['afternoon_close'] or row['morning_close']
    highs=[values[k] for k in ('morning_high','afternoon_high') if k in values]; lows=[values[k] for k in ('morning_low','afternoon_low') if k in values]
    row['high']=format(max(highs),'f') if highs else None; row['low']=format(min(lows),'f') if lows else None


def parse_monthly_bbox_document(words: list[BboxWord], *, source_month: str, source_container: str, source_member: str) -> ParseResult:
    """Parse standard monthly records from visual rows; ZIP remains on legacy path."""
    result=ParseResult(); rows=visual_rows(words); by_page={}
    index=0
    while index < len(rows):
        row=rows[index]; index += 1
        g=geometry_from_header(row)
        if g: by_page[row.page_number]=g
    fallback=dominant_geometry(list(by_page.values()), minimum_pages=1, minimum_share=.5)
    index=0
    while index < len(rows):
        row=rows[index]; index += 1
        date_word=next((w for w in row.words if _MONTH_DATE.fullmatch(w.text)),None)
        if not date_word: continue
        parsed_date=_monthly_date(date_word.text,source_month)
        if not parsed_date:
            result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),'invalid or source-month-mismatched date')) ; continue
        after=[w for w in row.words if w.xmin>date_word.xmax]
        code=after[0] if after else None
        if code is None:
            token=''
            result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),f'unresolved nonstandard code: {token}')); continue
        geometry=by_page.get(row.page_number) or fallback
        sessions,errors=assign_ohlc(row,geometry) if geometry else ({field:None for field in PRICE_FIELDS}, [])
        logical_rows=[row]
        # Only adjacent, same-page, non-header/non-footer rows can continue a name.
        while index < len(rows):
            candidate=rows[index]
            if candidate.page_number != row.page_number or any(_MONTH_DATE.fullmatch(w.text) for w in candidate.words): break
            text=' '.join(w.text for w in candidate.words)
            if geometry_from_header(candidate) or re.fullmatch(r"[0-9]+", text.strip()) or 'ページ' in text: break
            candidate_sessions,candidate_errors=assign_ohlc(candidate,geometry) if geometry else ({field:None for field in PRICE_FIELDS}, [])
            if candidate_errors: errors.extend(candidate_errors); break
            # Merge only blank fields; conflicting evidence fails closed.
            conflict=False
            for field,value in candidate_sessions.items():
                if value is None: continue
                if sessions[field] is None: sessions[field]=value
                elif sessions[field] != value: errors.append(f'conflicting continuation price {field}'); conflict=True
            if conflict: break
            logical_rows.append(candidate); index += 1
        for error in errors: result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),error))
        assigned={v for v in sessions.values() if v is not None}
        name=' '.join(w.text for logical in logical_rows for w in logical.words if w not in (date_word,code) and w.text not in assigned and not _MONTH_DATE.fullmatch(w.text))
        security_class=classify_security_code(code.text,name)
        evidence={'security_class':security_class,'raw_code_text':code.text,'company_name':name or None,'source_month':source_month,'source_container':source_container,'source_member':source_member,'source_page':str(row.page_number)}
        if security_class != 'standard_security':
            result.accounting.append(evidence)
            if security_class == 'unresolved_nonstandard': result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),f'unresolved nonstandard code: {code.text}'))
            continue
        if geometry is None:
            result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),'monthly record has no validated geometry')); continue
        result.accounting.append(evidence)
        record={'date':parsed_date,'ticker':normalize_ticker(code.text),'raw_code':code.text,'company_name':name or None,**sessions,'volume':None,'off_auction_volume':None,'trading_unit':None,'final_special_quote':None,'source_month':source_month,'source_container':source_container,'source_member':source_member,'source_format':'monthly_pdf','source_page':str(row.page_number)}
        _daily_values(record); result.rows.append(record)
    _validate(result); return result


def parse_zip_daily_bbox_document(words: list[BboxWord], *, source_month: str, source_container: str, source_member: str) -> ParseResult:
    member_date=trade_date_from_zip_member(source_member,source_month); result=ParseResult(); rows=visual_rows(words); geometries={}
    index=0
    while index < len(rows):
        row=rows[index]; index+=1
        g=geometry_from_header(row)
        if g: geometries[row.page_number]=g
    fallback=dominant_geometry(list(geometries.values()),minimum_pages=1,minimum_share=.5)
    index=0
    while index < len(rows):
        row=rows[index]; index+=1
        if geometry_from_header(row): continue
        body=next((w for w in row.words if re.fullmatch(r'[0-9]{2}/[0-9]{2}/[0-9]{2}',w.text)),None)
        after=[w for w in row.words if body is None or w.xmin > body.xmax]
        code=after[0] if after else None
        # Without a printed body date, a code-column candidate still requires
        # positive code-shaped evidence; metadata/unit rows are not records.
        if body is None and (code is None or not (_STANDARD_CODE.fullmatch(code.text) or _LONG_CODE.fullmatch(code.text) or code.text == '9E+08')):
            continue
        if code is None: continue
        if body and _parse_date(body.text,source_month)!=member_date:
            result.issues.append(ParseIssue(source_container,source_member,None,body.text,'ZIP member/body date mismatch')); continue
        geometry=geometries.get(row.page_number) or fallback
        if geometry is None:
            result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),'ZIP record has no validated geometry')); continue
        sessions,errors=assign_ohlc(row,geometry); logical_rows=[row]
        while index < len(rows):
            candidate=rows[index]
            body2=next((w for w in candidate.words if re.fullmatch(r'[0-9]{2}/[0-9]{2}/[0-9]{2}',w.text)),None)
            after2=[w for w in candidate.words if body2 is None or w.xmin > body2.xmax]
            code2=after2[0] if after2 and (_STANDARD_CODE.fullmatch(after2[0].text) or _LONG_CODE.fullmatch(after2[0].text) or after2[0].text == '9E+08') else None
            if candidate.page_number!=row.page_number or code2 or geometry_from_header(candidate): break
            extra,extra_errors=assign_ohlc(candidate,geometry)
            if extra_errors: errors.extend(extra_errors); break
            for field,value in extra.items():
                if value is not None and sessions[field] is None: sessions[field]=value
                elif value is not None and sessions[field]!=value: errors.append(f'conflicting continuation price {field}')
            logical_rows.append(candidate); index+=1
        for error in errors: result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),error))
        assigned={v for v in sessions.values() if v is not None}; name=' '.join(w.text for logical in logical_rows for w in logical.words if w not in (body,code) and w.text not in assigned)
        security_class=classify_security_code(code.text,name)
        evidence={'security_class':security_class,'raw_code_text':code.text,'company_name':name or None,'source_month':source_month,'source_container':source_container,'source_member':source_member,'source_page':str(row.page_number)}
        if security_class != 'standard_security':
            result.accounting.append(evidence)
            if security_class=='unresolved_nonstandard': result.issues.append(ParseIssue(source_container,source_member,None,' '.join(w.text for w in row.words),f'unresolved nonstandard code: {code.text}'))
            continue
        result.accounting.append(evidence)
        record={'date':member_date,'ticker':normalize_ticker(code.text),'raw_code':code.text,'company_name':name or None,**sessions,'volume':None,'off_auction_volume':None,'trading_unit':None,'final_special_quote':None,'source_month':source_month,'source_container':source_container,'source_member':source_member,'source_format':'zip_daily_pdf','source_page':str(row.page_number)}
        _daily_values(record); result.rows.append(record)
    _validate(result); return result


def normalize_ticker(raw_code: str) -> str | None:
    """Drop only the legacy numeric JPX fifth zero; preserve alphanumeric codes."""
    value = raw_code.strip().upper()
    if not value:
        return None
    if re.fullmatch(r"\d{5}", value) and value.endswith("0"):
        return value[:-1]
    return value


def _decimal(value: str, *, issue: list[str]) -> str | None:
    value = value.strip().replace(",", "")
    if not value or value in {"-", "―", "－"}:
        return None
    try:
        return format(Decimal(value), "f")
    except InvalidOperation:
        issue.append(f"malformed numeric field: {value}")
        return None


def _header_columns(line: str) -> dict[str, int] | None:
    starts = {name: line.find(label) for name, label in _HEADERS.items()}
    starts["trading_unit"] = line.rfind("売買")
    if all(starts[name] >= 0 for name in PRICE_FIELDS):
        # The shorter "売買" label occurs in the multi-line trading-unit header;
        # only use optional columns whose start lies after the price columns.
        return {name: pos for name, pos in starts.items() if pos >= 0}
    return None


def _cell(line: str, start: int, starts: list[int]) -> str:
    end = next((item for item in starts if item > start), len(line))
    return line[start:end].strip()


def _parse_date(raw: str, source_month: str) -> str | None:
    try:
        if "/" not in raw:
            return datetime.strptime(raw, "%Y%m%d").date().isoformat()
        return datetime.strptime(f"{source_month[:2]}{raw}", "%Y/%m/%d").date().isoformat()
    except ValueError:
        return None


def parse_pdf_text(text: str, *, source_month: str, source_container: str,
                   source_member: str, source_format: str) -> ParseResult:
    """Parse one layout-preserved JPX PDF text document."""
    result = ParseResult()
    columns: dict[str, int] | None = None
    lines = text.splitlines()
    number = 0
    while number < len(lines):
        raw_line = lines[number]
        number += 1
        line = raw_line.lstrip("\f")
        found = _header_columns(line)
        if found:
            columns = found
            continue
        match = _DATE.match(line)
        if not match:
            continue
        if columns is None:
            result.issues.append(ParseIssue(source_container, source_member, number, raw_line,
                                             "data row before a recognized header"))
            continue
        # Long official names can wrap before the session prices.  Join only
        # non-date continuation lines, retaining the original first line for
        # error provenance.
        price_start = min(columns[field] for field in PRICE_FIELDS)
        logical_lines = [line]
        while number < len(lines):
            candidate = lines[number].lstrip("\f")
            if (any(len(_NUMBER.findall(part[price_start:])) >= 8 for part in logical_lines)
                    or _DATE.match(candidate) or _header_columns(candidate)):
                break
            logical_lines.append(candidate)
            line = f"{line} {candidate.strip()}"
            raw_line = f"{raw_line}\n{candidate}"
            number += 1
        parsed_date = _parse_date(match.group("date"), source_month)
        code = match.group("code")
        ticker = normalize_ticker(code)
        starts = sorted(columns.values())
        name_start = match.end()
        name_end = min(columns[field] for field in PRICE_FIELDS)
        # Preserve the fixed name-column fragments from every physical line;
        # values remain sourced from a single physical line to prevent shifts.
        company_name = " ".join(part[name_start:name_end].strip() for part in logical_lines).strip()
        if not parsed_date or not code or not ticker:
            result.issues.append(ParseIssue(source_container, source_member, number, raw_line,
                                             "invalid trading date, raw code, or normalized ticker"))
            continue
        numeric_errors: list[str] = []
        row: dict[str, str | None] = {
            "date": parsed_date, "ticker": ticker, "raw_code": code, "company_name": company_name or None,
            "source_month": source_month, "source_container": source_container,
            "source_member": source_member, "source_format": source_format,
        }
        # JPX header glyph widths are not a reliable measure of numeric column
        # widths (notably the compact 2020 header).  The tabular price suffix is
        # however whitespace-delimited, so take its first eight numeric tokens.
        numeric_line = next(
            (part for part in logical_lines if len(_NUMBER.findall(part[price_start:])) >= 8),
            logical_lines[0],
        )
        suffix = numeric_line[price_start:]
        suffix_tokens = suffix.split()
        first_numeric = next(
            (index for index in range(len(suffix_tokens) - 7)
             if all(_NUMBER.fullmatch(token) for token in suffix_tokens[index:index + 8])),
            0,
        )
        if first_numeric:
            suffix_tokens = suffix_tokens[first_numeric:]
        price_tokens = suffix_tokens[:8]
        for index, field in enumerate(PRICE_FIELDS):
            row[field] = _decimal(price_tokens[index], issue=numeric_errors) if index < len(price_tokens) else None
        for field in ("volume", "off_auction_volume", "trading_unit"):
            row[field] = None
        row["final_special_quote"] = None
        extras = suffix_tokens[8:]
        # The legacy format supplies three trailing trade fields, optionally
        # preceded by final special quote.  The newer monthly PDFs have no
        # extras.  This token-count rule avoids fabricating shifted values.
        if len(extras) >= 4:
            row["final_special_quote"] = extras[-4]
        if len(extras) >= 3:
            row["volume"], row["off_auction_volume"], row["trading_unit"] = (
                _decimal(value, issue=numeric_errors) for value in extras[-3:]
            )
        values = {key: Decimal(value) for key, value in row.items() if key in PRICE_FIELDS and value is not None}
        row["open"] = row["morning_open"] or row["afternoon_open"]
        row["close"] = row["afternoon_close"] or row["morning_close"]
        highs = [values[key] for key in ("morning_high", "afternoon_high") if key in values]
        lows = [values[key] for key in ("morning_low", "afternoon_low") if key in values]
        row["high"] = format(max(highs), "f") if highs else None
        row["low"] = format(min(lows), "f") if lows else None
        for reason in numeric_errors:
            result.issues.append(ParseIssue(source_container, source_member, number, raw_line, reason))
        result.rows.append(row)
    _validate(result)
    return result


def _validate(result: ParseResult) -> None:
    seen: set[tuple[str, str]] = set()
    for row in result.rows:
        key = (str(row["ticker"]), str(row["date"]))
        if key in seen:
            result.issues.append(ParseIssue(str(row["source_container"]), str(row["source_member"]), None, "", "duplicate normalized ticker/date row", "validation"))
        seen.add(key)
        high, low = row["high"], row["low"]
        if high is not None and low is not None and Decimal(high) < Decimal(low):
            result.issues.append(ParseIssue(str(row["source_container"]), str(row["source_member"]), None, "", "high < low", "validation"))
        if high is not None:
            for field in ("open", "close"):
                if row[field] is not None and Decimal(high) < Decimal(str(row[field])):
                    result.issues.append(ParseIssue(str(row["source_container"]), str(row["source_member"]), None, "", f"daily high < {field}", "validation"))
        if low is not None:
            for field in ("open", "close"):
                if row[field] is not None and Decimal(low) > Decimal(str(row[field])):
                    result.issues.append(ParseIssue(str(row["source_container"]), str(row["source_member"]), None, "", f"daily low > {field}", "validation"))


def _pdf_text(pdf: bytes) -> str:
    completed = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return completed.stdout.decode("utf-8", errors="replace")


def normalize_months(source_root: str | Path, output_dir: str | Path, from_month: str,
                     to_month: str) -> dict[str, Any]:
    if not re.fullmatch(r"\d{6}", from_month) or not re.fullmatch(r"\d{6}", to_month) or from_month > to_month:
        raise ValueError("months must be YYYYMM and from-month must not be after to-month")
    root, out = Path(source_root), Path(output_dir)
    if "jquants_price_store" in {part.lower() for part in out.parts}:
        raise ValueError("output-dir must not be the J-Quants production price store")
    months = [f"{year:04d}{month:02d}" for year in range(int(from_month[:4]), int(to_month[:4]) + 1)
              for month in range(1, 13) if from_month <= f"{year:04d}{month:02d}" <= to_month]
    all_rows: list[dict[str, str | None]] = []; issues: list[ParseIssue] = []; accounting: list[dict[str, str | None]] = []; files = pdfs = 0; formats: Counter[str] = Counter(); processed: list[str] = []
    for month in months:
        zip_path, pdf_path = root / month[:4] / f"{month}.zip", root / month[:4] / f"{month}.pdf"
        if zip_path.exists():
            files += 1; processed.append(month); formats["zip_daily_pdf"] += 1
            with zipfile.ZipFile(zip_path) as archive:
                for member in sorted(name for name in archive.namelist() if name.lower().endswith(".pdf")):
                    pdfs += 1; parsed = parse_zip_daily_bbox_document(bbox_words_from_pdf(archive.read(member)), source_month=month, source_container=str(zip_path), source_member=member)
                    all_rows.extend(parsed.rows); issues.extend(parsed.issues); accounting.extend(parsed.accounting)
        elif pdf_path.exists():
            files += 1; pdfs += 1; processed.append(month); formats["monthly_pdf"] += 1
            parsed = parse_monthly_bbox_document(bbox_words_from_pdf(pdf_path.read_bytes()), source_month=month, source_container=str(pdf_path), source_member=pdf_path.name)
            all_rows.extend(parsed.rows); issues.extend(parsed.issues); accounting.extend(parsed.accounting)
        else:
            issues.append(ParseIssue(str(root), month, None, "", "source month file not found"))
    all_rows.sort(key=lambda row: (str(row["date"]), str(row["ticker"]), str(row["source_member"])))
    duplicate_count = sum(1 for issue in issues if issue.reason == "duplicate normalized ticker/date row")
    for year in sorted({row["date"][:4] for row in all_rows}):
        path = out / "normalized" / year / "prices_raw.csv"; path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, lineterminator="\n"); writer.writeheader(); writer.writerows(row for row in all_rows if row["date"].startswith(year))
    errors_path = out / "parse_errors.jsonl"; out.mkdir(parents=True, exist_ok=True)
    errors_path.write_text("".join(json.dumps(issue.as_dict(), ensure_ascii=False, sort_keys=True) + "\n" for issue in issues), encoding="utf-8")
    evidence=[item for item in accounting if item['security_class'] != 'standard_security']
    evidence.sort(key=lambda item: tuple(str(item.get(k) or '') for k in ('source_month','source_container','source_member','source_page','raw_code_text','security_class')))
    accounting_path=out/'source_record_accounting.jsonl'
    accounting_path.write_text(''.join(json.dumps(item,ensure_ascii=False,sort_keys=True)+"\n" for item in evidence),encoding='utf-8')
    standard=sum(item['security_class']=='standard_security' for item in accounting); emitted=sum(1 for _ in all_rows); non_target=sum(str(item['security_class']).startswith('recognized_non_target') for item in accounting); unresolved=sum(item['security_class']=='unresolved_nonstandard' for item in accounting)
    status_accounting='pass' if standard==emitted==len(all_rows) else 'fail'
    report = {"source_months_requested": months, "source_months_processed": processed, "source_files_processed": files, "source_pdf_documents_processed": pdfs, "rows_written": len(all_rows), "unique_tickers": len({r["ticker"] for r in all_rows}), "date_min": min((r["date"] for r in all_rows), default=None), "date_max": max((r["date"] for r in all_rows), default=None), "duplicate_ticker_date_rows": duplicate_count, "parse_error_count": sum(i.category == "parse" for i in issues), "validation_error_count": sum(i.category == "validation" for i in issues), "source_format_counts": dict(sorted(formats.items())), "output_files": sorted(str(p) for p in out.glob("normalized/*/prices_raw.csv")), "standard_source_record_count":standard,"emitted_standard_row_count":emitted,"recognized_non_target_record_count":non_target,"unresolved_source_record_count":unresolved,"standard_source_vs_output_accounting":status_accounting,"source_record_accounting_file":str(accounting_path), "status": "success" if not issues else "completed_with_errors"}
    (out / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
