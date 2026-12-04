from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from jp_stock_analysis.validation.jpx_historical_prices import (
    BboxWord, OhlcGeometry, VisualRow, assign_ohlc, bbox_words_from_xhtml,
    dominant_geometry, geometry_from_header, geometry_from_numeric_x, is_ascii_price, visual_rows,
    parse_monthly_bbox_document,
    parse_zip_daily_bbox_document, trade_date_from_zip_member,
    classify_security_code,
    ParseResult, ParseIssue,
    OUTPUT_COLUMNS,
    normalize_months,
    normalize_ticker,
    parse_pdf_text,
)


def word(text, x, y=10, page=1): return BboxWord(text, x, x + 4, y, y + 4, page)


def test_bbox_visual_rows_geometry_primitives():
    xml='<html xmlns="http://www.w3.org/1999/xhtml"><page><line><word xMin="2" xMax="4" yMin="10" yMax="12">A</word></line><line><word xMin="1" xMax="2" yMin="10.4" yMax="12">B</word></line></page><page><word xMin="1" xMax="2" yMin="10" yMax="12">C</word></page></html>'
    rows=visual_rows(bbox_words_from_xhtml(xml)); assert [tuple(w.text for w in r.words) for r in rows]==[('B','A'),('C',)]
    assert is_ascii_price('963.2') and is_ascii_price('1,200') and not is_ascii_price('５００') and not is_ascii_price('ＣＳＩ')
    g=OhlcGeometry(tuple(float(100+i*20) for i in range(8))); assert g.valid() and OhlcGeometry((1,2,3)).valid() is False
    header=VisualRow(1,1,tuple(word(t,100+i*20) for i,t in enumerate(('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値')))); assert geometry_from_header(header)
    inferred=geometry_from_numeric_x([100+i*20+d for i in range(8) for d in (0,.2)]); assert inferred
    fields,errors=assign_ohlc(VisualRow(1,1,tuple(word(str(i),100+i*20) for i in range(8))),g); assert not errors and fields['morning_open']=='0' and fields['afternoon_close']=='7'
    assert dominant_geometry([g,OhlcGeometry(tuple(101+i*20 for i in range(8)))])


def test_ascii_price_lexical_validation_is_strict():
    for value in ('0','100','-1','+1','963.2','-1.25','1,200','12,345.67'):
        assert is_ascii_price(value)
    for value in ('123x45','12a34','1,23','1,200,','５００','３００','１２３.４','','Ｓ＆Ｐ'):
        assert not is_ascii_price(value)


def test_visual_row_geometry_edge_cases():
    rows=visual_rows([word('b',2,10),word('a',1,10.7),word('c',1,12),word('d',1,10,2)])
    assert [[w.text for w in r.words] for r in rows]==[['a','b'],['c'],['d']]
    valid=OhlcGeometry(tuple(400+i*14 for i in range(8)))
    close=OhlcGeometry(tuple([400+i*14 for i in range(7)]+[498]))
    assert valid.valid() and close.valid()
    assert not OhlcGeometry((1,2,3,4,3,6,7,8)).valid()
    assert not OhlcGeometry((0,1,2,3,4,5,6,100)).valid()
    assert geometry_from_numeric_x([100+i*20 for i in range(8)]) is None


def test_assignment_blanks_ambiguity_and_dominance():
    g=OhlcGeometry(tuple(100+i*20 for i in range(8)))
    fields,errors=assign_ohlc(VisualRow(1,1,(word('1',100),word('3',140),word('8',240))),g)
    assert not errors and fields['morning_high'] is None and fields['morning_open']=='1'
    _,errors=assign_ohlc(VisualRow(1,1,(word('1',106),)),g,tolerance=12)
    assert errors
    assert dominant_geometry([g,OhlcGeometry(tuple(101+i*20 for i in range(8))),g],minimum_pages=2)
    assert dominant_geometry([g],minimum_pages=2) is None
    other=OhlcGeometry(tuple(200+i*20 for i in range(8)))
    assert dominant_geometry([g,g,other,other],minimum_share=.75) is None
    assert dominant_geometry([OhlcGeometry((1,2,3)),g],minimum_pages=2) is None


def test_monthly_bbox_standard_record_and_fail_closed_nonstandard():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値')
    anchors=[100+i*20 for i in range(8)]
    header=[word(label,x,1) for label,x in zip(labels,anchors)]
    data=[word('20200106',10,10),word('72030',40,10),word('Ｓ＆Ｐ ５００',65,10)]+[word(value,x-2,10) for value,x in zip(('963.2','966.4','960','965','965','967','964','966.4'),anchors)]
    result=parse_monthly_bbox_document(header+data,source_month='202001',source_container='x',source_member='x.pdf')
    record=result.rows[0]; assert record['ticker']=='7203' and record['raw_code']=='72030' and record['close']=='966.4' and record['source_page']=='1' and '５００' in record['company_name']
    bad=parse_monthly_bbox_document(header+[word('20200106',10,20),word('9E+08',40,20)],source_month='202001',source_container='x',source_member='x.pdf')
    assert not bad.rows and any('unresolved nonstandard' in i.reason for i in bad.issues)


def test_monthly_bbox_blank_and_month_mismatch():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); anchors=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,anchors)]+[word('20200106',10,10),word('130A',40,10),word('会社',65,10)]
    result=parse_monthly_bbox_document(words,source_month='202001',source_container='x',source_member='x'); assert len(result.rows)==1 and result.rows[0]['close'] is None
    mismatch=parse_monthly_bbox_document(words,source_month='202002',source_container='x',source_member='x'); assert mismatch.issues and not mismatch.rows


def test_monthly_bbox_name_and_price_continuations_are_one_record():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('20200106',10,10),word('72030',40,10),word('長い',65,10),word('Ｓ＆Ｐ ５００',65,15),word('社名',65,20)]+[word(v,x-2,25) for v,x in zip(('1','2','0','1','2','3','1','3'),xs)]+[word('20200106',10,30),word('13010',40,30),word('次',65,30)]
    result=parse_monthly_bbox_document(words,source_month='202001',source_container='x',source_member='x')
    assert len(result.rows)==2 and result.rows[0]['ticker']=='7203' and '５００' in result.rows[0]['company_name'] and result.rows[0]['close']=='3'


def test_monthly_bbox_continuation_does_not_cross_page_or_header():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('20200106',10,10),word('7203',40,10),word('元',65,10),word('続き',65,15),word('ページ外',65,10,2)]
    result=parse_monthly_bbox_document(words,source_month='202001',source_container='x',source_member='x'); assert result.rows[0]['company_name']=='元 続き'


def test_zip_member_dates_and_bbox_record_strategy():
    assert trade_date_from_zip_member('mojibake_20110104.pdf','201101')=='2011-01-04'
    assert trade_date_from_zip_member('BO_C0076_20191202.pdf','201912')=='2019-12-02'
    import pytest
    with pytest.raises(ValueError): trade_date_from_zip_member('x.pdf','201101')
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('11/01/04',10,10),word('72030',40,10),word('会社',65,10)]+[word(v,x-2,10) for v,x in zip(('2,904.00','3','1','2','2','4','1','4'),xs)]
    result=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='any_20110104.pdf')
    assert len(result.rows)==1 and result.rows[0]['ticker']=='7203' and result.rows[0]['date']=='2011-01-04' and result.rows[0]['close']=='4' and result.rows[0]['source_page']=='1'
    bad=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='any_20110105.pdf'); assert bad.issues and not bad.rows


def test_zip_parser_consumes_continuations_and_stops_at_next_record():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('11/01/04',10,10),word('72030',40,10),word('開始',65,10),word('５００',65,15),word('ＣｈｉｎａＡＭ',65,20),word('終端',65,25)]+[word(v,x-2,30) for v,x in zip(('1','2','0','1','2','3','1','3'),xs)]+[word('11/01/04',10,40),word('13010',40,40),word('次銘柄',65,40)]
    result=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='z_20110104.pdf')
    assert len(result.rows)==2 and result.rows[0]['ticker']=='7203' and 'ＣｈｉｎａＡＭ' in result.rows[0]['company_name'] and result.rows[0]['close']=='3' and result.rows[1]['company_name']=='次銘柄'


def test_zip_continuation_page_boundary_and_conflict():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('11/01/04',10,10),word('7203',40,10),word('元',65,10),word('別頁',65,10,2)]
    result=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='z_20110104.pdf'); assert len(result.rows)==1 and result.rows[0]['company_name']=='元'


def test_non_target_classification_is_generic_and_fails_closed():
    assert classify_security_code('72030','会社')=='standard_security'
    assert classify_security_code('130A','会社')=='standard_security'
    assert classify_security_code('900016143','ソディック１ＣＢ')=='recognized_non_target_cb'
    assert classify_security_code('900016143','会社')=='recognized_non_target_long_code'
    assert classify_security_code('9E+08','転換社債型新株予約権付社債')=='recognized_non_target_cb'
    assert classify_security_code('9E+08','会社')=='unresolved_nonstandard'


def test_monthly_parser_accounts_non_target_after_continuation():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場安値','後場終値','後場高値'); xs=[100+i*20 for i in range(8)]
    # Header labels are deliberately reordered below only by construction order; use canonical header.
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値')
    words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('20220531',10,10),word('72030',40,10),word('標準',65,10)]+[word('20220531',10,20),word('9E+08',40,20),word('社債',65,20),word('転換社債型新株予約権付社債',65,25)]+[word('20220531',10,30),word('900016143',40,30),word('会社',65,30)]+[word('20220531',10,40),word('9E+08',40,40),word('不明',65,40)]
    result=parse_monthly_bbox_document(words,source_month='202205',source_container='x',source_member='x')
    assert len(result.rows)==1 and result.rows[0]['ticker']=='7203'
    assert [e['security_class'] for e in result.accounting].count('recognized_non_target_cb')==1
    assert [e['security_class'] for e in result.accounting].count('recognized_non_target_long_code')==1
    assert [e['security_class'] for e in result.accounting].count('unresolved_nonstandard')==1
    assert any(e['raw_code_text']=='9E+08' for e in result.accounting)


def test_normalize_months_aggregates_synthetic_accounting(monkeypatch, tmp_path: Path):
    raw=tmp_path/'raw'; (raw/'2019').mkdir(parents=True); (raw/'2020').mkdir()
    with zipfile.ZipFile(raw/'2019/201912.zip','w') as z: z.writestr('BO_C0076_20191202.pdf',b'x')
    (raw/'2020/202001.pdf').write_bytes(b'x')
    def result(month, member):
        row={'date':f'{month[:4]}-{month[4:]}-02','ticker':'7203','raw_code':'72030','company_name':'標準','morning_open':'1','morning_high':'1','morning_low':'1','morning_close':'1','afternoon_open':None,'afternoon_high':None,'afternoon_low':None,'afternoon_close':None,'open':'1','high':'1','low':'1','close':'1','volume':None,'off_auction_volume':None,'trading_unit':None,'final_special_quote':None,'source_month':month,'source_container':f'{month}.src','source_member':member,'source_format':'x','source_page':'1'}
        p=ParseResult(rows=[row]); p.accounting=[{'security_class':'standard_security','raw_code_text':'72030','company_name':'標準','source_month':month,'source_container':f'{month}.src','source_member':member,'source_page':'1'},{'security_class':'recognized_non_target_cb','raw_code_text':'9E+08','company_name':'転換社債','source_month':month,'source_container':f'{month}.src','source_member':member,'source_page':'2'},{'security_class':'recognized_non_target_long_code','raw_code_text':'900016143','company_name':'社債','source_month':month,'source_container':f'{month}.src','source_member':member,'source_page':'3'},{'security_class':'unresolved_nonstandard','raw_code_text':'BAD','company_name':'不明','source_month':month,'source_container':f'{month}.src','source_member':member,'source_page':'4'}]; p.issues=[ParseIssue('x',member,None,'BAD','unresolved', 'parse')]; return p
    monkeypatch.setattr('jp_stock_analysis.validation.jpx_historical_prices.bbox_words_from_pdf',lambda _:[])
    monkeypatch.setattr('jp_stock_analysis.validation.jpx_historical_prices.parse_zip_daily_bbox_document',lambda *a,**k:result('201912','zip.pdf'))
    monkeypatch.setattr('jp_stock_analysis.validation.jpx_historical_prices.parse_monthly_bbox_document',lambda *a,**k:result('202001','monthly.pdf'))
    one=tmp_path/'one'; two=tmp_path/'two'; report=normalize_months(raw,one,'201912','202001'); normalize_months(raw,two,'201912','202001')
    assert (report['standard_source_record_count'],report['emitted_standard_row_count'],report['rows_written'],report['recognized_non_target_record_count'],report['unresolved_source_record_count'],report['standard_source_vs_output_accounting'])==(2,2,2,4,2,'pass')
    evidence=[json.loads(x) for x in (one/'source_record_accounting.jsonl').read_text().splitlines()]; assert len(evidence)==6 and sum(e['security_class'].startswith('recognized') for e in evidence)==4 and sum(e['security_class']=='unresolved_nonstandard' for e in evidence)==2
    assert any(e['raw_code_text']=='9E+08' and isinstance(e['raw_code_text'],str) for e in evidence) and '900000000' not in (one/'source_record_accounting.jsonl').read_text()
    assert (one/'source_record_accounting.jsonl').read_bytes()==(two/'source_record_accounting.jsonl').read_bytes()


def test_normalize_months_surfaces_accounting_mismatch(monkeypatch, tmp_path: Path):
    raw=tmp_path/'raw'; (raw/'2020').mkdir(parents=True); (raw/'2020/202001.pdf').write_bytes(b'x')
    row={'date':'2020-01-06','ticker':'7203','raw_code':'72030','company_name':'標準','morning_open':'1','morning_high':'1','morning_low':'1','morning_close':'1','afternoon_open':None,'afternoon_high':None,'afternoon_low':None,'afternoon_close':None,'open':'1','high':'1','low':'1','close':'1','volume':None,'off_auction_volume':None,'trading_unit':None,'final_special_quote':None,'source_month':'202001','source_container':'x','source_member':'x.pdf','source_format':'monthly_pdf','source_page':'1'}
    parsed=ParseResult(rows=[row]); parsed.accounting=[{'security_class':'standard_security','raw_code_text':'72030','company_name':'標準','source_month':'202001','source_container':'x','source_member':'x.pdf','source_page':'1'},{'security_class':'standard_security','raw_code_text':'13010','company_name':'標準2','source_month':'202001','source_container':'x','source_member':'x.pdf','source_page':'2'}]
    monkeypatch.setattr('jp_stock_analysis.validation.jpx_historical_prices.bbox_words_from_pdf',lambda _:[])
    monkeypatch.setattr('jp_stock_analysis.validation.jpx_historical_prices.parse_monthly_bbox_document',lambda *a,**k:parsed)
    out=tmp_path/'out'; report=normalize_months(raw,out,'202001','202001'); saved=json.loads((out/'run_report.json').read_text())
    assert (report['standard_source_record_count'],report['emitted_standard_row_count'],report['rows_written'],report['standard_source_vs_output_accounting'])==(2,1,1,'fail')
    assert tuple(saved[k] for k in ('standard_source_record_count','emitted_standard_row_count','rows_written','standard_source_vs_output_accounting'))==(2,1,1,'fail')
    with (out/'normalized/2020/prices_raw.csv').open() as handle: assert len(list(csv.DictReader(handle)))==1


def test_zip_parser_accounts_non_targets_without_emitting_them():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    words=[word(l,x,1) for l,x in zip(labels,xs)]
    for y,code,name in ((10,'72030','標準'),(20,'9E+08','転換社債型新株予約権付社債'),(30,'900016143','会社'),(40,'9E+08','不明')):
        words += [word('11/01/04',10,y),word(code,40,y),word(name,65,y)]
    result=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='z_20110104.pdf')
    assert result.recognized_standard_source_records==1 and result.emitted_standard_rows==1
    assert result.recognized_non_target_records==2 and result.unresolved_source_records==1
    assert any(e['raw_code_text']=='9E+08' for e in result.accounting) and any('unresolved nonstandard' in i.reason for i in result.issues)


def test_zip_subheader_is_not_body_date_absent_record():
    words=[word('気配',10,10),word('(株/口)',40,10),word('売買高',70,10),word('単位',100,10),word('気配',10,10,2),word('（株/口）',40,10,2),word('売買高',70,10,2),word('単位',100,10,2)]
    result=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='z_20110104.pdf')
    assert not result.rows and not result.accounting and not result.issues


def test_right_aligned_price_assignment_is_digit_width_invariant():
    g=OhlcGeometry((100,120,140,160,180,200,220,240))
    # Both words share right edge 140, despite differing widths.
    short=VisualRow(1,1,(BboxWord('99,900',122,140,1,2,1),))
    long=VisualRow(1,1,(BboxWord('100,100',118,140,1,2,1),))
    assert assign_ohlc(short,g)[0]['morning_low']=='99900'
    assert assign_ohlc(long,g)[0]['morning_low']=='100100'


def test_zip_right_edge_real_missing_low_regressions():
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    cases=[('89150',('100200','100900','100100','100500','100500','100500','99,700','100000'),'99700'),('38280',('100000','103000','99,900','102100','102800','105400','102100','103700'),'99900'),('21200',('103700','104900','101300','101700','101400','102400','98,600','100300'),'98600'),('38280',('100000','104600','99,600','104500','104000','109700','103900','106900'),'99600'),('38280',('101800','110900','99,400','110000','110000','110500','108600','108600'),'99400')]
    for code,values,expected_low in cases:
        words=[word(l,x,1) for l,x in zip(labels,xs)]+[word('11/01/04',10,10),word(code,40,10),word('会社５００',65,10)]+[BboxWord(v,x-16,x+4,10,12,1) for v,x in zip(values,xs)]
        record=parse_zip_daily_bbox_document(words,source_month='201101',source_container='x',source_member='z_20110104.pdf').rows[0]
        assert record['low']==expected_low and int(record['high'])>=int(record['low']) and int(record['low'])<=int(record['open']) and int(record['low'])<=int(record['close'])


def zip_daily_bbox_record(values, *, trailing=()):
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値')
    xs=[100+i*20 for i in range(8)]
    header=[word(label,x,1) for label,x in zip(labels,xs)]
    body=[word('11/01/04',10,10),word('72030',40,10),word('会社',65,10)]
    body += [BboxWord(value,x-12,x+4,10,12,1) for value,x in zip(values,xs) if value is not None]
    body += [BboxWord(value,280+i*20,300+i*20,10,12,1) for i,value in enumerate(trailing)]
    return parse_zip_daily_bbox_document(header+body,source_month='201101',source_container='x',source_member='z_20110104.pdf').rows[0]


def test_zip_bbox_acceptance_blank_morning_low_preserves_slots():
    record=zip_daily_bbox_record(('100','110',None,'105','106','112','104','110'))
    assert tuple(record[field] for field in ('morning_open','morning_high','morning_low','morning_close')) == ('100','110',None,'105')
    assert tuple(record[field] for field in ('afternoon_open','afternoon_high','afternoon_low','afternoon_close')) == ('106','112','104','110')


def test_zip_bbox_acceptance_blank_afternoon_low_preserves_slots():
    record=zip_daily_bbox_record(('100','110','99','105','106','112',None,'110'))
    assert tuple(record[field] for field in ('morning_open','morning_high','morning_low','morning_close')) == ('100','110','99','105')
    assert tuple(record[field] for field in ('afternoon_open','afternoon_high','afternoon_low','afternoon_close')) == ('106','112',None,'110')


def test_zip_bbox_acceptance_afternoon_only_uses_afternoon_daily_ohlc():
    record=zip_daily_bbox_record((None,None,None,None,'106','112','104','110'))
    assert tuple(record[field] for field in ('morning_open','morning_high','morning_low','morning_close')) == (None,None,None,None)
    assert tuple(record[field] for field in ('afternoon_open','afternoon_high','afternoon_low','afternoon_close')) == ('106','112','104','110')
    assert tuple(record[field] for field in ('open','high','low','close')) == ('106','112','104','110')


def test_zip_bbox_acceptance_excludes_trailing_numeric_tokens_from_ohlc():
    record=zip_daily_bbox_record(('100','110','99','105','106','112','104','110'),trailing=('1,446','291','1'))
    assert tuple(record[field] for field in ('morning_open','morning_high','morning_low','morning_close','afternoon_open','afternoon_high','afternoon_low','afternoon_close')) == ('100','110','99','105','106','112','104','110')
    assert tuple(record[field] for field in ('open','high','low','close')) == ('100','112','99','110')


def test_zip_bbox_acceptance_decimal_prices_preserve_right_edge_slots():
    record=zip_daily_bbox_record(('963.2','966.4','960','965','965','967','964','966.4'))
    assert tuple(record[field] for field in ('morning_open','morning_high','morning_low','morning_close','afternoon_open','afternoon_high','afternoon_low','afternoon_close')) == ('963.2','966.4','960','965','965','967','964','966.4')
    assert tuple(record[field] for field in ('open','high','low','close')) == ('963.2','967','960','966.4')


FIELDS = ("前場始値", "前場高値", "前場安値", "前場終値", "後場始値", "後場高値", "後場安値", "後場終値", "最終特別", "売買高", "うち立会外", "売買")


def document(*rows: str, legacy: bool = False) -> str:
    date = "約定日" if legacy else "約定年月日"
    header = f"{date:<12}{'銘柄コード':<10}{'銘柄名称':<20}" + "".join(f"{v:<10}" for v in FIELDS)
    return "\n".join((header, *rows))


def row(date: str, code: str, name: str, values: list[str]) -> str:
    return f"{date:<12}{code:<10}{name:<20}" + "".join(f"{v:<10}" for v in values)


def parsed(text: str):
    return parse_pdf_text(text, source_month="202404", source_container="fixture", source_member="fixture.pdf", source_format="monthly_pdf")


def test_legacy_zip_daily_layout_and_ohlc_decimal():
    result = parse_pdf_text(document(row("11/01/04", "72030", "トヨタ", ["963.2", "966.4", "960", "965", "965", "967", "964", "966.4", "970", "1,200", "10", "100"]), legacy=True), source_month="201101", source_container="201101.zip", source_member="day.pdf", source_format="zip_daily_pdf")
    record = result.rows[0]
    assert record["date"] == "2011-01-04" and record["ticker"] == "7203"
    assert record["open"] == "963.2" and record["high"] == "967" and record["close"] == "966.4"
    assert record["volume"] == "1200" and record["final_special_quote"] == "970"


def test_monthly_2020_and_2021_name_headers_and_missing_afternoon():
    values = ["100", "101", "99", "100", "", "", "", "", "", "2", "", "100"]
    result = parsed(document(row("20200106", "13010", "極洋", values), row("20210104", "AB12", "ＡＢ社", values)))
    assert [r["date"] for r in result.rows] == ["2020-01-06", "2021-01-04"]
    assert result.rows[0]["close"] == "100" and result.rows[1]["ticker"] == "AB12"


def test_special_quote_never_becomes_close_and_malformed_number_is_reported():
    values = ["100", "101", "99", "100", "bad", "", "", "", "999", "2", "", "100"]
    result = parsed(document(row("20240401", "72030", "トヨタ", values)))
    assert result.rows[0]["close"] == "100"
    assert any("malformed numeric" in item.reason for item in result.issues)


def test_duplicate_and_validation_errors_are_collected():
    values = ["100", "90", "95", "100", "", "", "", "", "", "", "", ""]
    result = parsed(document(row("20240401", "72030", "A", values), row("20240401", "72030", "A", values)))
    assert any("duplicate" in item.reason for item in result.issues)
    assert any("high < low" in item.reason for item in result.issues)


def test_ticker_normalization_preserves_alphanumeric_codes():
    assert normalize_ticker("72030") == "7203"
    assert normalize_ticker("A1230") == "A1230"


def test_output_is_deterministic(monkeypatch, tmp_path: Path):
    labels=('前場始値','前場高値','前場安値','前場終値','後場始値','後場高値','後場安値','後場終値'); xs=[100+i*20 for i in range(8)]
    first=[word(l,x,1) for l,x in zip(labels,xs)]+[word('20240402',10,10),word('72030',40,10),word('B',65,10)]+[word(v,x-2,10) for v,x in zip(('1','2','1','2','','','',''),xs) if v]+[word('20240401',10,20),word('13010',40,20),word('A',65,20)]+[word(v,x-2,20) for v,x in zip(('1','2','1','2','','','',''),xs) if v]
    root = tmp_path / "raw" / "2024"; root.mkdir(parents=True); (root / "202404.pdf").write_bytes(b"pdf")
    monkeypatch.setattr("jp_stock_analysis.validation.jpx_historical_prices.bbox_words_from_pdf", lambda _: first)
    one, two = tmp_path / "one", tmp_path / "two"
    normalize_months(tmp_path / "raw", one, "202404", "202404")
    normalize_months(tmp_path / "raw", two, "202404", "202404")
    assert (one / "normalized/2024/prices_raw.csv").read_bytes() == (two / "normalized/2024/prices_raw.csv").read_bytes()
    with (one / "normalized/2024/prices_raw.csv").open() as handle:
        assert next(csv.DictReader(handle))["date"] == "2024-04-01"
    assert "source_container" in OUTPUT_COLUMNS
    report=json.loads((one/'run_report.json').read_text())
    assert report['standard_source_record_count']==2 and report['emitted_standard_row_count']==2 and report['standard_source_vs_output_accounting']=='pass'
    assert (one/'source_record_accounting.jsonl').read_text()==''
