# 日次財務ストアの運用

対象は scripts/fetch_jquants_financial_summary_daily.py が書く financial_summary_raw.csv、financial_summary_coverage.csv、financial_summary_auto_state.json。銘柄別の financial_summary.csv と financial_summary_state.json は別ストアである。

## 読み書き

旧writerとの同時利用は禁止する。切り替え前に旧スクリプトとそのタイマーを停止する。新writerはストアディレクトリのinodeをflockし、競合時は即時終了する。利用中にストアディレクトリ自体を移動・置換しない。

単一のCSVは従来のファイル名で読める。複数ファイルの集計には次のように一度だけ世代を固定する。

```python
from jp_stock_analysis import financial_store as fs

with fs.snapshot(store_path) as directory:
    raw = directory / fs.RAW
    coverage = directory / fs.COVERAGE
    state = directory / fs.STATE
    # 初回は未作成のファイルがあり得る。ここで同じdirectoryから読み取る。
```

成功日がある回に最新ユニバースでcoverageを更新する。全日失敗や対象日ゼロの回は既存coverageを保持する。stateのcoverage_missing_countはそのCSVでFalseの異なるticker数。未作成はnull、作成済みで欠損なしは0となる。

## 移行・復旧

1. 移行前に旧ストア全体のコピーを保存する。世代形式をバックアップするときは隠しディレクトリ・相対リンクも一緒に保存する。
2. 旧stateのある場合はチェックポイントと未解決キューを引き継ぐ。raw-onlyの各行に有効なquery_dateがある場合、その日を再取得キューに入れる。元の行は保持し、全ページ取得が成功するまでその日の移行記録を残す。DiscDateは開示日、query_dateはスクリプトが付けた要求日である。
3. 移行を点検する場合は隔離コピーで取得日数上限を0にして実行する。snapshotで行数・coverage・キュー・チェックポイントを確認する。raw-onlyから開始した初回点検ではチェックポイントはnull。再取得で先の日が成功した場合、通常の開始日からそこまでの未処理日もキューに残る。
4. raw-onlyで要求日が欠落する場合や、旧state・coverage・rawが矛盾する場合は停止する。対応する同一時点のバックアップ一式を隔離コピーに復元して再検証する。対応するstateが入手できなければ、別の空ストアで取得可能な期間を全ページ再取得し、件数・未解決日・利用可能期間を比較してから採用する。開示日やCSV最大日を使って成功日を補う操作は行わない。再取得不能な過去日は未確認として旧データを保全する。

財務世代の公開点は .financial-current の原子的置換。公開成功後にJSONL実行ログの追記が失敗すると、コマンドは公開済みを明示するエラーで終了する。再開前にsnapshot内のstateを確認する。ログ欠落を根拠にポインタを戻さない。

## 環境

WSL2 Linuxのext4とtmpfsでプロセス競合・SIGKILLを検証した。ストア内での原子的rename、symlink、flock、ファイルとディレクトリのfsyncを必要とする。Windowsマウント、NFS/SMB、物理外部媒体は未検証。停電、媒体故障、非協調writerによる直接編集は保証範囲外。世代の全量コピーと保持に必要な空き容量を確保する。自動削除は行わない。
