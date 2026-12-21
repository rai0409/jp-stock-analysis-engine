# J-Quants Daily Bars Pipeline

This pipeline builds a production-usable local daily bars foundation for the
TOPIX1000 usable universe. It complements the existing adjusted-close store
without modifying it.

## Confirmed Live Fields

The live J-Quants V2 endpoint is:

```text
/v2/equities/bars/daily?date=YYYY-MM-DD
```

Rows are under the `data` key. Confirmed fields include:

```text
Date, Code, O, H, L, C, UL, LL, Vo, Va, AdjFactor, AdjO, AdjH, AdjL, AdjC, AdjVo
```

The CLI uses the existing `JQuantsProvider` request path. Live requests use the
`x-api-key` header. It does not use an Authorization Bearer token.

## Why These Fields Matter

`adj_close` is the anchor for returns, labels, and consistency with the existing
adjusted-close store. `turnover_value` is essential for commercial-grade
liquidity analysis because share volume alone is not comparable across price
levels. `volume` supports activity and spike detection. Adjusted open, high,
and low support gap, range, intraday return, and volatility features.
`adjustment_factor` supports split and adjustment checks. Raw OHLC is retained
for audit, but adjusted OHLC should be preferred for modeling. Upper and lower
limit flags help identify stop-limit events and outlier regimes.

## Relation To Existing Adjusted Close Store

The existing file:

```text
/tmp/jquants_topix1000_price_store/prices_adjusted_close.csv
```

has a `close` column that represents adjusted close when it was collected with
`--price-field adjusted_close`. The daily bars verifier compares:

```text
prices_daily_bars.csv adj_close
prices_adjusted_close.csv close
```

Tiny floating point differences are tolerated. The daily bars pipeline never
overwrites the adjusted-close store.

## Outputs

Daily bars CSV:

```text
{store_dir}/prices_daily_bars.csv
```

Columns:

```text
ticker,date,adj_close,turnover_value,volume,adj_open,adj_high,adj_low,
adjustment_factor,open,high,low,close,adj_volume,upper_limit_flag,
lower_limit_flag,source_fields_json
```

Fetch state:

```text
{store_dir}/daily_bars_fetch_state.json
```

Quality report:

```text
{store_dir}/daily_bars_quality_report.json
```

Field coverage report:

```text
{store_dir}/daily_bars_field_coverage_report.json
```

Feature output:

```text
/tmp/jquants_topix1000_price_store/daily_bars_analysis_features.csv
```

## Recommended First Run

Use a three-day window first:

```bash
cd PROJECT_ROOT

set -a
[ -f .env ] && . ./.env
set +a

export JQUANTS_API_VERSION=v2
export JQUANTS_DAILY_QUOTES_PATH=/equities/bars/daily

.venv/bin/python -m jp_stock_analysis.cli fetch-jquants-daily-bars-incremental \
  --universe-file /tmp/jquants_topix1000_price_store/topix1000_usable_tickers.csv \
  --store-dir /tmp/jquants_topix1000_price_store \
  --start-date 2024-12-11 \
  --end-date 2024-12-13 \
  --sleep-seconds 90 \
  --max-retries 2 \
  --allow-network
```

Then verify:

```bash
.venv/bin/python -m jp_stock_analysis.cli verify-jquants-daily-bars \
  --store-dir /tmp/jquants_topix1000_price_store \
  --universe-file /tmp/jquants_topix1000_price_store/topix1000_usable_tickers.csv \
  --adjusted-close-file /tmp/jquants_topix1000_price_store/prices_adjusted_close.csv
```

Then build features:

```bash
.venv/bin/python -m jp_stock_analysis.cli build-daily-bars-analysis-features \
  --daily-bars-file /tmp/jquants_topix1000_price_store/prices_daily_bars.csv \
  --coverage-file /tmp/jquants_topix1000_price_store/topix1000_universe_price_master_coverage.csv \
  --output-file /tmp/jquants_topix1000_price_store/daily_bars_analysis_features.csv
```

## API Limit Guidance

The ingestion command fetches by date and defaults to `--sleep-seconds 90` and
`--max-retries 2`. Keep the first runs small, inspect state and quality reports,
then extend the date range incrementally. Failures are recorded by date and do
not delete existing rows. Non-trading days or empty responses are recorded as
empty dates and are non-fatal.

## No-Look-Ahead Caution

The feature builder computes rolling values using only current and prior rows
within each ticker. Downstream modeling still needs decision-date alignment:
features for a date should only be used where that date's market data would have
been known before the prediction or ranking decision.

## Raw Versus Adjusted OHLC

Raw OHLC (`open`, `high`, `low`, `close`) reflects the exchange-reported price
scale at the time. Adjusted OHLC (`adj_open`, `adj_high`, `adj_low`,
`adj_close`) is adjusted for corporate actions and should be used for return,
gap, range, volatility, and modeling-oriented features. Raw OHLC remains in the
CSV for audit and source-data inspection.

## 日足ストアの公開・復旧

同じディレクトリに独立した2種類のストアを置ける。OHLCVは
`.price-bars-current`、3列の終値ストアは `.price-close-current` が正本の
世代を指す。従来のCSV・state名は相対リンク。OHLCVの既定の品質・フィールド
監査結果は検証時に同一世代に公開し、次の取得更新で失効する。
終値ではcoverage・eligibilityもCSV・stateと一緒に確定する。
別パスに指定したレポートは独立したエクスポートとなる。

各writerは正規化したストアルートの永続ロックファイルに非ブロッキングflockを
取り、読取・取得・日単位統合・保存・検証・公開を保護する。競合はエラーで
終了し、後で同じ範囲を再実行する。ロックファイルを削除しない。wrapperのTTL
判定・結果記録には別のwrapperロックを使う。日付指定・再実行では正規化ticker
と日付で後勝ち。生値と調整値を別列で保持し、欠損と出来高0を区別する。
調整済み終値は配当込みリターンを表さない。

一時世代のCSVを再読して入力との一致を確認し、各ファイル・manifest・世代を
fsyncする。世代を配置して親を同期し、currentリンクを原子的に置換する。
この置換が公開点。直後の親ディレクトリfsyncに失敗するとコマンドは失敗するが、
すでに新世代が見えている場合がある。ポインタとmanifestを確認し、自動的に
巻き戻さずに再実行する。公開前の停止では旧世代を使い、残ったstage、base、
link作業ディレクトリや未参照世代を取得結果として採用しない。

last_successful_dateは全ページを受け取った日の最大値。連続した全営業日や
全銘柄の存在を証明しない。範囲内の失敗日はfailed_datesに残す。全ページの
正常な空応答は問い合わせ成功と記録できるが、休場・取引停止の証拠には
使わない。wrapperは通常、取引カレンダーとCSVの末尾を次の日の候補に使い、
通常取得と過去の未解決日の再照会を実行ごとに交互に選ぶ。取引日なのに株価行がなければ再確認を要する。
終値ストアは要求単位の成功日と未処理日も保存し、依頼範囲を指定して再開する。

既存CSVは列・日付・正規化キー・数値・OHLCを検査し、stateがあれば実測行数、
銘柄数、期間、チェックポイントを照合する。OHLCVのCSV単独は履歴だけ引き継ぐ。
終値CSVだけでは生値・調整値が識別できないため、既存キーすべてを指定価格種別で
再取得できた場合に移行する。旧stateに照会成功日の一覧がなければ、指定範囲は
再照会する。初回は空ストアから開始でき、正しいヘッダーだけのCSVも空履歴として扱う。
0バイト、異なる列、stateだけ、内容矛盾は停止する。元ファイルを保全し、
隔離コピーに対応するバックアップ一式を戻して再検証する。CSVの最大日から
チェックポイントを作らない。

単一CSVは1回openして読む。複数ファイルには
`with price_snapshot(root, BARS) as generation:`（終値はCLOSE）を使い、
その中のファイルを読む。関数と定数は jp_stock_analysis.data.price_transaction
にある。初回移行中は旧ファイルと同一バイトの基準世代を先に公開する。
旧形式の複数ファイルを読む場合もこのAPIの共有ロックを使う。

旧writerを停止してから切り替える。別名のハードリンク、非協調writerによる
直接編集、世代ディレクトリ内の書込みを避ける。バックアップはオフラインで
ストア全体（現在・過去世代、manifest、相対リンク、state、レポート）を保存する。
各更新は全量コピー・再検証し、旧世代を自動削除しない。移行時は元の履歴に
加えて基準世代と新世代、通常更新時は少なくとも新しい全量世代分の余裕が必要。
長期運用では保持世代の合計を見積もる。世代を削除する前に全readerの終了と
バックアップを確認する。試験はWSL Linuxの隔離領域。Windowsマウント、
ネットワークFS、物理電源断、媒体故障時の永続性は未検証。

### 通常の取得枠と再照会

通常起動の取得CLI呼出しは最大1回・1日分。両枠が利用できるときは交互に使い、
再照会枠は失敗日を日付順に巡回する。通常枠は取引カレンダーで次の日を選び、
すでに失敗日として管理している候補は再照会枠に任せる。成功まで取得stateの
failed_datesに残す。契約期間外と判別できる失敗は日付別に既定20時間待つ。
認証失敗・429・サーバー障害・原因不明のエラーは失敗終了し、その起動内で
別日の取得を追加しない。429に対するCLI内の既存再試行は最大2回。
forceは従来どおり昨日から今日を明示指定し、通常の枠・TTLを使わない。

.price-wrapper-schedule.json はwrapperロック下で原子的に保存する選択順と
契約期間外プローブの時刻。旧ストアでは補助ファイルなしで開始できる。
復元時に補助ファイルを失うと再試行順と待機時刻はリセットされるが、
取得済みかどうかは引き続き正本のCSVと取得stateで判断する。
日付キャッシュは全ページの銘柄・日付・価格項目を検証してから公開する。
旧キャッシュにも同じ検証を適用し、不正ならcache-onlyで失敗する。
ネットワークを明示許可した取得は当該日のキャッシュだけを再照会し、
検証成功時に原子的に置き換える。再取得失敗時は旧キャッシュを保全する。

### 取引日の空応答と再取得

日足stateの last_successful_date は全ページを検証できた照会日の最大値で、
CSVの最終日や全日取得完了の境界ではない。empty_dates は直近の有効応答が空だった日、
pending_empty_dates はそのうち取引日として再確認を要する日。後者は failed_dates
にも残り、CSVと同じ世代で確定する。HTTPエラーで再照会に失敗しても保持する。
既存株価のある日に空応答を受けても履歴は保存する。検証済みの非空応答で解消し、
有効な対象外銘柄だけなら no_universe_rows に記録する。売買不成立の有効な行は
ゼロ出来高や欠損価格を保持し、市場全体の空応答とは区別する。

wrapperは起動時点のTODAYと有効なカレンダーで判定し、当日も含めて取引日を
単日CLIに --expect-trading-day で渡す。場中・引け後で公表済みとの推定はしない。
旧stateに新しいフィールドがなければ空集合から開始し、従来のempty_datesのうち
カレンダーで確認できた取引日を再試行候補にする。休場日の空は再取得不要。
カレンダー未収録の旧空応答は履歴に残し、確定した休場や取引日と推定しない。
明示した単日が取引日だと確認済みの場合は同じCLIオプションで再照会できる。

通常枠は未解決日と検証済み対象外の日を越えて次の取引日へ進む。CSVがヘッダー
だけならstateに残る最初の照会日を探索起点にする。空応答の再試行は次回以降の
公平な再試行枠で行う。契約期間外のTTLは別途維持する。forceは従来の期間取得で、
自動的に各日を取引日と宣言しない。

日付providerは通常のallow_network=Trueでも検証済みキャッシュを使う。
refresh_empty_cache=True を明示し、ネットワークを許可した単日だけ、生応答が
空配列のキャッシュを再照会できる。wrapper経由では取引日確認と先行する空の
記録がそろった時だけ使う。cache-onlyではHTTP要求を行わない。全ページの検証後に
単独置換し、途中エラーなら以前のキャッシュを保持する。終値providerでも同じ
単日オプションが使える。生レコードが非空の取引停止日は、終値への変換後に
結果が空でも再取得対象にしない。終値の増分CLIの既定動作は従来どおり。
