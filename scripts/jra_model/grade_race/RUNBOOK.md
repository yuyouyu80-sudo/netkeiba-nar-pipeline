# 重賞特別予想の標準手順(G1〜G3、週末で1ページ)

2026-11-02 制定(第1号 天皇賞(秋)2026)、**2026-11-05 改訂**: ユーザー決定「今週末G1G2G3特別ページ(週末で1ページ)・重みは G1〜G3 で学習」と、
競馬予想家・シニアエンジニアのレビュー(プラン `C:/Users/yuyou/.claude/plans/grade-weekend-g1g3-v4.md` 第5版)を反映。
**重賞ページはこの手順と `run_grade.py --weekend 土曜` だけで回す。** 会話の一時フォルダに手順用のスクリプトを作らない。

- コード: `scripts/jra_model/grade_race/`(設定 `config.json` は凍結。変えるときは version を上げて `_history` に理由。**結果を見て物差しを替えない**)
- 系統表: `races.json`(レースごとの過去 race_id・条件・同種レース・前走レースの一覧・今年の race_id・号)
- 週末の記録: `data/jra_pipeline/grade_race/weekends.json`(対象・照合の有無・系統表に無い重賞・固定した学習・公開先・公開した版)
- レースの記録: `data/jra_pipeline/grade_race/{race_id}/`
  - `check_{stage}.json`(検査の合否とページの sha)→ 合格したときだけ凍結 `prediction_{stage}.json`(上書きしない)+ 凍結したページの写し `page_{stage}_frozen.html`・入力の写し `trends_{stage}.json`・`weights_{stage}.json`
  - 結果 `result.json`・`page_result.html`(凍結した当日版の写しに結果欄を足したもの、sha を result.json に記録)
- 全重賞の台帳: `data/jra_pipeline/grade_race/ledger.csv`(1頭1行、評価は当日版の凍結)
- 週末ページ: `data/jra_pipeline/grade_race/weekend_{土曜}/page.html`(凍結しない、凍結済みの版だけを並べる)。公開用の写し `logs/grade_race/publish/weekend_{土曜}_{時刻}.html`
- **公開ツールは作業フォルダ内のファイルを「ハードリンクが複数」として拒む**ので、公開の直前に会話の一時フォルダ(scratchpad)へ `cp` してから公開する

## 1週間の流れ(土曜を SAT、例 20261107)

| いつ | すること | コマンド |
|---|---|---|
| 週の前半(月〜木) | 今週末の G1〜G3 を洗い出し、系統表に無ければ足す(数字を見る前に pool・前走一覧を決める) | `find_past_races.py --around SATの日付(YYYY-MM-DD)` → `--name レース名` → races.json(下の「系統表に足す」) |
| 週の前半 | 準備状況 | `run_grade.py --list` |
| 金曜の夜 | 週末手順の `day_steps.sh SAT evening` が終わったら(**重賞ページを回す会話が担当、2026-11-05 ユーザー決定**。先に他の会話で動いていないことを確かめる) | `run_grade.py --weekend SAT --stage provisional` → 週末ページを新規公開 → 索引登録 |
| 土曜の朝 | `day_steps.sh SAT morning` とモデルの記録(秋DL 07:00、finish_v4・G* 09:30、BOX順番 09:35)のあと | `run_grade.py --weekend SAT --stage raceday --date SAT` → 同じURLへ |
| 土曜の夜 | 19:00 の速報のあと土曜の照合。`day_steps.sh 日曜 evening` のあと日曜の暫定版 | `--stage settle --date SAT` → `--stage provisional --date 日曜` → 同じURLへ |
| 日曜の朝 | 当日版 | `--stage raceday --date 日曜` → 同じURLへ |
| 日曜の夜 | 照合 | `--stage settle --date 日曜` → 同じURLへ |
| 1〜2日後 | 確定結果(run_pilot)が入ったら照合をやり直す(台帳のそのレースの行が置き換わる) | `--stage settle` → 同じURLへ |

- **締切: 当日版は発走1時間前まで。** 遅れそうなら先に報告する。週末手順(着順予想２の09:50確認・12:00版)のほうを優先する。
- 学習は週末の最初の provisional で1回(G1〜G3、約10分)。weekends.json に記録したファイルに週末の間は固定する(結果や調教が増えても重みは動かない)。
- 1レースは約5分(結果の読み込みが2回)。1レースが失敗しても次のレースへ進み、最後に一覧を出して終了コード1。`--race KEY` で1レースだけやり直せる。
- 金曜の夜の日曜分は馬柱が無いので「傾向だけ」の欄になる(凍結・検査なし)。
- **並行して回さない**(races.json・weekends.json を書く)。
- **凍結済みのレースはやり直さない**(prediction_{stage}.json があれば飛ばす)。どうしても作り直すときは、凍結を消す前にユーザーに相談する。
- レース名を3連複印の記録で照合できていない版は凍結しない。記録が無いまま凍結する必要があるときだけ、確かめたうえで `--allow-unverified`。
- 凍結ごとに `frozen_manifest.jsonl` に追記され、そのときのコード一式が `_code/{code_sha}/` に写される(コードは Git 管理外のため)。

## 各段の中身(run_grade.py --weekend)

0. **洗い出し**: 3連複印の記録(`weekend_fmark_preview_{D}.json`、当日は `weekend_fmark_{D}.json`)のレース名を、過去5年の G1〜G3 の名前と照合。
   - 系統表にあるのにその日のレースに無い/名前が違う → **止まる**(race_id を直す)
   - 系統表に無い重賞らしい名前 → weekends.json の `not_in_lineage` に書き、ページに「系統表に無いので載せていない重賞」と出す。足すかどうかは時間と相談(足すなら races.json → やり直し)
   - 11R の名前を一覧で出すので目でも確かめる。記録がまだ無い日(金曜夜の日曜分)は未照合で進む
1. **学習**: weekends.json に `learn_file` が無ければ `factor_weights.py --learn-only` → 記録
2. **レースごと**(provisional / raceday): 馬柱が無ければ `build_trends` だけ。あれば レース名の照合 → `build_trends` → `factor_weights --pin` → `build_page` → `check_grade_page`(不合格なら凍結しない)→ `build_page --freeze`
   - 検査: 頭数・版の表示・馬柱の時刻・過去の期待値の合計3・今年の見込み3着内の合計3・単勝オッズの欠けなし・モデル値が全馬にある・レース名・重みの馬柱時刻。当日版は予定のモデルが1つでも記録なしなら止まる(タスクの記録を確かめ、無いままでよければ `--allow-missing-models`)
   - settle: `settle_grade`(結果は確定 `data/race_results` を優先、無ければ速報 `data/intraday_results`。確定オッズからの見込み Ep_final も台帳へ)
   - 結果ページでは当てはまり表に「最終」(合計+1以上✓・−1以下✗・0は−)と「結果」(着順)の列を足す(2026-11-07 ユーザー決定。予想の値は変えない)
3. **週末ページ**: `build_weekend_page.py`(凍結済みの版だけを区切りの印で切り出して並べる。因子の重要度は1回だけ)→ HTML の閉じ忘れ検査 → 公開用の写し

## 公開と索引

- 週末ごとに1つの Artifact。`publish_files`(`as: index.html`、`path`: 公開用の写しを scratchpad へ `cp` したもの)。初回(金曜夜)は新規、以降は `get_artifact` で今の版を base_version に。
- 初回の公開のあと:
  1. `run_grade.py --set-weekend-artifact --weekend SAT --slug <slug> --url https://claude.ai/artifact/<shortid> --index-id grade-weekend-SAT`
  2. 索引へ登録(棚 s5「重賞特別予想」、系列 5-1):
     ```
     python scripts/report_index/register_page.py --id grade-weekend-SAT --url <URL> --title "今週末のG1・G2・G3特別ページ YYYY-MM-DD・DD" --shelf s5 --line 5-1 \
         --lifecycle active --verdict ref --summary "70字以内" --session <会話IDの先頭8桁> --session-name "<会話の名前>"
     ```
     → 公開中の索引の版(`get_artifact`)が `data/report_index/published/last.version` と同じなら `build_index.py --live data/report_index/published/last.html`
     (違えば `read_artifact` で読んで保存したHTML)。エラーなら公開しない → `data/report_index/build/index.html` を scratchpad へ写して索引のURLへ公開 → `build_index.py --mark-published <版ID>`(正本は `scripts/report_index/README.md`)
- **公開するたびに** `run_grade.py --record-publish --weekend SAT --version <版ID> --file <公開した写し>`(いつ何を見せたかを残す)
- 結果が出たら、索引のカードの要約に結果を一言足してよい。
- 第1号の天皇賞(秋)2026 は単独ページ(`AyDhoFDxaLZhMWmB9Q3u3u`)のまま。週末ページの「これまでの重賞の結果」から元のページへリンクする。

## 系統表に足す(新しいレース)

1. `find_past_races.py --around <土曜の日付>` で去年の同じ時期の G1〜G3 と、系統表の有無を見る
2. `--name <レース名>` で過去15回の race_id。★(格・場・芝ダ・距離が違う年)と「無い年」を確かめ、違う年は `notes` に書く(代替開催、昇格など)
3. races.json に書く項目:
   - `title`(結果データの表記から第N回・格を外した形。3連複印の記録のレース名と照合される)・`grade`・`venue`・`surface`・`distance`・`condition`
   - `handicap: true`(ハンデ戦だけ。斤量の表が足される)
   - `pool`: 同種レース(場・芝ダ・距離の幅・格・`age_group` = 2歳/3歳/古馬混合・`exclude_female_only`)。**数字を見る前に決める**。`venue: null` で場を問わない。10レース未満なら止まる
   - `prev_race_keys`: 前走のレース名の一覧(JRAの主な前哨戦。地方交流・海外は採点に使わないので入れても当たらない)。`prev_race_fallback: "class"`
   - `past`・`notes`・`pace_exclude_years`
   - `target: {年: race_id}`・`target_date`・`target_verified: {年: false}`・`issue: {年: 通し番号}`
   - 今年の race_id は「開催回・日目」を前の週の結果から推して書き、run_grade の照合で確かめる
4. 牝馬限定戦は `pool.exclude_female_only: false` にして牝馬限定の同種レースを使う。障害の重賞は対象外

## 物差しの決まり(config 2026-11-05a)

- 採点(該当表・重み)の前走は全年で **JRAの最後の出走**。地方交流・海外の前走は馬柱から表示だけ(過去の年は馬柱が無く、定義をそろえるため)
- 前走の格と着順は **今回のレースと比べた格上/同格/格下 × 1着/2〜3着/4着以下**。2歳戦は 前走 重賞/1勝・OP/新馬・未勝利 × 1着/2着以下
- 過去の年の「同じ場の実績」は、その年に実際に行われた場で判定(代替開催)。JRAの出走記録が無い馬は不明
- 2歳戦: 年齢・リピーターは全馬同じ区分になるので「対象外」(合計に入れない)
- ハンデ戦: 斤量(トップハンデとの差)の表を足す。同種レースの比は使わず、人気どおり(1.0)へ寄せる
- 重みの学習: 全JRA平地 G1〜G3(2014〜前年)。格(G2・G3)・2歳戦・ダートの層ごとに人気の見込みの切片と傾きを先に直してから因子を測る。枠・脚質はダートだけの項も
- 過去の馬柱(説明用)が欲しいときは収集用の会話へ依頼する。無くても回る

## 判定(事前宣言、config の ledger_declaration)

評価は当日版の凍結。当たりは3着以内、比べる相手は人気(当日朝のオッズからの見込み。確定オッズからの Ep_final は参考)。指標は合計スコアの人気補正後の係数と、合計スコア帯ごとの3着内/見込みの並び。
**台帳が50レースに達するまでは記述だけ**(1レースの当たり外れで判断しない)。判定は G1〜G3・版を問わず全部を合わせ、格・芝ダ・2歳・ハンデの内訳は記述だけ(2026-11-05 追記)。

## 通し試験

去年の週末で試すときは、記録の場所と系統表を環境変数で一時フォルダへ切り替える(本番の記録を汚さない):
```
GRADE_RACE_DIR=<scratchpad>/sandbox/grade_race GRADE_RACES_JSON=<scratchpad>/sandbox/races.json python scripts/jra_model/grade_race/run_grade.py --weekend 20251108 --stage provisional
```
(races.json の写しで target を去年の race_id・日付にしておく。学習のキャッシュ・経験表は本番と同じ場所を使う=鍵つき)
