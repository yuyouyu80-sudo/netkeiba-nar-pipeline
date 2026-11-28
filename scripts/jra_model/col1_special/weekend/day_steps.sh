#!/bin/bash
# 開催日 D の着順予想２に必要なデータを、決まった順にすべて作る(2026-10-11新設。10/11 は 5〜9 を回し忘れた)。
#
# 使い方: bash day_steps.sh D evening|morning|after|results
#   after(当日の最終レース後): 当日速報(1〜5着)
#   results(結果確定後、翌日〜2日後): 結果・払戻 → 日付設定を結果ありに → 検証チェーン → BOX4表示 → 精算(そろっていなければ終了コード3)
#   evening(前夜、馬柱が出たあと): 馬柱一式の取得 → 予想 → pending_factor → 3連複印の暫定(--preview) → 5〜9 → 暫定フォルダ
#   morning(当日 08:00ごろ、1R発走の前に終える。約40分): 印・オッズの取り直し → 予想 → pending_factor →
#           3連複印の正本(現行・2位の組) → まとめ処理 → 実力勝率 → 5〜9
#   5 新馬の予想  6 未勝利の予想  7 参考列(33ラップ・凡走予測・予想印/展開)  8 レースの確信度  9 外し
# どこかで失敗したら止まる。ログ: logs/day_steps_D_MODE.log(追記)
set -eo pipefail
D=${1:?D}; MODE=${2:?MODE}
PY=/c/Users/yuyou/AppData/Local/Programs/Python/Python312/python.exe
PROJ="C:/Users/yuyou/Desktop/新しい作業場所"
OLD="C:/Users/yuyou/AppData/Local/Temp/claude/c--Users-yuyou-Desktop--------/394156ad-fb7a-45bf-94f3-cbe5b6a82b5e/scratchpad"
W="$PROJ/scripts/jra_model/col1_special/weekend"
WR="scripts/jra_model/plan_2026_10_04/weekend_run.py"
export PYTHONIOENCODING=utf-8
cd "$PROJ"
exec > >(tee -a "logs/day_steps_${D}_${MODE}.log") 2>&1
step() { echo "[$(date +%H:%M:%S)] >>> $1"; }
# netKeiba からの取得が終わった瞬間にブザーで知らせる(2026-11-22 ユーザー決定。収集の会話が取得を止めて待っているため、手順全体の終わりを待たない)
fetch_done() { echo "[$(date +%H:%M:%S)] >>> 【取得終了】netKeiba からの取得が終わりました(収集の会話を再開してよい)"; powershell.exe -NoProfile -Command "[console]::beep(880,300); [console]::beep(1046,300); [console]::beep(1318,400)" >/dev/null 2>&1 || true; }
RN="$OLD/race_names_$D.csv"
# 古い作業フォルダ(Git 管理外)は一時ファイルの掃除で消えることがある(10/27・11/21)。欠けていれば控えから戻して知らせる(2026-11-21 ユーザー決定)
step "0 古い作業フォルダの点検"; $PY "$W/old_scratch_guard.py" check

page_side() {
  step "5 新馬の予想";   (cd "$OLD" && $PY predict_shinba_pending.py --date $D 2>&1 | tail -1)
  step "6 未勝利の予想"; (cd "$OLD" && $PY predict_mishoubi_pending.py --date $D 2>&1 | tail -1)
  step "7 参考列(約15〜25分)"; $PY scripts/jra_model/jra_reference_panel.py --date $D 2>&1 | tail -1
  step "8 レースの確信度"; $PY scripts/jra_model/confidence_per_race.py 2>&1 | tail -1
  step "9 外し(設定の確認つき)"; $PY "$W/check_config.py" $D; $PY "$W/run_out_marks.py" 2>&1 | tail -1  # 台帳HTMLはリポジトリ内(2026-10-16、run_out_marks.py参照)
}

case "$MODE" in
evening)
  # 手順1が途中で止まったときは、FETCH_STEPS に残りの取得だけを入れて再実行する(2026-10-17、fetch_marks が 0x40010004 で止まった)
  step "1 馬柱一式(馬柱・コーナー・予想印・馬主・調教師・騎手・血統)"
  $PY $WR --date $D --phase pre --steps ${FETCH_STEPS:-fetch_newspaper,fetch_corner_position,fetch_marks,fetch_horse_profile,fetch_trainer,fetch_jockey,fetch_pedigree} 2>&1 | grep -E "^\[" | tail -8
  fetch_done
  step "2 予想・pending_factor"; $PY $WR --date $D --phase pre --steps predict,pending_factor 2>&1 | grep -E "^\[" | tail -3
  step "3 3連複印の暫定(正本ではない)"
  $PY scripts/jra_model/col1_special/fmark_weekend.py --date $D --preview --predictions-full "$OLD/predictions_full_$D.csv" --race-names-csv "$RN" 2>&1 | tail -1
  $PY scripts/jra_model/col1_special/lifa2_weekend.py --date $D --preview --race-names-csv "$RN" 2>&1 | tail -1
  step "4 実力勝率(オッズを使わない勝率。最初の記録が正本)"; $PY scripts/jra_model/fair_odds/fair_odds_live.py --date $D --race-names-csv "$RN" 2>&1 | tail -1
  page_side
  step "10 暫定フォルダ"; $PY "$W/make_prov_dirs.py" $D "$PROJ/logs/b2l/prov_$D"
  ;;
morning)
  step "1 予想印の取り直し"; $PY scripts/fetch_marks.py --date $D 2>&1 | grep -E "refreshed marks:|Failed" || true
  step "2 オッズ・人気・馬体重の取り直し"; $PY scripts/refresh_bias.py --date $D 2>&1 | tail -1
  fetch_done
  step "3 予想・pending_factor(約22分。印に依存する列があるので必ず作り直す)"
  $PY $WR --date $D --phase pre --steps predict,pending_factor 2>&1 | grep -E "^\[" | tail -3
  step "4 3連複印の正本(現行・col1_live)"; $PY $WR --date $D --phase pre --steps fmark_weekend,col1_live 2>&1 | grep -E "^\[|races=" | tail -4
  step "4b 2位の組の正本"; $PY scripts/jra_model/col1_special/lifa2_weekend.py --date $D --race-names-csv "$RN" 2>&1 | tail -1
  step "4c まとめ処理(忘れるとページに当日の2位の組が出ない)"; $PY scripts/jra_model/col1_special/lifa2_merge_stages.py 2>&1 | tail -1
  step "4d 実力勝率(最初の記録が正本。既にあれば何もしない)"; $PY scripts/jra_model/fair_odds/fair_odds_live.py --date $D --race-names-csv "$RN" 2>&1 | tail -1
  page_side
  ;;
after)
  # 当日の最終レース後(16:45〜)。db.netkeiba.com の確定結果は1〜2日遅れるので、race.netkeiba.com の速報(1〜5着)を先に出す
  # (jra_daily_reflect.py の手順。10/10・10/11 は抜けていた)
  step "1 当日速報(1〜5着)"; $PY scripts/fetch_quick_result.py --date $D 2>&1 | tail -1
  fetch_done
  ;;
results)
  # 結果確定後(開催の翌日〜2日後。db.netkeiba.com の反映が1〜2日遅れる)。着順・複勝払戻・3連複の結果・BOX回収率をページに出す
  step "1 結果・払戻の取得"; $PY scripts/run_pilot.py --date $D 2>&1 | grep -E "Failed|written|success" | tail -3 || true
  fetch_done
  n_res=$($PY -c "import pandas as p,sys; d=p.read_csv(r'$PROJ/data/race_results/${D:0:4}/$D.csv',dtype=str); print(d['race_id'].nunique())" 2>/dev/null || echo 0)
  n_all=$($PY -c "import pandas as p; print(len(p.read_csv(r'$RN',dtype=str)))")
  if [ "$n_res" -lt "$n_all" ]; then echo "まだ結果が全部そろっていない($n_res/$n_all レース)。翌日以降にもう一度 results を実行する"; exit 3; fi
  step "2 ページの日付設定を「結果あり」に"; $PY "$W/check_config.py" $D --results
  step "3 結果の検証チェーン(BOX回収率・確信度など)"; $PY scripts/jra_verify_results.py --date $D --skip-fetch 2>&1 | tail -3
  step "4 BOX4表示"; (cd "$OLD" && $PY jra_box4_display.py 2>&1 | tail -1)
  step "5 3連複印の精算・週次台帳"; $PY $WR --date $D --phase post --steps fmark_settle,ledger 2>&1 | grep -E "^\[" | tail -3
  step "6 実力勝率の精算"; $PY scripts/jra_model/fair_odds/fair_odds_settle.py 2>&1 | tail -1
  ;;
*) echo "MODE は evening / morning / after / results"; exit 2 ;;
esac
step "完了 $D $MODE"
ls -la --time-style=+%H:%M "$OLD/predictions_shinba_$D.csv" "$OLD/predictions_mishoubi_$D.csv" "$OLD/reference_panel_$D.csv" 2>&1 | awk '{print $6, $7}'
