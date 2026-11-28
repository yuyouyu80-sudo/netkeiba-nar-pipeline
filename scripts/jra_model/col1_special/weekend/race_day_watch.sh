#!/bin/bash
# 開催日の 11:00・12:00 更新の見張り(2026-10-11新設。10/11 は12:00更新が11:51に止まったのに、ファイルの有無だけを
# 12:20まで待つ見張りだったため21分気づかなかった)。Claude がバックグラウンドで起動し、終わった時点で知らせを受ける。
#
# 使い方: bash race_day_watch.sh D HHMM DEADLINE     例: bash race_day_watch.sh 20261017 1200 12:08
#   終了コード 0 = 更新(lifa2/weekend_fmark_D_sHHMM.json)とまとめ処理(effective)が出た → すぐ組み立てる
#              2 = タスクが終わったのに更新が無い(途中で止まった)→ すぐ手で再実行し、ユーザーへ知らせる
#              3 = DEADLINE を過ぎても出ない → すぐユーザーへ知らせる(代わりの方法は勝手に進めない)
D=${1:?D}; HHMM=${2:?HHMM}; DEADLINE=${3:?DEADLINE}
PROJ="C:/Users/yuyou/Desktop/新しい作業場所"
STAGE="$PROJ/data/jra_pipeline/col1_special/lifa2/weekend_fmark_${D}_s${HHMM}.json"
EFF="$PROJ/data/jra_pipeline/col1_special/lifa2/effective/weekend_fmark_${D}.json"
TASK="netkeiba_intraday_${HHMM}"
echo "[$(date +%H:%M:%S)] 見張り開始 $TASK → $(basename "$STAGE")(期限 $DEADLINE)"
seen_running=0
while true; do
  if [ -f "$STAGE" ] && [ "$EFF" -nt "$STAGE" ]; then
    echo "[$(date +%H:%M:%S)] 更新とまとめ処理が出た"; ls -la --time-style=+%H:%M:%S "$STAGE" "$EFF" | awk '{print $6, $7}'; exit 0
  fi
  st=$(powershell -NoProfile -Command "\$t=Get-ScheduledTaskInfo -TaskName $TASK; \"\$((Get-ScheduledTask -TaskName $TASK).State)|\$(\$t.LastRunTime.ToString('yyyyMMdd'))|\$(\$t.LastTaskResult)\"" 2>/dev/null | tr -d '\r')
  state=${st%%|*}; rest=${st#*|}; lastday=${rest%%|*}; res=${rest#*|}
  [ "$state" = "Running" ] && seen_running=1
  if [ "$lastday" = "$D" ] && [ "$state" != "Running" ] && [ ! -f "$STAGE" ] && { [ $seen_running -eq 1 ] || [ "$res" != "267011" ]; }; then
    echo "[$(date +%H:%M:%S)] タスクが終わったのに更新が無い(状態 $state、終了コード $res)"; tail -4 "$PROJ/logs/intraday_auto_${D}.log" | cut -c1-160; exit 2
  fi
  if [[ "$(date +%H:%M)" > "$DEADLINE" ]]; then
    echo "[$(date +%H:%M:%S)] 期限 $DEADLINE を過ぎても更新が無い(タスク $st)"; tail -4 "$PROJ/logs/intraday_auto_${D}.log" | cut -c1-160; exit 3
  fi
  sleep 30
done
