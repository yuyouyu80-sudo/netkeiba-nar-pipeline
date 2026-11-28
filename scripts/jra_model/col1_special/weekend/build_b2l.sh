#!/bin/bash
# 着順予想２(B2L、claude.ai/artifact/B2LhrcnJWmeuoSKWmDeEUe)の組み立て → 公開前の検査2つ(2026-10-11、会話の一時フォルダから移して標準化)。
# 公開は Claude が Artifact ツールで行う。検査が1つでも不合格なら終了コード1(公開しない)。
#
# 使い方: bash build_b2l.sh TAG D MODE [EXPECT_STAGE]
#   MODE=canon : 正本(2位の組=lifa2/effective、現行=col1_special)。朝・11:00・12:00の版
#   MODE=prov  : 前夜の暫定版(make_prov_dirs.py で作った $OUTDIR/prov_D/f2・cur を使う)
#   EXPECT_STAGE: 2位の組の印の段階に含まれるべき文字(例: 朝の記録 / 11:00まで / 12:00まで)。暫定版は「暫定」
# 出力: logs/b2l/b2l_TAG.html(リポジトリ内・git管理外。会話が終わっても消えず、そのまま公開できる)
set -eo pipefail
TAG=${1:?TAG}; D=${2:?D}; MODE=${3:?MODE}; STAGE=${4:-}
PY=/c/Users/yuyou/AppData/Local/Programs/Python/Python312/python.exe
PROJ="C:/Users/yuyou/Desktop/新しい作業場所"
OLD="C:/Users/yuyou/AppData/Local/Temp/claude/c--Users-yuyou-Desktop--------/394156ad-fb7a-45bf-94f3-cbe5b6a82b5e/scratchpad"
W="$PROJ/scripts/jra_model/col1_special/weekend"
OUTDIR="$PROJ/logs/b2l"; mkdir -p "$OUTDIR"
case "$MODE" in
  canon) F2="$PROJ/data/jra_pipeline/col1_special/lifa2/effective"; CUR="$PROJ/data/jra_pipeline/col1_special" ;;
  prov)  F2="$OUTDIR/prov_$D/f2"; CUR="$OUTDIR/prov_$D/cur"; [ -d "$F2" ] || { echo "NG $F2 がない(make_prov_dirs.py $D $OUTDIR/prov_$D を先に)"; exit 1; } ;;
  *) echo "MODE は canon か prov"; exit 2 ;;
esac
export PYTHONIOENCODING=utf-8
T="$OUTDIR/tmp_$TAG"; mkdir -p "$T"
step() { echo "[$(date +%H:%M:%S)] >>> $1"; }
cd "$PROJ"
step "設定の確認 $D";  $PY "$W/check_config.py" $D
# 12:00版(購入に使う版)の指数は固定し、あとの組み立てでも購入時の値を使う(2026-10-18、s6_race_scores.py の --freeze)。
# 固定するのは開催日当日の 12:30(購入の締切)より前に組み立てた正本の 12:00版だけ。夜の当日速報の版(同じく「12:00まで」)では固定しない
# 11:30より前(試しの組み立てなど)も固定しない。12:30を過ぎて固定がまだ無いときは、購入時の値が残らないので警告する(2026-10-18 レビュー)
FREEZE=""; NOW=$(date +%H:%M)
if [ "$MODE" = "canon" ] && [ "$STAGE" = "12:00まで" ] && [ "$(date +%Y%m%d)" = "$D" ]; then
  if [[ ! "$NOW" < "11:30" ]] && [[ "$NOW" < "12:30" ]]; then FREEZE="--freeze"
  elif [[ ! "$NOW" < "12:30" ]] && [ ! -f "$PROJ/analysis/arere_2026_10_05/out_scores/frozen/scores_$D.json" ]; then
    echo "警告: 12:30を過ぎたため、購入時の指数を固定しません(frozen/scores_$D.json が無い)。あとの組み立てでは購入時と違う判定が出ることがあります"
  fi
fi
step "s6 指数 $D";     $PY analysis/arere_2026_10_05/s6_race_scores.py $D $FREEZE 2>&1 | grep -v Categorical | tail -2
cd "$OLD"
step "build std";      FMARK_DIR="$CUR" $PY build_artifact.py > "$T/build_std.log" 2>&1; cp prediction_report.html "$T/pr_std.html"
step "build v2";       FMARK_DIR="$F2" REPORT_VARIANT=2 $PY build_artifact.py > "$T/build_v2.log" 2>&1; grep -E "NET登録|列ごと|warn" "$T/build_v2.log" | cut -c1-100 || true
export FMARK_DIR="$F2"
step "weekend_chain";  $PY "$W/weekend_chain.py" "$T/pr_std.html" "$T/t_std.html" 2>&1 | grep -E "pending_factor|done" | cut -c1-120
cd "$PROJ"
step "make_report2";   $PY data/jra_pipeline/col1_special/make_report2_2026_10_01.py "$T/t_std.html" "$OLD/prediction_report2.html" "$T/t_v2.html" 2>&1 | tail -1 | cut -c1-80
step "arere";          $PY analysis/arere_2026_10_05/inject_arere_strip.py "$T/t_v2.html" "$T/t_ar.html" | tail -1
step "skip_badge";     $PY scripts/jra_model/col1_special/inject_skip_badge.py "$T/t_ar.html" "$T/t_sk.html" --rule f2 --also-cur-dir "$CUR" | tail -1
step "tidy";           $PY scripts/jra_model/col1_special/inject_v2_tidy.py "$T/t_sk.html" "$T/t_td.html" >/dev/null
step "auto_status";    (cd scripts/jra_model/col1_special && $PY -c "
import auto_status as A
o=A.inject(open(r'$T/t_td.html',encoding='utf-8').read()); open(r'$T/t_as.html','w',encoding='utf-8',newline='\n').write(o)")
step "skip_badge(2回目)"; $PY scripts/jra_model/col1_special/inject_skip_badge.py "$T/t_as.html" "$T/t_s2.html" --rule f2 --also-cur-dir "$CUR" | tail -1
step "timetable";      $PY scripts/jra_model/col1_special/inject_timetable.py "$T/t_s2.html" "$T/t_tt.html" | tail -1 | cut -c1-30
# 2026-10-11 ユーザー指示: NET登録ボタン・見出し左の購入バッジ・枠の理由の行は不要(検査用の中身は表示されない形で残す)
step "不要表示の削除"; $PY scripts/jra_model/col1_special/inject_b2l_trim.py "$T/t_tt.html" "$OUTDIR/b2l_$TAG.html"
# 2026-11-03 ユーザー指示: 2位の組・現行の下に「秋限定DL(DL+秋+③)」の枠(朝の記録が無い日のカードには出ない。検査1とは混ざらない作り)
step "秋限定DLの枠";   $PY analysis/autumn_dl_2026_10_23/inject_dl_box.py "$OUTDIR/b2l_$TAG.html" "$OUTDIR/b2l_$TAG.html" | tail -1
# 2026-11-06 ユーザー指示: 外し5種・BOX来ない指数・凡走予測は表示しない(要素は display:none で残すので検査はそのまま)
step "昔の指標を外す"; $PY "$W/inject_old_index_off.py" "$OUTDIR/b2l_$TAG.html" "$OUTDIR/b2l_$TAG.html" | tail -1
rc=0
step "検査1 印と記録の突き合わせ"; $PY "$W/check_page_live.py" "$OUTDIR/b2l_$TAG.html" "$F2" "$CUR" > "$T/check_live.txt" 2>&1 || rc=1
grep -E "^不一致" "$T/check_live.txt" || true; grep -E "^  20" "$T/check_live.txt" | head -20 || true
step "検査2 部品の抜け";       $PY "$W/check_b2l_complete.py" "$OUTDIR/b2l_$TAG.html" $D ${STAGE:+--expect-stage "$STAGE"} || rc=1
# 同じページに載っている、結果がまだの他の開催日(前日など)も同じ検査を通す
for D2 in $($PY -c "
import re; t=open(r'$OLD/build_artifact.py',encoding='utf-8').read()
print(' '.join(d for d in re.findall(r'\"date\": \"(\d{8})\".*?\"results\": False', t) if d != '$D'))"); do
  step "検査2 部品の抜け(結果がまだの $D2)"; $PY "$W/check_b2l_complete.py" "$OUTDIR/b2l_$TAG.html" $D2 || rc=1
done
if [ $rc -eq 0 ]; then step "合格 → 公開してよい: $OUTDIR/b2l_$TAG.html"; else step "不合格 → 公開しない(上の NG / 不一致を直す)"; fi
exit $rc
