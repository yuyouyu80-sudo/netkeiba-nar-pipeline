# -*- coding: utf-8 -*-
"""「外し」チップ(build_out_marks.py、別の会話のscratchpad)を、台帳HTMLの置き場所だけ差し替えて動かす(2026-10-16)。

build_out_marks.py は5つの低的中率台帳の HTML を、別の会話の tool-results(Artifact read の一時保存)から読んでいた。
その一時保存が 2026-10-16 08:42 に消え、10/17 の前夜作業の手順9が FileNotFoundError で止まった。
そこで台帳の公開ページを読み直してリポジトリ内 data/jra_pipeline/out_marks_ledgers/ に保存し、
ここでは関数を呼ぶだけにする(元のスクリプトは書き換えない)。

台帳と保存ファイル(公開ページ):
  外し     単勝的中率0%台帳     EqPRKDjHwoNZjxGmsF1sHc → tansho_0pct.html
  複外     複勝的中率5%未満台帳 53o45tRFvSXtAQFcgBQTDU → fukusho_5pct.html
  W外し    ワイド的中率0%台帳   TWdbkDhbCAdf16fycNz9Uc → wide_0pct.html
  馬連外し 馬連的中率0%台帳     UptpvcRKZmjvujznjnCruH → umaren_0pct.html
  3連複外し 3連複的中率0%台帳   5XFwNbAaQsFQuhp5YnRcBP → sanrenpuku_0pct.html
単勝・ワイド・馬連・3連複は元の一時保存より新しい版(09-16 の再公開)だが、build_out_marks.py が使う
「的中率0%のパターン」は台帳の追記どおり変わっていない。切り替え時に、既存の開催日の結果が前と一致することを確かめた。
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[4]
OLD = Path(r"C:/Users/yuyou/AppData/Local/Temp/claude/c--Users-yuyou-Desktop--------/394156ad-fb7a-45bf-94f3-cbe5b6a82b5e/scratchpad")
LED = PROJ / "data" / "jra_pipeline" / "out_marks_ledgers"
FILES = {"外し": "tansho_0pct.html", "複外": "fukusho_5pct.html", "W外し": "wide_0pct.html",
         "馬連外し": "umaren_0pct.html", "3連複外し": "sanrenpuku_0pct.html"}

# 2026-11-03: OLD の build_out_marks.py の写し(legacy/)を使う(ユーザー決定「写しで動かす」)。OLD は使わない
sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))
import build_out_marks as B  # noqa: E402

for k, fn in FILES.items():
    _, title, flt = B.ARTIFACT_FILES[k]
    B.ARTIFACT_FILES[k] = (str(LED / fn), title, flt)

if __name__ == "__main__":
    B.main()
