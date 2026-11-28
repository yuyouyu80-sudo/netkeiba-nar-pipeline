# -*- coding: utf-8 -*-
"""着順予想２から昔の指標の表示を外す(2026-11-06 ユーザー指示「P1P2ともに表示を外してください」)。

外すもの(昔の指標の見直し P1「昔の指標の数え上げ」DHc4PnLE… で扱った3つ):
  - 外し5種のチップ(.out-chip: 外し・複外・W外し・馬連外し・3連複外し)
  - BOX来ない指数(score 欄の下段 .boxout-num と、見出しの「下段=来ない指数」)
  - 凡走予測 K=3〜8 の列(見出しと、各行の c-ref のうち後ろにもう1つ c-ref が続くもの。後ろの方は「予想印・展開」で残す)
  33ラップは今のページに列が無い。

要素は消さずに display:none にする(10/11 の inject_b2l_trim.py と同じ考え方)。検査1・検査2と表示の正本
(b2l_display_baseline.json)は要素の有無を見ているので、そのまま合格する。3連複印の選び方(現行の3列目で
「外し」「他★」の馬を除く等)は変えない。表示だけ。
使い方: python inject_old_index_off.py IN.html OUT.html
"""
import re
import sys

MARK = "<!-- old-index-off 2026-11-06 -->"
CSS = MARK + """
<style>
/* 2026-11-06 ユーザー指示: 外し5種・BOX来ない指数・凡走予測は表示しない(要素は検査のために残す) */
.out-chip, .boxout-num, .old-off { display: none !important; }
</style>
"""
TH_HAN = '<th>凡走予測 K=3〜8<span class="th-note">参考・未採用</span></th>'
TH_KONAI = '<span class="th-note">下段=来ない指数</span>'
TD_PAIR = re.compile(r'<td class="c-ref">(?=(?:(?!</td>).)*</td>\s*<td class="c-ref">)', re.S)


def main():
    src, out = sys.argv[1], sys.argv[2]
    t = open(src, encoding="utf-8").read()
    if MARK in t:
        print("既に適用済み", src)
        open(out, "w", encoding="utf-8", newline="\n").write(t)
        return
    n_th, n_kn = t.count(TH_HAN), t.count(TH_KONAI)
    t = t.replace(TH_HAN, TH_HAN.replace("<th>", '<th class="old-off">', 1))
    t = t.replace(TH_KONAI, '<span class="th-note old-off">下段=来ない指数</span>')
    t, n_td = TD_PAIR.subn('<td class="c-ref old-off">', t)
    i = t.find("</style>")   # ページは <title><style>… で始まり </head> が無い。最初の style の直後に足す
    if i < 0:
        sys.exit("NG </style> が無い")
    i += len("</style>")
    t = t[:i] + "\n" + CSS + t[i:]
    open(out, "w", encoding="utf-8", newline="\n").write(t)
    print(f"昔の指標の表示を外した: 凡走予測の見出し {n_th}・列 {n_td}、来ない指数の見出し {n_kn}、"
          f"外しチップ {t.count('class=\"out-chip')}・来ない指数 {t.count('class=\"boxout-num')}(非表示)")


if __name__ == "__main__":
    main()
