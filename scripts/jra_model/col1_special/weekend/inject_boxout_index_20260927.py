# -*- coding: utf-8 -*-
"""本番「JRA 馬柱データ予想」レポートの各馬scoreセルの下に、BOX来ない指数を色違いで
追記する(2026-09-27、9/27追加に伴う再適用。inject_boxout_index_20260926.pyと同じロジックだが、
pending_factor_20260926.jsonとpending_factor_20260927.jsonの両方をマージする点が異なる)。
"""
import re
import json
import pathlib

JRA_SCRATCH = pathlib.Path(
    r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------"
    r"\394156ad-fb7a-45bf-94f3-cbe5b6a82b5e\scratchpad"
)
SRC = JRA_SCRATCH / "prediction_report.html"
# 2026-10-11: 会話の一時フォルダからリポジトリへ移した(会話が終わっても消えないように)
RAW_IDX = pathlib.Path(r"C:\Users\yuyou\Desktop\新しい作業場所\data\jra_pipeline\col1_special\weekend\boxout_index_raw_2026_09_25.json")
PENDING_FACTOR_PATHS = [
    pathlib.Path(r"C:\Users\yuyou\Desktop\新しい作業場所\data\jra_pipeline\pending_factor_20260926.json"),
    pathlib.Path(r"C:\Users\yuyou\Desktop\新しい作業場所\data\jra_pipeline\pending_factor_20260927.json"),
]
OUT = pathlib.Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------\904b9395-7511-4618-878e-3d211a238f9f\scratchpad\jra_report_20260927_step1_boxout.html")

with open(RAW_IDX, encoding="utf-8") as f:
    raw = json.load(f)
idx_lookup = {(r["race_id"], int(r["umaban"])): r["boxout_index"] for r in raw}
print(f"loaded {len(idx_lookup)} (race_id,umaban) -> boxout_index entries (376レース backtest)")

n_pf_added = 0
for pf_path in PENDING_FACTOR_PATHS:
    pf = json.loads(pf_path.read_text(encoding="utf-8"))
    for rid, rdata in pf.items():
        if rdata.get("race_type") != "normal":
            continue
        for h in rdata["horses"]:
            bx = h.get("boxout_index")
            if bx is None:
                continue
            idx_lookup[(rid, int(h["umaban"]))] = bx
            n_pf_added += 1
    print(f"added entries from {pf_path.name} (cumulative {n_pf_added})")

html = SRC.read_text(encoding="utf-8")
print(f"source html: {len(html)} chars")

RACE_RE = re.compile(
    r'<article class="race-card" id="race-(\d+)"[^>]*>(.*?)</article>',
    re.DOTALL,
)
ROW_RE = re.compile(
    r'(<td class="c-waku">.*?<td class="c-uma">(\d+)</td>.*?<td class="c-ninki">(\d+)人気</td>.*?)'
    r'(<td class="c-score">\s*<div class="score-bar"><div class="score-bar-fill"[^>]*></div></div>\s*<span class="score-num">(\d+)</span>\s*)(</td>)',
    re.DOTALL,
)

n_races = 0
n_rows = 0
n_full = 0
n_fallback = 0


def process_race_safe(m):
    full_open_tag_end = m.group(0).index(">") + 1
    open_tag = m.group(0)[:full_open_tag_end]
    body = m.group(2)
    race_id = m.group(1)
    global n_races
    n_races += 1
    ninki_vals = sorted({int(x) for x in re.findall(r'<td class="c-ninki">(\d+)人気</td>', body)})
    n_field = len(ninki_vals)

    def process_row(rm):
        global n_rows, n_full, n_fallback
        n_rows += 1
        prefix, umaban, ninki, score_block, score_num, td_close = rm.groups()
        umaban_i = int(umaban)
        key = (race_id, umaban_i)
        if key in idx_lookup:
            idx_val = round(idx_lookup[key])
            title = ("BOX来ない指数(参考・検証中、「外れ馬券モデル検証記録」Artifact参照): "
                     "0=来やすい〜100=来なさそう(3着以内に入らなさそう)。376レースの統一ランキングモデルによる本採用値。"
                     "10分位キャリブレーションで上位10%は実際の複勝的中率2.8%まで低下することを確認済み。本番score/pred_rankには未使用。")
            n_full += 1
        else:
            ninki_i = int(ninki)
            idx_val = round((ninki_i - 1) / (n_field - 1) * 100) if n_field > 1 else 0
            title = ("BOX来ない指数(参考・検証中、簡易版): 新馬戦・未勝利戦は本採用モデルの対象外のため、"
                     "このレース内の人気順位のみから簡易計算(人気が下位ほど高い指数)。"
                     "通常戦の本採用値とは精度が異なる点に留意。本番score/pred_rankには未使用。")
            n_fallback += 1
        badge = f'<span class="boxout-num" title="{title}">来ない{idx_val}</span>'
        return prefix + score_block + badge + td_close

    new_body = ROW_RE.sub(process_row, body)
    return open_tag + new_body + "</article>"


html2 = RACE_RE.sub(process_race_safe, html)
print(f"races processed: {n_races}  rows processed: {n_rows}  (full={n_full}, fallback={n_fallback})")

before = html2.count("<th>score</th>")
html2 = html2.replace(
    "<th>score</th>",
    '<th>score<span class="th-note">下段=来ない指数</span></th>',
)
print(f'header "<th>score</th>" replaced: {before} occurrences')

css_insert = """.boxout-num {
  display: block; margin-top: 2px; font-size: 10px; font-weight: 700;
  color: var(--pending-soft-ink); background: var(--pending-soft);
  border-radius: 3px; padding: 0 4px; width: fit-content; white-space: nowrap;
}
"""
marker = ".c-score { min-width: 74px; }"
assert marker in html2, "marker not found for CSS insertion"
html2 = html2.replace(marker, marker + "\n" + css_insert, 1)

OUT.write_text(html2, encoding="utf-8")
print(f"wrote {OUT} ({len(html2)} chars, was {len(html)} chars)")
