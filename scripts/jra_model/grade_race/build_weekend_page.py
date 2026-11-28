"""今週末の重賞特別ページ(G1〜G3、週末で1ページ)の組み立て(2026-11-05〜、ユーザー決定「週末で1ページ」)。

使い方: python scripts/jra_model/grade_race/build_weekend_page.py --weekend 20261107 [--out PATH](普段は run_grade.py から呼ぶ)
          --weekend は土曜の日付(日曜だけの週末でもその週の土曜)
入力:  対象は weekends.json の races(run_grade.py が洗い出して書く)。無ければ races.json の target_date が土曜・日曜のレース
       各レースの欄は、凍結した版の写しだけを載せる(ここでは組み立て直さないので、検査・凍結と中身が食い違わない):
         結果 page_result.html(result.json の page_sha と一致するもの)> 当日版 page_raceday_frozen.html > 暫定版 page_provisional_frozen.html
         (2026-11-05 より前の記録は凍結の写しが無いので page_raceday.html)。どれも無いレースは「傾向だけ/未作成」の欄
       切り出しは単独ページの区切りの印 <!--grade-race-body--> 〜 <!--/grade-race-body-->(無い古いページは <main> の中)
       因子の重要度(<!--wk-common--> 〜)は週末で共通なので、最初のレースのものを1回だけ載せ、各レースの欄からは外す
       これまでの重賞の結果: 台帳 ledger.csv の、この週末より前のレース(直前の週末は開いて、それより前は一覧)
出力:  data/jra_pipeline/grade_race/weekend_{土曜}/page.html と status.json(凍結しない。何度でも作り直す)
"""
import argparse
import hashlib
import html
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[2]
GR = Path(os.environ["GRADE_RACE_DIR"]) if os.environ.get("GRADE_RACE_DIR") else PROJ / "data" / "jra_pipeline" / "grade_race"  # 通し試験は環境変数で別の場所へ
WEEKENDS = GR / "weekends.json"
WEEKDAY = "月火水木金土日"
GL = {"GI": "G1", "GII": "G2", "GIII": "G3"}
STAGE_LAB = {"result": "結果あり", "raceday": "当日版", "provisional": "暫定版(前夜)", "trends": "傾向だけ(枠順未確定)", "none": "未作成"}
B0, B1 = "<!--grade-race-body-->", "<!--/grade-race-body-->"
C0, C1 = "<!--wk-common-->", "<!--/wk-common-->"


def esc(x):
    return html.escape("" if x is None else str(x))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def weekend_dates(sat):
    """土曜・日曜。月曜(祝日の3日間開催)に系統表の重賞があるときだけ月曜も足す(2026-11-20 ユーザー決定、東スポ杯2歳S 11/23)。"""
    s = datetime.strptime(sat, "%Y%m%d")
    ds = [s.strftime("%Y-%m-%d"), (s + timedelta(days=1)).strftime("%Y-%m-%d")]
    mon = (s + timedelta(days=2)).strftime("%Y-%m-%d")
    if any(mon in (L.get("target_date") or {}).values() for k, L in races_json().items() if not k.startswith("_")):
        ds.append(mon)
    return ds


def races_json():
    return json.loads((Path(os.environ["GRADE_RACES_JSON"]) if os.environ.get("GRADE_RACES_JSON") else HERE / "races.json").read_text(encoding="utf-8"))


def weekends():
    return json.loads(WEEKENDS.read_text(encoding="utf-8")) if WEEKENDS.exists() else {}


def weekend_races(sat):
    """[(key, L, race_id, date)] 日付・レース番号順。weekends.json の対象があればそれ"""
    R = races_json()
    ds = weekend_dates(sat)
    wk = weekends().get(sat, {})
    out = []
    for k, L in R.items():
        if k.startswith("_"):
            continue
        for y, dt in (L.get("target_date") or {}).items():
            if dt in ds:
                rid = L["target"][y]
                if wk.get("races") and rid not in {x["race_id"] for x in wk["races"]}:
                    continue
                out.append((k, L, rid, dt))
    return sorted(out, key=lambda t: (t[3], t[2][-2:], t[2]))


def best_page(rid):
    """いちばん進んだ凍結済みの版。(stage, path, 注記)"""
    d = GR / rid
    rj = d / "result.json"
    if (d / "page_result.html").exists() and rj.exists():
        R = json.loads(rj.read_text(encoding="utf-8"))
        if not R.get("page_sha") or R["page_sha"] == sha(d / "page_result.html"):
            return "result", d / "page_result.html", ""
        return "raceday" if (d / "page_raceday_frozen.html").exists() else "none", d / "page_raceday_frozen.html", "結果ページが記録と違うので結果は載せていない"
    for st in ("raceday", "provisional"):
        if (d / f"page_{st}_frozen.html").exists():
            P = json.loads((d / f"prediction_{st}.json").read_text(encoding="utf-8")) if (d / f"prediction_{st}.json").exists() else {}
            if P.get("page_sha") and P["page_sha"] != sha(d / f"page_{st}_frozen.html"):
                continue  # 凍結の記録と食い違う写しは載せない
            return st, d / f"page_{st}_frozen.html", ""
        if (d / f"prediction_{st}.json").exists() and (d / f"page_{st}.html").exists() and not (d / f"check_{st}.json").exists():
            return st, d / f"page_{st}.html", ""  # 2026-11-05 より前の記録(凍結の写しが無い)
    return ("trends", None, "") if (d / "trends.json").exists() else ("none", None, "")


def body_of(path):
    h = path.read_text(encoding="utf-8")
    if B0 in h:
        b = h[h.index(B0) + len(B0):h.index(B1)]
    else:
        b = h[h.index("<main>") + len("<main>"):h.rindex("</main>")]
    common = b[b.index(C0):b.index(C1) + len(C1)] if C0 in b else ""
    if common:
        b = b.replace(common, '<p class="note">因子の重要度は週末で共通なので、ページの上の方に1回だけ載せています。</p>')
    b = b.replace("<h1>", '<h2 class="race-title">', 1).replace("</h1>", "</h2>", 1)
    return b, common


def result_part(path):
    h = path.read_text(encoding="utf-8")
    i = h.index("</header>") + len("</header>")
    j = h.index('<section><h2>最初に読んでほしいこと</h2>', i)
    return h[i:j].strip()


def links():
    """race_id → 公開先のURL(単独ページ、または週末ページの欄)"""
    out = {}
    for k, L in races_json().items():
        if k.startswith("_"):
            continue
        for y, a in (L.get("artifact") or {}).items():
            rid = (L.get("target") or {}).get(y)
            if rid:
                out[rid] = a["url"]
    for sat, w in weekends().items():
        if (w.get("artifact") or {}).get("url"):
            for x in w.get("races", []):
                out.setdefault(x["race_id"], w["artifact"]["url"] + f"#r{x['race_id']}")
    return out


def summary_row(k, L, rid, dt, st):
    d = GR / rid
    sfx = "raceday" if st in ("result", "raceday") else "provisional"
    T = W = None
    for nm, var in (("trends", "T"), ("weights", "W")):
        for f in (d / f"{nm}_{sfx}.json", d / f"{nm}.json"):
            if f.exists():
                v = json.loads(f.read_text(encoding="utf-8"))
                if var == "T":
                    T = v
                else:
                    W = v
                break
    dd = datetime.strptime(dt, "%Y-%m-%d")
    g = GL.get(L.get("grade"), L.get("grade"))
    best = "、".join(f"{'有利' if b['sym'] == '✓' else '不利'}: {b['value']}" for b in (T or {}).get("best", [])) if T else ""
    top = ""
    if W and st in ("result", "raceday", "provisional"):
        top = "、".join(f"{x['umaban']} {x['horse_name']}({x['p_adj']*100:.0f}%)" for x in sorted(W["runners"], key=lambda x: -(x["p_adj"] or 0))[:3])
    res = ""
    rj = d / "result.json"
    if st == "result" and rj.exists():
        fin = json.loads(rj.read_text(encoding="utf-8"))["finish"]
        res = "・".join(f"{u}" for u, f in sorted(fin.items(), key=lambda t: (t[1] is None, t[1] or 99)) if f and f <= 3)
    return (f"<tr><td>{dd.month}/{dd.day}({WEEKDAY[dd.weekday()]})</td><td class='l'><a href='#r{rid}'>{esc(L['venue'])}{int(rid[-2:])}R {esc(g)} {esc(L['title'])}</a></td>"
            f"<td>{esc(STAGE_LAB[st])}</td><td>{esc((T or {}).get('newspaper_mtime') or '—')}</td><td class='l wr'>{esc(best) or '両方の寄せ方で同じ向きの条件なし' if T else '—'}</td>"
            f"<td class='l wr'>{esc(top) or '—'}</td><td>{esc(res) or ''}</td></tr>")


def build(sat):
    import sys
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from build_page import head_html  # noqa: E402
    races = weekend_races(sat)
    lk = links()
    made = datetime.now().strftime("%Y-%m-%d %H:%M")
    ds = weekend_dates(sat)
    dd = [datetime.strptime(x, "%Y-%m-%d") for x in ds]
    d1 = dd[0]
    title = f"今週末のG1・G2・G3特別ページ {d1.year}年{d1.month}月{d1.day}日({WEEKDAY[d1.weekday()]})・" + "・".join(f"{d.day}日({WEEKDAY[d.weekday()]})" for d in dd[1:])
    wk = weekends().get(sat, {})

    srows, arts, status, common = [], [], [], ""
    for k, L, rid, dt in races:
        st, p, note = best_page(rid)
        status.append({"race_id": rid, "key": k, "title": L["title"], "date": dt, "stage": st, "src": str(p) if p else None,
                       "src_sha": sha(p) if p else None, "note": note})
        srows.append(summary_row(k, L, rid, dt, st))
        if p:
            body, cm = body_of(p)
            common = common or cm
        else:
            body = (f'<header><h2 class="race-title">{esc(L["title"])} {dt[:4]} 特別予想</h2></header>'
                    f'<section><p class="note">{"傾向の集計はありますが、" if st == "trends" else ""}出走表(馬柱)がまだ無いので、前日の夜に作ります。</p></section>')
        att = next((x.get("attempts", {}) for x in wk.get("races", []) if x["race_id"] == rid), {})
        if st == "provisional" and att.get("raceday") and not att["raceday"].get("ok"):
            note = (note + " " if note else "") + f"当日版は作れませんでした({att['raceday']['msg']})。前夜の暫定版を載せています"
        if note:
            body = f'<p class="note" style="background:var(--warn-bg);padding:6px 10px;border-radius:6px"><b>{esc(note)}</b></p>' + body
        arts.append(f'<article id="r{rid}" class="race">{body}<p class="note"><a href="#top">↑ 今週末の重賞へ</a></p></article>')
    missing = [x for x in wk.get("not_in_lineage", [])]
    miss_html = (f'<p class="note"><b>系統表に無いので載せていない重賞:</b> {esc("、".join(missing))}</p>' if missing else "")

    # これまでの重賞の結果(この週末より前)
    past_html = '<p class="note">まだありません。</p>'
    n_races = 0
    lp = GR / "ledger.csv"
    if lp.exists():
        lg = pd.read_csv(lp, dtype=str)
        n_races = lg[lg.fin.notna()].race_id.nunique()
        prev = lg[lg.date < ds[0]]
        if len(prev):
            last_sat = (datetime.strptime(prev.date.max(), "%Y-%m-%d") - timedelta(days=(datetime.strptime(prev.date.max(), "%Y-%m-%d").weekday() - 5) % 7)).strftime("%Y-%m-%d")
            blocks, older = [], []
            for rid, g in sorted(prev.groupby("race_id"), key=lambda t: t[1].date.iloc[0], reverse=True):
                dt, ttl = g.date.iloc[0], g.title.iloc[0]
                link = f' <a href="{esc(lk[rid])}" target="_blank" rel="noopener">元のページ</a>' if rid in lk else ""
                pr = GR / rid / "page_result.html"
                if dt >= last_sat and pr.exists():
                    blocks.append(f'<details open><summary>{esc(dt)} {esc(ttl)}{link}</summary>{result_part(pr)}</details>')
                else:
                    older.append(f"<li>{esc(dt)} {esc(ttl)}{link}</li>")
            past_html = "".join(blocks) + (f"<h3>それより前</h3><ul>{''.join(older)}</ul>" if older else "")

    wcss = """.race{display:flex;flex-direction:column;gap:22px;border-top:3px solid var(--accent);padding-top:14px}
.race-title{font-family:var(--display);font-size:24px;margin:0;border:0;padding:0}
summary h2{display:inline}"""
    h = (head_html(title).replace("</style>", wcss + "</style>", 1).replace("<main>", '<main id="top">', 1)
         + f"""<header style="display:flex;flex-direction:column;gap:8px"><div><span class="pill">重賞特別予想・週末版</span></div>
<h1>{esc(title)}</h1><div class="meta"><span>作成 {made}</span><span>対象 {len(races)}レース(今週末のG1〜G3のうち系統表にあるもの)</span>
<span>学習 {esc(wk.get('learn_key') or '—')}</span></div></header>
<section><h2>今週末の重賞</h2><div class="wrap"><table><thead><tr><th>日</th><th class="l">レース</th><th>版</th><th>馬柱(人気)の時刻</th>
<th class="l">過去の傾向で目立った条件</th><th class="l">補正後の3着内確率の上位</th><th>1〜3着</th></tr></thead><tbody>{''.join(srows)}</tbody></table></div>{miss_html}
<p class="note">各レースの欄は、そのレースの検査に合格して凍結した版をそのまま載せています(暫定版=前夜の前日発売オッズ、当日版=当日朝)。評価に使うのは各レースの当日版の凍結記録です。
1レースの当たり外れでは判断せず、重賞を50レース積み上げた台帳で確かめます。</p></section>
{common}
{''.join(arts)}
<section><h2>これまでの重賞の結果(判定前の記録 {n_races}/50レース)</h2>{past_html}
<p class="note">各レースの結果は、凍結した当日版の予想と照合したものです。1レースの結果は偶然の幅が大きいので、ここから傾向や因子の良し悪しは判断しません。
合計スコア帯ごとの数字には「人気どおりの確率で来ても、この数以下・以上になる確率」を添えています。</p></section>
</main></body></html>""")
    return h, status, title


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekend", required=True, help="土曜の日付 YYYYMMDD")
    ap.add_argument("--out")
    a = ap.parse_args()
    h, status, title = build(a.weekend)
    od = GR / f"weekend_{a.weekend}"
    od.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else od / "page.html"
    out.write_text(h, encoding="utf-8")
    (od / "status.json").write_text(json.dumps({"made": datetime.now().isoformat(timespec="seconds"), "title": title, "page_sha": sha(out),
                                                "races": status}, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in status:
        print(f"  {s['date']} {s['race_id']} {s['title']}: {STAGE_LAB[s['stage']]}{'(' + s['note'] + ')' if s['note'] else ''}")
    print("HTML", out)


if __name__ == "__main__":
    main()
