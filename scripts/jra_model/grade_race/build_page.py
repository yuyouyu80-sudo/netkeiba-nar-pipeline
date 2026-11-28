"""重賞特別予想ページの組み立て(2026-10-31〜)。

使い方: python scripts/jra_model/grade_race/build_page.py --race-id <race_id> --stage provisional|raceday [--out PATH] [--no-freeze](普段は run_grade.py から呼ぶ)
入力:  data/jra_pipeline/grade_race/{race_id}/trends.json(build_trends.py)
       当日版はさらに各モデルの記録(秋DL・finish_v4・実力勝率・3連複印・荒れ指数)。無いものは「記録なし」
出力:  HTML(既定 data/jra_pipeline/grade_race/{race_id}/page_{stage}.html)
       凍結 data/jra_pipeline/grade_race/{race_id}/prediction_{stage}.json(既にあれば上書きしない=最初が正本)
"""
import argparse
import hashlib
import html
import json
import os
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[3]
GR = Path(os.environ["GRADE_RACE_DIR"]) if os.environ.get("GRADE_RACE_DIR") else PROJ / "data" / "jra_pipeline" / "grade_race"  # 通し試験は環境変数で別の場所へ

TABLE_TITLES = {
    "popularity": "人気", "gate_rel": "馬番(頭数で直した内・中・外)", "waku": "枠番", "age": "年齢", "sex": "性別",
    "prev_grade_finish": "前走の格と着順", "prev_race": "前走のレース", "prev_finish": "前走の着順", "interval": "前走からの間隔",
    "repeater": "このレースの直近3年の成績(リピーター、2014年以降)", "course_record": "過去5走の東京芝1800〜2400mの成績(2014年以降)",
    "run_style": "脚質(過去5走の4角位置の平均、2014年以降)", "agari_best": "過去5走の上がり最速(2014年以降)",
    "jockey_change": "騎手の乗り替わり", "east_west": "所属(美浦・栗東)", "this_race_corner4": "このレースの4角位置(結果、2017年不良を除く)",
    "jockey": "騎手(3回以上騎乗)", "sire": "父(3頭以上出走)",
    "prev_margin": "前走の着差(1着との秒差、1着馬は2着との差)", "agari_avg": "過去5走の上がり順位の平均(2014年以降)",
}
MATCH_TITLES = {"prev_grade_finish": "前走の格・着順", "age": "年齢", "repeater": "リピーター", "course_record": "東京中距離の実績", "run_style": "脚質",
                "prev_margin": "前走の着差", "agari_avg": "上がり順位"}
TABLE_TITLES["kinryo_rel"] = "斤量(トップハンデとの差、ハンデ戦だけ)"
WEEKDAY = "月火水木金土日"
EXPECTED_MODELS = ["秋DL 勝率(DL+秋+③)", "finish_v4 3着内確率", "G* 順位", "実力勝率", "3連複印(現行)", "3連複印(2位の組)"]


def set_titles(T):
    """系統表(trends.json の lineage)から、レースごとに変わる見出しを作る。"""
    L = T.get("lineage") or {"venue": "東京", "surface": "芝", "distance": 2000}
    cfg = T["config"]
    lo, hi = L["distance"] - cfg["course_dist_minus"], L["distance"] + cfg["course_dist_plus"]
    TABLE_TITLES["course_record"] = f"過去5走の{L['venue']}{L['surface']}{lo}〜{hi}mの成績(2014年以降)"
    MATCH_TITLES["course_record"] = f"{L['venue']}{L['surface']}{lo}〜{hi}mの実績"
    ex = L.get("pace_exclude_years") or []
    TABLE_TITLES["this_race_corner4"] = "このレースの4角位置(結果" + (f"、{'・'.join(map(str, ex))}年を除く" if ex else "") + ")"


def race_label(T):
    L = T.get("lineage") or {}
    dt = datetime.strptime(T["target_date"], "%Y-%m-%d")
    g = {"GI": "G1", "GII": "G2", "GIII": "G3"}.get(L.get("grade"), L.get("grade") or "")
    return (f"{dt.year}年{dt.month}月{dt.day}日({WEEKDAY[dt.weekday()]}) {L.get('venue', '')}{int(T['target_race_id'][-2:])}R "
            f"{L.get('surface', '')}{L.get('distance', '')}m・{g}・{L.get('condition', '')}")


def pool_label(T):
    P = (T.get("lineage") or {}).get("pool") or {}
    ag = P.get("age_group") or ("古馬混合" if P.get("older_mixed") else "")
    gr = "・".join({"GI": "G1", "GII": "G2", "GIII": "G3"}.get(x, x) for x in P.get("grades", []))
    fo = "牝馬限定の" if P.get("female_only") else ""
    return f"{P.get('venue') or '全場の'}{P.get('surface', '')}{P.get('dist_min', '')}〜{P.get('dist_max', '')}mの{ag}{fo}{gr}"


def esc(x):
    return html.escape("" if x is None else str(x))


def val(x, dflt="—"):
    """欠け(None・NaN・空)を dflt に。pandas から来た NaN は真なので `x or "—"` では消えない"""
    if x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() in ("", "nan"):
        return dflt
    return x


def grades_label(W):
    g = (W.get("pool") or {}).get("grades") or ["GI", "GII"]
    return "・".join({"GI": "G1", "GII": "G2", "GIII": "G3"}.get(x, x) for x in g)


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).exists() else None


def load_models(race_id, date):
    """当日版のモデル欄。{名前: {"by_umaban": {馬番: 値}, "fmt": 表示書式, "src": ファイル, "time": 記録時刻}}"""
    D = date.replace("-", "")
    out, srcs = {}, []

    def add(name, vals, src, t, kind):
        out[name] = {"by_umaban": vals, "src": str(src), "time": t, "kind": kind}

    p = PROJ / "analysis" / "autumn_dl_2026_10_23" / "out" / "prospective" / f"{D}.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        r = j["races"].get(race_id)
        if r:
            m = r["models"].get("DL+秋+③")
            add("秋DL 勝率(DL+秋+③)", dict(zip(r["umaban"], m["p_win"])), p, (j.get("runs") or [{}])[0].get("made"), "pct")
    p = PROJ / "data" / "jra_pipeline" / "finish_v4" / "live" / f"finish_v4_{D}.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        r = j["races"].get(race_id)
        if r:
            add("finish_v4 3着内確率", {int(k): v for k, v in r["p_top3"].items()}, p, r.get("recorded_at") or j.get("computed_at"), "pct")
            g = r["models"].get("GSTAR")
            if g:
                order = sorted(range(len(g["u"])), key=lambda i: -g["u"][i])
                add("G* 順位", {r["umaban"][i]: rank + 1 for rank, i in enumerate(order)}, p, r.get("recorded_at"), "rank")
    p = PROJ / "data" / "jra_pipeline" / "fair_odds" / f"{D}.csv"
    if p.exists():
        f = pd.read_csv(p, dtype={"race_id": str})
        f = f[f.race_id == race_id]
        if len(f):
            add("実力勝率", dict(zip(f.umaban.astype(int), f.p_win.astype(float))), p, f.computed_at.iloc[0], "pct")
    for nm, p in (("3連複印(現行)", PROJ / "data" / "jra_pipeline" / "col1_special" / f"weekend_fmark_{D}.json"),
                  ("3連複印(2位の組)", PROJ / "data" / "jra_pipeline" / "col1_special" / "lifa2" / f"weekend_fmark_{D}.json")):
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            r = next((x for x in j.get("races", []) if x.get("race_id") == race_id), None)
            if r:
                add(nm, {int(k): v for k, v in r.get("marks", {}).items()}, p, j.get("meta", {}).get("computed_at"), "mark")
    return out


def weights_html(W, models, T):
    """因子の重要度(全重賞で測った、人気を差し引いた後の効き目)と、今年の各馬の重み付き補正・モデルの一覧。"""
    if not W:
        return ""
    imp = sorted(W["importance"], key=lambda x: -x["alone"]["per100"])
    lab = {x["col"]: x["label"] for x in W["importance"]}
    mx = max([abs(x["alone"]["hi"]) for x in imp] + [abs(x["gain"]["hi"]) for x in W["dl"]] + [1e-9])

    def bar(g, new=False):
        w = max(g["per100"], 0) / mx * 100
        sig = g["lo"] > 0
        col = "var(--accent)" if sig else "var(--line)"
        return (f'<div style="display:flex;align-items:center;gap:8px"><div style="flex:0 0 160px;height:10px;background:var(--bg);border-radius:5px;overflow:hidden">'
                f'<div style="width:{w:.0f}%;height:100%;background:{col}"></div></div><span>{g["per100"]:+.2f}</span>'
                f'<span class="note">[{g["lo"]:+.2f}, {g["hi"]:+.2f}]</span>{"<b style=\"color:var(--accent)\">効く</b>" if sig else ""}</div>')

    irows = "".join(
        f"""<tr><td class="l">{esc(x['label'])}{' <span class="pill" style="font-size:11px">新データ</span>' if x['new_data'] else ''}</td>
<td class="l">{bar(x['alone'])}</td><td>{x['drop']['per100']:+.2f}</td><td>{x['coverage']*100:.0f}%</td></tr>""" for x in imp)
    drows = "".join(
        f"""<tr><td class="l"><b>{esc(x['model'])}</b><br><span class="note">{'・'.join(map(str, x['years']))}年 {x['n_races']}レース</span></td>
<td class="l">{bar(x['gain'])}</td><td class="l note">同じレースで因子すべて: {x['factors_same_races']['per100']:+.2f} [{x['factors_same_races']['lo']:+.2f}, {x['factors_same_races']['hi']:+.2f}]</td></tr>"""
        for x in W["dl"])
    full = W["full"]

    # 区分ごとの重み(上位の因子だけ開いておく)
    def coef_table(c):
        cf = W["coefs"][c]
        rs = [f"<tr><td class='l'>{esc(cf['ref'])}(基準)</td><td>×1.00</td><td>{cf['ref_stat']['n']}</td><td>{cf['ref_stat']['A']}/{cf['ref_stat']['E']}</td></tr>"]
        for k in sorted(cf["cats"], key=lambda k: -k["beta"]):
            cls = "ok" if k["ratio"] >= 1.15 else "ng" if k["ratio"] <= 0.87 else ""
            rs.append(f"<tr><td class='l'>{esc(k['value'])}</td><td class='{cls}'>×{k['ratio']:.2f}</td><td>{k['n']}</td><td>{k['A']}/{k['E']}</td></tr>")
        return (f"<details><summary>{esc(lab[c])}</summary><div class='wrap'><table><thead><tr><th class='l'>区分</th><th>重み(人気に比べた3着内の入りやすさ)</th>"
                f"<th>頭数</th><th>3着内/見込み</th></tr></thead><tbody>{''.join(rs)}</tbody></table></div></details>")

    coefs = "".join(coef_table(x["col"]) for x in imp)

    # 今年の各馬
    R = {r["umaban"]: r for r in T["runners"]}
    mk = [m for m in models if models[m]["kind"] != "mark"]
    marks = [m for m in models if models[m]["kind"] == "mark"]
    rows = []
    for x in sorted(W["runners"], key=lambda x: -(x["p_adj"] or 0)):
        u = x["umaban"]
        con = sorted(((c, v) for c, v in x["contrib"].items() if abs(v["beta"]) >= 0.05), key=lambda t: -abs(t[1]["beta"]))
        cs = "<br>".join(f"<span style='color:{'var(--good)' if v['beta']>0 else 'var(--bad)'}'>{'+' if v['beta']>0 else '−'} {esc(lab[c])}: {esc(v['value'] or '不明')}(×{math.exp(v['beta']):.2f})</span>" for c, v in con[:4]) or "<span class='note'>目立つ因子なし</span>"
        if x.get("info"):  # 2026-11-09b: ①〜④は参考(補正に入れない)
            cs += "<br><span class='note'>参考(補正に入れない): " + " / ".join(f"{esc(k)}: {esc(v or '不明')}" for k, v in x["info"].items()) + "</span>"
        sig = []  # 人気(見込み)に比べた各モデルの向き
        ratio_adj = (x["p_adj"] / x["Ep"]) if x["Ep"] else None
        mv = ""
        for m in mk:
            v = models[m]["by_umaban"].get(u)
            k = models[m]["kind"]
            if k == "pct":
                base = x["Ew"] if "勝率" in m else x["Ep"]
                rt = (v / base) if (v is not None and base) else None
                if rt is not None:
                    sig.append(rt)
                cls = "ok" if rt and rt >= 1.25 else "ng" if rt and rt <= 0.8 else ""
                mv += f"<td class='{cls}'>{'—' if v is None else fmt(v*100,1)+'%'}<br><span class='note'>{'' if rt is None else '人気比 ×'+fmt(rt)}</span></td>"
            else:
                mv += f"<td>{'—' if v is None else esc(v)}</td>"
        mm = "".join(f"<td>{esc(models[m]['by_umaban'].get(u, ''))}</td>" for m in marks)
        if ratio_adj is not None:
            sig.append(ratio_adj)
        up = sum(1 for s in sig if s >= 1.25)
        dn = sum(1 for s in sig if s <= 0.8)
        cls_adj = "ok" if ratio_adj and ratio_adj >= 1.25 else "ng" if ratio_adj and ratio_adj <= 0.8 else ""
        rows.append(f"""<tr><td>{u}</td><td class="l"><b>{esc(x['horse_name'])}</b></td><td>{esc(x['ninki'])}<br><span class="note">{esc(x['odds'])}倍</span></td>
<td>{fmt((x['Ep'] or 0)*100,1)}%</td><td class="{cls_adj}">{fmt((x['p_adj'] or 0)*100,1)}%<br><span class="note">×{math.exp(x['total_beta']):.2f}</span></td>
<td class="l wr">{cs}</td>{mv}{mm}<td><b style="color:var(--good)">{'↑'*up}</b><b style="color:var(--bad)">{'↓'*dn}</b></td></tr>""")
    mhead = "".join(f"<th>{esc(m)}</th>" for m in mk) + "".join(f"<th>{esc(m)}</th>" for m in marks)
    rtab = f"""<div class="wrap"><table><thead><tr><th>馬番</th><th class="l">馬名</th><th>人気</th><th>人気から見込む<br>3着内確率</th><th>重み付き補正後<br>3着内確率</th>
<th class="l">補正の中身(大きい順)</th>{mhead}<th>人気より上↑/下↓<br>の数</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""
    n_sig = sum(1 for x in imp if x["alone"]["lo"] > 0)
    ft = W.get("full_tokyo")
    ft_txt = (f"({esc(W.get('full_tokyo_label', '東京芝1800〜2400mのG1・G2'))}だけで見ると {ft['per100']:+.2f} [{ft['lo']:+.2f}, {ft['hi']:+.2f}])" if ft else "")
    gl = grades_label(W)
    cal = W.get("calibration")
    cal_txt = (f"<p class=\"note\">人気の当たり方は格・2歳戦・ダートで違うので、先に層ごとに「人気から見込む確率」の切片と傾きを直し(生の人気に比べて100レースあたり"
               f" {cal['gain_vs_raw']['per100']:+.2f} [{cal['gain_vs_raw']['lo']:+.2f}, {cal['gain_vs_raw']['hi']:+.2f}])、因子はその上で測っています。"
               "ハンデ戦の層は、結果データにハンデ戦の印が無いので入れていません。"
               "学習は確定オッズ、当てはめは暫定版が前日発売・当日版が当日朝のオッズなので、その差の分は補正に含まれません。</p>") if cal else ""
    race_txt = (f"このレースに当てた層: {esc('・'.join(W.get('layers_this_race') or []) or 'なし(G1の芝・2歳戦以外)')}。"
                + (f"因子全部の改善を{esc(W.get('full_tokyo_label'))}だけで見ると {ft['per100']:+.2f} [{ft['lo']:+.2f}, {ft['hi']:+.2f}]({ft['n_races']}R)。" if ft else ""))
    bg = W.get("full_by_grade") or {}
    bg_txt = ("<p class=\"note\">層ごとの内訳(同じ学習のモデルを、その層のレースだけで測った値): "
              + "、".join(f"{ {'GI': 'G1', 'GII': 'G2', 'GIII': 'G3'}.get(k, k)} {v['per100']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]({v['n_races']}R)" for k, v in bg.items())
              + "</p>") if bg else ""
    return f"""<!--wk-common--><section><h2>因子の重要度 — 人気を差し引いた後に、どれだけ効くか</h2>
<p class="lead">{esc(T['title'])}の{len(T['years'])}回だけでは因子の重さを測れないので、<b>全JRA平地の{gl}({W['pool']['years'][0]}〜{W['pool']['years'][1]}年、{W['pool']['n_races']}レース・{W['pool']['n_horses']:,}頭)</b>で測りました。
物差しは「人気から見込む3着内確率」に、その因子を足したときに予想がどれだけ良くなるかです(1年ずつ抜いて学習し、抜いた年を予想して測る)。
0なら人気以上の情報はなく、区間が0より上なら「効く」としています。</p>
<p class="lead"><b>結果:</b> {len(imp)}因子のうち、区間が0より上だったのは<b>{n_sig}個</b>です。因子をすべて入れた場合の改善は100レースあたり{full['per100']:+.2f}
[{full['lo']:+.2f}, {full['hi']:+.2f}]。
重賞では人気がかなり正確で、因子の上乗せは小さいことに注意してください。
{len(imp)}因子を同時に調べているので、1つくらいは偶然でも区間が0を超えることがあります。</p>{cal_txt}{bg_txt}
<p class="note">重みの縮め方の強さ(L2)は {', '.join(f"{x['lam']:g}" for x in W.get('lam_scan', []))} の中から、全部入りを1年ずつ抜いて当てたときに最も良かった <b>{W['lam']:g}</b> を使いました
({'、'.join(f"{x['lam']:g}: {x['per100']:+.2f}" for x in W.get('lam_scan', []))})。弱く縮めると偶然の偏りまで拾い、人気だけの予想より悪くなりました。
同じデータで強さを選んでいるので、全部入りの値は少し甘めです。</p>
<div class="wrap"><table><thead><tr><th class="l">因子</th><th class="l">単独で足したときの改善(100レースあたりの対数尤度、[95%区間])</th><th>全部入りから抜くと</th><th>値がある割合</th></tr></thead>
<tbody>{irows}</tbody></table></div>
<h3>DL(別の会話で作った予想モデル)を同じ物差しで測ると</h3>
<div class="wrap"><table><thead><tr><th class="l">モデル</th><th class="l">人気に足したときの改善(同じ単位)</th><th class="l">比べる相手</th></tr></thead><tbody>{drows}</tbody></table></div>
<p class="note">DLは過去の予測が残っている年の重賞({gl})だけで測っています(秋DLは2023〜2025年の秋、finish_v4は2018〜2020年)。年もレース数も因子と違うので、「同じレースで因子すべて」の値と並べて比べてください。
DLはページの合計の補正には入れず、下の表で別の列として並べます。</p>
<p class="note">調教の因子は、netkeibaの調教ページの最終追い切りの評価(A〜D)・本数・一番時計・場所です。評価は発走前に公開される値として扱っています。
騎手・父の重賞成績は、その日より前の重賞(騎手は直近3年、父は同じ芝ダの直近5年)の「3着内÷人気からの見込み」です。</p>
<h3>区分ごとの重み</h3><p class="note">全年で学習した重み(人気から見込む3着内の入りやすさの倍率、1.00=人気どおり)。L2で0へ縮めてあるので、標本の少ない区分は1に近くなります。</p>{coefs}
<p class="note">学習 {esc(W.get('learn_key') or '')}(作成 {esc(W.get('learn_made') or '')})。週末の間はこの学習に固定しています。</p>
</section><!--/wk-common-->
<section><h2>今年の出走馬 — 重み付きの補正とDLの見立て</h2>
<p class="lead">「重み付き補正後」は、人気から見込む3着内確率に、上の重みを全部かけて、合計を3頭にそろえ直したものです。
DL・finish_v4・実力勝率は、それぞれ人気(勝率は人気から見込む勝率、3着内は3着内確率)に比べて1.25倍以上なら緑、0.8倍以下なら赤にしています。
右端は「人気より上」と見たものの数(↑)と「下」と見たものの数(↓)です。</p>
{rtab}
<p class="note">{race_txt}重みは重賞全体で効き目の小さいものも含めて全部使っているので、補正は控えめな値になり、<b>参考の値</b>です(人気以上に効くとはっきり言える因子はわずか)。
人気は馬柱 {esc(W.get('newspaper_mtime'))} 時点のオッズです(暫定版は前日発売、当日版は当日朝)。</p></section>"""


CSS = """
:root{--bg:#f6f7f4;--panel:#ffffff;--ink:#1d2321;--muted:#5d6763;--line:#d9ddd7;--accent:#1f6f54;--accent-soft:#e3f0ea;
--good:#1f7a3f;--good-bg:#e4f3e8;--bad:#a5332b;--bad-bg:#f8e5e2;--warn-bg:#fff5d6;
--display:"Zen Kaku Gothic New","Hiragino Sans","Yu Gothic",sans-serif;--body:"Noto Sans JP","Hiragino Sans","Yu Gothic",sans-serif;}
/* 1列の読み物。要約→今年の馬→傾向の明細→年ごとの結果→物差しの説明の順 */
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141816;--panel:#1c211f;--ink:#e6ebe8;--muted:#a3ada8;--line:#333b37;
--accent:#6cc6a0;--accent-soft:#1f3a2f;--good:#7fd69a;--good-bg:#1d3526;--bad:#f0948b;--bad-bg:#3d2220;--warn-bg:#3a3420;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#141816;--panel:#1c211f;--ink:#e6ebe8;--muted:#a3ada8;--line:#333b37;--accent:#6cc6a0;--accent-soft:#1f3a2f;
--good:#7fd69a;--good-bg:#1d3526;--bad:#f0948b;--bad-bg:#3d2220;--warn-bg:#3a3420;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--body);font-size:15px;line-height:1.7}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px;display:flex;flex-direction:column;gap:28px}
h1{font-family:var(--display);font-size:28px;margin:0;text-wrap:balance}h2{font-family:var(--display);font-size:20px;margin:0 0 10px;text-wrap:balance;
border-left:4px solid var(--accent);padding-left:10px}h3{font-size:16px;margin:18px 0 6px}
.meta{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:6px 16px}.pill{display:inline-block;padding:1px 10px;border-radius:999px;
background:var(--accent-soft);color:var(--accent);font-weight:700;font-size:13px}.prov{background:var(--warn-bg);color:var(--ink)}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px 18px 14px}
.lead{max-width:68ch}.note{color:var(--muted);font-size:13px;max-width:80ch}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:8px;padding:12px;display:flex;flex-direction:column;gap:4px}
.card .big{font-size:18px;font-weight:700}.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:5px 7px;text-align:right;white-space:nowrap;vertical-align:top}
th{color:var(--muted);font-weight:600;background:var(--panel);position:sticky;top:0}
td.l,th.l{text-align:left}td.wr{white-space:normal;min-width:220px;color:var(--muted);font-size:12.5px}
.ok{color:var(--good);background:var(--good-bg);font-weight:700;text-align:center}.ng{color:var(--bad);background:var(--bad-bg);font-weight:700;text-align:center}
.mid{text-align:center;color:var(--muted)}.ins{text-align:center;color:var(--muted);font-size:12px}
details summary{cursor:pointer;color:var(--accent)}details summary:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.score{font-weight:700}.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--muted)}
"""


def race_body(T, stage, models, arere, W=None, made=None):
    """1レース分の本文(section の並び)。単独ページと週末ページの両方で使う"""
    cfg = T["config"]
    best = T["best"]
    runners = sorted(T["runners"], key=lambda r: r["umaban"])
    stage_lab = "暫定版(前夜)" if stage == "provisional" else "当日版"
    n_pl = T["n_placed"]
    pop1 = next((c for c in T["tables"]["popularity"] if c["value"] == "1番人気"), None)
    minp = min((b["p_chance"] for b in best), default=None)


    def symcell(s):
        cls = {"✓": "ok", "✗": "ng", "−": "mid"}.get(s, "ins")
        return f'<td class="{cls}">{esc(s)}</td>'

    # 冒頭の要約
    ny = len(T["years"])
    y0, y1 = T.get("past_years") or [T["years"][0]["year"], T["years"][-1]["year"]]
    if minp is None:
        concl = "人気を差し引くと、両方の寄せ方で同じ向きに閾値を超えた条件はありませんでした。"
    elif minp < 0.05:
        concl = (f"人気を差し引いても、偶然では出にくい偏りがありました(いちばん偏った条件で、偶然でこれ以上の偏りが出る確率が{fmt(minp*100,0)}%)。"
                 f"ただし{ny}回の標本なので、下の「有利・不利」は手がかりの一つとして見てください。")
    else:
        concl = (f"人気を差し引くと、{ny}回の{esc(T['title'])}には偶然の範囲をはっきり超える傾向は見つかりませんでした"
                 f"(いちばん偏った条件でも、偶然でこれ以上の偏りが出る確率が{fmt(minp*100,0)}%)。下の「有利・不利」は弱い手がかりとして見てください。")
    if pop1 and pop1["E"]:
        r1 = pop1["A"] / pop1["E"]
        how = "見込みより多く" if r1 >= 1.1 else "見込みより少なく" if r1 <= 0.9 else "ほぼ見込みどおりに"
        pop_txt = f"1番人気は{ny}回で3着内{pop1['A']}回(見込み{fmt(pop1['E'],1)}回)と、{how}来ています。"
    else:
        pop_txt = ""
    lead = f"""<p class="lead">過去{ny}回({y0}〜{y1}年)の{esc(T['title'])}の出走馬 {T['n_past_horses']}頭・3着内 {n_pl}頭を、
<b>人気から見込まれる3着内の頭数</b>と比べて整理しました。人気馬が多い区分がよく見えるだけの「見かけの傾向」を除くためです。</p>
<p class="lead"><b>結論:</b> {concl}{pop_txt}</p>"""
    if W:
        sig = [x["label"] for x in W["importance"] if x["alone"]["lo"] > 0]
        top = sorted(W["runners"], key=lambda x: -(x["p_adj"] or 0))[:5]
        lead += f"""<p class="lead"><b>因子の重み:</b> 調教の推移・騎手と父の重賞成績も含む{len(W['importance'])}因子の重要度を、全{grades_label(W)}の{W['pool']['n_races']}レースで
人気を差し引いて測り、その重みで今年の{len(W['runners'])}頭を補正しました。人気以上に効くとはっきり言えたのは<b>{'・'.join(sig) if sig else 'なし'}</b>だけで、
因子全部の上乗せも小さめです。DL(秋DL・finish_v4)も、重賞では人気を上回るとは言えませんでした。
補正後の3着内確率の上位は {'、'.join(f"{esc(x['horse_name'])}({fmt(x['p_adj']*100,0)}%)" for x in top)} です。</p>"""

    cards = "".join(
        f"""<div class="card"><span class="pill" style="background:{'var(--good-bg)' if b['sym']=='✓' else 'var(--bad-bg)'};color:{'var(--good)' if b['sym']=='✓' else 'var(--bad)'}">{'有利' if b['sym']=='✓' else '不利'}</span>
<span class="big">{esc(b['value'])}</span><span class="note">{esc(TABLE_TITLES.get(b['table'], b['table']))}</span>
<span>3着内 <b>{b['A']}頭</b>(人気からの見込み {fmt(b['E'],1)}頭、{b['n']}頭中)</span>
<span class="note">寄せた比 人気どおりへ {fmt(b['s1'])}/同種レースへ {fmt(b['sR'])}・偶然でもこれ以上: {fmt(b['p_chance']*100,0)}%</span></div>"""
        for b in best) or '<p class="note">条件(両方の寄せ方で同じ向き)を満たすものはありませんでした。</p>'

    # 今年の該当表
    mitems = cfg["match_items"]
    mcols = list(models)
    head = "".join(f"<th>{esc(MATCH_TITLES[m])}</th>" for m in mitems) + "".join(f"<th>{esc(m)}</th>" for m in mcols)
    rows = []
    for r in runners:
        cells = "".join(symcell(r["match"][m]["sym"]) for m in mitems)
        mv = ""
        for m in mcols:
            v = models[m]["by_umaban"].get(r["umaban"])
            k = models[m]["kind"]
            mv += f"<td>{'—' if v is None else (fmt(v*100,1)+'%' if k=='pct' else esc(v))}</td>"
        tips = "<br>".join(f"{esc(MATCH_TITLES[m])}: {esc(r['match'][m]['value'] or '不明')}" for m in mitems)
        rows.append(f"""<tr><td>{esc(r['waku'])}</td><td>{r['umaban']}</td><td class="l"><b>{esc(r['horse_name'])}</b><br><span class="note">{esc(r['sex_age'])}・{esc(r['jockey'])}・父 {esc(val(r['sire'], '不明'))}</span></td>
<td>{esc(r['ninki'])}<br><span class="note">{esc(r['odds'])}倍</span></td><td class="l wr">{esc(r['prev'] or 'JRAの出走なし')}{('<br><span class="note">' + esc(r['np_prev']) + '</span>') if r.get('np_prev') else ''}</td>{cells}
<td class="score">{r['score']:+d}</td>{mv}<td class="l wr"><details><summary>中身</summary>{tips}</details></td></tr>""")
    if runners:
        rtab = f"""<div class="wrap"><table><thead><tr><th>枠</th><th>馬番</th><th class="l">馬名</th><th>人気<br>({'前日' if stage=='provisional' else '当日朝'})</th><th class="l">前走</th>{"".join(f"<th>{esc(MATCH_TITLES[m])}</th>" for m in mitems)}
<th>合計</th>{"".join(f"<th>{esc(m)}</th>" for m in mcols)}<th class="l">区分</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""
    else:
        rtab = '<p class="note">今年の出走表(馬柱)がまだ取得されていません。取得後に更新します。</p>'
    if stage == "raceday":
        models_note = "".join(f"<li>{esc(m)}: 記録 {esc(models[m]['time'])}</li>" for m in mcols)
        models_note += "".join(f"<li>{esc(m)}: 記録なし(このレースの記録が見つからない)</li>" for m in EXPECTED_MODELS if m not in models)
    else:
        models_note = "<li>モデル(秋DL・finish_v4・G*・実力勝率・3連複印)の欄は、当日朝の記録がそろってから当日版で追加します。</li>"
    if T.get("match_excluded"):
        models_note += (f"<li>{'・'.join(esc(MATCH_TITLES[m]) for m in T['match_excluded'])}は、過去の出走馬が全部同じ区分なので"
                        "このレースでは「対象外」とし、合計に入れていません。</li>")
    if arere:
        models_note += f"<li>荒れ指数(このレース): {esc(arere)}</li>"

    # 傾向表
    def table_html(t, cells):
        cs = list(cells)
        if t in ("jockey", "sire"):
            cs = [c for c in cs if c["n"] >= 3]
        cs = sorted(cs, key=lambda c: -c["n"]) if t in ("jockey", "sire", "prev_race") else cs
        order = {"popularity": None}
        body = []
        for c in cs:
            per = " / ".join(f"{v['A']}/{fmt(v['E'],1)}" for v in c["periods"].values())
            rw, rp = c["roi_win"], c["roi_place"]
            body.append(f"""<tr><td class="l">{esc(c['value'])}</td><td>{c['n']}</td><td>{c['A']}</td><td>{fmt(c['E'],1)}</td><td>{fmt(c['ae_raw'])}</td>
<td>{fmt(c['s1'])}</td><td>{fmt(c['sR'])}</td>{symcell(c['sym'])}<td>{'—' if c.get('p_chance') is None else fmt(c['p_chance']*100,0)+'%'}</td>
<td>{per}</td><td>{c['recent']['A']}/{fmt(c['recent']['E'],1)}</td>
<td>{fmt(rw['pct'],0)}%<br><span class="note">[{fmt(rw['lo'],0)},{fmt(rw['hi'],0)}]・除{fmt(rw['pct_ex_max'],0)}</span></td>
<td>{fmt(rp['pct'],0)}%<br><span class="note">[{fmt(rp['lo'],0)},{fmt(rp['hi'],0)}]・除{fmt(rp['pct_ex_max'],0)}</span></td>
<td class="l wr"><details><summary>{len(c['placed'])}頭</summary>{'<br>'.join(esc(x) for x in c['placed'])}</details></td></tr>""")
        return f"""<h3>{esc(TABLE_TITLES.get(t, t))}</h3><div class="wrap"><table><thead><tr><th class="l">区分</th><th>頭数</th><th>3着内</th><th>見込み</th><th>実÷見込み</th>
<th>人気どおりへ寄せた比</th><th>同種レースへ寄せた比</th><th>判定</th><th>偶然確率</th><th>3期(実/見込み)<br>{'/'.join(f"{str(lo)[2:]}-{str(hi)[2:]}" for lo, hi in cfg['periods'])}</th><th>直近10年</th><th>単勝回収率<br>[95%区間]・最高配当除く</th>
<th>複勝回収率</th><th class="l">3着内の馬</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>"""

    sel = "".join(table_html(t, T["tables"][t]) for t in T.get("selection_tables", cfg["selection_tables"]) if t in T["tables"])
    desc = "".join(table_html(t, T["tables"][t]) for t in cfg["descriptive_tables"] if t in T["tables"])

    yrs = "".join(f"""<tr><td>{y['year']}</td><td>{esc(y['going'])}</td><td>{y['n']}</td><td>{fmt(y['first1000'],1)}</td>
<td class="l">{'<br>'.join(f"{t['fin']}着 {esc(t['name'])}({t['pop']}人気・{esc(t['age'])}・{esc(t['jockey'])}・上がり{esc(t['l3f'])})" for t in y['top3'])}</td>
<td>{'<br>'.join(f"{k} {v:,}円" for k, v in y['pays'].items())}</td><td class="l wr">{esc(y.get('note') or '')}</td></tr>""" for y in T["years"])

    ana = "".join(f"<tr><td>{a['year']}</td><td class='l'>{esc(a['horse_name'])}</td><td>{int(a['fin'])}着</td><td>{int(a['pop'])}人気</td>"
                  + "".join(f"<td class='l'>{esc(val(a.get(m)))}</td>" for m in mitems) + "</tr>" for a in T["ana"])

    return f"""<section><h2>最初に読んでほしいこと</h2>{lead}</section>
{weights_html(W, models, T)}

<section><h2>このレースで目立った条件(凍結した選び方で最大3つ)</h2><div class="cards">{cards}</div>
<p class="note">選び方は集計の前に決めて固定しました。条件は3つです。表ごとに偏りが最も大きいマスであること、人気どおりへ寄せた比と同種レース({esc(pool_label(T))}: {esc('・'.join(T['pool']['names']))}、{T['pool']['n_races']}レース)へ寄せた比が同じ向きに閾値(1.25以上/0.80以下)を超えていること、人気からの見込みが{cfg['min_E']:g}頭以上あることです。
「偶然でもこれ以上」は、各馬が人気どおりの確率で3着内に入るとした乱数を{cfg['mc_sims']:,}回作り、全マスの中で最も偏ったマスがこの値以上になった割合です。</p></section>

<section><h2>今年の出走馬と、過去の傾向への当てはまり</h2>
<div class="legend"><span><b class="ok" style="padding:0 6px">✓</b> 過去に人気以上に3着内へ来た区分(両方の寄せ方で1.25以上)</span><span><b class="ng" style="padding:0 6px">✗</b> 人気ほど来なかった区分(両方で0.80以下)</span><span>− どちらとも言えない</span><span>標本不足 = 見込み{cfg['min_E']:g}頭未満</span><span>対象外 = このレースでは全馬同じ区分</span><span>合計 = ✓の数 − ✗の数</span></div>
{rtab}
<ul class="note">{models_note}<li>5項目は全重賞で共通に使う固定のセットです。合計の当たり外れは1レースでは判断せず、重賞を50レース積み上げた台帳で確かめます。</li>
<li>採点の前走は、過去の年とそろえるため全年で「JRAの最後の出走」です。地方交流・海外の前走は馬柱から表示だけしています(採点には使いません)。前走の格は今回のレースと比べた格上・同格・格下です。</li></ul></section>

<section><details><summary><h2 style="display:inline">傾向の明細(全マス)</h2></summary>
<p class="note">見込み = 単勝確定オッズから見込まれる3着内の頭数です(全JRA平地{cfg['expected_table']['years'][0]}〜{cfg['expected_table']['years'][1]}年の「オッズ帯×頭数」別の3着内率から作り、レースごとの合計を3にそろえています)。
寄せた比は、少ない標本で数字が振れすぎないよう、見込み{cfg['shrink_k']:g}頭ぶんを「人気どおり(1.0)」または「同種レースの比」で足したものです。回収率は100円ずつ買った場合で、区間はレース単位の再抽出による95%区間、「除」は最高配当の1頭を除いた値です。</p>
{sel}
<h3 style="margin-top:26px">参考(説明だけ、判定には使わない)</h3>{desc}</details></section>

<section><details><summary><h2 style="display:inline">年ごとの結果</h2></summary><div class="wrap"><table><thead><tr><th>年</th><th>馬場</th><th>頭数</th><th>前半1000m</th><th class="l">1〜3着</th><th>配当</th><th class="l">メモ</th></tr></thead><tbody>{yrs}</tbody></table></div></details></section>

<section><details><summary><h2 style="display:inline">穴で来た馬(6番人気以下の3着内)</h2></summary><div class="wrap"><table><thead><tr><th>年</th><th class="l">馬名</th><th>着</th><th>人気</th>{"".join(f"<th class='l'>{esc(MATCH_TITLES[m])}</th>" for m in mitems)}</tr></thead><tbody>{ana}</tbody></table></div><p class="note">—は記録なし(2013年以前の年はリピーター・実績・脚質を集計していない、など)。</p></details></section>

<section><h2>記録のしかた</h2><ul class="note">
<li>このページの予想(今年の各馬の区分・記号・合計、モデルの値)は版ごとに凍結して保存し、上書きしません。評価に使うのは当日版です。</li>
<li>当たりは3着以内、比べる相手は人気(見込み)です。指標は、合計スコアの人気で補正した効き目と、合計スコア帯ごとの実÷見込みの並びです。判定は重賞が50レースたまってからにします。それまでは記述だけです。</li>
<li>項目・区切り・閾値は集計の前に設定ファイルに凍結しました(結果を見て物差しを替えません)。</li></ul></section>
"""


def head_html(title):
    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;600;700&family=Zen+Kaku+Gothic+New:wght@700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><main>
"""


def race_header(T, stage, made, h="h1"):
    stage_lab = "暫定版(前夜)" if stage == "provisional" else "当日版"
    return f"""<header style="display:flex;flex-direction:column;gap:8px">
<div><span class="pill {'prov' if stage=='provisional' else ''}">{stage_lab}</span> <span class="pill">重賞特別予想 第{T.get('issue') or '?'}号</span></div>
<{h}>{esc(T['title'])}{T.get('year', T['target_date'][:4])} 特別予想 — 過去{len(T['years'])}回の傾向と今年の出走馬</{h}>
<div class="meta"><span>{esc(race_label(T))}</span><span>作成 {made}</span><span>出走表・人気: 馬柱 {esc(T.get('newspaper_mtime') or '未取得')} 時点({'前日発売' if stage=='provisional' else '当日朝'})</span>
<span>傾向の集計 {esc(T['made'])}・設定 {esc(T['config_version'])}・コード {esc(T['git'])}</span></div></header>
"""


def page(T, stage, models, arere, W=None):
    made = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (head_html(f"{T['title']}{T.get('year', T['target_date'][:4])} 特別予想") + "<!--grade-race-body-->\n" + race_header(T, stage, made)
            + race_body(T, stage, models, arere, W, made) + "<!--/grade-race-body-->\n</main></body></html>")


def code_sha():
    h = hashlib.sha256()
    for f in sorted(Path(__file__).resolve().parent.glob("*.py")) + [Path(__file__).resolve().parent / "config.json"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def freeze(a, d, T, W, models):
    """検査に合格したページだけ凍結する(2026-11-05〜)。入力の trends/weights も版ごとに写す"""
    frz = d / f"prediction_{a.stage}.json"
    if frz.exists():
        print("凍結は既にある(上書きしない)", frz)
        return
    if not T["runners"]:
        print("出走表が無いので凍結しない")
        return
    ck = d / f"check_{a.stage}.json"
    C = json.loads(ck.read_text(encoding="utf-8")) if ck.exists() else None
    page_sha = sha(d / f"page_{a.stage}.html")
    if not C or not C.get("pass") or C.get("page_sha") != page_sha:
        raise SystemExit(f"!! 検査に合格したページではない(check_{a.stage}.json の合格・sha が一致しない)。凍結しない")
    if not C.get("name_verified") and not a.allow_unverified:
        raise SystemExit("!! レース名を3連複印の記録で確かめられていない(race_id の取り違えの恐れ)。確かめたうえで --allow-unverified")
    for nm in ("trends", "weights"):
        src = d / f"{nm}.json"
        if src.exists():
            (d / f"{nm}_{a.stage}.json").write_bytes(src.read_bytes())
    (d / f"page_{a.stage}_frozen.html").write_bytes((d / f"page_{a.stage}.html").read_bytes())
    frz.write_text(json.dumps({
        "made": datetime.now().isoformat(timespec="seconds"), "stage": a.stage, "race_id": a.race_id,
        "race": T.get("race"), "title": T.get("title"), "issue": T.get("issue"), "target_date": T["target_date"],
        "grade": (T.get("lineage") or {}).get("grade"), "surface": (T.get("lineage") or {}).get("surface"),
        "match_excluded": T.get("match_excluded", []),
        "git": T["git"], "code_sha": code_sha(), "config_version": T["config_version"], "ledger_declaration": T["config"]["ledger_declaration"],
        "page_sha": page_sha, "check": C, "learn_key": (W or {}).get("learn_key"),
        "trends_sha": sha(d / "trends.json"), "weights_sha": sha(d / "weights.json") if W else None,
        "weights_runners": [{k: x.get(k) for k in ("umaban", "Ep", "Ep_cal", "Ew", "total_beta", "p_adj")} for x in W["runners"]] if W else None,
        "newspaper_mtime": T.get("newspaper_mtime"),
        "models": {k: {"src": v["src"], "time": v["time"], "sha": sha(v["src"]), "by_umaban": v["by_umaban"]} for k, v in models.items()},
        "runners": [{k: r[k] for k in ("umaban", "horse_id", "horse_name", "ninki", "odds", "match", "score")} for r in T["runners"]],
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("凍結", frz)
    # 凍結の一覧(追記だけ)と、そのときのコードの写し(Git 管理外のため)
    cs = code_sha()
    cd = GR / "_code" / cs
    if not cd.exists():
        cd.mkdir(parents=True)
        for f in sorted(Path(__file__).resolve().parent.glob("*.py")) + [Path(__file__).resolve().parent / x for x in ("config.json", "races.json")]:
            (cd / f.name).write_bytes(f.read_bytes())
    with open(GR / "frozen_manifest.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "race_id": a.race_id, "stage": a.stage,
                             "prediction_sha": sha(frz), "page_sha": page_sha, "code_sha": cs}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stage", choices=["provisional", "raceday"], required=True)
    ap.add_argument("--out")
    ap.add_argument("--no-freeze", action="store_true", help="(互換のため残す。2026-11-05〜 既定で凍結しない)")
    ap.add_argument("--freeze", action="store_true", help="検査(check_grade_page.py)に合格したページを凍結する。ページは作り直さない")
    ap.add_argument("--allow-unverified", action="store_true", help="レース名を照合できないまま凍結する(確かめたうえで)")
    a = ap.parse_args()
    d = GR / a.race_id
    T = json.loads((d / "trends.json").read_text(encoding="utf-8"))
    set_titles(T)
    models = load_models(a.race_id, T["target_date"]) if a.stage == "raceday" else {}
    arere = None
    if a.stage == "raceday":
        p = PROJ / "analysis" / "arere_2026_10_05" / "out_scores" / f"scores_{T['target_date'].replace('-', '')}.json"
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            r = j.get(a.race_id) if isinstance(j, dict) else None
            if r is None and isinstance(j, dict):
                r = next((x for x in j.get("races", []) if isinstance(x, dict) and x.get("race_id") == a.race_id), None)
            if r:
                arere = ", ".join(f"{k}={v}" for k, v in r.items() if k in ("are", "arenai", "pay_med", "arere", "arenai_pct", "payout_median"))
    wp = d / "weights.json"
    W = json.loads(wp.read_text(encoding="utf-8")) if wp.exists() else None
    if W and W.get("newspaper_mtime") != T.get("newspaper_mtime"):
        print(f"注意: 重みの馬柱時刻 {W.get('newspaper_mtime')} と傾向の馬柱時刻 {T.get('newspaper_mtime')} が違う(factor_weights.py を回し直す)")
    if a.freeze:
        mp = d / f"models_{a.stage}.json"
        models = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else models  # ページに載せたモデル値
        return freeze(a, d, T, W, models)
    if (d / f"prediction_{a.stage}.json").exists() and not a.out:
        print(f"凍結済み(prediction_{a.stage}.json)なので page_{a.stage}.html は作り直さない")
        return
    h = page(T, a.stage, models, arere, W)
    out = Path(a.out) if a.out else d / f"page_{a.stage}.html"
    out.write_text(h, encoding="utf-8")
    if not a.out:
        (d / f"models_{a.stage}.json").write_text(json.dumps(models, ensure_ascii=False, default=str), encoding="utf-8")
    print("HTML", out)


if __name__ == "__main__":
    main()
