"""重賞特別予想の結果照合と台帳(2026-11-02〜)。

使い方: python scripts/jra_model/grade_race/settle_grade.py --race-id <race_id>(普段は run_grade.py --stage settle から呼ぶ)

- 評価するのは当日版の凍結 prediction_raceday.json(無ければ暫定版を使い、台帳に stage を残す)。凍結ファイルは書き換えない
- 結果: data/race_results/{年}/{日付}.csv(確定)を優先、無ければ data/intraday_results/{日付}.csv(当日速報)。
  あとで確定が入ったら同じコマンドで回し直す(台帳のそのレースの行を置き換える)
- 出力: data/jra_pipeline/grade_race/{race_id}/result.json、全重賞の台帳 data/jra_pipeline/grade_race/ledger.csv(1頭1行)、
  結果を足したページ data/jra_pipeline/grade_race/{race_id}/page_result.html(当日版のページの見出しの下に「結果」の節を差し込む)
- 判定は config の ledger_declaration どおり、台帳が50レースに達してから。それまでは記述だけ(このスクリプトは累計の数字を出すだけ)
"""
import argparse
import html
import json
import os
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gr_common as G  # noqa: E402

PROJ = Path(__file__).resolve().parents[3]
GR = Path(os.environ["GRADE_RACE_DIR"]) if os.environ.get("GRADE_RACE_DIR") else PROJ / "data" / "jra_pipeline" / "grade_race"  # 通し試験は環境変数で別の場所へ
CFG = json.loads((Path(__file__).resolve().parent / "config.json").read_text(encoding="utf-8"))
LEDGER = GR / "ledger.csv"


def esc(x):
    return html.escape("" if x is None else str(x))


def load_result(race_id, date):
    D = date.replace("-", "")
    p = PROJ / "data" / "race_results" / D[:4] / f"{D}.csv"
    if p.exists():
        r = pd.read_csv(p, dtype=str)
        r = r[r.race_id == race_id]
        if len(r):
            return r, "確定(race_results)", p
    p = PROJ / "data" / "intraday_results" / f"{D}.csv"
    if p.exists():
        r = pd.read_csv(p, dtype=str)
        r = r[r.race_id == race_id]
        if len(r):
            return r, "当日速報(intraday_results)", p
    return None, None, None


def load_pays(race_id, date):
    D = date.replace("-", "")
    p = PROJ / "data" / "payouts" / D[:4] / f"{D}.csv"
    if not p.exists():
        return {}
    pp = pd.read_csv(p, dtype=str)
    pp = pp[pp.race_id == race_id]
    out = {}
    for r in pp.itertuples():
        out.setdefault(r.bet_type, []).append({"comb": r.combination, "pay": int(float(r.payout)), "pop": r.popularity if hasattr(r, "popularity") else None})
    return out


def pbinom_tail(ps, a):
    """独立な確率 ps の和(Poisson二項)が a 以下・a 以上になる確率"""
    pmf = np.zeros(len(ps) + 1)
    pmf[0] = 1.0
    for p in ps:
        pmf[1:] = pmf[1:] * (1 - p) + pmf[:-1] * p
        pmf[0] *= (1 - p)
    return float(pmf[:a + 1].sum()), float(pmf[a:].sum())


def ledger_summary(lg):
    """台帳の累計(記述のみ)。合計スコア帯ごとの 3着内/見込みと、人気どおりでもこの数以下・以上になる確率、補正後確率の対数尤度の人気との差。"""
    lg = lg[lg.in3.notna()].copy()
    if not len(lg):
        return {}
    lg["band"] = np.where(lg.score <= -1, "−1以下", np.where(lg.score >= 1, "+1以上", "0"))
    bands = {}
    for b, g in lg.groupby("band"):
        A = int(g.in3.sum())
        le, ge = pbinom_tail(g.Ep.fillna(0).clip(0, 1).values, A)
        bands[b] = {"n": int(len(g)), "A": A, "E": round(float(g.Ep.sum()), 2), "p_le": round(le, 3), "p_ge": round(ge, 3)}
    e = lg.Ep.clip(1e-4, 1 - 1e-4)
    q = lg.p_adj.fillna(lg.Ep).clip(1e-4, 1 - 1e-4)
    y = lg.in3
    ll = (y * np.log(q) + (1 - y) * np.log(1 - q)) - (y * np.log(e) + (1 - y) * np.log(1 - e))
    n_r = lg.race_id.nunique()
    out_cal = None
    if "Ep_cal" in lg:
        c = pd.to_numeric(lg.Ep_cal, errors="coerce")
        m = c.notna()
        if m.any():
            cc = c[m].clip(1e-4, 1 - 1e-4)
            qq, yy = q[m], y[m]
            l2 = (yy * np.log(qq) + (1 - yy) * np.log(1 - qq)) - (yy * np.log(cc) + (1 - yy) * np.log(1 - cc))
            out_cal = round(float(l2.sum()) / lg[m].race_id.nunique() * 100, 3)
    return {"n_races": int(n_r), "bands": bands, "p_adj_vs_pop_per100": round(float(ll.sum()) / n_r * 100, 3), "p_adj_vs_cal_per100": out_cal,
            "need": CFG["ledger_declaration"]["min_races_for_judgement"]}


def result_section(P, res, src, pays, summ):
    runners = {r["umaban"]: r for r in P["runners"]}
    wr = {x["umaban"]: x for x in (P.get("weights_runners") or [])}
    adj_rank = {u: i + 1 for i, u in enumerate(sorted(wr, key=lambda u: -(wr[u]["p_adj"] or 0)))}
    rows = []
    for _, r in res.sort_values("fin_i", na_position="last").iterrows():
        u = int(r.umaban)
        pr = runners.get(u, {})
        w = wr.get(u, {})
        fin = "—" if r.fin_i != r.fin_i else f"{int(r.fin_i)}着"
        cls = "ok" if r.fin_i == r.fin_i and r.fin_i <= 3 else ""
        rows.append(f"<tr><td class='{cls}'>{fin}</td><td>{u}</td><td class='l'><b>{esc(pr.get('horse_name') or r.horse_name)}</b></td>"
                    f"<td>{esc(pr.get('ninki'))}</td><td>{'' if not w.get('Ep') else f'{w['Ep']*100:.1f}%'}</td>"
                    f"<td>{'' if not w.get('p_adj') else f'{w['p_adj']*100:.1f}%'}({adj_rank.get(u, '—')}位)</td>"
                    f"<td class='score'>{pr.get('score', 0):+d}</td></tr>")
    pay_txt = " / ".join(f"{k} {'・'.join(f'{x['comb']} {x['pay']:,}円' for x in v)}" for k, v in pays.items() if k in ("単勝", "複勝", "馬連", "3連複"))
    top3 = res[res.fin_i <= 3].sort_values("fin_i")
    sc = [runners.get(int(u), {}).get("score", 0) for u in top3.umaban]
    bands = summ.get("bands", {})
    btxt = "、".join(f"{b} {v['A']}/{v['E']:.1f}" + (f"(人気どおりでもこれ以下 {v['p_le']*100:.0f}%・以上 {v['p_ge']*100:.0f}%)" if 'p_le' in v else "")
                     for b, v in bands.items())
    return f"""<section style="border-color:var(--accent)"><h2>結果({esc(src)})</h2>
<p class="lead">1〜3着: {'、'.join(f"{int(r.fin_i)}着 {esc(r.horse_name)}({esc(runners.get(int(r.umaban), {}).get('ninki'))}人気・合計{s:+d})" for (_, r), s in zip(top3.iterrows(), sc))}。</p>
<p class="note">配当: {esc(pay_txt) or '未取得'}</p>
<div class="wrap"><table><thead><tr><th>着</th><th>馬番</th><th class="l">馬名</th><th>人気</th><th>人気から見込む3着内</th><th>補正後3着内(順位)</th><th>該当表の合計</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="note">評価に使ったのは{'当日版' if P['stage'] == 'raceday' else '暫定版'}の凍結({esc(P['made'])})です。重賞の台帳の累計は {summ.get('n_races', 0)}レース
(合計スコア帯ごとの3着内/見込み: {esc(btxt) or '—'}、補正後確率の人気との差 100レースあたり {summ.get('p_adj_vs_pop_per100', 0):+.2f})。
判定は{summ.get('need', 50)}レースたまってからで、それまでは記述だけです。</p></section>"""


def add_final_and_result(h, res):
    """当てはまり表に「最終」(合計+1以上✓・−1以下✗・0は−)と「結果」(着順)の列を足す(2026-11-07 ユーザー決定、結果ページだけ。予想の値は変えない)"""
    import re
    fp = {int(u): str(f).strip() for u, f in zip(res.umaban, res.finish_pos)}
    hdr_old = '<th>合計</th>'
    if h.count(hdr_old) != 1:
        print("当てはまり表の見出しが見つからない(最終・結果の列は足さない)")
        return h
    h = h.replace(hdr_old, '<th>合計</th><th>最終</th><th>結果</th>', 1)
    h = h.replace('<span>合計 = ✓の数 − ✗の数</span>',
                  '<span>合計 = ✓の数 − ✗の数</span><span>最終 = 合計が+1以上で✓・−1以下で✗・0は−</span><span>結果 = 着順(3着内は緑)</span>', 1)
    row_re = re.compile(r'(<tr><td>[^<]*</td><td>(\d+)</td><td class="l"><b>(?:(?!</tr>).)*?<td class="score">([+\-]\d+)</td>)', re.S)

    def rep(m):
        u, s = int(m.group(2)), int(m.group(3))
        fin = "✓" if s >= 1 else "✗" if s <= -1 else "−"
        cls = {"✓": "ok", "✗": "ng"}.get(fin, "mid")
        f = fp.get(u, "")
        n = re.match(r"^(\d+)", f)
        if n:
            rcls, rt = ("ok" if int(n.group(1)) <= 3 else "mid"), f"{int(n.group(1))}着"
        else:
            rcls, rt = "mid", {"取": "取消", "除": "除外", "中": "中止"}.get(f, f or "—")
        return m.group(1) + f'<td class="{cls}">{fin}</td><td class="{rcls}">{rt}</td>'

    h2, k = row_re.subn(rep, h)
    print(f"当てはまり表に最終・結果の列: {k}行")
    return h2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-id", required=True)
    a = ap.parse_args()
    d = GR / a.race_id
    pf = d / "prediction_raceday.json"
    if not pf.exists():
        pf = d / "prediction_provisional.json"
    if not pf.exists():
        print("凍結した予想が無い(当日版・暫定版とも)。照合しない")
        raise SystemExit(3)
    P = json.loads(pf.read_text(encoding="utf-8"))
    T = json.loads((d / "trends.json").read_text(encoding="utf-8"))
    date = P.get("target_date") or T["target_date"]
    races = json.loads(G.RACES_PATH.read_text(encoding="utf-8"))
    L = races.get(P.get("race") or T.get("race"), {})
    P.setdefault("issue", None)
    P["issue"] = P["issue"] or T.get("issue") or (L.get("issue") or {}).get(date[:4])
    res, src, rp = load_result(a.race_id, date)
    if res is None:
        print("結果がまだ無い(race_results・intraday_results のどちらにも無い)")
        raise SystemExit(2)
    res = res.copy()
    res["fin_i"] = pd.to_numeric(res.finish_pos.str.extract(r"^(\d+)")[0], errors="coerce")
    pays = load_pays(a.race_id, date)
    fin = {int(u): (None if f != f else int(f)) for u, f in zip(res.umaban, res.fin_i)}
    # 除外・取消は出走していない。中止・失格など着順の数字が無い出走馬は「出走した・3着外」(学習側と同じ扱い、2026-11-05〜)
    ran = {int(u): str(fp).strip() not in ("除", "取", "除外", "取消") for u, fp in zip(res.umaban, res.finish_pos)}
    # 確定オッズからの見込み(参考の比べる相手、2026-11-05〜)
    ep_final = {}
    if "odds_final" in res:
        rr = res.copy()
        rr["o"] = pd.to_numeric(rr.odds_final, errors="coerce")
        rr = rr[rr.o.notna()]
        if len(rr):
            ef = G.expected_from_odds(list(rr.o), G.expected_table_cached())
            ep_final = {int(u): (None if e != e else round(float(e), 4)) for u, e in zip(rr.umaban, ef)}
    out = {"race_id": a.race_id, "settled_at": datetime.now().isoformat(timespec="seconds"), "source": src, "source_file": str(rp),
           "evaluated": pf.name, "finish": fin, "pays": pays}
    if (d / "page_result.html").exists():
        (d / "page_result.html").unlink()  # 作り直す前に古い結果ページを消す(途中で失敗しても古い版が載らないように)
    (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 台帳(書き直す前に写しを残す)
    if LEDGER.exists():
        bk = GR / "_ledger_backup"
        bk.mkdir(exist_ok=True)
        (bk / f"ledger_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv").write_bytes(LEDGER.read_bytes())
    # 台帳は1頭1行。同じレースの行は置き換える
    wr = {x["umaban"]: x for x in (P.get("weights_runners") or [])}
    items = CFG["match_items"]
    rows = []
    for r in P["runners"]:
        u = r["umaban"]
        f = fin.get(u)
        w = wr.get(u, {})
        rows.append({"race_id": a.race_id, "race": P.get("race") or T.get("race"), "title": P.get("title") or T.get("title"), "date": date,
                     "issue": P.get("issue") or T.get("issue"), "stage": P["stage"], "config_version": P["config_version"],
                     "umaban": u, "horse_id": r["horse_id"], "horse_name": r["horse_name"], "ninki": r.get("ninki"), "odds": r.get("odds"),
                     "grade": P.get("grade") or L.get("grade"), "surface": P.get("surface") or L.get("surface"),
                     "handicap": int(bool(L.get("handicap"))), "age_group": (L.get("pool") or {}).get("age_group"),
                     "learn_key": P.get("learn_key"),
                     "Ep": w.get("Ep"), "Ep_cal": w.get("Ep_cal"), "Ew": w.get("Ew"), "p_adj": w.get("p_adj"), "Ep_final": ep_final.get(u), "score": r["score"],
                     **{f"m_{it}": r["match"][it]["sym"] for it in items},
                     "fin": f, "ran": int(ran.get(u, False)),
                     "in3": (int(f <= 3) if f is not None else (0 if ran.get(u) else None)),
                     "win": (int(f == 1) if f is not None else (0 if ran.get(u) else None)),
                     "result_source": src, "settled_at": out["settled_at"]})
    new = pd.DataFrame(rows)
    if LEDGER.exists():
        old = pd.read_csv(LEDGER, dtype={"race_id": str, "horse_id": str})
        new = pd.concat([old[old.race_id != a.race_id], new], ignore_index=True)
    new = new.sort_values(["date", "race_id", "umaban"])
    new.to_csv(LEDGER, index=False, encoding="utf-8")
    lg = new.copy()
    for c in ("Ep", "Ep_cal", "p_adj", "score", "in3", "fin"):
        lg[c] = pd.to_numeric(lg[c], errors="coerce")
    summ = ledger_summary(lg)
    out["ledger_summary"] = summ
    (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ページに結果の節を差し込む(当日版のページが元。凍結の中身は変えない)
    # 凍結したときのページの写し(2026-11-05〜)。無い古い記録は凍結前からのページ
    st = "raceday" if P["stage"] == "raceday" else "provisional"
    src_page = d / f"page_{st}_frozen.html"
    if not src_page.exists():
        src_page = d / f"page_{st}.html"
    if src_page.exists():
        h = src_page.read_text(encoding="utf-8")
        sec = result_section(P, res, src, pays, summ)
        h = h.replace("</header>", "</header>\n" + sec, 1)
        h = add_final_and_result(h, res)
        (d / "page_result.html").write_text(h, encoding="utf-8")
        out["page_sha"] = __import__("hashlib").sha256((d / "page_result.html").read_bytes()).hexdigest()[:16]
        out["page_from"] = src_page.name
        (d / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("HTML", d / "page_result.html")
    print(f"結果 {src}: " + "、".join(f"{v}着 {k}番" for k, v in sorted(fin.items(), key=lambda t: (t[1] is None, t[1])) if v and v <= 3))
    print(f"台帳 {LEDGER}: {summ.get('n_races')}レース  帯 {summ.get('bands')}  補正後−人気 {summ.get('p_adj_vs_pop_per100')}/100R")


if __name__ == "__main__":
    main()
