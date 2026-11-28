# -*- coding: utf-8 -*-
"""開催日の夜、確定結果(run_pilot)が入る前に、当日速報(1〜3着)と発走10分後の確定オッズで、予想ごとの的中率・回収率を出す
(2026-11-21 ユーザー依頼「今日の速報で簡易結果を表示、各予想と比較したい(的中率・回収率)」)。

払戻は確定結果ではなく、3連複=発走10分後に取った3連複オッズ×100円、単勝=速報の単勝払戻。確定結果が入ったら results の手順の数字が正本。
見送り/購入は、購入に使った12:00版の固定した指数(out_scores/frozen/scores_D.json、無ければ out_scores/scores_D.json)で判定する(inject_skip_badge.decide と同じ)。
使い方: python quick_compare.py D [IN.html OUT.html]
  IN/OUT を渡すと、ページ(着順予想２)の先頭(時刻表の前)へ集計の枠を差し込む(目印 <!--qcmp--> で置き換え、何度でも同じ結果)。
出力: logs/b2l/quick_compare_D.json
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import inject_skip_badge as SB  # noqa: E402

OLD = Path(r"C:/Users/yuyou/AppData/Local/Temp/claude/c--Users-yuyou-Desktop--------/394156ad-fb7a-45bf-94f3-cbe5b6a82b5e/scratchpad")
COL1 = PROJ / "data" / "jra_pipeline" / "col1_special"
A, B = "<!--qcmp-->", "<!--/qcmp-->"
sys.stdout.reconfigure(encoding="utf-8")


def combos(c1, c2, c3):
    return {frozenset((a, b, c)) for a in c1 for b in c2 for c in c3 if len({a, b, c}) == 3}


def main():
    D = sys.argv[1]
    q = pd.read_csv(OLD / f"quick_result_{D}.csv", dtype=str)
    top3 = {r["race_id"]: frozenset(int(r[f"finish{k}_umaban"]) for k in (1, 2, 3)) for _, r in q.iterrows()
            if all(str(r[f"finish{k}_umaban"]).isdigit() for k in (1, 2, 3))}
    win = {r.race_id: (int(r.finish1_umaban), int(re.sub(r"\D", "", r.tansho_payout))) for r in q.itertuples()}
    o = pd.read_csv(PROJ / "data" / "odds_history_sanrenpuku" / D[:4] / f"{D}.csv.gz", dtype=str)
    o["off"] = o["checkpoint_offset_sec"].astype(int)
    o = o[o["off"] == o.groupby("race_id")["off"].transform("min")]
    sp = {}
    for r in o.itertuples():
        k = frozenset((int(r.umaban_a), int(r.umaban_b), int(r.umaban_c)))
        if r.race_id in top3 and k == top3[r.race_id]:
            sp[r.race_id] = round(float(r.sanrenpuku_odds) * 100)
    fz = PROJ / "analysis" / "arere_2026_10_05" / "out_scores" / "frozen" / f"scores_{D}.json"
    sc = json.loads((fz if fz.exists() else fz.parent.parent / f"scores_{D}.json").read_text(encoding="utf-8"))
    names = pd.read_csv(OLD / f"race_names_{D}.csv", dtype=str) if (OLD / f"race_names_{D}.csv").exists() else None

    rows = {}  # 予想 → [(race_id, 買った, 投資, 払戻)]

    def add(key, rid, bought, cost, pay):
        rows.setdefault(key, []).append((rid, bought, cost, pay))

    per = {}
    for lab, rule, p in (("2位の組", "f2", COL1 / "lifa2" / "effective"), ("現行", "cur", COL1)):
        for rec in json.loads((p / f"weekend_fmark_{D}.json").read_text(encoding="utf-8"))["races"]:
            rid = rec["race_id"]
            if rid not in top3:
                continue
            d = SB.decide(rec, sc.get(rid), rule)
            h = top3[rid] in combos(rec["c1"], rec["c2"], rec["c3"])
            pay = sp.get(rid, 0) if h else 0
            add(f"{lab}(見送りに従う)", rid, d["kind"] == "no", d["cost"], pay)
            add(f"{lab}(全レース買う)", rid, True, d["cost"], pay)
            per.setdefault(rid, {})[lab] = ("購入" if d["kind"] == "no" else "見送り" if d["kind"] == "yes" else "判定なし", h, d["pts"])
    P = pd.concat([pd.read_csv(OLD / f"predictions{s}_{D}.csv", dtype=str) for s in ("", "_shinba", "_mishoubi") if (OLD / f"predictions{s}_{D}.csv").exists()])
    P["r"] = P["pred_rank"].astype(int)
    for rid, g in P.groupby("race_id"):
        if rid not in top3:
            continue
        um = g.sort_values("r")["umaban"].astype(int).tolist()
        for n, pts in ((5, 10), (4, 4), (3, 1)):
            h = top3[rid] <= set(um[:n])
            add(f"BOX{n}(3連複{pts}点)", rid, True, pts * 100, sp.get(rid, 0) if h else 0)
            per.setdefault(rid, {})[f"BOX{n}"] = ("購入", h, pts)
        w = win.get(rid)
        hw = bool(w and w[0] == um[0])
        add("予想1位の単勝", rid, True, 100, w[1] if hw else 0)
        per.setdefault(rid, {})["単勝"] = ("購入", hw, 1)

    # 秋限定DL(DL+秋+③)の3連複10点。購入は東京だけの決まり(それ以外の競馬場は参考)。取消・除外の馬は dl_buylist.py と同じく外して組み直す
    pdl = PROJ / "analysis" / "autumn_dl_2026_10_23" / "out" / "prospective" / f"{D}.json"
    if pdl.exists():
        import numpy as np
        sys.path.insert(0, str(PROJ / "analysis" / "autumn_idx_2026_10_27"))
        import c20_topn as C20
        lam = tuple(json.loads((PROJ / "analysis" / "autumn_dl_2026_10_23" / "out" / "b1_model.json").read_text(encoding="utf-8"))["lam"])
        scr = {}
        for kind, col in (("fuku", "fuku_odds_low"), ("tansho", "win_odds")):
            p = PROJ / "data" / f"odds_history_{kind}" / D[:4] / f"{D}.csv"
            if p.exists():
                od = pd.read_csv(p, dtype=str, encoding="utf-8-sig")
                if col in od.columns:
                    v = pd.to_numeric(od[col], errors="coerce")
                    for rid, u in od.loc[v < 0, ["race_id", "umaban"]].itertuples(index=False):
                        scr.setdefault(rid, set()).add(int(u))
        for rid, rec in json.loads(pdl.read_text(encoding="utf-8"))["races"].items():
            if rid not in top3 or "DL+秋+③" not in rec["models"]:
                continue
            m = rec["models"]["DL+秋+③"]
            t10 = {frozenset(x) for x in m["top10"]}
            out_h = sorted(scr.get(rid, set()) & set(rec["umaban"]))
            if out_h:
                um = np.array(rec["umaban"])
                keep = ~np.isin(um, out_h)
                t10 = {frozenset(x) for x in C20.topk(np.array(m["u"], float)[keep], um[keep], lam, 10)}
            h = top3[rid] in t10
            # 2026-11-22: 購入は東京だけでなく buy_rule.py(東京・3歳以上・1勝以上・新馬除く・発走前の記録)と同じ判定にする
            # (それまでは東京の全レースを「購入」と数えていて、購入リスト・カードの札と合わなかった)
            sys.path.insert(0, str(PROJ / "analysis" / "autumn_idx_2026_10_27"))
            import buy_rule as BR
            tokyo, _why = BR.buy_status(rec.get("racecourse"), rec.get("race_name"), BR.min_age_from_newspaper(rid),
                                        debut=bool(rec.get("debut")), recorded_before_start=bool(rec.get("recorded_before_start")))
            add("秋限定DL(購入)", rid, tokyo, 100 * len(t10), sp.get(rid, 0) if h else 0)
            add("秋限定DL(買わないレース・参考)", rid, not tokyo, 100 * len(t10), sp.get(rid, 0) if h else 0)
            per.setdefault(rid, {})["秋DL"] = ("購入" if tokyo else "参考", h, len(t10))

    summ = []
    for k, v in rows.items():
        b = [x for x in v if x[1]]
        cost, pay = sum(x[2] for x in b), sum(x[3] for x in b)
        hit = sum(1 for x in b if x[3] > 0)
        summ.append(dict(予想=k, 対象=len(v), 買ったレース=len(b), 的中=hit, 的中率=(100 * hit / len(b) if b else None),
                         投資=cost, 払戻=pay, 回収率=(100 * pay / cost if cost else None)))
    out = dict(date=D, races=len(top3), payout_src="3連複=発走10分後の3連複オッズ×100円、単勝=当日速報", summary=summ,
               per_race={rid: {k: list(v) for k, v in d.items()} for rid, d in per.items()}, sanrenpuku=sp)
    (PROJ / "logs" / "b2l" / f"quick_compare_{D}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in summ:
        print(f"{s['予想']:<16} 対象{s['対象']:>3} 買った{s['買ったレース']:>3} 的中{s['的中']:>3} "
              f"的中率 {s['的中率'] if s['的中率'] is None else round(s['的中率'], 1)}% 投資{s['投資']:>6,} 払戻{s['払戻']:>7,} 回収率 {s['回収率'] if s['回収率'] is None else round(s['回収率'], 1)}%")
    if len(sys.argv) >= 4:
        html = Path(sys.argv[2]).read_text(encoding="utf-8")
        html = re.sub(re.escape(A) + ".*?" + re.escape(B), "", html, flags=re.S)
        frag = fragment(D, summ, per, sp, top3, names)
        m = re.search(r'<main[^>]*>|<body[^>]*>', html)
        html = html[:m.end()] + frag + html[m.end():]
        Path(sys.argv[3]).write_text(html, encoding="utf-8", newline="\n")
        print("ページへ差し込み:", sys.argv[3])


def fragment(D, summ, per, sp, top3, names):
    nm = {}
    if names is not None:
        for r in names.itertuples():
            nm[r.race_id] = r
    f = lambda x, d=1: "—" if x is None else f"{x:.{d}f}%"  # noqa: E731
    tr = "".join(
        f"<tr><th scope='row'>{s['予想']}</th><td>{s['買ったレース']}/{s['対象']}</td><td>{s['的中']}</td><td>{f(s['的中率'])}</td>"
        f"<td>¥{s['投資']:,}</td><td>¥{s['払戻']:,}</td><td class='qc-roi{' qc-up' if (s['回収率'] or 0) >= 100 else ''}'>{f(s['回収率'])}</td></tr>"
        for s in summ)
    cols = ["2位の組", "現行", "秋DL", "BOX5", "BOX4", "BOX3", "単勝"]

    def cell(v):
        if not v:
            return "<td>—</td>"
        st, h, _ = v
        sym = "◎" if h else "×"
        cls = "qc-hit" if h else "qc-miss"
        sk = "" if st == "購入" else f"<small>({st})</small>"
        return f"<td class='{cls}'>{sym}{sk}</td>"

    rr = ""
    for rid in sorted(per, key=lambda r: (r[4:6], r[10:])):
        t = "-".join(str(u) for u in sorted(top3[rid]))
        rn = nm.get(rid)
        lab = f"{rid[10:].lstrip('0')}R"
        venue = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}.get(rid[4:6], "")
        rr += (f"<tr><th scope='row'>{venue}{lab}</th><td>{t}</td><td>{('¥%s' % format(sp[rid], ',')) if rid in sp else '—'}</td>"
               + "".join(cell(per[rid].get(c)) for c in cols) + "</tr>")
    css = """<style>
.qcmp{margin:12px 0 18px;padding:14px 16px;border:1px solid var(--line, #d8d8d8);border-radius:8px;background:var(--bg-card, #fff);color:var(--ink, #222)}
.qcmp h2{font-size:1.05rem;margin:0 0 4px}.qcmp p{margin:2px 0 8px;font-size:.82rem;color:var(--ink-soft, #666)}
.qcmp .qc-wrap{overflow-x:auto}.qcmp table{border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums;min-width:100%}
.qcmp th,.qcmp td{padding:4px 8px;border-bottom:1px solid var(--line, #e2e2e2);text-align:right;white-space:nowrap}
.qcmp th[scope=row]{text-align:left;font-weight:600}.qcmp thead th{font-size:.78rem;color:var(--ink-soft, #666);text-align:right}
.qcmp .qc-up{font-weight:700;color:var(--good, #1a7f37)}.qcmp .qc-hit{font-weight:700;color:var(--good, #1a7f37);text-align:center}
.qcmp .qc-miss{color:var(--ink-soft, #888);text-align:center}.qcmp small{font-weight:400;font-size:.72rem;margin-left:2px}
.qcmp details{margin-top:8px}.qcmp summary{cursor:pointer;font-size:.85rem}
</style>"""
    return (A + css + f"""<section class="qcmp" aria-label="今日の簡易結果">
<h2>今日の簡易結果({D[4:6]}/{D[6:]}・速報)</h2>
<p>当日速報の1〜3着で照合。3連複の払戻は発走10分後の3連複オッズ×100円、単勝は速報の払戻。確定結果が入ったら数字が少し変わることがあります。見送り/購入は12:00版の判定のまま。</p>
<div class="qc-wrap"><table><thead><tr><th scope="col" style="text-align:left">予想</th><th scope="col">買った/対象</th><th scope="col">的中</th><th scope="col">的中率</th><th scope="col">投資</th><th scope="col">払戻</th><th scope="col">回収率</th></tr></thead><tbody>{tr}</tbody></table></div>
<details><summary>レースごと(◎=的中、×=不的中、括弧は見送り・参考のレース)</summary>
<div class="qc-wrap"><table><thead><tr><th scope="col" style="text-align:left">レース</th><th scope="col">1〜3着</th><th scope="col">3連複</th>{''.join(f'<th scope="col">{c}</th>' for c in cols)}</tr></thead><tbody>{rr}</tbody></table></div></details>
</section>""" + B)


if __name__ == "__main__":
    main()
