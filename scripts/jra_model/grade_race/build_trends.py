"""重賞特別予想: 過去の同じレースの傾向表(人気で補正した A/E)と、今年の出走馬の該当表を作る(2026-10-31〜)。

使い方: python scripts/jra_model/grade_race/build_trends.py --race tennosho_autumn --year 2026
出力:  data/jra_pipeline/grade_race/{race_id}/trends.json

物差し(config.json に凍結):
- A=実際の3着内頭数、E=単勝確定オッズの経験表から見込まれる3着内頭数(gr_common.expected_place)
- 寄せた値は2つ: 人気どおり(1.0)へ (A+k)/(E+k)、同種レース全体(races.json の pool)へ (A+k·R)/(E+k)
- ✓/✗ は両方が同じ向きに閾値を超えたときだけ。E<min_E のマスは「標本不足」
- 「効く条件」は selection_tables の各表で値が最大のマスを候補に上位3つ。偶然確率は E に従う乱数で全マスの最大を作って比べる
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gr_common as G  # noqa: E402

CFG, PROJ = G.CFG, G.PROJ


def lineage_sets(d, ids_by_year):
    out = {}
    for y, rid in ids_by_year.items():
        s = d[(d.race_id == rid) & d.ran]
        out[str(y)] = set(s[s.fin <= 3].horse_id)
        out[f"{y}_all"] = set(s.horse_id)
    return out


def np1_of(race_id, horse_id):
    p = PROJ / "data" / "newspaper" / f"{race_id}.csv"
    if not p.exists():
        return None
    n = NP_CACHE.get(race_id)
    if n is None:
        n = pd.read_csv(p, dtype=str)
        NP_CACHE[race_id] = n
    r = n[n.horse_id == horse_id]
    if not len(r):
        return None
    r = r.iloc[0]
    if pd.isna(r.get("past1_date")):
        if pd.isna(r.get("past2_date")):
            return None
        # 前走欄だけ空で前々走がある = 前走を馬柱が読めていない(海外のレース等)。前走は不明として扱う
        return {"unknown": True, "past2": f"{r.past2_date.replace('.', '-')} {r.past2_race_name} {r.past2_finish}着"}
    cls = str(r.get("past1_race_class", ""))
    g = {"GI": "GI", "GII": "GII", "GIII": "GIII", "G1": "GI", "G2": "GII", "G3": "GIII",
         "JpnI": "GI", "JpnII": "GII", "JpnIII": "GIII", "Jpn1": "GI", "Jpn2": "GII", "Jpn3": "GIII"}.get(cls, "")
    fin = pd.to_numeric(r.get("past1_finish"), errors="coerce")
    return {"date": pd.to_datetime(r.past1_date.replace(".", "-")), "grade": g, "fin": fin, "name": str(r.past1_race_name)}


NP_CACHE = {}


def sire_of(hid):
    p = PROJ / "data" / "pedigree" / f"{hid}.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p, dtype=str, usecols=lambda c: c in ("ped_S_name_ja", "ped_SS_name_ja")).iloc[0]
    return r.get("ped_S_name_ja")


def build_rows(d, s, lin_runs_fn, target_fn, with_np=False, extra=False):
    hist = HIST
    rows = []
    for _, r in s.iterrows():
        row = r.to_dict()
        row["np1"] = np1_of(r.race_id, r.horse_id) if with_np else None
        tg = target_fn(r)
        f = G.horse_features(row, hist, lin_runs_fn(r), tg)
        if HANDICAP and r.get("kin_rel") == r.get("kin_rel") and r.get("kin_rel") is not None:
            f["kinryo_rel"] = G.bin_label(r["kin_rel"], CFG["bins"]["kinryo_rel"])
        if extra:
            if tg["year"] not in PACE_EX and r.c4_rel == r.c4_rel:
                f["this_race_corner4"] = "4角で前3割" if r.c4_rel <= 0.30 else "4角で中団" if r.c4_rel <= 0.60 else "4角で後ろ4割"
            f["jockey"] = r.jockey_name
            f["sire"] = sire_of(r.horse_id)
        rows.append({**{k: r[k] for k in ("race_id", "horse_id", "horse_name", "fin", "pop", "odds", "Ep", "Ew", "umaban")},
                     "year": int(r.date.year), **f})
    return pd.DataFrame(rows)


def cell_stats(df, col, pay_win, pay_place):
    out = []
    for v, g in df.dropna(subset=[col]).groupby(col):
        A = float((g.fin <= 3).sum())
        E = float(g.Ep.sum())
        W = float((g.fin == 1).sum())
        Ew = float(g.Ew.sum())
        ret_w = np.array([pay_win.get((r, int(u)), 0) for r, u in zip(g.race_id, g.umaban)], float)
        ret_p = np.array([pay_place.get((r, int(u)), 0) for r, u in zip(g.race_id, g.umaban)], float)
        per = {}
        for lo, hi in CFG["periods"]:
            gg = g[g.year.between(lo, hi)]
            per[f"{lo}-{hi}"] = {"n": int(len(gg)), "A": int((gg.fin <= 3).sum()), "E": round(float(gg.Ep.sum()), 2)}
        ry = max(df.year) - CFG["recent_years"] + 1
        gr = g[g.year >= ry]
        out.append({"value": v, "n": int(len(g)), "A": int(A), "E": round(E, 3), "W": int(W), "Ew": round(Ew, 3),
                    "periods": per, "recent": {"n": int(len(gr)), "A": int((gr.fin <= 3).sum()), "E": round(float(gr.Ep.sum()), 2)},
                    "roi_win": roi(g, ret_w), "roi_place": roi(g, ret_p),
                    "placed": [f"{y} {nm}({int(fi)}着・{int(p)}人気)" for y, nm, fi, p in
                               g[g.fin <= 3].sort_values(["year", "fin"])[["year", "horse_name", "fin", "pop"]].itertuples(index=False)]})
    return out


def roi(g, ret):
    if not len(g):
        return None
    races = g.race_id.values
    pct = ret.sum() / (100 * len(g)) * 100
    ex = ret.copy()
    if ex.max() > 0:
        ex[np.argmax(ex)] = 0
        pct_ex = ex.sum() / (100 * (len(g) - 1)) * 100 if len(g) > 1 else None
    else:
        pct_ex = pct
    rng = np.random.default_rng(20261031)
    ur = np.unique(races)
    idx = {r: np.where(races == r)[0] for r in ur}
    bs = []
    for _ in range(CFG["bootstrap_n"]):
        pick = rng.choice(ur, len(ur))
        ii = np.concatenate([idx[r] for r in pick])
        bs.append(ret[ii].sum() / (100 * len(ii)) * 100)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"pct": round(pct, 1), "lo": round(lo, 1), "hi": round(hi, 1), "pct_ex_max": None if pct_ex is None else round(pct_ex, 1)}


def shrink(A, E, R):
    k = CFG["shrink_k"]
    return (A + k) / (E + k), (A + k * R) / (E + k)


def sym(s1, sR, E):
    if E < CFG["min_E"]:
        return "標本不足"
    if s1 >= CFG["thr_good"] and sR >= CFG["thr_good"]:
        return "✓"
    if s1 <= CFG["thr_bad"] and sR <= CFG["thr_bad"]:
        return "✗"
    return "−"


def stat_value(s1, sR):
    """両方の寄せた値が同じ向きのとき、控えめな方の |log|。逆向きなら0。"""
    a, b = np.log(s1), np.log(sR)
    return np.where(np.sign(a) == np.sign(b), np.minimum(np.abs(a), np.abs(b)), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", default="tennosho_autumn")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--out", help="書き出し先(既定 data/jra_pipeline/grade_race/{race_id}/trends.json)。作り直しの確かめ用")
    a = ap.parse_args()
    L = G.RACES[a.race]
    global PACE_EX, HANDICAP, SEL
    PACE_EX = set(int(y) for y in L.get("pace_exclude_years", []))
    HANDICAP = bool(L.get("handicap"))
    SEL = CFG["selection_tables"] + (CFG["handicap_tables"] if HANDICAP else [])
    target_id = L["target"][str(a.year)]
    global TARGET_DATE
    TARGET_DATE = L["target_date"][str(a.year)]
    past = {int(y): rid for y, rid in L["past"].items() if a.year - CFG["years_back"] <= int(y) < a.year}

    global HIST
    print("読み込み…", flush=True)
    d = G.load_results()
    HIST = G.History(d)
    tab = G.expected_table(d)
    lin = lineage_sets(d, past)

    # 支払い(単勝・複勝)
    pay_win, pay_place = {}, {}
    for y in sorted(set(int(r[:4]) for r in past.values())):
        for f in (PROJ / "data" / "payouts" / str(y)).glob("*.csv"):
            p = pd.read_csv(f, dtype=str)
            p = p[p.bet_type.isin(["単勝", "複勝"])]
            for r in p.itertuples():
                for u in str(r.combination).split("-"):
                    if u.isdigit():
                        (pay_win if r.bet_type == "単勝" else pay_place)[(r.race_id, int(u))] = float(r.payout)

    # 過去のこのレース
    s = G.expected_place(d, tab, list(past.values()))
    s["kin_rel"] = s.groupby("race_id").kin.transform("max") - s.kin
    tgt = {"venue": L["venue"], "surface": L["surface"], "distance": L["distance"], "grade": L["grade"],
           "prev_keys": L.get("prev_race_keys"), "prev_fallback": L.get("prev_race_fallback")}
    # 過去の年の「同じ場の実績」と前走の格の比較は、その年に実際に行われた場・格で判定(代替開催・昇格の年、2026-11-05a)
    past_df = build_rows(d, s, lambda r: lin, lambda r: {**tgt, "venue": r.racecourse, "grade": r.grade or L["grade"], "year": int(r.date.year)},
                         with_np=True, extra=True)

    # 比較の母集団(同種レース全体、このレースは除く)
    P = L["pool"]
    y0 = min(past)
    vmask = (d.racecourse == P["venue"]) if P.get("venue") else True  # venue が空なら場で絞らない(2026-11-05a)
    cand = d[vmask & (d.surface == P["surface"]) & d.dist.between(P["dist_min"], P["dist_max"])
             & d.grade.isin(P["grades"]) & d.date.dt.year.between(y0, a.year - 1) & ~d.race_id.isin(past.values()) & d.ran]
    agg = cand.groupby("race_id").agg(maxage=("age", "max"), allf=("sex", lambda x: (x == "牝").all()), name=("race_name", "first"))
    ag = P.get("age_group") or ("古馬混合" if P.get("older_mixed") else None)
    keep = agg[agg.maxage >= 4] if ag == "古馬混合" else agg[agg.maxage == 2] if ag == "2歳" else agg[agg.maxage == 3] if ag == "3歳" else agg
    if P["exclude_female_only"]:
        keep = keep[~keep.allf]
    if P.get("female_only"):  # 牝馬限定戦だけに絞る(2026-11-13 ユーザー決定、エリザベス女王杯)
        keep = keep[keep.allf]
    pool_ids = list(keep.index)
    if len(pool_ids) < 10:
        raise SystemExit(f"!! 同種レースが {len(pool_ids)} レースしかない(races.json の pool を見直す)。止めます")
    if len(pool_ids) < 30:
        print(f"注意: 同種レースは {len(pool_ids)} レース(30未満)。同種へ寄せた値は振れやすい", flush=True)
    sp = G.expected_place(d, tab, pool_ids)
    sp["nname"] = sp.race_name.map(G.norm_name)
    # 母集団のリピーター: 同じ名前(第N回・格表記を除く)の過去3年
    by_name = {}
    for (nm, yy), g in d[d.ran & d.race_name.notna()].assign(nname=lambda x: x.race_name.map(G.norm_name), yy=lambda x: x.date.dt.year)[
            lambda x: x.nname.isin(set(sp.nname))].groupby(["nname", "yy"]):
        by_name.setdefault(nm, {})[str(yy)] = set(g[g.fin <= 3].horse_id)
        by_name[nm][f"{yy}_all"] = set(g.horse_id)
    pool_df = build_rows(d, sp, lambda r: by_name.get(G.norm_name(r.race_name), {}),
                         lambda r: {"venue": r.racecourse, "surface": r.surface, "distance": int(r.dist), "year": int(r.date.year), "grade": r.grade,
                                    "prev_keys": tgt["prev_keys"], "prev_fallback": tgt["prev_fallback"]})
    print(f"過去 {len(past)} 回 {len(past_df)} 頭 / 母集団 {len(pool_ids)} レース {len(pool_df)} 頭", flush=True)

    # 表
    tables = {}
    all_cells = []  # (table, value, mask over past_df, E, R)
    for t in SEL + CFG["descriptive_tables"]:
        if t not in past_df:
            continue
        cells = cell_stats(past_df, t, pay_win, pay_place)
        R_map = {}
        if t in pool_df:
            for v, g in pool_df.dropna(subset=[t]).groupby(t):
                Ep = g.Ep.sum()
                R_map[v] = {"A": int((g.fin <= 3).sum()), "E": round(float(Ep), 2), "R": float((g.fin <= 3).sum() / Ep) if Ep >= CFG["min_E"] else 1.0}
        for c in cells:
            pr = R_map.get(c["value"], {"A": 0, "E": 0.0, "R": 1.0})
            c["pool"] = pr
            s1, sR = shrink(c["A"], c["E"], pr["R"])
            c["ae_raw"] = round(c["A"] / c["E"], 3) if c["E"] > 0 else None
            c["s1"], c["sR"] = round(s1, 3), round(sR, 3)
            c["sym"] = sym(s1, sR, c["E"])
            if "不明" in str(c["value"]):  # データの欠けで、傾向の区分ではない
                c["sym"] = "不明"
                continue
            if t in SEL and c["E"] >= CFG["min_E"]:
                all_cells.append((t, c["value"], (past_df[t] == c["value"]).values, pr["R"], c))
        tables[t] = cells

    # 偶然確率: 各馬を期待3着内確率で独立に3着内とする乱数(Poisson二項)で、全マスの最大の値を作る
    rng = np.random.default_rng(1101)
    p = past_df.Ep.values
    M = np.array([m for _, _, m, _, _ in all_cells], float)
    E = M @ p
    Rv = np.array([R for _, _, _, R, _ in all_cells])
    k = CFG["shrink_k"]
    mx = []
    for _ in range(CFG["mc_sims"] // 1000):
        S = (rng.random((1000, len(p))) < p).astype(float)
        A = S @ M.T
        v = stat_value((A + k) / (E + k), (A + k * Rv) / (E + k))
        mx.append(v.max(axis=1))
    mx = np.concatenate(mx)
    for t, v, m, R, c in all_cells:
        obs = float(stat_value(c["s1"], c["sR"]))
        c["stat"] = round(obs, 4)
        c["p_chance"] = round(float((mx >= obs - 1e-12).mean()), 4)

    # 効く条件: 表ごとに最大のマス → ✓/✗ のものだけ、上位3つ
    best = []
    for t in SEL:
        cs = [c for c in tables.get(t, []) if c.get("stat") is not None]
        if not cs:
            continue
        c = max(cs, key=lambda c: c["stat"])
        if c["sym"] in ("✓", "✗"):
            best.append({"table": t, **{k2: c[k2] for k2 in ("value", "A", "E", "n", "s1", "sR", "sym", "p_chance", "stat")}})
    best = sorted(best, key=lambda b: -b["stat"])[:3]

    # 年ごとのまとめ
    years = []
    for y, rid in sorted(past.items()):
        g = d[(d.race_id == rid)].sort_values("fin")
        top = g[g.fin <= 3]
        laps = pd.read_csv(PROJ / "data" / "lap_times" / str(y) / f"{g.race_date.iloc[0].replace('-', '')}.csv", dtype=str) \
            if (PROJ / "data" / "lap_times" / str(y) / f"{g.race_date.iloc[0].replace('-', '')}.csv").exists() else None
        f1000 = None
        if laps is not None:
            lp = laps[laps.race_id == rid]
            lp = pd.to_numeric(lp.sort_values("segment_index", key=lambda x: x.astype(int)).lap_time_sec, errors="coerce").values
            if len(lp) >= 10:
                f1000 = round(float(lp[:5].sum()), 1)
        pays = {}
        pf = PROJ / "data" / "payouts" / str(y) / f"{g.race_date.iloc[0].replace('-', '')}.csv"
        if pf.exists():
            pp = pd.read_csv(pf, dtype=str)
            pp = pp[(pp.race_id == rid) & (pp["rank"] == "1")]
            pays = {r.bet_type: int(float(r.payout)) for r in pp.itertuples() if r.bet_type in ("単勝", "馬連", "3連複", "3連単")}
        years.append({"year": y, "race_id": rid, "going": g.going.iloc[0], "n": int(g.ran.sum()), "first1000": f1000,
                      "time": str(g[g.fin == 1].iloc[0].get("time", "")) if "time" in g else "",
                      "top3": [{"fin": int(r.fin), "name": r.horse_name, "pop": int(r["pop"]), "jockey": r.jockey_name, "age": r.sex_age,
                                "l3f": r.last_3f} for _, r in top.iterrows()],
                      "pays": pays, "note": L.get("notes", {}).get(str(y))})

    # 穴(6番人気以下の3着内)
    ana = past_df[(past_df.fin <= 3) & (past_df["pop"] >= 6)]
    ana_rows = ana[["year", "horse_name", "fin", "pop"] + [c for c in CFG["match_items"] if c in ana]].to_dict("records")

    # 該当項目のうち、過去の出走馬で区分が1つしかないもの(2歳戦の年齢・リピーター等)は対象外(config 2026-11-02a)
    excluded = []
    if CFG.get("match_constant_exclude"):
        for it in CFG["match_items"]:
            vals = past_df[it].dropna() if it in past_df else pd.Series([], dtype=object)
            vals = vals[~vals.astype(str).str.contains("不明")]
            if vals.nunique() <= 1:
                excluded.append(it)

    # 今年の出走馬
    runners = []
    npf = PROJ / "data" / "newspaper" / f"{target_id}.csv"
    np_time = None
    if npf.exists():
        np_time = datetime.fromtimestamp(npf.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        n = pd.read_csv(npf, dtype=str)
        NP_CACHE[target_id] = n
        D = pd.Timestamp(TARGET_DATE)
        lin_t = lineage_sets(d, {y: rid for y, rid in L["past"].items()})
        nn = len(n)
        kin = pd.to_numeric(n.get("bias_weight_carried"), errors="coerce") if "bias_weight_carried" in n else pd.Series([np.nan] * nn)
        kin_rel = kin.max() - kin
        for _, r in n.iterrows():  # _ は 0 始まりの行番号(read_csv の既定の索引)
            hid = r.horse_id
            hh = HIST.g.get(hid)
            tn = hh.iloc[-1].trainer_name if hh is not None and len(hh) else ""
            row = {"date": D, "horse_id": hid, "umaban_i": float(r.umaban), "waku": r.waku, "n_run": nn,
                   "age": pd.to_numeric(str(r.get("bias_sex_age", ""))[1:], errors="coerce"), "sex": str(r.get("bias_sex_age", ""))[:1],
                   "jockey_id": r.get("bias_jockey_id"), "trainer_name": tn, "pop": pd.to_numeric(r.get("bias_ninki"), errors="coerce"),
                   "np1": np1_of(target_id, hid)}
            f = G.horse_features(row, HIST, lin_t, {**tgt, "year": a.year})
            if HANDICAP and kin_rel.iloc[_] == kin_rel.iloc[_]:
                f["kinryo_rel"] = G.bin_label(float(kin_rel.iloc[_]), CFG["bins"]["kinryo_rel"])
            m = {}
            score = 0
            for it in CFG["match_items"]:
                v = f.get(it)
                c = next((c for c in tables.get(it, []) if c["value"] == v), None)
                if it in excluded:
                    sy = "対象外"
                else:
                    sy = "不明" if v is None or "不明" in str(v) else (c["sym"] if c else "該当なし")
                m[it] = {"value": v, "sym": sy, "s1": c["s1"] if c else None, "sR": c["sR"] if c else None}
                score += 1 if sy == "✓" else -1 if sy == "✗" else 0
            runners.append({"umaban": int(r.umaban), "waku": r.waku, "horse_id": hid, "horse_name": r.horse_name,
                            "sex_age": r.get("bias_sex_age"), "jockey": r.get("bias_jockey"), "odds": r.get("bias_win_odds"),
                            "ninki": r.get("bias_ninki"), "sire": sire_of(hid), "prev": f.get("prev_desc"), "prev_src": f.get("prev_src"), "np_prev": f.get("np_prev_desc"),
                            "kinryo": None if kin.iloc[_] != kin.iloc[_] else float(kin.iloc[_]),
                            "features": {k2: f.get(k2) for k2 in SEL if k2 in f}, "match": m, "score": score})

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJ).stdout.strip()
    out = {"race": a.race, "title": L["title"], "target_race_id": target_id, "target_date": TARGET_DATE, "made": datetime.now().isoformat(timespec="seconds"),
           "lineage": {k: L.get(k) for k in ("title", "grade", "venue", "surface", "distance", "condition", "handicap", "pool", "pace_exclude_years", "prev_race_keys", "prev_race_fallback")},
           "issue": (L.get("issue") or {}).get(str(a.year)), "year": a.year, "selection_tables": SEL, "match_excluded": excluded,
           "past_years": [min(past), max(past)], "pool_n_races": len(pool_ids),
           "git": git, "config_version": CFG["version"], "config": CFG, "past_ids": past, "n_past_horses": int(len(past_df)),
           "n_placed": int((past_df.fin <= 3).sum()), "pool": {"n_races": len(pool_ids), "names": sorted(set(sp.race_name.map(G.norm_name)))},
           "tables": tables, "best": best, "years": years, "ana": ana_rows, "runners": runners, "newspaper_mtime": np_time,
           "check": {"E_sum_per_race": past_df.groupby("race_id").Ep.sum().round(3).to_dict()}}
    od = G.GR_DIR / target_id
    od.mkdir(parents=True, exist_ok=True)
    op = Path(a.out) if a.out else od / "trends.json"
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"書き出し {op}  効く条件 {len(best)}  出走馬 {len(runners)}  対象外 {excluded}", flush=True)


TARGET_DATE = None
HIST = None
PACE_EX = set()
HANDICAP = False
SEL = []

if __name__ == "__main__":
    main()
