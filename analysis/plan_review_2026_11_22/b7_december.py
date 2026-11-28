# -*- coding: utf-8 -*-
"""12月に焦点を合わせたプランのための事実(記述のみ)。
1) 12月の開催の形(2017〜2025年): 競馬場・芝ダ・クラス・2歳戦の割合、1区分のレース数
2) 12月とほかの月の違い(2021〜2025年、D3 は年ごとの前向き学習): 勝ち馬の対数確率 D3−市場、BOX5 的中・回収(D3/M0/B0)
3) 掛け合わせの手がかり: D3−市場 の差が 頭数・距離・2歳/3歳以上・人気の割れ方・月 でどれだけ違うか(並べ替え検定)
出力: out/b7_*.csv と標準出力"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent; PROJ = H.parents[1]; OUT = H / "out"
sys.path.insert(0, str(H)); sys.argv = ["x"]
import b1_segment_baseline as B

def rr_year(y):
    fs = glob.glob(str(PROJ / f"data/race_results/{y}/*.csv"))
    return pd.concat([pd.read_csv(f, dtype=str, usecols=["race_id", "race_name", "surface", "distance_m", "racecourse", "horse_id", "finish_pos", "odds_final", "sex_age", "race_date"]) for f in fs])

# 1) 開催の形
rows = []
for y in range(2017, 2026):
    d = rr_year(y)
    d["m"] = d.race_id.str[:4]  # placeholder
    g = d.groupby("race_id").agg(name=("race_name", "first"), surface=("surface", "first"), age=("sex_age", lambda s: s.str[1:].astype(str).str[:1].min()), date=("race_date", "first"), n=("horse_id", "count"))
    rows.append(g.assign(year=y))
R = pd.concat(rows)
R["month"] = pd.to_numeric(R["date"].astype(str).str.extract(r"(\d{4})\D?(\d{1,2})")[1], errors="coerce")
R["venue"] = R.index.str[4:6].map(B.VENUE); R["klass"] = R["name"].map(B.klass)
R["surf"] = R["surface"].map(lambda s: "芝" if "芝" in str(s) else ("ダ" if "ダ" in str(s) else "障"))
R.loc[R["name"].astype(str).str.contains(r"障害|J・?G|\(J", regex=True), "surf"] = "障"  # 11/22 エンジニアのレビュー: 障害戦が芝に混ざっていた
R["two"] = R["age"].eq("2")
print("月の付かないレース", int(R.month.isna().sum()), "/", len(R))
D = R[R.month == 12]
print("\n== 12月の開催(年ごとのレース数と競馬場)")
print(D.groupby("year").agg(R=("n", "size"), 場=("venue", lambda s: "・".join(sorted(s.unique())))).to_string())
print("\n== 12月の 2歳戦の割合 vs ほかの月")
print(R[R.surf != "障"].groupby(R.month == 12)["two"].mean().round(3).to_string())
seg = D[D.surf != "障"].groupby(["venue", "surf", "klass"]).size().unstack("klass").fillna(0).astype(int)
seg["計(9年)"] = seg.sum(axis=1); seg["1年あたり"] = (seg["計(9年)"] / 9).round(1)
seg.to_csv(OUT / "b7_dec_cells.csv", encoding="utf-8-sig"); print("\n== 12月 競馬場×芝ダ×クラス のレース数(2017〜2025の合計)\n", seg.to_string())
print("\n== 12月の重賞(2025年)\n", D[(D.year == 2025) & (D.klass == "重賞")][["date", "venue", "name"]].to_string())

# 2) 12月とほかの月(2021〜2025、D3 前向き)
ll = []
for y in (2021, 2022, 2023, 2024, 2025):
    h = pd.read_parquet(PROJ / f"analysis/box_dl_2026_11_21/out/D3_{y}_horse.parquet")
    rr = rr_year(y); rr["o"] = pd.to_numeric(rr.odds_final, errors="coerce"); rr["fp"] = pd.to_numeric(rr.finish_pos, errors="coerce")
    m = h.merge(rr[["race_id", "horse_id", "o", "fp"]], on=["race_id", "horse_id"], how="inner").dropna(subset=["s", "o"])
    for rid, g in m.groupby("race_id"):
        w = (g["fp"] == 1).to_numpy()
        if w.sum() != 1 or len(g) < 5: continue
        s = g["s"].to_numpy(); ls = s - (np.log(np.exp(s - s.max()).sum()) + s.max())
        q = 1 / g["o"].to_numpy(); q = q / q.sum(); lq = np.log(q)
        ent = float(-(q * lq).sum())  # 人気の割れ方(市場のエントロピー)
        ll.append({"race_id": rid, "year": y, "d": float(ls[w][0] - lq[w][0]), "ll_dl": float(ls[w][0]), "ll_mk": float(lq[w][0]), "ent": ent, "n": len(g)})
L = pd.DataFrame(ll).set_index("race_id").join(R[["month", "venue", "surf", "klass", "two", "surface"]])
L = L[L.surf != "障"]
L = L.join(R["name"]); L["dist"] = np.nan
dd = pd.concat([rr_year(y).groupby("race_id")["distance_m"].first() for y in (2021, 2022, 2023, 2024, 2025)])
L["dist"] = pd.to_numeric(L.index.map(dd), errors="coerce")
L["dec"] = L.month == 12
print("\n== 勝ち馬の対数確率の差 D3−市場(負=市場が上)、12月とほかの月")
print(L.groupby(["year", "dec"])["d"].agg(["mean", "size"]).round(4).unstack("dec").to_string())
print(L.groupby("dec")[["d", "ll_dl", "ll_mk", "ent"]].mean().round(4).to_string())
T = pd.read_parquet(PROJ / "analysis/box_dl_2026_11_21/out/s3b_dev_races.parquet").join(R[["month", "surf"]]); T = T[T.surf != "障"]
print("\n== BOX5(10点) 的中・回収、12月とほかの月(2021〜2024)")
for m in ("M0", "D3", "B0"):
    g = T.groupby(T.month == 12).agg(R=(f"{m}_hit5", "size"), hit=(f"{m}_hit5", "mean"), pay=(f"{m}_pay5", "sum"))
    g["回収%"] = (100 * g.pay / (g.R * 1000)).round(1); g["的中%"] = (100 * g.hit).round(1)
    print(m, g[["R", "的中%", "回収%"]].to_string().replace("\n", " | "))

# 3) 掛け合わせの手がかり: 差 d の区分ごとのばらつき(並べ替え検定、100R以上の区分)
L["n_b"] = pd.cut(L.n, [0, 10, 13, 16, 18], labels=["≤10", "11-13", "14-16", "17-18"])
L["dist_b"] = pd.cut(L.dist, [0, 1400, 1800, 2200, 4000], labels=["≤1400", "1401-1800", "1801-2200", "2201+"])
L["ent_b"] = pd.qcut(L.ent, 4, labels=["人気が偏る", "やや偏る", "やや割れる", "割れる"])
L["age_b"] = np.where(L.two, "2歳", "3歳以上"); L["mon_b"] = L.month.astype("Int64").astype(str)
rng = np.random.default_rng(1222); res = []
for keys in (["n_b"], ["dist_b"], ["ent_b"], ["age_b"], ["mon_b"], ["surf", "dist_b"], ["klass", "ent_b"], ["surf", "klass"], ["venue", "surf"], ["klass", "n_b"], ["age_b", "surf", "ent_b"]):
    d = L.d.to_numpy(); lab = L[keys].astype(str).agg("・".join, axis=1).to_numpy()
    def st(l):
        s = pd.Series(d).groupby(l); mu, n = s.mean(), s.size(); k = n >= 100
        return float(np.sum(n[k] * (mu[k] - d.mean()) ** 2))
    o = st(lab); nl = [st(rng.permutation(lab)) for _ in range(300)]
    g = L.groupby(keys, observed=True)["d"].agg(["mean", "size"]); g = g[g["size"] >= 100].sort_values("mean")
    fmt = lambda it: "、".join(f"{'・'.join(map(str, i if isinstance(i, tuple) else (i,)))} {v:+.3f}" for i, v in it)
    res.append({"掛け合わせ": "×".join(keys), "区分数": len(g), "ばらつき/偶然": round(o / np.median(nl), 2), "偶然でこれ以上": round((np.sum(np.array(nl) >= o) + 1) / 301, 3),
                "DLが市場に近い": fmt(g["mean"].tail(3).items()), "DLが市場から遠い": fmt(g["mean"].head(3).items())})
O = pd.DataFrame(res); O.to_csv(OUT / "b7_cross_ll.csv", index=False, encoding="utf-8-sig"); print("\n== 掛け合わせ\n", O.to_string(index=False))
L.to_parquet(OUT / "b7_race_ll.parquet")
