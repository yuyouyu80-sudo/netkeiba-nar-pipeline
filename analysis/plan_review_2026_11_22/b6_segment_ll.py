# -*- coding: utf-8 -*-
"""F3 のやり直し(Fable レビュー I7): 勝ち馬の対数確率の差(D3 − 市場)が区分ごとに違うかを、並べ替え検定で見る(2021〜2024、記述)。
D3 の勝率 = softmax(s)(PL の1着の段)。市場の勝率 = (1/確定オッズ) を正規化。物差しだけにオッズを使う。"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent; PROJ = H.parents[1]
sys.path.insert(0, str(H)); sys.argv = ["x"]
import b1_segment_baseline as B
rows = []
for y in (2021, 2022, 2023, 2024):
    h = pd.read_parquet(PROJ / f"analysis/box_dl_2026_11_21/out/D3_{y}_horse.parquet")
    rr = pd.concat([pd.read_csv(f, dtype=str, usecols=["race_id", "horse_id", "finish_pos", "odds_final"]) for f in glob.glob(str(PROJ / f"data/race_results/{y}/*.csv"))])
    rr["o"] = pd.to_numeric(rr.odds_final, errors="coerce"); rr["fp"] = pd.to_numeric(rr.finish_pos, errors="coerce")
    m = h.merge(rr[["race_id", "horse_id", "o", "fp"]], on=["race_id", "horse_id"], how="inner").dropna(subset=["s", "o"])
    for rid, g in m.groupby("race_id"):
        w = g["fp"] == 1
        if w.sum() != 1 or len(g) < 5:
            continue
        s = g["s"].to_numpy(); ls = s - (np.log(np.exp(s - s.max()).sum()) + s.max())
        q = 1 / g["o"].to_numpy(); lq = np.log(q / q.sum())
        rows.append({"race_id": rid, "year": y, "ll_dl": float(ls[w.to_numpy()][0]), "ll_mk": float(lq[w.to_numpy()][0])})
T = pd.DataFrame(rows).set_index("race_id")
R = B.races([2021, 2022, 2023, 2024]); T = T.join(R[["venue", "surf", "klass"]])
T["d"] = T.ll_dl - T.ll_mk
print("レース", len(T), "勝ち馬の対数確率 DL", round(T.ll_dl.mean(), 4), "市場", round(T.ll_mk.mean(), 4), "差", round(T.d.mean(), 4))
rng = np.random.default_rng(7); res = []
for keys in (["surf"], ["klass"], ["venue"], ["venue", "surf"], ["surf", "klass"], ["venue", "surf", "klass"]):
    d = T.d.to_numpy(); lab = T[keys].astype(str).agg("・".join, axis=1).to_numpy()
    def st(l):
        s = pd.Series(d).groupby(l); mu, n = s.mean(), s.size(); k = n >= 100
        return float(np.sum(n[k] * (mu[k] - d.mean()) ** 2))
    o = st(lab); nl = [st(rng.permutation(lab)) for _ in range(500)]
    g = T.groupby(keys)["d"].agg(["mean", "size"]); g = g[g["size"] >= 100].sort_values("mean")
    res.append({"区分": "×".join(keys), "ばらつき/偶然": round(o / np.median(nl), 2), "偶然でこれ以上": round((np.sum(np.array(nl) >= o) + 1) / 501, 3),
                "差が小さい区分(DLが市場に近い)": "、".join(f"{'・'.join(map(str, i if isinstance(i, tuple) else (i,)))} {v:+.3f}" for i, v in g["mean"].tail(3).items()),
                "差が大きい区分": "、".join(f"{'・'.join(map(str, i if isinstance(i, tuple) else (i,)))} {v:+.3f}" for i, v in g["mean"].head(3).items())})
O = pd.DataFrame(res); O.to_csv(H / "out" / "b6_segment_ll.csv", index=False, encoding="utf-8-sig"); print(O.to_string(index=False))
print(T.groupby("klass")["d"].agg(["mean", "size"]).round(4).to_string())
