# -*- coding: utf-8 -*-
"""開発期間(2021〜2024年、もう使った期間)で、DL候補どうしの平均がBOXの的中を上げるかの手がかり(記述のみ)。
得点はレースの中で順位(大きいほど上)に直してから平均する。比べる相手は各単独と人気順。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "box_dl_2026_11_21"))
sys.stdout.reconfigure(encoding="utf-8")
import s3b_dev as S
rows = []
for y in S.YEARS:
    fld, py, Sc = S.field(y), S.pays(y), S.scores(y)
    Sc["M0"] = fld.assign(sc=-fld["pop"])[["race_id", "umaban", "sc"]]
    R = {}
    for v, df in Sc.items():
        d = df.copy(); d["r"] = d.groupby("race_id")["sc"].rank(pct=True); R[v] = d[["race_id", "umaban", "r"]].rename(columns={"r": v})
    M = fld[["race_id", "umaban", "pop"]]
    for v in R: M = M.merge(R[v], on=["race_id", "umaban"], how="left")
    M = M.dropna()
    combos = {"D3": ["D3"], "D1": ["D1"], "D5": ["D5"], "M0": ["M0"], "B0": ["B0"], "D3+D1": ["D3", "D1"], "D3+D4": ["D3", "D4"],
              "D3+D5": ["D3", "D5"], "D3+B0": ["D3", "B0"], "D1〜D5平均": ["D1", "D2", "D3", "D4", "D5"], "D3+D5+D1": ["D3", "D5", "D1"]}
    for name, cs in combos.items():
        df = M.assign(sc=M[cs].mean(axis=1))[["race_id", "umaban", "sc"]]
        b = S.box(df, fld, py).assign(year=y, model=name)
        rows.append(b.reset_index())
T = pd.concat(rows)
common = T.groupby("race_id")["model"].nunique(); common = common[common == common.max()].index
T = T[T["race_id"].isin(common)]
out = []
for m, g in T.groupby("model"):
    out.append({"組": m, "レース": len(g), **{f"BOX{k}的中%": round(100 * g[f"hit{k}"].mean(), 2) for k in (3, 4, 5)},
                **{f"BOX{k}回収%": round(100 * g[f"pay{k}"].sum() / (len(g) * 100 * {3: 1, 4: 4, 5: 10}[k]), 1) for k in (3, 4, 5)}})
O = pd.DataFrame(out).sort_values("BOX5的中%", ascending=False)
O.to_csv(HERE / "out" / "b3_ensemble_dev.csv", index=False, encoding="utf-8-sig")
print(O.to_string(index=False))
