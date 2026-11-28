# -*- coding: utf-8 -*-
"""I12: 同じレースどうしで、3連複印 現行(fmark_ledger)と 秋限定DL 3連複上位10点(前向きの記録 DL+秋+③)を比べる(記述)。
差の標準誤差は開催日×競馬場のまとまり。確定払戻のある日だけ。"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parents[2]
L = pd.read_csv(PROJ / "data/jra_pipeline/col1_special/fmark_ledger.csv", dtype={"race_id": str, "date": str})
F = pd.read_csv(PROJ / "analysis/plan_review_2026_11_22/out/b2_forward_fmark.csv", dtype={"rid": str, "date": str})
f2 = F[F.model == "2位の組"].set_index("rid")
rows = []
for f in sorted(glob.glob(str(PROJ / "analysis/autumn_dl_2026_10_23/out/prospective/2026*.json"))):
    D = Path(f).stem
    pp = PROJ / f"data/payouts/{D[:4]}/{D}.csv"
    if not pp.exists():
        continue
    P = pd.read_csv(pp, dtype=str); P = P[P.bet_type == "3連複"]
    pay = {r: [(frozenset(int(x) for x in c.split("-")), float(str(v).replace(",", ""))) for c, v in zip(g.combination, g.payout)] for r, g in P.groupby("race_id")}
    for rid, rec in json.load(open(f, encoding="utf-8"))["races"].items():
        m = rec.get("models", {}).get("DL+秋+③")
        if not m or rid not in pay or not rec.get("recorded_before_start"):
            continue
        t10 = {frozenset(x) for x in m["top10"]}
        rows.append({"date": D, "race_id": rid, "dl_cost": 100 * len(t10), "dl_ret": sum(v for c, v in pay[rid] if c in t10)})
T = pd.DataFrame(rows).merge(L[["race_id", "points", "ret"]].rename(columns={"points": "cur_pts", "ret": "cur_ret"}), on="race_id")
T["f2_cost"] = T.race_id.map(f2["pts"]) * 100; T["f2_ret"] = T.race_id.map(f2["ret"])
T["cur_cost"] = T.cur_pts * 100
def cl(d, g):
    c = pd.Series(d - d.mean()).groupby(g.values).sum(); return float(np.sqrt((c ** 2).sum()) / len(d))
out = {"レース": len(T), "日": T.date.nunique()}
for k in ("dl", "cur", "f2"):
    out[f"{k}_回収%"] = round(100 * T[f"{k}_ret"].sum() / T[f"{k}_cost"].sum(), 1); out[f"{k}_的中"] = int((T[f"{k}_ret"] > 0).sum())
# 1レースあたりの回収率(払戻/費用)の差: DL − 現行、DL − 2位の組
for k in ("cur", "f2"):
    d = (T.dl_ret / T.dl_cost - T[f"{k}_ret"] / T[f"{k}_cost"]).to_numpy() * 100
    g = T.race_id.str[:10]
    out[f"DL−{k} 1Rの回収率の差(pt)"] = round(d.mean(), 1); out[f"DL−{k} 標準誤差"] = round(100 * cl(d / 100, g), 1)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(PROJ / "analysis/plan_review_2026_11_22/out/b5_same_race.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
