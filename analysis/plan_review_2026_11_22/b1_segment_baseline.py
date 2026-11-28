# -*- coding: utf-8 -*-
"""改善プランの優先順位づけの土台: いまあるモデルの過去の成績を、競馬場×芝ダ×クラスごとに並べる(記述のみ、採否の判定には使わない)。
入力: analysis/box_dl_2026_11_21/out/s3b_dev_races.parquet(2021〜2024年、前向きの年ごと学習のレースごとの BOX3/4/5 的中・払戻。
      B0=今の本番BOX、M0=人気順(物差し)、D1〜D5=DL候補)
      data/race_results(レース名・芝ダ・競馬場・頭数)
出力: out/b1_segment.csv(区分ごとの レース数・的中率・回収率、BOX4 と BOX5)・out/b1_segment_summary.txt
注意: 区分を細かく割るほど偶然の振れが大きい。ここでの数字は「どこを調べるか」の手がかりで、ここから区分を選んで本番に使うと結果を見て物差しを替えることになる。
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")
VENUE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
MODELS = ["B0", "M0", "D1", "D2", "D3", "D4", "D5"]


def klass(name):
    n = str(name)
    if "新馬" in n:
        return "新馬"
    if "未勝利" in n:
        return "未勝利"
    if re.search(r"1勝|500万", n):
        return "1勝"
    if re.search(r"2勝|1000万", n):
        return "2勝"
    if re.search(r"3勝|1600万", n):
        return "3勝"
    if re.search(r"G1|G2|G3|GI|GII|GIII|\(G|Ｇ", n):
        return "重賞"
    return "OP・L"


def races(years):
    rows = []
    for y in years:
        for f in glob.glob(str(PROJ / f"data/race_results/{y}/*.csv")):
            d = pd.read_csv(f, dtype=str, usecols=["race_id", "race_name", "surface", "racecourse", "umaban"])
            g = d.groupby("race_id").agg(race_name=("race_name", "first"), surface=("surface", "first"), n=("umaban", "count"))
            rows.append(g)
    R = pd.concat(rows)
    R["venue"] = R.index.str[4:6].map(VENUE)
    R["klass"] = R["race_name"].map(klass)
    R["surf"] = R["surface"].map(lambda s: "芝" if "芝" in str(s) else ("ダ" if "ダ" in str(s) else str(s)))
    return R


def main():
    T = pd.read_parquet(HERE.parents[0] / "box_dl_2026_11_21" / "out" / "s3b_dev_races.parquet")
    R = races(sorted(T["year"].unique()))
    T = T.join(R[["venue", "surf", "klass", "n"]], how="left")
    print("区分の付かないレース", int(T["venue"].isna().sum()), "/", len(T))
    out = []
    for keys in (["surf"], ["klass"], ["venue"], ["venue", "surf"], ["surf", "klass"], ["venue", "surf", "klass"]):
        for k, g in T.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            r = {"区分": "×".join(keys), "値": "・".join(map(str, k)), "レース": len(g)}
            for m in MODELS:
                for b, pts in ((4, 4), (5, 10)):
                    r[f"{m}_box{b}_的中%"] = round(100 * g[f"{m}_hit{b}"].mean(), 1)
                    r[f"{m}_box{b}_回収%"] = round(100 * g[f"{m}_pay{b}"].sum() / (len(g) * 100 * pts), 1)
            out.append(r)
    O = pd.DataFrame(out)
    O.to_csv(OUT / "b1_segment.csv", index=False, encoding="utf-8-sig")
    cols = ["区分", "値", "レース"] + [f"{m}_box5_回収%" for m in ("B0", "M0", "D3")] + [f"{m}_box5_的中%" for m in ("M0", "D3")]
    with open(OUT / "b1_segment_summary.txt", "w", encoding="utf-8") as f:
        for kk in ("surf", "klass", "venue", "venue×surf", "surf×klass"):
            s = O[O["区分"] == kk][cols].to_string(index=False)
            f.write(f"== {kk}\n{s}\n\n")
            print(f"== {kk}\n{s}\n")
        big = O[(O["区分"] == "venue×surf×klass") & (O["レース"] >= 150)].sort_values("D3_box5_回収%", ascending=False)
        s = big[cols].to_string(index=False)
        f.write(f"== venue×surf×klass(150レース以上)\n{s}\n")
        print(f"== venue×surf×klass(150レース以上、上位と下位)\n{big[cols].head(12).to_string(index=False)}\n...\n{big[cols].tail(8).to_string(index=False)}")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def hetero():
    """区分ごとの差(D3 − M0、BOX5 回収率)のばらつきが、偶然の振れ(同じ区分の大きさでレースを無作為に割った場合)より大きいか。"""
    T = pd.read_parquet(HERE.parents[0] / "box_dl_2026_11_21" / "out" / "s3b_dev_races.parquet")
    R = races(sorted(T["year"].unique()))
    T = T.join(R[["venue", "surf", "klass"]], how="left")
    rng = np.random.default_rng(20261122)
    res = []
    for keys in (["surf"], ["klass"], ["venue"], ["venue", "surf"], ["surf", "klass"], ["venue", "surf", "klass"]):
        for m in ("D3", "B0"):
            d = (T[f"{m}_pay5"] - T["M0_pay5"]).to_numpy() / 1000 * 100  # BOX5 10点=1000円あたりの回収率の差(pt)
            lab = T[keys].astype(str).agg("・".join, axis=1).to_numpy()
            def stat(lab_):
                s = pd.Series(d).groupby(lab_)
                mu, n = s.mean(), s.size()
                keep = n >= 100
                return float(np.sum(n[keep] * (mu[keep] - d.mean()) ** 2)), int(keep.sum())
            obs, k = stat(lab)
            null = [stat(rng.permutation(lab))[0] for _ in range(300)]
            p = float((np.sum(np.array(null) >= obs) + 1) / 301)
            res.append({"区分": "×".join(keys), "比べ": f"{m}−M0", "区分数(100R以上)": k, "ばらつき/偶然の中央": round(obs / np.median(null), 2), "偶然でこれ以上": round(p, 3)})
    H = pd.DataFrame(res)
    H.to_csv(OUT / "b1_hetero.csv", index=False, encoding="utf-8-sig")
    print(H.to_string(index=False))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "hetero":
    hetero()
