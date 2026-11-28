"""重賞の系統表(races.json)に足す候補を出す(2026-11-02〜)。候補を人が確かめてから races.json に書く(自動では書かない)。

使い方:
  python scripts/jra_model/grade_race/find_past_races.py --around 2026-11-14 [--days 3]
      去年の同じ時期(曜日をそろえて ±days 日)に行われた G1・G2 の一覧。今週末の対象の洗い出しに使う
  python scripts/jra_model/grade_race/find_past_races.py --name 京王杯2歳S [--years 15] [--to 2025]
      名前(第N回・格表記を外した完全一致)で過去の race_id を年ごとに並べ、格・場・芝ダ・距離が違う年に印を付ける。
      races.json に貼る past の下書きも出す。名前が年で変わったレース(冠名の付け外し等)は --name を複数回指定する
"""
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gr_common as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--around")
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--name", action="append")
    ap.add_argument("--years", type=int, default=15)
    ap.add_argument("--to", type=int)
    a = ap.parse_args()
    d = G.load_results()
    r = d.drop_duplicates("race_id").copy()
    r["nname"] = r.race_name.map(G.norm_name)
    if a.around:
        t = datetime.strptime(a.around, "%Y-%m-%d")
        last = t - timedelta(days=364)  # 52週前 = 同じ曜日
        m = r[r.grade.isin(["GI", "GII", "GIII"]) & r.date.between(last - timedelta(days=a.days), last + timedelta(days=a.days))].sort_values("date")
        known = {L["title"]: k for k, L in G.RACES.items() if not k.startswith("_")}
        print(f"{last.date()} ±{a.days}日(去年の同じ時期)の G1〜G3:")
        for x in m.itertuples():
            print(f"  {x.race_date} {x.race_id} {x.nname}({x.grade}) {x.racecourse}{x.surface}{int(x.dist) if x.dist == x.dist else '?'}m"
                  f"  {'系統表あり: ' + known[x.nname] if x.nname in known else '系統表なし'}")
    if a.name:
        to = a.to or datetime.now().year - 1
        m = r[r.nname.isin(a.name) & r.date.dt.year.between(to - a.years + 1, to)].sort_values("date")
        if not len(m):
            print("見つからない。名前は第N回・(GII)等を外した形で、結果データの表記どおりに")
            return
        base = m.iloc[-1]
        print(f"{'・'.join(a.name)}: {len(m)}回(基準は直近 {base.racecourse}{base.surface}{int(base.dist)}m {base.grade})")
        past, notes = {}, {}
        for x in m.itertuples():
            diff = [lab for lab, v, b in (("格", x.grade, base.grade), ("場", x.racecourse, base.racecourse),
                                          ("芝ダ", x.surface, base.surface), ("距離", x.dist, base.dist)) if v != b]
            n_run = int(((d.race_id == x.race_id) & d.ran).sum())
            print(f"  {x.date.year} {x.race_id} {x.race_name} {x.racecourse}{x.surface}{int(x.dist) if x.dist == x.dist else '?'}m 出走{n_run}"
                  f"{'  ★違う: ' + '・'.join(diff) if diff else ''}")
            if str(x.date.year) in past:
                print(f"  !! {x.date.year} に2つある。どちらかを人が選ぶ")
            past[str(x.date.year)] = x.race_id
            if diff:
                notes[str(x.date.year)] = f"{'・'.join(diff)}が違う({x.racecourse}{x.surface}{int(x.dist) if x.dist == x.dist else '?'}m {x.grade})"
        missing = [y for y in range(to - a.years + 1, to + 1) if str(y) not in past]
        if missing:
            print(f"  !! 無い年: {missing}(中止・名前の変更・データの抜けを確かめる)")
        print("races.json の下書き(past・notes):")
        print(json.dumps({"past": past, "notes": notes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
