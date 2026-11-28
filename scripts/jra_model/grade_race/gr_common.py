"""重賞特別予想ページの共通部品(2026-10-31〜、プラン C:/Users/yuyou/.claude/plans/g2-dl-nested-kitten.md)。

- load_results(): data/race_results 全JRA(2011〜)を読む。除外・取消(オッズ '---')は出走していない扱い
- expected_place(): 全JRA平地の「単勝確定オッズ帯×頭数帯別の3着内率・勝率」の経験表から、各馬の期待3着内確率・期待勝率
  (レースごとに合計 min(3,頭数)・1 に正規化)。オッズを使うのは物差し(E)だけで、該当判定には使わない
- horse_features(): その日より前のデータだけで、前走・間隔・過去5走・同レースの直近N年などの特徴を作る
"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
GR_DIR = Path(os.environ["GRADE_RACE_DIR"]) if os.environ.get("GRADE_RACE_DIR") else PROJ / "data" / "jra_pipeline" / "grade_race"  # 通し試験は環境変数で別の場所へ
RACES_PATH = Path(os.environ["GRADE_RACES_JSON"]) if os.environ.get("GRADE_RACES_JSON") else HERE / "races.json"
RACES = json.loads(RACES_PATH.read_text(encoding="utf-8"))

USE = {"race_id", "race_name", "surface", "distance_m", "going", "race_date", "racecourse", "finish_pos", "waku", "umaban",
       "horse_id", "horse_name", "sex_age", "odds_final", "popularity", "jockey_id", "jockey_name", "trainer_name",
       "passing_order", "last_3f", "corner4_rank", "time", "kinryo"}

GRADE_RE = re.compile(r"\((G|Jpn)(I{1,3})\)")


def grade_of(name):
    m = GRADE_RE.search(str(name))
    return ("G" + m.group(2)) if m else ""


def norm_name(name):
    s = re.sub(r"^第\d+回", "", str(name))
    s = GRADE_RE.sub("", s)
    return re.sub(r"\((L)\)", "", s).strip()


def load_results():
    # データ開始は2011年で固定。2007〜2010年は重賞だけ後から取った抜けのある年なので読まない
    # (読むと data_start が動き、リピーター・過去5走を集計する年が変わる)
    fs = sorted(f for f in glob.glob(str(PROJ / "data" / "race_results" / "20[12][0-9]" / "*.csv"))
                if int(Path(f).parent.name) >= 2011)
    d = pd.concat([pd.read_csv(f, dtype=str, usecols=lambda c: c in USE) for f in fs], ignore_index=True)
    d = d[~d.race_name.str.contains("障害|ジャンプ|J・G", na=False)].copy()
    d["date"] = pd.to_datetime(d.race_date)
    d["fin"] = pd.to_numeric(d.finish_pos.str.extract(r"^(\d+)")[0], errors="coerce")
    d["odds"] = pd.to_numeric(d.odds_final, errors="coerce")
    d["pop"] = pd.to_numeric(d.popularity, errors="coerce")
    d["ran"] = d.odds.notna() & ~d.finish_pos.isin(["除", "取"])
    d["dist"] = pd.to_numeric(d.distance_m, errors="coerce")
    d["umaban_i"] = pd.to_numeric(d.umaban, errors="coerce")
    d["age"] = pd.to_numeric(d.sex_age.str[1:], errors="coerce")
    d["sex"] = d.sex_age.str[0]
    d["c4"] = pd.to_numeric(d.corner4_rank, errors="coerce")
    po_last = pd.to_numeric(d.passing_order.astype(str).str.split("-").str[-1], errors="coerce")
    d["c4"] = d.c4.fillna(po_last)
    d["l3f"] = pd.to_numeric(d.last_3f, errors="coerce")
    d["grade"] = d.race_name.map(grade_of)
    d["kin"] = pd.to_numeric(d.get("kinryo"), errors="coerce")
    d = d.drop_duplicates(["race_id", "horse_id"])
    ran = d[d.ran]
    n = ran.groupby("race_id").size().rename("n_run")
    d = d.join(n, on="race_id")
    d["l3f_rank"] = ran.groupby("race_id").l3f.rank(method="min")
    # ① 着差(2026-11-09b): 1着との秒差。1着馬は2着との差をマイナスで(同タイムは0.0)
    t = d.time.astype(str).str.extract(r"^(?:(\d+):)?(\d+)\.(\d)$")
    d["tsec"] = pd.to_numeric(t[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(t[1], errors="coerce") + pd.to_numeric(t[2], errors="coerce") / 10
    ran = d[d.ran]
    w = ran[ran.fin == 1].groupby("race_id").tsec.min()
    s2 = ran[ran.fin >= 2].groupby("race_id").tsec.min()
    d["tdiff"] = (d.tsec - d.race_id.map(w)).round(1)
    m1 = d.fin == 1
    d.loc[m1, "tdiff"] = (-(d.loc[m1, "race_id"].map(s2) - d.loc[m1, "race_id"].map(w))).round(1)
    d["c4_rel"] = (d.c4 - 1) / (d.n_run - 1).clip(lower=1)
    return d


def _bin_index(x, edges):
    return int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2))


def expected_table(d):
    et = CFG["expected_table"]
    y0, y1 = et["years"]
    s = d[d.ran & d.date.dt.year.between(y0, y1)].copy()
    s["ob"] = [_bin_index(x, et["odds_bins"]) for x in s.odds]
    s["fb"] = [_bin_index(x, et["field_bins"]) for x in s.n_run]
    s["pl"] = (s.fin <= 3).astype(float)
    s["wn"] = (s.fin == 1).astype(float)
    tab = s.groupby(["ob", "fb"]).agg(pl=("pl", "mean"), wn=("wn", "mean"), n=("pl", "size")).reset_index()
    return tab


def expected_table_cached():
    """経験表(オッズ帯×頭数帯の3着内率・勝率)。config の版ごとに data/jra_pipeline/grade_race/_expected_table_{版}.csv に保存して使う
    (結果照合で確定オッズからの見込み Ep_final を出すため。全結果の読み込みを毎回しない)"""
    p = PROJ / "data" / "jra_pipeline" / "grade_race" / f"_expected_table_{CFG['version']}.csv"
    if p.exists():
        return pd.read_csv(p)
    tab = expected_table(load_results())
    tab.to_csv(p, index=False)
    return tab


def expected_from_odds(odds, tab):
    """1レースの単勝オッズの並びから Ep(合計 min(3,頭数))。オッズが無い馬は NaN"""
    et = CFG["expected_table"]
    nn = len(odds)
    fb = _bin_index(nn, et["field_bins"])
    ti = tab.set_index(["ob", "fb"])
    pl = np.array([ti.loc[(_bin_index(x, et["odds_bins"]), fb)].pl if x == x and x is not None else np.nan for x in odds])
    return pl * min(3, nn) / np.nansum(pl)


def expected_place(d, tab, race_ids):
    """race_ids の出走馬に期待3着内確率 Ep・期待勝率 Ew を付けて返す(出走した馬だけ)。"""
    et = CFG["expected_table"]
    s = d[d.race_id.isin(race_ids) & d.ran].copy()
    s["ob"] = [_bin_index(x, et["odds_bins"]) for x in s.odds]
    s["fb"] = [_bin_index(x, et["field_bins"]) for x in s.n_run]
    s = s.merge(tab, on=["ob", "fb"], how="left")
    s["Ep"] = s.pl * np.minimum(3, s.n_run) / s.groupby("race_id").pl.transform("sum")
    s["Ew"] = s.wn / s.groupby("race_id").wn.transform("sum")
    return s


class History:
    """horse_id ごとの過去走(出走したものだけ、日付昇順)。"""

    def __init__(self, d):
        r = d[d.ran].sort_values("date")
        self.g = {h: g for h, g in r.groupby("horse_id")}
        self.data_start = d.date.min()

    def before(self, hid, date):
        g = self.g.get(hid)
        if g is None:
            return None
        g = g[g.date < date]
        return g if len(g) else None


def bin_label(x, bins):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    for lo, hi, lab in bins:
        if lo <= x <= hi:
            return lab
    return None


def prev_race_key(name, keys=None, fallback=None):
    """前走レースの区分。keys は系統表の prev_race_keys(無ければ config の一覧)。
    fallback="class" のレースだけ、一覧外を 重賞(一覧外)/新馬/未勝利/1勝/2勝/3勝/その他(特別・OP) に分ける(config 2026-11-02a)。"""
    for k in (keys or CFG["prev_race_keys"]):
        if k in str(name):
            return "日本ダービー" if k == "東京優駿" else k
    if fallback != "class":
        return "その他"
    if grade_of(name):
        return "重賞(一覧外)"
    for k, lab in CFG["prev_race_class_buckets"]:
        if k in str(name):
            return lab
    return "その他(特別・OP)"


GRADE_LEVEL = {"GI": 3, "GII": 2, "GIII": 1}


def prev_class2(name):
    """2歳戦の前走の段: 重賞 / 1勝・OP / 新馬・未勝利"""
    if grade_of(name):
        return "重賞"
    s = str(name)
    if "新馬" in s or "未勝利" in s:
        return "新馬・未勝利"
    return "1勝・OP"


def prev_rel_label(prev, target):
    """前走の格と着順を、今回のレースの格と比べた区分にする(config 2026-11-05a)。
    古馬・3歳: 格上/同格/格下 × 1着/2〜3着/4着以下(格下 = 今回より下の重賞・OP・条件戦)。
    2歳戦: 前走 重賞/1勝・OP/新馬・未勝利 × 1着/2着以下。target に grade(今回の格)と is2yo が無ければ今回=G1として扱う"""
    fin = prev["fin"]
    if target.get("is2yo"):
        return f"前走{prev_class2(prev['name'])}で{'1着' if fin == 1 else '2着以下'}"
    lv_t = GRADE_LEVEL.get(target.get("grade") or "GI", 3)
    lv_p = GRADE_LEVEL.get(prev.get("grade") or "", 0)
    rel = "格上" if lv_p > lv_t else "同格" if lv_p == lv_t else "格下"
    fl = "1着" if fin == 1 else "2〜3着" if fin <= 3 else "4着以下"
    return f"前走{rel}で{fl}"


def horse_features(row, hist, lineage_runs, target):
    """row: その馬のこのレースの行(date, umaban_i, n_run, age, sex, jockey_id, trainer_name)。
    hist: History。lineage_runs: {year: set(3着内horse_id), year_all: set(出走horse_id)}。
    target: dict(venue, surface, distance, year[, prev_keys, prev_fallback])。np1: 馬柱の前走(海外・地方を補う、無ければ None)。"""
    B = CFG["bins"]
    f = {}
    D = row["date"]
    h = hist.before(row["horse_id"], D)
    f["popularity"] = bin_label(row.get("pop"), B["popularity"])
    if row.get("n_run") and row.get("umaban_i") == row.get("umaban_i"):
        rel = (row["umaban_i"] - 1) / max(row["n_run"] - 1, 1)
        f["gate_rel"] = bin_label(rel, B["gate_rel"])
    f["waku"] = f"{int(row['waku'])}枠" if str(row.get("waku", "")).isdigit() else None
    f["age"] = bin_label(row.get("age"), B["age"])
    f["sex"] = {"牡": "牡", "牝": "牝", "セ": "セン"}.get(row.get("sex"), None)
    tn = str(row.get("trainer_name", ""))
    f["east_west"] = "美浦(東)" if tn.startswith("[東]") else "栗東(西)" if tn.startswith("[西]") else "その他(地方・外国)"
    np1 = row.get("np1")  # 馬柱の前走(dict: date, grade, fin, name)。2026-11-05a から表示だけに使う
    prev = None
    if h is not None:
        p = h.iloc[-1]
        prev = {"date": p.date, "grade": p.grade, "fin": p.fin, "name": p.race_name, "jockey_id": p.jockey_id, "src": "JRA", "tdiff": p.get("tdiff")}
    # 採点(該当表・重み)の前走は全年で「JRAの最後の出走」にそろえる(過去の年は馬柱が無く、地方・海外の前走が取れないため)
    if np1 is not None and np1.get("unknown"):
        f["np_prev_desc"] = f"馬柱の前走欄が空(海外の可能性)/前々走 {np1['past2']}"
    elif np1 is not None and (prev is None or np1["date"] > prev["date"]):
        f["np_prev_desc"] = (f"{np1['date'].strftime('%Y-%m-%d')} {norm_name(np1['name'])} "
                             f"{int(np1['fin']) if np1['fin'] == np1['fin'] else '?'}着(地方・海外、採点には使わない)")
    # ① 前走の着差(2026-11-09b、JRAの最後の出走)
    f["prev_margin"] = "前走なし" if prev is None else bin_label(prev.get("tdiff"), B["prev_margin"])
    if prev is None:
        f["prev_grade_finish"] = "前走不明"
    else:
        fin = prev["fin"]
        if fin != fin or fin is None:
            f["prev_grade_finish"] = "前走不明"
        else:
            f["prev_grade_finish"] = prev_rel_label(prev, {**target, "is2yo": row.get("age") == 2})  # 2歳馬が出るのは2歳戦だけ
        f["prev_race"] = prev_race_key(prev["name"], target.get("prev_keys"), target.get("prev_fallback"))
        f["prev_finish"] = bin_label(fin, B["prev_finish"]) if fin == fin else None
        f["interval"] = bin_label((D - prev["date"]).days, B["interval_days"])
        if prev.get("jockey_id") and row.get("jockey_id"):
            f["jockey_change"] = "前走と同じ騎手" if prev["jockey_id"] == row["jockey_id"] else "乗り替わり"
        f["prev_src"] = prev["src"]
        f["prev_desc"] = f"{prev['date'].strftime('%Y-%m-%d')} {norm_name(prev['name'])} {int(fin) if fin == fin else '?'}着"
    # 過去5走・同レースの直近N年は、データ開始から history_min_years 年以上たった年だけ
    enough = (D - hist.data_start).days >= 365 * CFG["history_min_years"]
    if enough:
        yrs = range(target["year"] - CFG["repeater_years"], target["year"])
        ran_any = any(row["horse_id"] in lineage_runs.get(f"{y}_all", set()) for y in yrs)
        placed = any(row["horse_id"] in lineage_runs.get(str(y), set()) for y in yrs)
        f["repeater"] = "直近3年で3着内あり" if placed else "直近3年に出走(3着内なし)" if ran_any else "初出走(直近3年)"
        last5 = h.iloc[-CFG["past_n"]:] if h is not None else None
        if last5 is not None:
            lo = target["distance"] - CFG["course_dist_minus"]
            hi = target["distance"] + CFG["course_dist_plus"]
            cr = last5[(last5.racecourse == target["venue"]) & (last5.surface == target["surface"]) & last5.dist.between(lo, hi)]
            f["course_record"] = "同コース帯で3着内あり" if (cr.fin <= 3).any() else "同コース帯に出走(3着内なし)" if len(cr) else "同コース帯の出走なし"
            rel = last5.c4_rel.dropna()
            f["run_style"] = bin_label(rel.mean(), B["run_style_rel"]) if len(rel) else None
            f["agari_best"] = "過去5走で上がり最速あり" if (last5.l3f_rank == 1).any() else "上がり最速なし"
            lr = last5.l3f_rank.dropna()  # ③ 過去5走の上がり3Fのレース内順位の平均(2026-11-09b)
            f["agari_avg"] = bin_label(lr.mean(), B["agari_avg"]) if len(lr) else "走数なし"
        else:
            f["agari_avg"] = "走数なし"
            f["course_record"] = None  # JRAの出走記録が無い(地方・海外所属など)= 不明。✓/✗の対象にしない(2026-11-05a)
    return f


class Rolling:
    """キー(騎手・父)ごとに、その日より前の window 年の重賞での A(3着内)と E(人気から見込む3着内)。"""

    def __init__(self, df, key, window_years):
        self.w = pd.Timedelta(days=int(365.25 * window_years))
        self.g = {}
        for k, g in df.dropna(subset=[key]).sort_values("date").groupby(key):
            self.g[k] = (g.date.values, np.cumsum((g.fin <= 3).values.astype(float)), np.cumsum(g.Ep.values))

    def ae(self, k, D):
        if k not in self.g:
            return 0.0, 0.0
        dt, cA, cE = self.g[k]
        D = np.datetime64(D)
        i1 = np.searchsorted(dt, D, side="left")
        i0 = np.searchsorted(dt, D - np.timedelta64(self.w), side="left")
        if i1 == 0:
            return 0.0, 0.0
        A = cA[i1 - 1] - (cA[i0 - 1] if i0 > 0 else 0)
        E = cE[i1 - 1] - (cE[i0 - 1] if i0 > 0 else 0)
        return float(A), float(E)


class RollingN(Rolling):
    """Rolling に騎乗(出走)の数を足したもの(2026-11-09b、④ 騎手の同じ格×同じ場)。"""

    def __init__(self, df, key, window_years):
        super().__init__(df, key, window_years)
        self.n = {k: np.arange(1, len(v[0]) + 1, dtype=float) for k, v in self.g.items()}

    def aen(self, k, D):
        if k not in self.g:
            return 0.0, 0.0, 0
        dt = self.g[k][0]
        D = np.datetime64(D)
        i1 = np.searchsorted(dt, D, side="left")
        i0 = np.searchsorted(dt, D - np.timedelta64(self.w), side="left")
        A, E = self.ae(k, D)
        return A, E, int(i1 - i0)


def jgv_label(A, E, n):
    """④ の区分。騎乗10回未満は別、あとは 3着内 ÷ 人気から見込む3着内 で 〜0.8 / 0.8〜1.2 / 1.2〜。"""
    if n < 10:
        return "騎乗10回未満"
    r = A / E if E > 0 else 0.0
    return "人気以下(〜0.8)" if r < 0.8 else "人気以上(1.2〜)" if r >= 1.2 else "人気どおり(0.8〜1.2)"


DAM_CACHE = PROJ / "data" / "jra_pipeline" / "grade_race" / "_weights_cache" / "dam_map.parquet"


class Siblings:
    """② 兄姉(母が同じで生まれ年が前の馬)の JRA 重賞(G1〜G3)3着内(2026-11-09b)。
    母は data/pedigree の ped_D_horse_id。兄姉の成績は data/race_results(2011年〜)の範囲だけで見る。"""

    def __init__(self, d):
        dam = pd.read_parquet(DAM_CACHE) if DAM_CACHE.exists() else pd.DataFrame(columns=["horse_id", "dam_id"])
        have = set(dam.horse_id)
        new = [p for p in (PROJ / "data" / "pedigree").glob("*.csv") if p.stem not in have]
        if new:
            add = []
            for p in new:
                try:
                    x = pd.read_csv(p, dtype=str, usecols=["horse_id", "ped_D_horse_id"], nrows=1)
                    add.append((x.horse_id.iloc[0], x.ped_D_horse_id.iloc[0]))
                except (ValueError, KeyError, IndexError):
                    add.append((p.stem, None))
            dam = pd.concat([dam, pd.DataFrame(add, columns=["horse_id", "dam_id"])], ignore_index=True).drop_duplicates("horse_id")
            DAM_CACHE.parent.mkdir(parents=True, exist_ok=True)
            dam.to_parquet(DAM_CACHE, index=False)
        self.dam = dict(zip(dam.horse_id, dam.dam_id))
        r = d[d.ran]
        first = r.groupby("horse_id").date.min()
        gp = r[r.grade.isin(["GI", "GII", "GIII"]) & (r.fin <= 3)].groupby("horse_id").date.min()
        self.by_dam = {}
        for h, t0 in first.items():
            m = self.dam.get(h)
            if m:
                self.by_dam.setdefault(m, []).append((h, h[:4], t0, gp.get(h)))

    def label(self, hid, D):
        m = self.dam.get(hid)
        if not m:
            return None
        D = pd.Timestamp(D)
        sibs = [s for s in self.by_dam.get(m, []) if s[0] != hid and s[1] < str(hid)[:4] and s[2] < D]
        if not sibs:
            return "兄姉なし(JRAの出走記録の範囲)"
        return "兄姉に重賞3着内あり" if any(s[3] is not None and s[3] == s[3] and s[3] < D for s in sibs) else "兄姉あり(重賞3着内なし)"
