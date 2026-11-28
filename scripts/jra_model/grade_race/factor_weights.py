"""重賞特別予想: 因子ごとの重要度(人気を差し引いた後の効き目)と、今年の出走馬の重み付き補正(2026-11-01〜)。

使い方: python scripts/jra_model/grade_race/factor_weights.py --race <系統表のキー> --year 2026(普段は run_grade.py から呼ぶ)
出力:  data/jra_pipeline/grade_race/{race_id}/weights.json

考え方
- 1つのレースの15回では因子の重さは測れないので、全JRA平地の重賞(config の weights_grades、2026-11-05〜 G1〜G3)の2014〜前年で測る。
  学習はレースに依らないので data/jra_pipeline/grade_race/_weights_cache/ にキャッシュし、レースごとには今年の出走馬への当てはめだけ行う
  (2014年から=データ開始2011年から3年たち、リピーター・過去5走がそろう年)
- 物差しは「人気から見込む3着内確率(gr_common.expected_place の Ep)」を土台(offset)にしたロジスティック回帰。
  因子が人気以上の情報を持つときだけ、土台より当てはまりが良くなる
- 重要度 = 年ごとに1年を抜いて学習→抜いた年を予想(12回)したときの、人気だけの予想からの対数尤度の改善(100レースあたり)。
  95%区間はレース単位のブートストラップ
- 重み = 全年で学習した係数(L2で縮める)。今年の各馬の「補正」はその合計で、exp(合計)=人気に比べた3着内の入りやすさの倍率
- DL(秋DL・finish_v4)も同じ物差しで測る(過去の予測が残っている年だけ)。因子との比較用で、合計の補正には入れない

使うデータ: 結果(2011〜)、馬柱の前走(重賞の過去分)、調教の推移(data/horse_training)、5代血統の父(data/pedigree)、
          秋DLの過去の予測(analysis/autumn_dl_2026_10_23/out)、finish_v4 の過去の予測(data/jra_pipeline/finish_v4/f7_utils.parquet)
"""
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gr_common as G  # noqa: E402
import build_trends as BT  # noqa: E402

PROJ = G.PROJ
sys.stdout.reconfigure(encoding="utf-8")

YEARS = (2014, 2025)
LAM = 3.0  # L2 の強さの初期値(係数の2乗和×LAM/2)。実際は LAMS から「1年ずつ抜いて当てる」で最も良い値を選ぶ
LAMS = [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
N_BOOT = 1000

# 因子(表示名, 列)。人気そのもの(popularity)は土台なので入れない
FACTORS = [
    ("前走の格・着順", "prev_grade_finish"), ("前走の着順", "prev_finish"), ("間隔", "interval"), ("年齢", "age"), ("性別", "sex"),
    ("枠の位置", "gate_rel"), ("東西", "east_west"), ("乗り替わり", "jockey_change"),
    ("リピーター(同じレース直近3年)", "repeater"), ("同じ場・距離帯の実績(過去5走)", "course_record"),
    ("脚質(過去5走の4角)", "run_style"), ("上がり最速の経験(過去5走)", "agari_best"),
    ("調教: 最終追い切りの評価", "train_rank"), ("調教: 追い切りの本数", "train_n"), ("調教: 一番時計", "train_ichiban"),
    ("調教: 最終追い切りの場所", "train_course"),
    ("騎手の重賞成績(直近3年、人気比)", "jockey_g12"), ("父の重賞成績(同じ芝ダ・直近5年、人気比)", "sire_g12"),
    ("枠の位置(ダートだけ)", "gate_rel_dirt"), ("脚質(ダートだけ)", "run_style_dirt"),

]
# 2026-11-09b ユーザー決定: ①〜④は表示だけで、重み(補正)には入れない。過去 1,523R で重みに入れると全部入りの改善が
# +0.58 [+0.02,+1.15] → +0.50 [−0.10,+1.14] に下がり、単独でも ① +0.15・② −0.03・③ +0.02・④ −0.05(区間はどれも0をまたぐ)。
# ④の騎手は重賞ページだけの例外(DL では今までどおり騎手を使わない)。
INFO_ONLY = [("① 前走の着差", "prev_margin"), ("② 兄姉の重賞3着内", "sib_grade"),
             ("③ 過去5走の上がり順位の平均", "agari_avg"), ("④ 騎手の同じ格×同じ場(直近3年、人気比)", "jockey_gv")]
# 人気の当たり方の層(2026-11-05a): 格・2歳戦・ダートごとに、人気から見込む確率の切片と傾きを先に直してから因子を測る
LAYERS = [("G2", lambda x: x.pl_grade == "GII"), ("G3", lambda x: x.pl_grade == "GIII"),
          ("2歳戦", lambda x: x.pl_age == 2), ("ダート", lambda x: x.pl_surface == "ダ")]


def layer_matrix(df):
    """[off, 各層の指示, 各層×off]。off の係数は全体の傾きの直し"""
    cols = [np.ones(len(df)), df.off_raw.values]
    for _, fn in LAYERS:
        m = fn(df).values.astype(float)
        cols += [m, m * df.off_raw.values]
    return np.column_stack(cols)


def dirt_terms(f, surface):
    """枠・脚質のダートだけの項(芝なら None=基準)"""
    f["gate_rel_dirt"] = f.get("gate_rel") if surface == "ダ" else None
    f["run_style_dirt"] = f.get("run_style") if surface == "ダ" else None
NEW_DATA = {"train_rank", "train_n", "train_ichiban", "train_course", "jockey_g12", "sire_g12", "sib_grade", "jockey_gv"}


# ---------- 追加の因子 ----------
TR_CACHE = {}


def training_feats(hid, rid):
    if hid not in TR_CACHE:
        p = PROJ / "data" / "horse_training" / f"{hid}.csv"
        TR_CACHE[hid] = pd.read_csv(p, dtype=str, usecols=lambda c: c in (
            "race_id", "row_in_race", "n_rows_in_race", "course", "is_hill", "ichiban_tokei", "rank")) if p.exists() else None
    t = TR_CACHE[hid]
    if t is None:
        return {}
    x = t[t.race_id == rid]
    if not len(x):
        return {}
    last = x[x.row_in_race == "0"]
    last = last.iloc[0] if len(last) else x.iloc[0]
    n = len(x)
    rk = str(last.get("rank", "")).strip()
    c = str(last.get("course", ""))
    return {
        "train_rank": f"評価{rk}" if rk in ("A", "B") else "評価C以下" if rk in ("C", "D", "E") else None,
        "train_n": "4本以下" if n <= 4 else "5〜7本" if n <= 7 else "8本以上",
        "train_ichiban": "一番時計あり" if (x.ichiban_tokei == "1").any() else "一番時計なし",
        "train_course": "坂路" if str(last.get("is_hill")) == "1" else "ウッド" if ("Ｗ" in c or "W" in c) else "その他(芝・ポリ・ダ等)",
    }


SIRE = {}


def sire_of(hid):
    if hid not in SIRE:
        p = PROJ / "data" / "pedigree" / f"{hid}.csv"
        SIRE[hid] = pd.read_csv(p, dtype=str, usecols=lambda c: c == "ped_S_name_ja").iloc[0, 0] if p.exists() else None
    return SIRE[hid]


Rolling = G.Rolling  # 学習のキャッシュ(pickle)をどのスクリプトからも読めるよう gr_common に置く(2026-11-05)

def ae_label(A, E, what):
    if E < 2:
        return f"{what}の出走が少ない"
    r = (A + 3) / (E + 3)
    return "人気以上" if r >= 1.15 else "人気以下" if r <= 0.87 else "人気どおり"


# ---------- 回帰 ----------
def design(df, cols, levels=None):
    """区分を0/1の列に。基準(最も多い区分)は列を作らない。欠けは「不明」区分。"""
    X, names, lv = [], [], {} if levels is None else levels
    for c in cols:
        v = df[c].fillna("不明").astype(str)
        if levels is None:
            vc = v.value_counts()
            lv[c] = {"ref": vc.index[0], "cats": [k for k in vc.index[1:] if vc[k] >= 20]}
        for k in lv[c]["cats"]:
            X.append((v == k).values.astype(float))
            names.append((c, k))
    X = np.column_stack(X) if X else np.zeros((len(df), 0))
    return X, names, lv


def fit(X, y, off, lam=None):
    lam = LAM if lam is None else lam  # 既定値は呼んだ時点の LAM(選び直した値)
    if X.shape[1] == 0:
        return np.zeros(0)

    def f(b):
        z = off + X @ b
        ll = y * z - np.logaddexp(0, z)
        p = 1 / (1 + np.exp(-z))
        return -ll.sum() + lam / 2 * b @ b, -(X.T @ (y - p)) + lam * b

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def ll_rows(y, z):
    return y * z - np.logaddexp(0, z)


def cv_gain(df, cols, fold_col="year", extra=None, lam=None, X_extra=None):
    """1年(fold)ずつ抜いて学習→予想。戻り値: 行ごとの (対数尤度 − 人気だけの対数尤度)。extra: 数値列(DL など)、X_extra: 数値の行列"""
    y, off = df.y.values, df.off.values
    gain = np.zeros(len(df))
    for fy in sorted(df[fold_col].unique()):
        tr, te = (df[fold_col] != fy).values, (df[fold_col] == fy).values
        Xtr, names, lv = design(df[tr], cols)
        Xte, _, _ = design(df[te], cols, lv)
        if extra:
            Xtr = np.column_stack([Xtr] + [df.loc[tr, e].values for e in extra])
            Xte = np.column_stack([Xte] + [df.loc[te, e].values for e in extra])
        if X_extra is not None:
            Xtr = np.column_stack([Xtr, X_extra[tr]])
            Xte = np.column_stack([Xte, X_extra[te]])
        b = fit(Xtr, y[tr], off[tr], LAM if lam is None else lam)
        gain[te] = ll_rows(y[te], off[te] + Xte @ b) - ll_rows(y[te], off[te])
    return gain


def per100(df, gain, rng):
    r = pd.Series(gain).groupby(df.race_id.values).sum()
    v = r.values
    bs = [v[rng.integers(0, len(v), len(v))].mean() * 100 for _ in range(N_BOOT)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"per100": round(v.mean() * 100, 2), "lo": round(lo, 2), "hi": round(hi, 2), "n_races": int(len(v))}


def zscore_in_race(df, col):
    g = df.groupby("race_id")[col]
    return ((df[col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


# ---------- 本体 ----------
CACHE_DIR = PROJ / "data" / "jra_pipeline" / "grade_race" / "_weights_cache"
GL = {"GI": "G1", "GII": "G2", "GIII": "G3"}


def learn_key(d, years, grades):
    """学習のキャッシュの鍵: 学習年・格・config の版・結果データの最終日と行数・このフォルダのコードの中身"""
    code = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("factor_weights.py", "gr_common.py", "build_trends.py"))).hexdigest()[:12]
    last = d[d.grade.isin(grades)].date.max().date()  # 騎手・父の重賞成績(RJ/RS)は直近の重賞まで使うので、新しい重賞が入ったら学習し直す
    s = f"{years[0]}-{years[1]}|{'+'.join(grades)}|{G.CFG['version']}|重賞は{last}まで|{code}"
    return hashlib.sha256(s.encode()).hexdigest()[:16], s


def learn(d, tab, years, grades, rng):
    """全JRA平地の重賞(grades、years)で因子の重要度と重みを学習。レースに依らないので週末で1回だけ計算してキャッシュする。"""
    gids = d[d.grade.isin(grades) & d.ran].race_id.unique().tolist()
    allg = G.expected_place(d, tab, gids)
    allg["sire"] = allg.horse_id.map(sire_of)
    RJ = Rolling(allg, "jockey_id", 3)
    RS = {s: Rolling(allg[allg.surface == s], "sire", 5) for s in ("芝", "ダ")}
    RJV = G.RollingN(allg.assign(jgv=allg.jockey_id.astype(str) + "|" + allg.grade + "|" + allg.racecourse), "jgv", 3)  # ④
    SIB = G.Siblings(d)  # ②

    pool = allg[allg.date.dt.year.between(*years) & allg.dist.notna()].copy()
    pool["nname"] = pool.race_name.map(G.norm_name)
    by_name = {}
    for (nm, yy), g in d[d.ran & d.race_name.notna()].assign(nname=lambda x: x.race_name.map(G.norm_name), yy=lambda x: x.date.dt.year)[
            lambda x: x.nname.isin(set(pool.nname))].groupby(["nname", "yy"]):
        by_name.setdefault(nm, {})[str(yy)] = set(g[g.fin <= 3].horse_id)
        by_name[nm][f"{yy}_all"] = set(g.horse_id)
    print(f"{'・'.join(GL.get(x, x) for x in grades)} {pool.race_id.nunique()} レース {len(pool)} 頭の特徴を作成…", flush=True)
    df = BT.build_rows(d, pool, lambda r: by_name.get(G.norm_name(r.race_name), {}),
                       lambda r: {"venue": r.racecourse, "surface": r.surface, "distance": int(r.dist), "year": int(r.date.year), "grade": r.grade},
                       with_np=False)  # 2026-11-05a から馬柱の前走は表示だけ(採点はJRAの最後の出走)なので読まない
    meta = pool.set_index(["race_id", "horse_id"])
    extra = []
    for r in df.itertuples():
        m = meta.loc[(r.race_id, r.horse_id)]
        f = training_feats(r.horse_id, r.race_id)
        A, E = RJ.ae(m.jockey_id, m.date)
        f["jockey_g12"] = ae_label(A, E, "重賞")
        sr = RS.get(m.surface)
        A, E = sr.ae(m.sire, m.date) if (sr and m.sire) else (0.0, 0.0)
        f["sire_g12"] = ae_label(A, E, "産駒の重賞") if m.sire else None
        f["gate_rel_dirt"] = getattr(r, "gate_rel", None) if m.surface == "ダ" else None
        f["run_style_dirt"] = getattr(r, "run_style", None) if m.surface == "ダ" else None
        f["jockey_gv"] = G.jgv_label(*RJV.aen(f"{m.jockey_id}|{m.grade}|{m.racecourse}", m.date))
        f["sib_grade"] = SIB.label(r.horse_id, m.date)
        extra.append(f)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    df["y"] = (df.fin <= 3).astype(float)
    df["off_raw"] = np.log(df.Ep.clip(1e-4, 1 - 1e-4) / (1 - df.Ep.clip(1e-4, 1 - 1e-4)))
    df = df.merge(pool[["race_id", "horse_id", "racecourse", "surface", "dist", "grade", "age"]].rename(
        columns={"racecourse": "pl_venue", "surface": "pl_surface", "dist": "pl_dist", "grade": "pl_grade", "age": "pl_age"}),
        on=["race_id", "horse_id"], how="left")
    cols = [c for _, c in FACTORS if c in df]
    # 層ごとの人気の当たり方の直し(全年で1回、縮めない)。以降の物差しの土台(off)はこの直した値
    df["off"] = df.off_raw
    C = layer_matrix(df)
    cal_b = fit(C, df.y.values, df.off_raw.values, lam=1e-6)
    cal_gain = per100(df, cv_gain(df, [], lam=1e-6, X_extra=C), rng)
    df["off"] = df.off_raw + C @ cal_b
    cal = {"names": ["全体の切片", "全体の傾き"] + [f"{n}{k}" for n, _ in LAYERS for k in ("の切片", "の傾き")],
           "beta": [round(float(x), 4) for x in cal_b], "gain_vs_raw": cal_gain}
    print(f"  層ごとの人気の直し: 生の人気に比べて {cal_gain['per100']:+.2f} [{cal_gain['lo']:+.2f},{cal_gain['hi']:+.2f}]", flush=True)
    print(f"  {len(df)} 頭・{df.race_id.nunique()} レース", flush=True)

    # 縮め方の強さ: 全部入りを1年ずつ抜いて当てたときに最も良い値
    global LAM
    scan = []
    for lm in LAMS:
        g = per100(df, cv_gain(df, cols, lam=lm), rng)
        scan.append({"lam": lm, **g})
        print(f"  L2={lm:g}: 全部入り {g['per100']:+.2f} [{g['lo']:+.2f},{g['hi']:+.2f}]", flush=True)
    LAM = max(scan, key=lambda x: x["per100"])["lam"]
    print(f"  採用 L2={LAM:g}", flush=True)
    imp = []
    full_gain = cv_gain(df, cols)
    full = per100(df, full_gain, rng)
    by_grade = {}
    for gr in list(grades) + ["ダート"]:  # 格・ダートごとの内訳(学習は全部まとめて、測るのは各層のレースだけ)
        mk = (df.pl_surface == "ダ").values if gr == "ダート" else (df.pl_grade == gr).values
        if mk.sum():
            by_grade[gr] = per100(df[mk], full_gain[mk], rng)
            print(f"  {GL.get(gr, gr)}のレースだけで見ると 全部入り {by_grade[gr]['per100']:+.2f} [{by_grade[gr]['lo']:+.2f},{by_grade[gr]['hi']:+.2f}]", flush=True)
    for lab, c in FACTORS:
        if c not in df:
            continue
        alone = per100(df, cv_gain(df, [c]), rng)
        drop = per100(df, full_gain - cv_gain(df, [x for x in cols if x != c]), rng)
        cover = float(df[c].notna().mean())
        imp.append({"label": lab, "col": c, "new_data": c in NEW_DATA, "alone": alone, "drop": drop, "coverage": round(cover, 3)})
        print(f"  {lab}: 単独 {alone['per100']:+.2f} [{alone['lo']:+.2f},{alone['hi']:+.2f}] / 抜くと {drop['per100']:+.2f}", flush=True)

    X, names, lv = design(df, cols)
    b = fit(X, df.y.values, df.off.values)
    coefs = {}
    for (c, k), bb in zip(names, b):
        sub = df[df[c].fillna("不明").astype(str) == k]
        coefs.setdefault(c, {"ref": lv[c]["ref"], "cats": []})["cats"].append(
            {"value": k, "beta": round(float(bb), 4), "ratio": round(float(np.exp(bb)), 3), "n": int(len(sub)),
             "A": int(sub.y.sum()), "E": round(float(sub.Ep.sum()), 1)})
    for c in cols:
        rr = df[df[c].fillna("不明").astype(str) == lv[c]["ref"]]
        coefs[c]["ref_stat"] = {"n": int(len(rr)), "A": int(rr.y.sum()), "E": round(float(rr.Ep.sum()), 1)}

    # DL・finish_v4 の過去の予測を同じ物差しで(予測が残っている年の重賞だけ)
    dl = []
    base = df[["race_id", "horse_id", "year", "y", "off", "Ep"]].copy()
    src = []
    ad = PROJ / "analysis" / "autumn_dl_2026_10_23" / "out"
    for yy in (2023, 2024, 2025):
        p = ad / f"a2_u_net_59_{yy}.parquet"
        if p.exists():
            src.append(pd.read_parquet(p, columns=["race_id", "horse_id", "u_dl"]).rename(columns={"u_dl": "u"}).assign(model="秋DL(主)"))
    p = PROJ / "data" / "jra_pipeline" / "finish_v4" / "f7_utils.parquet"
    if p.exists():
        src.append(pd.read_parquet(p, columns=["race_id", "horse_id", "u_FINAL"]).rename(columns={"u_FINAL": "u"}).assign(model="finish_v4(F7)"))
    for m, s in (pd.concat(src).groupby("model") if src else []):
        s = s.astype({"race_id": str, "horse_id": str})
        x = base.merge(s[["race_id", "horse_id", "u"]], on=["race_id", "horse_id"])
        x = x[x.groupby("race_id").u.transform("size") == x.groupby("race_id").race_id.transform("size")]
        if x.race_id.nunique() < 20:
            continue
        x["zu"] = zscore_in_race(x, "u")
        g = per100(x, cv_gain(x, [], extra=["zu"]), rng)
        sel = df.race_id.isin(set(x.race_id)).values
        gf = per100(df[sel], full_gain[sel], rng)
        bb = fit(x[["zu"]].values, x.y.values, x.off.values)
        dl.append({"model": m, "years": sorted(int(v) for v in x.year.unique()), "n_races": int(x.race_id.nunique()),
                   "gain": g, "factors_same_races": gf, "beta_per_sd": round(float(bb[0]), 3)})
        print(f"  {m}: {g['per100']:+.2f} [{g['lo']:+.2f},{g['hi']:+.2f}]({x.race_id.nunique()}R) / 同じレースで因子全部 {gf['per100']:+.2f}", flush=True)
    df["full_gain"] = full_gain
    return {"df": df, "cols": cols, "LAM": LAM, "cal": cal, "cal_b": cal_b, "scan": scan, "full": full, "by_grade": by_grade, "imp": imp, "coefs": coefs, "dl": dl,
            "RJ": RJ, "RS": RS, "RJV": RJV, "SIB": SIB, "pool_info": {"years": list(years), "n_races": int(df.race_id.nunique()), "n_horses": int(len(df)), "grades": list(grades)}}


def get_learned(d, tab, years, grades, rng, refresh=False, pin=None):
    """学習の結果。pin(週末の記録 weekends.json の学習ファイル)があればそれだけを使う。無ければ鍵が同じキャッシュ"""
    if pin:
        S = pickle.loads(Path(pin).read_bytes())
        print(f"学習は週末で固定したものを使う {Path(pin).name}({S.get('key_desc')}、作成 {S.get('made')})", flush=True)
        return S
    key, desc = learn_key(d, years, grades)
    p = CACHE_DIR / f"{key}.pkl"
    if p.exists() and not refresh:
        S = pickle.loads(p.read_bytes())
        if S.get("key_desc") == desc:
            print(f"学習はキャッシュを使う {p.name}({desc}、作成 {S.get('made')})", flush=True)
            print("LEARN_KEY", desc, flush=True)
            return S
    S = learn(d, tab, years, grades, rng)
    S["key_desc"] = desc
    S["made"] = datetime.now().isoformat(timespec="seconds")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(S))
    tmp.replace(p)
    print(f"学習をキャッシュへ {p.name}", flush=True)
    print("LEARN_KEY", desc, flush=True)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race", default="tennosho_autumn")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--out", help="weights.json の書き出し先(既定は race_id のフォルダ)。作り直しの確かめ用")
    ap.add_argument("--refresh", action="store_true", help="学習のキャッシュを使わず計算し直す")
    ap.add_argument("--learn-only", action="store_true", help="学習(キャッシュ作り)だけ行う。週末の最初に1回")
    ap.add_argument("--pin", help="週末で固定した学習ファイル(.pkl)。run_grade.py が weekends.json から渡す")
    a = ap.parse_args()
    L = G.RACES[a.race]
    years = (YEARS[0], a.year - 1)  # 学習は2014年から前年まで(2026年のレースは2014〜2025)
    grades = G.CFG.get("weights_grades", ["GI", "GII"])
    rng = np.random.default_rng(1101)

    print("読み込み…", flush=True)
    d = G.load_results()
    BT.HIST = G.History(d)
    tab = G.expected_table(d)
    S = get_learned(d, tab, years, grades, rng, a.refresh, a.pin)
    if a.learn_only:
        print("LEARN_FILE", CACHE_DIR / f"{learn_key(d, years, grades)[0]}.pkl", flush=True)
        print("LEARN_MADE", S.get("made"), flush=True)
        return
    target_id = L["target"][str(a.year)]
    D_t = pd.Timestamp(L["target_date"][str(a.year)])
    rng = np.random.default_rng(int(target_id[-8:]))  # 区間の再抽出はレースごとに決めた seed(キャッシュの有無で変わらない)
    global LAM
    LAM = S["LAM"]
    df, cols, coefs, RJ, RS = S["df"], S["cols"], S["coefs"], S["RJ"], S["RS"]
    full_gain = df.full_gain.values

    # 同種レース(系統表の pool の場・芝ダ・距離・格)だけで見た全部入りの改善(参考、学習は全体)
    P = L["pool"]
    pg = P.get("grades", grades)
    mk = (df.pl_surface == P["surface"]).values & df.pl_dist.between(P["dist_min"], P["dist_max"]).values & df.pl_grade.isin(pg).values
    if P.get("venue"):
        mk &= (df.pl_venue == P["venue"]).values
    full_tokyo = per100(df[mk], full_gain[mk], rng) if mk.sum() >= 30 else None
    full_tokyo_label = f"{P.get('venue') or ''}{P['surface']}{P['dist_min']}〜{P['dist_max']}mの{'・'.join(GL.get(x, x) for x in pg)}"
    rg = L.get("grade")
    same_grade = (S.get("by_grade") or {}).get(rg)

    # 今年の出走馬
    T = json.loads((G.GR_DIR / target_id / "trends.json").read_text(encoding="utf-8"))
    npf = PROJ / "data" / "newspaper" / f"{target_id}.csv"
    n = pd.read_csv(npf, dtype=str)
    odds = pd.to_numeric(n.bias_win_odds, errors="coerce")
    et = G.CFG["expected_table"]
    nn = len(n)
    ob = [G._bin_index(x, et["odds_bins"]) if x == x else None for x in odds]
    fb = G._bin_index(nn, et["field_bins"])
    tabi = tab.set_index(["ob", "fb"])
    pl = np.array([tabi.loc[(o, fb)].pl if o is not None else np.nan for o in ob])
    Ep = pl * min(3, nn) / np.nansum(pl)
    wn = np.array([tabi.loc[(o, fb)].wn if o is not None else np.nan for o in ob])
    Ew = wn / np.nansum(wn)
    rows = []
    for i, r in n.iterrows():
        rr = next(x for x in T["runners"] if x["umaban"] == int(r.umaban))
        f = dict(rr["features"])
        f.update(training_feats(r.horse_id, target_id))
        A, E = RJ.ae(r.get("bias_jockey_id"), D_t)
        f["jockey_g12"] = ae_label(A, E, "重賞")
        s = sire_of(r.horse_id)
        A, E = RS[L["surface"]].ae(s, D_t) if s else (0.0, 0.0)
        f["sire_g12"] = ae_label(A, E, "産駒の重賞") if s else None
        if "RJV" in S:  # 2026-11-09b より前に凍結した学習(週末の固定)には無い
            f["jockey_gv"] = G.jgv_label(*S["RJV"].aen(f"{r.get('bias_jockey_id')}|{L['grade']}|{L['venue']}", D_t))
            f["sib_grade"] = S["SIB"].label(r.horse_id, D_t)
        dirt_terms(f, L["surface"])
        contrib = {}
        for c in cols:
            v = "不明" if f.get(c) is None else str(f.get(c))
            bb = next((x["beta"] for x in coefs[c]["cats"] if x["value"] == v), 0.0)
            contrib[c] = {"value": f.get(c), "beta": bb}
        tot = sum(v["beta"] for v in contrib.values())
        rows.append({"umaban": int(r.umaban), "horse_name": r.horse_name, "odds": r.bias_win_odds, "ninki": r.bias_ninki,
                     "Ep": None if Ep[i] != Ep[i] else round(float(Ep[i]), 4), "Ew": None if Ew[i] != Ew[i] else round(float(Ew[i]), 4),
                     "total_beta": round(tot, 4), "contrib": contrib,
                     "info": {lab: f.get(c) for lab, c in INFO_ONLY}})
    # 層の直し(このレースの格・2歳戦・ダート)をかけた人気の見込みに、因子の合計を足す
    lay = {"G2": L["grade"] == "GII", "G3": L["grade"] == "GIII", "2歳戦": (L.get("pool") or {}).get("age_group") == "2歳",
           "ダート": L["surface"] == "ダ"}
    cb = S.get("cal_b")
    z = []
    for x in rows:
        if not x["Ep"]:
            z.append(np.nan)
            continue
        o = np.log(x["Ep"] / (1 - x["Ep"]))
        if cb is not None:
            v = [1.0, o] + [w for n, _ in LAYERS for w in ((1.0, o) if lay[n] else (0.0, 0.0))]
            o = o + float(np.dot(cb, v))
        x["Ep_cal"] = round(float(1 / (1 + np.exp(-o))), 4)
        z.append(o + x["total_beta"])
    z = np.array(z)
    p = 1 / (1 + np.exp(-z))
    p = p * min(3, nn) / np.nansum(p)
    for x, pp in zip(rows, p):
        x["p_adj"] = None if pp != pp else round(float(pp), 4)

    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJ).stdout.strip()
    out = {"made": datetime.now().isoformat(timespec="seconds"), "git": git, "race": a.race, "target_race_id": target_id,
           "pool": S["pool_info"], "learn_key": S["key_desc"], "learn_made": S.get("made"),
           "lam": LAM, "lam_scan": S["scan"], "calibration": S.get("cal"), "layers_this_race": [n for n, v in lay.items() if v], "full": S["full"], "full_by_grade": S.get("by_grade"), "same_grade": same_grade, "race_grade": rg,
           "full_tokyo": full_tokyo, "full_tokyo_label": full_tokyo_label, "importance": S["imp"], "coefs": coefs, "dl": S["dl"], "runners": rows,
           "newspaper_mtime": datetime.fromtimestamp(npf.stat().st_mtime).strftime("%Y-%m-%d %H:%M")}
    op = Path(a.out) if a.out else G.GR_DIR / target_id / "weights.json"
    op.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"書き出し {op}", flush=True)


if __name__ == "__main__":
    main()
