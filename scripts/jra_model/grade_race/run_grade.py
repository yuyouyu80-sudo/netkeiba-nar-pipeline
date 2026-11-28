"""重賞特別予想(G1〜G3、週末で1ページ)をまとめて回す(2026-11-02〜、2026-11-05 週末版に。手順は scripts/jra_model/grade_race/RUNBOOK.md)。

使い方(週末版が標準):
  python scripts/jra_model/grade_race/run_grade.py --weekend 20261107 --stage provisional [--date 20261107]   # 前夜(day_steps D evening のあと)
  python scripts/jra_model/grade_race/run_grade.py --weekend 20261107 --stage raceday --date 20261107         # 当日朝(秋DL・finish_v4 の記録 09:35 以降)
  python scripts/jra_model/grade_race/run_grade.py --weekend 20261107 --stage settle --date 20261107          # 結果のあと(19:00の速報、または確定後)
  python scripts/jra_model/grade_race/run_grade.py --weekend 20261107 --page-only                             # 週末ページだけ作り直す
  python scripts/jra_model/grade_race/run_grade.py --weekend 20261107 --learn-only                            # 今週末の学習を前もって作って固定(木曜まで)
  python scripts/jra_model/grade_race/run_grade.py --list [--days 14]                                         # これから対象になる重賞と準備状況
  python scripts/jra_model/grade_race/run_grade.py --set-weekend-artifact --weekend 20261107 --slug ... --url ... --index-id ...
  python scripts/jra_model/grade_race/run_grade.py --record-publish --weekend 20261107 --version <版ID> --file <公開した写し>
  共通: [--race KEY](系統表のキーで1つに絞る) [--allow-missing-models](当日版で記録の無いモデルを確かめたうえで通す)
        --weekend は土曜の日付。--date を省くと週末の両日

各段の中身:
  0. 洗い出し: 3連複印の記録(weekend_fmark[_preview]_{D}.json)のレース名を過去5年の G1〜G3 の名前と照合。
     系統表に無い重賞は weekends.json の not_in_lineage に書き(ページに「載せていない重賞」と出す)、系統表にあるのにその日に無ければ止まる
  1. 学習: weekends.json に学習ファイルが無ければ factor_weights.py --learn-only(G1〜G3、約10分)で作り、記録して週末の間は固定
  2. レースごと(1レースが失敗しても次へ):
     provisional / raceday: 馬柱が無ければ build_trends だけ(傾向だけの欄)。
                            あれば レース名の照合 → build_trends → factor_weights --pin → build_page → check_grade_page → build_page --freeze
     settle:                settle_grade(結果・台帳・結果つきページ)
  3. 週末ページ build_weekend_page.py → 公開用の写し logs/grade_race/publish/weekend_{土曜}_{時刻}.html
公開(Artifact)と索引の登録は Claude が手で行う(このスクリプトは公開先と次の手順を表示するだけ)。並行して回さないこと。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[2]
RACES_P = Path(os.environ["GRADE_RACES_JSON"]) if os.environ.get("GRADE_RACES_JSON") else HERE / "races.json"
GR = Path(os.environ["GRADE_RACE_DIR"]) if os.environ.get("GRADE_RACE_DIR") else PROJ / "data" / "jra_pipeline" / "grade_race"  # 通し試験は環境変数で別の場所へ
WEEKENDS = GR / "weekends.json"
PUB = (GR / "_publish") if os.environ.get("GRADE_RACE_DIR") else PROJ / "logs" / "grade_race" / "publish"
PY = sys.executable
sys.path.insert(0, str(HERE))


def races():
    return json.loads(RACES_P.read_text(encoding="utf-8"))


def save_races(R):
    RACES_P.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")


def weekends():
    return json.loads(WEEKENDS.read_text(encoding="utf-8")) if WEEKENDS.exists() else {}


def save_weekends(Wk):
    WEEKENDS.write_text(json.dumps(Wk, ensure_ascii=False, indent=1), encoding="utf-8")


def iso(D):
    return D if "-" in D else f"{D[:4]}-{D[4:6]}-{D[6:]}"


def targets(D, key=None):
    """D(YYYY-MM-DD)に行う系統表のレース。[(key, L, race_id)]"""
    out = []
    for k, L in races().items():
        if k.startswith("_") or (key and k != key):
            continue
        for y, dt in (L.get("target_date") or {}).items():
            if dt == D:
                out.append((k, L, L["target"][y]))
    return out


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=PROJ)
    return r.returncode


class Fail(Exception):
    pass


def must(cmd, what):
    rc = run(cmd)
    if rc != 0:
        raise Fail(f"{what} が失敗(終了コード {rc})")


# ---------- 0. 洗い出し ----------
def graded_names(year):
    """過去5年の G1〜G3 のレース名(第N回・格表記を外した形)。年ごとにキャッシュ"""
    p = GR / f"_graded_names_{year}.json"
    if p.exists():
        return set(json.loads(p.read_text(encoding="utf-8")))
    import gr_common as G
    d = G.load_results()
    r = d[d.grade.isin(["GI", "GII", "GIII"]) & d.date.dt.year.between(year - 5, year - 1)]
    names = sorted(set(r.race_name.map(G.norm_name)))
    p.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return set(names)


def day_races(D):
    """3連複印の記録にあるその日の全レース {race_id: レース名}。無ければ None"""
    cs = PROJ / "data" / "jra_pipeline" / "col1_special"
    Dn = D.replace("-", "")
    for f in (cs / f"weekend_fmark_{Dn}.json", cs / f"weekend_fmark_preview_{Dn}.json"):
        if f.exists():
            j = json.loads(f.read_text(encoding="utf-8"))
            out = {x["race_id"]: x.get("race_name") for x in j.get("races", []) if x.get("race_id")}
            out.update({x["race_id"]: x.get("race_name") for x in (j.get("meta") or {}).get("skipped", []) if x.get("race_id")})
            return out, f.name
    return None, None


def scan(sat, dates):
    """その日のレース名と系統表を両方向で照合。戻り値: (problems, info)"""
    import gr_common as G
    names = graded_names(int(sat[:4]))
    Wk = weekends()
    w = Wk.setdefault(sat, {})
    w.setdefault("races", [])
    probs = []
    for D in dates:
        dr, src = day_races(D)
        ts = targets(D)
        if dr is None:
            print(f"{D}: 3連複印の記録がまだ無い(前夜の day_steps のあと照合する)。系統表の {len(ts)} レースを未照合で扱う")
            for k, L, rid in ts:
                _upsert(w, {"race_id": rid, "key": k, "date": D, "verified": False})
            continue
        known = {rid for _, _, rid in ts}
        print(f"{D}: {src} の {len(dr)} レースと照合")
        for rid, nm in sorted(dr.items()):
            if rid[-2:] == "11":
                print(f"   11R: {rid} {nm}")
            n = G.norm_name(nm or "")
            hit = n and any(n == g or (len(g) >= 3 and g in n) or (len(n) >= 3 and n in g) for g in names)
            if hit and rid not in known:
                msg = f"{rid} {nm}"
                if msg not in w.setdefault("not_in_lineage", []):
                    w["not_in_lineage"].append(msg)
                print(f"!! 系統表に無い重賞の可能性: {msg}(races.json に足すか、載せないなら そのまま)")
        for k, L, rid in ts:
            if rid not in dr:
                probs.append(f"系統表の {L['title']}({rid})が {D} のレースに無い(race_id を直す)")
                continue
            ok = G.norm_name(L["title"]) == G.norm_name(dr[rid] or "") or G.norm_name(L["title"]) in (dr[rid] or "")
            # 2026-11-22: 出走表のレース名が略称のことがある(マイルCS・東スポ2歳S)。系統表の aliases(人が確かめて書いた略称)と一致すれば同じとみなす
            ok = ok or any(G.norm_name(a) == G.norm_name(dr[rid] or "") for a in L.get("aliases", []))
            if not ok:
                probs.append(f"{rid} は「{dr[rid]}」で、系統表の「{L['title']}」と違う(race_id を直す)")
                continue
            _upsert(w, {"race_id": rid, "key": k, "date": D, "verified": True})
            R = races()
            y = D[:4]
            if not (R[k].get("target_verified") or {}).get(y):
                R[k].setdefault("target_verified", {})[y] = True
                save_races(R)
    save_weekends(Wk)
    return probs


def _upsert(w, x):
    for i, y in enumerate(w["races"]):
        if y["race_id"] == x["race_id"]:
            w["races"][i] = {**y, **x}
            return
    w["races"].append(x)


# ---------- 1. 学習 ----------
def learned(sat, any_key):
    Wk = weekends()
    w = Wk.setdefault(sat, {})
    f = w.get("learn_file")
    if f and Path(f).exists():
        print(f"学習は週末で固定: {Path(f).name}")
        return f
    print("今週末の学習を作る(G1〜G3、約10分)", flush=True)
    r = subprocess.run([PY, HERE / "factor_weights.py", "--race", any_key, "--year", sat[:4], "--learn-only"],
                       cwd=PROJ, capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
    m = re.search(r"LEARN_FILE (.+\.pkl)", r.stdout)
    if r.returncode != 0 or not m:
        raise Fail("学習が失敗")
    k2 = re.search(r"LEARN_KEY (.+)", r.stdout)
    w["learn_file"] = m.group(1).strip()
    w["learn_key"] = k2.group(1).strip() if k2 else None
    w["learn_made"] = datetime.now().isoformat(timespec="seconds")
    save_weekends(Wk)
    return w["learn_file"]


# ---------- 2. レースごと ----------
def do_race(k, L, rid, D, stage, pin, allow_missing, allow_unverified=False):
    y = D[:4]
    if (GR / rid / f"prediction_{stage}.json").exists():
        return "凍結済み(やり直さない)"
    np_ = PROJ / "data" / "newspaper" / f"{rid}.csv"
    if not np_.exists():
        print(f"{L['title']}: 馬柱が無いので傾向だけ作る(枠順未確定の欄)")
        must([PY, HERE / "build_trends.py", "--race", k, "--year", y], "build_trends")
        return "傾向だけ"
    from check_grade_page import race_name_check
    ok, nm = race_name_check(rid, D, L["title"])
    if ok is False:
        raise Fail(f"race_id {rid} は3連複印の記録では「{nm}」。races.json の target を直す")
    must([PY, HERE / "build_trends.py", "--race", k, "--year", y], "build_trends")
    must([PY, HERE / "factor_weights.py", "--race", k, "--year", y, "--pin", pin], "factor_weights")
    must([PY, HERE / "build_page.py", "--race-id", rid, "--stage", stage], "build_page")
    ck = [PY, HERE / "check_grade_page.py", "--race-id", rid, "--stage", stage] + (["--allow-missing-models"] if allow_missing else [])
    must(ck, "検査(不合格なので凍結・掲載しない)")
    must([PY, HERE / "build_page.py", "--race-id", rid, "--stage", stage, "--freeze"] + (["--allow-unverified"] if allow_unverified else []), "凍結")
    return "合格・凍結"


def note_attempt(sat, rid, stage, ok, msg):
    """レースごとの最後の試み(週末ページで「当日版は作れなかった」を出すため)"""
    Wk = weekends()
    w = Wk.setdefault(sat, {}).setdefault("races", [])
    for x in w:
        if x["race_id"] == rid:
            x.setdefault("attempts", {})[stage] = {"at": datetime.now().isoformat(timespec="seconds"), "ok": ok, "msg": msg}
    save_weekends(Wk)


def check_weekend(sat, src):
    """週末ページの検査: 欄の数・各欄が凍結したページと同じ・表示の欠けが無い"""
    st = json.loads((GR / f"weekend_{sat}" / "status.json").read_text(encoding="utf-8"))
    h = src.read_text(encoding="utf-8")
    ng = []
    n_art = h.count('<article id="r')
    if n_art != len(st["races"]):
        ng.append(f"欄の数 {n_art} / 対象 {len(st['races'])}")
    for x in st["races"]:
        if x["stage"] in ("provisional", "raceday"):
            pf = GR / x["race_id"] / f"prediction_{x['stage']}.json"
            if pf.exists():
                ps = json.loads(pf.read_text(encoding="utf-8")).get("page_sha")
                if ps and ps != x.get("src_sha"):
                    ng.append(f"{x['title']}: 載せたページが凍結と違う({x.get('src_sha')} ≠ {ps})")
    for bad in (">None<", ">nan<", "Traceback", "Noneダ", "None芝"):
        if bad in h:
            ng.append(f"表示の欠け「{bad}」")
    from check_grade_page import _P
    p = _P()
    p.feed(h)
    if p.st or p.err:
        ng.append(f"HTMLの閉じ忘れ: {p.st[-3:]} {p.err[:3]}")
    return ng


def do_settle(rid):
    rc = run([PY, HERE / "settle_grade.py", "--race-id", rid])
    if rc == 2:
        return "結果まだ"
    if rc == 3:
        return "凍結した予想が無いので照合しない"
    if rc != 0:
        raise Fail(f"settle_grade が失敗(終了コード {rc})")
    return "照合済み"


# ---------- 3. 週末ページ ----------
def weekend_page(sat):
    must([PY, HERE / "build_weekend_page.py", "--weekend", sat], "週末ページ")
    src = GR / f"weekend_{sat}" / "page.html"
    ng = check_weekend(sat, src)
    if ng:
        raise Fail("週末ページの検査が不合格(公開しない): " + " / ".join(ng))
    PUB.mkdir(parents=True, exist_ok=True)
    dst = PUB / f"weekend_{sat}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    shutil.copyfile(src, dst)
    art = (weekends().get(sat) or {}).get("artifact")
    print("-" * 60)
    print(f"公開用: {dst}(作業フォルダ内は公開ツールに拒まれるので、scratchpad へ cp してから publish_files)")
    if art:
        print(f"公開先: 既存 slug {art['slug']}({art['url']})へ同じURLで更新。公開後 --record-publish --weekend {sat} --version <版ID> --file {dst}")
    else:
        print("公開先: 新規。publish_files(as=index.html)で作成 → "
              f"run_grade.py --set-weekend-artifact --weekend {sat} --slug ... --url ... --index-id grade-weekend-{sat} → "
              "register_page.py --shelf s5 --line 5-1 で索引へ登録(RUNBOOK.md の「索引」)→ --record-publish")
    print("-" * 60, flush=True)


def do_list(days):
    today = date.today()
    rows = []
    for k, L in races().items():
        if k.startswith("_"):
            continue
        for y, dt in (L.get("target_date") or {}).items():
            d = datetime.strptime(dt, "%Y-%m-%d").date()
            if today - timedelta(days=3) <= d <= today + timedelta(days=days):
                rid = L["target"][y]
                g = GR / rid
                st = [s for s, f in (("馬柱", PROJ / "data" / "newspaper" / f"{rid}.csv"), ("暫定版", g / "prediction_provisional.json"),
                                     ("当日版", g / "prediction_raceday.json"), ("結果", g / "result.json")) if f.exists()]
                rows.append((dt, L["title"], rid, "確認済" if (L.get("target_verified") or {}).get(y) else "未確認", "・".join(st) or "なし"))
    for r in sorted(rows):
        print("  ".join(r))
    if not rows:
        print("対象なし(races.json に今年の target が無い)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weekend")
    ap.add_argument("--date")
    ap.add_argument("--stage", choices=["provisional", "raceday", "settle"])
    ap.add_argument("--race")
    ap.add_argument("--allow-missing-models", action="store_true")
    ap.add_argument("--allow-unverified", action="store_true", help="レース名を3連複印の記録で照合できないまま凍結する(通し試験・確かめたうえで)")
    ap.add_argument("--page-only", action="store_true")
    ap.add_argument("--learn-only", action="store_true", help="今週末の学習だけ作って weekends.json に記録する(前もって。以降の週末の実行はこれに固定)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--set-weekend-artifact", action="store_true")
    ap.add_argument("--record-publish", action="store_true")
    ap.add_argument("--version")
    ap.add_argument("--file")
    ap.add_argument("--slug")
    ap.add_argument("--url")
    ap.add_argument("--index-id")
    a = ap.parse_args()
    if a.list:
        return do_list(a.days)
    sat = a.weekend
    if not sat:
        ap.error("--weekend 土曜の日付 が必要(2026-11-05〜 週末版)")
    if a.set_weekend_artifact:
        Wk = weekends()
        Wk.setdefault(sat, {})["artifact"] = {"slug": a.slug, "url": a.url, "index_id": a.index_id}
        save_weekends(Wk)
        print("記入", sat, a.slug)
        return
    if a.record_publish:
        Wk = weekends()
        Wk.setdefault(sat, {}).setdefault("published", []).append(
            {"at": datetime.now().isoformat(timespec="seconds"), "version": a.version, "file": a.file})
        save_weekends(Wk)
        print("記録", sat, a.version)
        return
    if a.page_only:
        return weekend_page(sat)
    if a.learn_only:
        k0 = next(k for k in races() if not k.startswith("_"))
        print("学習ファイル", learned(sat, k0))
        return
    s0 = datetime.strptime(sat, "%Y%m%d")
    wd = [s0.strftime("%Y-%m-%d"), (s0 + timedelta(days=1)).strftime("%Y-%m-%d")]
    mon = (s0 + timedelta(days=2)).strftime("%Y-%m-%d")  # 祝日の月曜に重賞があるときだけ(2026-11-20)
    if any(mon in (L.get("target_date") or {}).values() for k, L in races().items() if not k.startswith("_")):
        wd.append(mon)
    dates = [iso(a.date)] if a.date else wd
    results, failed = [], False
    if a.stage in ("provisional", "raceday"):
        probs = scan(sat, wd)
        if probs:
            for p in probs:
                print("!!", p)
            print("照合で止まりました(races.json を直してからやり直す)")
            sys.exit(4)
        ts = [t for D in dates for t in [(k, L, rid, D) for k, L, rid in targets(D, a.race)]]
        if not ts:
            print("対象の重賞なし")
        else:
            try:
                pin = learned(sat, ts[0][0])
            except Fail as e:
                print("!!", e)
                sys.exit(5)
            for k, L, rid, D in ts:
                print(f"=== {L['title']}({rid}){a.stage}", flush=True)
                try:
                    r = do_race(k, L, rid, D, a.stage, pin, a.allow_missing_models, a.allow_unverified)
                    results.append((L["title"], rid, r))
                    note_attempt(sat, rid, a.stage, True, r)
                except Fail as e:
                    failed = True
                    results.append((L["title"], rid, f"失敗: {e}"))
                    note_attempt(sat, rid, a.stage, False, str(e))
    elif a.stage == "settle":
        for D in dates:
            for k, L, rid in targets(D, a.race):
                print(f"=== {L['title']}({rid}) settle", flush=True)
                try:
                    results.append((L["title"], rid, do_settle(rid)))
                except Fail as e:
                    failed = True
                    results.append((L["title"], rid, f"失敗: {e}"))
    try:
        weekend_page(sat)
    except Fail as e:
        failed = True
        results.append(("週末ページ", "", f"失敗: {e}"))
    print("=" * 60)
    for t, rid, r in results:
        print(f"  {t}({rid}): {r}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
