"""重賞特別予想ページの公開前検査(2026-10-31〜)。不合格なら終了コード1で、公開しない。

使い方: python scripts/jra_model/grade_race/check_grade_page.py --race-id <race_id> --stage provisional|raceday(普段は run_grade.py から呼ぶ)
- 頭数: ページの今年の出走馬 = 馬柱CSVの行数
- 表示: 版の名前(暫定版/当日版)と馬柱の時刻が載っている
- 当日版: 載せたモデル欄は全馬に値がある(無いモデルは欄ごと載せない=「記録なし」)
- 期待3着内数の合計がどのレースも3(検算)
- HTMLの閉じ忘れが無い
- レース名: 3連複印の記録(前夜は preview、当日は正本)のレース名が系統表の名前と一致する(race_id の取り違え防止、2026-11-02〜)
- 重み: weights.json があり、傾向と同じ時刻の馬柱(人気)から作られている(2026-11-02〜)
- 2026-11-05〜: 今年の単勝オッズの欠けなし・今年の見込み3着内の合計=3、当日版は予定のモデル(EXPECTED_MODELS)がすべてある
  (無いものがあれば止まる。確かめたうえで --allow-missing-models で通す)。
  合格したら check_{stage}.json にページの sha を書く(build_page.py --freeze はこの sha と一致するページだけ凍結する)
"""
import hashlib
from datetime import datetime
import argparse
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_page import load_models, EXPECTED_MODELS  # noqa: E402
import gr_common as G  # noqa: E402


def race_name_check(race_id, date, title):
    """3連複印の記録に載ったレース名を返す。(一致したか, 見つかった名前)。記録に無ければ (None, None)。"""
    D = date.replace("-", "")
    cs = PROJ / "data" / "jra_pipeline" / "col1_special"
    for f in (cs / f"weekend_fmark_{D}.json", cs / f"weekend_fmark_preview_{D}.json"):
        if not f.exists():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        r = next((x for x in j.get("races", []) if x.get("race_id") == race_id), None)
        if r is None:
            r = next((x for x in j.get("meta", {}).get("skipped", []) if x.get("race_id") == race_id), None)
        if r and r.get("race_name"):
            nm = r["race_name"]
            # 2026-11-22: 出走表の略称(マイルCS・東スポ2歳S)は、系統表 races.json の aliases(人が確かめて書いた略称)と一致すれば同じとみなす
            al = []
            try:
                R = json.loads((Path(__file__).resolve().parent / "races.json").read_text(encoding="utf-8"))
                al = next((v.get("aliases", []) for v in R.values() if isinstance(v, dict) and v.get("title") == title), [])
            except Exception:  # noqa: BLE001
                al = []
            ok = G.norm_name(nm) == G.norm_name(title) or G.norm_name(title) in nm or any(G.norm_name(a) == G.norm_name(nm) for a in al)
            return ok, nm
    return None, None


class _P(HTMLParser):
    VOID = {"meta", "link", "br", "img", "input", "hr"}

    def __init__(self):
        super().__init__()
        self.st, self.err = [], []

    def handle_starttag(self, t, a):
        if t not in self.VOID:
            self.st.append(t)

    def handle_endtag(self, t):
        if self.st and self.st[-1] == t:
            self.st.pop()
        else:
            self.err.append(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--race-id", required=True)
    ap.add_argument("--stage", choices=["provisional", "raceday"], required=True)
    ap.add_argument("--allow-missing-models", action="store_true", help="当日版で記録の無いモデルがあっても通す(確かめたうえで)")
    a = ap.parse_args()
    d = G.GR_DIR / a.race_id
    if (d / f"prediction_{a.stage}.json").exists():
        print(f"凍結済み(prediction_{a.stage}.json)なので検査し直さない")
        return
    T = json.loads((d / "trends.json").read_text(encoding="utf-8"))
    h = (d / f"page_{a.stage}.html").read_text(encoding="utf-8")
    ng = []
    n_np = len(pd.read_csv(PROJ / "data" / "newspaper" / f"{a.race_id}.csv", dtype=str))
    if len(T["runners"]) != n_np:
        ng.append(f"頭数: ページ {len(T['runners'])} / 馬柱 {n_np}")
    if h.count('<td class="score">') != n_np:
        ng.append(f"該当表の行数 {h.count('<td class=\"score\">')} / 馬柱 {n_np}")
    lab = "暫定版" if a.stage == "provisional" else "当日版"
    if lab not in h:
        ng.append(f"版の表示「{lab}」が無い")
    if not T.get("newspaper_mtime") or T["newspaper_mtime"] not in h:
        ng.append("馬柱の時刻の表示が無い")
    bad = {k: v for k, v in T["check"]["E_sum_per_race"].items() if abs(v - 3) > 1e-6}
    if bad:
        ng.append(f"期待3着内数の合計が3でない: {bad}")
    ok, nm = race_name_check(a.race_id, T["target_date"], T["title"])
    if ok is False:
        ng.append(f"レース名が違う: 3連複印の記録では「{nm}」、系統表は「{T['title']}」(race_id を確かめる)")
    elif ok is None:
        print(f"注意: 3連複印の記録にこのレースが無く、レース名を確かめられない({a.race_id})")
    wp = d / "weights.json"
    if not wp.exists():
        ng.append("weights.json が無い(factor_weights.py を回す)")
    else:
        W = json.loads(wp.read_text(encoding="utf-8"))
        if W.get("target_race_id") != a.race_id:
            ng.append(f"weights.json の race_id が違う: {W.get('target_race_id')}")
        if W.get("newspaper_mtime") != T.get("newspaper_mtime"):
            ng.append(f"重みの馬柱時刻 {W.get('newspaper_mtime')} ≠ 傾向の馬柱時刻 {T.get('newspaper_mtime')}(factor_weights.py を回し直す)")
    if wp.exists():
        miss_odds = [x["umaban"] for x in W["runners"] if not x.get("Ep")]
        if miss_odds:
            ng.append(f"単勝オッズ(人気)の無い馬番 {miss_odds}(馬柱の bias_win_odds を確かめる)")
        es = sum(x.get("p_adj") or 0 for x in W["runners"])
        ep = sum(x.get("Ep") or 0 for x in W["runners"])
        want = min(3, len(W["runners"]))
        if abs(ep - want) > 0.02 or abs(es - want) > 0.02:
            ng.append(f"今年の見込み3着内の合計が {want} でない: 人気から {ep:.3f}・補正後 {es:.3f}")
    if a.stage == "raceday":
        mp = d / f"models_{a.stage}.json"
        M = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else load_models(a.race_id, T["target_date"])
        M = {k: {**v, "by_umaban": {int(u): x for u, x in v["by_umaban"].items()}} for k, v in M.items()}
        lack = [m for m in EXPECTED_MODELS if m not in M]
        if lack and not a.allow_missing_models:
            ng.append(f"記録の無いモデル: {lack}(タスクの記録を確かめ、無いままでよければ --allow-missing-models)")
        elif lack:
            print(f"注意: 記録の無いモデル {lack}(--allow-missing-models で通す)")
        ub = {r["umaban"] for r in T["runners"]}
        for k, v in M.items():
            if v["kind"] == "mark":
                continue  # 印は付いた馬だけ
            miss = ub - set(v["by_umaban"])
            if miss:
                ng.append(f"{k}: 値の無い馬番 {sorted(miss)}")
    for bad_s in (">None<", ">nan<", "Traceback", "None倍", "Noneダ", "None芝", "父 nan"):
        if bad_s in h:
            ng.append(f"ページに「{bad_s}」がある(表示の欠け)")
    p = _P()
    p.feed(h)
    if p.st or p.err:
        ng.append(f"HTMLの閉じ忘れ: {p.st[-3:]} {p.err[:3]}")
    res = {"checked_at": datetime.now().isoformat(timespec="seconds"), "stage": a.stage, "race_id": a.race_id, "pass": not ng, "ng": ng,
           "page_sha": hashlib.sha256((d / f"page_{a.stage}.html").read_bytes()).hexdigest()[:16],
           "allow_missing_models": a.allow_missing_models, "name_verified": bool(ok), "race_name_seen": nm}
    (d / f"check_{a.stage}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if ng:
        print("不合格:")
        for x in ng:
            print(" -", x)
        sys.exit(1)
    print(f"合格({lab}、{n_np}頭)")


if __name__ == "__main__":
    main()
