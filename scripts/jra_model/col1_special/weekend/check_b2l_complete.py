"""着順予想２(B2L)の公開前の「抜け」検査(2026-10-11新設、ユーザー依頼「毎週末の作業を標準化して抜け漏れを無くす」)。

10/11 は前夜〜朝の手順の一部(新馬・未勝利の予想、参考列、レースの確信度、外し)を回し忘れ、10/11 のカードが
14レース分しか無く、外しチップ・33ラップ等の参考列・確信度バッジが全部抜けたまま公開していた。
check_page_live.py(印と記録の突き合わせ)とは別に、「その日のカードに必要な部品が全部あるか」を見る。

使い方: python check_b2l_complete.py PAGE.html D [--expect-stage 朝の記録|12:00まで]
  終了コード 0=合格、1=不合格(公開しない)。

見る項目(D のカードについて):
  1 カード: race_names_D.csv の障害以外の全レースにカードがある(新馬・未勝利も)
  2 参考列(33ラップ・凡走予測・予想印/展開): 全カードに ref-cell がある  ← jra_reference_panel.py
  3 確信度: 通常戦のカードに conf-badge がある                           ← confidence_per_race.py
  4 モデル表示: 新馬・未勝利のカードに model-badge がある                ← predict_shinba_pending.py / predict_mishoubi_pending.py
  5 外し: その日のどこかに out-chip がある(1つも無ければ作り忘れ)       ← build_out_marks.py(PENDING_DATES に D)
  6 実力勝率: 全カードに数字の ev-num がある                             ← fair_odds_live.py
  7 3連複: 現行の記録があるレースに「現行」の枠と購入/見送り、2位の組の記録があるレースに「2位の組」の枠と購入/見送り
  8 荒れ指数: 全カードに荒れ指数の帯がある(警告のみ)                    ← s6_race_scores.py → inject_arere_strip.py
  9 印の段階: --expect-stage を付けたとき、3連複の対象レースの段階表示がそれを含む
  10 ページ: タイムテーブル・自動実行の状況表がある
  11 結果(DATE_MANIFEST で D が results=True のとき): 全カードに着順(c-finish)・複勝払戻(c-place)、3連複の結果(★)
     ← run_pilot.py → check_config.py D --results(10/10・10/11 は結果を取った後に results=True にし忘れかけた)
  12 当日速報: 最終レース発走の40分後を過ぎて結果がまだの日は、全カードに速報(1〜5着)  ← fetch_quick_result.py(10/10・10/11 は抜けていた)
  13 表示の正本: b2l_display_baseline.json(合格して公開した版から snapshot_b2l_display.py で記録)で、その種類(通常戦・新馬・未勝利)・
     段階(結果まち・結果あり)の全カードに出ていた部品(凡走予測・予想印/展開の列など)が、全カードにある
     (2026-10-11 ユーザー依頼「明日以降、現在の表示が漏れないように記録を」。単勝オッズ推移は1R発走後だけ求める)
"""
import argparse
import csv
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OLD = Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------"
           r"\394156ad-fb7a-45bf-94f3-cbe5b6a82b5e\scratchpad")
COL1 = ROOT / "data" / "jra_pipeline" / "col1_special"
VENUE = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}


def kind(name: str) -> str:
    if "障害" in name:
        return "jump"
    if "新馬" in name:
        return "shinba"
    if "未勝利" in name:
        return "mishoubi"
    return "normal"


def race_ids_of(path: Path) -> set[str]:
    if not path.exists():
        return set()
    d = json.loads(path.read_text(encoding="utf-8"))
    races = d.get("races", d) if isinstance(d, dict) else d
    return {str(r["race_id"]) for r in races}


def cards_of(h: str, date: str) -> dict[str, str]:
    """D のレースカード {race_id: html}。カードは race-card の開始タグで区切る(同じレースの2枚目は無視)。"""
    starts = [m.start() for m in re.finditer(r'<(?:article|div) class="race-card', h)] + [len(h)]
    out = {}
    for a, b in zip(starts, starts[1:]):
        seg = h[a:b]
        m = re.search(r"\b(20\d{2}\d{2}\d{2}\d{2}\d{2})\b", seg[:4000])
        if m and m.group(1) in DAY_IDS and m.group(1) not in out:
            out[m.group(1)] = seg
    return out


DAY_IDS: set[str] = set()


def main() -> int:
    global DAY_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("date")
    ap.add_argument("--expect-stage", default="", help="3連複の対象レースの段階表示に含まれるべき文字(例: 朝の記録 / 12:00まで)")
    a = ap.parse_args()
    D = a.date
    h = Path(a.page).read_text(encoding="utf-8")
    rn = OLD / f"race_names_{D}.csv"
    if not rn.exists():
        print(f"NG race_names_{D}.csv がありません(predict_pattern29.py 未実行)")
        return 1
    with open(rn, encoding="utf-8-sig", newline="") as f:
        races = [r for r in csv.DictReader(f)]
    info = {r["race_id"]: (kind(r["race_name"]), f'{VENUE.get(r["race_id"][4:6], "?")}{int(r["race_number"])}R') for r in races}
    DAY_IDS = set(info)
    cards = cards_of(h, D)
    cur_ids = race_ids_of(COL1 / f"weekend_fmark_{D}.json")
    f2_ids = race_ids_of(COL1 / "lifa2" / "effective" / f"weekend_fmark_{D}.json")

    ng, warn = [], []
    want = [rid for rid, (k, _) in info.items() if k != "jump"]
    miss = [info[r][1] for r in want if r not in cards]
    if miss:
        ng.append(f"1 カードが無いレース {len(miss)}: {' '.join(miss)}(新馬・未勝利なら predict_shinba_pending / predict_mishoubi_pending)")
    for rid, seg in sorted(cards.items(), key=lambda x: x[0]):
        k, lab = info[rid]
        if k == "jump":
            continue
        if "ref-cell" not in seg:
            ng.append(f"2 参考列なし {lab}(jra_reference_panel.py --date {D})")
        if k == "normal" and "conf-badge" not in seg:
            ng.append(f"3 確信度なし {lab}(confidence_per_race.py)")
        if k in ("shinba", "mishoubi") and "model-badge" not in seg:
            ng.append(f"4 モデル表示なし {lab}")
        if not re.search(r'class="ev-num[^"]*"[^>]*>\s*[0-9]', seg):
            ng.append(f"6 実力勝率なし {lab}(fair_odds_live.py --date {D})")
        # 購入/見送りは枠の見出しのバッジで見る(2026-10-11〜 見出し左のバッジは inject_b2l_trim.py で消している)
        cur_box = re.search(r"<!--fmbox-cur-->(.*?)<!--/fmbox-cur-->", seg, re.S)
        f2_box = re.search(r"<!--fmh-->(.*?)<!--/fmh-->", seg, re.S)
        if rid in cur_ids and not (cur_box and 'class="skip-badge' in cur_box.group(1)):
            ng.append(f"7 現行の枠・購入/見送りなし {lab}")
        if rid in f2_ids and not (f2_box and 'class="skip-badge' in f2_box.group(1)):
            ng.append(f"7 2位の組の枠・購入/見送りなし {lab}")
        if a.expect_stage and rid in f2_ids:  # 現行の印は朝の記録のまま変わらないので、2位の組の枠の段階だけ見る
            st = re.findall(r"印: ([^<｜]*?)(?:<|｜| )", seg)
            # 12:00 より前に発走したレースは 12:00 の更新の対象外(発走前の最後の記録が正本)。10/17 新潟3R(10:45)・4R(11:15)で誤って止めた
            stt = re.search(r'data-start-time="(\d\d:\d\d)"', seg)
            # 2026-10-18: 更新の記録時刻の5分以内に発走するレースも対象外(lifa2_weekend.py の skipped_started_too_soon)。10/18 新潟4R(11:05)を 11:00版で誤って止めた
            hm = re.fullmatch(r"(\d\d):(\d\d)まで", a.expect_stage)
            early = bool(hm and stt and stt.group(1) < f"{hm.group(1)}:{hm.group(2)}")
            if hm and not early:
                sp = ROOT / "data" / "jra_pipeline" / "col1_special" / "lifa2" / f"weekend_fmark_{D}_s{hm.group(1)}{hm.group(2)}.json"
                if sp.exists():
                    early = rid in json.loads(sp.read_text(encoding="utf-8"))["meta"].get("skipped_started_too_soon", [])
                    if early:  # 対象外にしたことは見えるようにする(更新が遅れた日に、多くのレースが静かに対象外になるのを見逃さない。2026-10-18 レビュー)
                        warn.append(f"9 発走が近く {a.expect_stage} の更新の対象外(前の段階の印のまま) {lab}")
            if not early and not any(a.expect_stage in s for s in st):
                ng.append(f"9 印の段階が「{a.expect_stage}」でない {lab}: {st}")
        if "arere-inline" not in seg:
            warn.append(f"8 荒れ指数の帯なし {lab}")
    man = (OLD / "build_artifact.py").read_text(encoding="utf-8")
    row = re.search(r'^.*"date": "' + D + r'".*$', man, re.M)
    has_results = bool(row and '"results": True' in row.group(0))
    res_csv = ROOT / "data" / "race_results" / D[:4] / f"{D}.csv"
    if res_csv.exists() and not has_results:
        ng.append(f"11 結果は取得済み({res_csv.name})なのに DATE_MANIFEST が results=False(check_config.py {D} --results)")
    # 12 当日速報: 最終レースの発走から40分以上たっていて結果(run_pilot)がまだの日は、カードに速報(1〜5着)が要る
    last = max(datetime.strptime(D + r["start_time"], "%Y%m%d%H:%M") for r in races if r.get("start_time"))
    if not has_results and datetime.now() > last + timedelta(minutes=40):
        n_q = sum(1 for rid, seg in cards.items() if info[rid][0] != "jump" and "quick-result" in seg)
        if n_q < len([r for r in cards if info[r][0] != "jump"]):
            ng.append(f"12 当日速報(1〜5着)が {n_q}/{len(cards)} カードだけ(day_steps.sh {D} after = fetch_quick_result.py --date {D})")
    if has_results:
        for rid, seg in cards.items():
            if info[rid][0] == "jump":
                continue
            if not re.search(r'class="c-finish[^"]*">\s*[0-9]', seg):
                ng.append(f"11 着順なし {info[rid][1]}")
            if 'class="c-place' not in seg:
                ng.append(f"11 複勝払戻の列なし {info[rid][1]}")
            if "ar-res" not in seg:
                warn.append(f"11 3連複の結果(★)なし {info[rid][1]}")
    # 13 表示の正本(b2l_display_baseline.json、snapshot_b2l_display.py で合格ページから記録)と照らし合わせる。
    #    正本で「その種類・段階の全カードに出ていた部品」が欠けたカードは不合格。
    #    単勝オッズ推移は発走前オッズの取得が始まってからなので、1R発走後だけ求める。
    bl_path = Path(__file__).resolve().parent / "b2l_display_baseline.json"
    if not bl_path.exists():
        ng.append("13 表示の正本 b2l_display_baseline.json が無い(snapshot_b2l_display.py で記録)")
    else:
        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        labels = bl.get("labels", {})
        first = min(datetime.strptime(D + r["start_time"], "%Y%m%d%H:%M") for r in races if r.get("start_time"))
        odds_ready = datetime.now() >= first
        phase = "results" if has_results else "pending"
        missing: dict[str, list[str]] = {}
        for rid, seg in cards.items():
            k, lab = info[rid]
            want_parts = bl["cards"].get(k, {}).get(phase, {}).get("parts", [])
            if not want_parts:
                continue
            have = set()
            for c in re.findall(r'class="([^"]+)"', seg):
                have.update("." + x for x in c.split())
            have.update(f"<!--{x}-->" for x in re.findall(r"<!--([a-z0-9_-]+)-->", seg))
            have.update("th:" + x.strip() for x in re.findall(r"<th[^>]*>([^<]{1,30})<", seg) if x.strip())
            for p in want_parts:
                if p in have:
                    continue
                # 単勝オッズ推移は、そのレースの発走前オッズの記録が始まってから出る(10/12 11:00版で、午後のレースに
                # まだ推移が無いのを「抜け」と誤って止めた)。そのレースの発走時刻を過ぎたカードだけ求める
                if re.search(r"odds-spark|odds-trend|単勝オッズ推移", p):
                    st_ = next((x["start_time"] for x in races if x["race_id"] == rid and x.get("start_time")), None)
                    if not odds_ready or st_ is None or datetime.now() < datetime.strptime(D + st_, "%Y%m%d%H:%M"):
                        continue
                missing.setdefault(labels.get(p, p), []).append(lab)
        for name, labs in sorted(missing.items()):
            ng.append(f"13 表示の正本({bl.get('source_version') or bl.get('source_page')})にある「{name}」が無い {len(labs)}枚: {' '.join(labs[:8])}{' …' if len(labs) > 8 else ''}")
        for p in bl.get("page", []):
            if p not in h:
                ng.append(f"13 表示の正本にあるページの部品 {p} が無い")
    if not any("out-chip" in seg for seg in cards.values()):
        ng.append(f"5 外しチップがその日に1つも無い(build_out_marks.py の PENDING_DATES に {D} を入れて実行)")
    if "tt-fold" not in h:
        ng.append("10 タイムテーブルなし(inject_timetable.py)")
    if "as-panel" not in h:
        ng.append("10 自動実行の状況表なし(auto_status)")

    n_t = sum(1 for r in want)
    print(f"[抜け検査] {D}: カード {len(cards)}/{n_t}(障害を除く)・現行の記録 {len(cur_ids)}・2位の組の記録 {len(f2_ids)}")
    for w in warn:
        print("  警告", w)
    for x in ng:
        print("  NG", x)
    print("[抜け検査] 合格" if not ng else f"[抜け検査] 不合格 {len(ng)}件 — 公開しない")
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
