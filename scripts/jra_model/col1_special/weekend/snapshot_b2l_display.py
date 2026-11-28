"""着順予想２(B2L)の「表示の正本」を記録する(2026-10-11新設、ユーザー依頼「明日以降、現在の表示が漏れないように記録を」)。

合格して公開したページから、レースカードに必ず出ている部品(列見出し・class・差し込みの目印)を
「レースの種類(通常戦・新馬・未勝利)× 段階(結果まち・結果あり)」ごとに集め、b2l_display_baseline.json に書く。
check_b2l_complete.py の検査13が、組み立てたページの開催日 D のカードをこの正本と照らし合わせ、
正本にある部品が1つでも欠けたカードがあれば不合格(公開しない)にする。

「必ず出ている」= 正本に使ったページで、その種類・段階の全カードに出ているもの。頭数・オッズ推移・見送りの有無など
レースによって出たり出なかったりするものは自然に外れる。当日速報(quick-result)は時刻で決まるので検査12に任せる。

表示を意図して変えたとき(列を足した・やめた)だけ、ユーザーの了承を得てから撮り直す:
  python snapshot_b2l_display.py logs/b2l/b2l_TAG.html --version "V46 1791718612-adfc"
撮り直す前の正本は b2l_display_baseline.json.bak_YYYYMMDDHHMM に残す。
"""
import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "b2l_display_baseline.json"
OLD = Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------"
           r"\394156ad-fb7a-45bf-94f3-cbe5b6a82b5e\scratchpad")
# 時刻(最終レース後かどうか)で決まる部品は検査12に任せる
TIME_DEPENDENT = re.compile(r"^\.quick-result")
# レースのデータしだいで出たり出なかったりする部品(正本のページでたまたま全カードに出ていても求めない)。
# 10/12 暫定版で、複勝外し(該当馬なし)・9頭立ての10〜11番を「無い」と誤って止めたため(2026-10-11)
DATA_DEPENDENT = re.compile(
    r"^\.(rank-([4-9]|\d\d)|out-(fuku|tansho|umaren|wide|sanrenpuku)|is-\w+|skip-(yes|no|na)|hit|miss|"
    r"ladder-top\d+|fm-p\d|fm-top|fm-pl|place-\d|ref-na|status-badge|pending-\w+|"
    r"ev-t-\w+)$")  # ev-t-*: 割安/割高ラベルの段階(2026-10-12)。レースによって出ない段階がある

# 正本の部品のうち、見つからなかったときに名前で知らせたいもの(それ以外は記号のまま出す)
LABELS = {
    "th:凡走予測 K=3〜8": "凡走予測 K=3〜8 の列",
    "th:予想印・展開": "予想印・展開 の列",
    "th:実力勝率": "実力勝率の列",
    "th:3連複印": "3連複印の列",
    "th:着順": "着順の列",
    "th:複勝払戻": "複勝払戻の列",
    "th:単勝": "単勝の列", "th:人気": "人気の列", "th:馬体重": "馬体重の列", "th:score": "scoreの列",
    ".ref-mark": "参考列(予想印)", ".ref-corner": "参考列(展開・コーナー)", ".ref-speedup": "参考列(加速)", ".ref-flag": "参考列(凡走予測の旗)",
    ".ref-cell": "参考列", ".score-bar-mini": "参考列の棒", ".conf-badge": "確信度バッジ", ".conf-ladder": "確信度のはしご",
    ".model-badge": "新馬・未勝利のモデル表示", ".out-chip": "外しチップ", ".out-sanrenpuku": "3連複外し", ".out-umaren": "馬連外し",
    ".ev-num": "実力勝率の数字", ".boxout-num": "BOX外しの番号", ".arere-inline": "荒れ指数の帯", "<!--arere-inline-->": "荒れ指数の帯",
    "<!--fmbox-cur-->": "現行の3連複の枠", "<!--skipbadge-cur-->": "現行の購入/見送り", "<!--fmh-->": "2位の組の3連複の枠",
    "<!--skipbadge-->": "2位の組の購入/見送り", ".skip-badge": "購入/見送りバッジ", ".netreg-btn": "NET登録ボタン",
    ".c-finish": "着順", ".c-place": "複勝払戻", ".result-strip": "結果の帯", ".payout-chip": "払戻チップ",
    ".ar-res": "3連複の結果", ".ar-star": "3連複の結果(★)", ".fm-res": "3連複の枠の結果", ".copy-btn": "最新オッズのコピーボタン",
}


def kind(name: str) -> str:
    if "障害" in name:
        return "jump"
    if "新馬" in name:
        return "shinba"
    if "未勝利" in name:
        return "mishoubi"
    return "normal"


def manifest() -> dict[str, bool]:
    """DATE_MANIFEST の {日付: results}。"""
    t = (OLD / "build_artifact.py").read_text(encoding="utf-8")
    out = {}
    for line in t.splitlines():
        m = re.search(r'"date": "(\d{8})"', line)
        if m:
            out[m.group(1)] = '"results": True' in line
    return out


def race_info(dates) -> dict[str, tuple[str, str, str]]:
    """{race_id: (D, kind, 表示名)}"""
    venue = {"01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京", "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉"}
    out = {}
    for D in dates:
        p = OLD / f"race_names_{D}.csv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                out[r["race_id"]] = (D, kind(r["race_name"]), f'{D[4:6]}/{D[6:]} {venue.get(r["race_id"][4:6], "?")}{int(r["race_number"])}R')
    return out


def card_segments(h: str, ids) -> dict[str, str]:
    starts = [m.start() for m in re.finditer(r'<(?:article|div) class="race-card', h)] + [len(h)]
    out = {}
    for a, b in zip(starts, starts[1:]):
        seg = h[a:b]
        m = re.search(r"\b(20\d{10})\b", seg[:4000])
        if m and m.group(1) in ids and m.group(1) not in out:
            out[m.group(1)] = seg
    return out


def parts_of(seg: str) -> set[str]:
    s = set()
    for c in re.findall(r'class="([^"]+)"', seg):
        s.update("." + x for x in c.split())
    s.update(f"<!--{x}-->" for x in re.findall(r"<!--([a-z0-9_-]+)-->", seg))
    s.update("th:" + x.strip() for x in re.findall(r"<th[^>]*>([^<]{1,30})<", seg) if x.strip())
    return s


def page_parts(h: str) -> set[str]:
    return {f"<!--{x}-->" for x in re.findall(r"<!--([a-z0-9_-]+)-->", h)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("--version", default="", help="公開した版(例: V46 1791718612-adfc)")
    a = ap.parse_args()
    h = Path(a.page).read_text(encoding="utf-8")
    man = manifest()
    info = race_info(man)
    cards = card_segments(h, set(info))
    groups: dict[tuple[str, str], list[set[str]]] = {}
    for rid, seg in cards.items():
        D, k, _ = info[rid]
        if k == "jump":
            continue
        phase = "results" if man.get(D) else "pending"
        groups.setdefault((k, phase), []).append(parts_of(seg))
    base = {"recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "source_page": str(Path(a.page).name),
            "source_version": a.version, "page": sorted(page_parts(h)), "cards": {}, "labels": LABELS}
    for (k, phase), sets in sorted(groups.items()):
        common = set.intersection(*sets)
        common = {p for p in common if not TIME_DEPENDENT.match(p) and not DATA_DEPENDENT.match(p)}
        base["cards"].setdefault(k, {})[phase] = {"n_cards": len(sets), "parts": sorted(common)}
        print(f"  {k:9s} {phase:8s} カード{len(sets):3d} 必ず出る部品 {len(common)}")
    for k in ("normal", "shinba", "mishoubi"):
        for phase in ("pending", "results"):
            if phase not in base["cards"].get(k, {}):
                print(f"  注意: {k} {phase} のカードが正本のページに無い(この組み合わせは検査13で照らし合わせない)")
    if BASELINE.exists():
        bak = BASELINE.with_name(BASELINE.name + ".bak_" + datetime.now().strftime("%Y%m%d%H%M"))
        shutil.copy2(BASELINE, bak)
        print(f"  前の正本 → {bak.name}")
    BASELINE.write_text(json.dumps(base, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[表示の正本] {BASELINE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
