# -*- coding: utf-8 -*-
"""build_artifact.py用: 「外し」「複外」「W外し」「馬連外し」「3連複外し」消し材料マークを、
5つの「低的中率」台帳Artifactのデータを再利用して計算する(2026-09-16、ユーザー依頼
「別セッションで作成した3連複フォーメーション列別検証ツール(2026-09-15マーク更新版、
https://claude.ai/artifact/KDTiAXxCKYAg2HReKgNb3C)をこのレポートに反映してほしい」を受けて、
同ツールが使っている最新マーク定義(290atom候補プール、2026-09-15再構築)へ更新)。

2026-09-16更新点(旧2026-09-11版build_out_marks.pyからの変更):
- 台帳3種(単勝/複勝/ワイド)は169atom専用「低い方」語彙(旧版)から、単勝110%台帳等と
  共通の81グループ・290atom候補プール(jra_factor_registry.FACTOR_GROUPS)を使う新設計へ
  2026-09-15に再構築済み(探索方向だけ反転、atom表記も通常のoption id形式に統一され
  "_low"サフィックスは廃止)。
- 新たに「馬連外し」「3連複外し」の2種を追加(それぞれ馬連的中率3%未満台帳・3連複的中率
  3%未満台帳)。
- 判定基準: 単勝/ワイド/馬連/3連複は「的中率0.0%(対象レースで一度も的中していない)」の
  パターンのみを使う(台帳自体には的中率>0だが回収率が低いパターンも混在しているため)。
  複勝だけは的中率0.0%のパターンが0件だったため、台帳の全パターンをそのまま使う
  (的中率が低い順に並んでいるため、最有力パターンの選び方は同じ)。

対象: 検証済み日付(factor_database.json、2026-07-11〜09-06の18開催日)に加え、
pending_factor_{date}.json(9/12〜、jra_pending_factor_scoring.pyが34フィールドフル対応済み)
も同じロジックでそのまま対象になる(owner_prior_win_rateのみ発走前ソースが無く常に非対応)。
"""
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\yuyou\Desktop\新しい作業場所")
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "jra_model"))
import jra_factor_registry as FR  # noqa: E402

FACTOR_GROUPS = FR.FACTOR_GROUPS

TARGET_DATES = [
    "20260711", "20260712", "20260718", "20260719", "20260725", "20260726",
    "20260801", "20260802", "20260808", "20260809", "20260815", "20260816",
    "20260822", "20260823", "20260829", "20260830", "20260905", "20260906",
]
PENDING_DATES = ["20260912", "20260913", "20260919", "20260920", "20260921", "20260922", "20260926", "20260927", "20261003", "20261004", "20261010", "20261011", "20261012", "20261017", "20261018", "20261025", "20261024", "20261031", "20261101", "20261107", "20261108", "20261114", "20261115", "20261121", "20261122", "20261123", "20261128", "20261129"]

TOOL_RESULTS_DIR = (
    r"C:\Users\yuyou\.claude\projects\c--Users-yuyou-Desktop--------"
    r"\394156ad-fb7a-45bf-94f3-cbe5b6a82b5e\tool-results"
)
# (path, title, filter_zero_hit_rate) - filter_zero_hit_rate=Trueの場合、台帳内で
# hit_rate_pct==0.0のパターンのみを対象にする(複勝は該当0件だったため全件使用)。
ARTIFACT_FILES = {
    "外し": (f"{TOOL_RESULTS_DIR}\\artifact-700851e2-1789468724-d0c6.html", "単勝回収率10%未満台帳", True),
    "複外": (f"{TOOL_RESULTS_DIR}\\artifact-20c86c67-1789473692-e5e2.html", "複勝的中率5%未満台帳", False),
    "W外し": (f"{TOOL_RESULTS_DIR}\\artifact-d6b0babd-1789468785-043c.html", "ワイド回収率10%未満台帳", True),
    "馬連外し": (f"{TOOL_RESULTS_DIR}\\artifact-e156a3dc-1789475602-e3c2.html", "馬連的中率3%未満台帳", True),
    "3連複外し": (f"{TOOL_RESULTS_DIR}\\artifact-249e12c1-1789475639-e2b7.html", "3連複的中率3%未満台帳", True),
}


def load_patterns(path, filter_zero_hit_rate):
    with open(path, encoding="utf-8") as f:
        html = f.read()
    m = re.search(r'<script type="application/json" id="data-blob">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1))
    rows = data["rows"]
    if filter_zero_hit_rate:
        rows = [r for r in rows if r["hit_rate_pct"] == 0.0]
    return rows, data["meta"]


def eval_atom(horse, atom_key, atom_value):
    group = FACTOR_GROUPS.get(atom_key)
    if group is None:
        raise KeyError(f"no group for atom_key: {atom_key}")
    opt = next((o for o in group["options"] if o["id"] == atom_value), None)
    if opt is None:
        raise KeyError(f"no option {atom_value} in group {atom_key}")
    return FR.evaluate_option(horse, group, opt)


def horse_matches_pattern(horse, pattern):
    for atom_key, atom_value in pattern["selected"].items():
        if not eval_atom(horse, atom_key, atom_value):
            return False
    return True


def find_best_match(horse, patterns, err_log):
    """patternsは的中率(または回収率)が低い順に既に並んでいる前提。最初に完全一致した
    パターンを「最有力(非冗長)」として採用し、他に一致した件数も数える。
    1パターンの評価失敗は「非該当」扱いにして残りのパターンは続行する
    (未知のatom書式が1件あるだけで馬全体の判定を捨てないため)。"""
    best = None
    n_match = 0
    for p in patterns:
        try:
            ok = horse_matches_pattern(horse, p)
        except (KeyError, ValueError) as e:
            err_log.append(str(e))
            ok = False
        if ok:
            n_match += 1
            if best is None:
                best = p
    return best, n_match


def main():
    # --- 5台帳のパターンをロード ---
    pattern_sets = {}
    for mark_name, (path, title, filter_zero) in ARTIFACT_FILES.items():
        rows, meta = load_patterns(path, filter_zero)
        pattern_sets[mark_name] = (rows, meta, title)
        print(f"{mark_name}: {title} n_patterns(使用分)={len(rows)} (台帳全体={meta['n_patterns']})")

    # --- factor_database.json 読み込み(検証済み日付) ---
    fdb = json.loads((PROJECT_ROOT / "data" / "jra_pipeline" / "factor_database.json").read_text(encoding="utf-8"))
    races = [r for r in fdb["races"] if r["kaisai_date"] in TARGET_DATES]
    print(f"target races (verified): {len(races)} (dates={TARGET_DATES})")

    # --- pending_factor_{date}.json 読み込み(pending日、2026-09-12〜) ---
    for d in PENDING_DATES:
        pf_path = PROJECT_ROOT / "data" / "jra_pipeline" / f"pending_factor_{d}.json"
        if not pf_path.exists():
            print(f"skip pending {d}: {pf_path} が見つかりません")
            continue
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        n_pending = 0
        for rid, rdata in pf.items():
            races.append({"race_id": rid, "kaisai_date": d, "horses": rdata["horses"]})
            n_pending += 1
        print(f"target races (pending {d}): {n_pending}")

    print(f"total target races: {len(races)}")

    out = {}  # race_id -> {umaban(str): {mark_name: {matched: bool, title, n_races, hit_rate_pct, return_rate_pct, n_other_matches, conditions:[{group,value}]}}}
    n_horses = 0
    err_log = []
    for r in races:
        rid = r["race_id"]
        out[rid] = {}
        for h in r["horses"]:
            n_horses += 1
            uma = str(h["umaban"])
            entry = {}
            for mark_name, (patterns, meta, title) in pattern_sets.items():
                best, n_match = find_best_match(h, patterns, err_log)
                if best is not None:
                    entry[mark_name] = {
                        "title": title,
                        "n_races": best["n_races"],
                        "hit_rate_pct": best["hit_rate_pct"],
                        "return_rate_pct": best["return_rate_pct"],
                        "n_other_matches": n_match - 1,
                        "conditions": best["conditions"],
                    }
            if entry:
                out[rid][uma] = entry

    n_marked_horses = sum(len(v) for v in out.values())
    from collections import Counter
    err_counts = Counter(err_log)
    print(f"n_horses={n_horses} n_marked_horses={n_marked_horses} n_eval_errors={len(err_log)}")
    for msg, cnt in err_counts.most_common(10):
        print(f"  ({cnt}x) {msg}")

    out_path = PROJECT_ROOT / "data" / "jra_pipeline" / "out_marks_2026_09_16.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
