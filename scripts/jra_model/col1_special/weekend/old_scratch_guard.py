# -*- coding: utf-8 -*-
"""古い作業フォルダ(JRA 予想の仕組みの一部、Git 管理外の一時フォルダ)の .py・小さい .json を控えに写し、欠けたら控えから戻す
(2026-11-21 ユーザー決定。10/27 と 11/21 に predict.py・predict_box4.py・predict_box3.py が一時ファイルの掃除で消えた)。

使い方:
  python old_scratch_guard.py backup   控えを取る(控えより新しいファイルだけ写す。控えのファイルは消さない)
  python old_scratch_guard.py check    欠けたファイルを控えから戻し、戻した名前を出す(day_steps.sh の最初に呼ぶ)
控え: data/jra_pipeline/_old_scratch_backup/(コミットはしない)
"""
import shutil
import sys
from pathlib import Path

OLD = Path(r"C:/Users/yuyou/AppData/Local/Temp/claude/c--Users-yuyou-Desktop--------/394156ad-fb7a-45bf-94f3-cbe5b6a82b5e/scratchpad")
BK = Path(__file__).resolve().parents[4] / "data" / "jra_pipeline" / "_old_scratch_backup"
sys.stdout.reconfigure(encoding="utf-8")


def targets(d):
    for p in d.iterdir():
        if p.is_file() and (p.suffix == ".py" or (p.suffix == ".json" and p.stat().st_size < 200_000)):
            yield p


def backup():
    BK.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in targets(OLD):
        q = BK / p.name
        if not q.exists() or p.stat().st_mtime > q.stat().st_mtime:
            shutil.copy2(p, q)
            n += 1
    print(f"控え: {n} 件を写した(控えの合計 {len(list(BK.iterdir()))} 件) → {BK}")


def check():
    if not BK.exists():
        print("控えが無い(old_scratch_guard.py backup を先に)")
        return 1
    OLD.mkdir(parents=True, exist_ok=True)
    back = []
    for q in targets(BK):
        p = OLD / q.name
        if not p.exists():
            shutil.copy2(q, p)
            back.append(q.name)
    if back:
        print(f"【要お知らせ】古い作業フォルダから消えていた {len(back)} 件を控えから戻した: {', '.join(sorted(back))}")
    else:
        print("古い作業フォルダ: 欠けなし")
    backup()
    return 0


if __name__ == "__main__":
    sys.exit({"backup": backup, "check": check}[sys.argv[1]]() or 0)
