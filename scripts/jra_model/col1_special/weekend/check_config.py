"""開催日 D をページの組み立てに入れるための設定を確かめ、足りなければ足す(2026-10-11新設)。

これまで開催日ごとに手で直していた2か所を、決まった形で足す(直す前に .bak_YYYYMMDD を残す):
  1 build_artifact.py の DATE_MANIFEST に D の行({"date": D, "newspaper": True, "results": False, "payouts": False})
     → 無いと着順予想２に D の節が出ない
  2 build_out_marks.py の PENDING_DATES に D → 無いと D の外しチップが出ない
(BOX来ない指数の pending_factor は weekend_chain.py が自動で拾う。)
どちらも旧 scratchpad(394156ad)のファイル。

使い方: python check_config.py D [--check-only] [--results]
  --results: 結果・払戻を取り終えた日に、DATE_MANIFEST の D を results/payouts=True にする
             (これをしないと着順・複勝払戻・3連複の結果がページに出ない。10/10・10/11 で抜けかけた)
終了コード 0=揃っている(または足した)、1=足せなかった/--check-only で足りない。
"""
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

OLD = Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------"
           r"\394156ad-fb7a-45bf-94f3-cbe5b6a82b5e\scratchpad")
sys.stdout.reconfigure(encoding="utf-8")


def backup(p: Path) -> None:
    b = p.with_name(p.name + f".bak_{datetime.now():%Y%m%d}")
    if not b.exists():
        shutil.copy2(p, b)


def main() -> int:
    D = sys.argv[1]
    check_only = "--check-only" in sys.argv
    assert re.fullmatch(r"\d{8}", D), D
    ok = True

    p = OLD / "build_artifact.py"
    t = p.read_text(encoding="utf-8")
    m = re.search(r"^DATE_MANIFEST = \[\n(.*?)^\]\n", t, re.S | re.M)
    if m is None:
        print("NG build_artifact.py に DATE_MANIFEST が見つかりません"); return 1
    want_results = "--results" in sys.argv
    row = re.search(r'^.*"date": "' + D + r'".*$', m.group(1), re.M)
    if row and want_results and '"results": False' in row.group(0):
        backup(p)
        new = row.group(0).replace('"results": False', '"results": True').replace('"payouts": False', '"payouts": True')
        t = t.replace(row.group(0), new, 1)
        p.write_text(t, encoding="utf-8")
        print(f"変えた DATE_MANIFEST の {D} を results/payouts=True")
    elif row:
        has_res = '"results": True' in row.group(0)
        print(f"OK DATE_MANIFEST に {D} あり({'結果あり' if has_res else '結果なし'})")
    elif check_only:
        print(f"NG DATE_MANIFEST に {D} がない"); ok = False
    else:
        backup(p)
        line = f'    {{"date": "{D}", "newspaper": True, "results": False, "payouts": False}},\n'
        t = t[:m.end(1)] + line + t[m.end(1):]
        p.write_text(t, encoding="utf-8")
        print(f"足した DATE_MANIFEST に {D}")

    p = Path(__file__).resolve().parent / "legacy" / "build_out_marks.py"  # 2026-11-03 写しへ(旧 scratchpad が消えても止まらないように)
    t = p.read_text(encoding="utf-8")
    m = re.search(r"^PENDING_DATES = \[(.*?)\]", t, re.M)
    if m is None:
        print("NG build_out_marks.py に PENDING_DATES が見つかりません"); return 1
    if f'"{D}"' in m.group(1):
        print(f"OK PENDING_DATES に {D} あり")
    elif check_only:
        print(f"NG PENDING_DATES に {D} がない"); ok = False
    else:
        backup(p)
        t = t[:m.end(1)] + f', "{D}"' + t[m.end(1):]
        p.write_text(t, encoding="utf-8")
        print(f"足した PENDING_DATES に {D}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
