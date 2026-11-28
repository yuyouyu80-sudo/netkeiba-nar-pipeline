# -*- coding: utf-8 -*-
"""週末レポートの後付け工程を、入力HTMLを替えて一括適用する(2026-10-03)。
build_artifact.py の出力(prediction_report.html / prediction_report2.html)に、前週末と同じ3工程を順に当てる:
  1. inject_boxout_index_20260927.py(BOX来ない指数。pending_factorに20261003を追加)
  2. add_model_snapshot_20260927.py(モデルスナップショット節)
  3. inject_box4_recap_20260926_27.py(9/26・9/27の予想4頭BOX収支欄)
使い方: python weekend_chain.py IN.html OUT.html
2026-10-11: 会話の一時フォルダからリポジトリ(scripts/jra_model/col1_special/weekend/)へ移した。BOX来ない指数に使う
pending_factor は、2026-10-03 以降のものを自動で全部足す(開催日ごとに手で1行足す手順をなくした)。
"""
import re
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
src, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
tmp1, tmp2 = out.with_suffix(".step1.html"), out.with_suffix(".step2.html")


def run(script, src_path, out_path, extra=None):
    t = (HERE / script).read_text(encoding="utf-8")
    t = re.sub(r"^SRC = pathlib\.Path\(\s*r?\".*?\"\s*(?:r\".*?\"\s*)*\)\s*$", lambda m: f'SRC = pathlib.Path(r"{src_path}")', t, count=1, flags=re.M | re.S) if "SRC = pathlib.Path(" in t else t
    if "SRC = JRA_SCRATCH" in t:
        t = re.sub(r'^SRC = JRA_SCRATCH / "prediction_report.html"$', lambda m: f'SRC = pathlib.Path(r"{src_path}")', t, count=1, flags=re.M)
    t = re.sub(r"^OUT = .*$", lambda m: f'OUT = pathlib.Path(r"{out_path}")', t, count=1, flags=re.M)
    if extra:
        t = extra(t)
    print("==", script)
    exec(compile(t, script, "exec"), {"__name__": "__main__", "__file__": str(HERE / script)})


def add_pending(t):
    anchor = r'pathlib.Path(r"C:\Users\yuyou\Desktop\新しい作業場所\data\jra_pipeline\pending_factor_20260927.json"),' + "\n"
    assert anchor in t
    pf_dir = pathlib.Path(r"C:\Users\yuyou\Desktop\新しい作業場所\data\jra_pipeline")
    days = sorted(p for p in pf_dir.glob("pending_factor_2*.json")
                  if re.fullmatch(r"pending_factor_\d{8}\.json", p.name) and p.name[15:23] >= "20261003")
    add = "".join(f'    pathlib.Path(r"{p}"),\n' for p in days)
    print("  pending_factor:", ", ".join(p.name[15:23] for p in days))
    return t.replace(anchor, anchor + add)


run("inject_boxout_index_20260927.py", src, tmp1, add_pending)
run("add_model_snapshot_20260927.py", tmp1, tmp2)
# 3. box4recap は、新しいビルドが9/26・9/27の予想4頭BOX収支を自前で出すようになったため不要(2026-10-03確認)
tmp2.replace(out)
tmp1.unlink()
print("done ->", out)
