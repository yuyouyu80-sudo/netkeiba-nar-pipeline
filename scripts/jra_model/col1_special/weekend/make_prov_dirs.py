"""前夜の暫定版のための一時フォルダを作る(2026-10-11新設。10/10夜に手で作っていた手順を固定)。

  OUT/f2  : lifa2/effective の weekend_fmark_*.json・fmark_backfill_404.json の写し
            + lifa2/weekend_fmark_preview_D.json を weekend_fmark_D.json の名前で(各レース stage="provisional")
  OUT/cur : col1_special の同じものの写し + weekend_fmark_preview_D.json を同じように
正本(lifa2/effective・col1_special)には書き込まない。組み立ては FMARK_DIR=OUT/f2、--also-cur-dir OUT/cur。

使い方: python make_prov_dirs.py D OUT
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
COL1 = ROOT / "data" / "jra_pipeline" / "col1_special"
sys.stdout.reconfigure(encoding="utf-8")


def make(src_dir: Path, preview: Path, out: Path, D: str) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in list(src_dir.glob("weekend_fmark_2*.json")) + [src_dir / "fmark_backfill_404.json"]:
        if p.exists() and "preview" not in p.name and "_s" not in p.stem[14:]:
            shutil.copy2(p, out / p.name)
    if not preview.exists():
        raise SystemExit(f"NG 暫定の記録がありません: {preview}(--preview を先に実行)")
    d = json.loads(preview.read_text(encoding="utf-8"))
    for r in d["races"]:
        r["stage"] = "provisional"
    (out / f"weekend_fmark_{D}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out}: {len(list(out.glob('*.json')))} ファイル、{D} は暫定 {len(d['races'])} レース")


def main() -> None:
    D, OUT = sys.argv[1], Path(sys.argv[2])
    make(COL1 / "lifa2" / "effective", COL1 / "lifa2" / f"weekend_fmark_preview_{D}.json", OUT / "f2", D)
    make(COL1, COL1 / f"weekend_fmark_preview_{D}.json", OUT / "cur", D)


if __name__ == "__main__":
    main()
