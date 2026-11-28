# -*- coding: utf-8 -*-
"""読み取り専用の検算: 公開HTMLの枠・馬の表・判定を記録JSONと突き合わせる(stdoutのみ)。

使い方: python check_page_live.py PAGE.html [F2DIR] [CURDIR] [境界を表示する日付]
終了コード 0=不一致なし、1=不一致あり(公開しない)。2026-10-11 に会話の一時フォルダからリポジトリへ移した。
"""
import json, re, sys, glob
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HTML = Path(sys.argv[1])
P = Path(r"C:\Users\yuyou\Desktop\新しい作業場所")
C = P / "data/jra_pipeline/col1_special"


def load(d: Path, extra=None):
    out = {}
    p = d / "fmark_backfill_404.json"
    if p.exists():
        for r in json.loads(p.read_text(encoding="utf-8"))["races"]:
            out[r["race_id"]] = r
    for p in sorted(d.glob("weekend_fmark_2*.json")):
        if re.fullmatch(r"weekend_fmark_\d{8}\.json", p.name):
            for r in json.loads(p.read_text(encoding="utf-8"))["races"]:
                out[r["race_id"]] = r
    if extra:
        for r in json.loads(Path(extra).read_text(encoding="utf-8"))["races"]:
            out[r["race_id"]] = r
    return out


F2 = load(Path(sys.argv[2]) if len(sys.argv) > 2 else C / "lifa2/effective")
CUR = load(Path(sys.argv[3]) if len(sys.argv) > 3 else C)
FOCUS = sys.argv[4] if len(sys.argv) > 4 else ""
SC = {}
for p in sorted((P / "analysis/arere_2026_10_05/out_scores").glob("scores_*.json")):
    SC.update(json.loads(p.read_text(encoding="utf-8")))


def npts(r):
    return len({frozenset((a, b, c)) for a in r["c1"] for b in r["c2"] for c in r["c3"] if len({a, b, c}) == 3})


def exp_sym(r, u):
    a, b, c = u in r["c1"], u in r["c2"], u in r["c3"]
    if a and b:
        return "◎"
    if a or b:
        return "〇"
    if c:
        return "▲"
    return ""


h = HTML.read_text(encoding="utf-8")
parts = h.split('<article class="race-card" id="race-')
bad = []
stats = {}
for part in parts[1:]:
    rid = part[:12]
    dm = re.search(r'data-kaisai-date="(\d{8})"', part[:300])
    date = dm.group(1) if dm else "?"
    end = part.find("</article>")
    part = part[:end if end > 0 else None]
    forms = [m.start() for m in re.finditer(r'<div class="fm-form"', part)]
    st = stats.setdefault(date, {"cards": 0, "with_form": 0, "checked_f2": 0, "checked_cur": 0})
    st["cards"] += 1
    if not forms:
        if rid in F2 and date >= "20260927":
            bad.append(f"{date} {rid}: 記録(F2)があるのに枠が無い")
        continue
    st["with_form"] += 1

    def box(seg):
        cols = []
        for k in ("c1", "c2", "c3"):
            m = re.search(r'<div class="fm-col ' + k + r'">(.*?)</div>', seg, re.S)
            cols.append([int(x) for x in re.findall(r"<b>([0-9]+)</b>", m.group(1))] if m else None)
        syms = {}
        for m in re.finditer(r'<span class="fm-sym">([^<]*)</span><b>([0-9]+)</b>', seg):
            syms.setdefault(int(m.group(2)), set()).add(m.group(1))
        t = re.search(r'3頭とも別の馬\) <b>(\d+)点</b>', seg)
        return cols, syms, int(t.group(1)) if t else None

    cut = part.find("<!--fmbox-cur-->")
    own = part[forms[0]:cut if cut > 0 else None]
    targets = [("F2", own, F2.get(rid))]
    if cut > 0:
        targets.append(("CUR", part[cut:part.index("<!--/fmbox-cur-->")], CUR.get(rid)))
    elif date >= "20260927" and rid in CUR:
        bad.append(f"{date} {rid}: 現行の枠が無い")
    for who, seg, r in targets:
        if r is None:
            bad.append(f"{date} {rid} {who}: 記録なし")
            continue
        st["checked_" + who.lower()] += 1
        cols, syms, pts = box(seg)
        if cols != [r["c1"], r["c2"], r["c3"]]:
            bad.append(f"{date} {rid} {who}: 枠{cols} != 記録{[r['c1'], r['c2'], r['c3']]}")
        for u, s in syms.items():
            if s != {exp_sym(r, u)} or r["marks"].get(str(u)) != exp_sym(r, u):
                bad.append(f"{date} {rid} {who}: 馬{u} 記号{s} 期待{exp_sym(r, u)} 記録marks{r['marks'].get(str(u))}")
        n = npts(r)
        if pts != n:
            bad.append(f"{date} {rid} {who}: 表示{pts}点 != 計算{n}点")
        if r.get("points") is not None and r["points"] != n:
            bad.append(f"{date} {rid} {who}: 記録points{r['points']} != 計算{n}")
        # 判定
        sc = SC.get(rid)
        # 2026-10-11〜 理由の行は画面から消し(inject_b2l_trim.py)、同じ中身を表示されない template に残している
        why = (re.search(r'<div class="fm-why skip-(\w+)">(.*?)</div>', seg, re.S)
               or re.search(r'<template class="fm-why-data" data-skip="(\w+)">(.*?)</template>', seg, re.S))
        if not why:
            bad.append(f"{date} {rid} {who}: 判定行なし")
            continue
        kind, txt = why.group(1), why.group(2)
        badge = re.search(r'<div class="fm-head">.*?<span class="skip-badge skip-(\w+)"', seg, re.S)
        if not badge or badge.group(1) != kind:
            bad.append(f"{date} {rid} {who}: 枠の見出しの購入/見送りバッジが無いか、判定と食い違う")
        if r.get("stage") == "provisional" and "fm-why-data" in seg and 'class="fm-prov"' not in seg:
            bad.append(f"{date} {rid} {who}: 暫定の札なし")
        if sc is None:
            exp = "na"
        elif who == "F2":
            exp = "yes" if (sc["arere"] <= 0.19 + 1e-9 and sc["pay25"] < 0.85 * n * 100) else "no"
        else:
            exp = "yes" if (sc["katai"] >= 0.54 - 1e-9 or sc["pay50"] < 1.40 * n * 100) else "no"
        if kind != exp:
            bad.append(f"{date} {rid} {who}: 判定{kind} != 期待{exp} sc={sc} pts={n}")
        if sc is not None and f"購入額{n * 100:,}円" not in txt:
            bad.append(f"{date} {rid} {who}: 購入額表示が{n*100}でない: {txt[:120]}")
        # 2026-10-11: 日付の決め打ちをやめ、記録の段階で判定する(暫定の記録なら「暫定」の表示が要る、正本なら出てはいけない)
        if r.get("stage") == "provisional" and "暫定" not in txt:
            bad.append(f"{date} {rid} {who}: 暫定表示なし")
        if r.get("stage") != "provisional" and "印: 暫定" in txt:
            bad.append(f"{date} {rid} {who}: 正本なのに暫定と表示")
        # 境界の近さ(4つ目の引数の日付だけ表示)
        if sc is not None and date == FOCUS:
            if who == "F2":
                print(f"  {rid} F2 {n:>3}点 arere={sc['arere']:.4f} pay25={sc['pay25']:.0f} lim={0.85*n*100:.0f} → {kind}")
            else:
                print(f"  {rid} CUR {n:>3}点 katai={sc['katai']:.4f} pay50={sc['pay50']:.0f} lim={1.4*n*100:.0f} → {kind}")
    # 馬の表(ページ自身=F2)
    r = F2.get(rid)
    if r is None:
        continue
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", part, re.S):
        m = re.search(r'class="c-uma">([0-9]+)<', row)
        f = re.search(r'class="c-fmark">(.*?)</td>', row, re.S)
        if not m or not f:
            continue
        u = int(m.group(1))
        cell = f.group(1)
        sym = re.sub(r"<.*", "", cell, flags=re.S).strip()
        on = [k for k in ("c1", "c2", "c3") if re.search(r'<i class="' + k + ' on"', cell)]
        want = [k for k in ("c1", "c2", "c3") if u in r[k]]
        if sym != exp_sym(r, u) or on != want:
            bad.append(f"{date} {rid} 表 馬{u}: 表示[{sym}]{on} != 期待[{exp_sym(r, u)}]{want}")

print(json.dumps(stats, ensure_ascii=False))
print(f"不一致 {len(bad)}件")
for b in bad[:60]:
    print(" ", b)
sys.exit(1 if bad else 0)
