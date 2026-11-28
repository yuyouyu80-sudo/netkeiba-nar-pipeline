# -*- coding: utf-8 -*-
"""第3版の Markdown(PLAN_v3c.md)をページにする。見た目は第2版(render_plan_v2.CSS)と同じ。
使い方: python render_v3.py PLAN_v3c.md 出力.html"""
import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.argv, _argv = sys.argv[:1], sys.argv
import render_plan_v2 as R  # noqa: E402
sys.argv = _argv


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = re.sub(r"(https://claude\.ai/artifact/\w+)", r'<a href="\1" target="_blank" rel="noopener">\1</a>', s)
    return s


def convert(md):
    lines = md.splitlines()
    out, i, in_sec, title, lead = [], 0, False, "", []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("# "):
            title = ln[2:].strip()
            i += 1
            continue
        if ln.startswith("## "):
            if in_sec:
                out.append("</section>")
            out.append(f"<section><h2>{inline(ln[3:])}</h2>")
            in_sec = True
            i += 1
            continue
        if ln.startswith("### "):
            out.append(f"<h3 style='margin-top:14px'>{inline(ln[4:])}</h3>")
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            t = "<div class='wrap'><table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) + "</tbody></table></div>"
            out.append(t)
            continue
        m = re.match(r"^(\s*)(- |\d+\. )(.*)", ln)
        if m:
            tag = "ol" if m.group(2)[0].isdigit() else "ul"
            items = []
            while i < len(lines):
                m2 = re.match(r"^(\s*)(- |\d+\. )(.*)", lines[i])
                if not m2:
                    break
                if m2.group(1):
                    items[-1] += "<ul><li>" + inline(m2.group(3)) + "</li></ul>"
                else:
                    items.append(inline(m2.group(3)))
                i += 1
            out.append(f"<{tag} class='lead'>" + "".join(f"<li>{x}</li>" for x in items).replace("</ul><ul>", "") + f"</{tag}>")
            continue
        if ln.strip():
            p = inline(ln.strip())
            if not in_sec:
                lead.append(p)
            else:
                out.append(f"<p class='lead'>{p}</p>")
        i += 1
    if in_sec:
        out.append("</section>")
    return title, lead, "\n".join(out)


def main(src, dst):
    title, lead, body = convert(Path(src).read_text(encoding="utf-8"))
    lead_html = "".join(f"<p class='lead'>{x}</p>" for x in lead)
    page = f"""<title>掛け合わせと12月のプラン</title><meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=BIZ+UDPGothic:wght@400;700&family=Zen+Kaku+Gothic+New:wght@700&display=swap" rel="stylesheet">
<style>{R.CSS} code{{font-size:12.5px;background:var(--chip);padding:0 4px;border-radius:4px}} td{{min-width:56px}}</style><main lang="ja">
<header style="display:flex;flex-direction:column;gap:10px"><h1>{inline(title)}</h1>
<div class="meta"><span>2026-11-23</span><span>レビュー: プロの予想家・シニアエンジニア・Fable 5.2</span><span>数字の出所: analysis/plan_review_2026_11_22/</span>
<span>関連: <a href="https://claude.ai/artifact/XoEXm7kWxWcXAC56YDKSBw" target="_blank" rel="noopener">改善プラン第2版</a>・<a href="https://claude.ai/artifact/MxjmtAfe683a3GQVRexuEU" target="_blank" rel="noopener">改善の実行計画</a></span></div>
{lead_html}</header>
{body}
</main>"""
    Path(dst).write_text(page, encoding="utf-8")
    print("書いた", dst, len(page))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
