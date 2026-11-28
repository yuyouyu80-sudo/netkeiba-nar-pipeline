# -*- coding: utf-8 -*-
"""実行計画のページ(out/exec_plan.html)と EXEC_PLAN.md を out/exec_items.json・exec_meta.json から作る。見た目は改善プランのページと同じ。"""
import html
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import render_plan_v2 as RP  # noqa: E402  (CSS を共有。import 時にプランのページも作り直される)

R = json.loads((H / "out" / "exec_items.json").read_text(encoding="utf-8"))
M = json.loads((H / "out" / "exec_meta.json").read_text(encoding="utf-8"))
WINS = M["wins"]
e = html.escape
CAP = {"race": 6, "week": 36, "long": 150}
NOTE = {"W1": "11/28 の開催に要る物から順に: A1(D3・D2 の記録)→ A6(F_cc)→ I1(正本ログ)→ D7・B14(精算と購入時刻の固定)→ D3・D10(12/28 の判定の絞り込みを凍結)→ E7(タイムテーブル)。",
        "W2": "12/5 の最初の12月開催までに A5(E3a)。決定 Q3 が出たら B1(複勝の前向き)を 12/5 から。",
        "W5R": "12/28 の開催の後に、秋の判定(止める判定と記述だけ)を1回。",
        "W6": "12/28 の判定、2027年の係数の追補、区分の階層PL・特徴群の地図の着手。",
        "W7": "DL の道筋: 調教の集合(関門0から)・q̂ 基準の残差学習・展開と調教の推移の特徴。",
        "W9": "採否の判定(約1,500R)。逐次検定を併用。"}
QS = [("Q1", "本番BOXをDLに替える条件", "11/27", "A2 の合格線を凍結できる"), ("Q2", "主表示とマイ印", "11/27", "A3"), ("Q6", "12/28 の判定の絞り込み", "11/27", "D3・D10 の凍結"),
      ("Q9", "予想印を主のモデルに入れるか", "11/27", "A1 は D3・D2 を両方記録するので待たずに始める"), ("Q11", "新馬の扱い", "11/27", "I11 の事前登録"),
      ("Q20", "索引の旧形式リンク25件・重複ページ", "11/27", "J22・J23"), ("Q21", "停電後の自動再開タスク", "11/27", "J24"), ("Q23", "今日の直しのコミット", "11/27", "J29"),
      ("Q3", "お金の主役", "12/4", "B1 を 12/5 から"), ("Q19", "探索の閉じ方", "12/4", "J19・J21"), ("Q22", "装具・発走状況の取得依頼と K4、9〜10月の過信", "12/4", "J25・J26"),
      ("Q5", "学習の物差し", "12/11", "D9、G 群の作り"), ("Q7", "封印の約束", "12/11", "D5 → G 群の開発"), ("Q8", "区分の最良の主の物差し", "12/11", "C1 の表の並べ方"),
      ("Q18", "季節DL N版の学び直し", "12/11", "J12"), ("Q4", "買う判定に期待値を使うか", "12/25", "B5・B6"), ("Q10", "計算資源", "12/31", "G2・G3")]
ROUTINE = [("月・火", "結果の連鎖(day_steps D results)・精算(秋DL・3連複印・BOX順番・影の記録)・重賞の照合やり直し・施策の記録"),
           ("水", "研究の作業(その週の枠)・止まった精算の点検(最終精算日の一覧)"),
           ("木", "週末の重賞の洗い出し(find_past_races、系統表に無ければ足す)・収集の会話への依頼の点検"),
           ("金 夜", "refresh_ability_inputs.py → 前夜の手順(day_steps evening、取得の後にブザー)→ 暫定版 → 重賞の暫定版 → 調教の取得の確認"),
           ("土・日 朝", "netkeiba_b2_dl(07:00)の確認 → check_live_drift → 朝の手順 → 朝の版(検査2つ)→ 購入リスト → 09:50 記録の確認"),
           ("土・日 昼", "10:05・11:05 に見張りを起動 → 12:10 に12:00版(購入時の指数を固定)→ 重賞の当日版は発走1時間前まで"),
           ("土・日 夕〜夜", "16:45〜 夕方の版+速報の簡易成績 → 19:10 全レース取得の確認(失敗なら取り直し)→ 翌日も開催なら前夜の手順"),
           ("開催日の決まり", "08:30〜13:00 は重い計算をしない。締切は自分で守り、遅れは即報告。代わりの方法は勝手に実行しない。取得の前に並行の確認と【取得開始】、終わったら【取得終了】とブザー")]
SCAN = ["改善プラン第2版の126項目(3つのレビュー)", "analysis/ と scripts/jra_model/ の計画書・再開メモ 29本", "研究メモ 116件(MEMORY.md と各メモ)",
        "施策の記録ページの「続きの課題」と各施策の「次」", "WEEKEND_RUNBOOK・重賞 RUNBOOK・OPERATION・WEEKLY_STEPS", "この会話の 11/21〜22 の残り(結果の連鎖・BOX DL の記録・R_jk の欠け・手順書への追記)"]
OUT = ["NAR の日次の取得と予想(別の会話が担当、最近のコミットのとおり)", "過去データの取得(収集の会話が担当。こちらからは依頼書だけ)",
       "すでに済んだもの(クラス名の欠けの直し・能力値と調教の補充・案8 MIX の本番化・2023年の馬柱)"]


def load_bar(w):
    h = sum(x["days"] for x in R if x["win"] == w[0])
    cap = CAP[w[3]]
    pct = min(100, round(100 * h / cap)) if cap else 0
    return h, cap, pct


def week_blocks():
    out = []
    for w in WINS:
        li = [x for x in R if x["win"] == w[0]]
        h, cap, pct = load_bar(w)
        kind = {"race": "開催日", "week": "平日", "long": "長期"}[w[3]]
        head = f'<h3><span class="wk">{e(w[0])}</span>{e(w[1])}<small>{e(w[2])}</small></h3>'
        bar = (f'<div class="load" title="見込みの作業時間 {h:g} 時間 / 目安 {cap} 時間"><span style="width:{pct}%"></span></div>'
               f'<p class="note">{kind}・{len(li)}件・見込み {h:g} 時間(目安 {cap} 時間)</p>') if li else f'<p class="note">{kind}。この枠は毎週の決まった作業(下の表)だけ。</p>'
        note = f'<p class="wnote">{e(NOTE[w[0]])}</p>' if w[0] in NOTE else ""
        items = "".join(
            f'<li><span class="id">{x["id"]}</span>{"<span class=\"tag dec\">決定 " + e(x["dec"]) + "</span>" if x["dec"] != "—" else ""}'
            f'<b>{e(x["text"][:80])}{"…" if len(x["text"]) > 80 else ""}</b><div class="sub">次の一手: {e(x["step"])} / 終わり: {e(x["done"])} / {x["days"]:g}時間</div></li>'
            for x in li)
        out.append(f'<div class="week {w[3]}">{head}{bar}{note}<ol>{items}</ol></div>' if li else f'<div class="week {w[3]} empty">{head}{bar}</div>')
    return "\n".join(out)


def table():
    tr = []
    for x in R:
        tr.append(f'<tr data-win="{x["win"]}" data-kind="{x["kind"]}" data-dec="{"y" if x["dec"] != "—" else "n"}"><td class="id">{x["id"]}</td><td>{e(x["win"])}</td>'
                  f'<td><b>{e(x["text"])}</b><div class="sub">出所: {e(x["src"])}</div></td><td class="m">{e(x["step"])}</td><td class="m">{e(x["done"])}</td>'
                  f'<td class="n">{x["days"]:g}</td><td>{e(x["dec"])}</td><td class="m">{e(x["rel"])}</td></tr>')
    return "\n".join(tr)


CSS = RP.CSS + """
.weeks{display:grid;grid-template-columns:1fr;gap:12px}
.week{border:1px solid var(--line);border-radius:10px;padding:12px 14px 6px}.week.race{background:var(--chip)}.week.empty{padding-bottom:10px}
.week h3{flex-wrap:wrap}.wk{font-family:var(--display);color:var(--accent);min-width:42px}.week ol{margin:6px 0 0;padding-left:18px;font-size:13.5px}
.week li{margin:6px 0}.week li .id{font-weight:700;margin-right:6px}.week li .sub{color:var(--muted);font-size:12.5px}
.load{height:6px;background:var(--line);border-radius:3px;overflow:hidden;max-width:360px}.load span{display:block;height:100%;background:var(--accent)}
.wnote{font-size:13px;margin:6px 0 0;border-left:3px solid var(--accent);padding-left:8px;max-width:90ch}
"""
JS = """
(function(){var w='all',k='all',d='all',q='';var rows=[].slice.call(document.querySelectorAll('#ex tbody tr'));
function ap(){var n=0;rows.forEach(function(r){var ok=(w==='all'||r.dataset.win===w)&&(k==='all'||r.dataset.kind===k)&&(d==='all'||r.dataset.dec===d)&&(!q||r.textContent.indexOf(q)>=0);r.hidden=!ok;if(ok)n++;});document.getElementById('ecnt').textContent=n+' 件';}
function g(id,f){[].forEach.call(document.querySelectorAll('#'+id+' button'),function(b){b.addEventListener('click',function(){[].forEach.call(document.querySelectorAll('#'+id+' button'),function(x){x.setAttribute('aria-pressed','false');});b.setAttribute('aria-pressed','true');f(b.dataset.v);ap();});});}
g('fw',function(v){w=v;});g('fk',function(v){k=v;});g('fd',function(v){d=v;});document.getElementById('eq').addEventListener('input',function(e){q=e.target.value.trim();ap();});ap();})();
"""


def page():
    n, ni, nj = len(R), sum(x["kind"] == "改善" for x in R), sum(x["kind"] == "引き継ぎ" for x in R)
    qs = "".join(f'<tr><td class="id">{a}</td><td>{e(b)}</td><td class="n">{e(c)}まで</td><td class="m">{e(d)}</td></tr>' for a, b, c, d in QS)
    ro = "".join(f"<tr><td class='id'>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in ROUTINE)
    fw = '<button data-v="all" aria-pressed="true">すべて</button>' + "".join(f'<button data-v="{w[0]}" aria-pressed="false">{w[0]}</button>' for w in WINS if any(x["win"] == w[0] for x in R))
    fk = '<button data-v="all" aria-pressed="true">すべて</button><button data-v="改善" aria-pressed="false">改善プラン</button><button data-v="引き継ぎ" aria-pressed="false">引き継ぎ</button>'
    fd = '<button data-v="all" aria-pressed="true">すべて</button><button data-v="y" aria-pressed="false">決定待ち</button><button data-v="n" aria-pressed="false">決定不要</button>'
    scan = "".join(f"<li>{e(s)}</li>" for s in SCAN)
    out = "".join(f"<li>{e(s)}</li>" for s in OUT)
    return f"""<title>改善の実行計画</title><meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=BIZ+UDPGothic:wght@400;700&family=Zen+Kaku+Gothic+New:wght@700&display=swap" rel="stylesheet">
<style>{CSS}</style><main lang="ja">
<header style="display:flex;flex-direction:column;gap:10px">
<h1>改善の実行計画 — できることを全部、週ごとに</h1>
<div class="meta"><span>2026-11-22 夜</span><span>合計 {n} 件(改善プラン {ni}・引き継ぎ {nj})</span><span>元のプラン: <a href="https://claude.ai/artifact/XoEXm7kWxWcXAC56YDKSBw" target="_blank" rel="noopener">競馬予想の改善プラン 第2版</a></span></div>
<p class="goal"><b>目標:</b> 週末・各競馬場ごとの芝・ダート、各クラスごとの最良の的中率・回収率を上げる予想を行うこと。</p>
<p class="lead">改善プランの126項目に、これまでの会話・計画書・研究メモに残っていた作業31件を足して、全部を週の枠に割り付けました。各項目には、次にやること・終わりの目安・見込みの作業時間(計算の時間を含む)・決定待ちかどうかを付けています。決定待ちの項目は準備までにとどめ、お答えをいただいてから進めます。本番の表示・お金・タスクの登録は変えません。</p>
</header>

<section><h2>いつまでに決めていただくと、何が始められるか</h2><div class="wrap"><table><thead><tr><th>問い</th><th>内容</th><th class="n">期限</th><th>始められること</th></tr></thead><tbody>{qs}</tbody></table></div>
<p class="note">Q1〜Q11 の材料は改善プランのページに。Q18〜Q23 はこの計画で新しく見つかった未決の件です。</p></section>

<section><h2>週ごとの枠</h2><p class="lead">枠の目安は、平日の週が約36時間、開催日は夜の約6時間、月ごとの長期の枠が約150時間です。開催日の枠は、下の「毎週の決まった作業」だけにしています。</p><div class="weeks">{week_blocks()}</div></section>

<section><h2>毎週の決まった作業</h2><div class="wrap"><table><thead><tr><th>曜日</th><th>やること</th></tr></thead><tbody>{ro}</tbody></table></div></section>

<section><h2>全{n}件</h2>
<div class="filters" id="fw"><span class="lbl">枠</span>{fw}</div>
<div class="filters" id="fk"><span class="lbl">種類</span>{fk}</div>
<div class="filters" id="fd"><span class="lbl">決定</span>{fd}</div>
<div class="filters"><label class="lbl" for="eq">検索</label><input id="eq" type="search" placeholder="例: 複勝、E3a、J12"><span class="lbl" id="ecnt"></span></div>
<div class="wrap"><table id="ex"><thead><tr><th>番号</th><th>枠</th><th>内容</th><th>次の一手</th><th>終わりの目安</th><th class="n">時間</th><th>決定</th><th>関係</th></tr></thead><tbody>{table()}</tbody></table></div></section>

<section><h2>漏れの確かめ</h2><div class="two"><div><h3>集めた範囲</h3><ul class="lead">{scan}</ul></div><div><h3>この計画に入れていないもの</h3><ul class="lead">{out}</ul></div></div>
<p class="note">漏れが見つかったら、引き継ぎ(J)に足して割り付け直します。数字の出所とスクリプトは analysis/plan_review_2026_11_22/(build_exec_plan.py・render_exec_plan.py)。</p></section>
</main><script>{JS}</script>"""


def md():
    L = ["# 改善の実行計画(2026-11-22 夜)", "", f"合計 {len(R)} 件。ページ版は out/exec_plan.html。", "", "## 決定の期限", ""]
    L += [f"- {a} {b}: {c}まで → {d}" for a, b, c, d in QS]
    for w in WINS:
        li = [x for x in R if x["win"] == w[0]]
        L += ["", f"## {w[0]} {w[1]}({w[2]})", ""] + ([f"- {NOTE[w[0]]}"] if w[0] in NOTE else [])
        L += [f"- **{x['id']}** {x['text']}(次: {x['step']} / 終わり: {x['done']} / {x['days']:g}時間{' / 決定 ' + x['dec'] if x['dec'] != '—' else ''})" for x in li]
    L += ["", "## 毎週の決まった作業", ""] + [f"- {a}: {b}" for a, b in ROUTINE]
    return "\n".join(L) + "\n"


(H / "out" / "exec_plan.html").write_text(page(), encoding="utf-8")
(H / "EXEC_PLAN.md").write_text(md(), encoding="utf-8")
print("ok", len(R), (H / "out" / "exec_plan.html").stat().st_size)
