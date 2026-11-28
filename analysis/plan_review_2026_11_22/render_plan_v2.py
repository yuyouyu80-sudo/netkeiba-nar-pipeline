# -*- coding: utf-8 -*-
"""改善プラン第2版のページ(out/plan_v2.html)と PLAN_v2.md を out/items_v2.json から作る。
文章の部分(出発点・決めること・DL の道筋・区分・検出力・経過・見込み)はこのファイルに書く。数字の出所は FACTS.md・out/b5・b6。"""
import html
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent
IT = json.loads((H / "out" / "items_v2.json").read_text(encoding="utf-8"))
B5 = json.loads((H / "out" / "b5_same_race.json").read_text(encoding="utf-8"))
e = html.escape
CATS = {"A": "配線(良いモデルを使い切る)", "B": "買い方・お金", "C": "競馬場×芝ダ×クラス", "D": "評価と判定", "E": "データ品質・運用",
        "F": "予想家の仮説を特徴に", "G": "DL の方向", "H": "研究の進め方", "I": "レビューで足した項目"}
STAGE = {1: "第1段 11/23〜11/30", 2: "第2段 12月", 3: "第3段 年末年始〜3月", 4: "第4段 4月以降"}

START = [
    ("本番の前向き(10/3〜11/15、215R、確定払戻)", "3連複印 現行 71.6%・2位の組 60.5%・本番BOX 59.3%", "FACTS F1"),
    ("秋限定DLの前向き(10/31〜11/15、151R)", "3連複上位10点 102.9〜106.8%(標準誤差 約15pt)", "FACTS F1"),
    ("同じ104レースでの比べ(I12)", f"DL上位10点 {B5['dl_回収%']}%・現行 {B5['cur_回収%']}%・2位の組 {B5['f2_回収%']}%(差 +{B5['DL−cur 1Rの回収率の差(pt)']}pt±{B5['DL−cur 標準誤差']}・+{B5['DL−f2 1Rの回収率の差(pt)']}pt±{B5['DL−f2 標準誤差']})", "b5_same_race"),
    ("過去の年ごと学習(2021〜2024、13,308R)BOX5", "的中/回収: 人気順 37.1%/78.5%、DL(D3) 33.8%/82.3%、本番BOX 22.7%/72.5%", "FACTS F2"),
    ("券種ごと(同じDL確率、2018〜2022)", "複勝1点 86.0%・3連複10点 83.3%・単勝1点 80.9%・3連単20点 76.2%", "エンジニア 4-1"),
    ("買うレースを絞る", "確信度の日内上位20%: 3連複3点 93.2%/91.8%、複勝 S1q 確かめ 95.1%", "予想家 1章"),
    ("DL の独自情報", "勝ち馬の対数確率で市場に −0.09〜−0.12/R、市場を条件にした上乗せ +0.01前後", "b6・エンジニア 3-2"),
    ("区分の違い(回収率)", "どの切り方でも偶然と区別できない(p=0.28〜0.93)", "FACTS F3"),
    ("区分の違い(勝ち馬の対数確率、DL−市場)", "クラスだけ有意(p=0.03)。競馬場 p=0.77・場×芝ダ p=0.93・場×芝ダ×クラス p=0.35。DL が市場に近いのは2勝・3勝、遠いのは重賞・OP・未勝利", "b6_segment_ll"),
]
POWER = [("+0.003/R", "約26,000R(約7.6年)"), ("+0.005/R", "約9,400R(約2.8年)"), ("+0.01/R", "約2,300R(約8か月)"), ("+0.02/R", "約590R(約2か月)")]
POWER_ROI = [("複勝1点", "約2,600R"), ("単勝1点", "約10,700R"), ("3連複10点", "約14,000R"), ("3連単20点", "約26,000R")]
PRINC = [
    ("すぐ上がるのは配線と買い方", "本番の表示・印・BOX・お金は、DL より弱い部品に乗っている。直せば的中は大きく、回収率は +5〜10pt。"),
    ("100%を超えるには、市場が知らない情報を数倍に", "今は市場条件の上乗せ +0.01/R 前後。控除率(複勝20%・3連複25%)に届かない。長期の本命は調教の推移・2・3着の構造・過去走の系列。"),
    ("区分ごとの最良は、階層で縮めてから少数の方針で", "生の区分の成績で選ぶと偶然を掴む(回収率でも対数スコアでも場の差は見えない)。区分ごとの温度・混ぜ方をランダム効果で持ち、方針は事前に決めた3〜4個から選ぶ。"),
    ("物差しは検出力で選ぶ", "採否は組の対数スコア・市場条件 ΔLL。回収率は止める判定と同じレースの差だけ。判定ごとに要るレース数を先に書く。"),
    ("取り返しのつかない記録を先に", "D2 の並行記録・予想の正本ログ・購入時刻のオッズでの精算方式・購入時刻の固定は、今週始めないと二度と取れない。"),
]
QS = [
    ("Q1", "本番 BOX3〜5 の表示", "替える条件をどうするか。案: 前向き300Rで BOX4 的中の D3−B0 の95%下限>0、かつ時点整合(E1)に合格したら替える/並べるだけ/今のまま。",
     "D3 は本番BOXより BOX4 的中 +8.6pt(2025)。ただし人気順には的中で負け(20.5% 対 22.7%)、回収では上(82.3% 対 78.5%)。記録の開始(A1)は決定不要で始める。"),
    ("Q2", "主表示とマイ印", "3択: DL 上位点へ替える/並べる/今のまま。替える場合の判定日(前向き300R、2026年2月ごろ)。",
     f"同じ104Rで DL {B5['dl_回収%']}%・現行 {B5['cur_回収%']}%・2位の組 {B5['f2_回収%']}%。差は +34pt(標準誤差 28pt)で、まだ偶然と区別できない。"),
    ("Q3", "お金の主役", "複勝中心/3連複を続ける/並べる(配分の比)。",
     "見込みの回収率の帯: 複勝×確信度上位×p² 93〜97%(過去)、3連複上位10点 83〜88%(過去3秋)・前向き103%(151R)。複勝は ±3pt に約2,600R、3連複は約14,000R。最大ドローダウンの模擬は B4 で出す。"),
    ("Q4", "買う判定に期待値を使うか", "予想の入力には使わず、「買う・買わない・点数・賭け金」の判定にだけ、市場と混ぜた確率×オッズを使ってよいか。",
     "例: DL1位の複勝で、市場と混ぜた3着内確率 0.40×複勝オッズ 2.8倍 = 1.12 なら買う、0.9 なら見送る。DL 単独×オッズは食い違う所で市場が正しく −7.6pt。"),
    ("Q5", "学習の物差し", "2択: (a) 早止め・特徴選びに市場条件の尤度を使う(オッズは物差しだけ)/(b) オッズを使わず、推定人気 q̂ を基準にした残差学習(I3)。", "どちらも容量を市場の外へ向けるため。(b) は決まりに触れない。"),
    ("Q6", "12/28 の判定", "主1本+副2本を11月中に凍結するか。候補: 主 = 秋DL 3連複上位10点の組の市場条件 ΔLL、副 = 複勝 S1q の対の差・D3 BOX4 的中。12/28 は止める判定と記述だけ、採否は2027年3月。",
     "約300Rでは +0.02/R 未満の差は見分けられない(要るレース数の表)。"),
    ("Q7", "封印の約束", "「2026-12以降の前向きの結果を、開発の判断(特徴選び・学習の作り)に使わない」という約束にするか。", "過去の期間で未使用のものはほぼ残っていない。"),
    ("Q8", "区分ごとの「最良」の主の物差し", "的中率と回収率のどちらを優先するか。区分ごとに変えるか。", "R12: 的中40%と回収100%は両立しない。ここが決まると区分の表の並べ方が決まる。"),
    ("Q9", "予想印・AI予想", "主のモデルに予想印・AI予想(市場の代理)を入れてよいか(D3 か D2 か)。", "印入りは的中が上がるが、独自情報は D2 で判定するのが本筋。"),
    ("Q10", "計算資源", "G2・G3 用に GPU と時間をどこまで使えるか(開催日 08:30〜13:00 は避ける)。", "系列エンコーダは学習に数時間×年数。"),
    ("Q11", "新馬", "新馬は別の予想(複勝中心・BOX に DL を使わない)にしてよいか(I11)。", "新馬で DL が人気順に的中 −7.5pt(唯一有意な区分差)。"),
]
DLROAD = [
    ("関門0の道具", "G1 GBDT + I2 特徴群の地図", "2〜3日", "今の土台の列+馬柱。lambdarank か3着内。群を1つずつ抜き、市場条件 ΔLL の落ちを区分別に。DL との順位相関 <0.95 なら束ねる相手にも。", "どの情報源に市場が知らない分があるかの地図。G2〜G4 の予算配分の根拠"),
    ("安い関門", "I14 Henery・Stern 型の段ごとの温度", "1日", "今の DL の効用に 2・3着の段の温度 γ2・γ3 を足した PL の尤度。", "組の対数スコアが4年中3年以上で良くなれば G4 へ。だめなら G4 の優先を下げる"),
    ("本命1", "G3 調教の集合エンコーダ", "1週", "最大9本(コース種別・各ハロン・一番時計・併せと先着・何日前・times_suspect)を DeepSets で。自己の過去平均との差。学習 2014〜Y−1。先に手作りの集約5本で関門0。", "見込み 中〜高。市場は最終追い切りの印象しか見ない"),
    ("向きを変える", "I3 q̂ を基準にした残差学習", "3日", "u = β·log q̂ + f(x)。β は固定か強い正則化。オッズは入力にも損失にも使わない。比べる相手は同じ f の基準なし版。", "容量を推定人気で説明できない部分へ"),
    ("構造", "G4 2頭の PL", "1週", "勝ちの頭と2・3着の頭。I14 合格時だけ。", "複勝・3連複の組の確率に直接効く"),
    ("本命2", "G2 過去走の系列エンコーダ", "2〜3週", "直近20走(場・距離・芝ダ・馬場・クラス・頭数・枠・通過順・着差・上がり・間隔・斤量・相手の強さ)。2層 d=64。2011年からの全結果で「次走の着差の偏差」を事前学習。長さ 5→10→20 で伸ばした分が偽薬の95%点を超えなければ止める。", "期待は高いが分散も大"),
    ("合流", "G13 土台 DL v2", "—", "関門1を通った部品だけを束ねて事前登録。重みは開発4年で固定、多重性は Holm。", "確かめは封印の約束のあとに1回、主の判定は前向き"),
]
GATES = ["関門0(1日、GBDT・線形): 新しい特徴群の市場条件 ΔLL が 2021年・2022年の両方で偽薬50回の95%点以下なら止める",
         "関門1(数日): DL で 2021〜2024年の4年合計 +0.002/R 以上、かつ4年中3年以上で正",
         "関門2: 2025年の1回の確かめで95%下限>0(期間台帳でこの組み合わせが未使用と確かめた場合だけ)",
         "関門3: 前向きは、事前に計算したレース数がたまるまで記述だけ"]
SEG = [("区分ごとのパラメータを階層で持つ(I7)", "PL に区分ごとの温度と、モデルを混ぜる重み(D3・D1・q̂)を、全体へ縮めるランダム効果で持たせる。データが少ない区分は全体の値に、多い区分は離れる。"),
       ("区分ごとの方針は少数の選択肢から(C2)", "券種(複勝・ワイド・3連複)・点数(5・8・10)・使うモデル(新馬は DL を BOX に使わない、など)を3〜4個の方針に限り、階層の推定でだけ選ぶ。新馬の方針(I11)は今すぐ事前登録できる。"),
       ("表示(C1・C10)", "区分の表に、縮めた推定・生の値・区間・「差が確かか」の印を並べ、週末ごとに更新する。")]
LOG = [
    ("第1版(20:40)", "2つのレビュー(プロの予想家・シニアエンジニア)と事実の表から113項目。点 = 効×確×速 + 期限。"),
    ("Fable 5.2 のレビュー(20:48)", "10点の直し: 表示を替える合格線/取り返しのつかない記録を第1段に/12/28の絞り込みを11月中に凍結/依存の明記/DLの前に安い関門/区分は階層PLと少数の方針/採否の物差しの列/点数の式/質問の直しとQ8〜Q11/項目数の食い違い。"),
    ("第2版(この版)", "10点をすべて反映。14項目(I1〜I14)を足し、A15 を A1 に統合して126項目。点 = 効×確×速×(1+期限係数)。I12(同じレースの比べ)と区分の対数スコアでの検定(b6)を計算して材料に。要るレース数は実測のばらつき(1R 0.242)で計算し直した。"),
]


def item_rows():
    tr = []
    for r in IT:
        dep = "、".join(r["deps"]) if r["deps"] else "—"
        tags = []
        if r["irrev"]:
            tags.append('<span class="tag irrev" title="今記録しないと二度と取れない">取り返し不可</span>')
        if r["decision"] not in ("—", ""):
            tags.append(f'<span class="tag dec">決定 {e(r["decision"])}</span>')
        tr.append(f'<tr data-stage="{r["stage"]}" data-cat="{r["cat"]}"><td class="n">{r["rank"]}</td><td class="id">{r["id"]}</td>'
                  f'<td class="st"><span class="stg s{r["stage"]}">{r["stage"]}</span></td><td class="n sc">{r["score"]:g}</td>'
                  f'<td class="txt"><b>{e(r["text"])}</b>{" " + "".join(tags) if tags else ""}<div class="sub">{e(r["basis"])}</div></td>'
                  f'<td class="ax">{r["eff"]}・{r["conf"]}・{r["speed"]}</td><td>{e(r["deadline"])}</td><td class="m">{e(r["metric"])}</td><td>{e(dep)}</td>'
                  f'<td class="m">{e(r["cost"])}/{e(r["risk"])}</td></tr>')
    return "\n".join(tr)


def stage_lists():
    out = []
    for s in (1, 2, 3, 4):
        li = [r for r in IT if r["stage"] == s]
        top = "".join(f'<li><span class="id">{r["id"]}</span> {e(r["text"][:70])}{"…" if len(r["text"]) > 70 else ""} <span class="pts">{r["score"]:g}</span></li>' for r in li[:12])
        more = f'<p class="note">ほか {len(li) - 12} 項目は下の表で。</p>' if len(li) > 12 else ""
        out.append(f'<div class="stage"><h3><span class="stg s{s}">{s}</span>{e(STAGE[s])}<small>{len(li)}項目</small></h3><ol>{top}</ol>{more}</div>')
    return "\n".join(out)


CSS = """
:root{--bg:#f3f6f4;--panel:#ffffff;--ink:#16211c;--muted:#56645d;--line:#d6ded9;--accent:#0f6a57;--accent-soft:#e1efe9;
--s1:#0f6a57;--s2:#3f7fa6;--s3:#7a6aa8;--s4:#8a8f8c;--warn:#8a5a00;--warn-bg:#fdf1d8;--chip:#eef2ef;
--display:"Zen Kaku Gothic New","Hiragino Sans","Yu Gothic",sans-serif;--body:"BIZ UDPGothic","Hiragino Sans","Yu Gothic",sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121815;--panel:#1a221e;--ink:#e3ebe6;--muted:#a0aea7;--line:#2f3a35;
--accent:#5fc8a8;--accent-soft:#183a30;--s1:#5fc8a8;--s2:#7fb6dc;--s3:#b4a6e2;--s4:#9aa19d;--warn:#f0c46a;--warn-bg:#3a3020;--chip:#243029;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121815;--panel:#1a221e;--ink:#e3ebe6;--muted:#a0aea7;--line:#2f3a35;--accent:#5fc8a8;--accent-soft:#183a30;
--s1:#5fc8a8;--s2:#7fb6dc;--s3:#b4a6e2;--s4:#9aa19d;--warn:#f0c46a;--warn-bg:#3a3020;--chip:#243029;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--body);font-size:15px;line-height:1.75}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
main{max-width:1120px;margin:0 auto;padding-block:28px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:26px}
h1{font-family:var(--display);font-size:30px;line-height:1.3;margin:0;text-wrap:balance}
h2{font-family:var(--display);font-size:21px;margin:0 0 12px;text-wrap:balance}h3{font-size:16px;margin:0 0 8px;display:flex;align-items:center;gap:8px}
h3 small{color:var(--muted);font-weight:400;font-size:13px}
.lead{max-width:72ch}.note{color:var(--muted);font-size:13px;max-width:80ch;margin:6px 0 0}
section{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px 20px 16px}
.meta{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:4px 18px}
.goal{border-left:4px solid var(--accent);padding:8px 14px;background:var(--accent-soft);border-radius:0 8px 8px 0;max-width:80ch}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;background:var(--panel);position:sticky;top:0;z-index:1;white-space:nowrap}
td.n,th.n{text-align:right;white-space:nowrap}td.id{font-weight:700;white-space:nowrap}td.ax{white-space:nowrap;color:var(--muted)}
td.txt{min-width:320px}td.txt .sub{color:var(--muted);font-size:12.5px;margin-top:2px}td.m{min-width:150px;font-size:12.5px;color:var(--muted)}
.sc{font-weight:700}
.stg{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:50%;color:var(--panel);font-weight:700;font-size:12px}
.stg.s1{background:var(--s1)}.stg.s2{background:var(--s2)}.stg.s3{background:var(--s3)}.stg.s4{background:var(--s4)}
.tag{display:inline-block;font-size:11.5px;padding:0 7px;border-radius:999px;margin-left:4px;vertical-align:1px;font-weight:600}
.tag.irrev{background:var(--warn-bg);color:var(--warn)}.tag.dec{background:var(--chip);color:var(--ink)}
.princ{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
.princ div{border-top:3px solid var(--accent);padding:10px 2px 0}.princ b{display:block;font-family:var(--display);font-size:15.5px;margin-bottom:4px}
.princ p{margin:0;color:var(--muted);font-size:13.5px}
.qs{display:flex;flex-direction:column;gap:10px}.q{display:grid;grid-template-columns:56px 1fr;gap:4px 12px;border-bottom:1px solid var(--line);padding:0 0 10px}
.q .qn{font-family:var(--display);font-size:18px;color:var(--accent);font-weight:700}.q .qh{font-weight:700}.q .qm{grid-column:2;color:var(--muted);font-size:13px}
.q .qb{grid-column:2}
.stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
.stage{border:1px solid var(--line);border-radius:10px;padding:12px 12px 6px}.stage ol{margin:0;padding-left:18px;font-size:13.5px}
.stage li{margin:3px 0}.stage .id{font-weight:700;margin-right:4px}.pts{color:var(--muted);font-size:12px;margin-left:4px}
.road{display:flex;flex-direction:column;gap:0}.step{display:grid;grid-template-columns:120px 1fr;gap:4px 14px;padding:10px 0;border-bottom:1px solid var(--line)}
.step .k{color:var(--accent);font-weight:700;font-size:13px}.step .t{font-weight:700}.step .t small{color:var(--muted);font-weight:400;margin-left:6px}
.step .d{grid-column:2;font-size:13.5px}.step .g{grid-column:2;font-size:13px;color:var(--muted)}
.filters{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 10px;align-items:center}
.filters button{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:999px;padding:3px 12px;cursor:pointer}
.filters button[aria-pressed="true"]{background:var(--accent);color:var(--panel);border-color:var(--accent)}
.filters button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.filters input{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:3px 10px;min-width:180px}
.filters .lbl{color:var(--muted);font-size:12.5px;margin-right:2px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
a{color:var(--accent)}
@media (max-width:560px){h1{font-size:24px}.q{grid-template-columns:44px 1fr}.step{grid-template-columns:1fr}.step .d,.step .g{grid-column:1}}
"""

JS = """
(function(){var st='all',ct='all',qq='';var rows=[].slice.call(document.querySelectorAll('#items tbody tr'));
function apply(){var n=0;rows.forEach(function(r){var ok=(st==='all'||r.dataset.stage===st)&&(ct==='all'||r.dataset.cat===ct)&&(!qq||r.textContent.indexOf(qq)>=0);r.hidden=!ok;if(ok)n++;});
document.getElementById('cnt').textContent=n+' 項目';}
function grp(id,set){[].forEach.call(document.querySelectorAll('#'+id+' button'),function(b){b.addEventListener('click',function(){
[].forEach.call(document.querySelectorAll('#'+id+' button'),function(x){x.setAttribute('aria-pressed','false');});b.setAttribute('aria-pressed','true');set(b.dataset.v);apply();});});}
grp('fs',function(v){st=v;});grp('fc',function(v){ct=v;});
document.getElementById('fq').addEventListener('input',function(e){qq=e.target.value.trim();apply();});apply();})();
"""


def page():
    n = len(IT)
    start = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td><td class='m'>{e(c)}</td></tr>" for a, b, c in START)
    princ = "".join(f"<div><b>{e(a)}</b><p>{e(b)}</p></div>" for a, b in PRINC)
    qs = "".join(f'<div class="q"><span class="qn">{a}</span><span class="qh">{e(b)}</span><span class="qb">{e(c)}</span><span class="qm">材料: {e(d)}</span></div>' for a, b, c, d in QS)
    road = "".join(f'<div class="step"><span class="k">{e(a)}</span><span class="t">{e(b)}<small>{e(c)}</small></span><span class="d">{e(d)}</span><span class="g">{e(g)}</span></div>' for a, b, c, d, g in DLROAD)
    gates = "".join(f"<li>{e(g)}</li>" for g in GATES)
    seg = "".join(f"<li><b>{e(a)}</b> — {e(b)}</li>" for a, b in SEG)
    pw = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in POWER)
    pr = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in POWER_ROI)
    log = "".join(f"<li><b>{e(a)}</b> {e(b)}</li>" for a, b in LOG)
    fs = '<button data-v="all" aria-pressed="true">すべて</button>' + "".join(f'<button data-v="{s}" aria-pressed="false">第{s}段</button>' for s in (1, 2, 3, 4))
    fc = '<button data-v="all" aria-pressed="true">すべて</button>' + "".join(f'<button data-v="{k}" aria-pressed="false">{k} {e(v)}</button>' for k, v in CATS.items())
    return f"""<title>競馬予想の改善プラン</title><meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=BIZ+UDPGothic:wght@400;700&family=Zen+Kaku+Gothic+New:wght@700&display=swap" rel="stylesheet">
<style>{CSS}</style><main lang="ja">
<header style="display:flex;flex-direction:column;gap:10px">
<h1>競馬予想の改善プラン 第2版 — {n}項目と優先順位</h1>
<div class="meta"><span>2026-11-22 夜</span><span>レビュー: プロの予想家・シニアエンジニア・Fable 5.2</span><span>数字の出所: analysis/plan_review_2026_11_22/</span><span>週ごとの段取り: <a href="https://claude.ai/artifact/MxjmtAfe683a3GQVRexuEU" target="_blank" rel="noopener">改善の実行計画</a></span></div>
<p class="goal"><b>目標:</b> 週末・各競馬場ごとの芝・ダート、各クラスごとの最良の的中率・回収率を上げる予想を行うこと。</p>
<p class="lead">これまでのDL・予想の研究すべてを2人のレビューで洗い直し、改善プランを作りました。そのプランを Fable 5.2 にもう一度レビューさせ、10点を直したのがこの版です。決まりはそのまま守っています(オッズ・人気は予想の入力にしない、土台DLに騎手・当日の馬体重を入れない、凍結は作り直し無しに変えない、回収率は%、結果を見て物差しを替えない)。お金・本番の表示・タスクの登録は、下の「決めてほしいこと」でお聞きします。</p>
</header>

<section><h2>出発点</h2><div class="wrap"><table><thead><tr><th>何</th><th>数字</th><th>出所</th></tr></thead><tbody>{start}</tbody></table></div>
<p class="note">区分の検定は2021〜2024年の年ごと学習の DL(D3)。100レース以上の区分で、並べ替え300〜500回。</p></section>

<section><h2>設計の原則</h2><div class="princ">{princ}</div></section>

<section><h2>決めてほしいこと(Q1〜Q11)</h2><p class="lead">決まるまでは影の記録で進め、本番の表示・お金・タスクは変えません。</p><div class="qs">{qs}</div></section>

<section><h2>段取り</h2><p class="lead">点 = 効果×確からしさ×速さ×(1+期限係数)。期限係数は 11月=1.0・12月=0.5・なし=0。今記録しないと二度と取れないもの(取り返し不可)は点に関係なく第1段に置きます。依存先より前の段には置きません。</p>
<div class="stages">{stage_lists()}</div></section>

<section><h2>DL の道筋 — 安い関門から</h2><p class="lead">大きいモデルを作る前に、その情報源に「市場が知らない分」があるかを1日で確かめ、無ければ止めます。主の物差しは市場条件 ΔLL、副は偽薬50回の95%点です。回収率は記述だけにします。学習は年ごとの前向き(2019〜Y−1年。系列・調教は2014〜Y−1年)です。</p>
<div class="road">{road}</div><h3 style="margin-top:14px">止める関門(各段で先に固定)</h3><ol class="lead">{gates}</ol></section>

<section><h2>区分ごとの「最良」への応え方</h2><ol class="lead">{seg}</ol>
<p class="note">生の区分の成績では、回収率でも対数スコアでも競馬場の差は見えません。意味のある違いが出たのはクラスだけでした(対数スコア p=0.03、的中 p=0.01)。そのため区分は「選ぶ」のではなく、全体へ縮めながら差をつけます。</p></section>

<section><h2>判定に要るレース数</h2><div class="two"><div><h3>対数スコア(市場条件 ΔLL)</h3><div class="wrap"><table><thead><tr><th>本当の効果</th><th>2標準誤差で見分けるのに</th></tr></thead><tbody>{pw}</tbody></table></div>
<p class="note">実測: 部品を足したときの勝ち馬の対数確率の差のばらつきは1Rあたり 0.242(D3−D1、2021〜2024、13,286R)。JRA は年に約3,400R。</p></div>
<div><h3>回収率(±3pt を見分けるのに)</h3><div class="wrap"><table><thead><tr><th>券種</th><th>要るレース数</th></tr></thead><tbody>{pr}</tbody></table></div>
<p class="note">シニアエンジニアのレビューの集計(土台DL、2018〜2022)。12/28 の約300Rでは、どの券種の回収率も、+0.02/R 未満の ΔLL も見分けられません。</p></div></div></section>

<section><h2>全{n}項目</h2>
<div class="filters" id="fs"><span class="lbl">段</span>{fs}</div>
<div class="filters" id="fc"><span class="lbl">分類</span>{fc}</div>
<div class="filters"><label class="lbl" for="fq">検索</label><input id="fq" type="search" placeholder="例: 複勝、新馬、E1"><span class="lbl" id="cnt"></span></div>
<div class="wrap"><table id="items"><thead><tr><th class="n">順</th><th>番号</th><th>段</th><th class="n">点</th><th>内容と根拠</th><th>効・確・速</th><th>期限</th><th>採否の物差し</th><th>依存</th><th>工数/リスク</th></tr></thead>
<tbody>{item_rows()}</tbody></table></div>
<p class="note">効果・確からしさ・速さは1〜3。根拠の記号: P=予想家のレビュー、E=エンジニアのレビュー、F=事実の表、M=この会話での確認、Fable=Fable 5.2 のレビュー。</p></section>

<section><h2>見込み(正直に)</h2><ul class="lead">
<li>第1段・第2段の配線と買い方で、的中率は大きく上がります(BOX4 +8pt など)。回収率は +5〜10pt の見込みです。複勝を中心にすれば 93〜97% の帯です。</li>
<li>100%を超えるには、第3段の独自情報が要ります。市場条件の上乗せを、今の +0.01/R から数倍にする必要があります。+0.02/R の差なら、前向き約590Rで見分けられます。</li>
<li>区分ごとの「最良」は、縮めた推定の表で毎週お見せします。生の成績で区分を選んで買うことはしません。偶然を掴むためです。</li></ul></section>

<section><h2>この版までの経過</h2><ul class="lead">{log}</ul>
<p class="note">レビューの全文: review_pro_handicapper.md・review_senior_engineer.md・review_fable.md。事実の表: FACTS.md。</p></section>
</main><script>{JS}</script>"""


def md():
    L = ["# 改善プラン 第2版(2026-11-22 夜)", "", f"項目 {len(IT)}。点 = 効×確×速×(1+期限係数)。ページ版は out/plan_v2.html。", "", "## 出発点", ""]
    L += [f"- {a}: {b}({c})" for a, b, c in START]
    L += ["", "## 決めてほしいこと", ""] + [f"- **{a} {b}**: {c} 材料: {d}" for a, b, c, d in QS]
    L += ["", "## DL の道筋", ""] + [f"- {a} {b}({c}): {d} → {g}" for a, b, c, d, g in DLROAD] + [f"- {g}" for g in GATES]
    L += ["", "## 区分", ""] + [f"- {a}: {b}" for a, b in SEG]
    L += ["", "## 全項目", "", "| 順 | 番号 | 段 | 点 | 内容 | 根拠 | 効・確・速 | 期限 | 採否の物差し | 依存 | 工数/リスク | 決 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in IT:
        L.append(f"| {r['rank']} | {r['id']} | {r['stage']} | {r['score']:g} | {r['text']}{'(取り返し不可)' if r['irrev'] else ''} | {r['basis']} | {r['eff']}・{r['conf']}・{r['speed']} | {r['deadline']} | {r['metric']} | {'、'.join(r['deps']) or '—'} | {r['cost']}/{r['risk']} | {r['decision']} |")
    return "\n".join(L) + "\n"


(H / "out" / "plan_v2.html").write_text(page(), encoding="utf-8")
(H / "PLAN_v2.md").write_text(md(), encoding="utf-8")
print("ok", len(IT), (H / "out" / "plan_v2.html").stat().st_size)
