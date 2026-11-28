# -*- coding: utf-8 -*-
"""本番レポート(Rc5xmssPahSQV7qBQajE89)に、予想モデル変更前のスナップショット
(5モデルの内訳サマリー + 3連複印◎/〇/▲の実測的中率・回収率)を新規セクションとして追加する
(2026-09-25、ユーザー依頼: モデル変更前の記録。9/27追加に伴いadd_model_snapshot_20260926.pyから
SRC/OUTのパスのみ変更して再適用、内容は同一の恒久ベースライン記録)。
"""
import pathlib

SRC = pathlib.Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------\904b9395-7511-4618-878e-3d211a238f9f\scratchpad\jra_report_20260927_step1_boxout.html")
OUT = pathlib.Path(r"C:\Users\yuyou\AppData\Local\Temp\claude\c--Users-yuyou-Desktop--------\904b9395-7511-4618-878e-3d211a238f9f\scratchpad\jra_report_20260927_step2_snapshot.html")

html = SRC.read_text(encoding="utf-8")
print(f"source html: {len(html)} chars")

# --- 1) jumpnavにリンク追加 ---
nav_marker = '<span class="jumpnav-label">JUMP</span><a href="#" id="jump-nearest-race"'
assert html.count(nav_marker) == 1
nav_new = '<span class="jumpnav-label">JUMP</span><a href="#sec-model-snapshot">モデルSS(9/25)</a><a href="#" id="jump-nearest-race"'
html = html.replace(nav_marker, nav_new, 1)
print("jumpnavリンク追加OK")

# --- 2) </header>の直後、fetch-board-sectionの直前に新規セクションを挿入 ---
section_marker = '</header>\n\n  \n    <section class="fetch-board-section" id="sec-fetch-board">'
assert html.count(section_marker) == 1

new_section = '''</header>


    <section class="box-section" id="sec-model-snapshot">
      <h2 class="box-head">予想モデル スナップショット(2026-09-25記録・変更前ベースライン)</h2>
      <p class="box-lede">
        予想モデルの変更を検討するにあたり、変更直前時点でのモデル内容と3連複印(&#9678;/&#12295;/&#9650;)の
        実測成績を記録したものです(変更後との比較用のベースライン)。各モデルの重み内訳の全項目は
        上部「予想ロジックの内訳」(通常戦・4頭BOX・3頭BOX・新馬戦・未勝利戦の各<code>&lt;details&gt;</code>)を
        参照してください。
      </p>
      <div class="box-table-wrap">
        <table class="box-table">
          <thead><tr><th>モデル</th><th>採用パターン</th><th>上位シグナル(重み)</th></tr></thead>
          <tbody>
            <tr><td class="bt-name">通常戦(5頭BOX)</td><td>pattern83</td><td>母父適性20.7%・種牡馬適性18.9%・距離適性13.7%</td></tr>
            <tr><td class="bt-name">予想4頭BOX</td><td>pattern19</td><td>脚質&times;展開24.3%・コース適性18.9%・スピード指数16.8%</td></tr>
            <tr><td class="bt-name">予想3頭BOX</td><td>pattern95</td><td>種牡馬適性24.7%・近走成績(クラス補正)14.7%・枠順バイアス11.6%</td></tr>
            <tr><td class="bt-name">新馬戦</td><td>pattern91</td><td>騎手・厩舎89.4%・厩舎コメント評価8.2%・調教評価1.8%</td></tr>
            <tr><td class="bt-name">未勝利戦</td><td>pattern7</td><td>スピード指数32.4%・近走成績(クラス補正)14.7%・調教評価11.8%</td></tr>
          </tbody>
        </table>
      </div>
      <p class="box-lede" style="margin-top:18px;">
        3連複印(&#9678;+&#12295;&times;&#9650;、通常戦62レース中35レースが購入対象)の実測集計:
      </p>
      <div class="formation-card-grid">
        <div class="formation-card">
          <div class="formation-card-label">購入・的中</div>
          <div class="formation-card-cols">35/62レースで購入対象・うち的中5レース</div>
          <div class="formation-card-stats"><span class="formation-card-rate">14.3%</span><span class="formation-card-sub">的中率</span></div>
        </div>
        <div class="formation-card">
          <div class="formation-card-label">投資・払戻</div>
          <div class="formation-card-cols">総投資&yen;90,300 / 総払戻&yen;42,720</div>
          <div class="formation-card-stats"><span class="formation-card-rate">47.3%</span><span class="formation-card-sub">回収率</span></div>
        </div>
      </div>
      <p class="method-note" style="margin-top:14px;">
        集計対象は下部「今週の3連複フォーメーション予想印サマリー」の62レース(2026-09-12・13・19・20・21・22
        開催の通常戦)。軸(&#9678;+&#12295;)から2頭・相手(&#9650;)から1頭の総当たり(&#9678;同士・&#9678;&times;&#12295;の組は購入対象、
        &#12295;同士の組のみ対象外、条件の詳細は上部「3連複印(&#9678;/&#12295;/&#9650;)について」参照)で、
        1点100円換算・実際の3連複払戻データ(data/payouts)から算出した実測値です。<b>的中数が5レースと
        非常に少なく、統計的な信頼区間は確認していません(参考値)</b>。このモデル・この印定義での
        成績として、モデル変更後との比較用に記録しています。
      </p>
    </section>


    <section class="fetch-board-section" id="sec-fetch-board">'''

html = html.replace(section_marker, new_section, 1)
print("スナップショットセクション挿入OK")

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({len(html)} chars)")
