"""Render the W5 merge-pair questions as a self-contained static HTML preview.

One page per area: every adjacent-block pair gets an identically scaled inline
SVG (local walk map, the two compared blocks highlighted, POI dots by top
category), the fixed question, the four options and an exporter that downloads
answers in the exact JSONL schema. The page never shows any model score,
grouping or algorithm name. Street-view evidence stays with the existing
annotation server; this page is the geometry/POI layer of the question.
"""

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

import inputs as I

COLOURS = {
    "food_and_drink": "#d62728", "shopping": "#1f77b4", "arts_and_entertainment": "#9467bd",
    "services_and_business": "#ff7f0e", "lodging": "#2ca02c", "health_care": "#8c564b",
    "education": "#e377c2", "community_and_government": "#17becf",
    "travel_and_transportation": "#bcbd22", "sports_and_recreation": "#7f7f7f",
    "lifestyle_services": "#aec7e8", "cultural_and_historic": "#98df8a",
    "geographic_entities": "#c7c7c7",
}
OPTION_LABELS = {
    "merge": "合并推荐（作为同一个连续探索片区）",
    "separate": "分开推荐",
    "both_reasonable": "两种都合理",
    "insufficient_evidence": "证据不足，无法判断",
}


def top_of(category):
    return (category or "").split("/")[0]


def render_page(area, output_dir):
    data = I.area_inputs(area)
    vocabulary = I.read(I.NOMAD_INFERENCE / "vocabulary.json")
    categories = vocabulary["categories"]
    tops = I.top_categories(categories)
    # one shared scale for every question on the page: the whole area extent
    xs = [c for w in data["walks"].values() for walk in w for c in walk["line"].coords]
    minx, maxx = min(x for x, _ in xs), max(x for x, _ in xs)
    miny, maxy = min(y for _, y in xs), max(y for _, y in xs)
    scale = 520.0 / max(maxx - minx, maxy - miny, 1e-9)

    def sx(x):
        return (x - minx) * scale + 20

    def sy(y):
        return 540 - (y - miny) * scale + 20

    payload = json.loads((output_dir / "questions" / f"{area}_questions.json").read_bytes())
    questions = payload["questions"]
    blocks = []
    cards = []
    for index, question in enumerate(questions):
        a, b = question["blocks"]
        walks_svg = []
        for block_id, rows in data["walks"].items():
            colour = "#b82432" if block_id == a else "#1a5fb4" if block_id == b else "#c9c9c9"
            width = 1.6 if block_id in (a, b) else 0.7
            for walk in rows:
                points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in walk["line"].coords)
                walks_svg.append(f'<polyline points="{points}" fill="none" '
                                 f'stroke="{colour}" stroke-width="{width}"/>')
        poi_svg = []
        for block_id in (a, b):
            for row in data["places"].get(block_id, []):
                p = row["point"]
                colour = COLOURS.get(top_of(row["properties"]["category"]), "#999999")
                poi_svg.append(f'<circle cx="{sx(p.x):.1f}" cy="{sy(p.y):.1f}" r="2.4" '
                               f'fill="{colour}" fill-opacity="0.8"/>')
        counts = {}
        for block_id in (a, b):
            counter = defaultdict(int)
            for row in data["places"].get(block_id, []):
                counter[top_of(row["properties"]["category"])] += 1
            counts[block_id] = dict(sorted(counter.items(), key=lambda kv: -kv[1]))
        options = "".join(
            f'<label class="opt"><input type="radio" name="q{index}" value="{key}">'
            f"{OPTION_LABELS[key]}</label>" for key in OPTION_LABELS)
        cards.append(f"""
<section class="card" data-area="{area}" data-blocks="{a}|{b}">
  <h3>Q{index + 1}: {html.escape(area)} · 块 {a} vs 块 {b}</h3>
  <svg viewBox="0 0 580 580" class="map">
    {''.join(walks_svg)}{''.join(poi_svg)}
    <text x="30" y="30" class="tag tag-a">块 {a}（红）</text>
    <text x="30" y="52" class="tag tag-b">块 {b}（蓝）</text>
  </svg>
  <div class="side">
    <p class="question">{html.escape(question["question"])}</p>
    <p class="poi"><b>{a}</b> POI: {html.escape(json.dumps(counts[a], ensure_ascii=False))}</p>
    <p class="poi"><b>{b}</b> POI: {html.escape(json.dumps(counts[b], ensure_ascii=False))}</p>
    {options}
    <label class="opt"><input type="checkbox" name="q{index}-evidence"> 我看到了足够的跨界观察证据</label>
  </div>
</section>""")
    legend = "".join(f'<span><i style="background:{COLOURS[t]}"></i>{t}</span>' for t in tops)
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>W5 合并判断题目 · {area}</title><style>
body{{font-family:-apple-system,'PingFang SC',sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{padding:18px 24px;background:#fff;border-bottom:2px solid #222}}
.card{{display:flex;gap:18px;background:#fff;margin:16px;padding:12px;border-radius:8px;
box-shadow:0 1px 4px rgba(0,0,0,.15)}}
.map{{width:420px;height:420px;background:#fafafa;border:1px solid #ddd}}
.side{{flex:1}} .question{{font-size:15px;font-weight:600}}
.opt{{display:block;margin:6px 0}}
.tag{{font-size:13px;font-weight:600}} .tag-a{{fill:#b82432}} .tag-b{{fill:#1a5fb4}}
.poi{{font-size:12px;word-break:break-all;color:#555}}
#legend{{padding:8px 24px;font-size:12px;background:#fff;border-bottom:1px solid #ddd}}
#legend i{{display:inline-block;width:10px;height:10px;border-radius:5px;margin:0 4px 0 12px}}
button{{margin:16px 24px;padding:10px 18px;font-size:14px}}
.note{{padding:0 24px 12px;font-size:12px;color:#777}}
</style></head><body>
<header><b>{area}</b> · merge_pair_v1 · {len(questions)} 题 ·
<label>标注者 <select id="annotator"><option>001</option><option>002</option></select></label>
<button id="export">导出答案 JSONL</button></header>
<div id="legend">POI 顶类图例:{legend}</div>
<p class="note">每题同一比例尺。页面只显示步行图与 POI，不显示任何算法结果。街景证据请配合现有
streetview 标注服务查看；无法确认跨界证据时勾选「证据不足」。</p>
{''.join(cards)}
<script>
document.getElementById('export').onclick = () => {{
  const rows = [];
  document.querySelectorAll('.card').forEach(card => {{
    const [area, blocks] = [card.dataset.area, card.dataset.blocks.split('|')];
    const index = [...document.querySelectorAll('.card')].indexOf(card);
    const chosen = document.querySelector(`input[name=q${{index}}]:checked`);
    const evidence = document.querySelector(`input[name=q${{index}}-evidence]:checked`);
    rows.push({{area, blocks, annotator: document.getElementById('annotator').value,
      value: chosen ? chosen.value : null,
      sufficient_cross_evidence: !!evidence, question_version: "merge_pair_v1"}});
  }});
  const blob = new Blob([rows.filter(r => r.value).map(r => JSON.stringify(r)).join('\\n') + '\\n'],
    {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = `merge_labels_${{area}}.jsonl`; a.click();
}};
</script></body></html>"""
    path = output_dir / "questions" / f"{area}_questions.html"
    path.write_text(page, encoding="utf-8")
    return path


def main(output):
    output = Path(output) / "w5"
    for area in I.ALL_AREAS:
        print("written", render_page(area, output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    main(args.output)
