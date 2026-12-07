"""Build the static GitHub Pages exhibit from the local SoHo demo."""
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
SITE = DEMO / "site"
SOHO = SITE / "soho"


def main():
    SOHO.mkdir(parents=True, exist_ok=True)
    source = DEMO / "web"
    html = (source / "index.html").read_text()
    html = html.replace('href="/style.css"', 'href="style.css"')
    html = html.replace('src="/app.js"', 'src="app.js"')
    html = html.replace('href="/" aria-label="PACE 首页"', 'href="../" aria-label="PACE 项目首页"')
    html = html.replace('<span>NEW YORK · SOHO</span>', '<span>NEW YORK · SOHO</span><a class="quiet" href="../">项目概览</a>')
    html = html.replace('<div class="photo-heading"><h3>用街景，看看真实街面</h3><span id="photo-counter"></span></div>', '<div class="photo-heading"><h3>街块人工标注</h3><span id="photo-counter" hidden></span></div>')
    html = html.replace('<button class="photo-frame" id="photo-open" aria-label="放大街景"><img id="photo" alt="所选街块的关联街景" loading="lazy"><span class="photo-hint">点击放大</span></button><div class="photo-meta"><span id="photo-meta"></span><div><button id="photo-prev" class="text-button" aria-label="上一张街景">上一张</button><button id="photo-next" class="text-button" aria-label="下一张街景">下一张</button></div></div>', '<button id="photo-open" hidden></button><img id="photo" hidden alt=""><span id="photo-meta" hidden></span><button id="photo-prev" hidden></button><button id="photo-next" hidden></button>')
    html = html.replace('街景与街块关联，具体街道可见性未经逐图核验。', '原始街景图片仅在本地研究环境保存，线上版本展示标注结果。')
    html = html.replace('<dialog id="lightbox">', '<dialog id="lightbox" hidden>')
    (SOHO / "index.html").write_text(html)
    shutil.copyfile(source / "style.css", SOHO / "style.css")
    js = (source / "app.js").read_text()
    js = js.replace("$('photo').src=`/img/${blockId}/${encodeURIComponent(p.file)}`;", "$('photo').removeAttribute('src');")
    js = js.replace("fetch('/api/demo')", "fetch('data.json')")
    js = js.replace("<div><b>${DATA.stats.photos}</b><span>本地关联街景</span></div>", "<div><b>${DATA.stats.pois.toLocaleString()}</b><span>POI 记录</span></div>")
    js = js.replace('所有图片从本地读取。', '街景图片未发布。')
    js = js.replace('请在项目目录运行 .venv/bin/python demo/serve.py。', '请刷新页面，或检查网络连接。')
    (SOHO / "app.js").write_text(js)
    payload = json.loads((ROOT / "outputs/pace_demo/data.json").read_text())
    for block in payload["blocks"]:
        block["photos"] = []
    payload["stats"]["photos"] = 0
    (SOHO / "data.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
