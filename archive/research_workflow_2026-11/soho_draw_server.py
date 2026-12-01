"""Local server for the SoHo AOI drawing tool.

Serves experiments/soho_draw.html and a small JSON API over the frozen
workflow-benchmark run:

    GET  /               the map UI
    GET  /api/geo        SoHo block polygons, walk lines, walk adjacency
    GET  /api/arms       competitive arms (for the overlay selector)
    GET  /api/groups     one arm's selected partition
    POST /api/save       write the drawing to outputs/soho_draw/
    POST /api/score      score the drawing against all arms (boundary F1)

Run:  .venv/bin/python experiments/soho_draw_server.py --port 8790
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from soho_draw_scoring import (DEFAULT_ARMS, DEFAULT_AREA_DIR, DEFAULT_RUN_DIR,
                               DRAWING_VERSION, arm_stems, load_partition,
                               score_drawing)

OUTPUT_DIR = REPO / "outputs/soho_draw"


class Handler(BaseHTTPRequestHandler):
    args = None

    def log_message(self, fmt, *args_):
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {self.path}", file=sys.stderr)

    # ---- helpers -------------------------------------------------------
    def send_json(self, payload, code=200):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    # ---- routes --------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (REPO / "experiments/soho_draw.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/geo":
            self.send_json(self.geo())
        elif self.path == "/api/arms":
            self.send_json(self.arms())
        elif self.path.startswith("/api/groups"):
            stem = self.query().get("stem", [""])[0]
            partition = load_partition(self.args.run_dir, stem, self.args.area)
            self.send_json({"stem": stem, "layer": partition.get("primary_layer"),
                            "groups": partition["primary_groups"]})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            if self.path == "/api/save":
                drawing = self.read_body()
                path = self.save(drawing)
                self.send_json({"saved": True, "path": str(path)})
            elif self.path == "/api/score":
                drawing = self.read_body()
                self.send_json(self.score(drawing))
            else:
                self.send_json({"error": "not found"}, 404)
        except Exception as error:  # surface tool errors to the UI
            self.send_json({"error": f"{type(error).__name__}: {error}"}, 500)

    def query(self):
        from urllib.parse import parse_qs, urlparse
        return parse_qs(urlparse(self.path).query)

    # ---- payloads ------------------------------------------------------
    def geo(self):
        area_dir = Path(self.args.area_dir)
        blocks = json.loads((area_dir / "blocks.geojson").read_text())["features"]
        walk = json.loads((area_dir / "walk.geojson").read_text())["features"]
        walk_lines = []
        for feature in walk:
            g = feature["geometry"]
            if g["type"] == "LineString":
                walk_lines.append(g["coordinates"])
            elif g["type"] == "MultiLineString":
                walk_lines.extend(g["coordinates"])
        from soho_draw_scoring import load_adjacency
        adjacency = [list(pair) for pair in load_adjacency(self.args.run_dir, self.args.area)]
        return {"area": self.args.area, "blocks": blocks,
                "walk": walk_lines, "adjacency": adjacency}

    def arms(self):
        out = []
        for label, pattern in DEFAULT_ARMS:
            entries = arm_stems(self.args.run_dir, pattern, self.args.area)
            if not entries:
                continue
            partition = load_partition(self.args.run_dir, entries[0][1], self.args.area)
            out.append({"label": label, "pattern": pattern,
                        "stems": [stem for _, stem in entries],
                        "decoder": partition.get("decoder")})
        return out

    def save(self, drawing):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        drawing = {**drawing, "version": DRAWING_VERSION, "area": self.args.area,
                   "drawn_at": drawing.get("drawn_at") or datetime.now(timezone.utc).isoformat()}
        path = OUTPUT_DIR / f"soho_drawing_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        path.write_text(json.dumps(drawing, ensure_ascii=False, indent=2))
        return path

    def score(self, drawing):
        results = score_drawing(drawing, self.args.run_dir, self.args.area)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        report = OUTPUT_DIR / f"scores_{stamp}.md"
        from soho_draw_scoring import markdown_report
        report.write_text(markdown_report(results))
        (OUTPUT_DIR / f"scores_{stamp}.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2))
        rows = []
        ranked = sorted(results["arms"].items(),
                        key=lambda item: -item[1]["mean"]["boundary_f1"])
        for label, payload in ranked:
            m = payload["mean"]
            rows.append({"label": label + ("（均值）" if payload["n_runs"] > 1 else ""),
                         "p": f"{m['boundary_precision']:.3f}", "r": f"{m['boundary_recall']:.3f}",
                         "f1": f"{m['boundary_f1']:.3f}", "iou": f"{m['macro_iou']:.3f}",
                         "cov": f"{m['macro_coverage']:.3f}", "extra": f"{m['macro_extra']:.3f}",
                         "groups": f"{m['n_groups']:.1f}", "largest": f"{m['largest_group_share']:.2f}"})
        for label, row in results["degenerate"].items():
            b, r = row["boundary"], row["regions"]
            rows.append({"label": f"参照：{label}", "degenerate": True,
                         "p": f"{b['precision']:.3f}", "r": f"{b['recall']:.3f}",
                         "f1": f"{b['f1']:.3f}", "iou": f"{r['macro_iou']:.3f}",
                         "cov": f"{r['macro_coverage']:.3f}", "extra": f"{r['macro_extra']:.3f}",
                         "groups": str(row["n_groups"]), "largest": f"{row['largest_group_share']:.2f}"})
        return {"rows": rows, "n_edges": results["n_adjacency_edges"],
                "n_constrained": results["n_constrained_edges"],
                "report": report.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--area-dir", default=str(DEFAULT_AREA_DIR))
    parser.add_argument("--area", default="soho")
    args = parser.parse_args()
    Handler.args = args
    url = f"http://{args.host}:{args.port}"
    print(f"SoHo AOI drawing tool: {url}  (Ctrl-C 停止)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
