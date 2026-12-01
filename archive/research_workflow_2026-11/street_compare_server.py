"""Side-by-side map viewer: statistical street W1-P vs GAT street partitions.

    GET /                     the comparison UI
    GET /api/area?area=&seed= streets with both methods' group ids,
                              block polygons for context, group counts

Serves the latest outputs/street_cl_baseline_* (statistical) and the
latest outputs/street_gat_* (GAT, per seed), over street geometry from
data/processed/nyc-street-units-2026-11-18.

Run:  .venv/bin/python experiments/street_compare_server.py --port 8792
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
BLOCKS = REPO / "data/processed/nyc-2026-11-09-block-inputs"
AREAS = ("soho", "nomad", "hudson_yards", "flushing")
SEEDS = (13, 29, 53)


def latest(pattern):
    return sorted(p for p in (REPO / "outputs").glob(pattern) if p.is_dir())[-1]


def payload(area, seed):
    streets = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
    stat = json.loads((latest("street_cl_baseline_*") / f"{area}_cut.json").read_text())
    gat = json.loads((latest("street_gat_*") / f"{area}_cut_seed{seed}.json").read_text())
    stat_groups = {street: i for i, group in enumerate(stat["groups"]) for street in group}
    gat_groups = {street: i for i, group in enumerate(gat["groups"]) for street in group}
    rows = []
    for feature in streets:
        props = feature["properties"]
        rows.append({"street_id": props["street_id"], "name": props["name"],
                     "n_poi": props["n_poi"],
                     "stat_group": stat_groups.get(props["street_id"]),
                     "gat_group": gat_groups.get(props["street_id"]),
                     "coords": feature["geometry"]["coordinates"]})
    blocks = json.loads((BLOCKS / area / "blocks.geojson").read_text())["features"]
    return {"area": area, "seed": seed, "streets": rows,
            "n_groups_stat": len(stat["groups"]), "n_groups_gat": len(gat["groups"]),
            "blocks": [{"block_id": f["properties"]["block_id"],
                        "coords": f["geometry"]["coordinates"][0]} for f in blocks]}


class Handler(BaseHTTPRequestHandler):
    args = None

    def log_message(self, fmt, *args_):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (REPO / "experiments/street_compare.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if self.path.startswith("/api/area"):
            from urllib.parse import parse_qs, urlparse
            query = parse_qs(urlparse(self.path).query)
            area = query.get("area", ["soho"])[0]
            seed = int(query.get("seed", ["13"])[0])
            body = json.dumps(payload(area, seed), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8792)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    Handler.args = args
    print(f"统计 vs GAT 街道分区对比: http://{args.host}:{args.port}  (Ctrl-C 停止)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
