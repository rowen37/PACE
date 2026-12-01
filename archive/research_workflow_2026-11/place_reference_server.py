"""Local map for an unpredicted, personal AOI-reference pilot.

Serve an independently prepared place payload, without loading a model,
candidate boundaries, old annotation labels, or official AOI polygons.
"""
import argparse
import json
import math
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "outputs/hangzhou_zhongshan_reference_v2"
SAVE_DIR = REPO / "data/annotations/place_reference_v1"
VALUES = {"inside", "outside", "uncertain"}


def validate(body, payload):
    if not isinstance(body, dict) or not {"dataset_id", "labels", "comment"} <= set(body) or set(body)-{"dataset_id", "labels", "comment", "shapes"}:
        raise ValueError("Invalid annotation fields")
    if body["dataset_id"] != payload["dataset_id"]:
        raise ValueError("Map version does not match; reload before saving")
    ids = {b["properties"]["unit_id"] for b in payload["units"]}
    if not isinstance(body["labels"], dict) or set(body["labels"]) - ids:
        raise ValueError("Unknown map unit")
    if any(v not in VALUES for v in body["labels"].values()):
        raise ValueError("Invalid annotation value")
    if not isinstance(body["comment"], str) or len(body["comment"]) > 8000:
        raise ValueError("Comment too long or invalid")
    shapes=body.get("shapes", [])
    if not isinstance(shapes,list) or len(shapes)>500:
        raise ValueError("Invalid drawn areas")
    from shapely.geometry import Polygon
    seen=set()
    for item in shapes:
        if not isinstance(item,dict) or set(item)!={"id","value","points"} or not isinstance(item["id"],str) or not 1<=len(item["id"])<=100 or item["id"] in seen:
            raise ValueError("Invalid or duplicate drawn-area ID")
        seen.add(item["id"])
        if item["value"] not in VALUES or not isinstance(item["points"],list) or not 3<=len(item["points"])<=2000:
            raise ValueError("A drawn area needs at least three points")
        if any(not isinstance(p,list) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e7 for v in p) for p in item["points"]):
            raise ValueError("Invalid drawn coordinates")
        polygon=Polygon(item["points"])
        if not polygon.is_valid or polygon.area<=0:
            raise ValueError("圈选线相交或没有面积，请撤回后重画")
    return body


def save(body, payload, root=SAVE_DIR):
    validate(body, payload)
    folder = root / payload["area"] / payload["dataset_id"]
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "_" + uuid4().hex[:8]
    rows = [{"unit_id": k, "value": v} for k, v in sorted(body["labels"].items())]
    document = {**body, "area": payload["area"], "annotator": "001", "version": "place_reference_v2" if "shapes" in body else "place_reference_v1",
                "scope": "personal familiar-place pilot; unlabeled units are unknown, never negatives",
                "saved_at": datetime.now(timezone.utc).isoformat(), "source_manifest": payload["manifest"]}
    if body.get("shapes"):
        from pyproj import Transformer
        from shapely.geometry import Polygon,mapping
        from shapely.ops import transform
        to_ll=Transformer.from_crs(payload["manifest"]["projection"],4326,always_xy=True).transform
        x0,y0=payload["manifest"]["display_origin_m"]
        document["drawn_areas_geojson"]={"type":"FeatureCollection","features":[
            {"type":"Feature","properties":{"shape_id":item["id"],"value":item["value"],"source":"manual_freehand"},
             "geometry":mapping(transform(to_ll,Polygon([(x0+x,y0-y) for x,y in item["points"]])))} for item in body["shapes"]]}
    temporary = folder / f"{stem}.tmp"
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2)+"\n")
    path = folder / f"{stem}.json"
    temporary.replace(path)
    return {"saved": True, "path": str(path), "count": len(rows), "shapes":len(body.get("shapes",[]))}


class Handler(BaseHTTPRequestHandler):
    output = OUTPUT
    payload = None
    save_dir = SAVE_DIR
    lock = threading.Lock()

    def log_message(self, fmt, *args):
        pass

    def send(self, data, kind="application/json; charset=utf-8", code=200):
        body = json.dumps(data, ensure_ascii=False).encode() if isinstance(data, dict) else data
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self.send((self.output / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif parsed.path == "/api/state":
            if parse_qs(parsed.query).get("dataset_id", [""])[0] != self.payload["dataset_id"]:
                self.send({"error": "Wrong map version"}, code=400)
                return
            with self.lock:
                files = sorted((self.save_dir / self.payload["area"] / self.payload["dataset_id"]).glob("*.json"))
                data = json.loads(files[-1].read_text()) if files else None
            self.send({"state": data})
        else:
            self.send({"error": "Not found"}, code=404)

    def do_POST(self):
        if self.path != "/api/save":
            self.send({"error": "Not found"}, code=404)
            return
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Save from this local map only")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_000_000:
                raise ValueError("Invalid body length")
            body = json.loads(self.rfile.read(length))
            with self.lock:
                result = save(body, self.payload, self.save_dir)
            self.send(result)
        except (ValueError, TypeError, KeyError) as error:
            self.send({"error": str(error)}, code=400)
        except OSError as error:
            self.send({"error": f"Save failed: {error}"}, code=500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--save-dir", type=Path, default=SAVE_DIR)
    args = parser.parse_args()
    Handler.output = args.output
    Handler.payload = json.loads((args.output / "map_data.json").read_text())
    Handler.save_dir = args.save_dir
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Familiar-place reference map: http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()
