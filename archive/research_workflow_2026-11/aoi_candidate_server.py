"""Serve frozen SoHo AOI candidates and optional, separate human reviews.

Run: .venv/bin/python experiments/aoi_candidate_server.py --port 8794
No edits to the candidate bank or model happen when a review is saved.
"""
import argparse
import json
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from aoi_candidate_preview import OUTPUT, REPO

SAVE_DIR = REPO / "data/annotations/soho_aoi_candidate_reviews_v1"
VALUES = {"fits", "too_large", "too_small", "not_coherent", "uncertain"}


def validate(body, payload):
    if not isinstance(body, dict) or set(body) != {"run_id", "reviewer", "reviews"}:
        raise ValueError("Invalid review snapshot")
    if body["run_id"] != payload["run_id"] or body["reviewer"] != "001":
        raise ValueError("Wrong candidate version or reviewer")
    candidates = {c["id"]: c for c in payload["candidates"]}
    reviews = body["reviews"]
    if not isinstance(reviews, dict) or set(reviews) - set(candidates):
        raise ValueError("Unknown candidate")
    records = []
    for key, row in reviews.items():
        if not isinstance(row, dict) or set(row) - {"value", "comment", "updated_at"}:
            raise ValueError("Invalid review fields")
        if "value" in row and row["value"] not in VALUES:
            raise ValueError("Invalid review answer")
        if not isinstance(row.get("comment", ""), str) or len(row.get("comment", "")) > 4000:
            raise ValueError("Invalid comment")
        if "updated_at" in row and not isinstance(row["updated_at"], str):
            raise ValueError("Invalid timestamp")
        if "value" in row:
            records.append({"run_id": payload["run_id"], "candidate_id": key,
                            "blocks": candidates[key]["blocks"], "reviewer": "001", **row})
    return records


def save_review(body, payload, save_dir=SAVE_DIR):
    records = validate(body, payload)
    folder = save_dir / payload["run_id"] / "001"
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "_" + uuid4().hex[:8]
    jsonl_tmp = folder / f"{stem}.jsonl.tmp"
    jsonl_tmp.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    jsonl_tmp.replace(folder / f"{stem}.jsonl")
    temp = folder / f"{stem}.json.tmp"
    temp.write_text(json.dumps({**body, "saved_at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2))
    path = folder / f"{stem}.json"
    temp.replace(path)
    return {"saved": True, "count": len(records), "path": str(path)}


def load_review(payload, save_dir=SAVE_DIR):
    files = sorted((save_dir / payload["run_id"] / "001").glob("*.json"))
    if not files:
        return {"reviews": None}
    data = json.loads(files[-1].read_text())
    body = {k: data[k] for k in ("run_id", "reviewer", "reviews")}
    validate(body, payload)
    return {"reviews": body["reviews"]}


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
        elif parsed.path == "/candidates.geojson":
            self.send((self.output / "candidates.geojson").read_bytes(), "application/geo+json")
        elif parsed.path == "/api/reviews":
            try:
                if parse_qs(parsed.query).get("run_id", [""])[0] != self.payload["run_id"]:
                    raise ValueError("Wrong candidate version")
                with self.lock:
                    data = load_review(self.payload, self.save_dir)
                self.send(data)
            except ValueError as error:
                self.send({"error": str(error)}, code=400)
        else:
            self.send({"error": "Not found"}, code=404)

    def do_POST(self):
        if self.path != "/api/reviews":
            self.send({"error": "Not found"}, code=404)
            return
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Save from this local page only")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length < 2_000_000:
                raise ValueError("Invalid request length")
            body = json.loads(self.rfile.read(length))
            with self.lock:
                result = save_review(body, self.payload, self.save_dir)
            self.send(result)
        except (ValueError, TypeError, KeyError) as error:
            self.send({"error": str(error)}, code=400)
        except OSError as error:
            self.send({"error": f"Save failed: {error}"}, code=500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8794)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--save-dir", type=Path, default=SAVE_DIR)
    args = parser.parse_args()
    Handler.output = args.output
    Handler.payload = json.loads((args.output / "preview_data.json").read_text())
    Handler.save_dir = args.save_dir
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"SoHo AOI candidates: http://127.0.0.1:{args.port}/ ({Handler.payload['run_id']})", flush=True)
    server.serve_forever()
