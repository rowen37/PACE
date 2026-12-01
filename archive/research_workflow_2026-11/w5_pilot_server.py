"""Loopback-only W5 annotation server with immutable answer snapshots.

    .venv/bin/python experiments/w5_pilot_server.py --port 8793

HTML works directly as a local file too (browser draft + JSONL export).
This server additionally resumes/saves project-side street labels, isolated
from the old block-pair and streetview rating streams. No model is run.
"""

import argparse
import json
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4

from w5_pilot_html import OUTPUT, REPO, VALUES, VERSION

SAVE_DIR = REPO / "data/annotations/w5_street_aoi_v1"


def read_payload(page):
    match = re.search(r'<script id="payload" type="application/json">(.*?)</script>', page.read_text(), re.S)
    if not match:
        raise ValueError("Page lacks a street question payload; generate it first")
    payload = json.loads(match.group(1))
    if payload["version"] != VERSION:
        raise ValueError("Unsupported question version")
    return payload


def rows_from_draft(draft, payload, annotator):
    """Strict normalization: ambiguous answers stay ambiguous; missing stays missing."""
    questions = {q["id"]: q for q in payload["questions"]}
    if not isinstance(draft, dict) or set(draft) - {"dataset_id", "annotator", "answers", "current", "updated_at"}:
        raise ValueError("Invalid draft")
    if draft.get("dataset_id") != payload["dataset_id"] or draft.get("annotator") != annotator:
        raise ValueError("Draft belongs to another task/annotator")
    current = draft.get("current")
    if type(current) is not int or not 0 <= current < len(questions):
        raise ValueError("Invalid current question")
    answers = draft.get("answers")
    if not isinstance(answers, dict) or set(answers) - set(questions):
        raise ValueError("Unknown question in draft")
    for qid, answer in answers.items():
        if not isinstance(answer, dict) or set(answer) - {"value", "basis", "comment"}:
            raise ValueError(f"Invalid answer {qid}")
        if "value" in answer and answer["value"] not in VALUES:
            raise ValueError(f"Invalid value {qid}")
        if answer.get("basis", "") not in ("", "familiarity", "displayed_evidence", "both"):
            raise ValueError("Invalid evidence basis")
        if not isinstance(answer.get("comment", ""), str) or len(answer.get("comment", "")) > 4000:
            raise ValueError("Comment too long or invalid")
    rows = []
    for qid, q in questions.items():
        answer = answers.get(qid, {})
        if "value" not in answer:
            continue
        rows.append({"area": payload["area"], "street_ids": q["street_ids"], "annotator": annotator,
                     "value": answer["value"], "question_version": VERSION,
                     "dataset_id": payload["dataset_id"], "question_id": qid,
                     "basis": answer.get("basis") or None, "comment": answer.get("comment", "").strip() or None})
    return rows


def validate_snapshot(body, payload):
    if not isinstance(body, dict) or set(body) != {"dataset_id", "annotator", "records", "draft"}:
        raise ValueError("Invalid snapshot fields")
    if body["dataset_id"] != payload["dataset_id"]:
        raise ValueError("Question set changed; reload the page before saving")
    if body["annotator"] not in ("001", "002"):
        raise ValueError("Unknown annotator")
    rows = rows_from_draft(body["draft"], payload, body["annotator"])
    if rows != body["records"]:
        raise ValueError("Records do not match the draft / original street pairs")
    return rows


def save_snapshot(body, payload, save_dir=SAVE_DIR):
    rows = validate_snapshot(body, payload)
    folder = save_dir / payload["dataset_id"] / body["annotator"]
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    stem = f"{stamp}_{uuid4().hex[:8]}"
    snapshot = {**body, "saved_at": datetime.now(timezone.utc).isoformat()}
    # Commit JSON last: state loading only sees complete snapshots. Previous
    # versions remain available for recovery, including retracted answers.
    jsonl_path = folder / f"{stem}.jsonl"
    jsonl_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    temp = folder / f"{stem}.tmp"
    temp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2))
    path = folder / f"{stem}.json"
    temp.replace(path)
    return {"saved": True, "count": len(rows), "path": str(path), "jsonl": str(jsonl_path)}


def load_snapshot(payload, annotator, save_dir=SAVE_DIR):
    if annotator not in ("001", "002"):
        raise ValueError("Unknown annotator")
    files = sorted((save_dir / payload["dataset_id"] / annotator).glob("*.json"))
    if not files:
        return {"draft": None, "records": []}
    snapshot = json.loads(files[-1].read_text())
    body = {k: snapshot[k] for k in ("dataset_id", "annotator", "records", "draft")}
    validate_snapshot(body, payload)
    return {"draft": snapshot["draft"], "records": snapshot["records"]}


class Handler(BaseHTTPRequestHandler):
    page = None
    payload = None
    save_dir = SAVE_DIR
    lock = threading.Lock()

    def log_message(self, fmt, *args):
        pass

    def send(self, data, content_type="application/json; charset=utf-8", status=200):
        body = json.dumps(data, ensure_ascii=False).encode() if isinstance(data, dict) else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", f"/outputs/w5_pilot/{self.page.name}", f"/{self.page.name}"):
            self.send(self.page.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            try:
                query = parse_qs(parsed.query)
                if query.get("dataset_id", [""])[0] != self.payload["dataset_id"]:
                    raise ValueError("Wrong question set")
                with self.lock:
                    state = load_snapshot(self.payload, query.get("annotator", [""])[0], self.save_dir)
                self.send(state)
            except ValueError as error:
                self.send({"error": str(error)}, status=400)
        elif path.startswith("/data/annotations/nyc_streetview_v1/images/"):
            image = (REPO / path.lstrip("/")).resolve()
            image_root = (REPO / "data/annotations/nyc_streetview_v1/images").resolve()
            if image.is_relative_to(image_root) and image.suffix == ".jpg" and image.is_file():
                self.send(image.read_bytes(), "image/jpeg")
            else:
                self.send({"error": "Image not found"}, status=404)
        else:
            self.send({"error": "Not found"}, status=404)

    def do_POST(self):
        if self.path != "/api/save":
            self.send({"error": "Not found"}, status=404)
            return
        try:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise ValueError("Save must come from this local page")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2_000_000:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(length))
            with self.lock:
                result = save_snapshot(body, self.payload, self.save_dir)
            self.send(result)
        except (ValueError, TypeError, KeyError) as error:
            self.send({"error": str(error)}, status=400)
        except OSError as error:
            self.send({"error": f"Disk save failed: {error}"}, status=500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--page", type=Path, default=OUTPUT / "soho_pilot20.html")
    parser.add_argument("--save-dir", type=Path, default=SAVE_DIR)
    args = parser.parse_args()
    Handler.page = args.page.resolve()
    Handler.payload = read_payload(Handler.page)
    Handler.save_dir = args.save_dir
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"W5 street annotation: http://127.0.0.1:{args.port}/  ({Handler.payload['dataset_id']})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
