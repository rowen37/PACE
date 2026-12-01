"""Check annotation persistence using temporary files; never POST to live data."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import streetview_annotation_server as server
from streetview_common import response_paths
from streetview_evaluate import load_responses


def request(dataset, payload, upstream=None):
    handler = server.Handler.__new__(server.Handler)
    handler.dataset, handler.upstream_port = dataset, upstream
    handler.path = "/api/response"
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    result = []
    handler.reply = lambda status, content, *args: result.append((status, content))
    handler.do_POST()
    assert len(result) == 1
    return result[0]


def main():
    with TemporaryDirectory(prefix="pace_annotation_checks_") as tmp:
        root = Path(tmp)
        (root / "responses").mkdir()
        (root / "manifest.json").write_text(json.dumps({"provider": "demo", "blocks": {"soho": {"b001": []}}}))
        (root / "ratings.json").write_text(json.dumps([{
            "kind": "rating", "question_id": "r1", "area": "soho", "block": "b001", "field": "frontage",
            "question": "probe", "hint": "probe", "options": [{"key": "A"}, {"key": "B"}]}]))
        payload = {"question_id": "r1", "annotator": "001", "value": "A", "elapsed_ms": 1234}
        status, receipt = request(root, payload)
        assert status == 200 and receipt["saved"] == "r1"
        path = root / "responses/001.jsonl"
        before = path.read_bytes()
        assert request(root, payload)[0] == 200
        assert path.read_bytes() == before
        assert request(root, payload | {"value": "B"})[0] == 409
        assert request(root, b"not JSON")[0] == 400
        assert request(root, payload | {"question_id": "unknown"})[0] == 400
        assert path.read_bytes() == before
        # Every repeat question has its own question_id; idempotence is per
        # original request identity, not per block/field.
        items = json.loads((root / "ratings.json").read_text())
        items.append(items[0] | {"question_id": "r2", "repeat_of": "r1"})
        (root / "ratings.json").write_text(json.dumps(items))
        assert request(root, payload | {"question_id": "r2"})[0] == 200
        assert len(path.read_text().splitlines()) == 2
        # Simulate the old server receiving a request and persisting it before
        # the first response is lost. Retrying through the new proxy must not
        # append a second record or overwrite the original answer.
        forwarded = []

        class Upstream:
            def __init__(self, host, port, timeout):
                assert host == "127.0.0.1" and port == 8787

            def request(self, method, route, body, headers):
                row = json.loads(body)
                forwarded.append(row)
                record = row | {"kind": "rating", "area": "soho", "block": "b001", "field": "frontage"}
                with (root / "responses" / f"{row['annotator']}.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")

            def getresponse(self):
                raise OSError("simulated lost acknowledgement")

            def close(self):
                pass

        with patch.object(server.http.client, "HTTPConnection", Upstream):
            row = payload | {"annotator": "002"}
            assert request(root, row, upstream=8787)[0] == 503
            assert request(root, row, upstream=8787)[0] == 200
            assert len(forwarded) == 1
            assert len((root / "responses/002.jsonl").read_text().splitlines()) == 1
            assert request(root, row | {"value": "B"}, upstream=8787)[0] == 409
            assert len(forwarded) == 1
        # Unrelated annotators are never loaded, even if present in a directory.
        (root / "responses/003.jsonl").write_text("not valid JSON, must never be read\n")
        assert [p.stem for p in response_paths(root)] == ["001", "002"]
        assert set(load_responses(root)) == {"001", "002"}
        assert path.read_bytes().startswith(before)
    print("PASS: append-only history, retry idempotence, conflict protection, repeats, lost receipts, 001/002 filter")


if __name__ == "__main__":
    main()
