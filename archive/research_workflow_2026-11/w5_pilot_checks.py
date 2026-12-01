"""Annotation integrity and HTTP smoke checks; all test answers use temp dirs.

Run: .venv/bin/python experiments/w5_pilot_checks.py
"""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

from w5_pilot_html import OUTPUT, build_payload, render
from w5_pilot_server import Handler, load_snapshot, read_payload, rows_from_draft, save_snapshot, validate_snapshot


class W5Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = read_payload(OUTPUT / "soho_pilot20.html")

    def snapshot(self):
        p = self.payload
        answers = {q["id"]: {"value": value, "basis": "familiarity", "comment": "test only"}
                   for q, value in zip(p["questions"], ("merge", "separate", "both_reasonable", "insufficient_evidence"))}
        draft = {"dataset_id": p["dataset_id"], "annotator": "001", "answers": answers,
                 "current": 2, "updated_at": "test"}
        return {"dataset_id": p["dataset_id"], "annotator": "001", "draft": draft,
                "records": rows_from_draft(draft, p, "001")}

    def test_question_reproducibility_and_source_edges(self):
        p = build_payload()
        self.assertEqual(p, self.payload)
        self.assertEqual(len(p["questions"]), 20)
        self.assertEqual(len(set(q["id"] for q in p["questions"])), 20)
        edges = {tuple(sorted(e)) for e in json.loads((Path("data/processed/nyc-street-units-2026-11-18/soho/street_graph.json")).read_text())["edges"]}
        self.assertTrue(all(tuple(q["street_ids"]) in edges for q in p["questions"]))

    def test_images_exist_and_no_broken_template(self):
        p = self.payload
        for q in p["questions"]:
            self.assertEqual(len(q["photos"]), len(set(photo["id"] for photo in q["photos"])))
            for photo in q["photos"]:
                self.assertTrue((OUTPUT / photo["src"]).is_file())
        page = render(p)
        self.assertNotIn("__PAYLOAD__", page)
        self.assertNotIn("{{", page)
        self.assertNotIn('d="M L', page)

    def test_abstentions_preserved_and_unanswered_excluded(self):
        body = self.snapshot()
        rows = validate_snapshot(body, self.payload)
        self.assertEqual([r["value"] for r in rows], ["merge", "separate", "both_reasonable", "insufficient_evidence"])
        self.assertTrue(all("blocks" not in r for r in rows))
        self.assertEqual(len(rows), 4)

    def test_wrong_dataset_pair_and_value_rejected(self):
        for mutation in ("dataset", "pair", "value", "annotator", "unknown_question"):
            body = self.snapshot()
            if mutation == "dataset": body["dataset_id"] = "other"
            if mutation == "pair": body["records"][0]["street_ids"] = ["st9999", "st9998"]
            if mutation == "value": next(iter(body["draft"]["answers"].values()))["value"] = "guess"
            if mutation == "annotator": body["annotator"] = "003"
            if mutation == "unknown_question": body["draft"]["answers"]["fake"] = {"value": "merge"}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_snapshot(body, self.payload)

    def test_save_resume_retract_and_annotator_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            body = self.snapshot()
            result = save_snapshot(body, self.payload, folder)
            rows = [json.loads(line) for line in Path(result["jsonl"]).read_text().splitlines()]
            self.assertEqual(rows, body["records"])
            self.assertEqual(load_snapshot(self.payload, "001", folder)["draft"], body["draft"])
            self.assertIsNone(load_snapshot(self.payload, "002", folder)["draft"])
            first_path = Path(result["path"])
            body["draft"]["answers"] = {}
            body["records"] = []
            save_snapshot(body, self.payload, folder)
            self.assertTrue(first_path.exists())
            self.assertEqual(load_snapshot(self.payload, "001", folder)["records"], [])

    def test_http_page_images_save_load_and_bad_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            class TestHandler(Handler):
                pass
            TestHandler.page = OUTPUT / "soho_pilot20.html"
            TestHandler.payload = self.payload
            TestHandler.save_dir = Path(tmp)
            server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base) as response:
                    self.assertIn("路段属于同一片区吗", response.read().decode())
                photo = self.payload["questions"][0]["photos"][0]["src"].removeprefix("../..")
                with urlopen(base + photo) as response:
                    self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                    self.assertTrue(response.read().startswith(b"\xff\xd8"))
                body = self.snapshot()
                req = Request(base + "/api/save", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                with urlopen(req) as response:
                    self.assertEqual(json.load(response)["count"], 4)
                with urlopen(base + f"/api/state?annotator=001&dataset_id={self.payload['dataset_id']}") as response:
                    self.assertEqual(json.load(response)["records"], body["records"])
                body["dataset_id"] = "wrong"
                req.data = json.dumps(body).encode()
                with self.assertRaises(HTTPError) as error:
                    urlopen(req)
                self.assertEqual(error.exception.code, 400)
                self.assertEqual(len(list(Path(tmp).rglob("*.json"))), 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main(verbosity=2)
