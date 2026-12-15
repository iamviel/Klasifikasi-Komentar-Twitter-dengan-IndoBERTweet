"""Uji kontrak input, kesesuaian preprocessing, serta inferensi checkpoint asli."""
import ast
import csv
import json
import math
import os
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request
from pathlib import Path

from app import DEFAULT_PROJECT, LABELS, EmotionEngine, build_server, clean_text, read_json, same_dashboard

BASE_URL = os.environ.get("WEB_EMOSI_TEST_URL")
server = None


def setUpModule():
    global BASE_URL, server
    if BASE_URL is None:
        server = build_server(port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        BASE_URL = f"http://127.0.0.1:{server.server_port}"


def tearDownModule():
    if server is not None:
        server.shutdown()
        server.server_close()

def request(path, value=None, raw=None, headers=None):
    content = raw if raw is not None else (json.dumps(value).encode() if value is not None else None)
    req = urllib.request.Request(BASE_URL + path, content, headers=headers or ({"Content-Type": "application/json"} if content is not None else {}))
    try:
        response = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as error:
        response = error
    return response.status, json.loads(response.read())


class AppTests(unittest.TestCase):
    def test_preprocessing_matches_notebook(self):
        notebook = json.loads((DEFAULT_PROJECT / "02_preparation/01_preprocessing.ipynb").read_text(encoding="utf-8"))
        definitions = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef) and node.name in {"strip_symbols", "normalize_word_punctuation", "clean_text"}:
                    definitions.append(node)
                elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"URL_RE", "MENTION_RE", "HASHTAG_RE", "SPACES_RE", "EMOTICON_RE"} for t in node.targets):
                    definitions.append(node)
        import re, unicodedata
        scope = {"re": re, "unicodedata": unicodedata}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "notebook_preprocessing", "exec"), scope)
        samples = ["@akun Aku SENANG bgt!!! https://contoh.test #bahagia 😄", "takuuuut bgt :) besok 2026!!!", "hello-world, don't stop!", "\nAku\r\ncinta kamu <3", "😂😂😂", "#rapat jam 9.30 di ruang-2", "éè—中文abc…"]
        for text in samples:
            self.assertEqual(clean_text(text), scope["clean_text"](text, {}))

    def test_mismatched_split_manifest_is_rejected(self):
        manifest_path = DEFAULT_PROJECT / "01_dataset/split/manifest.json"

        def altered_manifest(path):
            data = read_json(path)
            if path == manifest_path:
                data["clean_sha256"] = "0" * 64
            return data

        with patch("app.read_json", side_effect=altered_manifest):
            with self.assertRaisesRegex(ValueError, "Identitas checkpoint"):
                EmotionEngine(DEFAULT_PROJECT)

    def test_reuse_only_same_project(self):
        metadata = EmotionEngine(DEFAULT_PROJECT).metadata()
        self.assertTrue(same_dashboard(metadata, DEFAULT_PROJECT))
        self.assertFalse(same_dashboard(metadata, DEFAULT_PROJECT.parent / "other"))
        metadata.pop("project_id")
        self.assertFalse(same_dashboard(metadata, DEFAULT_PROJECT))

    def test_status_and_evaluation(self):
        status, data = request("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(data["experiment"], "E12")
        self.assertEqual(data["seed"], 42)
        self.assertEqual(data["checkpoint_epoch"], 8)
        status, data = request("/api/evaluation")
        self.assertEqual(status, 200)
        self.assertEqual(len(data["experiments"]), 12)
        self.assertEqual(sum(data["split_rows"].values()), 6996)
        self.assertAlmostEqual(data["validation"]["macro_f1"], 0.8128143311098418)
        self.assertAlmostEqual(data["test"]["macro_f1"], 0.7852637931299934)
        self.assertAlmostEqual(data["class_report"]["Neutral"]["f1-score"], 0.7297297297297297)
        self.assertEqual(data["grid_seed"], 42)
        self.assertTrue(all(row["smote_macro_f1"] for row in data["experiments"]))

    def test_invalid_inputs(self):
        for value in [{"text": ""}, {"text": "   "}, {"text": "😂 https://example.test @akun"}, {"text": 5}, {"text": None}, [], {"text": "a" * 4001}]:
            status, data = request("/api/predict", value)
            self.assertEqual(status, 400)
            self.assertTrue(data["error"])

    def test_request_formats(self):
        self.assertEqual(request("/api/predict", raw=b"{broken", headers={"Content-Type":"application/json"})[0], 400)
        self.assertEqual(request("/api/predict", raw=b"text", headers={"Content-Type":"text/plain"})[0], 415)
        self.assertEqual(request("/api/predict", raw=b"x" * 32769, headers={"Content-Type":"application/json"})[0], 413)
        self.assertEqual(request("/api/predict", {"text":"halo"}, headers={"Content-Type":"application/json", "Origin":"https://example.test"})[0], 403)
        self.assertEqual(request("/unknown")[0], 404)

    def test_actual_checkpoint_predictions(self):
        with (DEFAULT_PROJECT / "01_dataset/split/test_original.csv").open(encoding="utf-8-sig", newline="") as stream:
            tweets = {row["row_id"]: row["Tweet"] for row in csv.DictReader(stream)}
        with (DEFAULT_PROJECT / "05_evaluation/outputs/run_01/original/test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["row_id"] in ['5315', '1553', '1021', '2842', '5619', '5695']]
        self.assertEqual(len(rows), 6)
        texts = [tweets[row["row_id"]] for row in rows]
        status, batch = request("/api/predict-batch", {"texts": texts})
        self.assertEqual(status, 200)
        for row, text, batched in zip(rows, texts, batch["results"], strict=True):
            status, data = request("/api/predict", {"text": text})
            self.assertEqual(status, 200)
            self.assertEqual(data["label"], row["prediction"])
            self.assertEqual(batched["label"], data["label"])
            self.assertAlmostEqual(batched["score"], data["score"], places=4)
            self.assertEqual({s["label"] for s in data["scores"]}, set(LABELS))
            self.assertTrue(math.isclose(sum(s["score"] for s in data["scores"]), 1, abs_tol=1e-6))
            self.assertTrue(0 <= data["normalized_entropy"] <= 1)

    def test_batch_keeps_indices_and_skips_invalid(self):
        text = "aku senang sekali"
        status, data = request("/api/predict-batch", {"texts": [text, "", "😂 @akun", text, "a" * 4001]})
        self.assertEqual(status, 200)
        rows = data["results"]
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["label"], rows[3]["label"])
        self.assertTrue(all(rows[i]["error"] for i in [1, 2, 4]))
        for texts in ([], [text] * 33, "teks", None):
            self.assertEqual(request("/api/predict-batch", {"texts": texts})[0], 400)

    def test_file_formats_and_numbering(self):
        headers = {"Content-Type": "application/octet-stream"}
        raw = 'id;Tweet;Label\r\n001;"halo, ""teman""\r\nsemua";Joy\r\n002;;Neutral'
        status, data = request("/api/import?format=csv", raw=raw.encode("utf-8-sig"), headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(data["columns"], ["id", "Tweet", "Label"])
        self.assertEqual(data["records"], [{"line": 2, "values": ["001", 'halo, "teman"\r\nsemua', "Joy"]},
                                           {"line": 4, "values": ["002", "", "Neutral"]}])
        status, data = request("/api/import?format=tsv&header=0", raw="a\tb\r\na\tb".encode("utf-16"), headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(data["columns"], ["Kolom 1", "Kolom 2"])
        self.assertEqual([r["line"] for r in data["records"]], [1, 2])
        status, data = request("/api/import?format=txt", raw=b"halo\r\n\r\nhalo", headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual([r["line"] for r in data["records"]], [1, 3])
        self.assertEqual(request("/api/import?format=csv&delimiter=comma", raw=b'a,b\n1,2,3', headers=headers)[0], 400)
        self.assertEqual(request("/api/import?format=csv", raw=b'Tweet\n', headers=headers)[0], 400)

    def test_comments_only_upload(self):
        headers = {"Content-Type": "application/octet-stream"}
        for kind, raw, expected in [
            ("csv", 'komentar\r\n"Hari ini, aku senang. Akhirnya lulus!"\r\n"Ini\r\nsatu komentar"', ["Hari ini, aku senang. Akhirnya lulus!", "Ini\r\nsatu komentar"]),
            ("csv", "Komentar pertama. Masih satu komentar!\nBerikutnya", ["Komentar pertama. Masih satu komentar!", "Berikutnya"]),
            ("tsv", "komentar\nSatu. Dua!\nTiga", ["Satu. Dua!", "Tiga"]),
            ("txt", "Satu. Dua!\n\nTiga", ["Satu. Dua!", "Tiga"]),
        ]:
            with self.subTest(kind=kind, raw=raw):
                status, data = request(f"/api/import?format={kind}&mode=comments", raw=raw.encode("utf-8-sig"), headers=headers)
                self.assertEqual(status, 200)
                self.assertEqual(data["columns"], ["Komentar"])
                self.assertEqual([r["values"][0] for r in data["records"]], expected)
        for kind, raw in [("csv", b"Tweet,Label\nHalo,Joy"), ("tsv", b"Komentar\tLabel\nHalo\tJoy"), ("csv", b"komentar\n")]:
            self.assertEqual(request(f"/api/import?format={kind}&mode=comments", raw=raw, headers=headers)[0], 400)

    def test_truncation_and_determinism(self):
        text = "saya merasa senang hari ini " * 60
        status, a = request("/api/predict", {"text": text})
        status_b, b = request("/api/predict", {"text": text})
        self.assertEqual(status, 200)
        self.assertEqual(status_b, 200)
        self.assertTrue(a["truncated"])
        self.assertEqual(a["used_tokens"], 96)
        self.assertEqual(a["label"], b["label"])
        self.assertAlmostEqual(a["score"], b["score"], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
