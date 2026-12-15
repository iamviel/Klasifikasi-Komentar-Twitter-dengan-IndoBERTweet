"""Web lokal untuk inferensi checkpoint IndoBERTweet hasil tuning.

Jalankan memakai interpreter venv proyek. Tidak melatih ulang atau menulis
apa pun ke folder eksperimen. Seluruh model dibaca dari penyimpanan lokal.
"""
from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import json
import math
import os
import re
import socket
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from functools import cached_property
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

if __package__:
    from .import_comments import MAX_FILE_BYTES, MAX_ROWS, parse_file
else:
    from import_comments import MAX_FILE_BYTES, MAX_ROWS, parse_file

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

APP_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT = APP_DIR.parent
LABELS = ["Anger", "Fear", "Joy", "Love", "Neutral", "Sad"]
NAMES = {"Anger": "Marah", "Fear": "Takut", "Joy": "Senang", "Love": "Cinta", "Neutral": "Netral", "Sad": "Sedih"}
MAX_CHARS = 4000
MAX_BATCH = 32
INFERENCE_SEED = 42
DASHBOARD_VERSION = 5
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
SPACES_RE = re.compile(r"\s+")
EMOTICON_RE = re.compile(r"(:-?\)+|:-?\(+|;-?\)+|:-?D+|xD+|XD+|:'\)+|:'\(+|:\|+|:/+|<3+)", re.IGNORECASE)


def strip_symbols(text):
    chars = []
    for ch in str(text):
        category = unicodedata.category(ch)
        chars.append(" " if category.startswith(("So", "Sk", "Cs", "Co", "Cf")) else ch)
    return "".join(chars)


def normalize_word_punctuation(word, slang_map):
    prefix, suffix, core = "", "", word
    while core and core[0] in ".,!?'\"":
        prefix += core[0]
        core = core[1:]
    while core and core[-1] in ".,!?'\"":
        suffix = core[-1] + suffix
        core = core[:-1]
    return prefix + slang_map.get(core, core) + suffix


def clean_text(text, slang_map=None):
    """Sama dengan 01_preprocessing.ipynb saat USE_SLANG_DICTIONARY=False."""
    text = str(text).lower().replace("\n", " ").replace("\r", " ")
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = EMOTICON_RE.sub(" ", text)
    text = strip_symbols(text)
    text = re.sub(r"[^0-9a-zA-Z\s.,!?'-]", " ", text)
    text = SPACES_RE.sub(" ", text).strip(" .,!?'\"")
    words = [normalize_word_punctuation(word, slang_map or {}) for word in text.split()]
    return SPACES_RE.sub(" ", " ".join(words)).strip()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def project_id(project):
    # Bedakan dua server lokal tanpa menampilkan alamat folder pengguna di browser.
    path = os.path.normcase(str(Path(project).resolve()))
    return hashlib.sha256(path.encode("utf-8")).hexdigest()


def same_dashboard(metadata, project):
    return (metadata.get("project_id") == project_id(project)
            and metadata.get("dashboard_version") == DASHBOARD_VERSION
            and metadata.get("seed") == INFERENCE_SEED
            and metadata.get("device") == "cpu")


class EmotionEngine:
    def __init__(self, project, device="cpu"):
        self.project = Path(project).resolve()
        self.plan = read_json(self.project / "03_original/config.json")
        suite = self.plan["suite"]
        outputs = self.project / "03_original/outputs"
        self.evaluasi = self.project / "05_evaluation/outputs/run_01/original"
        self.grid = read_json(self.evaluasi / "selection_before_test.json")
        self.storage_id = self.grid.get("storage_experiment_id", self.grid["experiment_id"])
        if suite != "indobertweet_original_sweep":
            raise ValueError("Aplikasi ini membutuhkan rangkaian data original.")
        tag = "run_01"
        self.result = read_json(outputs / self.grid["experiment_id"] / tag / "results.json")
        self.config = self.result["config"]
        self.audit = self.result["audit"]
        manifest = read_json(self.project / "01_dataset/split/manifest.json")
        if (self.config["train_seed"] != INFERENCE_SEED or self.config["experiment_id"] != self.storage_id
                or self.config["run_tag"] != tag or self.config["selection_metric"] != "validation_macro_f1"
                or self.audit["source_sha256"] != manifest["clean_sha256"]
                or self.audit["source_sha256"] != self.grid["audit"]["source_sha256"]
                or self.audit["split_hashes"] != manifest["split_hashes"]
                or self.audit["split_hashes"] != self.grid["audit"]["split_hashes"]
                or self.result["validation"]["macro_f1"] != self.grid["validation"]["macro_f1"]):
            raise ValueError("Identitas checkpoint, data, atau hasil validasi berbeda dari eksperimen terpilih.")
        self.model_dir = self.project / "06_model/Original" / self.grid["experiment_id"] / tag
        self.hashes = read_json(self.model_dir / "hashes.json")
        for name in ("config.json", "model.safetensors", "tokenizer_config.json"):
            if not (self.model_dir / name).is_file():
                raise FileNotFoundError(f"Berkas model belum lengkap: {self.model_dir / name}")
        self.max_length = int(self.config["max_length"])
        self.device_request = device
        self.device = None
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.lock = threading.Lock()

    def metadata(self):
        return {
            "model": "IndoBERTweet", "dashboard_version": DASHBOARD_VERSION,
            "project_id": project_id(self.project),
            "experiment": self.config["experiment_id"], "run_tag": self.config["run_tag"],
            "storage_experiment": self.storage_id, "loaded": self.model is not None,
            "device": str(self.device or self.device_request), "max_tokens": self.max_length,
            "learning_rate": self.config["learning_rate"], "epoch_budget": self.config["epochs"],
            "checkpoint_epoch": int(self.result["best_epoch"]), "labels": LABELS, "seed": self.config["train_seed"],
            "limits": {"rows": MAX_ROWS, "characters": MAX_CHARS, "batch": MAX_BATCH, "file_bytes": MAX_FILE_BYTES},
            "preprocessing": "basic_cleaning_keep_slang",
        }

    @cached_property
    def test_evaluation(self):
        from sklearn.metrics import classification_report
        with (self.evaluasi / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != self.audit["rows"]["test_original"] or len({row["row_id"] for row in rows}) != len(rows):
            raise ValueError("Baris prediksi uji tidak sesuai dengan audit eksperimen.")
        predicted = [row["prediction"] for row in rows]
        actual = [row["Label"] for row in rows]
        report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
        macro = report["macro avg"]
        metrics = {"experiment_id": self.config["experiment_id"], "storage_experiment_id": self.storage_id,
                   "test_rows": len(rows), "seed": INFERENCE_SEED, "accuracy": report["accuracy"],
                   "macro_f1": macro["f1-score"], "macro_precision": macro["precision"], "macro_recall": macro["recall"],
                   "weighted_f1": report["weighted avg"]["f1-score"], "data_mode": self.config["data_mode"],
                   "historical_split_duplicate_overlap": self.audit["duplicate_text_overlap"]}
        return metrics, {label: report[label] for label in LABELS}

    def evaluation(self):
        smote_scores = {}
        comparison = self.project / "05_evaluation/outputs/run_01/validation/validation_terbaik.csv"
        if comparison.is_file():
            with comparison.open(encoding="utf-8-sig", newline="") as stream:
                smote_scores = {row["experiment_id"]: float(row["macro_f1_smote"])
                                for row in csv.DictReader(stream) if row.get("macro_f1_smote")}
        experiments = []
        for exp in self.plan["experiments"]:
            result = read_json(self.project / "03_original/outputs" / exp["experiment_id"] / "run_01/results.json")
            experiments.append({"id": exp["experiment_id"], "learning_rate": exp["learning_rate"],
                                "epochs": exp["epochs"], "macro_f1": result["validation"]["macro_f1"],
                                "best_epoch": result["best_epoch"], "smote_macro_f1": smote_scores.get(exp["experiment_id"])})
        metrics, report = self.test_evaluation
        return {"model": self.metadata(), "test": metrics, "validation": self.result["validation"],
                "class_report": report, "grid_seed": self.grid["config"]["train_seed"],
                "split_rows": self.audit["rows"],
                "class_counts": self.plan["class_counts"], "experiments": experiments,
                "limitations": "Evaluasi memakai data uji historis yang pernah ditinjau selama pengembangan. Audit mencatat tiga kelompok teks yang sama antara data latih dan validasi serta tiga antara data latih dan uji."}

    def _load(self):
        if self.model is not None:
            return
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            with (self.model_dir / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != self.hashes[name]:
                    raise ValueError(f"Berkas checkpoint seed {INFERENCE_SEED} berbeda dari eksperimen: {name}")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        device = self.device_request
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA tidak tersedia. Jalankan kembali dengan --device cpu.")
        self.device = torch.device(device)
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        if [model.config.id2label[i] for i in range(6)] != LABELS:
            raise ValueError("Pemetaan label checkpoint tidak sesuai enam kelas aplikasi.")
        model.to(self.device)
        model.eval()
        self.tokenizer, self.model = tokenizer, model

    @staticmethod
    def _prepare(text):
        if not isinstance(text, str):
            raise ValueError("Masukkan teks berupa kalimat.")
        if not text.strip():
            raise ValueError("Kalimat belum diisi.")
        if len(text) > MAX_CHARS:
            raise ValueError("Teks melebihi 4.000 karakter.")
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Teks kosong setelah prapemrosesan.")
        return cleaned

    def _result(self, text, cleaned, scores, token_count):
        ranked = sorted(zip(LABELS, scores), key=lambda x: x[1], reverse=True)
        top, second = ranked[:2]
        margin = top[1] - second[1]
        entropy = -sum(p * math.log(p) for p in scores if p > 0) / math.log(len(scores))
        return {
            "input": text, "cleaned_text": cleaned, "label": top[0], "label_id": NAMES[top[0]],
            "score": top[1], "runner_up": {"label": second[0], "name": NAMES[second[0]], "score": second[1]},
            "margin": margin, "normalized_entropy": entropy,
            "scores": [{"label": label, "name": NAMES[label], "score": score} for label, score in ranked],
            "token_count": token_count, "used_tokens": min(token_count, self.max_length),
            "truncated": token_count > self.max_length, "max_tokens": self.max_length,
        }

    def predict_many(self, texts):
        if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_BATCH:
            raise ValueError(f"Kirim 1 sampai {MAX_BATCH} komentar per permintaan.")
        results = [None] * len(texts)
        valid = []
        for index, text in enumerate(texts):
            try:
                valid.append((index, self._prepare(text)))
            except ValueError as error:
                results[index] = {"error": str(error)}

        step = self.config["eval_batch_size"]
        for offset in range(0, len(valid), step):
            group = valid[offset:offset + step]
            cleaned = [text for _, text in group]
            with self.lock:
                self._load()
                full_ids = self.tokenizer(cleaned, truncation=False, verbose=False)["input_ids"]
                inputs = self.tokenizer(cleaned, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                with self.torch.inference_mode():
                    scores = self.model(**inputs).logits.softmax(-1).cpu().tolist()
            for (index, text), ids, probabilities in zip(group, full_ids, scores):
                results[index] = self._result(texts[index], text, probabilities, len(ids))
        return results

    def predict(self, text):
        started = time.perf_counter()
        result = self.predict_many([text])[0]
        if "error" in result:
            raise ValueError(result["error"])
        result.update({
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "interpretation": f"Skor tertinggi pada {result['label_id']}, diikuti {result['runner_up']['name']}.",
            "model": self.metadata(),
            "score_note": "Skor softmax membandingkan enam kelas model dan belum dikalibrasi.",
        })
        return result


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "EmotionLocal/2.0"

    def _respond(self, status, content, content_type="application/json; charset=utf-8"):
        body = json.dumps(content, ensure_ascii=False).encode() if isinstance(content, (dict, list)) else content
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self._respond(200, self.server.engine.metadata())
        elif path == "/api/evaluation":
            self._respond(200, self.server.engine.evaluation())
        elif path in ("/", "/index.html", "/style.css", "/app.js", "/batch.mjs"):
            name = "index.html" if path == "/" else path.lstrip("/")
            mime = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript", "batch.mjs": "text/javascript"}[name]
            self._respond(200, (APP_DIR / "static" / name).read_bytes(), mime + "; charset=utf-8")
        elif path == "/favicon.ico":
            self._respond(204, b"", "image/x-icon")
        else:
            self._respond(404, {"error": "Halaman tidak ditemukan."})

    def do_POST(self):
        url = urlparse(self.path)
        limits = {"/api/predict": 32768, "/api/predict-batch": 1024 * 1024, "/api/import": MAX_FILE_BYTES}
        if url.path not in limits:
            self._respond(404, {"error": "Endpoint tidak ditemukan."})
            return
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            self._respond(403, {"error": "Gunakan halaman web lokal ini untuk mengirim kalimat."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("Isi permintaan belum tersedia.")
            if length > limits[url.path]:
                self._respond(413, {"error": "Permintaan terlalu besar."})
                return
            content_type = self.headers.get("Content-Type", "").split(";")[0].strip()
            if url.path == "/api/import":
                if content_type != "application/octet-stream":
                    self._respond(415, {"error": "Kirim file sebagai application/octet-stream."})
                    return
                query = parse_qs(url.query)
                kind = query.get("format", [""])[0]
                header = query.get("header", ["1"])[0] == "1"
                delimiter = query.get("delimiter", ["auto"])[0]
                comments_only = query.get("mode") == ["comments"]
                self._respond(200, parse_file(self.rfile.read(length), kind, header, delimiter, comments_only=comments_only))
                return
            if content_type != "application/json":
                self._respond(415, {"error": "Gunakan format JSON."})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Permintaan harus berisi objek teks.")
            if url.path == "/api/predict":
                self._respond(200, self.server.engine.predict(payload.get("text")))
            else:
                self._respond(200, {"results": self.server.engine.predict_many(payload.get("texts")),
                                    "model": self.server.engine.metadata()})
        except (ValueError, UnicodeDecodeError) as error:
            self._respond(400, {"error": str(error)})
        except Exception:
            import traceback
            traceback.print_exc()
            self._respond(500, {"error": "Model belum berhasil memproses teks. Lihat terminal Python untuk rinciannya."})


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def build_server(project=DEFAULT_PROJECT, port=8765, device="cpu"):
    engine = EmotionEngine(project, device)
    server = LocalServer(("127.0.0.1", port), RequestHandler)
    server.engine = engine
    return server


def main():
    parser = argparse.ArgumentParser(description="Web lokal klasifikasi emosi IndoBERTweet")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--port", type=int, help="Port lokal (otomatis mulai dari 8765)")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--open", action="store_true", help="Buka dashboard di browser setelah server siap")
    args = parser.parse_args()
    import webbrowser
    ports = [args.port] if args.port is not None else range(8765, 8775)
    for port in ports:
        try:
            server = build_server(args.project, port, args.device)
            break
        except OSError as error:
            if error.errno not in (errno.EADDRINUSE, errno.EACCES, 10013, 10048):
                raise
            if args.open and args.project == DEFAULT_PROJECT and args.device == "cpu":
                existing_url = f"http://127.0.0.1:{port}"
                try:
                    with urlopen(existing_url + "/api/status", timeout=1) as response:
                        metadata = json.load(response)
                    if same_dashboard(metadata, args.project):
                        webbrowser.open(existing_url)
                        return
                except (OSError, ValueError, AttributeError):
                    pass
    else:
        parser.error("Port lokal sedang dipakai. Pilih port lain dengan --port.")
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Web emosi siap: {url}", flush=True)
    print("Model dimuat saat klasifikasi pertama. Hentikan dengan Ctrl+C.", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
