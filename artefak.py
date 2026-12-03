"""Urutan label dan pemeriksaan identitas berkas eksperimen."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABELS = ["Anger", "Fear", "Joy", "Love", "Neutral", "Sad"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def baca_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
