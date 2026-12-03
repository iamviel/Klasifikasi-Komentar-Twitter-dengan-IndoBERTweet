"""Pembacaan split asli dengan urutan baris, label, dan identitas file yang terkunci."""

import pandas as pd

from artefak import LABELS, ROOT, baca_json, sha256


SPLIT_DIR = ROOT / "dataset/split"
SPLIT_NAMES = ("train_original", "validation_original", "test_original")
SPLIT_COLUMNS = ["Tweet", "Label", "row_id", "label_encoded"]


def split_path(name, directory=SPLIT_DIR):
    if name not in SPLIT_NAMES:
        raise ValueError(f"Split tidak dikenal: {name}")
    folder = (ROOT / directory).resolve()
    if not folder.is_relative_to(ROOT):
        raise ValueError("Folder split harus berada di proyek utama.")
    return folder / f"{name}.csv"


def load_split(name, *, directory=SPLIT_DIR, acuan=None):
    """Baca CSV split. Gunakan manifest data atau acuan historis dari pemanggil."""
    path = split_path(name, directory)
    if acuan is None:
        acuan = baca_json(path.parent / "manifest.json")
    frame = pd.read_csv(path, keep_default_na=False, dtype={"Tweet": str, "Label": str})
    verifikasi_split(frame, name, path, acuan)
    return frame


def verifikasi_split(frame, name, path, acuan):
    if sha256(path) != acuan["split_hashes"][name]:
        raise ValueError(f"Hash {name} berbeda dari acuan split.")
    if list(frame.columns) != SPLIT_COLUMNS or len(frame) != acuan["rows"][name]:
        raise ValueError(f"Struktur atau jumlah baris {name} berbeda dari acuan split.")
    if not pd.api.types.is_integer_dtype(frame.row_id) or not frame.row_id.is_unique:
        raise ValueError(f"Row ID {name} harus berupa bilangan bulat dan unik.")
    if not frame.Tweet.str.strip().ne("").all():
        raise ValueError(f"Terdapat teks kosong di {name}.")
    encoded = frame.Label.map({label: index for index, label in enumerate(LABELS)})
    if (not pd.api.types.is_integer_dtype(frame.label_encoded)
            or encoded.isna().any() or not encoded.eq(frame.label_encoded).all()):
        raise ValueError(f"Pemetaan label {name} berbeda dari urutan kelas proyek.")
    if frame.Label.value_counts().to_dict() != acuan["class_counts"][name]:
        raise ValueError(f"Distribusi label {name} berbeda dari acuan split.")
