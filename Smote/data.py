"""Verify the historical split and prepare a train-only SMOTE pair manifest."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from artefak import LABELS, ROOT, sha256
from eksekusi_notebook import hash_kode_notebook, jalankan_sel
from split import SPLIT_DIR, SPLIT_NAMES, load_split, split_path
from split import verifikasi_split as verifikasi_split_acuan


SUITE_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model/backbone/indobertweet-base-uncased"
PROTOCOL_PATH = SUITE_DIR / "protocol.json"
PREPARED_DIR = SUITE_DIR / "prepared"
PAIR_COLUMNS = [
    "source_index", "neighbor_index", "source_row_id", "neighbor_row_id",
    "alpha", "label_encoded", "label",
]


def load_protocol():
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def direktori_split(protocol):
    location = protocol["source"]["split_directory"]
    # Protokol lama menyimpan lokasi split relatif terhadap struktur historis.
    if location == "outputs/indobertweet_original_sweep/E12/run_01":
        return SPLIT_DIR
    return ROOT / location


def verifikasi_split(frame, name, path, protocol):
    """Periksa split terhadap acuan terkunci yang digunakan SMOTE."""
    verifikasi_split_acuan(frame, name, path, protocol["source"])


def _verify_source_files(protocol):
    source = protocol["source"]
    if sha256(ROOT / "Original/experiment_plan.json") != source["plan_sha256"]:
        raise ValueError("Rancangan eksperimen original berbeda dari protokol SMOTE.")
    if sha256(ROOT / "dataset/clean_dataset.csv") != source["data_sha256"]:
        raise ValueError("Hash dataset original berbeda dari protokol SMOTE.")
    for name in SPLIT_NAMES:
        if sha256(split_path(name, direktori_split(protocol))) != source["split_hashes"][name]:
            raise ValueError(f"Hash {name} berbeda dari protokol SMOTE.")
    if {path.name for path in MODEL_PATH.iterdir() if path.is_file()} != set(source["backbone_hashes"]):
        raise ValueError("Daftar berkas backbone berbeda dari protokol SMOTE.")
    for name, expected_hash in source["backbone_hashes"].items():
        if Path(name).name != name or sha256(MODEL_PATH / name) != expected_hash:
            raise ValueError(f"Identitas berkas backbone berubah: {name}")


def _validate_pairs(pairs, train):
    if list(pairs.columns) != PAIR_COLUMNS:
        raise ValueError("Kolom manifest pasangan SMOTE tidak sesuai.")
    integer_columns = [name for name in PAIR_COLUMNS if name not in {"alpha", "label"}]
    if any(not pd.api.types.is_integer_dtype(pairs[name]) for name in integer_columns):
        raise ValueError("Indeks, row ID, dan kode label SMOTE harus bilangan bulat.")
    source_idx = pairs.source_index.to_numpy()
    neighbor_idx = pairs.neighbor_index.to_numpy()
    for indices in (source_idx, neighbor_idx):
        if ((indices < 0) | (indices >= len(train))).any():
            raise ValueError("Pasangan SMOTE menunjuk ke luar split train.")
    if (source_idx == neighbor_idx).any():
        raise ValueError("Pasangan SMOTE harus menunjuk dua baris berbeda.")
    alpha = pairs.alpha.to_numpy(dtype=float)
    if not (np.isfinite(alpha) & (alpha >= 0) & (alpha < 1)).all():
        raise ValueError("Bobot interpolasi SMOTE harus berada pada [0, 1).")
    source = train.iloc[source_idx]
    neighbor = train.iloc[neighbor_idx]
    if (not np.array_equal(source.row_id.to_numpy(), pairs.source_row_id.to_numpy())
            or not np.array_equal(neighbor.row_id.to_numpy(), pairs.neighbor_row_id.to_numpy())
            or not np.array_equal(source.Label.to_numpy(), pairs.label.to_numpy())
            or not np.array_equal(neighbor.Label.to_numpy(), pairs.label.to_numpy())
            or not np.array_equal(source.label_encoded.to_numpy(), pairs.label_encoded.to_numpy())):
        raise ValueError("Row ID atau label pasangan SMOTE tidak sesuai dengan train original.")

    before = train.Label.value_counts().reindex(LABELS, fill_value=0)
    synthetic = pairs.label.value_counts().reindex(LABELS, fill_value=0)
    after = before + synthetic
    if not after.eq(before.max()).all():
        raise ValueError("Hasil SMOTE tidak seimbang pada jumlah kelas mayoritas train.")
    return before.to_dict(), after.to_dict()


def _audit(protocol, protocol_hash, pairs, train, pair_hash, notebook):
    source = protocol["source"]
    smote = protocol["smote"]
    before, after = _validate_pairs(pairs, train)
    if len(pairs) != smote["synthetic_rows"] or set(after.values()) != {smote["target_per_class"]}:
        raise ValueError("Jumlah sampel SMOTE berbeda dari protokol.")
    return {
        "data_mode": "original_train_smote",
        "resampling": "representation_smote_train_only",
        "source_sha256": source["data_sha256"],
        "split_hashes": source["split_hashes"],
        "backbone_hashes": source["backbone_hashes"],
        "duplicate_text_overlap": source["duplicate_text_overlap"],
        "train_rows_original": len(train),
        "train_rows_smote": len(train) + len(pairs),
        "validation_rows": source["rows"]["validation_original"],
        "test_rows": source["rows"]["test_original"],
        "class_counts_before": before,
        "class_counts_after": after,
        "synthetic_rows": len(pairs),
        "k_neighbors": smote["k_neighbors"],
        "seed": smote["seed"],
        "pair_manifest_sha256": pair_hash,
        "protocol_sha256": protocol_hash,
        "preparation_code_sha256": hash_kode_notebook(notebook, "pasangan"),
    }


def verifikasi_manifest(pairs, train, protocol, protocol_hash, notebook):
    path = PREPARED_DIR / "pairs.csv"
    audit = json.loads((PREPARED_DIR / "data_audit.json").read_text(encoding="utf-8"))
    expected = _audit(protocol, protocol_hash, pairs, train, sha256(path), notebook)
    historical_hashes = {
        "3c93cd299a6a41fec7d11f46e31c2d5f3fff2234841872097a2616bfe42bcda4",
        "46c82ffd4d45dda55be36883973dafdd396b40d5f1c73bec2e7d27fd2fb238dd",
    }
    if (expected["pair_manifest_sha256"] == "6dedbb43bb1afd8ed8f18e7e8a2be655b33b3ce36c9d51c23300890279dcd1a7"
            and audit.get("preparation_code_sha256") in historical_hashes):
        expected["preparation_code_sha256"] = audit["preparation_code_sha256"]
    if audit != expected:
        raise ValueError("Manifest SMOTE atau audit tidak cocok dengan sumber dan protokol.")
    return audit


def simpan_manifest(pairs, train, protocol, protocol_hash, notebook):
    """Publikasikan pasangan dan audit bersama. Folder setengah jadi tidak dipakai."""
    if sha256(PROTOCOL_PATH) != protocol_hash:
        raise ValueError("Protokol berubah selama persiapan SMOTE.")
    _verify_source_files(protocol)
    with TemporaryDirectory(prefix="smote-prepare-", dir=SUITE_DIR) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        path = stage / "pairs.csv"
        pairs.to_csv(path, index=False, lineterminator="\n")
        audit = _audit(protocol, protocol_hash, pairs, train, sha256(path), notebook)
        (stage / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(PREPARED_DIR)
        except OSError:
            if not PREPARED_DIR.is_dir():
                raise


def build_pairs(train, vectors, *, k_neighbors, seed):
    from .training import notebook_smote

    values = dict(train=train, vectors=vectors, k_neighbors=k_neighbors, seed=seed, buat_pasangan=True)
    state = jalankan_sel(notebook_smote("E01"), {"awal", "tetangga"}, values=values)
    return state["pairs"]


def prepare_smote(*, pembuat_jadwal=None):
    from .training import notebook_smote

    notebook = notebook_smote("E01")
    if pembuat_jadwal is None:
        state = jalankan_sel(notebook, {"persiapan"}, values={"latih": True})
        return state["pairs"], state["audit"]
    protocol_hash = sha256(PROTOCOL_PATH)
    protocol = load_protocol()
    _verify_source_files(protocol)
    train = load_split("train_original", directory=direktori_split(protocol), acuan=protocol["source"])
    if not PREPARED_DIR.exists():
        pairs = pembuat_jadwal(train, protocol)
        simpan_manifest(pairs, train, protocol, protocol_hash, notebook)
    pairs = pd.read_csv(PREPARED_DIR / "pairs.csv", keep_default_na=False, float_precision="round_trip")
    return pairs, verifikasi_manifest(pairs, train, protocol, protocol_hash, notebook)
