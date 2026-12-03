"""Verifikasi hasil yang tersimpan dan lokasi checkpoint SMOTE."""

from pathlib import Path
import re

from artefak import ROOT, baca_json, sha256

from .data import SUITE_DIR


def checkpoint_path(result, results_path):
    """Resolve both recorded run-local checkpoints and the current model layout."""
    run = results_path.resolve().parent
    experiment_id, run_tag = run.parent.name, run.name
    if run.parent.parent != (SUITE_DIR / "outputs").resolve():
        raise ValueError(f"Folder hasil SMOTE tidak sesuai: {run}")
    relative = Path(result["model_dir"])
    if not re.fullmatch(r"checkpoint-[0-9]+", relative.name):
        raise ValueError(f"Nama checkpoint tidak sesuai: {relative}")
    target = Path("model/Smote") / experiment_id / run_tag
    parents = [target, *(Path(suite) / "outputs" / experiment_id / run_tag / "model"
                         for suite in ("Smote", "eksperimen_smote"))]
    if relative.parent not in parents:
        raise ValueError(f"Checkpoint tidak sesuai dengan run: {relative}")
    path = (ROOT / target / relative.name).resolve()
    if not path.is_relative_to((ROOT / target).resolve()) or not path.is_relative_to((ROOT / "model/Smote").resolve()):
        raise ValueError(f"Lokasi checkpoint tidak sesuai: {path}")
    return path


def run_paths(protocol, run_tag):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_tag):
        raise ValueError("Run tag harus diawali huruf atau angka dan berisi huruf, angka, '_' atau '-'.")
    for experiment in protocol["experiments"]:
        yield experiment, SUITE_DIR / "outputs" / experiment["experiment_id"] / run_tag / "results.json"


def read_result(path, experiment, protocol, run_tag):
    result = baca_json(path)
    config = result["config"]
    for key in ("experiment_id", "learning_rate", "epochs"):
        if config[key] != experiment[key]:
            raise ValueError(f"Konfigurasi hasil berbeda dari protokol: {path}, {key}")
    if config["run_tag"] != run_tag or result["actual_epochs"] != experiment["epochs"]:
        raise ValueError(f"Jumlah epoch pada run berbeda dari rancangan: {path}")
    for key, value in protocol["controls"].items():
        expected = "original_train_smote" if key == "data_mode" else value
        if config.get(key) != expected:
            raise ValueError(f"Parameter kontrol berbeda dari protokol: {path}, {key}")
    if (config["suite"] != protocol["suite"] or config["resampling"] != "representation_smote_train_only"
            or config["baseline_storage_id"] != experiment["baseline_storage_id"]):
        raise ValueError(f"Identitas eksperimen berbeda dari protokol: {path}")
    audit = result["data_audit"]
    source = protocol["source"]
    if (audit["source_sha256"] != source["data_sha256"]
            or audit["split_hashes"] != source["split_hashes"]
            or audit["synthetic_rows"] != protocol["smote"]["synthetic_rows"]
            or audit["protocol_sha256"] != sha256(SUITE_DIR / "protocol.json")):
        raise ValueError(f"Identitas data atau SMOTE berbeda dari protokol: {path}")
    return result
