"""Audit data original dan rekap konfigurasi fine-tuning IndoBERTweet."""
import hashlib
import json
from pathlib import Path
import warnings

import pandas as pd

from artefak import sha256

SUITE = "indobertweet_original_sweep"
DATA_MODE = "original_imbalanced"
NORMALIZATION_POLICY = "basic_cleaning_keep_slang"


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def frame_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def audit_data(train, validation, test, output_dir, data_path):
    """Require the three splits to partition the original rows without resampling."""
    splits = {"train_original": train, "validation_original": validation, "test_original": test}
    original = pd.read_csv(data_path)[["Tweet", "Label"]].reset_index(drop=True)
    ids = []
    for name, frame in splits.items():
        if not frame.row_id.is_unique:
            raise ValueError(f"Row ID berulang dalam {name}; data original tidak boleh di-oversample.")
        if "is_synthetic" in frame and frame.is_synthetic.astype(bool).any():
            raise ValueError("Data sintetis tidak diperbolehkan pada suite original.")
        ids.extend(frame.row_id.tolist())
    if len(ids) != len(original) or len(set(ids)) != len(original) or set(ids) != set(range(len(original))):
        raise ValueError("Train/validation/test harus membagi seluruh row original tanpa penambahan atau overlap ID.")
    reconstructed = pd.concat(splits.values()).sort_values("row_id")[["Tweet", "Label"]].reset_index(drop=True)
    if not reconstructed.equals(original):
        raise ValueError("Teks atau label split berbeda dari sumber data original.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, frame in splits.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False, lineterminator="\n")
        hashes[name] = frame_hash(frame)
    canonical = lambda frame: set(frame.Tweet.astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip())
    pairs = [("train_original", "validation_original"), ("train_original", "test_original"),
             ("validation_original", "test_original")]
    overlaps = {f"{left}__{right}": len(canonical(splits[left]) & canonical(splits[right])) for left, right in pairs}
    audit = {"source_sha256": sha256(data_path), "split_hashes": hashes,
        "rows": {name: len(frame) for name, frame in splits.items()},
        "class_counts": {name: {str(k): int(v) for k, v in frame.Label.value_counts().items()} for name, frame in splits.items()},
        "data_mode": DATA_MODE, "normalization_policy": NORMALIZATION_POLICY,
        "augmentation": False, "resampling": "none", "synthetic_rows": 0,
        "duplicate_text_overlap": overlaps, "has_cross_split_duplicate_text": any(overlaps.values()),
        "protocol": "historical_stratified_70_15_15_original_only"}
    save_json(output_dir / "data_audit.json", audit)
    if audit["has_cross_split_duplicate_text"]:
        warnings.warn("Ada teks identik lintas split historis. Laporkan keterbatasan ini; lihat data_audit.json.", stacklevel=2)
    return audit


def load_plan(root):
    plan = json.loads((Path(root) / "Original/experiment_plan.json").read_text(encoding="utf-8"))
    if plan["suite"] != SUITE or plan["data_mode"] != DATA_MODE:
        raise ValueError("Rancangan tidak cocok dengan suite data original.")
    experiments = plan["experiments"]
    display_ids = [item["experiment_id"] for item in experiments]
    storage_ids = [item.get("storage_experiment_id", item["experiment_id"]) for item in experiments]
    if len(set(display_ids)) != len(experiments) or len(set(storage_ids)) != len(experiments):
        raise ValueError("Nomor rekap dan ID penyimpanan harus memiliki pemetaan satu-ke-satu.")
    # Lokasi notebook pada manifest historis ikut terkunci oleh hash protokol SMOTE.
    for item in experiments:
        if item["notebook"].startswith("notebook/hyperparameter_tuning/"):
            item["notebook"] = "Original/notebook/" + Path(item["notebook"]).name
    return plan


def _check_result(result, experiment, plan, run_tag):
    config = result["config"]
    expected = {"experiment_id": experiment.get("storage_experiment_id", experiment["experiment_id"]),
                "learning_rate": experiment["learning_rate"],
                "epochs": experiment["epochs"], "run_tag": run_tag, **plan["controls"]}
    mismatched = [name for name, value in expected.items() if config.get(name) != value]
    if mismatched:
        raise ValueError(f"Konfigurasi hasil {experiment['experiment_id']} tidak sesuai rancangan: {mismatched}")
    audit = result["audit"]
    if (audit.get("source_sha256") != plan["data_sha256"] or audit.get("data_mode") != DATA_MODE
            or audit.get("augmentation") is not False or audit.get("resampling") != "none"
            or audit.get("synthetic_rows") != 0):
        raise ValueError("Hasil bukan berasal dari data original dan kebijakan preprocessing pada rancangan ini.")


def collect_results(root, run_tag="run_01"):
    root = Path(root)
    plan = load_plan(root)
    rows = []
    for experiment in plan["experiments"]:
        storage_id = experiment.get("storage_experiment_id", experiment["experiment_id"])
        run_dir = root / "Original/outputs" / experiment["experiment_id"] / run_tag
        path = run_dir / "results.json"
        status = "belum selesai" if (run_dir / "run_config.json").exists() else "belum dijalankan"
        row = {**experiment, "storage_experiment_id": storage_id,
            "run_tag": run_tag, "status": status, "data_mode": DATA_MODE,
            "validation_accuracy": None, "validation_macro_f1": None,
            "validation_macro_precision": None, "validation_macro_recall": None, "validation_weighted_f1": None,
            "best_epoch": None, "actual_epochs": None, "runtime_seconds": None,
            "historical_duplicate_overlap": None, "result_path": None}
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            _check_result(result, experiment, plan, run_tag)
            row.update(status="selesai", validation_accuracy=result["validation"]["accuracy"],
                validation_macro_f1=result["validation"]["macro_f1"],
                validation_macro_precision=result["validation"].get("macro_precision"),
                validation_macro_recall=result["validation"].get("macro_recall"),
                validation_weighted_f1=result["validation"]["f1"],
                best_epoch=result["best_epoch"], actual_epochs=result["actual_epochs"],
                runtime_seconds=result["runtime_seconds"],
                historical_duplicate_overlap=result["audit"]["has_cross_split_duplicate_text"], result_path=str(path))
        rows.append(row)
    return pd.DataFrame(rows)


def select_best(root, run_tag="run_01"):
    """Require every planned run to finish; select only by validation macro F1."""
    plan = load_plan(root)
    table = collect_results(root, run_tag)
    if not table.status.eq("selesai").all():
        raise ValueError(f"Selesaikan seluruh {len(plan['experiments'])} percobaan dengan RUN_TAG yang sama sebelum evaluasi test akhir.")
    results = [json.loads(Path(path).read_text(encoding="utf-8")) for path in table.result_path]
    if any(abs(result["actual_epochs"] - result["config"]["epochs"]) > 1e-6 for result in results):
        raise ValueError("Jumlah epoch yang selesai berbeda dari rancangan.")
    ignored = {"experiment_id", "learning_rate", "epochs", "run_tag"}
    controls = [{k: v for k, v in result["config"].items() if k not in ignored} for result in results]
    if any(control != controls[0] for control in controls[1:]):
        raise ValueError("Parameter kontrol berbeda antareksperimen.")
    if any(result["audit"]["split_hashes"] != results[0]["audit"]["split_hashes"] for result in results[1:]):
        raise ValueError("Split data berbeda antareksperimen; perbandingan tidak setara.")
    selected_index = min(range(len(results)), key=lambda i: (
        -results[i]["validation"]["macro_f1"], table.iloc[i]["experiment_id"]))
    selected = dict(results[selected_index])
    selected["display_experiment_id"] = table.iloc[selected_index]["experiment_id"]
    selected["storage_experiment_id"] = selected["config"]["experiment_id"]
    model_dir = Path(root) / "model/Original" / selected["display_experiment_id"] / run_tag
    if not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Model terpilih belum tersimpan lengkap: {model_dir}")
    return selected, model_dir, table
