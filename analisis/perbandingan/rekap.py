"""Rekap validasi dan perbandingan test Original dengan SMOTE."""

import json

import pandas as pd

from artefak import LABELS, ROOT, baca_json, sha256
from Original.hyperparameter_sweep import collect_results
from Smote.data import SUITE_DIR, direktori_split, load_protocol
from Smote.reporting import checkpoint_path, read_result, run_paths
from split import load_split


def neutral_errors(prediction_path):
    frame = pd.read_csv(prediction_path, usecols=["Label", "prediction"], keep_default_na=False)
    actual = frame.Label.eq("Neutral")
    predicted = frame.prediction.eq("Neutral")
    return int((actual & ~predicted).sum()), int((~actual & predicted).sum())


def validation_summary(run_tag="run_01"):
    """Pasangkan E01–E12 menurut nomor notebook, termasuk pemetaan storage lama."""
    protocol = load_protocol()
    original = collect_results(ROOT, protocol["source"]["run_tag"]).set_index("experiment_id")
    rows = []
    for experiment, path in run_paths(protocol, run_tag):
        experiment_id = experiment["experiment_id"]
        baseline = original.loc[experiment_id]
        if baseline.storage_experiment_id != experiment["baseline_storage_id"]:
            raise ValueError(f"Pemetaan pembanding original berubah: {experiment_id}")
        row = {
            "experiment_id": experiment_id,
            "learning_rate": experiment["learning_rate"],
            "epochs": experiment["epochs"],
            "accuracy_original": baseline.validation_accuracy,
            "macro_f1_original": baseline.validation_macro_f1,
            "macro_f1_smote": None,
            "delta_macro_f1_pp": None,
            "neutral_f1_original": None,
            "neutral_f1_smote": None,
            "delta_neutral_f1_pp": None,
            "accuracy_smote": None,
            "best_epoch_smote": None,
            "neutral_precision_smote": None,
            "neutral_recall_smote": None,
            "neutral_to_emotion_smote": None,
            "emotion_to_neutral_smote": None,
            "status": "berjalan/belum selesai" if path.parent.exists() else "belum dijalankan",
        }
        if baseline.status == "selesai":
            report_path = ROOT / "Original/outputs" / experiment_id
            report_path = report_path / protocol["source"]["run_tag"] / "validation_classification_report.json"
            neutral = baca_json(report_path)["Neutral"]
            row.update(neutral_f1_original=neutral["f1-score"], neutral_precision_original=neutral["precision"],
                       neutral_recall_original=neutral["recall"])
            row["neutral_to_emotion_original"], row["emotion_to_neutral_original"] = neutral_errors(
                report_path.parent / "validation_predictions.csv")
        else:
            row.update(neutral_precision_original=None, neutral_recall_original=None,
                       neutral_to_emotion_original=None, emotion_to_neutral_original=None)
        if path.is_file():
            result = read_result(path, experiment, protocol, run_tag)
            metrics = result["validation"]
            row.update(
                macro_f1_smote=metrics["macro_f1"],
                neutral_f1_smote=metrics["neutral_f1"],
                neutral_precision_smote=metrics["neutral_precision"],
                neutral_recall_smote=metrics["neutral_recall"],
                accuracy_smote=metrics["accuracy"],
                best_epoch_smote=result["best_epoch"],
                status="selesai",
            )
            if baseline.status == "selesai":
                row["delta_macro_f1_pp"] = 100 * (metrics["macro_f1"] - baseline.validation_macro_f1)
                row["delta_neutral_f1_pp"] = 100 * (metrics["neutral_f1"] - row["neutral_f1_original"])
            row["neutral_to_emotion_smote"], row["emotion_to_neutral_smote"] = neutral_errors(
                path.parent / "validation_predictions.csv")
        rows.append(row)
    return pd.DataFrame(rows)


def epoch_table(run_dir):
    path = run_dir / "training_history.csv"
    if not path.is_file():
        return pd.DataFrame()
    history = pd.read_csv(path)
    fields = {
        "epoch": "epoch", "step": "optimizer_step", "eval_loss": "validation_loss",
        "eval_accuracy": "validation_accuracy", "eval_macro_f1": "validation_macro_f1",
        "eval_neutral_precision": "neutral_precision", "eval_neutral_recall": "neutral_recall",
        "eval_neutral_f1": "neutral_f1",
    }
    fields = {key: label for key, label in fields.items() if key in history}
    table = history.loc[history.eval_macro_f1.notna(), list(fields)].rename(columns=fields)
    table = table.sort_values("epoch").drop_duplicates("epoch", keep="last").reset_index(drop=True)
    if "loss" in history:
        train_loss = history.loc[history.loss.notna(), ["epoch", "loss"]].drop_duplicates("epoch", keep="last")
        table = table.merge(train_loss.rename(columns={"loss": "training_loss"}), on="epoch", how="left")
    return table


def validation_tables(run_tag="run_01"):
    """Baca riwayat dan skor validasi dari hasil yang sudah tersimpan."""
    protocol = load_protocol()
    summary = validation_summary(run_tag)
    tables = []
    for experiment, path in run_paths(protocol, run_tag):
        original = ROOT / "Original/outputs" / experiment["experiment_id"]
        original = original / protocol["source"]["run_tag"]
        for suite, directory in [("Original", original), ("SMOTE", path.parent)]:
            if (directory / "results.json").is_file():
                tables.append(epoch_table(directory).assign(
                    suite=suite, experiment_id=experiment["experiment_id"],
                    learning_rate=experiment["learning_rate"], epoch_budget=experiment["epochs"],
                ))
    epochs = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return summary, epochs


def export_validation(run_tag="run_01"):
    """Simpan kedua tabel untuk laporan sesudah membaca hasil validasi."""
    summary, epochs = validation_tables(run_tag)
    output = ROOT / "analisis/perbandingan" / run_tag
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("validation_terbaik.csv", summary), ("validation_per_epoch.csv", epochs)]:
        temporary = output / f"{name}.tmp"
        table.to_csv(temporary, index=False)
        temporary.replace(output / name)
    return summary, epochs


def evaluate_selected(run_tag="run_01"):
    """Uji model SMOTE terpilih dan bandingkan dengan prediksi test Original."""
    protocol = load_protocol()
    runs = list(run_paths(protocol, run_tag))
    missing = [item["experiment_id"] for item, path in runs if not path.is_file()]
    if missing:
        raise ValueError("Selesaikan 12 run sebelum evaluasi test. Belum selesai: " + ", ".join(missing))
    candidates = [(read_result(path, item, protocol, run_tag), path) for item, path in runs]
    if len({result["data_audit"]["pair_manifest_sha256"] for result, _ in candidates}) != 1:
        raise ValueError("Semua run harus menggunakan pasangan SMOTE yang sama.")
    best, best_path = min(candidates, key=lambda pair: (
        -pair[0]["validation"]["macro_f1"], pair[0]["config"]["experiment_id"],
    ))
    model_path = checkpoint_path(best, best_path)
    model_files = sorted(p for p in model_path.iterdir() if p.is_file())
    model_hashes = {path.name: sha256(path) for path in model_files}
    if (model_hashes.get("model.safetensors") != best["model_sha256"]
            or model_hashes.get("config.json") != best["model_config_sha256"]):
        raise ValueError(f"Checkpoint terpilih berbeda dari artefak training: {model_path}")
    lock = {
        "experiment_id": best["config"]["experiment_id"],
        "run_tag": run_tag,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": best["validation"]["macro_f1"],
        "best_epoch": best["best_epoch"],
        "model_dir": model_path.relative_to(ROOT).as_posix(),
        "model_hashes": model_hashes,
        "results_sha256": {result["config"]["experiment_id"]: sha256(path) for result, path in candidates},
        "protocol_sha256": sha256(SUITE_DIR / "protocol.json"),
        "test_sha256": protocol["source"]["split_hashes"]["test_original"],
        "evaluation_status": protocol["evaluation_status"],
    }
    output = SUITE_DIR / "outputs" / "final_test" / run_tag
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection_before_test.json"
    if selection_path.exists():
        recorded = baca_json(selection_path)
        # Cocokkan lokasi lama dan baru sebelum membandingkan seluruh identitas artefak.
        recorded["model_dir"] = checkpoint_path(recorded, best_path).relative_to(ROOT).as_posix()
        if recorded != lock:
            raise ValueError("Pilihan atau artefak berbeda dari kunci evaluasi test yang tersimpan.")
    else:
        with selection_path.open("x", encoding="utf-8") as stream:
            json.dump(lock, stream, indent=2, ensure_ascii=False)
    comparison_path = output / "test_comparison.csv"
    if comparison_path.is_file():
        return pd.read_csv(comparison_path)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from eksekusi_notebook import jalankan_sel
    from Smote.training import notebook_smote

    path = notebook_smote(best["config"]["experiment_id"])
    classification_metrics = jalankan_sel(path, {"awal", "metrik"})["classification_metrics"]

    test = load_split("test_original", directory=direktori_split(protocol), acuan=protocol["source"])
    baseline_dir = ROOT / "Original/outputs/final_test" / protocol["source"]["run_tag"]
    baseline = pd.read_csv(baseline_dir / "test_predictions.csv", keep_default_na=False).set_index("row_id")
    baseline = baseline.loc[test.row_id]
    for column in ("Tweet", "Label"):
        if baseline[column].tolist() != test[column].tolist():
            raise ValueError("Prediksi test original berasal dari baris atau label yang berbeda.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).to(device).eval()
    if [model.config.id2label[i] for i in range(len(LABELS))] != LABELS:
        raise ValueError("Pemetaan label checkpoint berbeda dari protokol.")
    labels = test.label_encoded.to_numpy()
    batch_size = protocol["controls"]["eval_batch_size"]
    smote_predictions = []
    with torch.inference_mode():
        for start in range(0, len(test), batch_size):
            inputs = tokenizer(
                test.Tweet.iloc[start:start + batch_size].tolist(), padding=True, truncation=True,
                max_length=protocol["controls"]["max_length"], return_tensors="pt",
            ).to(device)
            smote_predictions.extend(model(**inputs).logits.argmax(dim=1).cpu().tolist())
    original_predictions = baseline.prediction.map({label: i for i, label in enumerate(LABELS)}).to_numpy()
    all_metrics = {
        "original": classification_metrics(labels, original_predictions),
        "smote": classification_metrics(labels, smote_predictions),
    }
    predictions = test[["row_id", "Tweet", "Label"]].copy()
    predictions["prediction_original"] = baseline.prediction.to_numpy()
    predictions["prediction_smote"] = [LABELS[i] for i in smote_predictions]
    predictions.to_csv(output / "test_predictions.csv", index=False)
    comparisons = []
    for name, metrics in all_metrics.items():
        predicted = predictions[f"prediction_{name}"]
        actual_neutral = predictions.Label.eq("Neutral")
        predicted_neutral = predicted.eq("Neutral")
        comparisons.append({
            "suite": name,
            "experiment_id": (baca_json(baseline_dir / "test_metrics.json")["experiment_id"]
                              if name == "original" else lock["experiment_id"]),
            **{key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1", "neutral_precision",
                                            "neutral_recall", "neutral_f1")},
            "neutral_to_emotion": int((actual_neutral & ~predicted_neutral).sum()),
            "emotion_to_neutral": int((~actual_neutral & predicted_neutral).sum()),
        })
    (output / "test_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    table = pd.DataFrame(comparisons)
    temporary = comparison_path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(comparison_path)
    return table
