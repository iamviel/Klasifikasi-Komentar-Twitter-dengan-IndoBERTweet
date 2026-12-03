"""Training SMOTE melalui sel yang sama dengan notebook eksperimen."""

import math
from eksekusi_notebook import jalankan_sel, jurnal_epoch
from .data import SUITE_DIR, load_protocol


def notebook_smote(experiment_id):
    for spec in load_protocol()["experiments"]:
        if spec["experiment_id"] == experiment_id:
            return SUITE_DIR / spec["notebook"]
    raise ValueError(f"ID eksperimen SMOTE tidak dikenal: {experiment_id}")


def train_experiment(experiment_id, run_tag="run_01", *, max_epochs=None, patience=None):
    parameters = {"RUN_TAG": run_tag, "JALANKAN_TRAINING": True}
    controls = {}
    if max_epochs is not None:
        if type(max_epochs) is not int or max_epochs < 1:
            raise ValueError("Batas epoch harus bilangan bulat positif.")
        parameters["EPOCHS"] = max_epochs
    if patience is not None:
        if type(patience) is not int or patience < 1:
            raise ValueError("Patience harus bilangan bulat positif.")
        controls.update(early_stopping=True, early_stopping_patience=patience, early_stopping_threshold=0.0)
    state = jalankan_sel(notebook_smote(experiment_id), {"metode"}, parameters=parameters, controls=controls)
    return state["result"]


def callbacks_training(run_dir, config):
    callbacks = [jurnal_epoch(run_dir)]
    if config.get("early_stopping"):
        from transformers import EarlyStoppingCallback

        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=config["early_stopping_patience"],
            early_stopping_threshold=config["early_stopping_threshold"],
        ))
    return callbacks


def verifikasi_epoch(trainer, config, steps_per_epoch, callbacks):
    state = trainer.state
    if math.isclose(state.epoch, config["epochs"]) and state.global_step == steps_per_epoch * config["epochs"]:
        return False
    if config.get("early_stopping"):
        early_stop = callbacks[-1]
        if (early_stop.early_stopping_patience_counter >= early_stop.early_stopping_patience
                and 0 < state.epoch < config["epochs"] and math.isclose(state.epoch, round(state.epoch))
                and state.global_step == round(state.epoch) * steps_per_epoch):
            return True
    raise RuntimeError("Training berhenti di luar batas epoch yang ditentukan.")


def environment_training():
    import importlib.metadata
    import torch

    packages = ("torch", "transformers", "accelerate", "numpy", "pandas", "scikit-learn")
    return {"gpu": torch.cuda.get_device_name(),
            "versions": {name: importlib.metadata.version(name) for name in packages}}
