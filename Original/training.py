"""Training Original dari terminal atau percobaan tambahan seed."""

from artefak import ROOT
from eksekusi_notebook import jalankan_sel
from .hyperparameter_sweep import load_plan


def train_original(experiment_id, run_tag, *, train_seed=None):
    if train_seed is not None and (type(train_seed) is not int or not 0 <= train_seed < 2**32):
        raise ValueError("Seed harus bilangan bulat dari 0 sampai 2**32 - 1.")
    for spec in load_plan(ROOT)["experiments"]:
        if spec["experiment_id"] == experiment_id:
            parameters = {"RUN_TAG": run_tag, "JALANKAN_TRAINING": True}
            if train_seed is not None:
                parameters["SEED"] = train_seed
            state = jalankan_sel(ROOT / spec["notebook"], {"metode"}, parameters=parameters)
            return state["result"]
    raise ValueError(f"ID eksperimen Original tidak dikenal: {experiment_id}")
