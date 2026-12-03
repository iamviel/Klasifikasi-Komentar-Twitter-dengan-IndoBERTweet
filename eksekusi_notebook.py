"""Jalankan sel eksperimen yang sama untuk pemanggil dari terminal."""

import hashlib
import json
from pathlib import Path


def _sel_kode(path):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    for nomor, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            yield nomor, set(cell["metadata"].get("tags", [])), "".join(cell["source"])


def jalankan_sel(path, tags, *, values=None, parameters=None, controls=None):
    """Terminal dan eksperimen seed memakai urutan yang sama dengan Run All."""
    path = Path(path).resolve()
    state = {"__name__": __name__, "__file__": str(path), **(values or {})}
    for nomor, cell_tags, source in _sel_kode(path):
        if not cell_tags.intersection(tags):
            continue
        exec(compile(source, f"{path}#sel-{nomor}", "exec"), state)
        if "parameter" in cell_tags and parameters:
            state.update(parameters)
        if "lokasi_run" in cell_tags:
            if parameters and parameters.get("JALANKAN_TRAINING") and state["hasil_path"].exists():
                raise FileExistsError(f"Run sudah tersimpan. Gunakan RUN_TAG baru: {state['run_dir']}")
            if controls:
                state["config"].update(controls)
    return state


def hash_kode_notebook(path, tag="metode"):
    digest = hashlib.sha256()
    for _, tags, source in _sel_kode(path):
        if tag in tags:
            digest.update(source.encode("utf-8") + b"\x00")
    return digest.hexdigest()


def jurnal_epoch(run_dir):
    """Perbarui CSV progres sesudah validasi agar antrian serial bisa memantaunya."""
    import pandas as pd
    from transformers import TrainerCallback

    class EpochJournal(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics or "eval_macro_f1" not in metrics:
                return
            path = run_dir / "training_history.csv"
            pending = path.with_suffix(".tmp")
            pd.DataFrame(state.log_history).to_csv(pending, index=False)
            pending.replace(path)
            message = (f"Epoch {state.epoch:g} | validation accuracy {metrics['eval_accuracy']:.2%}"
                       f" | macro F1 {metrics['eval_macro_f1']:.2%}")
            if "eval_neutral_f1" in metrics:
                message += f" | F1 Neutral {metrics['eval_neutral_f1']:.2%}"
            print(message, flush=True)

    return EpochJournal()
