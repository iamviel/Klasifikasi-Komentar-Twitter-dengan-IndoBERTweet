"""Run E01–E12 in fresh project Jupyter kernels, one at a time."""

import json
import os
import re
import time
import traceback
from datetime import datetime, timezone
from queue import Empty

import nbformat
from jupyter_client import KernelManager

from analisis.perbandingan.rekap import export_validation
from artefak import ROOT, sha256

from .data import SUITE_DIR, load_protocol
from .reporting import checkpoint_path, read_result
from .retention import retain_best, verify_weights


RUN_TAG = "run_01"
KERNEL = "indobert_tuning_gpu"
LOG_DIR = SUITE_DIR / "outputs" / f"serial_{RUN_TAG}"


def write_status(state):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    pending = LOG_DIR / "status.tmp"
    pending.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(6):
        try:
            pending.replace(LOG_DIR / "status.json")
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1)


def execute_cell(manager, client, source, output):
    message_id = client.execute(source, allow_stdin=False)
    while True:
        try:
            message = client.get_iopub_msg(timeout=5)
        except Empty:
            if not manager.is_alive():
                raise RuntimeError("Kernel berhenti saat menjalankan sel.")
            continue
        if message["parent_header"].get("msg_id") != message_id:
            continue
        output(message)
        if message["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
            break
    while True:
        reply = client.get_shell_msg(timeout=15)
        if reply["parent_header"].get("msg_id") == message_id:
            if reply["content"]["status"] != "ok":
                raise RuntimeError(reply["content"].get("evalue", "Eksekusi sel gagal."))
            return


def execute_notebook(experiment, state):
    experiment_id = experiment["experiment_id"]
    notebook = nbformat.read(SUITE_DIR / experiment["notebook"], as_version=4)
    cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    flag = r"(?m)^JALANKAN_TRAINING = (?:False|True)$"
    if sum(len(re.findall(flag, source)) for source in cells) != 1:
        raise ValueError(f"Flag training notebook {experiment_id} berbeda dari rancangan launcher.")
    cells = [re.sub(flag, "JALANKAN_TRAINING = True", source) for source in cells]
    expected_steps = state["steps_total"]
    last_progress = 0.0
    with (LOG_DIR / f"{experiment_id}.log").open("a", encoding="utf-8", buffering=1) as log:
        def output(message):
            nonlocal last_progress
            content = message["content"]
            kind = message["msg_type"]
            if kind == "stream":
                message_text = content["text"]
                log.write(message_text.replace("\r", "\n"))
                for line in message_text.splitlines():
                    if line.startswith("Epoch ") and "macro F1" in line:
                        print(f"{experiment_id} | {line}", flush=True)
                if message_text.startswith("KERNEL_PID "):
                    state["kernel_pid"] = int(message_text.split()[1])
                    write_status(state)
            elif kind == "error":
                log.write("\n".join(content["traceback"]) + "\n")
            elif kind in {"display_data", "update_display_data"}:
                html = content.get("data", {}).get("text/html", "")
                progress = re.search(r"\[\s*(\d+)/" + str(expected_steps) + r"\b", html)
                now = time.monotonic()
                if progress and now - last_progress >= 10:
                    last_progress = now
                    state["steps_done"] = int(progress[1])
                    write_status(state)

        manager = KernelManager(kernel_name=KERNEL)
        client = None
        process = None
        try:
            manager.start_kernel(cwd=str(ROOT), env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"})
            process = manager.provisioner.process
            client = manager.client()
            client.start_channels()
            client.wait_for_ready(timeout=120)
            state["phase"] = "training"
            execute_cell(manager, client, "import os\nprint('KERNEL_PID', os.getpid())", output)
            for source in cells:
                execute_cell(manager, client, source, output)
        finally:
            if client is not None:
                client.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel()
            if process is not None and process.poll() is None:
                raise RuntimeError(f"Kernel {experiment_id} masih aktif setelah shutdown.")
            log.write(f"\nKernel {state.get('kernel_pid')} telah berhenti.\n")
            state["kernel_pid"] = None


def verify_result(path, experiment, protocol):
    result = read_result(path, experiment, protocol, RUN_TAG)
    checkpoint = checkpoint_path(result, path)
    verify_weights(path, result, allow_pruned=True)
    for artifact, field in [
        (checkpoint / "config.json", "model_config_sha256"),
        (path.parent / "validation_predictions.csv", "validation_predictions_sha256"),
    ]:
        if sha256(artifact) != result[field]:
            raise ValueError(f"Hash artefak berubah: {artifact}")
    return {
        "experiment_id": experiment["experiment_id"],
        "validation_macro_f1": result["validation"]["macro_f1"],
        "validation_neutral_f1": result["validation"]["neutral_f1"],
        "best_epoch": result["best_epoch"],
        "runtime_seconds": result["runtime_seconds"],
        "model_dir": checkpoint.relative_to(ROOT).as_posix(),
    }


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock = LOG_DIR / "active.lock"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    state = {"launcher_pid": os.getpid(), "phase": "starting", "completed": [], "kernel_pid": None}
    try:
        protocol = load_protocol()
        audit = json.loads((SUITE_DIR / "prepared/data_audit.json").read_text(encoding="utf-8"))
        batch = protocol["controls"]["train_batch_size"]
        steps_per_epoch = (audit["train_rows_smote"] + batch - 1) // batch
        for experiment in protocol["experiments"]:
            experiment_id = experiment["experiment_id"]
            path = SUITE_DIR / "outputs" / experiment_id / RUN_TAG / "results.json"
            state.update(experiment_id=experiment_id, phase="starting_kernel", steps_done=0,
                         steps_total=steps_per_epoch * experiment["epochs"])
            write_status(state)
            if not path.exists():
                if path.parent.exists():
                    raise FileExistsError(f"Folder berisi run yang terhenti. Simpan isinya sebelum mengulang: {path.parent}")
                print(f"{experiment_id} mulai", flush=True)
                execute_notebook(experiment, state)
            state["completed"].append(verify_result(path, experiment, protocol))
            state["retained_model"] = retain_best(RUN_TAG)
            export_validation(RUN_TAG)
            state.update(phase="kernel_closed", steps_done=state["steps_total"])
            write_status(state)
            print(f"{experiment_id} selesai, kernel ditutup", flush=True)
        summary, _ = export_validation(RUN_TAG)
        summary.to_csv(LOG_DIR / "validation_summary.csv", index=False)
        state.update(phase="complete", experiment_id=None)
        write_status(state)
    except BaseException as error:
        state.update(phase="failed", error=str(error))
        write_status(state)
        traceback.print_exc()
        raise
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
