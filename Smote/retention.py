"""Keep the current validation winner and preserve metrics for every completed run."""

import json

from artefak import sha256

from .data import load_protocol
from .reporting import checkpoint_path, read_result, run_paths


def prune_marker(path, result):
    return {"results_sha256": sha256(path), "model_sha256": result["model_sha256"]}


def verify_weights(path, result, allow_pruned=False):
    checkpoint = checkpoint_path(result, path)
    weights = checkpoint / "model.safetensors"
    if weights.is_file():
        if weights.is_symlink() or sha256(weights) != result["model_sha256"]:
            raise ValueError(f"Bobot berbeda dari hasil training: {weights}")
    else:
        marker = path.parent / "weights_pruned.json"
        if not allow_pruned or not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != prune_marker(path, result):
            raise FileNotFoundError(f"Bobot checkpoint tidak ditemukan: {weights}")
    return weights


def retain_best(run_tag="run_01"):
    protocol = load_protocol()
    completed = [(read_result(path, spec, protocol, run_tag), path)
                 for spec, path in run_paths(protocol, run_tag) if path.is_file()]
    if not completed:
        return None
    winner, winner_path = min(completed, key=lambda pair: (
        -pair[0]["validation"]["macro_f1"], pair[0]["config"]["experiment_id"],
    ))
    verify_weights(winner_path, winner)
    for result, path in completed:
        if path == winner_path:
            continue
        weights = verify_weights(path, result, allow_pruned=True)
        if weights.is_file():
            marker = path.parent / "weights_pruned.json"
            marker.write_text(json.dumps(prune_marker(path, result), indent=2), encoding="utf-8")
            weights.unlink()
    return winner["config"]["experiment_id"]
