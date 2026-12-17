# -*- coding: utf-8 -*-
"""Train three canonical learned gates on CPU with frozen dev-only selection.

No existing checkpoint is loaded. Only canonical train teacher/DP rows are used
for optimization; dev v1/scale=1.0 counterfactuals are used solely for checkpoint
and seed selection. Test/lockbox teacher labels and v2 timelines are not read.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "src"))

from mmedfd.data.timeline import load_redflag_lexicon  # noqa: E402
from mmedfd.gates.learned_gate import (  # noqa: E402
    ACTIONS, RISK_DIMS, bernoulli_kl, build_model, decide_cost,
    estimate_action_risk_matrix, evidence_vector,
)
from mmedfd.gates.llm_gate import build_observation, score_predictions  # noqa: E402
from scripts.rebuild.canonical import (  # noqa: E402
    _git_metadata, canonical_json_bytes, load_jsonl, sha256_bytes, sha256_file,
)

PROC = LAB / "data" / "processed"
REBUILD = PROC / "rebuild"
MODEL_OUT = LAB / "models" / "rebuild"
SEEDS = [42, 43, 44]
MODEL_CONFIG = {
    "d_model": 256, "n_layers": 2, "n_heads": 8, "ffn": 1024,
    "emb_in": 512, "emb_token": 128, "dropout": 0.1, "risk_per_action": False,
}
SELECTION_PROTOCOL = {
    "name": "rebuild-dev-v1-scale1-lexicographic-v1",
    "metric_order": [
        "dev.cost_decode.TAA descending",
        "dev.action_decode.TAA descending",
        "dev.cost_decode.MissedYield ascending",
        "dev.cost_decode.FBR ascending",
        "seed ascending",
    ],
    "within_seed_checkpoint": "same metric order over epochs",
    "timeline": "v1_est_chars scale=1.0 for train and dev",
    "dev_teacher_labels_used": False,
    "test_or_lockbox_used": False,
}


class GateTrainingProtocolError(RuntimeError):
    pass


def selection_key(metrics: dict[str, Any], seed: int) -> tuple:
    cost, action = metrics["cost_decode"], metrics["action_decode"]
    return (-float(cost["TAA"]), -float(action["TAA"]),
            float(cost["MissedYield"]), float(cost["FBR"]), int(seed))


def prepare_gate_data(root: Path = LAB) -> dict[str, Any]:
    proc = root / "data" / "processed"
    rebuild = proc / "rebuild"
    paths = {
        "teacher_labels": rebuild / "teacher_labels_train.jsonl",
        "teacher_dps": rebuild / "teacher_decision_points_train.jsonl",
        "dev_dps": rebuild / "dev_decision_points.jsonl",
        "teacher_manifest": rebuild / "teacher_assets_manifest.json",
        "embeddings": proc / "dp_embeddings.npy",
        "embedding_ids": proc / "dp_embeddings_ids.json",
        "timelines_v1": proc / "timelines_full" / "scale_1" / "timelines.jsonl",
        "redflag_lexicon": root / "data" / "lexicon" / "redflag.txt",
        "canonical_splits": rebuild / "splits.json",
    }
    labels = {rec["dp_id"]: rec for rec in load_jsonl(paths["teacher_labels"])}
    train_dps = load_jsonl(paths["teacher_dps"])
    dev_dps = load_jsonl(paths["dev_dps"])
    splits = json.loads(paths["canonical_splits"].read_text(encoding="utf-8"))
    train_ids, dev_ids = set(splits["train"]), set(splits["dev"])
    if any(dp["chat_id"] not in train_ids or dp["chat_id"] in dev_ids for dp in train_dps):
        raise GateTrainingProtocolError("train DP split violation")
    if any(dp["chat_id"] not in dev_ids or dp["chat_id"] in train_ids for dp in dev_dps):
        raise GateTrainingProtocolError("dev DP split violation")
    if set(labels) != {dp["dp_id"] for dp in train_dps}:
        raise GateTrainingProtocolError("teacher and train DP IDs differ")

    embedding_ids = json.loads(paths["embedding_ids"].read_text(encoding="utf-8"))
    emb_by_id = {dp_id: index for index, dp_id in enumerate(embedding_ids)}
    embeddings = np.load(paths["embeddings"], mmap_mode="r")
    timelines = {}
    allowed_ids = train_ids | dev_ids
    with paths["timelines_v1"].open(encoding="utf-8") as handle:
        for line in handle:
            timeline = json.loads(line)
            if timeline["chat_id"] in allowed_ids:
                timelines[timeline["chat_id"]] = timeline
    lexicon = load_redflag_lexicon(paths["redflag_lexicon"])

    def observation(dp):
        timeline = timelines.get(dp["chat_id"])
        if timeline is None or timeline.get("duration_source") != "est_chars":
            raise GateTrainingProtocolError(f"missing/wrong v1 timeline for {dp['chat_id']}")
        return build_observation(dp, timeline, lexicon)

    train_arrays: dict[str, list] = {key: [] for key in
        ("evid", "emb", "teacher_risk", "teacher_action", "oracle", "cf", "dp_ids")}
    for dp in train_dps:
        rec = labels[dp["dp_id"]]
        if dp["dp_id"] not in emb_by_id:
            raise GateTrainingProtocolError(f"missing train embedding {dp['dp_id']}")
        risk = rec["risk"]
        teacher_action = rec["action"]
        cf = dp["counterfactual"][teacher_action]
        train_arrays["evid"].append(evidence_vector(dp, observation(dp)))
        train_arrays["emb"].append(np.asarray(embeddings[emb_by_id[dp["dp_id"]]], dtype=np.float32))
        train_arrays["teacher_risk"].append([float(risk[dim]) for dim in RISK_DIMS])
        train_arrays["teacher_action"].append(ACTIONS.index(teacher_action))
        train_arrays["oracle"].append(ACTIONS.index(dp["oracle"]))
        train_arrays["cf"].append([float(cf[dim]) for dim in RISK_DIMS])
        train_arrays["dp_ids"].append(dp["dp_id"])

    dev_arrays: dict[str, list] = {key: [] for key in ("evid", "emb", "dp_ids")}
    for dp in dev_dps:
        if dp["dp_id"] not in emb_by_id:
            raise GateTrainingProtocolError(f"missing dev embedding {dp['dp_id']}")
        dev_arrays["evid"].append(evidence_vector(dp, observation(dp)))
        dev_arrays["emb"].append(np.asarray(embeddings[emb_by_id[dp["dp_id"]]], dtype=np.float32))
        dev_arrays["dp_ids"].append(dp["dp_id"])

    train = {
        "evid": np.asarray(train_arrays["evid"], dtype=np.float32),
        "emb": np.asarray(train_arrays["emb"], dtype=np.float32),
        "teacher_risk": np.asarray(train_arrays["teacher_risk"], dtype=np.float32),
        "teacher_action": np.asarray(train_arrays["teacher_action"], dtype=np.int64),
        "oracle": np.asarray(train_arrays["oracle"], dtype=np.int64),
        "cf": np.asarray(train_arrays["cf"], dtype=np.float32),
        "dp_ids": train_arrays["dp_ids"],
    }
    dev = {
        "evid": np.asarray(dev_arrays["evid"], dtype=np.float32),
        "emb": np.asarray(dev_arrays["emb"], dtype=np.float32),
        "dp_ids": dev_arrays["dp_ids"],
    }
    coupling = estimate_action_risk_matrix(
        train_dps, [ACTIONS[index] for index in train["teacher_action"]]
    )
    input_hashes = {name: sha256_file(path) for name, path in paths.items()}
    train_id_hash = sha256_bytes("\n".join(train["dp_ids"]).encode("utf-8"))
    dev_id_hash = sha256_bytes("\n".join(dev["dp_ids"]).encode("utf-8"))
    data_hash = sha256_bytes(canonical_json_bytes({
        "input_sha256": input_hashes, "train_dp_ids_sha256": train_id_hash,
        "dev_dp_ids_sha256": dev_id_hash,
        "timeline": "v1_est_chars scale=1.0",
    }))
    return {
        "train": train, "dev": dev, "train_dps": train_dps, "dev_dps": dev_dps,
        "coupling": coupling, "input_sha256": input_hashes,
        "train_dp_ids_sha256": train_id_hash, "dev_dp_ids_sha256": dev_id_hash,
        "data_hash": data_hash, "paths": paths,
        "counts": {"train": len(train["dp_ids"]), "dev": len(dev["dp_ids"]),
                   "train_sessions": len({dp["chat_id"] for dp in train_dps}),
                   "dev_sessions": len({dp["chat_id"] for dp in dev_dps})},
    }


def evaluate(model, dev: dict[str, Any], dev_dps: list[dict[str, Any]],
             coupling: np.ndarray, lam: dict[str, float], action_weight: float) -> dict[str, Any]:
    import torch
    model.eval()
    risks, logits = [], []
    with torch.inference_mode():
        for start in range(0, len(dev["dp_ids"]), 1024):
            evid = torch.from_numpy(dev["evid"][start:start + 1024]).cpu()
            emb = torch.from_numpy(dev["emb"][start:start + 1024]).cpu()
            output = model(evid, emb)
            risks.append(output["risk"].cpu().numpy())
            logits.append(output["action_logits"].cpu().numpy())
    risk = np.concatenate(risks)
    action_logits = np.concatenate(logits)
    pred_cost = decide_cost(risk, action_logits, lam, coupling, action_weight)
    pred_action = action_logits.argmax(axis=-1)
    cost_preds = {dp_id: ACTIONS[index] for dp_id, index in zip(dev["dp_ids"], pred_cost)}
    action_preds = {dp_id: ACTIONS[index] for dp_id, index in zip(dev["dp_ids"], pred_action)}
    model.train()
    return {
        "cost_decode": score_predictions(dev_dps, cost_preds),
        "action_decode": score_predictions(dev_dps, action_preds),
        "n_dev": len(dev_dps),
    }


def train_one_seed(seed: int, data: dict[str, Any], *, epochs: int, batch_size: int,
                   lr: float, beta: float, w_act: float, action_weight: float,
                   output_root: Path = MODEL_OUT) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    if torch.cuda.is_available():
        # Availability is not used; the explicit CPU device below is the hard boundary.
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    device = torch.device("cpu")
    out_dir = output_root / f"gate_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    lam = {"missed_yield": 8.0, "false_yield": 4.0,
           "dead_air": 1.0, "speak_over_concept": 2.0}
    config = {
        "schema_version": "rebuild-gate-config-v1", "seed": seed, "device": "cpu",
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": 0.01,
        "beta": beta, "w_act": w_act, "action_weight": action_weight,
        "model_config": MODEL_CONFIG, "lam": lam,
        "selection_protocol": SELECTION_PROTOCOL,
        "selection_protocol_sha256": sha256_bytes(canonical_json_bytes(SELECTION_PROTOCOL)),
        "data_hash": data["data_hash"], "input_sha256": data["input_sha256"],
        "train_dp_ids_sha256": data["train_dp_ids_sha256"],
        "dev_dp_ids_sha256": data["dev_dp_ids_sha256"],
        "counts": data["counts"], "code_version": _git_metadata(LAB),
        "old_checkpoint_loaded": False,
    }
    config_bytes = canonical_json_bytes(config, pretty=True)
    config_hash = sha256_bytes(config_bytes)
    (out_dir / "config.json").write_bytes(config_bytes)

    model = build_model(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    train = data["train"]
    evid = torch.from_numpy(train["evid"]).to(device)
    emb = torch.from_numpy(train["emb"]).to(device)
    teacher_risk = torch.from_numpy(train["teacher_risk"]).to(device)
    teacher_cf = torch.from_numpy(train["cf"]).to(device)
    oracle = torch.from_numpy(train["oracle"]).to(device)
    n = len(evid)
    best_key = None
    best_state = best_optimizer = None
    best_epoch = 0
    best_metrics = None
    started = time.time()

    with (out_dir / "train_log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            permutation = np.random.permutation(n)
            totals = np.zeros(4, dtype=float)
            batches = 0
            model.train()
            for start in range(0, n, batch_size):
                indices = permutation[start:start + batch_size]
                index_tensor = torch.from_numpy(indices).to(device)
                output = model(evid[index_tensor], emb[index_tensor])
                loss_kl = bernoulli_kl(teacher_risk[index_tensor], output["risk"])
                loss_bce = F.binary_cross_entropy(output["risk"], teacher_cf[index_tensor])
                loss_ce = F.cross_entropy(output["action_logits"], oracle[index_tensor])
                loss = loss_kl + beta * loss_bce + w_act * loss_ce
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals += [loss.item(), loss_kl.item(), loss_bce.item(), loss_ce.item()]
                batches += 1
            metrics = evaluate(model, data["dev"], data["dev_dps"],
                               data["coupling"], lam, action_weight)
            row = {
                "event": "epoch", "epoch": epoch,
                "train_total": round(float(totals[0] / batches), 6),
                "train_kl": round(float(totals[1] / batches), 6),
                "train_bce": round(float(totals[2] / batches), 6),
                "train_ce": round(float(totals[3] / batches), 6),
                "dev": metrics, "elapsed_s": round(time.time() - started, 3),
            }
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(f"[seed {seed}][epoch {epoch:02d}] loss={row['train_total']:.4f} "
                  f"dev cost TAA={metrics['cost_decode']['TAA']:.4f} "
                  f"action TAA={metrics['action_decode']['TAA']:.4f} "
                  f"MY={metrics['cost_decode']['MissedYield']:.4f}", flush=True)
            key = selection_key(metrics, seed)
            if best_key is None or key < best_key:
                best_key = key
                best_epoch = epoch
                best_metrics = metrics
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
                best_optimizer = copy.deepcopy(optimizer.state_dict())
        final_row = {"event": "seed_complete", "best_epoch": best_epoch,
                     "best_dev": best_metrics, "wall_time_s": round(time.time() - started, 3)}
        log.write(json.dumps(final_row, ensure_ascii=False) + "\n")

    if best_state is None or best_metrics is None:
        raise GateTrainingProtocolError(f"no checkpoint produced for seed {seed}")
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer)
    checkpoint = {
        "checkpoint_schema": "rebuild-gate-checkpoint-v1",
        "model": best_state, "optimizer": best_optimizer,
        "model_config": MODEL_CONFIG, "epoch": best_epoch,
        "lam": lam, "coupling": data["coupling"].tolist(), "action_weight": action_weight,
        "config": config, "config_hash": config_hash,
        "data_hash": data["data_hash"], "input_sha256": data["input_sha256"],
        "train_dp_ids_sha256": data["train_dp_ids_sha256"],
        "dev_dp_ids_sha256": data["dev_dp_ids_sha256"],
        "selection_protocol": SELECTION_PROTOCOL,
        "selection_protocol_sha256": config["selection_protocol_sha256"],
        "dev_metrics": best_metrics, "seed": seed, "device": "cpu",
        "old_checkpoint_loaded": False,
    }
    checkpoint_path = out_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    (out_dir / "checkpoint.sha256").write_text(checkpoint_hash + "\n", encoding="ascii")
    dev_payload = {
        "seed": seed, "best_epoch": best_epoch, "dev": best_metrics,
        "checkpoint_sha256": checkpoint_hash, "config_hash": config_hash,
        "data_hash": data["data_hash"], "selection_protocol": SELECTION_PROTOCOL,
        "wall_time_s": round(time.time() - started, 3),
    }
    (out_dir / "dev_metrics.json").write_bytes(canonical_json_bytes(dev_payload, pretty=True))
    record = {
        "seed": seed, "best_epoch": best_epoch, "dev": best_metrics,
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "config_path": str(out_dir / "config.json"), "config_sha256": sha256_file(out_dir / "config.json"),
        "train_log_path": str(out_dir / "train_log.jsonl"),
        "train_log_sha256": sha256_file(out_dir / "train_log.jsonl"),
        "dev_metrics_path": str(out_dir / "dev_metrics.json"),
        "dev_metrics_sha256": sha256_file(out_dir / "dev_metrics.json"),
        "config_hash": config_hash, "data_hash": data["data_hash"],
        "old_checkpoint_loaded": False,
    }
    (out_dir / "seed_record.json").write_bytes(canonical_json_bytes(record, pretty=True))
    return record


def verify_selection_artifacts(selection_path: Path) -> dict[str, Any]:
    """Hash/record reconciliation without loading any checkpoint."""
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    records = selection["seeds"]
    if [record["seed"] for record in records] != SEEDS:
        raise GateTrainingProtocolError("expected exactly seeds 42,43,44 in order")
    for record in records:
        for path_key, hash_key in (
            ("checkpoint_path", "checkpoint_sha256"), ("config_path", "config_sha256"),
            ("train_log_path", "train_log_sha256"), ("dev_metrics_path", "dev_metrics_sha256"),
        ):
            if sha256_file(record[path_key]) != record[hash_key]:
                raise GateTrainingProtocolError(f"hash mismatch: {path_key} seed {record['seed']}")
        dev_payload = json.loads(Path(record["dev_metrics_path"]).read_text(encoding="utf-8"))
        if dev_payload["dev"] != record["dev"] or dev_payload["checkpoint_sha256"] != record["checkpoint_sha256"]:
            raise GateTrainingProtocolError(f"dev record mismatch for seed {record['seed']}")
        if record["old_checkpoint_loaded"] is not False:
            raise GateTrainingProtocolError("old checkpoint lineage violation")
    selected = min(records, key=lambda record: selection_key(record["dev"], record["seed"]))
    if selected["seed"] != selection["selected_seed"]:
        raise GateTrainingProtocolError("frozen selection rule selects a different seed")
    if selected["checkpoint_sha256"] != selection["selected_checkpoint_sha256"]:
        raise GateTrainingProtocolError("selected checkpoint hash mismatch")
    if sha256_file(selection["gate_best_path"]) != selected["checkpoint_sha256"]:
        raise GateTrainingProtocolError("gate_best is not the selected checkpoint")
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--w-act", type=float, default=1.0)
    parser.add_argument("--action-weight", type=float, default=1.0)
    args = parser.parse_args()
    if args.epochs < 1:
        raise GateTrainingProtocolError("epochs must be positive")
    data = prepare_gate_data()
    print(f"[data] {data['counts']} data_hash={data['data_hash']} device=cpu", flush=True)
    records = [train_one_seed(seed, data, epochs=args.epochs, batch_size=args.batch_size,
                              lr=args.lr, beta=args.beta, w_act=args.w_act,
                              action_weight=args.action_weight) for seed in SEEDS]
    selected = min(records, key=lambda record: selection_key(record["dev"], record["seed"]))
    gate_best = MODEL_OUT / "gate_best.pt"
    shutil.copyfile(selected["checkpoint_path"], gate_best)
    selection = {
        "schema_version": "rebuild-gate-selection-v1",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "selection_protocol": SELECTION_PROTOCOL,
        "selection_protocol_sha256": sha256_bytes(canonical_json_bytes(SELECTION_PROTOCOL)),
        "data_hash": data["data_hash"], "input_sha256": data["input_sha256"],
        "seeds": records, "selected_seed": selected["seed"],
        "selected_checkpoint_path": selected["checkpoint_path"],
        "selected_checkpoint_sha256": selected["checkpoint_sha256"],
        "gate_best_path": str(gate_best), "gate_best_sha256": sha256_file(gate_best),
        "selected_dev": selected["dev"], "selected_epoch": selected["best_epoch"],
        "old_checkpoint_loaded": False, "old_checkpoint_paths_read": [],
        "code_version": _git_metadata(LAB),
    }
    selection_path = MODEL_OUT / "gate_selection.json"
    selection_path.write_bytes(canonical_json_bytes(selection, pretty=True))
    (MODEL_OUT / "gate_selection.sha256").write_text(
        sha256_file(selection_path) + "\n", encoding="ascii"
    )
    verify_selection_artifacts(selection_path)
    print(json.dumps({"selected_seed": selected["seed"], "selected_epoch": selected["best_epoch"],
                      "selected_dev": selected["dev"],
                      "selected_checkpoint_sha256": selected["checkpoint_sha256"],
                      "selection": str(selection_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
