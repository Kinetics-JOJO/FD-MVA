# -*- coding: utf-8 -*-
"""Build canonical train-only teacher assets from the read-only zero-shot labels.

Only the old *train* teacher file is read. Old dev/test teacher files and sealed
lockbox content are never read. QC uses conservative whole-session exclusion so
that both direct and contextual DP references to anomalous segments stay out of
training. All decision points and dev selection data use v1, scale=1.0 only.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "src"))

from mmedfd.gates.learned_gate import ACTIONS, RISK_DIMS  # noqa: E402
from scripts.rebuild.canonical import (  # noqa: E402
    _git_metadata, canonical_json_bytes, load_jsonl, sha256_bytes, sha256_file,
)

PROC = LAB / "data" / "processed"
REBUILD = PROC / "rebuild"


class TeacherAssetProtocolError(RuntimeError):
    pass


def anomaly_sessions_for_split(anomaly_ids: Iterable[str], split_ids: set[str]) -> set[str]:
    """Map release chat_id__seg_idx anomalies to sessions visible in this split."""
    return {seg_id.rsplit("__", 1)[0] for seg_id in anomaly_ids
            if seg_id.rsplit("__", 1)[0] in split_ids}


def dp_anomaly_links(dp: dict[str, Any], anomaly_ids: set[str]) -> set[str]:
    """Exact DP→segment links (current seg_idx and seg_end.next_seg_idx)."""
    cid = dp["chat_id"]
    indices = {dp.get("seg_idx"), (dp.get("context") or {}).get("next_seg_idx")}
    return {f"{cid}__{index}" for index in indices if index is not None
            and f"{cid}__{index}" in anomaly_ids}


def assert_teacher_chat_allowed(chat_id: str, train_ids: set[str],
                                forbidden_ids: set[str]) -> None:
    if chat_id in forbidden_ids or chat_id not in train_ids:
        raise TeacherAssetProtocolError(
            f"teacher chat is outside canonical train or explicitly forbidden: {chat_id}"
        )


def _label_payload(rec: dict[str, Any]) -> dict[str, Any]:
    source_identity = {
        "dp_id": rec["dp_id"], "action": rec["action"], "risk": rec["risk"],
    }
    return {
        "dp_id": rec["dp_id"], "chat_id": rec["chat_id"],
        "gap_scale": float(rec["gap_scale"]), "type": rec["type"], "anchor": rec["anchor"],
        "oracle": rec["oracle"], "action": rec["action"], "risk": rec["risk"],
        "parse_ok": bool(rec.get("parse_ok")), "fallback": bool(rec.get("fallback")),
        "retries": int(rec.get("retries", 0)),
        "observation": {"concept_hits": (rec.get("observation") or {}).get("concept_hits") or []},
        "canonical_split": "train", "qc_status": "anomaly_session_excluded_else_pass",
        "source_label_sha256": sha256_bytes(canonical_json_bytes(source_identity)),
    }


def build_teacher_assets(root: Path = LAB, output_root: Path = REBUILD, *,
                         write: bool = True) -> tuple[dict[str, Any], dict[str, bytes]]:
    proc = root / "data" / "processed"
    output_root = output_root.resolve()
    if output_root != (proc / "rebuild").resolve() and proc / "rebuild" not in output_root.parents:
        raise TeacherAssetProtocolError(f"output must stay under data/processed/rebuild: {output_root}")
    paths = {
        "old_train_teacher": proc / "llm_gate_labels_train_full.jsonl",
        "decision_points_v1": proc / "decision_points_full.jsonl",
        "tts_quality": proc / "tts_quality.json",
        "canonical_splits": proc / "rebuild" / "splits.json",
        "canonical_manifest": proc / "rebuild" / "manifest.json",
        "embedding_ids": proc / "dp_embeddings_ids.json",
    }
    splits = json.loads(paths["canonical_splits"].read_text(encoding="utf-8"))
    train_ids, dev_ids = set(splits["train"]), set(splits["dev"])
    forbidden_ids = dev_ids | set(splits["lockbox"])
    quality = json.loads(paths["tts_quality"].read_text(encoding="utf-8"))
    anomaly_ids = set(quality["anomalies"]["all_anomalous_seg_ids"])
    if len(anomaly_ids) != 10:
        raise TeacherAssetProtocolError(f"expected 10 release QC anomalies, got {len(anomaly_ids)}")
    qc_train_sessions = anomaly_sessions_for_split(anomaly_ids, train_ids)
    qc_dev_sessions = anomaly_sessions_for_split(anomaly_ids, dev_ids)
    embedding_ids = set(json.loads(paths["embedding_ids"].read_text(encoding="utf-8")))

    # Load only v1/scale=1.0 DPs belonging to new train/dev. Other rows are discarded.
    dp_by_id: dict[str, dict[str, Any]] = {}
    direct_anomaly_links = set()
    for dp in load_jsonl(paths["decision_points_v1"]):
        if float(dp["gap_scale"]) != 1.0:
            continue
        split = "train" if dp["chat_id"] in train_ids else "dev" if dp["chat_id"] in dev_ids else None
        if split is None:
            continue
        dp["canonical_split"] = split
        dp_by_id[dp["dp_id"]] = dp
        direct_anomaly_links.update(dp_anomaly_links(dp, anomaly_ids))

    counts: dict[str, int] = {
        "old_teacher_rows": 0,
        "candidate_new_train_rows_before_qc": 0,
        "qc_excluded_candidate_rows": 0,
        "missing_v1_dp": 0,
        "missing_embedding": 0,
        "invalid_or_fallback": 0,
    }
    kept_labels = []
    kept_train_dps = []
    for rec in load_jsonl(paths["old_train_teacher"]):
        counts["old_teacher_rows"] += 1
        cid = rec["chat_id"]
        if cid not in train_ids:
            continue  # old dev/lockbox assignments are not used
        assert_teacher_chat_allowed(cid, train_ids, forbidden_ids)
        counts["candidate_new_train_rows_before_qc"] += 1
        if cid in qc_train_sessions:
            counts["qc_excluded_candidate_rows"] += 1
            continue
        dp = dp_by_id.get(rec["dp_id"])
        if dp is None or dp["canonical_split"] != "train":
            counts["missing_v1_dp"] += 1
            continue
        if rec["dp_id"] not in embedding_ids:
            counts["missing_embedding"] += 1
            continue
        risk = rec.get("risk") or {}
        if (not rec.get("parse_ok") or rec.get("fallback")
                or rec.get("action") not in ACTIONS
                or any(risk.get(dim) is None for dim in RISK_DIMS)):
            counts["invalid_or_fallback"] += 1
            continue
        kept_labels.append(_label_payload(rec))
        kept_train_dps.append(dp)
    kept_labels.sort(key=lambda rec: rec["dp_id"])
    kept_train_dps.sort(key=lambda dp: dp["dp_id"])
    for rec in kept_labels:
        assert_teacher_chat_allowed(rec["chat_id"], train_ids, forbidden_ids | qc_train_sessions)
    if not kept_labels:
        raise TeacherAssetProtocolError("no usable canonical train teacher labels")

    dev_dps = [dp for dp in dp_by_id.values()
               if dp["canonical_split"] == "dev" and dp["chat_id"] not in qc_dev_sessions]
    dev_dps.sort(key=lambda dp: dp["dp_id"])
    if any(dp["chat_id"] not in dev_ids or dp["chat_id"] in qc_dev_sessions for dp in dev_dps):
        raise TeacherAssetProtocolError("dev DP isolation/QC failure")
    if any(dp["dp_id"] not in embedding_ids for dp in dev_dps):
        raise TeacherAssetProtocolError("dev DP embedding coverage failure")

    payloads = {
        "teacher_labels_train.jsonl": b"".join(canonical_json_bytes(rec) for rec in kept_labels),
        "teacher_decision_points_train.jsonl": b"".join(canonical_json_bytes(dp) for dp in kept_train_dps),
        "dev_decision_points.jsonl": b"".join(canonical_json_bytes(dp) for dp in dev_dps),
    }
    counts.update({
        "teacher_rows": len(kept_labels),
        "teacher_sessions": len({rec["chat_id"] for rec in kept_labels}),
        "teacher_dp_rows": len(kept_train_dps),
        "dev_dp_rows": len(dev_dps),
        "dev_sessions": len({dp["chat_id"] for dp in dev_dps}),
        "direct_anomaly_linked_dps_removed": sum(
            bool(dp_anomaly_links(dp, anomaly_ids)) for dp in dp_by_id.values()
        ),
    })
    if counts["teacher_rows"] != counts["teacher_dp_rows"]:
        raise TeacherAssetProtocolError("teacher/DP row counts differ")
    manifest = {
        "schema_version": "canonical-teacher-assets-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generated_command": "python scripts/rebuild/build_teacher_assets.py",
        "code_version": _git_metadata(root),
        "input_files": {name: str(path) for name, path in paths.items()},
        "input_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "output_sha256": {name: sha256_bytes(payload) for name, payload in payloads.items()},
        "counts": counts,
        "split_policy": {
            "train_sessions_from_old_teacher_before_qc": len({
                rec["chat_id"] for rec in load_jsonl(paths["old_train_teacher"])
                if rec["chat_id"] in train_ids
            }),
            "teacher_source": "old train zero-shot labels only",
            "old_dev_teacher_labels": "not read; dev uses programmatic counterfactuals only for checkpoint selection",
            "old_test_teacher_labels": "not read",
            "lockbox_content": "not read",
            "timeline_version": "v1_est_chars",
            "gap_scale": 1.0,
            "dev_v2_timeline_used": False,
        },
        "qc_policy": {
            "release_anomaly_segments": len(anomaly_ids),
            "train_anomaly_segments": sum(seg_id.rsplit("__", 1)[0] in qc_train_sessions for seg_id in anomaly_ids),
            "train_anomaly_sessions": len(qc_train_sessions),
            "dev_anomaly_segments": sum(seg_id.rsplit("__", 1)[0] in qc_dev_sessions for seg_id in anomaly_ids),
            "dev_anomaly_sessions": len(qc_dev_sessions),
            "strategy": "conservative whole-session exclusion after exact chat_id__seg_idx mapping",
            "dp_segment_mapping": "DP.seg_idx and DP.context.next_seg_idx map to release chat_id__seg_idx; all DPs in any anomaly session are then removed to include contextual references",
            "train_excluded_chat_ids": sorted(qc_train_sessions),
            "dev_excluded_chat_ids": sorted(qc_dev_sessions),
        },
        "old_checkpoint_loaded": False,
        "output_files": sorted(payloads),
    }
    manifest_bytes = canonical_json_bytes(manifest, pretty=True)
    payloads["teacher_assets_manifest.json"] = manifest_bytes
    payloads["teacher_assets_manifest.sha256"] = (sha256_bytes(manifest_bytes) + "\n").encode("ascii")
    if write:
        output_root.mkdir(parents=True, exist_ok=True)
        for name, payload in payloads.items():
            (output_root / name).write_bytes(payload)
    return manifest, payloads


def main() -> int:
    manifest, _ = build_teacher_assets()
    print(json.dumps({
        "counts": manifest["counts"],
        "split_policy": manifest["split_policy"],
        "qc_policy": manifest["qc_policy"],
        "output_sha256": manifest["output_sha256"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
