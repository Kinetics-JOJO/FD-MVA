#!/usr/bin/env python3
"""Validate and export the FD-MVA method-identity registry (CPU only)."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "method_identity_v1.yaml"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "rebuild" / "preparation" / "method_identity_audit.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("method identity config must be a mapping")
    return value


def audit_identity(config: dict[str, Any], root: Path = ROOT, require_local_assets: bool = True) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(check_id: str, ok: bool, detail: str) -> None:
        checks.append({"id": check_id, "status": "passed" if ok else "failed", "detail": detail})

    arms = config.get("arms") or {}
    required = set(config.get("required_arms") or [])
    check("required_arms", required == set(arms) and len(required) == 5,
          f"required={sorted(required)}, actual={sorted(arms)}")

    prefix = arms.get("sid_prefix_length", {})
    identity_text = " ".join(str(prefix.get(key, "")) for key in ("display_name", "role", "decode")).lower()
    forbidden = [term for term in prefix.get("forbidden_identity_terms", [])
                 if str(term).lower() in identity_text]
    check("generic_identity", not forbidden and prefix.get("checkpoint") is None,
          f"forbidden_matches={forbidden}; length/dwell is not semantic or fd_mva_r0")

    closed = arms.get("closed_loop_gate", {})
    latency = arms.get("latency_gate", {})
    distinct = (closed.get("checkpoint") != latency.get("checkpoint")
                and closed.get("checkpoint_sha256") != latency.get("checkpoint_sha256"))
    check("checkpoint_separation", distinct,
          "closed-loop and latency checkpoints must differ in path and digest")

    actual_hashes: dict[str, str | None] = {}
    for name in ("closed_loop_gate", "latency_gate"):
        arm = arms.get(name, {})
        checkpoint = arm.get("checkpoint")
        actual = None
        exists = bool(checkpoint) and (root / checkpoint).is_file()
        if exists:
            actual = sha256_file(root / checkpoint)
        actual_hashes[name] = actual
        expected = arm.get("checkpoint_sha256")
        check(f"{name}_checkpoint_hash", (exists and actual == expected) if require_local_assets else (not require_local_assets or (exists and actual == expected)),
              (f"expected={expected}, actual={actual}" if require_local_assets else "static audit: external checkpoint not read; verify with strict mode after model preparation"))
        config_path = arm.get("config")
        config_ok = bool(config_path) and (root / config_path).is_file()
        if config_ok and arm.get("config_sha256"):
            config_ok = sha256_file(root / config_path) == arm["config_sha256"]
        check(f"{name}_config_hash", config_ok if require_local_assets else True,
              (f"config={config_path}" if require_local_assets else "static audit: external model config not read"))

    check("decode_separation",
          closed.get("model_config", {}).get("risk_per_action") is False
          and latency.get("model_config", {}).get("risk_per_action") is True
          and closed.get("decode") != latency.get("decode"),
          "closed-loop uses v1 cost approximation; latency uses v2 action argmax")

    fast = config.get("runtime_fast_path", {})
    check("fast_path_exact_trie",
          fast.get("implementation") == "mmedfd.metrics.hcwer.extract_concepts"
          and fast.get("edit_distance") == 0
          and fast.get("is_lexical_guard") is False
          and fast.get("supports_one_edit") is False,
          "runtime fast path is exact extract_concepts, not 1-edit and not LexicalGuard")
    ct = fast.get("sensevoice_c_t", {})
    check("sensevoice_confidence_placeholder",
          ct.get("value") == 1.0 and ct.get("placeholder") is True
          and ct.get("used_as_measured_confidence") is False,
          "SenseVoice c_t=1.0 must remain an explicit placeholder")

    teacher_checks = []
    for name in ("closed_loop_gate", "latency_gate"):
        training = arms.get(name, {}).get("training_assets", {})
        teacher_checks.append(training.get("teacher_revision") == "unknown"
                              and training.get("teacher_revision_policy") == "unknown_required_no_inheritance")
    check("teacher_revision_unknown", all(teacher_checks),
          "unrecoverable teacher revisions must stay unknown; no borrowing from SID/current cache")

    qwen = arms.get("sid_qwen", {})
    revision = str(qwen.get("model_revision", ""))
    checkpoint = str(qwen.get("checkpoint", ""))
    check("sid_qwen_revision", len(revision) == 40 and revision in checkpoint,
          "SID Qwen uses a full immutable revision present in its local snapshot path")


    guard = arms.get("guard_offline", {})
    guard_training = guard.get("training_assets", {})
    guard_inputs = guard.get("inputs", {})
    check("guard_offline_boundary",
          guard.get("role") == "offline_guard_evaluation_pipeline"
          and guard_inputs.get("realtime_fast_path") is False
          and guard_inputs.get("word_confidence") == "required"
          and guard_training.get("semantic_revision") == "unknown"
          and guard_training.get("semantic_revision_policy") == "unknown_required_no_inheritance",
          "offline Guard requires word probabilities and must not inherit a semantic revision")

    workpoint = guard.get("workpoint")
    workpoint_ok = bool(workpoint) and (root / workpoint).is_file()
    if workpoint_ok:
        workpoint_ok = sha256_file(root / workpoint) == guard.get("workpoint_sha256")
    check("guard_workpoint_hash", workpoint_ok, f"workpoint={workpoint}")

    split_ok = (
        closed.get("training_assets", {}).get("train_decision_points") == 7292
        and latency.get("training_assets", {}).get("train_decision_points") == 9181
        and closed.get("data_split", {}).get("lockbox_used_for_training_or_selection") is False
        and guard.get("data_split", {}).get("train_sessions") == 1011
        and guard.get("data_split", {}).get("dev_sessions") == 128
        and guard.get("data_split", {}).get("lockbox_sessions") == 126
    )
    check("training_and_split_lineage", split_ok,
          "training counts, selection split and Guard train/dev/lockbox roles must remain explicit")

    status = "passed" if all(item["status"] == "passed" for item in checks) else "failed"
    return {
        "schema_version": "method-identity-audit-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_only": True,
        "gpu_used": False,
        "status": status,
        "local_assets_verified": require_local_assets,
        "asset_verification": "complete" if require_local_assets else "static_only_external_assets_pending",
        "summary": {
            "n_checks": len(checks),
            "n_passed": sum(item["status"] == "passed" for item in checks),
            "n_failed": sum(item["status"] == "failed" for item in checks),
        },
        "checks": checks,
        "actual_checkpoint_sha256": actual_hashes,
        "arms": arms,
        "runtime_fast_path": fast,
    }


def write_audit(result: dict[str, Any], output: Path = DEFAULT_OUTPUT) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--allow-missing-assets", action="store_true", help="run static checks only; never claims checkpoint verification")
    args = parser.parse_args()
    result = audit_identity(load_config(args.config), require_local_assets=not args.allow_missing_assets)
    write_audit(result, args.output)
    print(json.dumps({"status": result["status"], "summary": result["summary"],
                      "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
