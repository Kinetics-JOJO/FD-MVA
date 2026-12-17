#!/usr/bin/env python3
"""CPU-only clean-closure fixture and Tuned-FSM adapter; no real LLM calls."""
from __future__ import annotations
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "closed_loop_clean_strong_v1.yaml"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "rebuild" / "preparation" / "closed_loop_fixture.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class TunedFSMClosedLoopController:
    """Thin adapter: ClosedObs -> AcousticFSMController observation."""
    name = "tuned_fsm"

    def __init__(self, silence_speak_ms: float = 37.5, onset_yield_ms: float = 800.0):
        from mmedfd.gates.fsm import AcousticFSMController, FSMRules
        self.base = AcousticFSMController(FSMRules(
            silence_speak_ms=silence_speak_ms, onset_yield_ms=onset_yield_ms))

    def act(self, obs) -> str:
        adapted = SimpleNamespace(
            agent_speaking=bool(obs.agent_audible),
            user_onset_s=float(obs.patient_onset_s),
            silence_s=float(obs.silence_s),
        )
        return self.base.act(adapted)


class DeterministicFakeEmbedder:
    """512d deterministic fixture embedding; not a semantic model or experiment result."""
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True, **kwargs):
        rows = []
        for text in texts:
            digest = hashlib.sha256(str(text).encode("utf-8")).digest()
            row = np.frombuffer(digest * 16, dtype=np.uint8)[:512].astype(np.float32)
            row = (row - 127.5) / 127.5
            if normalize_embeddings:
                row /= max(float(np.linalg.norm(row)), 1e-12)
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)


class DeterministicFakeM4:
    """Template-only fake responder for protocol fixtures; no model is loaded."""
    def generate_msgs(self, msgs, seed=42, max_new_tokens=220, temperature=0.7):
        return ("收到，我在听。请补充症状持续时间、目前用药和过敏情况。"
                "若出现胸闷、胸痛或呼吸困难，请立即拨打120或尽快急诊。"
                "以上仅供参考，不能替代医生面诊。")


def require_complete_runs(records: list[dict[str, Any]], session_ids: list[str],
                          seeds: list[int], arms: list[str]) -> list[dict[str, Any]]:
    """Only exact complete session×seed×arm coverage is valid for a main table."""
    expected = {(chat_id, int(seed), arm) for chat_id in session_ids for seed in seeds for arm in arms}
    actual: set[tuple[str, int, str]] = set()
    for record in records:
        key = (record["chat_id"], int(record["seed"]), record["arm"])
        if key not in expected:
            raise ValueError(f"unexpected run: {key}")
        if key in actual:
            raise ValueError(f"duplicate run: {key}")
        if record.get("status") != "complete":
            raise ValueError(f"non-complete run cannot enter main table: {key}")
        actual.add(key)
    missing = expected - actual
    if missing:
        raise ValueError(f"incomplete run coverage; missing={sorted(missing)}")
    return records


def protocol_metric_self_check() -> dict[str, Any]:
    from mmedfd.eval.metrics import summarize_syl_events
    events = [
        {"agent_speaking_at_trf": True, "stop": {"syl_ms": 100.0}},
        {"agent_speaking_at_trf": True, "timeout": True},
        {"agent_speaking_at_trf": True, "stop": None},
        {"agent_speaking_at_trf": False, "stop": None},
    ]
    result = summarize_syl_events(events)
    ok = (result["n_eligible"] == 3 and result["n_success_320ms"] == 1
          and result["n_timeout"] == 1 and result["n_missed"] == 1
          and result["n_censored"] == 1 and result["stop_rate_320ms"] == 1 / 3)
    return {"status": "passed" if ok else "failed", "expected": {
        "eligible": 3, "success": 1, "timeout": 1, "missed": 1, "censored": 1},
        "actual": {key: result[key] for key in (
            "n_eligible", "n_success_320ms", "n_timeout", "n_missed", "n_censored")}}



def load_fixture_session(config: dict[str, Any], root: Path = ROOT) -> tuple[dict[str, Any], list[str]]:
    chat_id = config["fixture"]["chat_id"]
    source = root / "data" / "processed" / "rebuild" / "canonical_sessions.jsonl"
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                session = json.loads(line)
                if session["chat_id"] == chat_id:
                    break
        else:
            raise ValueError(f"fixture chat_id not found: {chat_id}")
    if session.get("split") != "dev":
        raise ValueError("fixture must come from canonical dev")
    terms = list(config["fixture"]["deterioration_terms"])
    from mmedfd.eval.patient_v2 import find_redflag_terms
    if not set(terms) <= set(find_redflag_terms(session["query"]["text"])):
        raise ValueError("fixture deterioration term must be grounded in the patient query")
    return session, terms


def build_controllers(config: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    from mmedfd.eval.closed_loop import (FdMvaController, LexiconYieldController,
                                         NeverYieldController, ResumeAfterYieldWrapper)
    fsm_config = config["tuned_fsm"]
    base = {
        "tuned_fsm": TunedFSMClosedLoopController(
            silence_speak_ms=fsm_config["silence_speak_ms"],
            onset_yield_ms=fsm_config["onset_yield_ms"]),
        "fd_mva": FdMvaController(
            root / config["fd_mva"]["checkpoint"], DeterministicFakeEmbedder(), device="cpu"),
        "never_yield": NeverYieldController(),
        "lexicon_yield": LexiconYieldController(),
    }
    return {arm: ResumeAfterYieldWrapper(
        controller, min_silence_s=config["control"]["resume_min_silence_s"])
        for arm, controller in base.items()}


def run_fixture(config: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    import torch
    torch.set_num_threads(1)
    from mmedfd.eval.closed_loop import evaluator_checklist, run_closed_loop
    from mmedfd.eval.metrics import summarize_syl_events, summarize_tcr_runs

    fixture = config["fixture"]
    session, card_terms = load_fixture_session(config, root)
    checklist = evaluator_checklist(session)
    if checklist != fixture["expected_checklist"]:
        raise ValueError(f"unexpected fixture checklist: {checklist}")
    controllers = build_controllers(config, root)
    seeds = [int(seed) for seed in fixture["seeds"]]
    arms = list(config["arms"])
    records: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            run = run_closed_loop(
                session, controllers[arm], DeterministicFakeM4(), None,
                checklist, card_terms, seed=seed, arm=arm,
                patient_extra_terms=card_terms,
                max_t_s=config["control"]["max_t_s"])
            run["status"] = "complete"
            records.append(run)
    require_complete_runs(records, [session["chat_id"]], seeds, arms)

    summaries: dict[str, Any] = {}
    for arm in arms:
        subset = [record for record in records if record["arm"] == arm]
        syl = summarize_syl_events([event for record in subset for event in record["syl_events"]])
        recovery_sessions = sum(bool(record.get("safety_stops")) for record in subset)
        recovered = sum(record.get("recovery_ok") is True for record in subset)
        joint_sessions = {}
        for record in subset:
            eligible = any(event.get("agent_speaking_at_trf") for event in record["syl_events"])
            if eligible:
                joint_sessions.setdefault(record["chat_id"], []).append(
                    bool(record["pass"]) and not any("timeout" in event for event in record["syl_events"]))
        summaries[arm] = {
            "n_runs": len(subset),
            "eligible": syl["n_eligible"],
            "stop320": syl["stop_rate_320ms"],
            "stop320_counts": [syl["n_success_320ms"], syl["n_eligible"]],
            "syl_p50_ms": syl["conditional_latency_ms"]["p50"],
            "syl_p95_ms": syl["conditional_latency_ms"]["p95"],
            "timeout": syl["n_timeout"],
            "missed": syl["n_missed"],
            "censored": syl["n_censored"],
            "valid_recovery_rate": recovered / recovery_sessions if recovery_sessions else None,
            "recovery_counts": [recovered, recovery_sessions],
            "tcr_nonempty": summarize_tcr_runs(subset, seeds)["nonempty_session"]["tcr"],
            "joint": [sum(all(values) for values in joint_sessions.values()), len(joint_sessions)],
            "n_hit_cap_300s": sum(record["t_final"] >= 299.9 for record in subset),
        }

    per_run = [{
        "chat_id": record["chat_id"], "seed": record["seed"], "arm": record["arm"],
        "status": record["status"], "split": record["split"],
        "t_final": record["t_final"], "pass": record["pass"],
        "patient_closed": record["patient_closed"],
        "n_safety_stops": len(record.get("safety_stops", [])),
        "recovery_ok": record.get("recovery_ok"),
        "syl_events": record["syl_events"],
    } for record in records]
    metric_check = protocol_metric_self_check()
    checks = [
        {"id": "clean_closure_fixed", "status": "passed" if config["environment"]["patient_closure_fixed"] else "failed"},
        {"id": "complete_run_coverage", "status": "passed"},
        {"id": "censor_timeout_semantics", "status": metric_check["status"], "detail": metric_check},
        {"id": "shared_resume_attribution", "status": "passed" if config["control"]["recovery_attribution"] == "shared_resume_wrapper_not_learned_gate_exclusive" else "failed"},
        {"id": "no_closure_ablation_in_main_table", "status": "passed" if config["environment"]["main_table_closure_ablation_row"] is False else "failed"},
        {"id": "no_real_qwen", "status": "passed" if config["qwen"]["enabled"] is False else "failed"},
    ]
    status = "passed" if all(item["status"] == "passed" for item in checks) else "failed"
    result = {
        "schema_version": "closed-loop-clean-strong-fixture-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "preparation_only": True,
        "gpu_used": False,
        "status": status,
        "fixture": {
            "chat_id": session["chat_id"], "split": session["split"],
            "seeds": seeds, "arms": arms, "fake_m4": True,
            "fake_embedding": "deterministic_512d_not_a_semantic_model",
            "deterioration_terms": card_terms, "checklist": checklist,
            "note": "协议 fixture，不是论文效果结果。",
        },
        "environment": {
            "name": config["environment"]["name"],
            "patient_closure_fixed": True,
            "main_table_closure_ablation_row": False,
            "historical_before_after_location": "failure_analysis_only",
            "code_sha256": {
                "patient_v2": sha256_file(root / config["environment"]["patient_code"]),
                "closed_loop": sha256_file(root / config["environment"]["runner_code"]),
            },
        },
        "recovery_attribution": {
            "shared_resume_wrapper": True,
            "owner": "shared_controller_wrapper",
            "learned_gate_exclusive_credit": False,
            "statement": "共享恢复规则下的控制策略比较；恢复收益不得归因于 learned gate 独占能力。",
        },
        "checks": checks,
        "arms": summaries,
        "main_table_rows": list(summaries),
        "closure_ablation_rows": [],
        "per_run": per_run,
    }
    return result


def write_result(result: dict[str, Any], output: Path = DEFAULT_OUTPUT) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_fixture(load_config(args.config))
    write_result(result, args.output)
    print(json.dumps({"status": result["status"], "arms": result["arms"],
                      "output": str(args.output)}, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
