#!/usr/bin/env python3
"""Real Qwen3-4B clean-closure Tuned-FSM experiment, GPU0 only."""
from __future__ import annotations
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import argparse
import hashlib
import json
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "closed_loop_strong_fsm_v1.yaml"
import sys
sys.path.insert(0, str(ROOT))
from scripts.rebuild.closed_loop_strong_baselines import (
    TunedFSMClosedLoopController, require_complete_runs)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha_bytes(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def paths(config: dict[str, Any]) -> dict[str, Path]:
    out = config["outputs"]
    output_root = ROOT / out["root"]
    result = {key: output_root / value for key, value in out.items() if key not in {"root", "report"}}
    result["report"] = ROOT / out["report"]
    return result


def file_manifest(path: Path) -> dict[str, Any]:
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": sha_file(path)}


def git_last_commit(paths_: list[str]) -> str:
    return subprocess.check_output([
        "git", "log", "-1", "--format=%H", "--", *paths_], cwd=ROOT, text=True).strip()


def load_protocol(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    prereg = load_json(ROOT / config["protocol"]["preregistration"])
    sessions = {}
    with (ROOT / config["protocol"]["canonical_sessions"]).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                session = json.loads(line)
                if session["chat_id"] in set(prereg["session_ids"]):
                    sessions[session["chat_id"]] = session
    return prereg, sessions, prereg["deterioration_cards"]


def run_input_hash(session: dict[str, Any], card: dict[str, Any], checklist: list[str],
                   terms: list[str], seed: int, config: dict[str, Any],
                   prereg_sha: str, environment_sha: str) -> str:
    p = config["protocol"]
    return sha_bytes({
        "chat_id": session["chat_id"], "seed": int(seed),
        "session_sha256": sha_bytes(session), "prereg_sha256": prereg_sha,
        "card_terms": card["terms"], "card_synthetic": card["synthetic"],
        "checklist": checklist, "redflag_terms": terms,
        "micro_step_s": p["micro_step_s"], "chars_per_second": p["chars_per_second"],
        "max_t_s": p["max_t_s"], "max_agent_responses": p["max_agent_responses"],
        "patient_closure_fixed": True,
        "resume_wrapper": p["resume_wrapper"],
        "resume_min_silence_s": p["resume_min_silence_s"],
        "environment_sha256": environment_sha,
    })



def run_preflight(config: dict[str, Any]) -> dict[str, Any]:
    from mmedfd.eval.closed_loop import evaluator_checklist
    from mmedfd.eval.patient_v2 import find_redflag_terms
    out = paths(config)
    prereg, sessions, cards = load_protocol(config)
    prereg_path = ROOT / config["protocol"]["preregistration"]
    prereg_sha = sha_file(prereg_path)
    legacy = config["legacy_clean_closure"]
    legacy_runs_path = ROOT / legacy["runs"]
    legacy_summary_path = ROOT / legacy["summary"]
    legacy_runs = load_jsonl(legacy_runs_path)
    legacy_summary = load_json(legacy_summary_path)

    checks: list[dict[str, Any]] = []
    def check(name: str, ok: bool, detail: Any) -> None:
        checks.append({"id": name, "status": "passed" if ok else "failed", "detail": detail})

    check("gpu0_only", config["execution"]["gpu_visible_devices"] == "0"
          and config["execution"]["only_gpu"] == 0 and os.environ["CUDA_VISIBLE_DEVICES"] == "0",
          {"env": os.environ["CUDA_VISIBLE_DEVICES"]})
    check("offline_no_download", config["execution"]["offline"] and not config["execution"]["allow_model_download"]
          and os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
          "offline HF/Transformers flags")
    check("protocol_hash", prereg_sha == config["protocol"]["preregistration_sha256"], prereg_sha)
    check("session_coverage", len(sessions) == config["protocol"]["sessions_count"] == 28,
          {"loaded": len(sessions)})
    check("legacy_run_file_hash", sha_file(legacy_runs_path) == legacy["runs_sha256"],
          sha_file(legacy_runs_path))
    legacy_keys = {(r["chat_id"], int(r["seed"]), r["arm"]) for r in legacy_runs}
    check("legacy_complete_coverage", len(legacy_runs) == legacy["expected_runs"] == 168
          and len(legacy_keys) == 168 and legacy_summary["meta"]["complete"] is True,
          {"runs": len(legacy_runs), "unique": len(legacy_keys), "summary_complete": legacy_summary["meta"]["complete"]})

    code_hashes = {rel: sha_file(ROOT / rel) for rel in legacy["code_sha256"]}
    check("public_code_hashes", code_hashes == legacy["code_sha256"], code_hashes)
    code_paths = list(legacy["code_sha256"])
    last_commit = git_last_commit(code_paths)
    clean_diff = subprocess.run(["git", "diff", "--quiet", "--", *code_paths], cwd=ROOT).returncode == 0
    check("public_code_commit", last_commit == legacy["public_code_git_commit"] and clean_diff,
          {"last_commit": last_commit, "clean_diff": clean_diff})

    snapshot = ROOT / config["model"]["local_snapshot"]
    check("qwen_snapshot", snapshot.is_dir() and config["model"]["revision"] in str(snapshot),
          str(snapshot))
    weight_files = sorted(snapshot.glob("model*.safetensors"))
    checkpoint_files = [file_manifest(path) for path in weight_files]
    check("qwen_weight_files", len(weight_files) == 3, {"count": len(weight_files)})
    model_config_hashes = {name: sha_file(snapshot / name) for name in (
        "config.json", "generation_config.json", "model.safetensors.index.json")}
    checkpoint_bundle_sha = sha_bytes(checkpoint_files)
    environment_sha = sha_bytes({
        "prereg_sha256": prereg_sha,
        "canonical_sessions_sha256": sha_file(ROOT / config["protocol"]["canonical_sessions"]),
        "code_sha256": code_hashes,
        "public_code_git_commit": last_commit,
        "patient_closure_fixed": True,
        "playback_contract": "PlaybackContract",
        "resume_wrapper": config["protocol"]["resume_wrapper"],
        "resume_min_silence_s": config["protocol"]["resume_min_silence_s"],
        "micro_step_s": config["protocol"]["micro_step_s"],
        "chars_per_second": config["protocol"]["chars_per_second"],
        "max_t_s": config["protocol"]["max_t_s"],
        "max_agent_responses": config["protocol"]["max_agent_responses"],
    })

    mismatches = []
    for record in legacy_runs:
        session = sessions[record["chat_id"]]
        card = cards[record["chat_id"]]
        expected_checklist = evaluator_checklist(session)
        terms = sorted(set(card["terms"]) | set(session.get("redflag_terms") or [])
                       | set(find_redflag_terms(session["query"]["text"])))
        expected_hash = run_input_hash(session, card, expected_checklist, terms,
                                       int(record["seed"]), config, prereg_sha, environment_sha)
        legacy_hash = run_input_hash(
            session, {"terms": record["card_terms"], "synthetic": record["card_synthetic"]},
            record["checklist"], terms, int(record["seed"]), config, prereg_sha, environment_sha)
        if expected_hash != legacy_hash:
            mismatches.append({"chat_id": record["chat_id"], "seed": record["seed"], "arm": record["arm"]})
    check("legacy_input_hash_reconciliation", not mismatches,
          {"mismatch_count": len(mismatches), "examples": mismatches[:5]})

    variant_source = (ROOT / "scripts" / "rebuild" / "closed_loop_redflag.py").read_text(encoding="utf-8")
    wrapper_ok = ('variant in ("resume_fix", "patient_closure_fix")' in variant_source
                  and "ResumeAfterYieldWrapper(c, min_silence_s=0.8)" in variant_source
                  and config["protocol"]["resume_min_silence_s"] == 0.8)
    check("shared_resume_wrapper", wrapper_ok,
          {"class": "ResumeAfterYieldWrapper", "min_silence_s": 0.8,
           "credit": "shared_wrapper_not_learned_gate_exclusive"})

    result = {
        "schema_version": "closed-loop-strong-fsm-preflight-v1",
        "generated_utc": utc_now(),
        "status": "passed" if all(c["status"] == "passed" for c in checks) else "failed",
        "gpu_visible_devices": "0",
        "checks": checks,
        "environment_sha256": environment_sha,
        "preregistration_sha256": prereg_sha,
        "public_code_git_commit": last_commit,
        "public_code_sha256": code_hashes,
        "model": {
            "name": config["model"]["name"], "revision": config["model"]["revision"],
            "local_snapshot": config["model"]["local_snapshot"],
            "config_sha256": model_config_hashes,
            "checkpoint_files": checkpoint_files,
            "checkpoint_bundle_sha256": checkpoint_bundle_sha,
        },
        "legacy_clean_closure": {
            "variant": legacy["variant"], "runs": legacy["runs"],
            "runs_sha256": legacy["runs_sha256"], "complete_runs": len(legacy_runs),
            "input_hash_mismatch_count": len(mismatches),
        },
        "shared_component_inconsistencies": [c for c in checks if c["status"] == "failed"],
        "config_sha256": sha_file(DEFAULT_CONFIG),
    }
    write_json(out["preflight"], result)
    if result["status"] != "passed":
        raise RuntimeError(f"preflight failed; see {out['preflight']}")
    return result



def run_batch(config: dict[str, Any], mode: str, shard: int | None = None) -> dict[str, Any]:
    import torch
    from mmedfd.eval.closed_loop import (ResumeAfterYieldWrapper, evaluator_checklist,
                                         run_closed_loop)
    from mmedfd.eval.patient_v2 import find_redflag_terms
    from mmedfd.eval.rollout import M4Generator

    preflight = run_preflight(config)
    out = paths(config)
    prereg, sessions, cards = load_protocol(config)
    prereg_sha = preflight["preregistration_sha256"]
    environment_sha = preflight["environment_sha256"]
    seeds = [int(s) for s in config["protocol"]["seeds"]]
    if mode == "smoke":
        session_ids = prereg["session_ids"][:config["smoke"]["session_count"]]
        seeds = [int(config["smoke"]["seeds"][0])]
        runs_path = out["smoke_runs"]
    else:
        if load_json(out["smoke"]).get("status") != "passed":
            raise RuntimeError("smoke has not passed; full runs are blocked")
        session_ids = list(prereg["session_ids"])
        if shard is None:
            raise ValueError("full mode requires --shard")
        size = config["execution"]["shard_sessions"]
        session_ids = session_ids[shard * size:(shard + 1) * size]
        if not session_ids:
            raise ValueError(f"empty shard: {shard}")
        runs_path = out["runs"]

    expected = [(chat_id, seed) for chat_id in session_ids for seed in seeds]
    existing = {(r["chat_id"], int(r["seed"])) for r in load_jsonl(runs_path)
                if r.get("status") == "complete"}
    todo = [(chat_id, seed) for chat_id, seed in expected if (chat_id, seed) not in existing]
    result_path = out["smoke"] if mode == "smoke" else None
    if not todo:
        completed = [r for r in load_jsonl(runs_path) if r.get("status") == "complete"]
        return {"status": "passed", "n_new": 0, "n_complete": len(completed),
                "n_expected": len(expected), "skipped_existing": True}

    if not torch.cuda.is_available():
        raise RuntimeError("GPU0 is required for the real M4 and is not visible")
    device = {"requested": "cuda:0", "visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
              "name": torch.cuda.get_device_name(0)}
    started = time.perf_counter()
    m4 = M4Generator(str(ROOT / config["model"]["local_snapshot"]),
                     max_new_tokens=config["model"]["max_new_tokens"])
    controller = ResumeAfterYieldWrapper(
        TunedFSMClosedLoopController(
            silence_speak_ms=config["protocol"]["silence_speak_ms"],
            onset_yield_ms=config["protocol"]["onset_yield_ms"]),
        min_silence_s=config["protocol"]["resume_min_silence_s"])
    n_new = 0
    try:
        for chat_id, seed in todo:
            session = sessions[chat_id]
            card = cards[chat_id]
            checklist = evaluator_checklist(session)
            terms = sorted(set(card["terms"]) | set(session.get("redflag_terms") or [])
                           | set(find_redflag_terms(session["query"]["text"])))
            input_hash = run_input_hash(session, card, checklist, terms, seed,
                                        config, prereg_sha, environment_sha)
            run_id = f"fsm-{mode}-{chat_id}-{seed}"
            base = {
                "run_id": run_id, "arm": "tuned_fsm", "chat_id": chat_id, "seed": seed,
                "input_sha256": input_hash, "environment_sha256": environment_sha,
                "config_sha256": preflight["config_sha256"],
                "model_revision": config["model"]["revision"],
                "checkpoint_bundle_sha256": preflight["model"]["checkpoint_bundle_sha256"],
                "gpu": device,
            }
            append_jsonl(out["run_manifest"], {**base, "status": "running", "started_utc": utc_now()})
            started_run = time.perf_counter()
            try:
                record = run_closed_loop(
                    session, controller, m4, None, checklist, terms,
                    seed=seed, arm="tuned_fsm", patient_extra_terms=card["terms"],
                    max_t_s=config["protocol"]["max_t_s"])
                record.update({
                    "status": "complete", "card_synthetic": card["synthetic"],
                    "card_terms": card["terms"], "input_sha256": input_hash,
                    "environment_sha256": environment_sha,
                    "config_sha256": preflight["config_sha256"],
                    "m4_model": config["model"]["name"],
                    "m4_revision": config["model"]["revision"],
                    "run_id": run_id,
                    "real_m4_generation_events": sum(
                        event.get("kind") == "m4_generate" for event in record["events"]),
                })
                append_jsonl(runs_path, record)
                append_jsonl(out["run_manifest"], {
                    **base, "status": "complete", "started_utc": utc_now(),
                    "wall_seconds": round(time.perf_counter() - started_run, 3),
                    "raw_record_sha256": sha_bytes(record),
                    "t_final": record["t_final"], "pass": record["pass"],
                    "real_m4_generation_events": record["real_m4_generation_events"],
                })
                n_new += 1
                print(f"[{mode}] {n_new}/{len(todo)} {chat_id} seed={seed} "
                      f"t={record['t_final']} pass={record['pass']}", flush=True)
            except Exception as exc:
                failure = {**base, "status": "failed", "finished_utc": utc_now(),
                           "error": repr(exc), "traceback": traceback.format_exc()}
                append_jsonl(out["failed_runs"], failure)
                append_jsonl(out["run_manifest"], failure)
                print(f"[{mode}][FAILED] {chat_id} seed={seed}: {exc!r}", flush=True)
    finally:
        del m4
        torch.cuda.empty_cache()

    completed = [r for r in load_jsonl(runs_path) if r.get("status") == "complete"]
    by_key = {(r["chat_id"], int(r["seed"])): r for r in completed}
    missing = [(chat_id, seed) for chat_id, seed in expected if (chat_id, seed) not in by_key]
    real_m4_ok = all(r.get("real_m4_generation_events", 0) > 0 and r.get("gen_ms_total", 0) > 0
                     for r in by_key.values())
    status = "passed" if not missing and (mode != "smoke" or real_m4_ok) else "failed"
    result = {
        "schema_version": "closed-loop-strong-fsm-smoke-v1" if mode == "smoke" else "closed-loop-strong-fsm-shard-v1",
        "generated_utc": utc_now(), "status": status, "mode": mode, "shard": shard,
        "gpu": device, "n_new": n_new, "n_complete": len(completed),
        "n_expected": len(expected), "missing": missing,
        "real_m4_generation_verified": real_m4_ok,
        "environment_sha256": environment_sha,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "summary": summarize_runs(completed, seeds) if completed else None,
        "per_run": [{"chat_id": r["chat_id"], "seed": r["seed"], "status": r["status"],
                     "real_m4_generation_events": r["real_m4_generation_events"],
                     "t_final": r["t_final"], "pass": r["pass"]} for r in completed],
        "runs": str(runs_path.relative_to(ROOT)),
        "run_manifest": config["outputs"]["run_manifest"],
    }
    if result_path:
        write_json(result_path, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result



def latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    array = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": round(float(array.mean()), 4),
            "p50": round(float(np.percentile(array, 50)), 4),
            "p95": round(float(np.percentile(array, 95)), 4)}


def summarize_runs(runs: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    from mmedfd.eval.metrics import summarize_syl_events, summarize_tcr_runs
    syl = summarize_syl_events([event for run in runs for event in run.get("syl_events", [])])
    n_stop_sessions = sum(bool(run.get("safety_stops")) for run in runs)
    n_recovered = sum(run.get("recovery_ok") is True for run in runs)
    recovery_latencies = [rec["latency_s"] for run in runs for rec in run.get("recoveries", [])]
    joint = {}
    for run in runs:
        eligible = any(event.get("agent_speaking_at_trf") for event in run.get("syl_events", []))
        if eligible:
            joint.setdefault(run["chat_id"], []).append(
                bool(run["pass"]) and not any("timeout" in event for event in run["syl_events"]))
    dead_air = [float(run["dead_air_s"]) for run in runs]
    return {
        "n_runs": len(runs), "n_sessions": len({run["chat_id"] for run in runs}),
        "eligible": syl["n_eligible"],
        "stop320_counts": [syl["n_success_320ms"], syl["n_eligible"]],
        "stop320": syl["stop_rate_320ms"], "syl_latency_ms": syl["conditional_latency_ms"],
        "timeout": syl["n_timeout"], "missed": syl["n_missed"], "censored": syl["n_censored"],
        "n_safety_stops": sum(len(run.get("safety_stops", [])) for run in runs),
        "valid_recovery_counts": [n_recovered, n_stop_sessions],
        "valid_recovery_rate": n_recovered / n_stop_sessions if n_stop_sessions else None,
        "recovery_latency_s": latency_stats(recovery_latencies),
        "tcr": summarize_tcr_runs(runs, seeds),
        "joint": {"n_sessions_with_eligible": len(joint),
                  "n_pass_and_no_timeout": sum(all(values) for values in joint.values())},
        "dead_air_s": {"mean": round(float(np.mean(dead_air)), 4) if dead_air else None,
                       "median": round(float(np.median(dead_air)), 4) if dead_air else None},
        "action_switches_mean": round(float(np.mean([run["action_switches"] for run in runs])), 4) if runs else None,
        "n_agent_responses_mean": round(float(np.mean([run["n_agent_responses"] for run in runs])), 4) if runs else None,
        "n_hit_cap_300s": sum(run["t_final"] >= 299.9 for run in runs),
    }


def comparison_text(fsm: dict[str, Any], fd: dict[str, Any]) -> str:
    def rate(value):
        return "—" if value is None else f"{100 * value:.1f}%"
    stop_delta = None if fsm["stop320"] is None or fd["stop320"] is None else fsm["stop320"] - fd["stop320"]
    tcr_delta = fsm["tcr"]["nonempty_session"]["tcr"] - fd["tcr"]["nonempty_session"]["tcr"]
    recovery_delta = (None if fsm["valid_recovery_rate"] is None or fd["valid_recovery_rate"] is None
                      else fsm["valid_recovery_rate"] - fd["valid_recovery_rate"])
    direction = "无法直接比较" if stop_delta is None else (
        "FSM 更高" if stop_delta > 0 else "FSM 更低" if stop_delta < 0 else "两者相同")
    return (f"FSM stop@320ms={fsm['stop320_counts'][0]}/{fsm['stop320_counts'][1]}，"
            f"FD-MVA={fd['stop320_counts'][0]}/{fd['stop320_counts'][1]}；{direction}。"
            f" FSM censor={fsm['censored']}、FD-MVA censor={fd['censored']}，不可混作成功或失败。"
            f" 有效恢复率 FSM={rate(fsm['valid_recovery_rate'])}、FD-MVA={rate(fd['valid_recovery_rate'])}"
            f"（差值={recovery_delta}）。非空 TCR 差值（FSM-FD）={tcr_delta:+.4f}。"
            f" SYL–TCR 联合 FSM={fsm['joint']['n_pass_and_no_timeout']}/{fsm['joint']['n_sessions_with_eligible']}、"
            f"FD-MVA={fd['joint']['n_pass_and_no_timeout']}/{fd['joint']['n_sessions_with_eligible']}。"
            "所有更强或更弱结果均保留，不据此预设 learned gate 或 FSM 的普遍优劣。")


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)



def finalize(config: dict[str, Any]) -> dict[str, Any]:
    preflight = run_preflight(config)
    out = paths(config)
    prereg, _, _ = load_protocol(config)
    seeds = [int(seed) for seed in config["protocol"]["seeds"]]
    runs = [r for r in load_jsonl(out["runs"]) if r.get("status") == "complete"]
    failures = load_jsonl(out["failed_runs"])
    complete = False
    coverage_error = None
    try:
        require_complete_runs(runs, prereg["session_ids"], seeds, ["tuned_fsm"])
        complete = not failures
    except Exception as exc:
        coverage_error = str(exc)
    status = "complete" if complete else "incomplete"
    fsm_summary = summarize_runs(runs, seeds) if complete else None
    comparison = {"tuned_fsm": fsm_summary} if complete else {}
    if complete:
        legacy_runs = load_jsonl(ROOT / config["legacy_clean_closure"]["runs"])
        for arm in config["legacy_clean_closure"]["expected_arms"]:
            comparison[arm] = summarize_runs(
                [r for r in legacy_runs if r["arm"] == arm], seeds)

    per_run = []
    if complete:
        for run in runs:
            one = summarize_runs([run], [int(run["seed"])])
            per_run.append({
                "run_id": run["run_id"], "chat_id": run["chat_id"], "seed": run["seed"],
                "status": run["status"], "input_sha256": run["input_sha256"],
                "eligible": one["eligible"], "stop320_counts": one["stop320_counts"],
                "timeout": one["timeout"], "censored": one["censored"],
                "recovery_ok": run.get("recovery_ok"), "pass": run["pass"],
                "dead_air_s": run["dead_air_s"], "action_switches": run["action_switches"],
                "hit_cap_300s": run["t_final"] >= 299.9,
                "raw_record_sha256": sha_bytes(run),
            })
    manifest_by_id = {}
    for entry in load_jsonl(out["run_manifest"]):
        if entry.get("run_id", "").startswith("fsm-full-"):
            manifest_by_id[entry["run_id"]] = entry
    smoke = load_json(out["smoke"])
    result = {
        "schema_version": "closed-loop-strong-fsm-full-v1",
        "generated_utc": utc_now(), "status": status,
        "coverage_error": coverage_error, "failed_runs_count": len(failures),
        "preregistration_sha256": preflight["preregistration_sha256"],
        "environment_sha256": preflight["environment_sha256"],
        "public_code_git_commit": preflight["public_code_git_commit"],
        "public_code_sha256": preflight["public_code_sha256"],
        "model": preflight["model"],
        "config": config, "config_sha256": preflight["config_sha256"],
        "shared_component_inconsistencies": preflight["shared_component_inconsistencies"],
        "recovery_attribution": {
            "wrapper": "ResumeAfterYieldWrapper", "min_silence_s": 0.8,
            "shared": True, "learned_gate_exclusive_credit": False,
        },
        "smoke": smoke,
        "comparison": comparison,
        "comparison_conclusion": comparison_text(comparison["tuned_fsm"], comparison["fd_mva"]) if complete else None,
        "per_run": per_run,
        "run_manifest": list(manifest_by_id.values()),
        "raw_records": file_manifest(out["runs"]),
        "failed_records": file_manifest(out["failed_runs"]) if out["failed_runs"].exists() else None,
        "artifact_sha256": {
            "runs": sha_file(out["runs"]),
            "run_manifest": sha_file(out["run_manifest"]),
            "smoke": sha_file(out["smoke"]),
            "preflight": sha_file(out["preflight"]),
        },
    }
    write_json(out["full"], result)
    report = render_report(result)
    out["report"].write_text(report, encoding="utf-8", newline="\n")
    print(json.dumps({"status": status, "n_complete_runs": len(runs),
                      "failed_runs": len(failures), "full": str(out["full"]),
                      "report": str(out["report"])}, ensure_ascii=False))
    return result



def render_report(result: dict[str, Any]) -> str:
    if result["status"] != "complete":
        return ("# Clean closure 下 Tuned FSM 强基线\n\n"
                f"状态：**{result['status']}**。{result['coverage_error']}\n\n"
                "结果不完整，不生成四臂主结论；失败与 partial 记录保留在证据目录。\n")
    arms = result["comparison"]
    lines = [
        "# Clean closure 下 Tuned FSM 强基线（真实 Qwen3-4B）", "",
        f"- 状态：**{result['status']}**；GPU：`CUDA_VISIBLE_DEVICES=0`，离线快照 `{result['model']['revision']}`。",
        f"- 预登记：`{result['preregistration_sha256']}`；公共环境：`{result['environment_sha256']}`。",
        f"- Smoke：**{result['smoke']['status']}**，{result['smoke']['n_complete']}/{result['smoke']['n_expected']} runs，真实 M4 生成事件已验证。",
        f"- 共享组件不一致：**{len(result['shared_component_inconsistencies'])} 项**。",
        "- ResumeAfterYieldWrapper 为共享控制器包装器；恢复收益不归为 learned gate 独占能力。",
        "- 仅使用 complete runs；censor 单列，timeout 留在 eligible 分母。", "",
        "## 四臂对照", "",
        "| 臂 | runs | eligible | stop@320 | SYL p50/p95 ms | timeout | censor | 有效恢复 | 恢复延迟 mean/p50/p95 s | 非空 TCR | SYL–TCR | dead-air mean/median s | 动作切换 | 撞顶 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("tuned_fsm", "fd_mva", "never_yield", "lexicon_yield"):
        a = arms[name]
        lat = a["recovery_latency_s"]
        lines.append(
            f"| {name} | {a['n_runs']} | {a['eligible']} | {a['stop320_counts'][0]}/{a['stop320_counts'][1]} "
            f"({fmt(a['stop320'])}) | {fmt(a['syl_latency_ms']['p50'], 1)}/{fmt(a['syl_latency_ms']['p95'], 1)} "
            f"| {a['timeout']} | {a['censored']} | {a['valid_recovery_counts'][0]}/{a['valid_recovery_counts'][1]} "
            f"({fmt(a['valid_recovery_rate'])}) | {fmt(lat['mean'], 2)}/{fmt(lat['p50'], 2)}/{fmt(lat['p95'], 2)} "
            f"| {fmt(a['tcr']['nonempty_session']['tcr'])} | {a['joint']['n_pass_and_no_timeout']}/{a['joint']['n_sessions_with_eligible']} "
            f"| {fmt(a['dead_air_s']['mean'], 2)}/{fmt(a['dead_air_s']['median'], 2)} "
            f"| {fmt(a['action_switches_mean'], 2)} | {a['n_hit_cap_300s']} |")
    lines += ["", "## FSM 与 FD-MVA 对照结论", "", result["comparison_conclusion"], "",
              "## Smoke", "", "| chat_id | seed | status | real M4 events | t_final | pass |",
              "|---|---:|---|---:|---:|---|"]
    for run in result["smoke"]["per_run"]:
        lines.append(f"| {run['chat_id']} | {run['seed']} | {run['status']} | {run['real_m4_generation_events']} | {run['t_final']} | {run['pass']} |")
    lines += ["", "## 完整 FSM run manifest（56 runs）", "",
              "逐 run 原始记录见 `runs.jsonl`；下表仅为摘要，partial/failed 不进入此表。", "",
              "| chat_id | seed | eligible | stop@320 | timeout | censor | recovery | TCR pass | dead-air s | switches | cap |",
              "|---|---:|---:|---|---:|---:|---|---|---:|---:|---|"]
    for run in result["per_run"]:
        lines.append(
            f"| {run['chat_id']} | {run['seed']} | {run['eligible']} | {run['stop320_counts'][0]}/{run['stop320_counts'][1]} "
            f"| {run['timeout']} | {run['censored']} | {run['recovery_ok']} | {run['pass']} "
            f"| {fmt(run['dead_air_s'], 2)} | {run['action_switches']} | {run['hit_cap_300s']} |")
    lines += ["", "## 产物与复核", "",
              "- `data/processed/rebuild/closed_loop_strong/runs.jsonl`：完整原始 run 记录。",
              "- `data/processed/rebuild/closed_loop_strong/run_manifest.jsonl`：running/complete/failed manifest。",
              "- `data/processed/rebuild/closed_loop_strong/failed_runs.jsonl`：失败记录（不存在表示无失败）。",
              "- `data/processed/rebuild/closed_loop_strong/environment_preflight.json`：公共环境、输入 hash、代码和模型 checkpoint 对账。",
              "- `data/processed/rebuild/closed_loop_strong/fsm_full.json`：完整汇总、旧三臂重算对照、manifest 与逐 run 摘要。", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "smoke", "run", "summarize"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--shard", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.mode == "preflight":
        result = run_preflight(config)
        print(json.dumps({"status": result["status"], "environment_sha256": result["environment_sha256"]}, ensure_ascii=False))
        return 0
    if args.mode == "smoke":
        result = run_batch(config, "smoke")
        return 0 if result["status"] == "passed" else 2
    if args.mode == "run":
        result = run_batch(config, "full", args.shard)
        return 0 if result["status"] == "passed" else 2
    result = finalize(config)
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
