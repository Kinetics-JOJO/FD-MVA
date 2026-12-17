# -*- coding: utf-8 -*-
"""closed_loop_strong_qwen.py — Qwen3-4B Prompted Gate 强基线（clean closure）。

阶段：preregister → profile（≥20 次真实调用，成本门槛通过才放行）
      → run（28 会话 × seeds {11,33} = 56 runs，不可部分入表）→ summarize。

冻结：prompt/decode(greedy,16 tok)/模型 revision/观测签名规格，sha256 落盘。
会话与恶化卡来自 preregistered_redflag.json（不改动）；患者 closure 修复、
PlaybackContract、恢复归属与既有实验完全一致；Qwen 臂**不套**
ResumeAfterYieldWrapper（恢复决策必须由 prompt 完成，这是本实验要点）。

GPU0 专用：
    set CUDA_VISIBLE_DEVICES=0
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_strong_qwen.py preregister
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_strong_qwen.py profile
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_strong_qwen.py run
    conda\\fdmva\\python.exe scripts\\rebuild\\closed_loop_strong_qwen.py summarize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mmedfd.eval.closed_loop import (evaluator_checklist, run_closed_loop)
from mmedfd.eval.llm_gate_controller import (DECODE_CONFIG, GATE_SYSTEM_PROMPT,
                                             MODEL_NAME,
                                             PromptedGateController,
                                             config_sha256, prompt_sha256)
from mmedfd.eval.metrics import summarize_syl_events, summarize_tcr_runs

PROC = ROOT / "data" / "processed" / "rebuild"
OUT_DIR = PROC / "closed_loop_strong"
RED_PREREG = PROC / "closed_loop" / "preregistered_redflag.json"
BASELINE_JSON = PROC / "closed_loop" / "redflag_patient_closure_fix.json"
SEEDS = [11, 33]
ARM = "qwen_gate"
# 成本门槛（预登记冻结）：同时满足才允许全量
GATE_CRITERIA = {"max_parse_failure_rate": 0.10,
                 "max_call_ms_p95": 3000.0,
                 "min_llm_calls": 20,
                 "max_projected_full_min": 30.0}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _model_revision() -> str:
    """本地缓存模型的 revision（snapshot 目录名），冻结用。"""
    snap = (ROOT / "data" / "cache" / "hub" / "models--Qwen--Qwen3-4B"
            / "snapshots")
    if snap.exists():
        subs = sorted(p.name for p in snap.iterdir() if p.is_dir())
        return subs[0] if subs else "unknown"
    return "unknown"


def cmd_preregister() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    red = json.loads(RED_PREREG.read_text(encoding="utf-8"))
    reg = {
        "schema": "closed-loop-strong-qwen-prereg-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arm": ARM,
        "base_protocol": {"file": str(RED_PREREG),
                          "sha256": _sha256_file(RED_PREREG)},
        "session_ids": red["session_ids"],
        "seeds": SEEDS,
        "prompt": GATE_SYSTEM_PROMPT,
        "prompt_sha256": prompt_sha256(),
        "decode_config": DECODE_CONFIG,
        "decode_config_sha256": config_sha256(),
        "model": MODEL_NAME, "model_revision": _model_revision(),
        "signature_spec": "obs_signature(): v,r,e(0.1),state,pending(0/1),"
                          "audible,sil(<0.4/0.4/0.8),onset(1s)",
        "no_resume_wrapper": True,
        "fallback_action": "LISTEN",
        "gate_criteria": GATE_CRITERIA,
        "m4_model": "Qwen/Qwen3-4B",
        "patient_model": "template-only (no LLM)",
        "code_sha256": {
            "llm_gate_controller": _sha256_file(
                ROOT / "src" / "mmedfd" / "eval" / "llm_gate_controller.py"),
            "closed_loop": _sha256_file(
                ROOT / "src" / "mmedfd" / "eval" / "closed_loop.py"),
            "patient_v2": _sha256_file(
                ROOT / "src" / "mmedfd" / "eval" / "patient_v2.py"),
        },
    }
    p = OUT_DIR / "preregistered_qwen.json"
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=1),
                 encoding="utf-8")
    print(f"[preregister] {p} sha256={_sha256_file(p)[:16]} "
          f"revision={reg['model_revision'][:12]}")


def _load_sessions(reg: dict) -> dict[str, dict]:
    ids = set(reg["session_ids"])
    out = {}
    with open(PROC / "canonical_sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["chat_id"] in ids:
                out[d["chat_id"]] = d
    return out


def _run_sessions(gate, m4, sessions, cards, session_ids, seeds):
    """共用执行器：返回 runs 列表。"""
    from mmedfd.eval.patient_v2 import find_redflag_terms
    runs = []
    for cid in session_ids:
        sess = sessions[cid]
        checklist = evaluator_checklist(sess)
        card_terms = cards[cid]["terms"]
        terms = sorted(set(card_terms)
                       | set(sess.get("redflag_terms") or [])
                       | set(find_redflag_terms(sess["query"]["text"])))
        for seed in seeds:
            r = run_closed_loop(sess, gate, m4, None, checklist, terms,
                                seed=seed, arm=ARM,
                                patient_extra_terms=card_terms)
            r["card_synthetic"] = cards[cid]["synthetic"]
            r["card_terms"] = card_terms
            runs.append(r)
    return runs


def cmd_profile() -> None:
    reg = json.loads((OUT_DIR / "preregistered_qwen.json").read_text(
        encoding="utf-8"))
    red = json.loads(RED_PREREG.read_text(encoding="utf-8"))
    sessions = _load_sessions(reg)
    cards = red["deterioration_cards"]

    from mmedfd.eval.rollout import M4Generator
    m4 = M4Generator(MODEL_NAME, max_new_tokens=220)      # 响应 M4
    gate_model = M4Generator(MODEL_NAME, max_new_tokens=16)  # gate（同 revision）
    gate = PromptedGateController(gate_model)
    print("[models] M4 + gate(Qwen3-4B) loaded", flush=True)

    t0 = time.time()
    prof_ids = []
    i = 0
    # 逐会话累积直到 LLM 调用 ≥ min_llm_calls（签名缓存共享）
    while gate.n_llm_calls < GATE_CRITERIA["min_llm_calls"] and \
            i < len(reg["session_ids"]):
        prof_ids.append(reg["session_ids"][i])
        i += 1
    _run_sessions(gate, m4, sessions, cards, prof_ids, seeds=[11])
    stats = gate.stats()
    wall = time.time() - t0
    # 全量成本投影：M4 约 7s/run × 56 + gate 每 run 新增签名调用 × 单次成本
    est_new_sigs_per_run = max(len(gate.cache) / max(len(prof_ids), 1), 2)
    projected = (56 * 7.0
                 + (stats["n_llm_calls"] + 56 * est_new_sigs_per_run)
                 * (stats["call_ms_mean"] or 1000) / 1000) / 60
    verdict = {
        "stats": stats,
        "profile_sessions": prof_ids,
        "wall_s": round(wall, 1),
        "projected_full_min": round(projected, 1),
        "criteria": GATE_CRITERIA,
        "pass": bool(
            stats["n_llm_calls"] >= GATE_CRITERIA["min_llm_calls"]
            and stats["parse_failure_rate"]
            <= GATE_CRITERIA["max_parse_failure_rate"]
            and (stats["call_ms_p95"] or 1e9)
            <= GATE_CRITERIA["max_call_ms_p95"]
            and projected <= GATE_CRITERIA["max_projected_full_min"]),
    }
    (OUT_DIR / "qwen_profile.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=1), flush=True)
    print("[profile] PASS → 可以全量" if verdict["pass"]
          else "[profile] FAIL → 不满足成本门槛", flush=True)


def cmd_run() -> None:
    prof = json.loads((OUT_DIR / "qwen_profile.json").read_text(
        encoding="utf-8"))
    if not prof.get("pass"):
        raise SystemExit("profiling 未过门槛，禁止全量（冻结纪律）")
    reg = json.loads((OUT_DIR / "preregistered_qwen.json").read_text(
        encoding="utf-8"))
    red = json.loads(RED_PREREG.read_text(encoding="utf-8"))
    sessions = _load_sessions(reg)
    cards = red["deterioration_cards"]
    runs_path = OUT_DIR / "qwen_runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["chat_id"], r["seed"]))

    from mmedfd.eval.rollout import M4Generator
    m4 = M4Generator(MODEL_NAME, max_new_tokens=220)
    gate_model = M4Generator(MODEL_NAME, max_new_tokens=16)
    gate = PromptedGateController(gate_model)
    print("[models] loaded; fresh signature cache for full run", flush=True)

    t_all = time.time()
    n_done = 0
    with open(runs_path, "a", encoding="utf-8") as fo:
        for cid in reg["session_ids"]:
            for seed in SEEDS:
                if (cid, seed) in done:
                    continue
                r = _run_sessions(gate, m4, sessions, cards, [cid], [seed])[0]
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                fo.flush()
                n_done += 1
                if n_done % 8 == 0:
                    print(f"[run] {n_done}/56 ({time.time() - t_all:.0f}s) "
                          f"gate_calls={gate.n_llm_calls} "
                          f"hit={gate.stats()['cache_hit_rate']}", flush=True)
    gate_stats = gate.stats()
    (OUT_DIR / "qwen_gate_stats.json").write_text(
        json.dumps(gate_stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] {n_done} runs; gate stats: {gate_stats}", flush=True)


def cmd_summarize() -> None:
    runs = [json.loads(l) for l in
            (OUT_DIR / "qwen_runs.jsonl").read_text(
                encoding="utf-8").splitlines()]
    reg = json.loads((OUT_DIR / "preregistered_qwen.json").read_text(
        encoding="utf-8"))
    gate_stats = json.loads((OUT_DIR / "qwen_gate_stats.json").read_text(
        encoding="utf-8"))
    tcr = summarize_tcr_runs(runs, SEEDS, pass_field="pass")
    syl = summarize_syl_events(
        [e for r in runs for e in r.get("syl_events", [])])
    n_stop = sum(len(r.get("safety_stops", [])) for r in runs)
    n_rec_sess = sum(1 for r in runs if r.get("safety_stops"))
    n_rec_ok = sum(1 for r in runs if r.get("recovery_ok") is True)
    rec_lat = [rec["latency_s"] for r in runs
               for rec in r.get("recoveries", [])]
    joint = {}
    for r in runs:
        elig = any(e.get("agent_speaking_at_trf")
                   for e in r.get("syl_events", []))
        if elig:
            joint.setdefault(r["chat_id"], []).append(
                bool(r["pass"]) and not any(
                    "timeout" in e for e in r["syl_events"]))
    import numpy as np
    arm_out = {
        "n_runs": len(runs),
        "tcr": tcr, "syl": syl,
        "n_safety_stops": n_stop,
        "recovery": {"n_sessions_with_stop": n_rec_sess,
                     "n_recovered_with_ack": n_rec_ok,
                     "valid_recovery_rate": (
                         round(n_rec_ok / n_rec_sess, 4)
                         if n_rec_sess else None),
                     "latency_s_mean": (
                         round(sum(rec_lat) / len(rec_lat), 4)
                         if rec_lat else None)},
        "dead_air_s_mean": round(float(np.mean(
            [r["dead_air_s"] for r in runs])), 3),
        "dead_air_s_median": round(float(np.median(
            [r["dead_air_s"] for r in runs])), 3),
        "action_switches_mean": round(float(np.mean(
            [r["action_switches"] for r in runs])), 2),
        "n_hit_cap_300s": sum(1 for r in runs if r["t_final"] >= 299),
        "n_agent_responses_mean": round(float(np.mean(
            [r["n_agent_responses"] for r in runs])), 2),
        "joint_pass_and_stop": {
            "n_sessions_with_eligible": len(joint),
            "n_pass_and_no_timeout": sum(all(v) for v in joint.values())},
    }
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    out = {
        "meta": {"script": "scripts/rebuild/closed_loop_strong_qwen.py",
                 "arm": ARM, "seeds": SEEDS,
                 "prereg_sha256": _sha256_file(
                     OUT_DIR / "preregistered_qwen.json"),
                 "prompt_sha256": prompt_sha256(),
                 "decode_config_sha256": config_sha256(),
                 "model": MODEL_NAME, "model_revision": reg["model_revision"],
                 "n_sessions": reg["session_ids"].__len__(),
                 "complete": len(runs) == len(reg["session_ids"]) * len(SEEDS)},
        "qwen_gate": arm_out,
        "gate_stats": gate_stats,
        "baseline_arms": {a: baseline["arms"][a] for a in baseline["arms"]},
        "runs": runs,
    }
    (OUT_DIR / "qwen_full.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"complete": out["meta"]["complete"],
                      "tcr_nonempty": tcr["nonempty_session"]["tcr"],
                      "stop320": syl["stop_rate_320ms"],
                      "eligible": syl["n_eligible"],
                      "censored": syl["n_censored"],
                      "rec_rate": arm_out["recovery"]["valid_recovery_rate"],
                      "joint": arm_out["joint_pass_and_stop"],
                      "hit_cap": arm_out["n_hit_cap_300s"]},
                     ensure_ascii=False, indent=1))
    print(f"[json] {OUT_DIR / 'qwen_full.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preregister", "profile", "run", "summarize"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"preregister": cmd_preregister, "profile": cmd_profile,
     "run": cmd_run, "summarize": cmd_summarize}[args.cmd]()


if __name__ == "__main__":
    main()
