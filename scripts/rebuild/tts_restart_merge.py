# -*- coding: utf-8 -*-
"""rebuild/tts_restart_merge.py — P1-2：合并 restart_metrics.json。

ack_to_meaningful_response_gap（组合口径，跨文件 p50 合成，如实标注）：
  gap = dynamic_total_api_p50 − cached_ack_api_p50 − ack_duration
  （>0 表示 ack 播完后到语义首音频之间的静默间隔）

用法：conda\\fdmva\\python.exe -u scripts\\rebuild\\tts_restart_merge.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[2]
D = LAB / "data" / "processed" / "rebuild" / "tts_restart"
OUT = D / "restart_metrics.json"

reg = json.loads((D / "ack_registry.json").read_text(encoding="utf-8"))
cached = json.loads((D / "cached_ack.json").read_text(encoding="utf-8"))
dyn = json.loads((D / "dynamic_response.json").read_text(encoding="utf-8"))

ack = next(a for a in reg["acks"] if a["ack_id"] == "ack_listen_01")
ack_dur_ms = ack["duration_s"] * 1e3
c_api_p50 = cached["hot"]["total_api_ms"]["p50"]
c_api_p95 = cached["hot"]["total_api_ms"]["p95"]
d_full_p50 = dyn["arms"]["full"]["total_api_ms"]["p50"]
d_clause_p50 = dyn["arms"]["clause"]["total_api_ms"]["p50"]

gap = {
    "method": "dynamic_total_api_p50 − cached_ack_api_p50 − ack_duration "
              "(跨文件 p50 组合估计；ack=ack_listen_01, dur=3.04s)",
    "ack_id": "ack_listen_01", "ack_duration_ms": ack_dur_ms,
    "with_full_arm_ms": round(d_full_p50 - c_api_p50 - ack_dur_ms, 1),
    "with_clause_arm_ms": round(d_clause_p50 - c_api_p50 - ack_dur_ms, 1),
    "interpretation": ">0 = ack 播完到语义首音频的静默间隔；<0 = 重叠",
}

out = {
    "schema": "tts-restart-cache-v1",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "config": "configs/tts_restart_cache_v1.yaml",
    "ack_registry_summary": {
        "n_acks": len(reg["acks"]),
        "failures": reg.get("failures", []),
        "acks": [{k: a[k] for k in (
            "ack_id", "text", "allowed_context", "prohibited_context",
            "duration_s", "loudness_rms_dbfs", "loudness_peak_dbfs",
            "wav_sha256", "tts_model_revision", "voice_hash", "prompt_hash",
            "sample_rate", "playback_sr")} for a in reg["acks"]],
        "key_fields_present": all(
            all(a.get(k) for k in ("ack_id", "text", "voice_hash",
                                   "tts_model_revision", "prompt_hash",
                                   "sample_rate"))
            for a in reg["acks"]),
    },
    "cached_ack_first_audio": {
        "target_p50_ms": 300, "target_p95_ms": 600,
        "hot": {k: cached["hot"][k] for k in (
            "total_queue_ms", "total_api_ms", "lookup_ms", "decode_ms",
            "queue_ms", "api_wait_ms", "n")},
        "cold_process": {k: cached["cold_process"][k] for k in (
            "total_queue_ms", "total_api_ms", "process_to_first_cb_s", "n")},
        "meets_target": bool(c_api_p50 <= 300 and c_api_p95 <= 600),
        "trials_ref": "cached_ack.json hot.trials / cold_process.trials",
    },
    "dynamic_meaningful_response_first_audio": {
        "target": "report_measured_value_no_presumed_600ms_success",
        "arms": dyn["arms"],
        "failures": dyn["failures"],
        "n_failures": len(dyn["failures"]),
        "trials_ref": "dynamic_response.json trials",
    },
    "ack_to_meaningful_response_gap": gap,
    "buffer_resume_contract_only": cached["buffer_resume_contract"],
    "cache_hit_rate_allowed": cached["cache_hit_rate_allowed"],
    "wrong_ack": cached["wrong_context"],
    "uncovered": [
        "DAC/HDMI/扬声器链路的真实可闻延迟（API 首回调之后不可观测；"
        "需环回录音设备方可测）",
        "LLM 语义生成时间（text_ready_ms=0 声明假设；M4 TTFT 前测 ≈81ms "
        "见 rebuild/e2e_latency.json）",
        "多用户并发下的队列竞争（本测 concurrency=1）",
    ],
    "claims_check": {
        "cached_ack_is_not_dynamic_tts_recovery": True,
        "short_ack_is_not_clinical_answer": True,
        "no_result_driven_600ms_guarantee": True,
        "wrong_context_policy_enforced":
            cached["wrong_context"]["n_played"] == 0,
    },
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                encoding="utf-8")
print(f"[save] -> {OUT}")
print(json.dumps({"cached_api_p50": c_api_p50, "cached_api_p95": c_api_p95,
                  "dyn_full_p50": d_full_p50, "dyn_clause_p50": d_clause_p50,
                  "gap": gap}, ensure_ascii=False, indent=1))
