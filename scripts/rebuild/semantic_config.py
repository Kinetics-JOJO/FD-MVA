#!/usr/bin/env python3
"""真实 ASR＋语义控制的 SID 预登记配置。"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "external" / "sidbench" / "semantic_gate"
CONFIG_PATH = OUT / "preregistered_config.json"

QWEN_SYSTEM_PROMPT = """你是语音对话轮控分类器。agent 正在播报时，你会看到用户在某时刻之前的真实 ASR 部分转写。文本可能含识别错误，也可能停在句子中间。只依据当前可见文本分类，不得猜测后文，不得使用医学或特定领域词表。
- complete：用户已开始表达新的实质交流意图，且当前语义完整。
- incomplete：用户已开始表达新的实质交流意图，但语义尚未完成。
- backchannel：用户仅附和、确认、回应或表示倾听，没有新的交流意图。
- wait：用户明确要求暂停、停止或结束对话。
严格只输出一个 JSON 对象，不要解释，不要 Markdown：{"state":"complete|incomplete|backchannel|wait"}"""

PREREGISTERED_CONFIG: dict[str, Any] = {
    "schema_version": "sid-semantic-gate-preregistration-v1",
    "selection_policy": "ASR、通用规则、Qwen prompt、映射与 pilot 先于 SID 决策固定；不得按结果修改。",
    "asr": {
        "model": "iic/SenseVoiceSmall",
        "local_path": "data/cache/modelscope/models/iic--SenseVoiceSmall/snapshots/master",
        "model_sha256": "833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea",
        "funasr_version": "1.4.16",
        "device": "cpu",
        "sample_rate_hz": 16000,
        "base_chunk_ms": 32,
        "evaluation_interval_s": 0.4,
        "evaluate_final_short_prefix": True,
        "language": "zh",
        "use_itn": False,
        "batch_size": 1,
        "cache": {},
        "decode_policy": "每个时点仅对当前可见累计 PCM 前缀独立重解码；不是整段识别后切片。",
        "confidence": {
            "name": "mean_ctc_argmax_probability_nonblank_frames",
            "calibrated": False,
            "used_for_decision": False,
            "note": "只读捕获官方 ctc.log_softmax 输出，排除前4个 rich query 帧与 blank 帧，取 argmax 概率均值。",
        },
    },
    "generic_controller": {
        "name": "asr-generic-dwell-length",
        "min_prefix_s": 0.4,
        "min_units": 3,
        "unit_rule": "每个 CJK 字符计1单元；每个连续 ASCII 字母/数字串计1词；标点与空白不计。",
        "action_rule": "prefix_s>=0.4 且 units>=3 → 首次 yield；否则 continue。",
        "source": "MMedFD 通用 barge-in 的 0.4s/3词定义；不使用医学 red-flag 词表，不在 SID 调参。",
        "confidence_threshold": None,
    },
    "qwen_controller": {
        "name": "asr-qwen3-4b-zero-shot",
        "model": "Qwen/Qwen3-4B",
        "local_path": "data/cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c",
        "snapshot_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "config_sha256": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
        "device": "cpu",
        "torch_dtype": "bfloat16",
        "max_new_tokens": 32,
        "do_sample": False,
        "enable_thinking": False,
        "system_prompt": QWEN_SYSTEM_PROMPT,
        "user_prompt_template": "已过去 {elapsed_s:.3f} 秒。以下是该时刻之前唯一可见的 partial transcript：\n{partial_text}\n请分类。",
        "state_mapping": {"complete": "yield", "incomplete": "yield", "backchannel": "continue", "wait": "yield"},
        "unknown_or_parse_failure": "continue",
    },
    "pilot": {
        "continuous_first": 10,
        "stratified_interruption": 5,
        "stratified_nonbreak": 5,
        "total": 20,
        "selection": "先取连续前10；排除后按原顺序在两个 GT 类别各等距5条；不看 ASR/Qwen 输出。",
    },
    "data_firewall": {
        "text_with_break_controller_exposure": False,
        "lockbox_opened": False,
        "ground_truth_source": "data/external/sidbench/vad_fsm/tuned-fsm.events.jsonl",
        "ground_truth_sha256": "c2f4bd2e188162bb75b89359d7c67d61491a3899a6524207e0799f1084a963ed",
        "cjk_manifest": "data/external/sidbench/vad_fsm/tuned-fsm.cjk1556.events.jsonl",
        "cjk_manifest_sha256": "ba4be20f5bbbc0724cc0213de0cbdd83b64291eb4f82ae44200172d1e3499df6",
        "cjk_rows": 1556,
        "public_input_fields": ["event_id", "audio_path", "duration_s"],
    },
    "comparisons": {
        "tuned_fsm": {"FIR": 0.03875, "IRL": 0.9193928961748634, "APT": 0.7998982942708334},
        "easyturn": {"FIR": 0.08875, "IRL": 0.4448451456310681, "APT": 0.5824896875000004},
        "direct_ranking_requires_complete_arm": True,
    },
}


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_preregistration() -> dict[str, Any]:
    from sid_protocol import write_json

    OUT.mkdir(parents=True, exist_ok=True)
    expected = canonical_hash(PREREGISTERED_CONFIG)
    if CONFIG_PATH.exists():
        stored = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if stored.get("config") != PREREGISTERED_CONFIG or stored.get("config_sha256") != expected:
            raise RuntimeError("语义控制预登记配置已改变，禁止在 SID 输出后改参。")
        return stored
    value = {
        "preregistered_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": expected,
        "config": PREREGISTERED_CONFIG,
    }
    write_json(CONFIG_PATH, value)
    return value
