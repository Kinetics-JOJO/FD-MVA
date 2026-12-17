#!/usr/bin/env python3
"""Easy Turn × SID 的预登记配置，任何 SID 预测前冻结。"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EASY_ROOT = ROOT / "data" / "external" / "easyturn"
CONFIG_PATH = EASY_ROOT / "preregistered_config.json"

PREREGISTERED_CONFIG: dict[str, Any] = {
    "schema_version": "sid-easyturn-preregistration-v1",
    "selection_policy": "映射、窗口、prompt 策略和模型版本先于 SID 推理固定；不得根据 SID 输出改参或撤回报。",
    "official": {
        "repository": "https://github.com/ASLP-lab/Easy-Turn",
        "repository_commit": "fe175eaa8442c9a0834acf29f8640ee74c2aceca",
        "model_repo": "https://huggingface.co/ASLP-lab/Easy-Turn",
        "model_revision": "7d1f8b06776b575ac22e2fd4aa7913da2f4b8b98",
        "checkpoint_sha256": "1cb535bb0ffe3ffa0ac941bae4898aeb87adef7b88bb58f665af08eded6f6070",
        "qwen_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "qwen_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "qwen_safetensors_sha256": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    },
    "runtime": {
        "python": "3.10.21",
        "torch": "2.1.0+cpu",
        "torchaudio": "2.1.0+cpu",
        "transformers": "4.44.0",
        "librosa": "0.11.0",
        "peft": "0.17.0",
        "accelerate": "1.7.0",
        "numpy": "1.24.4",
        "device": "cpu",
        "threads": 4,
        "gpu_policy": "NVML 不可用，无法核实 0/1 占用；强制 CUDA_VISIBLE_DEVICES=-1，不使用 GPU。",
    },
    "audio": {
        "sample_rate_hz": 16000,
        "base_chunk_ms": 32,
        "evaluation_interval_s": 0.4,
        "evaluation_interval_source": "MMedFD 已存在的 0.4s 滚动 ASR/微步配置，不是 SID 选择。",
        "evaluate_final_short_prefix": True,
        "recompute_cumulative_prefix": True,
        "official_max_audio_s": 30.0,
        "log_mel": {"n_fft": 400, "hop_length": 160, "num_mel_bins": 80, "padding": 0},
        "state_maintenance": "模型跨调用无音频增量状态；只缓存当前事件历史 PCM、prompt RNG 与首次动作锁。",
    },
    "generation": {
        "task": "<TRANSCRIBE> <BACKCHANNEL> <COMPLETE>",
        "prompt_policy": "random.Random(777) 依次选择官方 prompt.yaml 五个候选；生成参数沿用官方 LLMASR_Model。",
        "max_new_tokens": 100,
        "num_beams": 1,
        "do_sample": False,
        "top_p": 0.0,
        "top_k": 0,
        "repetition_penalty": 1.05,
        "length_penalty": 1.0,
        "temperature": 1.0,
        "timestamp_policy": "yield/stop 使用被评估前缀的源音频 t_end_s；另记录真实 inference_ms，不把离线计算时间藏成 0。",
    },
    "state_mapping": {
        "complete": "yield",
        "incomplete": "yield",
        "backchannel": "continue",
        "wait": "yield",
        "unknown_or_missing": "continue",
        "rationale": "SID 在首个新交流意图处标注 break，不要求话轮语义完成；complete/incomplete 都是实质新意图，backchannel 无新意图，wait 明确请求暂停或终止。",
        "adapter_not_official_metric": "此映射是 SID 适配预登记，不声称 Easy Turn 官方定义了 SID FIR/IRL/APT。",
    },
    "data_firewall": {
        "text_with_break_read": False,
        "lockbox_opened": False,
        "public_input_fields": ["event_id", "audio_path", "duration_s"],
        "ground_truth_source": "data/external/sidbench/vad_fsm/tuned-fsm.events.jsonl 的 audio/duration/gt 字段",
        "ground_truth_sha256": "c2f4bd2e188162bb75b89359d7c67d61491a3899a6524207e0799f1084a963ed",
        "cjk_manifest": "data/external/sidbench/vad_fsm/tuned-fsm.cjk1556.events.jsonl",
        "cjk_manifest_sha256": "ba4be20f5bbbc0724cc0213de0cbdd83b64291eb4f82ae44200172d1e3499df6",
        "cjk_rows": 1556,
    },
    "run": {
        "primary_rows": 1600,
        "order": "既有 tuned-fsm.events.jsonl 顺序",
        "early_stop_after_first_yield": True,
        "partial_policy": "资源不足时只保存顺序前 N 条真实输出和 full_run_blocked；不生成或冒充全量指标。",
        "comparison_tuned_fsm": {"FIR": 0.03875, "IRL": 0.9193928961748634, "APT": 0.7998982942708334},
    },
}


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def prepare_preregistration() -> dict[str, Any]:
    from sid_protocol import write_json

    EASY_ROOT.mkdir(parents=True, exist_ok=True)
    expected = canonical_hash(PREREGISTERED_CONFIG)
    if CONFIG_PATH.exists():
        stored = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if stored.get("config") != PREREGISTERED_CONFIG or stored.get("config_sha256") != expected:
            raise RuntimeError("Easy Turn 预登记配置已变化；禁止在 SID 输出后改参。")
        return stored
    value = {
        "preregistered_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": expected,
        "config": PREREGISTERED_CONFIG,
        "sid_inference_started": False,
    }
    write_json(CONFIG_PATH, value)
    return value
