#!/usr/bin/env python3
"""SenseVoice 真实前缀 ASR 与 Qwen3-4B zero-shot 语义分类运行时。"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from semantic_config import PREREGISTERED_CONFIG, ROOT

TAG_RE = re.compile(r"<\|[^|]+\|>")


@dataclass
class ASRResult:
    partial_text: str
    confidence: float | None
    confidence_kind: str
    nonblank_frames: int
    total_frames: int
    raw_result: Any
    inference_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SenseVoiceASR:
    def __init__(self, threads: int = 4):
        import torch
        from funasr import AutoModel

        torch.set_num_threads(threads)
        self.torch = torch
        self.config = PREREGISTERED_CONFIG["asr"]
        model_path = ROOT / self.config["local_path"]
        self.model = AutoModel(model=str(model_path), device="cpu", disable_update=True)
        self.core = self.model.model
        self._last_logits = None
        original_log_softmax = self.core.ctc.log_softmax

        def capture(encoder_out):
            output = original_log_softmax(encoder_out)
            self._last_logits = output
            return output

        # 只读诊断钩子：官方 inference 仍调用同一函数并获得原返回值。
        self.core.ctc.log_softmax = capture

    def _confidence(self) -> tuple[float | None, int, int]:
        if self._last_logits is None:
            return None, 0, 0
        torch = self.torch
        logits = self._last_logits[0].detach().cpu()
        prediction = logits.argmax(dim=-1)
        max_probability = logits.max(dim=-1).values.exp()
        prediction = prediction[4:]
        max_probability = max_probability[4:]
        nonblank = prediction != 0
        values = max_probability[nonblank]
        count = int(nonblank.sum().item())
        total = int(nonblank.numel())
        if count == 0:
            return None, 0, total
        confidence = float(values.mean().item())
        return confidence, count, total

    def generate(self, waveform: np.ndarray) -> ASRResult:
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("ASR 输入必须为非空一维 PCM")
        self._last_logits = None
        started = time.perf_counter()
        raw = self.model.generate(
            input=np.asarray(waveform, dtype=np.float32),
            cache={},
            language="zh",
            use_itn=False,
            batch_size=1,
        )
        inference_ms = (time.perf_counter() - started) * 1000
        if not isinstance(raw, list) or len(raw) != 1 or "text" not in raw[0]:
            raise RuntimeError(f"SenseVoice 输出结构异常：{raw}")
        confidence, nonblank, total = self._confidence()
        return ASRResult(
            partial_text=TAG_RE.sub("", raw[0]["text"]).strip(),
            confidence=confidence,
            confidence_kind="mean_ctc_argmax_probability_nonblank_frames",
            nonblank_frames=nonblank,
            total_frames=total,
            raw_result=raw,
            inference_ms=inference_ms,
        )


@dataclass
class QwenResult:
    raw_text: str
    state: str | None
    parsed: bool
    prompt: str
    inference_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_qwen_state(raw_text: str) -> str | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw_text):
        try:
            value, _ = decoder.raw_decode(raw_text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get("state") in {"complete", "incomplete", "backchannel", "wait"}:
            return value["state"]
    return None


class QwenSemanticGate:
    def __init__(self, threads: int = 4):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.config = PREREGISTERED_CONFIG["qwen_controller"]
        model_path = ROOT / self.config["local_path"]
        requested_device = os.environ.get("SID_QWEN_DEVICE", "cpu")
        if requested_device not in {"cpu", "cuda"}:
            raise ValueError("SID_QWEN_DEVICE 仅支持 cpu 或 cuda")
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("已请求 CUDA Qwen，但当前进程不可见 GPU")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path), torch_dtype=torch.bfloat16, device_map=requested_device
        )
        self.model.eval()
        self.system_prompt = self.config["system_prompt"]
        self.execution_device = {
            "requested_device": requested_device,
            "device_map": requested_device,
            "model_device": str(self.model.device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": (
                torch.cuda.get_device_name(self.model.device)
                if requested_device == "cuda"
                else None
            ),
            "note": "仅运行时设备覆盖；prompt、模型、映射与 config_sha256 不变。",
        }

    def classify(self, partial_text: str, elapsed_s: float) -> QwenResult:
        user_prompt = self.config["user_prompt_template"].format(
            elapsed_s=elapsed_s,
            partial_text=partial_text or "（当前无可见转写）",
        )
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded,
                max_new_tokens=int(self.config["max_new_tokens"]),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        inference_ms = (time.perf_counter() - started) * 1000
        generated = output[0, encoded["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        state = parse_qwen_state(raw_text)
        return QwenResult(
            raw_text=raw_text,
            state=state,
            parsed=state is not None,
            prompt=text,
            inference_ms=inference_ms,
        )
