#!/usr/bin/env python3
"""官方 Easy Turn Wenet 模型的最小 CPU 运行时。

必须使用 data/external/easyturn/venv 的 Python 3.10 环境。
特征公式与 wenet.dataset.processor.compute_log_mel_spectrogram 一致。
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
EASY_ROOT = ROOT / "data" / "external" / "easyturn"
OFFICIAL_ROOT = EASY_ROOT / "official_repo" / "Easy_Turn"
MODEL_DIR = EASY_ROOT / "model"
QWEN_DIR = EASY_ROOT / "qwen2.5-0.5b-instruct"
PROMPT_PATH = EASY_ROOT / "official_repo" / "Easy_Turn" / "examples" / "wenetspeech" / "whisper" / "conf" / "prompt.yaml"
TRAIN_CONFIG_PATH = EASY_ROOT / "official_repo" / "Easy_Turn" / "examples" / "wenetspeech" / "whisper" / "conf" / "train.yaml"
STATE_RE = re.compile(r"<(complete|incomplete|backchannel|wait)>", re.IGNORECASE)


@dataclass
class EasyTurnPrediction:
    raw_text: str
    state: str | None
    prompt_index: int
    prompt: str
    feature_frames: int
    inference_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EasyTurnRuntime:
    """直接组合官方 TransformerEncoder、LLMASR_Model 与 checkpoint。"""

    def __init__(self, threads: int = 4):
        import sys
        import torch

        sys.path.insert(0, str(OFFICIAL_ROOT))
        from wenet.llm_asr.llmasr_model import LLMASR_Model
        from wenet.transformer.encoder import TransformerEncoder

        self.torch = torch
        torch.set_num_threads(threads)
        self.device = torch.device("cpu")
        configs = yaml.safe_load(TRAIN_CONFIG_PATH.read_text(encoding="utf-8"))
        encoder = TransformerEncoder(
            input_size=int(configs["input_dim"]),
            global_cmvn=None,
            **configs["encoder_conf"],
        )
        self.model = LLMASR_Model(
            encoder=encoder,
            encoder_output_dim=int(configs["encoder_conf"]["output_size"]),
            llm_path=str(QWEN_DIR),
            lora=False,
            lora_alpha=int(configs["lora_alpha"]),
            lora_rank=int(configs["lora_rank"]),
            lora_dropout=float(configs["lora_dropout"]),
            is_inference=True,
            downsample_rate=int(configs["downsample_rate"]),
            adapter_type=str(configs["adapter_type"]),
            speech_token_num=int(configs["speech_token_num"]),
            train_speech_out=True,
        )
        checkpoint = torch.load(str(MODEL_DIR / "checkpoint.pt"), map_location="cpu")
        self.missing_keys, self.unexpected_keys = self.model.load_state_dict(
            checkpoint, strict=False
        )
        if self.missing_keys or self.unexpected_keys:
            raise RuntimeError(
                "Easy Turn checkpoint 未完整匹配："
                f"missing={list(self.missing_keys)[:10]} unexpected={list(self.unexpected_keys)[:10]}"
            )
        self.model.to(self.device)
        self.model.eval()
        self.parameter_count = sum(int(parameter.numel()) for parameter in self.model.parameters())
        prompt_config = yaml.safe_load(PROMPT_PATH.read_text(encoding="utf-8"))
        self.prompts = list(prompt_config["<TRANSCRIBE> <BACKCHANNEL> <COMPLETE>"])
        if len(self.prompts) != 5:
            raise RuntimeError("官方 prompt 数量异常")
        self.prompt_rng = random.Random(777)
        self.generation_defaults = {
            "max_new_tokens": self.model.max_length,
            "min_length": self.model.min_length,
            "num_beams": self.model.num_beams,
            "do_sample": self.model.do_sample,
            "top_p": self.model.top_p,
            "top_k": self.model.top_k,
            "repetition_penalty": self.model.repetition_penalty,
            "length_penalty": self.model.length_penalty,
            "temperature": self.model.temperature,
        }

    def log_mel(self, waveform: np.ndarray) -> Any:
        """逐行复刻官方 80-bin log-mel 计算，输入仅为当前可见波形。"""
        import librosa
        import torch.nn.functional as F

        torch = self.torch
        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("waveform 必须为非空一维数组")
        samples = torch.from_numpy(np.asarray(waveform, dtype=np.float32)).cpu()
        n_fft, hop_length, num_mel_bins, padding = 400, 160, 80, 0
        if padding > 0:
            samples = F.pad(samples, (0, padding))
        window = torch.hann_window(n_fft)
        stft = torch.stft(
            samples,
            n_fft,
            hop_length,
            window=window,
            return_complex=True,
        )
        magnitudes = stft[..., :-1].abs() ** 2
        filters = torch.from_numpy(
            librosa.filters.mel(sr=16000, n_fft=n_fft, n_mels=num_mel_bins)
        )
        mel_spec = filters @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.transpose(0, 1)

    def generate(self, waveform: np.ndarray) -> EasyTurnPrediction:
        features = self.log_mel(waveform)
        feats = features.unsqueeze(0).to(self.device)
        feats_lengths = self.torch.tensor([features.shape[0]], dtype=self.torch.long).to(self.device)
        prompt_index = self.prompt_rng.randrange(len(self.prompts))
        prompt = self.prompts[prompt_index]
        started = time.perf_counter()
        with self.torch.no_grad():
            output = self.model.generate(wavs=feats, wavs_len=feats_lengths, prompt=prompt)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if isinstance(output, (list, tuple)):
            if len(output) != 1:
                raise RuntimeError(f"Easy Turn 批输出数量异常：{len(output)}")
            raw_text = str(output[0])
        else:
            raw_text = str(output)
        matches = STATE_RE.findall(raw_text)
        state = matches[-1].lower() if matches else None
        if not math.isfinite(elapsed_ms):
            raise RuntimeError("推理计时异常")
        return EasyTurnPrediction(
            raw_text=raw_text,
            state=state,
            prompt_index=prompt_index,
            prompt=prompt,
            feature_frames=int(features.shape[0]),
            inference_ms=elapsed_ms,
        )
