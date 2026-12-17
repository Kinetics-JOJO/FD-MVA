# -*- coding: utf-8 -*-
"""rebuild/tts_restart_synth_acks.py — P1-2：预合成中性临床确认语（.venv-tts, GPU 3）。

按 configs/tts_restart_cache_v1.yaml：
  - ack_listen_01「收到，我在听，请继续说。」为配置指定条目，另加两条同类变体；
  - 每条记录 ack_id/text/context 许可与禁止/model_revision/voice_hash/prompt_hash/
    wav_sha256/duration/loudness(RMS,Peak dBFS)/sample_rate；
  - 原始 24kHz（CosyVoice2 原生）+ 48kHz 播放母版（设备格式预转，属准备工作，
    逐 trial 的 wav_decode 测量针对播放母版）。

输出：data/processed/rebuild/tts_restart/acks/*.wav + ack_registry.json
用法：.venv-tts\\Scripts\\python.exe -u scripts\\rebuild\\tts_restart_synth_acks.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(ROOT / "data" / "cache") if "ROOT" in globals() else str(Path(__file__).resolve().parents[2] / "data" / "cache"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "CosyVoice"))
sys.path.insert(0, str(ROOT / "third_party" / "CosyVoice" / "third_party" / "Matcha-TTS"))

MODEL_DIR = ROOT / "pretrained_models" / "CosyVoice2-0.5B"
PROMPT_CACHE = ROOT / "data" / "processed" / "tts" / "_prompt.json"
OUT_DIR = ROOT / "data" / "processed" / "rebuild" / "tts_restart"
ACK_DIR = OUT_DIR / "acks"
REGISTRY = OUT_DIR / "ack_registry.json"
DEVICE_SR = 48000

ACKS = [
    {"ack_id": "ack_listen_01", "text": "收到，我在听，请继续说。",
     "allowed_context": "generic_user_interruption",
     "prohibited_context": ["diagnosis", "medication_change",
                            "emergency_disposition"]},
    {"ack_id": "ack_listen_02", "text": "嗯，我在听，您接着说。",
     "allowed_context": "generic_user_interruption",
     "prohibited_context": ["diagnosis", "medication_change",
                            "emergency_disposition"]},
    {"ack_id": "ack_confirm_01", "text": "好的，请讲。",
     "allowed_context": "generic_user_interruption",
     "prohibited_context": ["diagnosis", "medication_change",
                            "emergency_disposition"]},
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    from tts.wetext_shim import install_shim
    install_shim()
    from cosyvoice.cli.cosyvoice import CosyVoice2
    import cosyvoice.utils.file_utils as _fu
    import cosyvoice.cli.frontend as _fe

    def load_prompt_wav(path, sr=16000):
        data, s = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T).mean(dim=0, keepdim=True)
        if s != sr:
            wav = torchaudio.transforms.Resample(s, sr)(wav)
        return wav

    _fu.load_wav = load_prompt_wav
    _fe.load_wav = load_prompt_wav

    d = json.loads(PROMPT_CACHE.read_text(encoding="utf-8"))
    prompt_wav, prompt_text = d["wav"], d["text"]
    voice_hash = sha256_file(Path(prompt_wav))
    prompt_hash = hashlib.sha256(
        (prompt_wav + "|" + prompt_text).encode("utf-8")).hexdigest()
    model_revision = hashlib.sha256(
        (MODEL_DIR / "cosyvoice2.yaml").read_bytes()
        + (MODEL_DIR / "config.json").read_bytes()).hexdigest()[:16]
    print(f"[meta] voice={voice_hash[:12]} prompt={prompt_hash[:12]} "
          f"model_rev={model_revision}", flush=True)

    t0 = time.time()
    model = CosyVoice2(str(MODEL_DIR), load_jit=False, load_trt=False,
                       load_vllm=False, fp16=True)
    print(f"[tts] loaded {time.time() - t0:.1f}s", flush=True)
    resampler = torchaudio.transforms.Resample(model.sample_rate, DEVICE_SR)

    ACK_DIR.mkdir(parents=True, exist_ok=True)
    registry = []
    failures = []
    for ack in ACKS:
        rec = dict(ack)
        try:
            chunks = []
            for out in model.inference_zero_shot(
                    ack["text"], prompt_text, prompt_wav, stream=False):
                chunks.append(out["tts_speech"].cpu())
            wav = torch.cat(chunks, dim=1)          # (1, N) @ model.sample_rate
            wav48 = resampler(wav)
            sr = model.sample_rate
            p24 = ACK_DIR / f"{ack['ack_id']}_{sr}.wav"
            p48 = ACK_DIR / f"{ack['ack_id']}_{DEVICE_SR}.wav"
            sf.write(str(p24), wav.squeeze(0).numpy(), sr)
            sf.write(str(p48), wav48.squeeze(0).numpy(), DEVICE_SR)
            x = wav48.squeeze(0).numpy()
            rms = float(np.sqrt(np.mean(x ** 2)))
            peak = float(np.max(np.abs(x)))
            rec.update({
                "sample_rate": sr, "playback_sr": DEVICE_SR,
                "wav_24k": str(p24.relative_to(ROOT)),
                "wav_48k": str(p48.relative_to(ROOT)),
                "wav_sha256": sha256_file(p24),
                "wav48_sha256": sha256_file(p48),
                "voice_hash": voice_hash, "prompt_hash": prompt_hash,
                "tts_model_revision": f"CosyVoice2-0.5B:{model_revision}",
                "duration_s": round(len(x) / DEVICE_SR, 3),
                "loudness_rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 2),
                "loudness_peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2),
                "synth_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "prompt_text": prompt_text,
            })
            print(f"[ack] {ack['ack_id']} dur={rec['duration_s']}s "
                  f"rms={rec['loudness_rms_dbfs']}dBFS", flush=True)
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            failures.append(rec)
            print(f"[ack] {ack['ack_id']} FAILED: {e}", flush=True)
        registry.append(rec)

    out = {"schema": "tts-restart-cache-v1", "created":
           time.strftime("%Y-%m-%d %H:%M:%S"),
           "voice_hash": voice_hash, "prompt_hash": prompt_hash,
           "tts_model_revision": f"CosyVoice2-0.5B:{model_revision}",
           "wrong_context_policy": "no_playback",
           "acks": registry, "failures": failures}
    REGISTRY.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[save] {len(registry)} acks -> {REGISTRY}", flush=True)


if __name__ == "__main__":
    main()
