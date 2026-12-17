# -*- coding: utf-8 -*-
"""rebuild/tts_restart_dynamic.py — P1-2：动态语义应答首音频路径（.venv-tts, GPU 3）。

口径（configs/tts_restart_cache_v1.yaml）：
  dynamic_meaningful_response_first_audio
    = restart_request → first_semantic_response_audio_buffer_submitted_to_audio_api
    含 response_text_ready + streaming_tts_first_chunk + audio_queue；
    不含 cached_acknowledgment（缓存首包不得冒充动态恢复）。
  目标：如实报告实测值，不预设 600ms 达成。

两臂（同一批真实应答文本，配对）：
  A full   ：整段应答流式合成 → 首 chunk 提交（CosyVoice2 基线，≈前测 6.1s）；
  B clause ：首句分块——按首个标点切出首分句（≥6 字）先合成先播，首 chunk 提交。

  response_text_ready：本补丁不测 LLM 生成（属 M4 慢路，前测 TTFT≈81ms），
  以预置真实文本就绪计时（text_ready_ms=0，假设如实声明）。

  音频 API：sounddevice 回调流 @48kHz（与 cached 探针同构），首回调时间戳。
  所有失败保留于 failures[]。

输出：data/processed/rebuild/tts_restart/dynamic_response.json
用法：.venv-tts\\Scripts\\python.exe -u scripts\\rebuild\\tts_restart_dynamic.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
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
SESSIONS = ROOT / "data" / "processed" / "sessions.jsonl"
OUT_JSON = ROOT / "data" / "processed" / "rebuild" / "tts_restart" / "dynamic_response.json"
DEVICE_SR = 48000
BLOCK = 1024


def pct(samples):
    import numpy as np
    a = np.asarray(samples, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def pick_responses(n: int = 6) -> list[str]:
    """真实 agent 应答段（40–90 字，动态语义应答代表）。"""
    seen, out = set(), []
    with open(SESSIONS, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            for seg in s.get("segments", []):
                t = seg.get("text", "").strip()
                if 40 <= len(t) <= 90 and t not in seen:
                    seen.add(t)
                    out.append(t)
            if len(out) >= n * 4:
                break
    out.sort(key=len)
    step = max(1, len(out) // n)
    return out[::step][:n]


def first_clause(text: str) -> str:
    """按首个句读标点切首分句；不足 6 字则到第二处标点；保底全文。"""
    parts = re.split(r"([，。、；！？,.;!?])", text, maxsplit=1)
    if len(parts) >= 3 and len(parts[0]) >= 6:
        return parts[0] + parts[1]
    parts = re.split(r"([，。、；！？,.;!?])", text, maxsplit=2)
    if len(parts) >= 5 and len(parts[0] + parts[1] + parts[2]) >= 6:
        return parts[0] + parts[1] + parts[2] + parts[3]
    return text


class AudioPlayer:
    """与 cached 探针同构的 PortAudio 回调流。"""

    def __init__(self, sr: int = DEVICE_SR, blocksize: int = BLOCK) -> None:
        import sounddevice as sd
        self._buf = None
        self._pos = 0
        self._lock = threading.Lock()
        self._first_cb = None
        self.stream = sd.OutputStream(
            samplerate=sr, channels=1, dtype="float32", blocksize=blocksize,
            callback=self._cb)
        self.stream.start()

    def _cb(self, outdata, frames, time_info, status) -> None:
        import numpy as np
        with self._lock:
            if self._buf is not None:
                n = min(frames, len(self._buf) - self._pos)
                if n > 0:
                    if self._first_cb is None:
                        self._first_cb = time.perf_counter()
                    outdata[:n, 0] = self._buf[self._pos:self._pos + n]
                    self._pos += n
                    if n < frames:
                        outdata[n:, 0] = 0.0
                    return
            outdata[:, 0] = 0.0

    def submit(self, x) -> None:
        import numpy as np
        with self._lock:
            self._buf = np.ascontiguousarray(x, dtype="float32")
            self._pos = 0
            self._first_cb = None

    def wait_first_cb(self, timeout: float = 3.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._first_cb is not None:
                    return self._first_cb
            time.sleep(0.001)
        return None

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


def main() -> None:
    import numpy as np  # noqa: F401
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
    t0 = time.time()
    model = CosyVoice2(str(MODEL_DIR), load_jit=False, load_trt=False,
                       load_vllm=False, fp16=True)
    load_s = time.time() - t0
    resampler = torchaudio.transforms.Resample(model.sample_rate, DEVICE_SR)
    player = AudioPlayer()
    print(f"[tts] loaded {load_s:.1f}s", flush=True)

    texts = pick_responses(6)
    print(f"[data] responses={len(texts)} lens={[len(t) for t in texts]}",
          flush=True)

    def synth_first_audio(text: str, trial_id: str, arm: str) -> dict:
        """restart_request → 首语义音频 buffer 提交音频 API。"""
        t0 = time.perf_counter()                    # restart_request
        text_ready_ms = 0.0                          # 预置文本就绪（声明）
        ttfc_ms, first_chunk = None, None
        audio_total = 0.0
        try:
            for out in model.inference_zero_shot(
                    text, prompt_text, prompt_wav, stream=True):
                if ttfc_ms is None:
                    torch.cuda.synchronize()
                    ttfc_ms = (time.perf_counter() - t0) * 1e3
                    first_chunk = out["tts_speech"].cpu()
                    break                          # 只需首 chunk
            if first_chunk is None:
                raise RuntimeError("no chunk yielded")
            x48 = resampler(first_chunk).squeeze(0).numpy()
            t1 = time.perf_counter()
            player.submit(x48)                     # → 音频队列
            t2 = time.perf_counter()
            t_cb = player.wait_first_cb(timeout=3.0)
            # 让首 chunk 放完（不阻塞后续测量的关键路径）
            time.sleep(min(len(x48) / DEVICE_SR, 2.0))
            return {"trial_id": trial_id, "arm": arm, "text": text,
                    "text_len": len(text), "text_ready_ms": text_ready_ms,
                    "ttfc_ms": ttfc_ms,
                    "first_chunk_s": round(
                        first_chunk.shape[1] / model.sample_rate, 3),
                    "queue_submit_ms": (t2 - t1) * 1e3,
                    "api_wait_ms": ((t_cb - t2) * 1e3) if t_cb else None,
                    "total_queue_ms": (t2 - t0) * 1e3,
                    "total_api_ms": ((t_cb - t0) * 1e3) if t_cb else None,
                    "error": None}
        except Exception as e:  # noqa: BLE001
            return {"trial_id": trial_id, "arm": arm, "text": text,
                    "text_len": len(text), "error": f"{type(e).__name__}: {e}"}

    trials, failures = [], []
    # warmup（不计）
    for out in model.inference_zero_shot("嗯。", prompt_text, prompt_wav,
                                         stream=True):
        break
    for i, tx in enumerate(texts):
        for arm, seg in (("full", tx), ("clause", first_clause(tx))):
            rec = synth_first_audio(seg, f"dyn_{i:02d}_{arm}", arm)
            rec["full_text"] = tx
            trials.append(rec)
            if rec["error"]:
                failures.append(rec)
            print(f"[dyn {i} {arm}] len={len(seg)} ttfc="
                  f"{rec.get('ttfc_ms')} total_api={rec.get('total_api_ms')} "
                  f"err={rec['error']}", flush=True)
    player.close()

    ok = [r for r in trials if not r["error"]]
    arms = {}
    for arm in ("full", "clause"):
        sub = [r for r in ok if r["arm"] == arm]
        arms[arm] = {
            "n": len(sub),
            "ttfc_ms": pct([r["ttfc_ms"] for r in sub]),
            "total_queue_ms": pct([r["total_queue_ms"] for r in sub]),
            "total_api_ms": pct([r["total_api_ms"] for r in sub]),
            "text_len_mean": round(
                sum(r["text_len"] for r in sub) / max(len(sub), 1), 1)}
    out = {
        "meta": {
            "script": "scripts/rebuild/tts_restart_dynamic.py",
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metric": "restart_request → first semantic response audio "
                      "buffer submitted to audio API (text_ready + TTFC + "
                      "queue); excludes cached_acknowledgment",
            "text_ready_assumption": "LLM 文本就绪不计（M4 慢路，前测 TTFT "
                                     "≈81ms 见 e2e_latency.json）；"
                                     "text_ready_ms=0 为声明假设",
            "baseline_ref": "前测整段 TTFC p50≈6129ms（e2e_latency_tts.json）",
            "load_s": round(load_s, 1),
            "claims": ["cached_ack_is_not_dynamic_tts_recovery",
                       "short_ack_is_not_clinical_answer",
                       "no_result_driven_600ms_guarantee"],
        },
        "arms": arms, "trials": trials, "failures": failures,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[save] full p50={arms['full']['total_api_ms'].get('p50')}ms "
          f"clause p50={arms['clause']['total_api_ms'].get('p50')}ms "
          f"failures={len(failures)}", flush=True)


if __name__ == "__main__":
    main()
