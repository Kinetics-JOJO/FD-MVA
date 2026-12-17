# -*- coding: utf-8 -*-
"""noise_03_asr.py — 噪声条件 ASR 转写（faster-whisper large-v3，与 lockbox
原评估完全一致的解码口径）。

条件：clean（原始 wav，漂移校验用）+ snr15 / snr10 / snr5（noise_02 混合）。
红线参数（与 11_align_query_all.py 一致）：
  language="zh", beam_size=5, word_timestamps=True,
  condition_on_previous_text=False, temperature=0.0, fp16；
  clip 均 <60s → 不启用 vad_filter。

输出（断点续跑，已有即跳过）：
  data/processed/rebuild/guard/noise_align/<cond>/<fid>.json

用法：
  set CUDA_VISIBLE_DEVICES=1
  .venv\\Scripts\\python.exe scripts\\rebuild\\noise_03_asr.py --budget 280
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
LAB = Path(__file__).resolve().parents[2]
_sp = os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages")
for _sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_nvrtc/bin"):
    _d = os.path.normpath(os.path.join(_sp, _sub))
    if os.path.isdir(_d):
        os.add_dll_directory(_d)
        os.environ["PATH"] = _d + os.pathsep + os.environ.get("PATH", "")

ASR_ROOT = Path(os.environ["MMEDFD_QUERY_AUDIO_ROOT"])
OUT = LAB / "data" / "processed" / "rebuild" / "guard"
MODEL_ID = "large-v3"
COMPUTE_TYPE = "float16"
CONDS = ["clean", "snr15", "snr10", "snr5"]


def decode_wav(wav_path: Path):
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    assert sr == 16000, f"{wav_path} sr={sr}"
    return np.ascontiguousarray(audio, dtype=np.float32)


def transcribe_one(model, wav_path: Path):
    audio = decode_wav(wav_path)
    dur = len(audio) / 16000.0
    segments, _ = model.transcribe(
        audio, language="zh", beam_size=5, word_timestamps=True,
        condition_on_previous_text=False, temperature=0.0,
        vad_filter=dur > 60.0)
    words, parts = [], []
    for seg in segments:
        parts.append(seg.text)
        for w in (seg.words or []):
            words.append({"w": w.word, "start": round(w.start, 3),
                          "end": round(w.end, 3),
                          "prob": round(w.probability, 5)})
    return {"text": "".join(parts), "words": words,
            "duration": round(dur, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=280)
    ap.add_argument("--conds", default=",".join(CONDS))
    args = ap.parse_args()
    conds = args.conds.split(",")

    rows = [json.loads(l) for l in
            open(OUT / "lockbox_pairs.jsonl", encoding="utf-8")]
    jobs = []
    for cond in conds:
        od = OUT / "noise_align" / cond
        od.mkdir(parents=True, exist_ok=True)
        for r in rows:
            tgt = od / f"{r['file_id']}.json"
            if tgt.exists():
                continue
            wav = (ASR_ROOT / "gen_audio" / "query" / f"{r['file_id']}.wav"
                   if cond == "clean" else
                   OUT / "noise_audio" / cond / f"{r['file_id']}.wav")
            jobs.append((cond, r, wav, tgt))
    print(f"[asr] jobs={len(jobs)} (conds={conds})", flush=True)
    if not jobs:
        print("[asr] nothing to do", flush=True)
        return

    from faster_whisper import WhisperModel
    t0 = time.time()
    model = WhisperModel(MODEL_ID, device="cuda", compute_type=COMPUTE_TYPE)
    print(f"[model] large-v3 fp16 loaded in {time.time()-t0:.1f}s", flush=True)

    t_start = time.time()
    n_done = 0
    for cond, r, wav, tgt in jobs:
        if time.time() - t_start > args.budget:
            print(f"[budget] exhausted after {n_done} files", flush=True)
            break
        try:
            res = transcribe_one(model, wav)
            res.update({"file_id": r["file_id"], "chat_id": r["chat_id"],
                        "condition": cond,
                        "meta": {"model": MODEL_ID, "compute_type": COMPUTE_TYPE,
                                 "language": "zh", "beam_size": 5,
                                 "word_timestamps": True,
                                 "condition_on_previous_text": False,
                                 "temperature": 0.0, "vad": False,
                                 "script": "scripts/rebuild/noise_03_asr.py"}})
            tgt.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            n_done += 1
        except Exception as e:  # 单文件失败不阻断
            (tgt.with_suffix(".fail.json")).write_text(json.dumps(
                {"file_id": r["file_id"], "condition": cond, "error": str(e)},
                ensure_ascii=False), encoding="utf-8")
        if n_done % 25 == 0 and n_done:
            el = time.time() - t_start
            print(f"[asr] {n_done}/{len(jobs)} ({el:.0f}s, "
                  f"~{el/n_done:.2f}s/file)", flush=True)
    print(f"[asr] done {n_done}/{len(jobs)} in {time.time()-t_start:.0f}s",
          flush=True)


if __name__ == "__main__":
    sys.exit(main())
