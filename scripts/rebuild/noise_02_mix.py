# -*- coding: utf-8 -*-
"""noise_02_mix.py — 真实环境噪声受控混合（冻结协议，确定性可复现）。

协议（冻结；任何改动须重跑全量并更新 manifest）：
  - 噪声源：DEMAND OHALLWAY/PCAFETER（16 通道 16kHz 单声道 wav，各 300s）；
  - 每 (chat_id, snr_db) 组合：seed = sha256(f"{chat_id}|{snr_db}") 前 8 hex；
    env = OHALLWAY(seed 偶) / PCAFETER(seed 奇)；通道 = (seed//2) % 16；
    offset = rng.uniform(0, noise_len − clip_len)（噪声不足则循环拼接）；
  - SNR 口径：RMS 能量比，gain = rms_speech / (rms_noise · 10^(snr/20))，
    全片段 RMS（不静音门控，与文本无关的客观口径）；
  - 防削波：peak>0.99 时整体缩放并记录 rescale；clipped_ratio=|x|≥0.999 占比；
  - 输出 PCM_16 wav（字节级确定性）：二次混合 sha256 必须一致（dev 小样本验证）。

用法：
  .venv\\Scripts\\python.exe scripts\\rebuild\\noise_02_mix.py --check   # dev 8 条×2 轮确定性验证
  .venv\\Scripts\\python.exe scripts\\rebuild\\noise_02_mix.py           # lockbox 126 × 3 SNR 全量
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

LAB = Path(__file__).resolve().parents[2]
ASR_ROOT = Path(os.environ["MMEDFD_QUERY_AUDIO_ROOT"])
OUT = LAB / "data" / "processed" / "rebuild" / "guard"
AUDIO_OUT = OUT / "noise_audio"
SNR_LIST = [15, 10, 5]
SEED_FMT = "{chat_id}|{snr_db}"
CLIP_LIMIT = 0.99


def load_noise_bank() -> dict[str, list[np.ndarray]]:
    """env → [16 通道波形(float32 16k)]（排序固定，确定性）。"""
    bank = {}
    ext = LAB / "data" / "noise" / "demand" / "extracted"
    for env in ("OHALLWAY", "PCAFETER"):
        # 目录名匹配（ch01.wav..ch16.wav 位于 <env>/ 下）
        files = sorted(p for p in ext.rglob("*.wav")
                       if env.lower() in str(p.parent).lower())
        arrs = []
        for f in files:
            a, sr = sf.read(str(f), dtype="float32", always_2d=True)
            assert sr == 16000, f"{f} sr={sr}"
            arrs.append(np.ascontiguousarray(a[:, 0]))
        bank[env] = arrs
        print(f"[noise] {env}: {len(arrs)} ch × {arrs[0].shape[0]/16000:.0f}s",
              flush=True)
    return bank


def mix_one(speech: np.ndarray, noise: np.ndarray, snr_db: float,
            rng: np.random.RandomState) -> tuple[np.ndarray, dict]:
    n = len(speech)
    if len(noise) > n + 16000:
        off = int(rng.uniform(0, len(noise) - n))
        seg = noise[off:off + n]
    else:                                       # 噪声不足 → 循环拼接
        reps = int(np.ceil(n / len(noise)))
        seg = np.tile(noise, reps)[:n]
        off = 0
    rms_s = float(np.sqrt(np.mean(speech ** 2)) + 1e-12)
    rms_n = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
    gain = rms_s / (rms_n * 10 ** (snr_db / 20.0))
    mix = speech + gain * seg
    peak = float(np.max(np.abs(mix)))
    rescaled = False
    if peak > CLIP_LIMIT:
        mix = mix * (CLIP_LIMIT / peak)
        peak = CLIP_LIMIT
        rescaled = True
    clipped_ratio = float(np.mean(np.abs(mix) >= 0.999))
    meta = {"offset_samples": off, "rms_speech": round(rms_s, 6),
            "rms_noise": round(rms_n, 6), "gain": round(float(gain), 6),
            "peak": round(peak, 4), "clipped_ratio": clipped_ratio,
            "rescaled": rescaled}
    return mix.astype(np.float32), meta


def session_seed(chat_id: str, snr_db: float) -> int:
    h = hashlib.sha256(SEED_FMT.format(chat_id=chat_id, snr_db=snr_db)
                       .encode()).hexdigest()
    return int(h[:8], 16)


def mix_rows(rows: list[dict], bank, snr_list, out_dir: Path,
             manifest_name: str) -> list[dict]:
    manifest = []
    for r in rows:
        wav = ASR_ROOT / "gen_audio" / "query" / f"{r['file_id']}.wav"
        speech, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        assert sr == 16000
        speech = speech[:, 0]
        for snr in snr_list:
            seed = session_seed(r["chat_id"], snr)
            env = "OHALLWAY" if seed % 2 == 0 else "PCAFETER"
            ch = (seed // 2) % len(bank[env])
            rng = np.random.RandomState(seed)
            mix, meta = mix_one(speech, bank[env][ch], snr, rng)
            od = out_dir / f"snr{snr}"
            od.mkdir(parents=True, exist_ok=True)
            op = od / f"{r['file_id']}.wav"
            sf.write(str(op), mix, 16000, subtype="PCM_16")
            manifest.append({
                "chat_id": r["chat_id"], "file_id": r["file_id"],
                "snr_db": snr, "env": env, "channel": ch, **meta,
                "out": str(op.relative_to(LAB)),
                "out_sha256": hashlib.sha256(op.read_bytes()).hexdigest()})
    return manifest


def load_lockbox_rows() -> list[dict]:
    return [json.loads(l) for l in
            open(OUT / "lockbox_pairs.jsonl", encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="dev 小样本两轮混合，验证 hash 一致与无削波")
    args = ap.parse_args()
    bank = load_noise_bank()

    if args.check:
        rows = load_lockbox_rows()[:8]      # dev 小样本替身（lockbox 内容不出库）
        for rnd in (1, 2):
            m = mix_rows(rows, bank, SNR_LIST, OUT / "noise_audio_check",
                         f"check_round{rnd}")
            (OUT / f"mix_check_round{rnd}.json").write_text(
                json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        m1 = json.loads((OUT / "mix_check_round1.json").read_text(encoding="utf-8"))
        m2 = json.loads((OUT / "mix_check_round2.json").read_text(encoding="utf-8"))
        h1 = [x["out_sha256"] for x in m1]
        h2 = [x["out_sha256"] for x in m2]
        det_ok = h1 == h2
        clip_max = max(x["clipped_ratio"] for x in m1)
        n_rescale = sum(1 for x in m1 if x["rescaled"])
        result = {"deterministic_hash_equal": det_ok,
                  "n_files": len(m1), "max_clipped_ratio": clip_max,
                  "n_rescaled": n_rescale,
                  "rms_noise_range": [min(x["rms_noise"] for x in m1),
                                      max(x["rms_noise"] for x in m1)],
                  "pass": det_ok and clip_max == 0.0}
        (OUT / "mix_check.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[check] hash_equal={det_ok} clip_max={clip_max} "
              f"rescaled={n_rescale} pass={result['pass']}", flush=True)
        if not result["pass"]:
            sys.exit(2)
        return

    rows = load_lockbox_rows()
    manifest = mix_rows(rows, bank, SNR_LIST, AUDIO_OUT, "mix_manifest")
    (OUT / "mix_manifest.json").write_text(json.dumps({
        "protocol": {
            "seed": "sha256(chat_id|snr_db)[:8] hex",
            "env_assign": "OHALLWAY(seed偶)/PCAFETER(seed奇)",
            "channel": "(seed//2)%16",
            "offset": "rng.uniform(0, noise_len−clip_len)；不足循环拼接",
            "snr": "RMS 全片段能量比 gain=rms_s/(rms_n·10^(snr/20))",
            "clip_guard": "peak>0.99 整体缩放；clipped_ratio=|x|≥0.999",
            "output": "PCM_16 wav，字节级确定性",
            "snr_frozen": "15/10/5 dB 预先固定，未按结果调整",
        },
        "n_files": len(manifest),
        "clipped_max": max(x["clipped_ratio"] for x in manifest),
        "n_rescaled": sum(1 for x in manifest if x["rescaled"]),
        "files": manifest,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[mix] {len(manifest)} files -> {AUDIO_OUT} "
          f"(rescaled={sum(1 for x in manifest if x['rescaled'])})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
