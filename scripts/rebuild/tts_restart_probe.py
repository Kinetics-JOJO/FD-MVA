# -*- coding: utf-8 -*-
"""rebuild/tts_restart_probe.py — P1-2：cached-ack 首音频路径实测（conda/fdmva）。

度量（configs/tts_restart_cache_v1.yaml 口径）：
  cached_ack_first_audio = restart_request → first_cached_audio_buffer_
  submitted_to_audio_api（含 cache_lookup + wav_decode + audio_queue）。
  目标 p50 300 / p95 600ms（如实实测，不预设达成）。

  音频 API 双时间戳（sounddevice/PortAudio 回调流，48kHz mono float32）：
    total_queue_ms   = 软件播放队列提交（lookup+decode+入队）——纯软件路径；
    total_api_ms     = 设备首次回调拉取音频块（音频 API 真正开始消费首 buffer，
                       最接近"可闻"的可观测点；DAC/HDMI/扬声器之后仍不可观测）。
  阻塞式 write 对大于 host buffer 的 wav 会阻塞到放完，不能作提交时间戳（已验证：
  write 返回≈整段时长），故用回调流。

  - 热 trial ×30（持久流，OS 盘缓存热）+ 错误上下文 ×6（no_playback 验证）；
  - 冷 trial：--cold-once K 全新进程各 1 次（进程冷 + 文件首触 + 设备首唤醒）；
  - buffer-resume：PlaybackContract 契约层单独成节（与新 TTS 应答分离）；
  - DAC/HDMI/扬声器链路可闻延迟：未覆盖（声明）。

输出：data/processed/rebuild/tts_restart/cached_ack.json（逐 trial 原始数组）
用法：
  conda\\fdmva\\python.exe -u scripts\\rebuild\\tts_restart_probe.py
  conda\\_launch_detached 不需要；前台即可。冷：--cold-once 0..4
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2]
OUT_DIR = LAB / "data" / "processed" / "rebuild" / "tts_restart"
REGISTRY = OUT_DIR / "ack_registry.json"
OUT_JSON = OUT_DIR / "cached_ack.json"
COLD_JSONL = OUT_DIR / "cached_ack_cold.jsonl"
DEVICE_SR = 48000
BLOCK = 1024  # frames/callback ≈ 21.3ms @48kHz


def pct(samples: list[float]) -> dict:
    a = np.asarray(samples, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


class AckCache:
    """确认语缓存：context 策略 + 查找 + 解码（播放母版 48kHz）。"""

    def __init__(self, registry: dict) -> None:
        self.acks = {a["ack_id"]: a for a in registry["acks"]
                     if "error" not in a}
        self.policy = registry.get("wrong_context_policy", "no_playback")

    def select(self, context: str) -> dict | None:
        for a in self.acks.values():
            if context in a.get("prohibited_context", []):
                return None
            if context == a["allowed_context"]:
                return a
        return None  # 未授权上下文一律不放（保守默认）

    def decode(self, ack: dict) -> np.ndarray:
        import soundfile as sf
        p = LAB / ack["wav_48k"]
        x, sr = sf.read(str(p), dtype="float32", always_2d=False)
        assert sr == DEVICE_SR
        return x


class AudioPlayer:
    """PortAudio 回调输出流：内部队列 + 首回调时间戳 + 播完等待。"""

    def __init__(self, sr: int = DEVICE_SR, blocksize: int = BLOCK) -> None:
        import sounddevice as sd
        self._buf = np.zeros(0, dtype="float32")
        self._pos = 0
        self._lock = threading.Lock()
        self._first_cb: float | None = None
        self.stream = sd.OutputStream(
            samplerate=sr, channels=1, dtype="float32", blocksize=blocksize,
            callback=self._cb)
        self.stream.start()

    def _cb(self, outdata, frames, time_info, status) -> None:
        with self._lock:
            n = min(frames, len(self._buf) - self._pos)
            if n > 0:
                if self._first_cb is None:
                    self._first_cb = time.perf_counter()
                outdata[:n, 0] = self._buf[self._pos:self._pos + n]
                self._pos += n
                if n < frames:
                    outdata[n:, 0] = 0.0
            else:
                outdata[:, 0] = 0.0

    def submit(self, x: np.ndarray) -> None:
        with self._lock:
            self._buf = np.ascontiguousarray(x, dtype="float32")
            self._pos = 0
            self._first_cb = None

    def wait_first_cb(self, timeout: float = 2.0) -> float | None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._first_cb is not None:
                    return self._first_cb
            time.sleep(0.0005)
        return None

    def wait_drained(self, timeout: float = 6.0) -> None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._pos >= len(self._buf):
                    return
            time.sleep(0.01)

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


def run_cached_trial(cache: AckCache, player: AudioPlayer, context: str,
                     trial_id: str, cold: bool, cold_type: str) -> dict:
    t0 = time.perf_counter()                       # restart_request
    ack = cache.select(context)                    # cache_lookup + 策略
    t1 = time.perf_counter()
    rec = {"trial_id": trial_id, "context": context, "cold": cold,
           "cold_type": cold_type, "hit": ack is not None,
           "played": False, "lookup_ms": (t1 - t0) * 1e3}
    if ack is None:                                # 禁止上下文 → 不播放
        rec.update({"ack_id": None, "decode_ms": None, "queue_ms": None,
                    "total_queue_ms": (t1 - t0) * 1e3, "total_api_ms": None})
        return rec
    x = cache.decode(ack)                          # wav_decode
    t2 = time.perf_counter()
    player.submit(x)                               # → 软件播放队列
    t3 = time.perf_counter()
    t_cb = player.wait_first_cb(timeout=2.0)       # → 设备首回调（API 消费）
    t4 = time.perf_counter()
    rec.update({
        "ack_id": ack["ack_id"], "played": t_cb is not None,
        "decode_ms": (t2 - t1) * 1e3, "queue_ms": (t3 - t2) * 1e3,
        "total_queue_ms": (t3 - t0) * 1e3,
        "api_wait_ms": ((t_cb - t3) * 1e3) if t_cb else None,
        "total_api_ms": ((t_cb - t0) * 1e3) if t_cb else None,
        "cb_timeout_s": round(t4 - t3, 3) if t_cb is None else None,
        "wav48_sha256": ack["wav48_sha256"][:16],
        "ack_duration_s": ack["duration_s"],
        "audio_api": "sounddevice/PortAudio callback stream @48kHz mono, "
                     "blocksize=1024 (21.3ms); first-callback timestamp",
    })
    player.wait_drained(timeout=ack["duration_s"] + 1.5)  # 放完再下一 trial
    return rec


def bench_buffer_resume(n: int = 30) -> dict:
    """PlaybackContract 保留缓冲 resume（契约层，与新 TTS 应答分离）。"""
    import sys
    sys.path.insert(0, str(LAB / "src"))
    from mmedfd.control.playback import PlaybackContract
    samples = []
    for _ in range(n):
        c = PlaybackContract("这是一段用于测试保留缓冲恢复的应答文本，"
                             "模拟 agent 正在播放中被用户打断的场景。" * 3)
        c.apply("SPEAK", dt_s=0.4)
        c.apply("YIELD", dt_s=0.4)                 # barge-in → 保留缓冲
        assert c.snapshot().resume_available
        t0 = time.perf_counter()
        c.apply("SPEAK", dt_s=0.4)                 # 契约层 resume
        samples.append((time.perf_counter() - t0) * 1e3)
    return {**pct(samples),
            "claim": "software contract queue only — NOT audible device "
                     "latency, NOT new TTS response"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-hot", type=int, default=30)
    ap.add_argument("--cold-once", type=int, default=-1)
    ap.add_argument("--merge-only", action="store_true",
                    help="只把 cold jsonl 合并进既有 JSON")
    args = ap.parse_args()

    registry = load_registry()
    cache = AckCache(registry)

    if args.cold_once >= 0:
        t_proc = time.perf_counter()
        player = AudioPlayer()
        ack_id = sorted(cache.acks)[args.cold_once % len(cache.acks)]
        context = cache.acks[ack_id]["allowed_context"]
        rec = run_cached_trial(cache, player, context,
                               f"cold_{args.cold_once}", True, "process_fresh")
        rec["process_to_first_cb_s"] = round(time.perf_counter() - t_proc, 3)
        player.close()
        with open(COLD_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[cold {args.cold_once}] api={rec['total_api_ms']:.1f}ms "
              f"queue={rec['total_queue_ms']:.1f}ms "
              f"proc={rec['process_to_first_cb_s']}s", flush=True)
        return

    recs: list[dict] = []
    if not args.merge_only:
        player = AudioPlayer()
        ack_ids = sorted(cache.acks)
        # ---- 热 trial：授权上下文 ----
        for k in range(args.trials_hot):
            ack_id = ack_ids[k % len(ack_ids)]
            context = cache.acks[ack_id]["allowed_context"]
            rec = run_cached_trial(cache, player, context, f"hot_{k:03d}",
                                   False, "")
            recs.append(rec)
            if (k + 1) % 10 == 0:
                print(f"  [hot] {k + 1}/{args.trials_hot}", flush=True)
        # ---- 错误上下文（应 no_playback） ----
        for j, ctx in enumerate(["diagnosis", "medication_change",
                                 "emergency_disposition"] * 2):
            rec = run_cached_trial(cache, player, ctx, f"wrongctx_{j:02d}",
                                   False, "")
            recs.append(rec)
        player.close()

    hot = [r for r in recs if r["hit"]]
    wrong = [r for r in recs if not r["hit"]]
    out = json.loads(OUT_JSON.read_text(encoding="utf-8")) \
        if OUT_JSON.exists() else {}
    out["meta"] = {
        "script": "scripts/rebuild/tts_restart_probe.py",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metric": "restart_request → first cached audio buffer submitted "
                  "to audio API (cache_lookup+wav_decode+audio_queue); "
                  "excludes llm_generation/dynamic_tts",
        "two_timestamps": "total_queue_ms=软件队列提交; total_api_ms=设备"
                          "首次回调拉取(最接近可闻的可观测点)",
        "blocking_write_rejected": "阻塞 write 对大于 host buffer 的 wav "
                                   "阻塞至放完，不能作提交时间戳（预实验 "
                                   "p50≈3069ms≈ack 时长，弃用）",
        "target_p50_ms": 300, "target_p95_ms": 600,
        "audible_device_latency": "UNCOVERED — 首回调之后经 DAC/HDMI/扬声器"
                                  "的可闻延迟不可由 API 时间戳观测",
    }
    if not args.merge_only:
        out["hot"] = {
            "n": len(hot),
            "total_queue_ms": pct([r["total_queue_ms"] for r in hot]),
            "total_api_ms": pct([r["total_api_ms"] for r in hot]),
            "lookup_ms": pct([r["lookup_ms"] for r in hot]),
            "decode_ms": pct([r["decode_ms"] for r in hot]),
            "queue_ms": pct([r["queue_ms"] for r in hot]),
            "api_wait_ms": pct([r["api_wait_ms"] for r in hot]),
            "trials": hot,
        }
        out["wrong_context"] = {
            "n": len(wrong),
            "policy": registry.get("wrong_context_policy"),
            "n_played": sum(1 for r in wrong if r["played"]),
            "wrong_ack_rate": round(
                sum(1 for r in wrong if r["played"]) / max(len(wrong), 1), 4),
            "trials": wrong,
        }
        out["cache_hit_rate_allowed"] = round(
            sum(1 for r in hot if r["hit"]) / max(len(hot), 1), 4)
        out["buffer_resume_contract"] = bench_buffer_resume(30)
    # ---- 冷启动汇总（若已跑） ----
    if COLD_JSONL.exists():
        cold = [json.loads(l) for l in open(COLD_JSONL, encoding="utf-8")]
        out["cold_process"] = {
            "n": len(cold),
            "total_queue_ms": pct([r["total_queue_ms"] for r in cold]),
            "total_api_ms": pct([r["total_api_ms"] for r in cold]),
            "decode_ms": pct([r["decode_ms"] for r in cold]),
            "api_wait_ms": pct([r["api_wait_ms"] for r in cold]),
            "process_to_first_cb_s": pct([r["process_to_first_cb_s"]
                                          for r in cold]),
            "note": "进程冷 + 文件首触 + 设备首唤醒；OS 盘缓存自合成起"
                    "可能仍热，作为 best-effort cold 记录",
            "trials": cold}
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if not args.merge_only and hot:
        h = out["hot"]["total_api_ms"]
        q = out["hot"]["total_queue_ms"]
        print(f"[cached-ack] hot n={len(hot)} queue p50={q['p50']} "
              f"api p50={h['p50']} p95={h['p95']} p99={h['p99']}ms "
              f"wrong_ack={out['wrong_context']['n_played']}/{len(wrong)}",
              flush=True)
    print(f"[save] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
