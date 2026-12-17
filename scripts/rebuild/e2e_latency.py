# -*- coding: utf-8 -*-
"""rebuild/e2e_latency.py — E5 真实数据链端到端延迟（审计重建版）。

链（每 trial 全部真实派生，禁止随机取缓存 gate 输入）：
  current_audio(dev query wav[:t]) → VAD(0.4s chunk, 能量口径)
  → streaming ASR partial（SenseVoice-Small 快路；whisper-medium/small 仅对照）
  → trie 概念命中（当前 ASR 文本） → 在线 bge-small-zh 嵌入（当前 ASR 文本）
  → 证据向量（真实 dp 时间线上下文 + v_t/c_t/r_t 来自当前音频）
  → learned gate v2 推理（CPU, batch=1） → playback cancel（PlaybackContract
  真实契约） → outer resume rule（AcousticFSMController 真实规则）→ resume。

可追溯性：每 trial 记录 chat_id/dp_id/t/partial_text/evidence/xt_sha1 及
gate_sig = sha1(chat_id|dp_id|t|partial_sha|evidence|xt_sha)；
测试 tests/test_e2e_latency_rebuild.py 重算 sig 与 percentile。

冷/热启动：主进程内每前端首个 trial 记 cold(in_process_first)、其余 hot；
另支持 --cold-once K 子进程模式（每次全新进程只测 1 trial，追加写
e2e_latency_cold.jsonl），主流程汇总时并入 cold_process。

用法：
  conda\\fdmva\\python.exe -u scripts\\rebuild\\e2e_latency.py --trials 60
  conda\\fdmva\\python.exe -u scripts\\rebuild\\e2e_latency.py --cold-once 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / "data" / "cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")       # HF 出站被代理拦截，纯缓存
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))

PROC = LAB / "data" / "processed"
OUT_DIR = PROC / "rebuild"
OUT_JSON = OUT_DIR / "e2e_latency.json"
COLD_JSONL = OUT_DIR / "e2e_latency_cold.jsonl"
ASR_ROOT = Path(os.environ["MMEDFD_QUERY_AUDIO_ROOT"])
SENSEVOICE_DIR = (LAB / "data" / "cache" / "modelscope" / "models"
                  / "iic--SenseVoiceSmall" / "snapshots" / "master")
MEDIUM_DIR = LAB / "models" / "e0" / "whisper-medium-dual" / "final"
SMALL_DIR = LAB / "models" / "e0" / "whisper-small-dual" / "best"
GATE_CKPT = LAB / "models" / "learned_gate_v2" / "gate_final.pt"
CONCEPTS = PROC / "concepts.txt"
SR = 16000
STEP_S = 0.4
MAX_LEN = 225
EMB_MODEL = "BAAI/bge-small-zh-v1.5"

_rng = np.random.default_rng(42)
_WAV_CACHE: dict[str, np.ndarray] = {}


def sha1(s: str | bytes) -> str:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return hashlib.sha1(b).hexdigest()


def pct(samples: list[float]) -> dict:
    a = np.asarray(samples, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3),
            "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


# ---------------------------------------------------------------- 数据
def read_wav(path: str) -> np.ndarray:
    if path not in _WAV_CACHE:
        import soundfile as sf
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        assert sr == SR
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        _WAV_CACHE[path] = wav
    return _WAV_CACHE[path]


def load_trial_dps(n: int) -> list[dict]:
    """dev/scale_1.0 决策点 × 真实 query 音频 × 真实 agent 段文本。

    t_source: decision_time 落在 query 音频覆盖区内则用真实决策时刻，
    否则在覆盖区内均匀采样（语料无 barge-in 注入音频资产，如实记录）。
    """
    from mmedfd.data.oracle import load_decision_points
    from mmedfd.env.decision import decision_time

    idx = json.loads((PROC / "align" / "query_index.json").read_text(encoding="utf-8"))
    chat_to_file = idx["chat_to_file"]
    sess = {}
    with open(PROC / "tts" / "sessions_tts.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            wav = ASR_ROOT / "gen_audio" / "query" / f"{chat_to_file.get(d['chat_id'])}.wav" \
                if chat_to_file.get(d["chat_id"]) else None
            if wav and wav.exists():
                sess[d["chat_id"]] = {
                    "wav": str(wav), "query_dur": float(d["query"]["duration"]),
                    "segments": [s.get("text", "") for s in d.get("segments", [])]}
    dps = [d for d in load_decision_points(PROC / "decision_points_v2.jsonl")
           if d.get("split") == "dev" and float(d["gap_scale"]) == 1.0
           and d["chat_id"] in sess]
    dps.sort(key=lambda d: d["dp_id"])
    # 按 anchor 分层 × 会话轮转：保证锚点类型多样且不单会话扎堆
    by_anchor: dict[str, dict[str, list[dict]]] = {}
    for d in dps:
        by_anchor.setdefault(d["anchor"], {}).setdefault(
            d["chat_id"], []).append(d)
    picked: list[dict] = []
    anchors = sorted(by_anchor)
    i = 0
    while len(picked) < n and anchors:
        a = anchors[i % len(anchors)]
        queues = by_anchor[a]
        chat = next((c for c in sorted(queues) if queues[c]), None)
        if chat is None:
            anchors.remove(a)
            continue
        picked.append(queues[chat].pop(0))
        i += 1
        if i > n * 200:
            break
    trials = []
    for d in picked[:n]:
        s = sess[d["chat_id"]]
        t_dec = decision_time(d)
        if 0.4 <= t_dec <= s["query_dur"]:
            t, src = t_dec, "decision_time"
        else:
            hi = max(1.2, min(6.0, s["query_dur"]))
            t = float(_rng.uniform(1.2, hi)) if hi > 1.2 else hi
            src = "sampled_in_query_coverage"
        seg_text = ""
        si = int(d.get("seg_idx", 0))
        if s["segments"]:
            seg_text = s["segments"][min(si, len(s["segments"]) - 1)]
        trials.append({"dp": d, "chat_id": d["chat_id"], "wav": s["wav"],
                       "t": round(t, 3), "t_source": t_src_fix(src),
                       "agent_text": seg_text, "oracle": d["oracle"]})
    return trials


def t_src_fix(s: str) -> str:
    return s


# ---------------------------------------------------------------- 前端
class SenseVoiceFE:
    name = "sensevoice_small"

    def __init__(self) -> None:
        from funasr import AutoModel
        t0 = time.time()
        self.m = AutoModel(model=str(SENSEVOICE_DIR), device="cuda:0",
                           disable_update=True)
        self.load_s = time.time() - t0
        self.has_conf = None

    def decode(self, audio: np.ndarray) -> tuple[str, float | None]:
        res = self.m.generate(input=audio, cache={}, language="zh",
                              use_itn=False, batch_size=1)
        r0 = res[0]
        if self.has_conf is None:                      # 首调用探查可用字段
            self.has_conf = "score" in r0
            print(f"  [sensevoice] result keys={list(r0.keys())}", flush=True)
        import re
        text = re.sub(r"<\|[^|]+\|>", "", r0["text"])
        return text, (float(r0["score"]) if self.has_conf else None)


class WhisperFE:
    """HF whisper fp16 窗口重解码（output_scores → 真实 c_t 均值概率）。"""

    def __init__(self, model_dir: Path, name: str) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.name = name
        t0 = time.time()
        self.processor = WhisperProcessor.from_pretrained(
            str(model_dir), language="Chinese", task="transcribe")
        self.model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), torch_dtype=torch.float16).cuda().eval()
        self.model.generation_config.forced_decoder_ids = None
        self.model.generation_config.language = "chinese"
        self.model.generation_config.task = "transcribe"
        self.model.generation_config.max_length = MAX_LEN
        self.model.generation_config.num_beams = 1
        self.load_s = time.time() - t0

    def decode(self, audio: np.ndarray) -> tuple[str, float | None]:
        torch = self.torch
        with torch.inference_mode():
            feats = self.processor.feature_extractor(
                audio, sampling_rate=SR, return_tensors="pt")
            fin = feats.input_features.to("cuda", torch.float16)
            gen = self.model.generate(input_features=fin, max_length=MAX_LEN,
                                      output_scores=True,
                                      return_dict_in_generate=True)
            seq = gen.sequences[0].cpu().tolist()
            text = self.processor.tokenizer.decode(seq, skip_special_tokens=True)
            probs = []
            for sc, tok in zip(gen.scores, seq[-len(gen.scores):]
                               if gen.scores else []):
                p = torch.softmax(sc[0].float(), dim=-1)
                probs.append(float(p[tok]))
            c_t = float(np.mean(probs)) if probs else 1.0
        return text, c_t

    def sync(self) -> None:
        self.torch.cuda.synchronize()


# ---------------------------------------------------------------- 主流程
def build_runtime():
    """加载在线组件（automaton/embedder/gate/FSM/lexicon/timelines）。"""
    import torch
    from sentence_transformers import SentenceTransformer
    from mmedfd.data.timeline import load_redflag_lexicon
    from mmedfd.gates.fsm import AcousticFSMController
    from mmedfd.gates.learned_gate import build_model
    from mmedfd.metrics.hcwer import build_automaton, load_concepts

    t0 = time.time()
    A = build_automaton(load_concepts(CONCEPTS))
    t_auto = time.time() - t0

    t0 = time.time()
    embedder = SentenceTransformer(EMB_MODEL, device="cpu")  # 生产口径=CPU
    t_emb = time.time() - t0

    t0 = time.time()
    ckpt = torch.load(GATE_CKPT, map_location="cpu", weights_only=False)
    gate = build_model(risk_per_action=True)
    gate.load_state_dict(ckpt["model"])
    gate.eval()
    t_gate = time.time() - t0

    lexicon = load_redflag_lexicon(LAB / "data" / "lexicon" / "redflag.txt")
    timelines = {}
    with open(PROC / "timelines_v2" / "scale_1" / "timelines.jsonl",
              encoding="utf-8") as f:
        for line in f:
            tl = json.loads(line)
            timelines[tl["chat_id"]] = tl
    fsm = AcousticFSMController()
    return {"A": A, "embedder": embedder, "gate": gate, "lexicon": lexicon,
            "timelines": timelines, "fsm": fsm, "torch": torch,
            "load_times_s": {"automaton": round(t_auto, 3),
                             "embedder_cpu": round(t_emb, 3),
                             "gate_cpu": round(t_gate, 3)}}


def run_one_trial(fe, rt, tr: dict, trial_id: str, cold: bool,
                  cold_type: str) -> dict:
    """单次真实链 trial；所有 gate 输入由当前音频+真实上下文现场派生。"""
    from types import SimpleNamespace
    from mmedfd.gates.learned_gate import evidence_vector
    from mmedfd.gates.llm_gate import build_observation
    from mmedfd.metrics.hcwer import extract_concepts
    from mmedfd.control.playback import PlaybackContract

    torch = rt["torch"]
    dp = tr["dp"]
    wav = read_wav(tr["wav"])
    t = tr["t"]
    chunk = wav[max(0, int((t - STEP_S) * SR)): int(t * SR)]
    audio_prefix = wav[: int(t * SR)]

    # 播放契约：agent 正在播该 dp 对应段（真实应答文本）
    contract = PlaybackContract(tr["agent_text"] or "（空应答）")
    contract.apply("SPEAK", dt_s=0.4)

    rec = {"trial_id": trial_id, "frontend": fe.name, "cold": cold,
           "cold_type": cold_type, "chat_id": tr["chat_id"],
           "dp_id": dp["dp_id"], "anchor": dp["anchor"],
           "type": dp.get("type", ""), "t": t,
           "t_source": tr["t_source"], "oracle": tr["oracle"]}

    T0 = time.perf_counter()
    # 1) VAD（当前 0.4s chunk，能量口径）
    v_t = int(float(np.sqrt(np.mean(chunk ** 2))) > 0.02) if len(chunk) else 0
    T1 = time.perf_counter()
    # 2) streaming ASR partial（当前音频前缀）
    partial_text, c_raw = fe.decode(audio_prefix)
    if hasattr(fe, "sync"):
        fe.sync()
    T2 = time.perf_counter()
    # 3) trie 概念命中（当前 ASR 文本）
    hits = extract_concepts(partial_text, rt["A"])
    T3 = time.perf_counter()
    # 4) 在线嵌入（当前 ASR 文本，CPU bge-small-zh，L2 归一化）
    xt = rt["embedder"].encode([partial_text or " "], normalize_embeddings=True,
                               show_progress_bar=False)[0].astype(np.float32)
    T4 = time.perf_counter()
    # 5) 证据向量（真实 dp 上下文 + 当前音频派生的 v/c/r）
    obs = build_observation(dp, rt["timelines"][tr["chat_id"]], rt["lexicon"])
    obs["concept_hits"] = hits                      # ← 当前音频的命中
    ev = evidence_vector(dp, obs)
    ev_context = list(ev)
    ev[0] = float(v_t)                              # v_t ← 当前 chunk VAD
    ev[1] = float(c_raw) if c_raw is not None else 1.0  # c_t ← 当前 ASR 置信
    T5 = time.perf_counter()
    # 6) gate 推理（CPU batch=1）
    with torch.inference_mode():
        out = rt["gate"](torch.from_numpy(
            np.asarray([ev], dtype=np.float32)),
            torch.from_numpy(xt[None, :]))
        action_idx = int(out["action_logits"].argmax(-1).item())
    from mmedfd.gates.learned_gate import ACTIONS
    action = ACTIONS[action_idx]
    T6 = time.perf_counter()
    # 7) outer resume rule（真实 FSM 规则求值，obs 来自真实上下文）
    user_onset = float(v_t) * STEP_S
    silence = float(dp.get("context", {}).get("gap", 0.0) or 0.0)
    obs_ns = SimpleNamespace(
        agent_speaking=bool(dp.get("context", {}).get("agent_speaking", True)),
        user_onset_s=user_onset, silence_s=silence)
    rule_action = rt["fsm"].act(obs_ns)
    T7 = time.perf_counter()
    # 8) playback cancel（真实契约执行 gate 动作）
    cancel = contract.apply(action, dt_s=STEP_S,
                            safety_stop=(action == "YIELD"
                                         and dp["anchor"] == "red_flag"))
    T8 = time.perf_counter()
    # 9) resume（规则判 SPEAK 且缓冲可恢复 → 真实 SPEAK resume）
    resume_event = None
    if rule_action == "SPEAK" and contract.snapshot().resume_available:
        resume_event = contract.apply("SPEAK", dt_s=STEP_S).event
    T9 = time.perf_counter()

    stages = {"vad_ms": (T1 - T0) * 1e3, "asr_ms": (T2 - T1) * 1e3,
              "trie_ms": (T3 - T2) * 1e3, "embed_ms": (T4 - T3) * 1e3,
              "evidence_ms": (T5 - T4) * 1e3, "gate_ms": (T6 - T5) * 1e3,
              "rule_ms": (T7 - T6) * 1e3, "cancel_ms": (T8 - T7) * 1e3,
              "resume_ms": (T9 - T8) * 1e3, "e2e_ms": (T9 - T0) * 1e3}
    xt_sha = sha1(np.round(xt, 6).tobytes())
    p_sha = sha1(partial_text)
    rec.update(stages)
    rec.update({
        "partial_text": partial_text[:200], "partial_sha1": p_sha,
        "n_hits": len(hits), "hits": hits[:8], "c_t": ev[1],
        "v_t": v_t, "evidence": [round(x, 4) for x in ev],
        "evidence_context": [round(x, 4) for x in ev_context],
        "xt_sha1": xt_sha,
        "gate_sig": sha1(f"{tr['chat_id']}|{dp['dp_id']}|{t}|{p_sha}|"
                         f"{[round(x, 4) for x in ev]}|{xt_sha}"),
        "gate_action": action, "rule_action": rule_action,
        "playback_event": cancel.event, "resume_event": resume_event,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "concurrency": 1,
    })
    return rec


def aggregate(trials: list[dict]) -> dict:
    hot = [r for r in trials if not r["cold"]]
    stage_keys = ["vad_ms", "asr_ms", "trie_ms", "embed_ms", "evidence_ms",
                  "gate_ms", "rule_ms", "cancel_ms", "resume_ms", "e2e_ms"]
    agg = {"n_hot": len(hot),
           "hot": {k: pct([r[k] for r in hot]) for k in stage_keys}}
    # 决策质量辅助项（真实 oracle 对照；音频-上下文混合口径，仅作参考）
    from mmedfd.gates.llm_gate import score_predictions
    dps = []
    seen = {}
    preds = {}
    for r in hot:
        key = r["dp_id"]
        if key not in seen:
            dps.append({"dp_id": r["dp_id"], "anchor": r["anchor"],
                        "oracle": r["oracle"], "chat_id": r["chat_id"],
                        "type": r.get("type", ""), "t": r["t"],
                        "context": {}})
            seen[key] = True
        preds[key] = r["gate_action"]
    try:
        agg["decision_quality_aux"] = score_predictions(dps, preds)
    except Exception as e:  # noqa: BLE001
        agg["decision_quality_aux"] = {"error": str(e)}
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--frontends", default="sensevoice,medium,small")
    ap.add_argument("--cold-once", type=int, default=-1,
                    help=">=0: 子进程冷启动模式，只跑该编号 trial 并追加 cold jsonl")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.cold_once >= 0:
        # ---- 子进程冷启动：全新进程 → 加载 → 1 trial → 追加写 ----
        t_proc0 = time.perf_counter()
        trials = load_trial_dps(max(5, args.cold_once + 1))
        tr = trials[args.cold_once % len(trials)]
        rt = build_runtime()
        fe = SenseVoiceFE()
        rec = run_one_trial(fe, rt, tr, f"cold_proc_{args.cold_once}",
                            cold=True, cold_type="process_fresh")
        rec["process_to_decision_s"] = round(time.perf_counter() - t_proc0, 2)
        rec["load_times_s"] = {**rt["load_times_s"],
                               "frontend": round(fe.load_s, 2)}
        with open(COLD_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[cold {args.cold_once}] e2e={rec['e2e_ms']:.0f}ms "
              f"proc2decision={rec['process_to_decision_s']}s", flush=True)
        return

    trials = load_trial_dps(args.trials)
    n_cov = sum(1 for t in trials if t["t_source"] == "decision_time")
    print(f"[data] trials={len(trials)} decision_time_covered={n_cov}",
          flush=True)

    rt = build_runtime()
    fe_plan = []
    if "sensevoice" in args.frontends:
        fe_plan.append(("sensevoice", lambda: SenseVoiceFE()))
    if "medium" in args.frontends:
        fe_plan.append(("medium", lambda: WhisperFE(MEDIUM_DIR, "whisper_medium_dual")))
    if "small" in args.frontends:
        fe_plan.append(("small", lambda: WhisperFE(SMALL_DIR, "whisper_small_dual")))

    out = json.loads(OUT_JSON.read_text(encoding="utf-8")) \
        if OUT_JSON.exists() else {}
    out["meta"] = {
        "script": "scripts/rebuild/e2e_latency.py",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "chain": "current_audio→VAD→streaming ASR→trie→online bge embed→"
                 "evidence(real dp ctx + current-audio v/c/r)→gate v2(CPU)→"
                 "PlaybackContract cancel→FSM resume rule→resume",
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "concurrency": 1, "warmup": "1 decode per frontend before hot trials",
        "timer": "perf_counter per stage; cuda.synchronize after ASR",
        "audit": "no cached/random gate inputs; per-trial gate_sig 可追溯",
    }
    out.setdefault("frontends", {})

    for tag, ctor in fe_plan:
        fe = ctor()
        print(f"===== {fe.name} (load {fe.load_s:.1f}s) =====", flush=True)
        fe.decode(read_wav(trials[0]["wav"])[: int(1.2 * SR)])  # warmup(不计)
        recs = []
        for k, tr in enumerate(trials):
            cold = (k == 0)   # 该前端在本进程的首个 trial
            rec = run_one_trial(fe, rt, tr, f"{tag}_{k:03d}", cold,
                                "in_process_first" if cold else "")
            recs.append(rec)
            if (k + 1) % 20 == 0:
                print(f"  [{fe.name}] {k + 1}/{len(trials)}", flush=True)
        out["frontends"][fe.name] = {
            "load_s": round(fe.load_s, 2),
            "trials": recs, **aggregate(recs)}
        p = out["frontends"][fe.name]["hot"]["e2e_ms"]
        print(f"[{fe.name}] hot e2e p50={p['p50']} p95={p['p95']} "
              f"p99={p['p99']}", flush=True)
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        del fe
        rt["torch"].cuda.empty_cache()

    # ---- 子进程冷启动汇总（若已跑） ----
    if COLD_JSONL.exists():
        cold = [json.loads(l) for l in
                open(COLD_JSONL, encoding="utf-8")]
        out["cold_process"] = {
            "n": len(cold),
            "e2e_ms": pct([r["e2e_ms"] for r in cold]),
            "process_to_decision_s": pct(
                [r["process_to_decision_s"] for r in cold]),
            "trials": cold}
    out["uncovered"] = [
        "AEC/回声消除（无回声环境资产）",
        "声卡/OS 音频调度与播放缓冲真实下泄延迟（PlaybackContract 为契约层）",
        "网络传输（单机实测）",
        "TTS 首包/恢复：见 rebuild/e2e_latency_tts.json（.venv-tts 单独测）",
    ]
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[save] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
