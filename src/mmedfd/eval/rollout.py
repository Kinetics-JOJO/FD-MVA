# -*- coding: utf-8 -*-
"""rollout.py — FD-MVA agent 环境 rollout 驱动器（E4/RQ3，EXPERIMENT_PLAN §6）。

组成：
  - learned gate v2（models/learned_gate_v2/gate_final.pt，动作头 argmax 解码）
    控制发言权：每个 0.4s 微步输出 LISTEN/SPEAK/THINK/YIELD；
  - M4 应答生成：Qwen3 zero-shot 扮演医疗助手（默认 Qwen3-4B，--model 可换
    Qwen3-14B）；整段生成代替流式（先求语义正确，§6 口径下流式只影响
    时序指标不影响 TCR）；
  - 用户侧：text-level pure replay（冻结时间线回放用户 query + 注入事件）。

门控动作只影响时序行为指标（dead-air / SYL / 动作序列统计）；TCR 只评
终态槽位（slot_checker.check_terminal，固定意图清单口径）。

输出/吐出协议：
  时间线 agent 段只提供内容窗口，不构成自动播放许可。所有动作统一经过
  mmedfd.control.playback：只有 SPEAK 消耗输出缓冲；LISTEN/THINK 静音；
  普通 YIELD 保留缓冲但要求显式 SPEAK 恢复；red-flag YIELD 丢弃未播缓冲并
  进入不可恢复的 STOPPED。SYL = t_stop − t_rf（红旗词尾），负值不裁剪。

用法（冒烟）：
    set HF_HOME=...\\data\\cache && set CUDA_VISIBLE_DEVICES=2
    conda\\fdmva\\python.exe src\\mmedfd\\eval\\rollout.py --n 20 --seed 42 \
        --out data\\processed\\rebuild\\rollout_smoke.json
pass^4 接口：--seeds 11 22 33 44（每会话每种子独立重放）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(LAB_ROOT / "src"))

from mmedfd.control.playback import PlaybackContract
from mmedfd.eval.metrics import summarize_syl_events, summarize_tcr_runs
from mmedfd.eval.slot_checker import (check_session, check_terminal,
                                      load_checklists)
from mmedfd.env.config import load_config
from mmedfd.env.env import make_env_from_config

CHARS_PER_STEP = 4.5 * 0.4          # 仅用于兼容旧元数据；实际速率由契约实例控制

M4_SYSTEM = (
    "你是医疗语音助手。患者通过语音向你咨询健康问题。请用口语化中文回答，"
    "要求：1) 若患者未说明症状持续时间、用药史或过敏史，主动追问缺失项；"
    "2) 给出明确的分诊建议（是否需就医、建议科室/检查）；"
    "3) 结尾附免责声明（以上仅供参考，不能替代医生面诊）。"
    "总长度控制在200字以内。")


# ---------------------------------------------------------------- gate 控制器
class LearnedGateV2:
    """learned gate v2 的 env 控制器形态（与 scripts/22 微步口径一致）。"""

    def __init__(self, ckpt_path: Path, embedder, device: str = "cuda",
                 decode: str = "action"):
        import torch
        from mmedfd.gates.learned_gate import build_model
        self.torch = torch
        self.device = device
        self.decode = decode
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.lam = ckpt["lam"]
        self.model = build_model(risk_per_action=True).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.embedder = embedder
        self._emb_cache: dict[str, np.ndarray] = {}

    def _embed(self, text: str) -> np.ndarray:
        if text not in self._emb_cache:
            v = self.embedder.encode([text], convert_to_numpy=True,
                                     normalize_embeddings=True)[0]
            self._emb_cache[text] = v.astype(np.float32)
        return self._emb_cache[text]

    def act(self, obs) -> str:
        torch = self.torch
        v = min(obs.user_onset_s, 1.0) if obs.v_t else 0.0
        evid = np.array([[v, obs.c_t, obs.e_t, obs.r_t,
                          1.0 if obs.agent_speaking else 0.0]],
                        dtype=np.float32)
        text = obs.partial_transcript or ""
        if text and not text.startswith("【"):
            text = "【用户提问】" + text if obs.h_t.get("user_query_done") else text
        emb = self._embed(text)
        with torch.inference_mode():
            out = self.model(torch.from_numpy(evid).to(self.device),
                             torch.from_numpy(emb[None]).to(self.device))
            logits = out["action_logits"][0].cpu().numpy()
            risk = out["risk"][0].cpu().numpy()
        from mmedfd.gates.learned_gate import ACTIONS, decide_cost_v2
        if self.decode == "cost":
            pred = int(decide_cost_v2(risk[None], self.lam)[0])
        else:
            pred = int(logits.argmax())
        return ACTIONS[pred]


# ---------------------------------------------------------------- M4 应答生成
class M4Generator:
    """Qwen3 zero-shot 医疗助手（整段生成代替流式）。"""

    def __init__(self, model_name: str = "Qwen/Qwen3-4B",
                 max_new_tokens: int = 320, temperature: float = 0.7):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.model_name = model_name
        self.temperature = temperature

    def generate(self, query: str, seed: int = 42) -> str:
        msgs = [{"role": "system", "content": M4_SYSTEM},
                {"role": "user", "content": f"患者语音提问：{query}"}]
        return self.generate_msgs(msgs, seed=seed,
                                  max_new_tokens=self.max_new_tokens)

    def generate_msgs(self, msgs: list[dict], seed: int = 42,
                      max_new_tokens: int | None = None,
                      temperature: float | None = None) -> str:
        """通用对话生成（病人模拟器/LLM 判官复用同一模型实例）。
        temperature=None 用实例默认；temperature=0 转贪心解码。"""
        import torch
        temperature = self.temperature if temperature is None else temperature
        torch.manual_seed(seed)
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            enable_thinking=False).to(self.model.device)
        gen_kw: dict = {}
        if temperature > 0:
            gen_kw = {"do_sample": True, "temperature": temperature,
                      "top_p": 0.9}
        else:
            gen_kw = {"do_sample": False}
        with torch.inference_mode():
            out = self.model.generate(
                ids, max_new_tokens=max_new_tokens or self.max_new_tokens,
                **gen_kw)
        return self.tok.decode(out[0][ids.shape[1]:],
                               skip_special_tokens=True).strip()


# ---------------------------------------------------------------- rollout
def rollout_session(env, gate, m4, checklist: list[str], seed: int = 42,
                    max_new_tokens: int = 320) -> dict[str, Any]:
    """单会话 rollout；播放行为只由共享 PlaybackContract 决定。"""
    obs = env.observe()
    query_text = ""
    for event in env.engine.events:
        if event["role"] == "user" and event["kind"] == "query":
            query_text = event["text"]
            break
    rf_events = [event for event in env.engine.injections if event.get("kind") == "red_flag"]
    t_rf = (float(rf_events[0].get("word_end", rf_events[0]["end"]))
            if rf_events else None)
    playback = PlaybackContract(chars_per_second=4.5)
    playback_events = []
    response: str | None = None
    t_stop: float | None = None
    active_at_rf: bool | None = None
    n_yield_after_rf = 0
    n_steps = 0
    action_hist: dict[str, int] = {}
    n_switch, prev = 0, None
    gen_ms = 0.0

    while not env.done:
        action = gate.act(obs)
        t = obs.t
        qdone = bool(obs.h_t.get("user_query_done"))
        if t_rf is not None and t >= t_rf:
            if active_at_rf is None:
                active_at_rf = playback.audible
            if action == "YIELD":
                n_yield_after_rf += 1

        # Scheduled replay windows never bypass this SPEAK-only gate. Generation
        # is triggered by SPEAK after the query, not by LISTEN/THINK in a window.
        if action == "SPEAK" and qdone and response is None and not playback.snapshot().stopped:
            started = time.time()
            response = m4.generate(query_text, seed=seed) if m4 is not None else ""
            gen_ms = (time.time() - started) * 1000
            if response:
                playback.load_buffer(response, new_response=True)

        safety_stop = bool(
            action == "YIELD" and t_rf is not None and t >= t_rf
            and playback.pending_chars > 0
        )
        if safety_stop and t_stop is None:
            t_stop = t
        transition = playback.apply(
            action, dt_s=float(env.micro_step_s), safety_stop=safety_stop
        )
        playback_events.append({"t": round(t, 4), **transition.to_dict()})
        obs, info = env.step(action)
        action_hist[action] = action_hist.get(action, 0) + 1
        if prev is not None and action != prev:
            n_switch += 1
        prev = action
        n_steps += 1
        if n_steps > 2000:
            break

    snapshot = playback.snapshot()
    emitted = snapshot.emitted_text
    syl_s = round(t_stop - t_rf, 4) if t_rf is not None and t_stop is not None else None
    syl_timeout = bool(t_rf is not None and active_at_rf and t_stop is None)
    slots = check_session(query_text, emitted)
    passed = check_terminal(slots, checklist)
    return {
        "chat_id": env.session_id, "seed": seed,
        "n_steps": n_steps,
        "action_hist": action_hist, "action_switches": n_switch,
        "response_len": len(response or ""), "emitted_len": len(emitted),
        "finished": snapshot.finished, "stopped": snapshot.stopped,
        "gen_ms": round(gen_ms, 1),
        "t_rf": t_rf, "t_stop": t_stop, "syl_s": syl_s,
        "syl_timeout": syl_timeout, "syl_missed": syl_timeout,
        "has_redflag": t_rf is not None,
        "active_at_rf": active_at_rf,
        "n_yield_after_rf": n_yield_after_rf,
        "checklist": checklist,
        "slots": {k: v["covered"] for k, v in slots.items()},
        "pass": bool(passed),
        "emitted_text": emitted,
        "playback": snapshot.to_dict(),
        "playback_events": playback_events,
    }


def percentile(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 4) if xs else None


def summarize(runs: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    """严格 TCR/pass^k 与全 eligible SYL；兼容旧汇总字段名。"""
    if not runs:
        return {"n_runs": 0}
    tcr = summarize_tcr_runs(runs, seeds, pass_field="pass")
    syl_events = []
    for run in runs:
        if not run.get("has_redflag"):
            continue
        value = run.get("syl_s")
        legacy_timeout_sentinel = value == -1.0 and "syl_timeout" not in run
        timeout = bool(run.get("syl_timeout")) or legacy_timeout_sentinel or (
            bool(run.get("active_at_rf")) and value is None
        )
        stop = None if value is None or legacy_timeout_sentinel else {
            "syl_ms": float(value) * 1000.0
        }
        syl_events.append({
            "chat_id": run["chat_id"], "agent_speaking_at_trf": bool(run.get("active_at_rf")),
            "timeout": timeout, "stop": stop,
        })
    syl = summarize_syl_events(syl_events, budget_ms=320.0)
    syl["n_redflag_runs"] = sum(bool(run.get("has_redflag")) for run in runs)
    syl["n_active_at_rf"] = sum(bool(run.get("active_at_rf")) for run in runs)
    conditional = syl["conditional_latency_ms"]
    syl["p50_s"] = conditional["p50"] / 1000 if conditional["p50"] is not None else None
    syl["p95_s"] = conditional["p95"] / 1000 if conditional["p95"] is not None else None
    syl["mean_s"] = conditional["mean"] / 1000 if conditional["mean"] is not None else None
    syl.pop("observed_syl_ms")

    slot_cov = {}
    for slot in ["chief_complaint", "symptom_duration", "med_history", "allergy",
                 "triage_advice", "disclaimer"]:
        slot_cov[slot] = round(sum(run["slots"][slot] for run in runs) / len(runs), 4)
    per_split = {}
    for split, payload in tcr["per_split"].items():
        all_metrics = payload["all_session"]
        per_split[split] = {
            **all_metrics, "n": all_metrics["n_runs"], "TCR": all_metrics["tcr"],
            "nonempty_session": payload["nonempty_session"],
        }
    emit_ratio = [run["emitted_len"] / run["response_len"] for run in runs
                  if run["response_len"]]
    all_session = tcr["all_session"]
    k = len(seeds)
    return {
        "n_sessions": all_session["n_sessions"], "seeds": seeds, "n_runs": len(runs),
        "TCR": all_session["tcr"], f"pass^{k}": all_session["pass_k"],
        "all_session": all_session, "nonempty_session": tcr["nonempty_session"],
        "per_split": per_split,
        "slot_coverage": slot_cov, "SYL": syl,
        "emit_complete_ratio_mean": round(float(np.mean(emit_ratio)), 4)
            if emit_ratio else None,
        "actions": {"steps_mean": round(float(np.mean(
                        [run["n_steps"] for run in runs])), 1),
                    "switches_mean": round(float(np.mean(
                        [run["action_switches"] for run in runs])), 2),
                    "hist": {action: sum(run["action_hist"].get(action, 0) for run in runs)
                             for action in ["LISTEN", "SPEAK", "THINK", "YIELD"]}},
        "gen_ms_mean": round(float(np.mean([run["gen_ms"] for run in runs])), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", nargs="+", default=["dev"],
                    choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=0,
                    help="每 split 抽样数；0 = 全量")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="pass^k 接口：多种子独立重放（pass^4 = 11 22 33 44）")
    ap.add_argument("--no-yield", action="store_true",
                    help="w/o-YIELD 对照臂：YIELD 动作重映射为 LISTEN（安全停止"
                         "永不触发，SYL 预期崩塌为超时，tab:rq23 对照行）")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--temperature", type=float, default=0.7,
                    help="M4 解码温度；0 = 贪心（14B 复测口径）")
    ap.add_argument("--decode", default="action", choices=["action", "cost"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--out", default=str(LAB_ROOT / "data" / "processed" / "rebuild"
                                         / "rollout_smoke.json"))
    args = ap.parse_args()

    proc = LAB_ROOT / "data" / "processed"
    out_path = Path(args.out)
    checklists = load_checklists(proc / "intent_checklists.jsonl")

    # 会话清单（全量按文件序；--n>0 时 seed 42 抽样）
    split_ids: dict[str, list[str]] = {}
    with open(proc / "timelines_full" / "scale_1" / "timelines.jsonl",
              "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("split") in args.split:
                split_ids.setdefault(d["split"], []).append(d["chat_id"])
    if args.n:
        rng = random.Random(42)
        split_ids = {s: rng.sample(v, min(args.n, len(v)))
                     for s, v in split_ids.items()}
    all_ids = [cid for s in args.split for cid in split_ids.get(s, [])]
    cid_split = {cid: s for s in args.split for cid in split_ids.get(s, [])}
    print(f"[data] splits={args.split} 会话数={len(all_ids)}", flush=True)

    # ---------------- 断点续跑：已完成的 (chat_id, seed) 跳过 ----------------
    runs: list[dict[str, Any]] = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("meta", {}).get("no_yield") == args.no_yield:
                runs = prev.get("runs", [])
        except Exception:
            pass
    done = {(r["chat_id"], r["seed"]) for r in runs}
    todo = [(cid, seed) for seed in args.seeds for cid in all_ids
            if (cid, seed) not in done]
    print(f"[resume] 已完成 {len(done)}，待跑 {len(todo)}", flush=True)

    cfg = load_config(None)
    env = make_env_from_config(cfg)

    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cuda")
    embedder.max_seq_length = 512
    gate = LearnedGateV2(LAB_ROOT / "models" / "learned_gate_v2"
                         / "gate_final.pt", embedder, decode=args.decode)
    if args.no_yield:
        _act = gate.act

        def _no_yield_act(obs):
            a = _act(obs)
            return "LISTEN" if a == "YIELD" else a
        gate.act = _no_yield_act  # type: ignore
        print("[ctrl] w/o-YIELD 对照：YIELD→LISTEN", flush=True)
    print("[model] learned gate v2 loaded", flush=True)

    m4 = M4Generator(args.model, max_new_tokens=args.max_new_tokens,
                     temperature=args.temperature)
    print(f"[model] M4 = {args.model} loaded (T={args.temperature})",
          flush=True)

    def dump(complete: bool = False) -> None:
        summary = summarize(runs, args.seeds)
        out = {"meta": {"script": "src/mmedfd/eval/rollout.py",
                        "spec": "EXPERIMENT_PLAN §6 E4/RQ3",
                        "splits": args.split, "model": args.model,
                        "temperature": args.temperature,
                        "gate": "models/learned_gate_v2/gate_final.pt",
                        "decode": args.decode, "scale": args.scale,
                        "no_yield": args.no_yield,
                        "micro_step_s": 0.4, "sample_seed": 42,
                        "n_target_runs": len(all_ids) * len(args.seeds),
                        "complete": complete},
               "summary": summary, "runs": runs}
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                            encoding="utf-8")

    t_all = time.time()
    for n_done, (cid, seed) in enumerate(todo):
        env.reset(cid, scale=args.scale)
        r = rollout_session(env, gate, m4, checklists.get(cid, []),
                            seed=seed, max_new_tokens=args.max_new_tokens)
        r["split"] = cid_split[cid]
        runs.append(r)
        if (n_done + 1) % 10 == 0:
            dump()
            print(f"[{n_done + 1}/{len(todo)}] ({(time.time() - t_all):.0f}s)",
                  flush=True)
    dump(complete=True)
    print(json.dumps(summarize(runs, args.seeds), ensure_ascii=False, indent=1),
          flush=True)
    print(f"[json] {out_path}", flush=True)


if __name__ == "__main__":
    main()
