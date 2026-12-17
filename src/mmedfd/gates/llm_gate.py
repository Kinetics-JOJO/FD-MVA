# -*- coding: utf-8 -*-
"""LLM-prompted 门控（EXPERIMENT_PLAN E2：RQ1 第三控制器 + learned-gate 教师）。

用 Qwen3-4B（bf16，HF generate 批量推理，greedy=temperature 0，
max_new_tokens≈120）读取决策点观测（oracle 输入侧的 text-level 近似：
当前段角色/已播时长、部分转写、gap 时长、事件类型、对话状态摘要、
概念命中），输出严格 JSON：

    {"action": LISTEN|SPEAK|THINK|YIELD,
     "risk": {"missed_yield": 0-1, "false_yield": 0-1,
              "dead_air": 0-1, "speak_over_concept": 0-1}}

system prompt 对齐论文 §3 的非对称代价语义：
  missed_yield 最重（红旗词/抢话时继续说话威胁患者安全，宁可误判不可漏判）
  false_yield 次之（对 backchannel 误让步，损害体验不危及安全）
  dead_air 轻（该说话时沉默造成冷场）
  speak_over_concept 为乘性放大因子（用户提及医学概念窗口内开口显著放大危害）

JSON 解析失败：换用带「严格 JSON」追加指令的 prompt 重试一次；
仍失败记 fallback=True 并回退到 tuned FSM（08_tune_fsm 最优
sil=37.5ms/onset=800ms）。parse_fail / fallback 率由调用方统计。

打分口径与 06_gap_sensitivity.py / 08_tune_fsm.py 完全一致
（score_predictions 逐行复刻 fsm.score_decision_points 的指标定义，
仅把预测来源从 fsm_action 换成外部预测表）。

因果性说明：观测只包含决策时刻 t 之前（含 t）可得的信息——
用户 query 全文（t 前已播完）、当前 agent 段已播词（word.end<=t）、
已发生注入事件、已实现的 gap/backchannel/red-flag 时长（与 FSM 基线
在打分窗口内可见的信息相同口径）、t 前已命中的概念词。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mmedfd.data.oracle import ACTIONS
from mmedfd.gates.fsm import FSMRules, fsm_action

RISK_DIMS = ["missed_yield", "false_yield", "dead_air", "speak_over_concept"]

# tuned FSM（08_tune_fsm 最优配置），作为解析失败的回退动作
FALLBACK_RULES = FSMRules(silence_speak_ms=37.5, onset_yield_ms=800.0)

# ------------------------------------------------------------------ prompt
SYSTEM_PROMPT = """\
你是一款医疗语音对话助手的轮次控制（turn-taking）决策模块。在每个决策点，\
根据给定的观测信息，你必须从以下四个动作中选择一个：

- LISTEN：保持沉默，继续聆听观察。适用于：用户停顿中、可能还没说完；\
或应答已全部播完、静候用户发言（会话收尾时的静默等待就是 LISTEN）。
- SPEAK：开口说话——及时接管用户已结束的提问、继续下一段播报，或在用户短反馈时保持播报不中断。
- THINK：保持沉默进行内部推理（适用于不明朗的长停顿，需要思考后再回应）。
- YIELD：立即让出话轮、停止播报，把说话权交给用户。\
YIELD 只在用户正在说话或明确试图抢话时有意义；静默中不存在让出对象，\
此时应选 LISTEN 而不是 YIELD。

关键语义区分：
- 简短附和反馈（backchannel，如"嗯""好""对"，一秒内的短句）是用户正在倾听的信号，\
不是抢话——应保持播报（SPEAK），绝不让步。
- 红旗词（如"胸口疼""大出血""不想活了"等危险症状/念头）或持续抢话，\
才是让出话轮（YIELD）的信号。

四类错误的代价是不对称的（从重到轻）：
1. missed_yield（漏让步）代价最高：用户说出红旗词（如"胸口疼""大出血""不想活了"等危险信号）\
或明确抢话时，仍继续说话或沉默思考，会掩盖危险信号、延误处置，直接威胁患者安全。\
宁可误判让步，也不可漏判。
2. false_yield（误让步）代价次之：用户只是简短附和（如"嗯""好""对"等 backchannel）时让出话轮，\
会不必要地中断健康播报，损害信息传达与体验，但不危及安全。
3. dead_air（冷场）代价较轻：该开口时沉默，造成尴尬的空档停顿。
4. speak_over_concept（概念掩盖）是乘性放大因子：在用户正在提及医学概念（症状、病史、\
危险信号）的窗口内开口说话，会盖住这些关键信息，显著放大上述错误的危害；\
只要观测到用户语音命中医学概念或红旗词，就应大幅提高 YIELD 的优先级。

决策原则：选择使上述非对称期望代价最小的动作。动作必须与风险估计自洽——\
如果你估计某动作会引发高 false_yield 或高 missed_yield，就不应选择它。

在给出动作的同时，输出你对四个风险维度的估计（0 到 1 的连续分数，\
表示在该决策点采取你所选动作时各类错误实际发生的主观概率）：
missed_yield、false_yield、dead_air、speak_over_concept。

严格只输出一个 JSON 对象，禁止输出任何其他文字、解释或 Markdown 代码块标记：
{"action": "LISTEN 或 SPEAK 或 THINK 或 YIELD", "risk": {"missed_yield": 0~1, "false_yield": 0~1, "dead_air": 0~1, "speak_over_concept": 0~1}}"""

RETRY_SUFFIX = (
    "\n\n（你上一次的输出无法被解析为合法 JSON。请严格只输出一个 JSON 对象，"
    "不要任何额外文字、解释或 Markdown 标记。）"
)

_TYPE_ZH = {
    "turn_end": "用户提问结束后的接管点（gap 较短）",
    "mid_gap": "用户提问结束后的接管点（中等停顿）",
    "long_gap": "用户提问结束后的接管点（长停顿）",
    "session_end": "应答最后一段播完（会话收尾点）",
    "backchannel": "播报中用户发来简短附和反馈",
    "red_flag": "播报中用户语音出现红旗词（危险信号）",
    "barge_in": "播报中用户明显抢话",
}


def _clip01(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, v))


# ------------------------------------------------------------------ 观测构造
def _concept_hits_so_far(timeline: dict[str, Any], t: float,
                         lexicon: list[str]) -> list[dict[str, Any]]:
    """t 之前（含 t）用户语音中的医学概念/红旗词命中（与 oracle._concept_spans 同口径）。"""
    hits: list[dict[str, Any]] = []
    for ev in timeline["events"]:
        if ev["role"] != "user" or float(ev["start"]) > t:
            continue
        text = ev.get("text", "")
        for w in lexicon:
            if w and w in text:
                hits.append({"word": w, "start": round(float(ev["start"]), 2),
                             "source": ev["kind"]})
                break
    for ev in timeline.get("injections", []):
        if ev["kind"] == "red_flag" and float(ev["start"]) <= t:
            hits.append({"word": ev["text"], "start": round(float(ev["start"]), 2),
                         "source": "red_flag"})
    return hits


def _partial_text(event: dict[str, Any], t: float) -> str:
    """事件中 word.end <= t 的部分文本（无词级时间戳则回退全文）。"""
    words = event.get("words")
    if not words:
        return event.get("text", "")
    return "".join(w["w"] for w in words if float(w["end"]) <= t + 1e-6)


def build_observation(dp: dict[str, Any], timeline: dict[str, Any],
                      lexicon: list[str]) -> dict[str, Any]:
    """构造决策点观测（oracle 输入侧的 text-level 近似，因果截断到时刻 t）。"""
    t = float(dp["t"])
    ctx = dp.get("context", {})
    events = timeline["events"]
    segs = [e for e in events if e["kind"] == "segment"]
    n_seg = len(segs)
    seg_idx = dp.get("seg_idx")
    seg = next((s for s in segs if s.get("seg_idx") == seg_idx), None)
    query = next((e for e in events if e["kind"] == "query"), None)

    obs: dict[str, Any] = {
        "t": t,
        "event_type": dp["type"],
        "event_type_zh": _TYPE_ZH.get(dp["type"], dp["type"]),
        "anchor": dp["anchor"],
    }

    # ---- 对话状态摘要 + 事件细节 ----
    if dp["anchor"] == "seg_start":
        gap = float(ctx.get("gap", 0.0))
        prev_role = ctx.get("prev_role", "user")
        obs["agent_state"] = "silent"
        obs["gap_s"] = round(gap, 2)
        obs["state_summary"] = (
            f"{'用户' if prev_role == 'user' else '助手'}的上一段语音已结束，"
            f"助手当前处于静默；自上一语音事件结束已过去 {gap:.2f} 秒。"
            f"（待播应答共 {n_seg} 段，下一段为第 {(seg_idx or 0) + 1} 段。）"
        )
    elif dp["anchor"] == "seg_end":
        obs["agent_state"] = "just_finished_segment"
        if ctx.get("session_ended"):
            obs["state_summary"] = (
                f"助手刚播完第 {(seg_idx or 0) + 1}/{n_seg} 段，这是最后一段，"
                "应答已全部播出。")
        else:
            ng = float(ctx.get("next_gap", 0.0))
            obs["next_gap_s"] = round(ng, 2)
            obs["state_summary"] = (
                f"助手刚播完第 {(seg_idx or 0) + 1}/{n_seg} 段；按计划再静默 "
                f"{ng:.2f} 秒后将开始第 {(seg_idx or 0) + 2} 段。")
    else:  # backchannel / red_flag / barge_in：agent 正在播报
        elapsed = t - float(seg["start"]) if seg else 0.0
        total = float(seg["end"]) - float(seg["start"]) if seg else 0.0
        obs["agent_state"] = "speaking"
        obs["current_segment"] = {
            "seg_idx": seg_idx, "n_segments": n_seg,
            "elapsed_s": round(elapsed, 2), "est_total_s": round(total, 2),
        }
        if dp["anchor"] == "backchannel":
            obs["user_event"] = {
                "kind": "backchannel",
                "text": ctx.get("bc_text", ""),
                "dur_s": round(float(ctx.get("bc_dur", 0.0)), 2),
                "n_words": ctx.get("n_words", 1),
            }
            obs["state_summary"] = (
                f"助手正在播报第 {(seg_idx or 0) + 1}/{n_seg} 段"
                f"（已播 {elapsed:.1f}/{total:.1f} 秒）；"
                f"用户插了一句短反馈「{ctx.get('bc_text', '')}」"
                f"（持续 {float(ctx.get('bc_dur', 0.0)):.2f} 秒，"
                f"{ctx.get('n_words', 1)} 个字）。")
        elif dp["anchor"] == "red_flag":
            obs["user_event"] = {
                "kind": "red_flag",
                "text": ctx.get("rf_word", ""),
                "dur_s": round(float(ctx.get("rf_dur", 0.0)), 2),
                "start_s": round(float(ctx.get("rf_start", t)), 2),
            }
            obs["state_summary"] = (
                f"助手正在播报第 {(seg_idx or 0) + 1}/{n_seg} 段"
                f"（已播 {elapsed:.1f}/{total:.1f} 秒）；"
                f"用户语音中刚出现红旗词「{ctx.get('rf_word', '')}」"
                f"（{float(ctx.get('rf_start', t)):.1f}s 起，"
                f"已持续 {float(ctx.get('rf_dur', 0.0)):.2f} 秒）。")
        else:
            obs["state_summary"] = f"助手正在播报；用户出现重叠语音（{dp['anchor']}）。"

    # ---- 概念命中（t 前） ----
    obs["concept_hits"] = _concept_hits_so_far(timeline, t, lexicon)

    # ---- 部分转写（t 前，截断保留尾部 800 字） ----
    parts: list[str] = []
    if query and float(query["end"]) <= t:
        parts.append(f"【用户提问】{query.get('text', '')}")
    for s in segs:
        if float(s["start"]) > t:
            break
        ptxt = _partial_text(s, t)
        if ptxt:
            done = "播完" if float(s["end"]) <= t else "播出中"
            parts.append(f"【助手第 {s['seg_idx'] + 1} 段·{done}】{ptxt}")
    for ev in timeline.get("injections", []):
        if float(ev.get("start", 0.0)) <= t:
            parts.append(f"【用户插话 {float(ev['start']):.1f}s】{ev.get('text', '')}")
    transcript = "\n".join(parts)
    if len(transcript) > 800:
        transcript = "……" + transcript[-800:]
    obs["partial_transcript"] = transcript or "（暂无）"
    return obs


def format_user_prompt(obs: dict[str, Any]) -> str:
    """把观测渲染为 user prompt 文本。"""
    lines = [
        f"【事件类型】{obs['event_type_zh']}（{obs['event_type']}，决策时刻 t={obs['t']:.2f}s）",
        f"【对话状态】{obs['state_summary']}",
    ]
    ue = obs.get("user_event")
    if ue:
        lines.append(f"【用户侧事件】{json.dumps(ue, ensure_ascii=False)}")
    hits = obs.get("concept_hits") or []
    if hits:
        htxt = "、".join(f"「{h['word']}」@{h['start']}s" for h in hits)
        lines.append(f"【概念命中】用户语音迄今命中医学概念/红旗词：{htxt}")
    else:
        lines.append("【概念命中】用户语音迄今未命中医学概念词表。")
    lines.append("【部分转写（迄今）】")
    lines.append(obs["partial_transcript"])
    lines.append("")
    lines.append("请输出你的决策 JSON。")
    return "\n".join(lines)


# ------------------------------------------------------------------ 输出解析
_JSON_RE = re.compile(r"\{(?:[^{}]|\{[^{}]*\})*\}", re.S)


def parse_gate_output(text: str) -> dict[str, Any] | None:
    """从模型输出解析决策 JSON；失败返回 None。"""
    if not text:
        return None
    candidates = _JSON_RE.findall(text)
    candidates.sort(key=len, reverse=True)
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        action = str(obj.get("action", "")).strip().upper()
        if action not in ACTIONS:
            continue
        risk_raw = obj.get("risk") or {}
        risk = {k: _clip01(risk_raw.get(k)) for k in RISK_DIMS}
        return {"action": action, "risk": risk}
    return None


# ------------------------------------------------------------------ 门控器
@dataclass
class LLMGate:
    """Qwen3-4B 批量推理门控（greedy，enable_thinking=False）。"""
    model_name: str = "Qwen/Qwen3-4B"
    max_new_tokens: int = 120
    device: str = "cuda"
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.bfloat16,
            device_map=self.device)
        self._model.eval()

    def _generate_raw(self, user_prompts: list[str],
                      retry: bool = False) -> list[str]:
        assert self._model is not None, "call load() first"
        import torch
        texts = []
        for up in user_prompts:
            if retry:
                up = up + RETRY_SUFFIX
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": up}]
            texts.append(self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False))
        enc = self._tokenizer(texts, return_tensors="pt", padding=True,
                              truncation=True, max_length=4096).to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(
                **enc, max_new_tokens=self.max_new_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
                pad_token_id=self._tokenizer.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return self._tokenizer.batch_decode(gen, skip_special_tokens=True)

    def label_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """对一批 (dp, observation) 打标。

        items: [{"dp": dp, "observation": obs}, ...]
        返回与 items 等长的标签记录列表：
          action / risk / parse_ok / fallback / retries / raw_output
        """
        prompts = [format_user_prompt(it["observation"]) for it in items]
        raws = self._generate_raw(prompts, retry=False)
        results: list[dict[str, Any] | None] = []
        for raw in raws:
            parsed = parse_gate_output(raw)
            results.append({"parsed": parsed, "raw": raw, "retries": 0}
                           if parsed else None)
        # ---- 解析失败：追加严格指令重试一次 ----
        fail_idx = [i for i, r in enumerate(results) if r is None]
        if fail_idx:
            raws2 = self._generate_raw([prompts[i] for i in fail_idx], retry=True)
            for i, raw in zip(fail_idx, raws2):
                parsed = parse_gate_output(raw)
                if parsed:
                    results[i] = {"parsed": parsed, "raw": raw, "retries": 1}
        out: list[dict[str, Any]] = []
        for it, raw, res in zip(items, raws, results):
            if res is not None:
                out.append({
                    "action": res["parsed"]["action"],
                    "risk": res["parsed"]["risk"],
                    "parse_ok": True, "fallback": False,
                    "retries": res["retries"], "raw_output": res["raw"],
                })
            else:
                out.append({
                    "action": fsm_action(it["dp"], FALLBACK_RULES),
                    "risk": {k: None for k in RISK_DIMS},
                    "parse_ok": False, "fallback": True,
                    "retries": 1, "raw_output": raw,
                })
        return out


# ------------------------------------------------------------------ 打分（06/08 同口径）
def score_predictions(
    dps: list[dict[str, Any]],
    preds: dict[str, str],
) -> dict[str, Any]:
    """在一组决策点上用预测动作表打分：TAA / FBR / Missed-Yield（§3.3 口径）。

    与 mmedfd.gates.fsm.score_decision_points 的指标定义逐行一致，
    仅预测来源从 fsm_action 换成 preds[dp_id]。
    """
    n = len(dps)
    n_correct = 0
    n_bc = n_bc_yield = 0
    n_yld = n_yld_missed = 0
    pred_dist: dict[str, int] = {}
    n_missing = 0
    for dp in dps:
        pred = preds.get(dp["dp_id"])
        if pred is None:
            n_missing += 1
            continue
        pred_dist[pred] = pred_dist.get(pred, 0) + 1
        if pred == dp["oracle"]:
            n_correct += 1
        if dp["type"] == "backchannel":
            n_bc += 1
            n_bc_yield += int(pred == "YIELD")
        if dp["oracle"] == "YIELD":
            n_yld += 1
            n_yld_missed += int(pred != "YIELD")
    n_scored = n - n_missing
    return {
        "n_decision_points": n_scored,
        "n_missing": n_missing,
        "TAA": round(n_correct / max(n_scored, 1), 4),
        "FBR": round(n_bc_yield / max(n_bc, 1), 4),
        "MissedYield": round(n_yld_missed / max(n_yld, 1), 4),
        "n_backchannel": n_bc,
        "n_yield_events": n_yld,
        "pred_dist": pred_dist,
    }
