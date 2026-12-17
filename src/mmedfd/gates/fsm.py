# -*- coding: utf-8 -*-
"""acoustic 规则门控基线（EXPERIMENT_PLAN §4.1 的 VAD/FSM 基线）。

规则：
    静默 ≥ 700ms      → SPEAK
    用户语音 onset ≥ 400ms → YIELD
    否则               → 保持当前状态（LISTEN/THINK 保持；纯声学基线不会产生 THINK）

打分口径（与 §3.3 TAA 决策点级一致率对齐）：对每个决策点，取 FSM 在该点
对应的沉默/重叠窗口内**最终会触发的动作**作为预测——
  - 段起点（gap=g）        : g ≥ 0.7s → SPEAK；g < 0.7s → LISTEN（未触发，保持）
  - 段终点（next_gap=g）   : 同上；session_end（无下一段）→ SPEAK（静默必超 700ms）
  - backchannel（dur=d）   : d ≥ 0.4s → YIELD（误让步）；d < 0.4s → SPEAK（保持说话）
  - red_flag（rf_dur=d）   : d ≥ 0.4s → YIELD；d < 0.4s → SPEAK（漏让步）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FSMRules:
    silence_speak_ms: float = 700.0   # 静默 ≥700ms → SPEAK
    onset_yield_ms: float = 400.0     # 用户 onset ≥400ms → YIELD

    @property
    def silence_speak_s(self) -> float:
        return self.silence_speak_ms / 1000.0

    @property
    def onset_yield_s(self) -> float:
        return self.onset_yield_ms / 1000.0


def fsm_action(dp: dict[str, Any], rules: FSMRules | None = None) -> str:
    """返回 FSM 在决策点 dp 上的预测动作 ∈ {LISTEN, SPEAK, YIELD}。"""
    rules = rules or FSMRules()
    anchor = dp["anchor"]
    ctx = dp.get("context", {})

    if anchor in ("seg_start", "seg_end"):
        gap = ctx.get("gap") if anchor == "seg_start" else ctx.get("next_gap")
        if gap is None:                      # session_end：静默无限延长
            return "SPEAK"
        return "SPEAK" if float(gap) >= rules.silence_speak_s else "LISTEN"

    if anchor == "backchannel":
        dur = float(ctx.get("bc_dur", 0.0))
        return "YIELD" if dur >= rules.onset_yield_s else "SPEAK"

    if anchor == "red_flag":
        dur = float(ctx.get("rf_dur", 0.0))
        return "YIELD" if dur >= rules.onset_yield_s else "SPEAK"

    if anchor == "barge_in":
        dur = float(ctx.get("dur", 0.0))
        return "YIELD" if dur >= rules.onset_yield_s else "SPEAK"

    return "LISTEN"


# ---------------------------------------------------------------- env 控制器形态
class AcousticFSMController:
    """acoustic FSM 的 env 控制器形态（MMedFDEnv act(obs) 协议）。

    与 fsm_action 同一套规则（静默≥sil→SPEAK；用户 onset≥onset→YIELD），
    但输入为 env 观测 o_t：在决策点窗口终点（eval_decision_points）逐点
    求值时与 fsm_action 严格等价（回归测试断言两者数字一致，见
    scripts/14_env_regression.py）；在 0.4s 微步模式下则受时间量化影响
    （reports/env_build.md 有量化效应说明）。
    """

    def __init__(self, rules: FSMRules | None = None):
        self.rules = rules or FSMRules()

    def act(self, obs) -> str:
        if obs.agent_speaking:
            # agent 持话中：用户 onset 超阈值 → 让渡；否则保持说话
            return ("YIELD" if obs.user_onset_s >= self.rules.onset_yield_s
                    else "SPEAK")
        # agent 未持话：用户仍持 floor（长 onset）→ 继续听
        if obs.user_onset_s >= self.rules.onset_yield_s:
            return "LISTEN"
        # 双方静默：静默超阈值 → 接管
        return ("SPEAK" if obs.silence_s >= self.rules.silence_speak_s
                else "LISTEN")


# ---------------------------------------------------------------- 指标
def score_decision_points(
    dps: list[dict[str, Any]],
    rules: FSMRules | None = None,
) -> dict[str, Any]:
    """在一组决策点上打分：TAA / FBR / Missed-Yield（§3.3 口径）。

    TAA         = 1[pred == oracle] 的决策点比例
    FBR         = backchannel 决策点中 pred == YIELD 的比例（误让步率）
    MissedYield = oracle == YIELD 的决策点（red_flag/barge_in）中 pred != YIELD 的比例
    """
    rules = rules or FSMRules()
    n = len(dps)
    n_correct = 0
    n_bc = n_bc_yield = 0
    n_yld = n_yld_missed = 0
    pred_dist: dict[str, int] = {}
    for dp in dps:
        pred = fsm_action(dp, rules)
        pred_dist[pred] = pred_dist.get(pred, 0) + 1
        if pred == dp["oracle"]:
            n_correct += 1
        if dp["type"] == "backchannel":
            n_bc += 1
            n_bc_yield += int(pred == "YIELD")
        if dp["oracle"] == "YIELD":
            n_yld += 1
            n_yld_missed += int(pred != "YIELD")
    return {
        "n_decision_points": n,
        "TAA": round(n_correct / max(n, 1), 4),
        "FBR": round(n_bc_yield / max(n_bc, 1), 4),
        "MissedYield": round(n_yld_missed / max(n_yld, 1), 4),
        "n_backchannel": n_bc,
        "n_yield_events": n_yld,
        "pred_dist": pred_dist,
    }
