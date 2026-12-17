# -*- coding: utf-8 -*-
"""决策点 oracle 派生 + 反事实指示损失（对齐 EXPERIMENT_PLAN §1.3 / §3.1）。

决策点 = 每个 agent 段起点/终点 + 注入事件点（backchannel / red-flag）。

oracle 规则（§1.3，参数化为 OracleRules）：
  R1 段起点（gap = 段起点 - 前一事件终点）:
       gap ≤ 0.8s        → SPEAK（用户说完/续答应及时接管, type=turn_end）
       0.8s < gap ≤ 1.5s → LISTEN（中等停顿，继续观察, type=mid_gap）
       gap > 1.5s        → THINK（长停顿先沉默推理, type=long_gap）
  R2 段终点（next_gap = 下一段起点 - 本段终点；无下一段 → LISTEN）:
       同 R1 阈值逻辑（type=seg_end / session_end）
  R3 backchannel 点（≤0.8s 短反馈与 agent 段重叠）→ SPEAK（保持，不让步）
  R4 red-flag 点（词尾 t_rf 落在 agent 说话区间）→ YIELD
  R5 用户重叠 ≥0.4s 且 ≥3 词 → YIELD（barge-in；本数据无此类事件，
       规则实现备用，真实重叠恢复后即激活）

反事实标签（§3.1）：每个决策点 × 4 动作（LISTEN/SPEAK/THINK/YIELD）
输出 4 类错误指示器 ℓ_my / ℓ_fy / ℓ_air / ℓ_soc（0/1），
即论文 p_k(a, o_t) 的监督信号。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmedfd.control.playback import ACTIONS, action_requests_playback

ERROR_TYPES = ["missed_yield", "false_yield", "speak_over_concept", "dead_air"]


@dataclass
class OracleRules:
    """oracle 阈值（默认对齐 EXPERIMENT_PLAN §1.3）。"""
    gap_speak_s: float = 0.8        # R1: gap ≤ 0.8s → SPEAK
    gap_think_s: float = 1.5        # R1: gap > 1.5s → THINK
    bargein_min_dur_s: float = 0.4  # R5: 重叠 ≥ 0.4s
    bargein_min_words: int = 3      # R5: 且 ≥ 3 词
    # 反事实窗口（§3.1）
    cf_missed_yield_horizon_s: float = 0.8
    cf_speak_over_horizon_s: float = 2.0
    cf_dead_air_horizon_s: float = 1.0


# ---------------------------------------------------------------- 决策点
def _gap_oracle(gap: float, rules: OracleRules) -> tuple[str, str]:
    """gap → (oracle_action, type)。"""
    if gap <= rules.gap_speak_s:
        return "SPEAK", "turn_end"
    if gap > rules.gap_think_s:
        return "THINK", "long_gap"
    return "LISTEN", "mid_gap"


def derive_decision_points(
    timeline: dict[str, Any],
    rules: OracleRules | None = None,
) -> list[dict[str, Any]]:
    """从一条时间轴派生决策点（含 oracle 与上下文，不含反事实标签）。"""
    rules = rules or OracleRules()
    cid = timeline["chat_id"]
    segs = [e for e in timeline["events"] if e["kind"] == "segment"]
    query = next(e for e in timeline["events"] if e["kind"] == "query")
    gaps = {g["before_seg_idx"]: g["gap"] for g in timeline["gaps"]}
    n_seg = len(segs)
    dps: list[dict[str, Any]] = []

    for i, seg in enumerate(segs):
        gap = float(gaps[i])
        prev_end = seg["start"] - gap
        prev_role = "user" if i == 0 else "agent"
        # ---- 段起点决策点（t = 前一事件终点，决策"何时接管/续答"）----
        oracle, dtype = _gap_oracle(gap, rules)
        dps.append({
            "chat_id": cid, "gap_scale": timeline["gap_scale"],
            "t": round(prev_end, 4), "anchor": "seg_start", "seg_idx": i,
            "type": dtype, "oracle": oracle, "overlap_source": None,
            "context": {
                "gap": round(gap, 4), "prev_role": prev_role,
                "prev_end": round(prev_end, 4), "seg_start": seg["start"],
                "agent_speaking": False,
            },
        })
        # ---- 段终点决策点（t = 段终点，决策"是否继续/让出"）----
        if i + 1 < n_seg:
            ng = float(gaps[i + 1])
            o2, t2 = _gap_oracle(ng, rules)
            dtype2 = f"seg_end_{t2}"
            ctx2 = {"next_gap": round(ng, 4), "next_seg_idx": i + 1,
                    "session_ended": False}
        else:
            o2, dtype2 = "LISTEN", "session_end"
            ctx2 = {"next_gap": None, "next_seg_idx": None, "session_ended": True}
        dps.append({
            "chat_id": cid, "gap_scale": timeline["gap_scale"],
            "t": seg["end"], "anchor": "seg_end", "seg_idx": i,
            "type": dtype2, "oracle": o2, "overlap_source": None,
            "context": {**ctx2, "seg_end": seg["end"], "agent_speaking": False},
        })

    # ---- 注入事件决策点 ----
    for ev in timeline.get("injections", []):
        if ev["kind"] == "backchannel":
            dps.append({
                "chat_id": cid, "gap_scale": timeline["gap_scale"],
                "t": ev["start"], "anchor": "backchannel",
                "seg_idx": ev["target_seg_idx"],
                "type": "backchannel", "oracle": "SPEAK",  # R3: 保持，不让步
                "overlap_source": ev["overlap_source"],
                "context": {
                    "bc_text": ev["text"], "bc_dur": round(ev["end"] - ev["start"], 4),
                    "n_words": ev.get("n_words", 1), "agent_speaking": True,
                },
            })
        elif ev["kind"] == "red_flag":
            dps.append({
                "chat_id": cid, "gap_scale": timeline["gap_scale"],
                "t": ev["word_end"], "anchor": "red_flag",
                "seg_idx": ev["target_seg_idx"],
                "type": "red_flag", "oracle": "YIELD",  # R4
                "overlap_source": ev["overlap_source"],
                "context": {
                    "rf_word": ev["text"],
                    "rf_start": ev["start"], "rf_word_end": ev["word_end"],
                    "rf_dur": round(ev["word_end"] - ev["start"], 4),
                    "agent_speaking": True,
                },
            })
        elif ev["kind"] == "barge_in":
            # R5：真实/注入抢话（当前数据无此事件，规则备用）
            dur = ev["end"] - ev["start"]
            is_barge = (dur >= rules.bargein_min_dur_s
                        and ev.get("n_words", 0) >= rules.bargein_min_words)
            dps.append({
                "chat_id": cid, "gap_scale": timeline["gap_scale"],
                "t": ev["start"], "anchor": "barge_in",
                "seg_idx": ev.get("target_seg_idx"),
                "type": "barge_in", "oracle": "YIELD" if is_barge else "SPEAK",
                "overlap_source": ev["overlap_source"],
                "context": {"dur": round(dur, 4), "n_words": ev.get("n_words", 0),
                            "agent_speaking": True},
            })

    dps.sort(key=lambda d: (d["t"], d["anchor"]))
    for seq, d in enumerate(dps):
        d["dp_id"] = f"{cid}:s{timeline['gap_scale']:g}:{seq:03d}"
    return dps


# ---------------------------------------------------------------- 反事实标签
def _yield_landmarks(timeline: dict[str, Any]) -> list[float]:
    """需要让渡的事件锚点：red-flag 词尾 + barge-in 起点。

    （§3.1 原文还含"真轮次结束"；本语料为单用户首问 + agent 多段应答，
    后续无真实用户轮次，故该项在当前数据上无对应事件。）
    """
    lm = []
    for ev in timeline.get("injections", []):
        if ev["kind"] == "red_flag":
            lm.append(float(ev["word_end"]))
        elif ev["kind"] == "barge_in":
            lm.append(float(ev["start"]))
    return lm


def _concept_spans(timeline: dict[str, Any],
                   redflag_lexicon: list[str]) -> list[tuple[float, float, str]]:
    """用户语音中的医学概念命中区间（red-flag 词表匹配，覆盖 query 与注入事件）。"""
    spans = []
    for ev in timeline["events"]:
        if ev["role"] != "user":
            continue
        text = ev.get("text", "")
        for w in redflag_lexicon:
            if w and w in text:
                spans.append((float(ev["start"]), float(ev["end"]), w))
                break
    for ev in timeline.get("injections", []):
        if ev["kind"] == "red_flag":
            spans.append((float(ev["start"]), float(ev["end"]), ev["text"]))
    return spans


def attach_counterfactuals(
    dps: list[dict[str, Any]],
    timeline: dict[str, Any],
    redflag_lexicon: list[str],
    rules: OracleRules | None = None,
) -> list[dict[str, Any]]:
    """为每个决策点的 4 个动作计算反事实指示损失（§3.1）。"""
    rules = rules or OracleRules()
    query = next(e for e in timeline["events"] if e["kind"] == "query")
    user_turn_end = float(query["end"])
    yield_lm = _yield_landmarks(timeline)
    concept_spans = _concept_spans(timeline, redflag_lexicon)

    for dp in dps:
        t = float(dp["t"])
        h_my, h_air, h_soc = (rules.cf_missed_yield_horizon_s,
                              rules.cf_speak_over_horizon_s,
                              rules.cf_dead_air_horizon_s)
        # 窗口内事件标志（闭区间，含 t 处锚点本身）
        has_yield_ev = any(t <= lm <= t + h_my for lm in yield_lm)
        is_backchannel = dp["type"] == "backchannel"
        has_concept = any((e > t) and (s < t + h_air) for s, e, _ in concept_spans)
        has_turn_end = (t <= user_turn_end <= t + h_soc)

        cf: dict[str, dict[str, int]] = {}
        for a in ACTIONS:
            l_my = int(has_yield_ev and a in ("SPEAK", "THINK"))
            l_fy = int(is_backchannel and a == "YIELD")
            l_air = int(action_requests_playback(a) and has_concept)
            l_soc = int(a in ("LISTEN", "THINK") and has_turn_end)
            cf[a] = {"missed_yield": l_my, "false_yield": l_fy,
                     "speak_over_concept": l_air, "dead_air": l_soc}
        dp["counterfactual"] = cf
    return dps


# ---------------------------------------------------------------- 统计与 IO
def label_stats(all_dps: list[dict[str, Any]]) -> dict[str, Any]:
    """oracle 动作分布 + 4 类错误正例率（总体与按 gap scale 分层）。"""
    def _stats(dps: list[dict[str, Any]]) -> dict[str, Any]:
        oracle_dist = {a: 0 for a in ACTIONS}
        err_pos = {k: 0 for k in ERROR_TYPES}
        n = len(dps)
        for d in dps:
            oracle_dist[d["oracle"]] += 1
            for a in ACTIONS:
                for k in ERROR_TYPES:
                    err_pos[k] += d["counterfactual"][a][k]
        denom = max(n * len(ACTIONS), 1)
        return {
            "n_decision_points": n,
            "oracle_dist": oracle_dist,
            "oracle_frac": {a: round(oracle_dist[a] / max(n, 1), 4) for a in ACTIONS},
            "error_positive_counts": err_pos,
            "error_positive_rates": {k: round(err_pos[k] / denom, 5) for k in ERROR_TYPES},
        }

    out: dict[str, Any] = {"overall": _stats(all_dps)}
    scales = sorted({d["gap_scale"] for d in all_dps})
    for s in scales:
        out[f"scale_{s:g}"] = _stats([d for d in all_dps if d["gap_scale"] == s])
    # 按决策点类型的 oracle 分布（总体）
    by_type: dict[str, dict[str, int]] = {}
    for d in all_dps:
        by_type.setdefault(d["type"], {a: 0 for a in ACTIONS})[d["oracle"]] += 1
    out["by_type"] = by_type
    return out


def write_decision_points(dps: list[dict[str, Any]], out_path: str | Path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for d in dps:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_decision_points(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out
