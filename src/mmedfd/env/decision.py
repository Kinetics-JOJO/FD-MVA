# -*- coding: utf-8 -*-
"""decision.py — 决策点提取与 oracle 查询（EXPERIMENT_PLAN §3.1 DecisionPointExtractor）。

决策点的派生规则本身在 mmedfd.data.oracle（§1.3 规则 R1–R5 + §3.1 反事实），
本模块负责：
1) DecisionPointStore：decision_points_full.jsonl 的 (chat_id, gap_scale) 索引；
2) decision_time(dp)：每个决策点的"窗口终点"——打分口径要求取控制器
   在该决策点对应的沉默/重叠窗口内**最终会触发的动作**作为预测
   （与 mmedfd/gates/fsm.py 的打分约定逐字一致）：
     seg_start   → 下一段起点（gap 完整可见）
     seg_end     → 再下一段起点；session_end → 段终 + SESSION_TAIL_S（静默必超阈值）
     backchannel → 事件终点（onset 完整可见）
     red_flag    → 词尾 t_rf（= dp.t，SYL 计时零点）
     barge_in    → 事件终点
3) oracle_compare(dp, action)：oracle 对照 + 该动作的反事实错误向量。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from mmedfd.data.oracle import ACTIONS, ERROR_TYPES

# session_end 决策点的尾部虚拟静默长度：须大于一切 FSM sil 阈值
# （08 网格最大 sil=2250ms，取 3.0s 保证"静默必超阈值→SPEAK"的口径）。
SESSION_TAIL_S = 3.0


def decision_time(dp: dict[str, Any]) -> float:
    """决策点窗口终点（见模块 docstring 的映射表）。"""
    anchor = dp["anchor"]
    ctx = dp.get("context", {})
    t = float(dp["t"])
    if anchor == "seg_start":
        return float(ctx["seg_start"])
    if anchor == "seg_end":
        if ctx.get("session_ended"):
            return float(ctx["seg_end"]) + SESSION_TAIL_S
        return float(ctx["seg_end"]) + float(ctx["next_gap"])
    if anchor == "backchannel":
        return t + float(ctx.get("bc_dur", 0.0))
    if anchor == "red_flag":
        return t  # t 即词尾 t_rf
    if anchor == "barge_in":
        return t + float(ctx.get("dur", 0.0))
    return t


def oracle_compare(dp: dict[str, Any], action: str) -> dict[str, Any]:
    """oracle 对照：{oracle, match, errors(该动作的 4 类反事实 0/1 向量)}。"""
    if action not in ACTIONS:
        raise ValueError(f"unknown action={action!r}, valid: {ACTIONS}")
    cf = dp.get("counterfactual", {}).get(action, {k: 0 for k in ERROR_TYPES})
    return {"oracle": dp["oracle"], "match": action == dp["oracle"],
            "errors": dict(cf)}


class DecisionPointStore:
    """decision_points_full.jsonl 索引：{(chat_id, gap_scale): [dp, ...]}（按 t 排序）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._index: dict[tuple[str, float], list[dict]] = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                key = (d["chat_id"], float(d["gap_scale"]))
                self._index.setdefault(key, []).append(d)
        for v in self._index.values():
            v.sort(key=lambda d: (d["t"], d["anchor"]))

    def get(self, chat_id: str, scale: float) -> list[dict[str, Any]]:
        return self._index.get((chat_id, float(scale)), [])

    def session_ids(self, split: str | None = None,
                    scale: float | None = None) -> list[str]:
        out = set()
        for (cid, sc), dps in self._index.items():
            if scale is not None and sc != float(scale):
                continue
            if split is not None and dps and dps[0].get("split") != split:
                continue
            out.add(cid)
        return sorted(out)

    def iter_split(self, split: str, scale: float) -> Iterable[list[dict[str, Any]]]:
        for cid in self.session_ids(split=split, scale=scale):
            yield self.get(cid, scale)

    def oracle_at(self, chat_id: str, scale: float, t: float,
                  tol: float = 1e-6) -> dict[str, Any] | None:
        for dp in self.get(chat_id, scale):
            if abs(dp["t"] - t) <= tol:
                return dp
        return None
