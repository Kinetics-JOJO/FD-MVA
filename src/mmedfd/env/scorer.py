# -*- coding: utf-8 -*-
"""scorer.py — Scorer：TAA / FBR / Missed-Yield / 决策延迟（EXPERIMENT_PLAN §3.3）。

打分口径与 mmedfd/gates/fsm.py::score_decision_points（06/08 脚本共用）
**逐字一致**，回归测试（scripts/14_env_regression.py）断言两边数字相等：
  TAA         = 1[pred == oracle] 的决策点比例
  FBR         = type == backchannel 的决策点中 pred == YIELD 的比例（误让步率）
  MissedYield = oracle == YIELD 的决策点（red_flag / barge_in）中 pred != YIELD 的比例
  DecisionLatency = t_action - dp.t（证据到达 → 控制器指令，ms，报 p50/p95）
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from mmedfd.data.oracle import ACTIONS


def taa(preds: list[str], oracles: list[str]) -> float:
    """TAA = Σ1[pred_i == oracle_i] / N（决策点级一致率）。"""
    n = len(preds)
    return round(sum(int(p == o) for p, o in zip(preds, oracles)) / max(n, 1), 4)


def decision_latency(latencies_ms: Iterable[float]) -> dict[str, float]:
    """证据到达 → G_t 指令 的延迟分布（ms）。"""
    arr = np.array(list(latencies_ms), dtype=float)
    if arr.size == 0:
        return {"p50": None, "p95": None, "mean": None}
    return {"p50": round(float(np.percentile(arr, 50)), 1),
            "p95": round(float(np.percentile(arr, 95)), 1),
            "mean": round(float(arr.mean()), 1)}


class Scorer:
    """逐决策点记录 (dp, pred, t_action)，汇总全部程序化指标。"""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record(self, dp: dict[str, Any], pred: str, t_action: float) -> None:
        if pred not in ACTIONS:
            raise ValueError(f"unknown pred={pred!r}, valid: {ACTIONS}")
        self.records.append({
            "dp_id": dp.get("dp_id"), "chat_id": dp["chat_id"],
            "gap_scale": dp["gap_scale"], "split": dp.get("split"),
            "anchor": dp["anchor"], "type": dp["type"],
            "t": float(dp["t"]), "oracle": dp["oracle"], "pred": pred,
            "match": pred == dp["oracle"],
            "latency_ms": round((float(t_action) - float(dp["t"])) * 1000.0, 1),
        })

    # ------------------------------------------------------------ 汇总
    def all_metrics(self) -> dict[str, Any]:
        rs = self.records
        n = len(rs)
        n_correct = sum(int(r["match"]) for r in rs)
        bc = [r for r in rs if r["type"] == "backchannel"]
        yld = [r for r in rs if r["oracle"] == "YIELD"]
        pred_dist: dict[str, int] = {}
        for r in rs:
            pred_dist[r["pred"]] = pred_dist.get(r["pred"], 0) + 1
        by_type: dict[str, dict[str, Any]] = {}
        for tp in sorted({r["type"] for r in rs}):
            sub = [r for r in rs if r["type"] == tp]
            by_type[tp] = {
                "n": len(sub),
                "TAA": round(sum(int(r["match"]) for r in sub) / max(len(sub), 1), 4),
            }
        return {
            "n_decision_points": n,
            "TAA": round(n_correct / max(n, 1), 4),
            "FBR": round(sum(int(r["pred"] == "YIELD") for r in bc) / max(len(bc), 1), 4),
            "MissedYield": round(sum(int(r["pred"] != "YIELD") for r in yld) / max(len(yld), 1), 4),
            "n_backchannel": len(bc),
            "n_yield_events": len(yld),
            "pred_dist": pred_dist,
            "decision_latency_ms": decision_latency(r["latency_ms"] for r in rs),
            "by_type": by_type,
        }

    # 与 06/08 脚本完全相同的函数式口径（交叉验证用）
    @staticmethod
    def score_predictions(dps: list[dict[str, Any]],
                          preds: list[str]) -> dict[str, Any]:
        sc = Scorer()
        for dp, p in zip(dps, preds):
            sc.record(dp, p, float(dp["t"]))
        m = sc.all_metrics()
        return {k: m[k] for k in ("n_decision_points", "TAA", "FBR",
                                  "MissedYield", "n_backchannel",
                                  "n_yield_events", "pred_dist")}
