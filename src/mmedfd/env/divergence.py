# -*- coding: utf-8 -*-
"""divergence.py — hybrid 模式分叉检测器（EXPERIMENT_PLAN §3.5）。

⚠️ 本模块当前为**接口预留**（E1 只交付 text-level pure replay）。
hybrid 模式（回放 + 条件化模拟）在纯回放的分叉点之后，把后续患者回合
交给 LLM 病人模拟器（Qwen3-4B，vLLM 服务）续写；分叉判定即本模块的
diverged()。两条判据（§3.5）：

  判据 1: Jaccard 槽位散度 —— 已收集槽位集合 vs 原会话同时点，
          1 - Jaccard > τ_s 即分叉（本文件已实现，纯 Python 可测）；
  判据 2: 意图嵌入余弦 —— agent 最近回复 vs 原回复的中文 BERT 句嵌入，
          cosine < τ_e 即分叉。【留空】句嵌入模型与 LLM 病人模拟器同属
          后续接入项：embed_fn 未提供时本判据跳过（不投票），
          接入后以 cosine(embed_fn(a), embed_fn(b)) 实现。

τ_s / τ_e 标定流程（§3.5）：dev split 人工标注 100 对"应切换/不应切换"
回合对，扫 τ_s ∈ [0.3, 0.8]、τ_e ∈ [0.6, 0.9] 取 F1 最高；标定曲线与
最终取值进论文附录。当前默认参数仅为占位，未标定。

指标适用范围（§3.5 表）：TAA/FBR/Missed-Yield/SYL 主口径在纯回放；
TCR/BRS/pass^k 主口径在 hybrid（待 patient simulator 接入后启用）。
"""
from __future__ import annotations

from typing import Any, Callable, Iterable


def jaccard(a: Iterable[Any], b: Iterable[Any]) -> float:
    """Jaccard 相似度 |A∩B| / |A∪B|；两集合皆空定义为 1.0。"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / max(len(union), 1)


def slot_divergence(state_slots: Iterable[Any], ref_slots: Iterable[Any]) -> float:
    """判据 1 的散度量：1 - Jaccard（已收集槽位集合 vs 原会话同时点）。"""
    return 1.0 - jaccard(state_slots, ref_slots)


def cosine(u: list[float], v: list[float]) -> float:
    """余弦相似度（判据 2 用；embed_fn 接入前的内部工具）。"""
    import math
    dot = sum(x * y for x, y in zip(u, v))
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(y * y for y in v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


def diverged(state: dict[str, Any], ref_state: dict[str, Any],
             tau_s: float = 0.5, tau_e: float = 0.75,
             embed_fn: Callable[[str], list[float]] | None = None) -> bool:
    """hybrid 分叉判定（每个 agent 回合结束后调用一次）。

    state / ref_state 约定字段：
        slots_filled:      已收集槽位集合（可哈希元素）
        last_agent_reply:  agent 最近回复文本（判据 2 用）

    embed_fn: 中文句嵌入函数（如 BERT句向量），【留空接口】——
        为 None 时判据 2 跳过不投票（等价于只靠 Jaccard 判据，
        此时 τ_e 不起作用）；LLM 病人模拟器接入时一并提供。
    """
    # ---- 判据 1: Jaccard 槽位散度 ----
    if slot_divergence(state.get("slots_filled", []),
                       ref_state.get("slots_filled", [])) > tau_s:
        return True
    # ---- 判据 2: 意图嵌入余弦（留空：待句嵌入模型随 LLM 病人模拟器接入）----
    if embed_fn is not None:
        sim = cosine(embed_fn(state.get("last_agent_reply", "")),
                     embed_fn(ref_state.get("last_agent_reply", "")))
        if sim < tau_e:
            return True
    return False
