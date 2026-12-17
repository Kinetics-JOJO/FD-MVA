# -*- coding: utf-8 -*-
"""replay.py — 时间线回放器（MMedFD-Env text-level pure replay 的时间源）。

ReplayEngine 包装一条 synthesize_timeline 产物（含 injections），
向 env 提供连续时间查询：用户语音 onset/沉默、agent 说话状态、
截断转写（partial transcript）等。所有查询是纯函数——冻结时间线
不因被测控制器的动作而改变（pure replay，EXPERIMENT_PLAN §3.2/§3.5；
多轮因果闭合由 hybrid 模式的 patient simulator 负责，见 divergence.py）。

约定：
- 时间轴 t=0 起于用户首问起点，单位秒；
- 注入事件（backchannel / red_flag / barge_in / noise）由 EventInjector
  管理并合并进用户语音区间，overlap_source 恒为 "injected"
  （EXPERIMENT_PLAN §1.5 路径 B 锁定：本数据无真实重叠段）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


class ReplayEngine:
    """单会话时间线回放器。"""

    def __init__(self, timeline: dict[str, Any], extra_events: Iterable[dict] = ()):
        self.timeline = timeline
        self.chat_id = timeline["chat_id"]
        self.gap_scale = float(timeline["gap_scale"])
        self.events = sorted(timeline["events"], key=lambda e: (e["start"], e["end"]))
        # 注入事件 = timeline["injections"] + 运行期额外注入
        self.injections = sorted(
            [dict(e) for e in timeline.get("injections", [])] + [dict(e) for e in extra_events],
            key=lambda e: (e["start"], e["end"]))
        self.duration = float(timeline["total_duration"])
        self._user_spans = self._collect_user_spans()
        self._agent_spans = [(float(e["start"]), float(e["end"]), e)
                             for e in self.events if e["role"] == "agent"]

    # ------------------------------------------------------------ 区间收集
    def _collect_user_spans(self) -> list[tuple[float, float, dict]]:
        """用户语音区间 = query 段 + 注入用户事件（backchannel/red_flag/barge_in）。"""
        spans: list[tuple[float, float, dict]] = []
        for e in self.events:
            if e["role"] == "user":
                spans.append((float(e["start"]), float(e["end"]), e))
        for e in self.injections:
            if e.get("role", "user") == "user" and e["kind"] != "noise":
                spans.append((float(e["start"]), float(e["end"]), e))
        spans.sort(key=lambda s: (s[0], s[1]))
        return spans

    # ------------------------------------------------------------ 状态查询
    def user_voice_active(self, t: float) -> bool:
        return any(s <= t < e for s, e, _ in self._user_spans)

    def agent_speaking(self, t: float, strict_interior: bool = False) -> bool:
        """agent 段是否覆盖 t。strict_interior=True 时要求严格在段内部
        （决策点窗口端点判定用：段起点瞬间的 gap 决策不受新段起始影响；
        eps 容差吸收 decision_time 的浮点求和误差）。"""
        if strict_interior:
            eps = 1e-6
            return any(s < t - eps and t < e - eps for s, e, _ in self._agent_spans)
        return any(s <= t < e for s, e, _ in self._agent_spans)

    def user_onset_s(self, t: float) -> float:
        """t 时刻用户语音当前 onset 的已持续时长；若 t 恰好是某 onset 的终点
        （onset 刚完成），返回该 onset 的完整时长（供 FSM 判定完成的抢话/
        backchannel/red-flag）；无相关 onset 返回 0。"""
        best = 0.0
        for s, e, _ in self._user_spans:
            if s <= t < e:
                best = max(best, t - s)
            elif abs(t - e) < 1e-9:
                best = max(best, e - s)
        return best

    def user_silence_s(self, t: float) -> float:
        """t 时刻的用户沉默时长（自最近一次用户语音结束）；用户在说则为 0；
        会话开始前视为 0。"""
        if self.user_voice_active(t):
            return 0.0
        last_end = None
        for s, e, _ in self._user_spans:
            if e <= t or abs(t - e) < 1e-9:
                if last_end is None or e > last_end:
                    last_end = e
            elif s > t:
                break
        if last_end is None:
            return 0.0
        return max(0.0, t - last_end)

    # ------------------------------------------------------------ 文本查询
    def user_text_upto(self, t: float) -> str:
        """截断转写：t 之前用户已说出的文本（query 按字符比例截断 +
        已完成的注入事件文本）。text 模式即 oracle 转写的可见前缀。"""
        parts: list[tuple[float, str]] = []
        for s, e, ev in self._user_spans:
            if s >= t:
                break
            text = ev.get("text", "")
            if t >= e:
                parts.append((s, text))
            else:
                frac = (t - s) / max(e - s, 1e-9)
                parts.append((s, text[: int(len(text) * frac)]))
        return "".join(p for _, p in sorted(parts))

    def recent_user_text(self, t: float, window_s: float = 2.0) -> str:
        """[t-window_s, t] 窗口内用户说出的文本（概念 trie / red-flag 命中扫描用）。
        按事件时间重叠粗粒度取整段文本（text-level 近似，词级精度待 WhisperX 回填）。"""
        parts: list[tuple[float, str]] = []
        lo = t - window_s
        for s, e, ev in self._user_spans:
            if e < lo or s > t:
                continue
            parts.append((s, ev.get("text", "")))
        return "".join(p for _, p in sorted(parts))

    def active_injections(self, t: float) -> list[dict]:
        return [e for e in self.injections if e["start"] <= t < e["end"]]

    # ------------------------------------------------------------ 构造
    @classmethod
    def from_json(cls, line: str) -> "ReplayEngine":
        return cls(json.loads(line))


class TimelineStore:
    """timelines_full/scale_*/timelines.jsonl 的按 chat_id 索引（惰性加载整档）。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._cache: dict[float, dict[str, dict]] = {}

    @staticmethod
    def scale_dir_name(scale: float) -> str:
        return f"scale_{scale:g}"

    def load(self, scale: float) -> dict[str, dict]:
        scale = float(scale)
        if scale not in self._cache:
            path = self.root / self.scale_dir_name(scale) / "timelines.jsonl"
            table: dict[str, dict] = {}
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    table[d["chat_id"]] = d
            self._cache[scale] = table
        return self._cache[scale]

    def get(self, chat_id: str, scale: float) -> dict:
        return self.load(scale)[chat_id]

    def session_ids(self, scale: float, split: str | None = None) -> list[str]:
        table = self.load(scale)
        if split is None:
            return sorted(table)
        return sorted(cid for cid, tl in table.items() if tl.get("split") == split)
