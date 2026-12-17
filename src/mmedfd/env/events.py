# -*- coding: utf-8 -*-
"""events.py — EventInjector：backchannel / red-flag / 噪声事件注入。

对应 EXPERIMENT_PLAN §3.1（EventInjector）与 §3.4（注入强度网格）。
本数据无真实重叠段（§1.5 路径 B 锁定），一切重叠事件
overlap_source 恒为 "injected"。

事件类型：
- backchannel：用户短反馈（≤0.8s，落在 agent 段内）——oracle=SPEAK（保持）；
- red_flag：急症词注入，锚点取词尾 t_rf——oracle=YIELD（SYL 计时零点）；
- barge_in：用户抢话（≥0.4s 且 ≥3 词）——oracle=YIELD（当前语料无，
  规则备用；真实重叠恢复后激活）；
- noise：text-level 噪声（transcript_dropout：按概率丢弃截断转写中的
  字符，模拟 ASR 困难段，§3.4 注入网格"丢字/不流利"行的 text-level 对应）。

text 模式下 13_build_full.py 已在时间线内嵌注入候选（每会话 1–2 处
backchannel + 0–1 处 red-flag，seed 固定）；本类负责把这些候选包装为
可查询/可追加的运行期事件流，供 ReplayEngine 与 MMedFDEnv 消费。
"""
from __future__ import annotations

import random
from typing import Any, Iterable

EVENT_KINDS = ("backchannel", "red_flag", "barge_in", "noise")

# EXPERIMENT_PLAN §1.3 规则 3 的 backchannel 集合（与 data/timeline.py 一致）
BACKCHANNELS = ["嗯", "好", "对", "是", "哦", "行", "可以", "明白"]


class EventInjector:
    """注入事件流：包装时间线内嵌注入 + 支持运行期追加。"""

    def __init__(self, events: Iterable[dict[str, Any]] | None = None,
                 rng: random.Random | None = None):
        self.rng = rng or random.Random(0)
        self._events: list[dict[str, Any]] = []
        for e in events or []:
            self.add(dict(e))

    # ------------------------------------------------------------ 增
    def add(self, event: dict[str, Any]) -> dict[str, Any]:
        kind = event.get("kind")
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind={kind!r}, valid: {EVENT_KINDS}")
        # §1.5 路径 B 锁定：全部注入重叠标 injected
        event.setdefault("role", "user")
        event["overlap_source"] = "injected"
        event.setdefault("start", 0.0)
        event.setdefault("end", event["start"])
        self._events.append(event)
        self._events.sort(key=lambda e: (e["start"], e["end"]))
        return event

    def add_backchannel(self, start: float, dur: float | None = None,
                        text: str | None = None) -> dict[str, Any]:
        dur = float(dur if dur is not None else self.rng.uniform(0.3, 0.8))
        text = text or BACKCHANNELS[self.rng.randrange(len(BACKCHANNELS))]
        return self.add({"kind": "backchannel", "start": round(start, 4),
                         "end": round(start + dur, 4), "text": text, "n_words": 1})

    def add_redflag(self, start: float, word: str,
                    chars_per_second: float = 4.5) -> dict[str, Any]:
        dur = len(word) / chars_per_second
        return self.add({"kind": "red_flag", "start": round(start, 4),
                         "end": round(start + dur, 4),
                         "word_end": round(start + dur, 4),
                         "text": word, "n_words": 1})

    def add_barge_in(self, start: float, dur: float, text: str,
                     n_words: int) -> dict[str, Any]:
        return self.add({"kind": "barge_in", "start": round(start, 4),
                         "end": round(start + dur, 4),
                         "text": text, "n_words": n_words})

    def add_noise(self, start: float, end: float,
                  noise_type: str = "transcript_dropout",
                  rate: float = 0.05) -> dict[str, Any]:
        """text-level 噪声：窗口内截断转写按 rate 丢字符（audio 模式接
        加性噪声 SNR 网格后，本事件仅保留为元数据标记）。"""
        return self.add({"kind": "noise", "start": round(start, 4),
                         "end": round(end, 4), "role": "none",
                         "noise_type": noise_type, "rate": float(rate)})

    # ------------------------------------------------------------ 查
    @property
    def events(self) -> list[dict[str, Any]]:
        return list(self._events)

    def active(self, t: float) -> list[dict[str, Any]]:
        return [e for e in self._events if e["start"] <= t < e["end"]]

    def in_window(self, t0: float, t1: float) -> list[dict[str, Any]]:
        return [e for e in self._events if e["start"] < t1 and e["end"] > t0]

    def by_kind(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self._events if e["kind"] == kind]

    # ------------------------------------------------------------ 构造
    @classmethod
    def from_timeline(cls, timeline: dict[str, Any],
                      rng: random.Random | None = None) -> "EventInjector":
        return cls(timeline.get("injections", []), rng=rng)

    # ------------------------------------------------------------ 噪声应用
    def apply_transcript_noise(self, text: str, t: float) -> str:
        """对 t 时刻可见的截断转写应用激活中的 transcript_dropout 噪声。
        确定性：丢弃位置由 (文本, 窗口起点, rate) 经 self.rng 派生的
        逐字符伪随机决定；rate=0 或无激活噪声时原样返回。"""
        drops = [e for e in self.active(t)
                 if e["kind"] == "noise" and e.get("noise_type") == "transcript_dropout"]
        if not drops or not text:
            return text
        rate = max(e["rate"] for e in drops)
        if rate <= 0:
            return text
        return "".join(ch for ch in text if self.rng.random() >= rate)
