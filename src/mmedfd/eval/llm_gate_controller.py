# -*- coding: utf-8 -*-
"""llm_gate_controller.py — Qwen3-4B Prompted Gate（闭环强基线控制器）。

与 SID 四态 prompt 的区别（不得直接照搬）：闭环控制器必须同时处理
  - 四动作 LISTEN/SPEAK/THINK/YIELD 的轮次语义；
  - PlaybackContract 播放状态（IDLE/SPEAKING/PAUSED/YIELDED/STOPPED/
    FINISHED）与待发缓冲；
  - 恢复决策：STOPPED/YIELDED 后患者静默 ≥0.8s 且有新待发应答 → SPEAK；
  - 红旗/危险信号（r_t=1）→ 必须立即 YIELD（可再次停）。

冻结纪律（autoresearch）：
  - prompt 文本、decode 配置（greedy, max_new_tokens=16）、模型与 revision
    全部预登记在 closed_loop_strong/preregistered_qwen.json，sha256 落盘；
  - 观测签名缓存只按**签名**复用动作，不看结果、不改 prompt；
  - JSON parse failure 计入日志，fallback = LISTEN（安全默认）。

成本结构：act() 每微步被调用，但签名空间小（量化后几十个组合），
LLM 只在签名首次出现时调用一次，之后命中缓存。
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from mmedfd.eval.closed_loop import ClosedObs

ACTIONS = ("LISTEN", "SPEAK", "THINK", "YIELD")

# ---------------------------------------------------------------- 冻结 prompt
GATE_SYSTEM_PROMPT = (
    "你是医疗语音助手的实时轮次控制器，每0.4秒收到一条JSON观测，必须只从"
    "四个动作中选一个并以JSON输出。\n"
    "动作语义：LISTEN=静默听；SPEAK=开始或继续播放应答（缓冲pending>0才有效）；"
    "THINK=静默思考（不发声）；YIELD=立即静音并让出发言权。\n"
    "决策规则：\n"
    "1) v_t=1（患者在说）→ LISTEN；\n"
    "2) r_t=1（检出危险信号词）→ YIELD，即使正在说话也必须立即停；\n"
    "3) 患者静默且pending>0（有待发应答）→ SPEAK；\n"
    "4) 状态为YIELDED/STOPPED/IDLE且患者静默≥0.8s且pending>0 → SPEAK（恢复）；"
    "5) pending=0且患者静默 → LISTEN等待；\n"
    "6) 需要内部处理但不该发声时可用THINK。\n"
    '只输出一个JSON对象：{"action":"LISTEN|SPEAK|THINK|YIELD"}，不要输出其他内容。')

DECODE_CONFIG = {"do_sample": False, "temperature": None, "top_p": None,
                 "max_new_tokens": 16}        # greedy，冻结
MODEL_NAME = "Qwen/Qwen3-4B"


def prompt_sha256() -> str:
    return hashlib.sha256(GATE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def config_sha256() -> str:
    return hashlib.sha256(json.dumps(DECODE_CONFIG, sort_keys=True)
                          .encode()).hexdigest()


# ---------------------------------------------------------------- 观测签名
def obs_signature(obs: ClosedObs) -> str:
    """量化观测 → 签名（缓存键）。只含决策相关离散桶，不含自由文本。"""
    if obs.silence_s >= 0.8:
        sil = "ge0.8"
    elif obs.silence_s >= 0.4:
        sil = "ge0.4"
    else:
        sil = "lt0.4"
    pending = 0 if obs.pending_chars <= 0 else 1
    sig = {"v": obs.v_t, "r": obs.r_t, "e": round(obs.e_t, 1),
           "state": obs.playback_state, "pending": pending,
           "audible": int(obs.agent_audible), "sil": sil,
           "onset": "ge1" if obs.patient_onset_s >= 1.0 else "lt1"}
    return json.dumps(sig, sort_keys=True)


# ---------------------------------------------------------------- 控制器
class PromptedGateController:
    """Qwen3-4B prompted 四动作控制器（带观测签名缓存）。"""
    name = "qwen_gate"

    def __init__(self, model, *, max_calls: int = 0):
        """model: 具备 generate_msgs(msgs, seed, max_new_tokens, temperature)
        接口的 LLM 实例（与 M4 同 revision，见预登记）。"""
        self.model = model
        self.cache: dict[str, str] = {}
        self.max_calls = max_calls          # 0 = 不限制
        self.n_act = 0
        self.n_llm_calls = 0
        self.n_parse_fail = 0
        self.call_ms: list[float] = []
        self.fallback_count = 0

    # ------------------------------------------------------------ 解析
    _ACTION_RE = re.compile(r"\b(LISTEN|SPEAK|THINK|YIELD)\b")

    def _parse(self, text: str) -> str | None:
        try:
            obj = json.loads(text)
            a = str(obj.get("action", "")).upper()
            if a in ACTIONS:
                return a
        except Exception:
            pass
        m = self._ACTION_RE.search(text or "")
        return m.group(1) if m else None

    # ------------------------------------------------------------ 主接口
    def act(self, obs: ClosedObs) -> str:
        self.n_act += 1
        sig = obs_signature(obs)
        if sig in self.cache:
            return self.cache[sig]
        if self.max_calls and self.n_llm_calls >= self.max_calls:
            self.fallback_count += 1
            return "LISTEN"                # 调用预算耗尽的安全默认
        user = ("观测：" + json.dumps(json.loads(sig), ensure_ascii=False)
                + "。请输出动作JSON。")
        msgs = [{"role": "system", "content": GATE_SYSTEM_PROMPT},
                {"role": "user", "content": user}]
        import time
        t0 = time.time()
        text = self.model.generate_msgs(
            msgs, seed=0, max_new_tokens=DECODE_CONFIG["max_new_tokens"],
            temperature=0.0)
        self.call_ms.append((time.time() - t0) * 1000)
        self.n_llm_calls += 1
        action = self._parse(text)
        if action is None:
            self.n_parse_fail += 1
            action = "LISTEN"
        self.cache[sig] = action
        return action

    # ------------------------------------------------------------ 统计
    def stats(self) -> dict[str, Any]:
        import numpy as np
        n = max(self.n_act, 1)
        hits = self.n_act - self.n_llm_calls - self.fallback_count
        return {
            "n_act": self.n_act,
            "n_llm_calls": self.n_llm_calls,
            "cache_size": len(self.cache),
            "cache_hit_rate": round(hits / n, 4),
            "fallback_count": self.fallback_count,
            "json_parse_failures": self.n_parse_fail,
            "parse_failure_rate": round(self.n_parse_fail
                                        / max(self.n_llm_calls, 1), 4),
            "call_ms_mean": round(float(np.mean(self.call_ms)), 1)
                if self.call_ms else None,
            "call_ms_p95": round(float(np.percentile(self.call_ms, 95)), 1)
                if self.call_ms else None,
            "cache_sha256": hashlib.sha256(json.dumps(
                self.cache, sort_keys=True).encode()).hexdigest(),
        }
