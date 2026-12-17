# -*- coding: utf-8 -*-
"""env.py — MMedFDEnv：Gym 风格 text-level pure-replay 环境（EXPERIMENT_PLAN §3.2）。

状态/动作对齐论文 §3：动作空间 {LISTEN, SPEAK, THINK, YIELD}
（mmedfd.data.oracle.ACTIONS）；观测 o_t = (v_t, c_t, e_t, r_t, h_t) 的
text-level 近似：
    v_t  用户语音活性（0/1）——来自时间线段边界与注入事件（EventInjector）；
    c_t  ASR 置信度——对齐置信度均值，占位实现：est_chars 时间轴词级 conf
         为 None，恒返回 1.0（WhisperX 回填后自动切换为实测均值）；
    e_t  轮次结束概率代理 ∈ [0,1]——来自对话状态：用户在说=0，否则
         min(1, 用户沉默/0.8s)（启发式占位，EoT 模型后续替换）；
    r_t  概念风险 ∈ {0, 0.5, 1.0}——尾部 2s 用户文本的 trie 命中：
         red-flag 词表命中=1.0，医学概念表（≥2 字，§1.6 约束）命中=0.5；
    h_t  对话状态摘要 dict——应答进度计数 + 尾部用户文本。

两种跑法：
  1) 微步模式（spec）：reset() 后 observe()/step(a_t) 以 0.4s 微步推进，
     每步 info 给出落入该微步的决策点 oracle 对照（oracle + 反事实错误向量）；
     决策点预测解析为"窗口终点所在微步的动作"（0.4s 量化效应见
     reports/env_build.md）。
  2) 决策点模式（06/08 打分口径）：eval_decision_points(controller) 在每个
     决策点的窗口终点（decision.decision_time）构造 obs 并询问控制器，
     取"窗口内最终会触发的动作"——与 mmedfd/gates/fsm.py 打分约定逐字一致，
     回归测试据此断言与 08 网格搜索数字相等（scripts/14_env_regression.py）。

mode 当前仅实现 "text"（pure replay，纯 CPU）；"audio"（ASR-in-loop）与
"hybrid"（回放+LLM 病人模拟器，见 divergence.py）为后续接入项，调用即
NotImplementedError。
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mmedfd.control.playback import ACTIONS, PlaybackContract, PlaybackState
from mmedfd.data.oracle import ERROR_TYPES
from mmedfd.env.decision import (SESSION_TAIL_S, DecisionPointStore,
                                 decision_time, oracle_compare)
from mmedfd.env.events import EventInjector
from mmedfd.env.replay import ReplayEngine, TimelineStore
from mmedfd.env.scorer import Scorer

MICRO_STEP_S = 0.4          # 论文 §1.3：0.4s micro-step
R_WINDOW_S = 2.0            # r_t 尾部窗口（§3.1 反事实 speak-over 视野一致）
EOT_SILENCE_S = 0.8         # e_t 代理的饱和沉默（对齐 oracle gap_speak 阈值）


class Controller(Protocol):
    """被测控制器协议：act(obs) -> action ∈ ACTIONS。"""
    def act(self, obs: "Obs") -> str: ...


@dataclass
class Obs:
    """o_t：text-level 五维证据 + 截断转写。"""
    t: float
    v_t: int                        # 用户语音活性 0/1
    c_t: float                      # ASR 置信度（占位 1.0，见模块 docstring）
    e_t: float                      # 轮次结束概率代理 [0,1]
    r_t: float                      # 概念风险 {0, 0.5, 1.0}
    h_t: dict[str, Any]             # 对话状态摘要
    partial_transcript: str         # 截至 t 的用户截断转写（含注入事件）
    agent_speaking: bool
    user_onset_s: float             # 用户当前 onset 已持续时长
    silence_s: float                # 双方静默时长（FSM 的声学沉默特征）
    mode: str = "text"
    dp_context: dict[str, Any] | None = None   # 决策点模式：当前决策点上下文（不含 oracle）
    playback_audible: bool = False             # 动作契约的实际播放状态
    playback_state: str = "IDLE"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MMedFDEnv:
    """Gym 风格 API：reset(session_id, scale) / observe() / step(a_t) / score()。"""

    def __init__(self,
                 timelines_root: str | Path,
                 decision_points_path: str | Path,
                 mode: str = "text",
                 micro_step_s: float = MICRO_STEP_S,
                 seed: int = 0,
                 inject: list[dict] | None = None,
                 concept_lexicon: str | Path | None = None,
                 redflag_lexicon: str | Path | None = None):
        if mode != "text":
            # audio 模式（ASR-in-loop，待 TTS 全量完成）与 hybrid 模式
            # （回放 + LLM 病人模拟器，divergence.py 接口已预留）后续接入。
            raise NotImplementedError(
                f"mode={mode!r} 尚未实现：E1 仅交付 text-level pure replay；"
                f"audio 待 TTS 语料完成，hybrid 待 LLM 病人模拟器接入（§3.5）")
        self.mode = mode
        self.micro_step_s = float(micro_step_s)
        self.rng = random.Random(seed)
        self.extra_inject = list(inject or [])
        self.timelines = TimelineStore(timelines_root)
        self.dpoints = DecisionPointStore(decision_points_path)
        self._redflag = self._load_wordlist(redflag_lexicon)
        self._concepts = self._load_wordlist(concept_lexicon, skip_header=True)
        self._rf_automaton = self._build_automaton(self._redflag)
        self._concept_automaton = self._build_automaton(self._concepts)
        # 运行期状态（reset 填充）
        self.session_id: str | None = None
        self.scale: float = 1.0
        self.engine: ReplayEngine | None = None
        self.injector: EventInjector | None = None
        self.dps: list[dict[str, Any]] = []
        self.t: float = 0.0
        self.done: bool = True
        self.scorer = Scorer()
        self.action_log: list[dict[str, Any]] = []
        self._dp_pending: list[dict[str, Any]] = []
        self.playback = PlaybackContract()
        self._playback_seg_idx: int | None = None

    # ------------------------------------------------------------ 词表
    @staticmethod
    def _load_wordlist(path: str | Path | None, skip_header: bool = False) -> list[str]:
        if path is None:
            return []
        words = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                w = line.split("\t")[0].strip() if "\t" in line else line.strip()
                if not w or w.startswith("#"):
                    continue
                if skip_header and i == 0:
                    continue
                if len(w) >= 2:        # §1.6 工程约束：最短实体长度 ≥2 字
                    words.append(w)
        return words

    @staticmethod
    def _build_automaton(words: list[str]):
        if not words:
            return None
        import ahocorasick
        A = ahocorasick.Automaton()
        for w in words:
            A.add_word(w, w)
        A.make_automaton()
        return A

    def _trie_hit(self, automaton, text: str) -> bool:
        if automaton is None or not text:
            return False
        return any(True for _ in automaton.iter(text))

    # ------------------------------------------------------------ gym API
    def reset(self, session_id: str, scale: float = 1.0) -> Obs:
        """装载会话时间线与决策点，t 归零，返回初始观测。"""
        tl = self.timelines.get(session_id, scale)
        self.session_id = session_id
        self.scale = float(scale)
        self.engine = ReplayEngine(tl)
        self.injector = EventInjector.from_timeline(tl, rng=self.rng)
        for e in self.extra_inject:
            self.injector.add(dict(e))
        self.dps = self.dpoints.get(session_id, scale)
        self.t = 0.0
        self.done = False
        self.scorer = Scorer()
        self.action_log = []
        self.playback.reset()
        self._playback_seg_idx = None
        # 按窗口终点排序待解析决策点
        self._dp_pending = sorted(self.dps, key=lambda d: self._decision_time(d))
        return self.observe()

    def observe(self) -> Obs:
        """当前时刻观测 o_t（微步模式）。"""
        self._require_ready()
        return self._make_obs(self.t)

    def _prepare_scheduled_buffer(self, t: float) -> None:
        """A replay window supplies text, never an implicit SPEAK action."""
        eng = self.engine
        assert eng is not None
        active = next((event for event in eng.events
                       if event["role"] == "agent"
                       and float(event["start"]) <= t < float(event["end"])), None)
        if active is None:
            self._playback_seg_idx = None
            return
        seg_idx = int(active["seg_idx"])
        if seg_idx != self._playback_seg_idx and self.playback.state != PlaybackState.STOPPED.value:
            self.playback.load_buffer(active.get("text", ""), new_response=True)
            self._playback_seg_idx = seg_idx

    def step(self, action: str) -> tuple[Obs, dict[str, Any]]:
        """推进一个 0.4s 微步，并记录唯一的动作—播放状态转移。"""
        self._require_ready()
        if action not in ACTIONS:
            raise ValueError(f"unknown action={action!r}, valid: {ACTIONS}")
        if self.done:
            raise RuntimeError("episode done; call reset()")
        t0 = self.t
        t1 = t0 + self.micro_step_s
        self._prepare_scheduled_buffer(t0)
        redflag_active = any(
            event.get("kind") == "red_flag"
            and float(event.get("word_end", event["end"])) <= t0
            for event in self.engine.injections
        )
        playback_transition = self.playback.apply(
            action, dt_s=self.micro_step_s, safety_stop=redflag_active
        )
        self.action_log.append({"t": round(t0, 4), "action": action,
                                "playback": playback_transition.to_dict()})

        # 决策点解析：窗口终点落在 [t0, t1) 的决策点，预测 = 本微步动作
        resolved = []
        while (self._dp_pending
               and t0 <= self._decision_time(self._dp_pending[0]) < t1):
            dp = self._dp_pending.pop(0)
            self.scorer.record(dp, action, t_action=t0)
            resolved.append(dp["dp_id"])

        # 锚点时刻落入本微步的决策点 → oracle 对照
        cmp = []
        for dp in self.dps:
            if t0 <= float(dp["t"]) < t1:
                c = oracle_compare(dp, action)
                cmp.append({"dp_id": dp["dp_id"], "type": dp["type"], **c})

        self.t = t1
        if self.t >= self.engine.duration + SESSION_TAIL_S:
            self.done = True
            # 尾部兜底：仍未解析的决策点（session_end）以最终动作解析
            while self._dp_pending:
                dp = self._dp_pending.pop(0)
                self.scorer.record(dp, action, t_action=t0)
        info = {"t": t0, "action": action, "done": self.done,
                "oracle_compare": cmp, "playback": playback_transition.to_dict(),
                "resolved_dp_ids": resolved}
        return self._make_obs(self.t), info

    def score(self) -> dict[str, Any]:
        """汇总本回合指标（TAA/FBR/Missed-Yield/决策延迟，§3.3 口径）。"""
        m = self.scorer.all_metrics()
        m["session_id"] = self.session_id
        m["gap_scale"] = self.scale
        m["mode"] = self.mode
        return m

    # ------------------------------------------------------------ 决策点窗口终点
    def _decision_time(self, dp: dict[str, Any]) -> float:
        """决策点窗口终点，**以时间线实际存储的段起点/事件终点为准**
        （decision.decision_time 用 context 里 4 位小数的 gap/dur 求和，
        与真实段起点可差 ~1e-4，足以让端点落入下一段内部——回归
        测试曾因此与 fsm_action 出现分歧；此处改为直接查时间线，
        查不到再回退 decision_time）。"""
        eng = self.engine
        assert eng is not None
        anchor = dp["anchor"]
        ctx = dp.get("context", {})
        segs = [e for e in eng.events if e["kind"] == "segment"]
        if anchor == "seg_start":
            idx = dp.get("seg_idx")
            if idx is not None and 0 <= idx < len(segs):
                return float(segs[idx]["start"])
        elif anchor == "seg_end":
            if ctx.get("session_ended"):
                return float(ctx["seg_end"]) + SESSION_TAIL_S
            idx = ctx.get("next_seg_idx")
            if idx is not None and 0 <= idx < len(segs):
                return float(segs[idx]["start"])
        elif anchor == "red_flag":
            return float(dp["t"])  # t 即词尾 t_rf
        elif anchor in ("backchannel", "barge_in"):
            for e in eng.injections:
                if e["kind"] == anchor and abs(e["start"] - float(dp["t"])) < 1e-3:
                    return float(e["end"])
        return decision_time(dp)

    # ------------------------------------------------------------ 驱动器
    def run_controller(self, controller: Controller,
                       max_steps: int | None = None) -> dict[str, Any]:
        """微步模式整回合驱动：observe → act → step 循环至 done。"""
        self._require_ready()
        obs = self.observe()
        n = 0
        while not self.done:
            action = controller.act(obs)
            obs, _ = self.step(action)
            n += 1
            if max_steps is not None and n >= max_steps:
                break
        return self.score()

    def eval_decision_points(self, controller: Controller) -> dict[str, Any]:
        """决策点模式（06/08 打分口径）：在每个决策点窗口终点构造 obs
        并询问控制器，预测 = 窗口内最终会触发的动作。与
        mmedfd/gates/fsm.py::fsm_action + score_decision_points 同口径。"""
        self._require_ready()
        for dp in sorted(self.dps, key=lambda d: self._decision_time(d)):
            dt = self._decision_time(dp)
            obs = self._make_obs(dt, strict_interior=True, dp=dp)
            pred = controller.act(obs)
            self.scorer.record(dp, pred, t_action=dt)
        return self.score()

    # ------------------------------------------------------------ 观测构造
    def _make_obs(self, t: float, strict_interior: bool = False,
                  dp: dict | None = None) -> Obs:
        eng = self.engine
        assert eng is not None and self.injector is not None
        v = int(eng.user_voice_active(t))
        onset = eng.user_onset_s(t)
        silence = self._mutual_silence_s(t, strict_interior)
        agent_spk = eng.agent_speaking(t, strict_interior=strict_interior)
        # e_t：轮次结束代理（对话状态启发式）
        e = 0.0 if v else min(1.0, eng.user_silence_s(t) / EOT_SILENCE_S)
        # c_t：词级对齐置信度均值；est_chars 占位 → 1.0
        c = self._mean_word_conf(t)
        # r_t：概念 trie / red-flag 命中
        recent = eng.recent_user_text(t, window_s=R_WINDOW_S)
        if self._trie_hit(self._rf_automaton, recent):
            r = 1.0
        elif self._trie_hit(self._concept_automaton, recent):
            r = 0.5
        else:
            r = 0.0
        # h_t：对话状态摘要
        n_segs = sum(1 for ev in eng.events if ev["role"] == "agent")
        h = {
            "n_agent_segs_done": sum(1 for ev in eng.events
                                     if ev["role"] == "agent" and ev["end"] <= t),
            "n_agent_segs_total": n_segs,
            "user_query_done": t >= eng.events[0]["end"] if eng.events else False,
            "recent_user_text": eng.recent_user_text(t, window_s=30.0)[-40:],
            "scheduled_agent_speaking": agent_spk,
            "playback": self.playback.snapshot().to_dict(),
        }
        partial = eng.user_text_upto(t)
        partial = self.injector.apply_transcript_noise(partial, t)
        dp_ctx = None
        if dp is not None:
            dp_ctx = {"dp_id": dp["dp_id"], "anchor": dp["anchor"],
                      "type": dp["type"], "context": dp.get("context", {})}
        return Obs(t=round(t, 4), v_t=v, c_t=c, e_t=round(e, 4), r_t=r, h_t=h,
                   partial_transcript=partial, agent_speaking=agent_spk,
                   user_onset_s=round(onset, 4), silence_s=round(silence, 4),
                   mode=self.mode, dp_context=dp_ctx,
                   playback_audible=self.playback.audible,
                   playback_state=self.playback.state)

    def _mutual_silence_s(self, t: float, strict_interior: bool) -> float:
        """双方静默时长：任一方在说则为 0，否则自最近语音事件结束起算。
        strict_interior=True 时，恰在 agent 段起点不算 agent 在说
        （seg_start 决策点的 gap 判定约定，对齐 fsm_action）。"""
        eng = self.engine
        if eng.user_voice_active(t):
            return 0.0
        if eng.agent_speaking(t, strict_interior=strict_interior):
            return 0.0
        last_end = 0.0
        for ev in eng.events:
            s, e_ = float(ev["start"]), float(ev["end"])
            if s < t or (not strict_interior and s <= t):
                if e_ <= t and e_ > last_end:
                    last_end = e_
            # 注入用户事件也算语音
        for s, e_, _ in eng._user_spans:
            if e_ <= t and e_ > last_end:
                last_end = e_
        if last_end <= 0.0:
            return 0.0
        return max(0.0, t - last_end)

    def _mean_word_conf(self, t: float) -> float:
        """[t-1, t] 内词级 conf 均值；无 conf（占位对齐）时返回 1.0。"""
        eng = self.engine
        confs = []
        for ev in eng.events:
            if ev["end"] < t - 1.0 or ev["start"] > t:
                continue
            for w in ev.get("words", []) or []:
                if w.get("conf") is not None and w["end"] >= t - 1.0 and w["start"] <= t:
                    confs.append(float(w["conf"]))
        return round(sum(confs) / len(confs), 4) if confs else 1.0

    def _require_ready(self) -> None:
        if self.engine is None:
            raise RuntimeError("call reset(session_id, scale) first")


# ------------------------------------------------------------ 便捷入口
def make_env_from_config(cfg: dict[str, Any], **kwargs) -> MMedFDEnv:
    """按 configs/default.yaml 路径构造 env（timelines_full + decision_points_full）。"""
    proc = Path(cfg["paths"]["processed"])
    lab_root = proc.parent.parent
    kwargs.setdefault("timelines_root", proc / "timelines_full")
    kwargs.setdefault("decision_points_path", proc / "decision_points_full.jsonl")
    kwargs.setdefault("concept_lexicon", proc / "concepts.txt")
    kwargs.setdefault("redflag_lexicon", lab_root / "data" / "lexicon" / "redflag.txt")
    return MMedFDEnv(**kwargs)
