# -*- coding: utf-8 -*-
"""mmedfd.env — MMedFD-Env：text-level pure-replay 全双工评测环境（EXPERIMENT_PLAN §3）。

子模块：
    config      全局配置加载（既有）
    replay      ReplayEngine / TimelineStore：时间线回放
    events      EventInjector：backchannel/red-flag/噪声注入（overlap_source=injected）
    decision    决策点提取与 oracle 查询（DecisionPointStore / decision_time）
    scorer      TAA / FBR / Missed-Yield / 决策延迟（与 06/08 同口径）
    env         MMedFDEnv：Gym 风格 API（reset/observe/step/score）
    divergence  hybrid 分叉检测器（接口预留，LLM 病人模拟器后续接入）
"""
from mmedfd.env.decision import (SESSION_TAIL_S, DecisionPointStore,
                                 decision_time, oracle_compare)
from mmedfd.env.divergence import cosine, diverged, jaccard, slot_divergence
from mmedfd.env.env import (MICRO_STEP_S, MMedFDEnv, Obs,
                            make_env_from_config)
from mmedfd.env.events import BACKCHANNELS, EVENT_KINDS, EventInjector
from mmedfd.env.replay import ReplayEngine, TimelineStore
from mmedfd.env.scorer import Scorer, decision_latency, taa

__all__ = [
    "MMedFDEnv", "Obs", "MICRO_STEP_S", "make_env_from_config",
    "ReplayEngine", "TimelineStore",
    "EventInjector", "EVENT_KINDS", "BACKCHANNELS",
    "DecisionPointStore", "decision_time", "oracle_compare", "SESSION_TAIL_S",
    "Scorer", "taa", "decision_latency",
    "diverged", "jaccard", "slot_divergence", "cosine",
]
