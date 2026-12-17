# -*- coding: utf-8 -*-
"""learned gate（FD-MVA gate，EXPERIMENT_PLAN §4.4）—— 多头风险预测器。

架构（与 §4.4 对齐）：
  - 输入 = o_t 五维证据 + 部分转写 128 维均值嵌入
    · 五维证据（文本模式近似，对齐 §3.1 的 v_t/c_t/e_t/r_t/h_t）：
        v_t  用户语音活性：backchannel/red_flag 事件 = min(dur_s, 1)，静默点 = 0
        c_t  ASR 置信：文本模式用 oracle 转写，常数 1.0（占位，音频模式恢复后激活）
        e_t  轮次结束概率代理：min(gap/0.8s, 1)（env_build.md 的 e_t 占位启发式）；
             段终点用 next_gap；注入事件（用户正说话）= 0
        r_t  概念风险：red_flag 事件 = 1.0；否则 min(n_concept_hits, 2) / 2
        h_t  对话状态：agent_speaking 0/1
    · 转写嵌入：bge-small-zh-v1.5 句嵌入 512 维（冻结，scripts/18_dp_embeddings.py
      离线缓存）→ 模型输入茎 Linear(512→128) 可训练投影 —— §4.4 的「128 维均值嵌入」
      由此在模型内落地（bge 原生输出 512 维，偏离点在此记录）。
  - 骨干：3 token（[CLS] + 证据 token + 转写 token）投影到 d=256，
    2 层 TransformerEncoder（nhead=8, FFN=1024, pre-LN），取 [CLS] 表征。
  - 输出多头：4 个错误类风险头（p_my/p_fy/p_air/p_soc，各自 sigmoid）
    + 1 个动作头（4 类 softmax，辅助任务）。

训练目标（§4.4 两阶段合并为单目标）：
    L = L_KL + β · Σ_k BCE(p_k, ℓ_k) + w_act · CE(action_head, oracle)
    · L_KL = Σ_k KL(t_k ‖ p_k)，t_k 为 LLM 教师软标签（Bernoulli KL，
      t·log(t/p) + (1−t)·log((1−t)/(1−p))），教师只做离线标注；
    · ℓ_k 取 counterfactual[teacher_action][k] —— 与教师软标签同条件
      （教师选择的动作下的反事实错误指示），避免条件不一致；
    · β=1（默认），w_act=1（动作头为辅助任务）。

推理（§4.4 / 论文 Eq. (2)）：
    E[C(a|o_t)] = Σ_k λ_k · p_k(a, o_t)，取 argmin。
    本实现的 4 个风险头以「教师所选动作」为条件，蒸馏口径下直接
    argmin_a Σ_k λ_k p_k 退化为对风险向量加权威性排序；因此提供两种动作解码：
      --decode cost   : 按 E[C] = Σ_k λ_k p_k 的标量代价（越低越安全）结合
                        动作头 logits 联合打分（见 learned_gate.decide 文档）
      --decode action : 直接取动作头 argmax（蒸馏教师动作）
    默认 cost 模式：score_a = action_logit_a − Σ_k λ_k·p_k·w_a，
    其中 w_a 为动作-风险耦合掩码（动作可能触发该风险的指示，来自
    训练集上 counterfactual 的经验 P(ℓ_k=1|a)，由训练脚本统计传入）。
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

RISK_DIMS = ["missed_yield", "false_yield", "dead_air", "speak_over_concept"]
ACTIONS = ["LISTEN", "SPEAK", "THINK", "YIELD"]

# ---------------------------------------------------------------- 特征
def evidence_vector(dp: dict[str, Any], observation: dict[str, Any]) -> list[float]:
    """o_t 五维证据（文本模式近似，见模块文档）。"""
    anchor = dp["anchor"]
    ctx = dp.get("context", {})

    if anchor == "backchannel":
        v = min(float(ctx.get("bc_dur", 0.0)), 1.0)
        e = 0.0
    elif anchor == "red_flag":
        v = min(float(ctx.get("rf_dur", 0.0)), 1.0)
        e = 0.0
    elif anchor == "seg_start":
        v = 0.0
        e = min(float(ctx.get("gap", 0.0)) / 0.8, 1.0)
    elif anchor == "seg_end":
        v = 0.0
        ng = ctx.get("next_gap")
        e = 1.0 if ng is None else min(float(ng) / 0.8, 1.0)
    else:
        v, e = 0.0, 0.5

    c = 1.0  # 文本模式 oracle 转写
    if anchor == "red_flag":
        r = 1.0
    else:
        r = min(len(observation.get("concept_hits") or []), 2) / 2.0
    h = 1.0 if ctx.get("agent_speaking") else 0.0
    return [v, c, e, r, h]


# ---------------------------------------------------------------- 模型
def build_model(d_model: int = 256, n_layers: int = 2, n_heads: int = 8,
                ffn: int = 1024, emb_in: int = 512, emb_token: int = 128,
                dropout: float = 0.1, risk_per_action: bool = False):
    """构建 learned gate（延迟 import torch，便于无 GPU 环境导入本模块）。

    risk_per_action=False → v1：4 个风险头（以教师所选动作为条件）；
    risk_per_action=True  → v2：4×4=16 个风险头 p_k(a,·)（每错误类×每动作），
    监督信号 = counterfactual[a][k] 全密集对齐，推理时代入 Eq.(2)
    E[C(a|o_t)] = Σ_k λ_k·p_k(a,o_t) 直接 argmin（无需耦合近似）。
    """
    import torch
    import torch.nn as nn

    class LearnedGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb_proj = nn.Sequential(
                nn.Linear(emb_in, emb_token), nn.LayerNorm(emb_token), nn.GELU())
            self.evid_proj = nn.Linear(5, d_model)
            self.emb_tok_proj = nn.Linear(emb_token, d_model)
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos = nn.Parameter(torch.zeros(1, 3, d_model))
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=ffn,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            self.out_norm = nn.LayerNorm(d_model)
            self.risk_per_action = risk_per_action
            self.risk_head = nn.Linear(d_model, 16 if risk_per_action else 4)
            self.action_head = nn.Linear(d_model, 4)  # softmax logits
            nn.init.normal_(self.cls, std=0.02)
            nn.init.normal_(self.pos, std=0.02)

        def forward(self, evid, emb):
            # evid: (B,5), emb: (B,512)
            e_tok = self.evid_proj(evid)                    # (B,d)
            t_tok = self.emb_tok_proj(self.emb_proj(emb))   # (B,d)
            cls = self.cls.expand(evid.shape[0], 1, -1).squeeze(1)  # (B,d)
            x = torch.stack([cls, e_tok, t_tok], dim=1) + self.pos
            x = self.encoder(x)
            h = self.out_norm(x[:, 0])
            risk = torch.sigmoid(self.risk_head(h))
            if self.risk_per_action:
                risk = risk.view(-1, 4, 4)                  # (B, action, risk)
            return {"risk": risk,
                    "action_logits": self.action_head(h)}

    return LearnedGate()


# ---------------------------------------------------------------- 损失
def bernoulli_kl(t, p, eps: float = 1e-6):
    """Σ_k KL(t_k ‖ p_k)，t/p: (B,4) 概率。"""
    import torch
    t = t.clamp(eps, 1 - eps)
    p = p.clamp(eps, 1 - eps)
    return (t * (t.log() - p.log()) + (1 - t) * ((1 - t).log() - (1 - p).log())
            ).sum(dim=-1).mean()


# ---------------------------------------------------------------- 推理
def estimate_action_risk_matrix(dps: list[dict[str, Any]],
                                teacher_actions: list[str]) -> np.ndarray:
    """经验 P(ℓ_k=1 | a)：训练集上 counterfactual 统计的动作-风险耦合矩阵 (4 动作 × 4 风险)。"""
    counts = np.zeros((4, 4), dtype=np.float64)
    totals = np.zeros(4, dtype=np.float64)
    for dp, act in zip(dps, teacher_actions):
        ai = ACTIONS.index(act)
        cf = dp.get("counterfactual", {}).get(act)
        if cf is None:
            continue
        totals[ai] += 1
        for k, dim in enumerate(RISK_DIMS):
            counts[ai, k] += int(cf.get(dim, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        mat = np.divide(counts, totals[:, None],
                        out=np.zeros_like(counts), where=totals[:, None] > 0)
    return mat


def decide_cost(risk: np.ndarray, action_logits: np.ndarray,
                lam: dict[str, float], coupling: np.ndarray,
                action_weight: float = 1.0) -> np.ndarray:
    """Eq.(2) 代价解码：score_a = action_weight·logit_a − Σ_k λ_k·p_k·coupling[a,k]，
    取 argmin 代价 = argmax score。risk: (B,4)，logits: (B,4)，coupling: (4,4)。
    （v1 近似：风险头不以动作为条件，靠耦合矩阵摊到动作上。）"""
    lam_vec = np.array([lam[k] for k in RISK_DIMS], dtype=np.float64)
    cost = (risk[:, None, :] * coupling[None, :, :] * lam_vec[None, None, :]).sum(-1)
    score = action_weight * action_logits - cost
    return score.argmax(axis=-1)


def decide_cost_v2(risk_pa: np.ndarray, lam: dict[str, float],
                   action_logits: np.ndarray | None = None,
                   action_weight: float = 0.0) -> np.ndarray:
    """v2 的 Eq.(2) 真正落地：risk_pa (B,4动作,4风险)，E[C(a)] = Σ_k λ_k·p_k(a)，
    argmin_a。可选叠加动作头 logit（action_weight>0 时）作平局/先验校正。"""
    lam_vec = np.array([lam[k] for k in RISK_DIMS], dtype=np.float64)
    cost = (risk_pa * lam_vec[None, None, :]).sum(-1)       # (B,4)
    if action_logits is not None and action_weight > 0:
        return (cost - action_weight * action_logits).argmin(axis=-1)
    return cost.argmin(axis=-1)
